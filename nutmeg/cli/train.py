"""Branded NUTMEG M2 multi-channel training CLI entrypoint (lazy PyTorch import for <350 ms --help)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from nutmeg.cli._common import normalize_flag_aliases, prepare_subcommand_cli, print_cli_error

_TRAIN_ALIASES: dict[str, str] = {
    "--out-dir": "--run-dir",
    "--outdir": "--run-dir",
    "--out": "--run-dir",
    "--model": "--init-from",
    "--checkpoint": "--init-from",
    "--batch-size": "--microbatch",
    "--chunk": "--microbatch",
}


def build_train_parser(prog: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=prog,
        description="Multi-target, multi-projectile NUTMEG M2 DDP trainer.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            f"  {prog} --data-dir data/m2 --run-dir runs/m2_smoke --stop-after 200\n"
            "  torchrun --nproc_per_node=4 -m nutmeg.m2.trainer --data-dir data/m2 --run-dir runs/m2_ddp"
        ),
    )

    g_core = p.add_argument_group("Core Paths & Schedule")
    g_core.add_argument("--data-dir", type=Path, required=True, help="Dataset directory containing worlds.json, shards/, parse/.")
    g_core.add_argument(
        "--run-dir",
        "--out-dir",
        "--outdir",
        "--out",
        dest="run_dir",
        type=Path,
        required=True,
        help="Output directory for checkpoints, logs, and TensorBoard.",
    )
    g_core.add_argument("--updates", type=int, default=62400, help="Total optimizer update steps (default: %(default)s).")
    g_core.add_argument("--global-batch", type=int, default=4096, help="Global batch size across all DDP ranks (default: %(default)s).")
    g_core.add_argument(
        "--microbatch",
        "--batch-size",
        "--chunk",
        dest="microbatch",
        type=int,
        default=1024,
        help="Per-GPU microbatch size (default: %(default)s).",
    )
    g_core.add_argument("--warmup-steps", type=int, default=300, help="Linear LR warmup steps (default: %(default)s).")
    g_core.add_argument("--seed", type=int, default=20261130, help="Global PRNG seed (default: %(default)s).")
    g_core.add_argument("--k-backbone", choices=("base", "large"), default="base", help="K backbone size ('base' or 'large').")
    g_core.add_argument(
        "--slot-cap",
        type=int,
        choices=(33, 64, 120),
        default=33,
        help="Particle slot capacity (33=stock S_MAX=32, 64=S_MAX=63, 120=S_MAX=119).",
    )
    g_core.add_argument("--qmax", type=str, default="default", help="K91 C2F ceiling QMAX in GeV ('default', 'auto', or float).")

    g_opt = p.add_argument_group("Optimization & Stability")
    g_opt.add_argument("--lr-k", type=float, default=2e-3, help="Peak learning rate for K + context (default: %(default)s).")
    g_opt.add_argument("--lr-c", type=float, default=1e-3, help="Peak learning rate for composition C + ZMap (default: %(default)s).")
    g_opt.add_argument("--wd-k-other", type=float, default=0.0, help="Decoupled weight decay on non-embedding K+context params.")
    g_opt.add_argument("--aux-lambda", type=float, default=0.3, help="Initial weight on K auxiliary cosine loss.")
    g_opt.add_argument("--skip-grad-norm-k", type=float, default=500.0, help="Skip optimizer step if K grad norm exceeds threshold.")
    g_opt.add_argument("--skip-grad-norm-c", type=float, default=100.0, help="Skip optimizer step if C grad norm exceeds threshold.")
    g_opt.add_argument("--recover-after-skips", type=int, default=12, help="Auto-recover EMA->RAW after consecutive skipped steps.")
    g_opt.add_argument("--max-recovers", type=int, default=4, help="Maximum EMA auto-recoveries before aborting.")
    g_opt.add_argument("--recover-lr-damp", type=float, default=0.75, help="K LR multiplicative damping on EMA auto-recovery.")
    g_opt.add_argument("--ema-decay", type=float, default=0.999, help="EMA decay for ParameterEMA (default: %(default)s).")

    g_latent = p.add_argument_group("Latent & ObservableMDS")
    g_latent.add_argument("--pcc-warmup", type=int, default=300, help="Warmup steps for CC-only option3 P(CC) masking.")
    g_latent.add_argument("--pcc-lambda", type=float, default=0.10, help="Zero-bias P(CC) gauge anchor weight.")
    g_latent.add_argument("--pcc-sub", type=float, default=1.0, help="Fraction of CC-only rows in P(CC) enumeration.")
    g_latent.add_argument("--pcc-every", type=int, default=1, help="Run option3 every K steps.")
    g_latent.add_argument("--pcc-refresh-every", type=int, default=400, help="Refresh GaugeAnchorCache every N steps.")
    g_latent.add_argument("--mds-lambda", type=float, default=0.03, help="Weight on ObservableMDS structural z' distance loss.")
    g_latent.add_argument("--mds-rows", type=int, default=256, help="Rows sampled per ObservableMDS step.")
    g_latent.add_argument("--mds-cc-rows", type=int, default=64, help="CC-conditioned rows per ObservableMDS step.")
    g_latent.add_argument("--mds-every", type=int, default=8, help="Run ObservableMDS every K steps.")
    g_latent.add_argument("--mds-huber-delta", type=float, default=6.0, help="Huber transition for MDS residuals.")
    g_latent.add_argument("--mds-tether-lambda", type=float, default=0.01, help="Radius tether for disconnected labels.")
    g_latent.add_argument("--mix-frac", type=float, default=0.10, help="Batch fraction for z' convex-mixture supervision.")

    g_rate_theory = p.add_argument_group("Rate Head & Soft-Theory Penalties")
    g_rate_theory.add_argument("--rate-loss-weight", type=float, default=0.10, help="Weight on cross-section log-rate loss C_rate.")
    g_rate_theory.add_argument("--rate-every", type=int, default=1, help="Run C_rate supervision every R steps.")
    g_rate_theory.add_argument("--disable-rate-head", action="store_true", help="Disable native C.rate_head attachment.")
    g_rate_theory.add_argument("--rate-knots", type=int, default=5, help="Number of B-spline basis parameters in C.rate_head.")
    g_rate_theory.add_argument("--rate-mode", choices=("s_head_residual", "direct_log_sigma_over_e"), default="s_head_residual")
    g_rate_theory.add_argument("--rate-huber-delta", type=float, default=1.0, help="Huber transition (nats) for C_rate.")
    g_rate_theory.add_argument("--rate-smooth-weight", type=float, default=1e-3, help="Second-difference smoothness weight.")
    g_rate_theory.add_argument("--rate-world-balance", choices=("row", "equal"), default="row")
    g_rate_theory.add_argument("--rate-eval-all-worlds", action="store_true")
    g_rate_theory.add_argument("--rate-head-lr-mult", type=float, default=1.0)
    g_rate_theory.add_argument("--allow-rate-head-upgrade", action="store_true")
    g_rate_theory.add_argument("--allow-unsupervised-high-e-rate", action="store_true")
    g_rate_theory.add_argument("--theory-penalty-mode", type=str, default="t1", help="Soft theory mode (default: t1; none to disable).")
    g_rate_theory.add_argument("--theory-every", type=int, default=8)
    g_rate_theory.add_argument("--theory-warmup", type=int, default=0)
    g_rate_theory.add_argument("--theory-t1-every", type=int, default=1)
    g_rate_theory.add_argument("--theory-t1-weight", type=float, default=0.05)
    g_rate_theory.add_argument("--theory-t1-extrap-scale", type=float, default=1.55)
    g_rate_theory.add_argument("--theory-t1-grad-zmap", action="store_true")
    g_rate_theory.add_argument("--theory-t1-vertex-mode", choices=("all", "unsupervised_only"), default="all")
    g_rate_theory.add_argument("--theory-t2-weight", type=float, default=0.02)
    g_rate_theory.add_argument("--theory-t2-grad-scope", choices=("c_rate_only", "c_z_rate", "joint_zck"), default="c_z_rate")
    g_rate_theory.add_argument("--theory-t2-grad-routing", choices=("within_cell_centered", "naive", "decoupled_rate_lepton"), default="within_cell_centered")
    g_rate_theory.add_argument("--theory-t2-pool-refresh", type=int, default=200)
    g_rate_theory.add_argument("--theory-t2-pool-size", type=int, default=8192)
    g_rate_theory.add_argument("--theory-t2-sample-chunk", type=int, default=16384)
    g_rate_theory.add_argument("--theory-t2-n-probes", type=int, default=2)
    g_rate_theory.add_argument("--theory-t2-extrap-frac", type=float, default=0.50)
    g_rate_theory.add_argument("--theory-t2-extrap-lo", type=float, default=1.25)
    g_rate_theory.add_argument("--theory-t2-extrap-hi", type=float, default=1.55)
    g_rate_theory.add_argument("--theory-t2-born-n-min", type=float, default=50.0)
    g_rate_theory.add_argument("--theory-t2-dq-fine", type=float, default=0.20)
    g_rate_theory.add_argument("--theory-t2-dw-fine", type=float, default=0.10)
    g_rate_theory.add_argument("--theory-t2-parent-factor", type=int, default=2)
    g_rate_theory.add_argument("--theory-t2-k-max", type=int, default=6)
    g_rate_theory.add_argument("--theory-t2-channels", type=str, default="nu14_Ar40,nu12_Ar40,nu14_C12,nu-14_C12")
    g_rate_theory.add_argument("--theory-t2-max-grad-ratio", type=float, default=0.20)
    g_rate_theory.add_argument("--theory-t3-weight", type=float, default=0.01)
    g_rate_theory.add_argument("--theory-t3-every", type=int, default=8)
    g_rate_theory.add_argument("--theory-t3-n-rows", type=int, default=64)
    g_rate_theory.add_argument("--theory-t3-tail-quantile", type=float, default=0.85)
    g_rate_theory.add_argument("--theory-t3-grad-scope", choices=("joint_zck", "c_z_rate", "k_only"), default="joint_zck")
    g_rate_theory.add_argument("--theory-t3-extrap-frac", type=float, default=0.0)
    g_rate_theory.add_argument("--theory-t3-extrap-scale", type=float, default=1.55)
    g_rate_theory.add_argument("--theory-t3-extrap-lo", type=float, default=1.25)
    g_rate_theory.add_argument("--theory-t3-extrap-hi", type=float, default=1.55)
    g_rate_theory.add_argument("--theory-t4-weight", type=float, default=0.01)
    g_rate_theory.add_argument("--eval-theory-diagnostics", action="store_true")

    g_runtime = p.add_argument_group("Runtime & Fast Tier")
    g_runtime.add_argument("--prefetch-workers", type=int, default=2)
    g_runtime.add_argument("--prefetch-depth", type=int, default=4)
    g_runtime.add_argument("--prefetch-timeout", type=float, default=900.0)
    g_runtime.add_argument("--max-resident", type=str, default="24")
    g_runtime.add_argument("--lowprio-workers", action="store_true")
    g_runtime.add_argument("--no-compile", action="store_true")

    g_ckpt = p.add_argument_group("Checkpointing & Resume")
    g_ckpt.add_argument("--log-every", type=int, default=50)
    g_ckpt.add_argument("--validate-every", type=int, default=2000)
    g_ckpt.add_argument("--checkpoint-every", type=int, default=2000)
    g_ckpt.add_argument("--stop-after", type=int, default=0)
    g_ckpt.add_argument("--budget-seconds", type=float, default=0.0)
    g_ckpt.add_argument("--init-from-ckpt", type=str, default="")
    g_ckpt.add_argument("--init-from-worlds", type=str, default="")
    g_ckpt.add_argument("--init-from-weights", choices=("ema", "raw"), default="ema")
    g_ckpt.add_argument("--init-from", "--model", "--checkpoint", dest="init_from", type=Path, default=None)
    g_ckpt.add_argument("--init-from-raw", action="store_true")
    return p


def train_main(argv: list[str] | None = None) -> int:
    """Launch multi-channel NUTMEG M2 training (single device or torchrun DDP)."""
    clean, prog, early_rc = prepare_subcommand_cli(argv, "train")
    if early_rc is not None:
        return early_rc

    # Parse arguments BEFORE importing PyTorch / nutmeg.m2.trainer so --help is <50 ms
    build_train_parser(prog).parse_args(clean)
    normalized = normalize_flag_aliases(clean, _TRAIN_ALIASES)

    prev = sys.argv
    try:
        from nutmeg.m2 import trainer

        sys.argv = [prog, *normalized]
        trainer.main(normalized, prog=prog)
        return 0
    except Exception as exc:
        return print_cli_error(prog, exc)
    finally:
        sys.argv = prev
