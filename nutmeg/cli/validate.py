"""Branded NUTMEG physics validation CLI entrypoints (lazy heavy imports for <350 ms --help)."""
from __future__ import annotations

import argparse
import inspect
import sys
from pathlib import Path

from nutmeg.cli._common import normalize_flag_aliases, prepare_subcommand_cli, print_cli_error

_VALIDATE_ALIASES: dict[str, str] = {
    "--model": "--checkpoint",
    "--outdir": "--out-dir",
    "--out": "--out-dir",
    "-o": "--out-dir",
    "--events": "--n-per-channel",
    "--n-events": "--n-per-channel",
    "-n": "--n-per-channel",
    "--batch-size": "--chunk",
    "--sample-chunk": "--chunk",
}

_VALIDATE_MATRIX_ALIASES: dict[str, str] = {
    "--model": "--checkpoint",
    "--outdir": "--out-dir",
    "--out": "--out-dir",
    "-o": "--out-dir",
    "--events": "--n-events",
    "-n": "--n-events",
    "--batch-size": "--chunk",
    "--sample-chunk": "--chunk",
    "--energy-min": "--e-min",
    "--e-lo": "--e-min",
    "--energy-max": "--e-max",
    "--e-hi": "--e-max",
}


def build_validate_parser(prog: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog=prog,
        description=(
            "High-statistics multi-channel physics validation for NUTMEG M2.\n"
            "Samples matched events, audits conservation/closure invariants, and writes master_plots.pdf and CSV sidecars."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            f"  {prog} --model runs/m2/checkpoint.pt --data-dir data/m2 --out-dir runs/m2/val\n"
            f"  {prog} --model runs/m2/checkpoint.pt --data-dir data/m2 --out-dir runs/m2/val "
            "--channels nu14_Ar40,nu14_C12 --n-per-channel 20000"
        ),
    )
    ap.add_argument("--checkpoint", "--model", dest="checkpoint", type=Path, required=True, help="Path to M2 checkpoint (.pt).")
    ap.add_argument("--data-dir", type=Path, required=True, help="Dataset directory containing worlds.json, shards/, and parse/.")
    ap.add_argument(
        "--out-dir",
        "--outdir",
        "--out",
        "-o",
        dest="out_dir",
        type=Path,
        required=True,
        help="Output directory for master_plots.pdf, plot_data/, and summary.json.",
    )
    ap.add_argument(
        "--channels",
        type=str,
        default="nu14_Ar40,nu-14_Ar40,nu12_Ar40,nu14_C12,nu-12_O16,nu14_p",
        help="Comma-separated validation channels (default: %(default)s).",
    )
    ap.add_argument(
        "--n-per-channel",
        "--events",
        "--n-events",
        "-n",
        dest="n_per_channel",
        type=int,
        default=10000,
        help="Events to sample per channel (default: %(default)s).",
    )
    ap.add_argument("--n-ar40-per-gen", type=int, default=4000, help="Target events per generator on nu14_Ar40 (default: %(default)s).")
    ap.add_argument("--chunk", "--batch-size", "--sample-chunk", dest="chunk", type=int, default=16384, help="GPU sampling batch size (default: %(default)s).")
    ap.add_argument("--k-max-slots", type=int, default=450000, help="Adaptive multiplicity bucket ceiling B*M; 0 disables (default: %(default)s).")
    ap.add_argument("--seed", type=int, default=20261130, help="PRNG seed for validation sampling (default: %(default)s).")
    ap.add_argument("--use-raw", action="store_true", help="Use raw weights instead of promoted EMA weights (default: False).")
    ap.add_argument(
        "--keep-pngs",
        action="store_true",
        help="Retain standalone per-page PNG plots alongside compact vector master_plots.pdf (default: False).",
    )
    return ap


def build_validate_matrix_parser(prog: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog=prog,
        description=(
            "131k-per-(channel, generator) full-matrix physics validation for NUTMEG M2.\n"
            "Runs split GPU event generation (--stage generate), parallel CPU reporting (--stage report),\n"
            "and cross-matrix aggregation (--stage summarize)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Workflow example:\n"
            f"  {prog} --stage generate --model runs/m2/checkpoint.pt --data-dir data/m2 --out-dir runs/m2/matrix\n"
            f"  {prog} --stage report --model runs/m2/checkpoint.pt --data-dir data/m2 --out-dir runs/m2/matrix --workers 32\n"
            f"  {prog} --stage summarize --model runs/m2/checkpoint.pt --data-dir data/m2 --out-dir runs/m2/matrix"
        ),
    )
    ap.add_argument("--stage", choices=("generate", "report", "summarize"), required=True, help="Pipeline stage to execute.")
    ap.add_argument("--checkpoint", "--model", dest="checkpoint", type=Path, required=True, help="Path to M2 checkpoint (.pt).")
    ap.add_argument("--data-dir", type=Path, required=True, help="Dataset directory containing worlds.json and parse/.")
    ap.add_argument(
        "--out-dir",
        "--outdir",
        "--out",
        "-o",
        dest="out_dir",
        type=Path,
        required=True,
        help="Output directory for pair artifacts and summary matrix.",
    )
    ap.add_argument("--n-events", "--events", "-n", dest="n_events", type=int, default=131072, help="Target events per pair (default: %(default)s).")
    ap.add_argument("--chunk", "--batch-size", "--sample-chunk", dest="chunk", type=int, default=16384, help="GPU sampling chunk size (default: %(default)s).")
    ap.add_argument("--k-max-slots", type=int, default=450000, help="Adaptive multiplicity bucket ceiling B*M; 0 disables.")
    ap.add_argument("--channels", type=str, default="", help="Optional comma-separated channel filter.")
    ap.add_argument("--generators", type=str, default="", help="Optional comma-separated generator filter.")
    ap.add_argument("--world-tags", type=str, default="", help="Optional comma-separated world tag filter.")
    ap.add_argument("--e-min", "--energy-min", "--e-lo", dest="e_min", type=float, default=None, help="Optional lower neutrino energy window in GeV.")
    ap.add_argument("--e-max", "--energy-max", "--e-hi", dest="e_max", type=float, default=None, help="Optional upper neutrino energy window in GeV.")
    ap.add_argument("--flux-mode", choices=("auto", "flat", "inv_e", "world_native"), default="auto", help="Target physical flux shape.")
    ap.add_argument("--energy-sampling", choices=("rate_head", "forced_truth"), default="rate_head", help="Incoming beam energy sampling policy.")
    ap.add_argument("--gpu-index", type=int, default=0, help="CUDA device index for --stage generate.")
    ap.add_argument("--worker-id", type=int, default=0, help="Worker ID for multi-GPU claim queues.")
    ap.add_argument("--workers", type=int, default=32, help="Parallel CPU workers for --stage report.")
    ap.add_argument("--bins", type=int, default=50, help="Histogram bin count for report metrics and plots.")
    ap.add_argument("--plot-detail", choices=("full", "summary", "auto"), default="full", help="Plot detail level per pair.")
    ap.add_argument("--max-cc-tries", type=int, default=20, help="Max CC rejection-resampling attempts for CC-only worlds.")
    ap.add_argument("--seed", type=int, default=20261130, help="PRNG seed for generation and reporting.")
    ap.add_argument("--use-raw", action="store_true", help="Use raw weights instead of promoted EMA weights.")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing pair outputs instead of resuming.")
    ap.add_argument("--keep-pngs", action="store_true", help="Retain standalone per-page PNG files alongside master_plots.pdf.")
    return ap


def validate_main(argv: list[str] | None = None) -> int:
    """Run high-statistics multi-channel physics validation and generate master_plots.pdf."""
    clean, prog, early_rc = prepare_subcommand_cli(argv, "validate")
    if early_rc is not None:
        return early_rc

    build_validate_parser(prog).parse_args(clean)
    normalized = normalize_flag_aliases(clean, _VALIDATE_ALIASES)

    prev = sys.argv
    try:
        from nutmeg.evaluation import m2_physics_validation

        if "--keep-pngs" in normalized:
            try:
                if "--keep-pngs" not in inspect.getsource(m2_physics_validation.main):
                    normalized = [tok for tok in normalized if tok != "--keep-pngs"]
            except OSError:
                pass

        sys.argv = [prog, *normalized]
        m2_physics_validation.main(normalized, prog=prog)
        return 0
    except Exception as exc:
        return print_cli_error(prog, exc)
    finally:
        sys.argv = prev


def validate_matrix_main(argv: list[str] | None = None) -> int:
    """Run the full multi-channel validation matrix across channels and worlds."""
    clean, prog, early_rc = prepare_subcommand_cli(argv, "validate-matrix")
    if early_rc is not None:
        return early_rc

    build_validate_matrix_parser(prog).parse_args(clean)
    normalized = normalize_flag_aliases(clean, _VALIDATE_MATRIX_ALIASES)

    prev = sys.argv
    try:
        from nutmeg.evaluation import m2_full_matrix

        sys.argv = [prog, *normalized]
        m2_full_matrix.main(normalized, prog=prog)
        return 0
    except Exception as exc:
        return print_cli_error(prog, exc)
    finally:
        sys.argv = prev
