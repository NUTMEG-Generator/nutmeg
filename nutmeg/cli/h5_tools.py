"""Branded NUTMEG HDF5 contract, exploration, and shard-building CLI commands (wheel-self-contained, <350 ms --help)."""
from __future__ import annotations

import argparse
import sys

from nutmeg.cli._common import normalize_flag_aliases, prepare_subcommand_cli, print_cli_error

_H5_EXPLORER_ALIASES: dict[str, str] = {
    "--data-dir": "--path",
    "--out": "--output",
    "-o": "--output",
    "--events": "--max-events",
    "--n-events": "--max-events",
    "--batch-size": "--chunk-size",
    "--chunk": "--chunk-size",
    "--energy-min": "--energy-min-GeV",
    "--e-min": "--energy-min-GeV",
    "--e-lo": "--energy-min-GeV",
    "--energy-max": "--energy-max-GeV",
    "--e-max": "--energy-max-GeV",
    "--e-hi": "--energy-max-GeV",
}

_BUILD_SHARDS_PLAN_ALIASES: dict[str, str] = {
    "-o": "--out",
    "--energy-min": "--e-lo",
    "--e-min": "--e-lo",
    "--energy-max": "--e-hi",
    "--e-max": "--e-hi",
}

_BUILD_SHARDS_DIR_ALIASES: dict[str, str] = {
    "--out-dir": "--outdir",
    "--output-dir": "--outdir",
    "--out": "--outdir",
    "-o": "--outdir",
}


def build_h5_contract_parser(prog: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Inspect or validate NUTMEG v2 HDF5 contract metadata.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            f"  {prog} path/to/shard.h5\n"
            f"  {prog} path/to/shard.h5 --split train --strict --require-known\n"
            f"  {prog} path/to/shard.h5 --json"
        ),
    )
    parser.add_argument("paths", nargs="+", help="HDF5 file(s) to inspect.")
    parser.add_argument("--split", help="Optional split to summarize, such as train or val.")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    parser.add_argument("--expected-name", help="Require this H5 contract name.")
    parser.add_argument("--expected-version", help="Require this H5 contract version.")
    parser.add_argument("--expected-hash", help="Require this exact H5 contract hash.")
    parser.add_argument("--strict", action="store_true", help="Fail on legacy_unstamped or invalid metadata.")
    parser.add_argument("--require-known", action="store_true", help="Require a packaged contract spec and matching hash.")
    return parser


def build_h5_explorer_parser(prog: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Describe NUTMEG v2 HDF5 shards and compute cached kinematic & TKI observable summaries.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            f"  {prog} describe --path 'data/h5_v2/train/*.h5'\n"
            f"  {prog} cache --path 'data/h5_v2/val/*.h5' --max-events 50000 --out val_obs.npz"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=False)

    describe = sub.add_parser("describe", help="Summarize splits, row counts, and contract metadata of HDF5 files.")
    describe.add_argument("--path", "--data-dir", dest="path", required=True, help="Local HDF5 file path or glob pattern.")
    describe.add_argument("--split", help="HDF5 split group name (defaults to first available split).")
    describe.add_argument("--max-files", type=int, help="Cap the number of matched files inspected.")
    describe.add_argument("--max-size-gb", type=float, help="Stop adding files after this cumulative size in GB.")
    describe.add_argument("--max-size-bytes", type=int, help="Stop adding files after this cumulative size in bytes.")

    cache = sub.add_parser("cache", help="Compute and cache physics observables into a compact .npz file.")
    cache.add_argument("--path", "--data-dir", dest="path", required=True, help="Local HDF5 file path or glob pattern.")
    cache.add_argument("--split", help="HDF5 split group name (defaults to first available split).")
    cache.add_argument("--output", "--out", "-o", dest="output", help="Explicit output .npz cache file path.")
    cache.add_argument("--label", help="Optional label stored in cache metadata and default filename.")
    cache.add_argument("--max-events", "--events", "--n-events", dest="max_events", type=int, default=50_000, help="Maximum sampled events.")
    cache.add_argument("--sample-mode", choices=("first", "stride", "random"), default="first", help="Event sampling strategy.")
    cache.add_argument("--stride", type=int, default=10, help="Stride step when --sample-mode stride.")
    cache.add_argument("--seed", type=int, default=12345, help="PRNG seed when --sample-mode random.")
    cache.add_argument("--chunk-size", "--batch-size", "--chunk", dest="chunk_size", type=int, default=16_384, help="HDF5 read chunk size.")
    cache.add_argument("--energy-min-GeV", "--energy-min", "--e-min", "--e-lo", dest="energy_min_GeV", type=float, help="Min projectile energy (GeV).")
    cache.add_argument("--energy-max-GeV", "--energy-max", "--e-max", "--e-hi", dest="energy_max_GeV", type=float, help="Max projectile energy (GeV).")
    cache.add_argument("--max-files", type=int, help="Cap the number of matched files read.")
    cache.add_argument("--max-size-gb", type=float, help="Stop adding files after this cumulative size in GB.")
    cache.add_argument("--max-size-bytes", type=int, help="Stop adding files after this cumulative size in bytes.")
    cache.add_argument("--cache-dir", default=None, help="Directory for output cache files.")
    return parser


def build_shards_parser(prog: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=prog,
        description="Build multi-channel NUTMEG M2 training/validation shards and world registry.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Workflow example:\n"
            f"  {prog} plan --out data/m2/plan.json\n"
            f"  {prog} build --plan data/m2/plan.json --outdir data/m2 --workers 32\n"
            f"  {prog} finalize --plan data/m2/plan.json --outdir data/m2\n"
            f"  {prog} strip --src data/m2 --dst data/m2_holdout_gibuu"
        ),
    )
    sub = p.add_subparsers(dest="cmd", required=False)

    sp = sub.add_parser("plan", help="Write multi-channel plan.json from source metadata.")
    sp.add_argument("--out", "-o", dest="out", required=True, help="Output plan.json path.")
    sp.add_argument("--campaign-profile", choices=("v1", "stream_a_v2"), default="v1", help="Campaign world roster profile.")
    sp.add_argument("--e-lo", "--energy-min", "--e-min", dest="e_lo", type=float, default=None, help="Projectile-energy lower bound in GeV.")
    sp.add_argument("--e-hi", "--energy-max", "--e-max", dest="e_hi", type=float, default=9.0, help="Projectile-energy upper bound in GeV.")
    sp.add_argument("--slot-cap", type=int, choices=(33, 64, 120), default=33, help="Particle slot capacity (33, 64, or 120).")
    sp.add_argument("--legacy-e-hi-cap", type=float, default=None, help="Optional upper energy cap (GeV) for legacy flat-E banks.")
    sp.add_argument("--high-e-supplement-root", default="", help="Optional root directory of high-E supplement banks.")
    sp.add_argument("--allow-high-e-beyond-9-gev", action="store_true", help="Allow e_hi in (9.0, 50.0] GeV.")
    sp.add_argument("--allow-unsupervised-high-e-rate", action="store_true", help="Allow >10 GeV plans without calibrated absolute-rate supervision.")
    sp.add_argument("--nuis-root", default="", help="Override core NUISANCE H5v2 root.")
    sp.add_argument("--genie-ar-root", default="", help="Override legacy GENIE Ar40 H5v2 root.")
    sp.add_argument("--genie-c-root", default="", help="Override legacy GENIE C12 H5v2 root.")
    sp.add_argument("--dial-root", default="", help="Override GENIE RW dial H5v2 root.")
    sp.add_argument("--dial-table", default="", help="Override GENIE RW dial_table.npz path.")
    sp.add_argument("--stream-a-ar40-root", default="", help="Override Stream A Ar40 H5v2 root.")
    sp.add_argument("--stream-a-nuisance-root", default="", help="Override Stream A NUISANCE H5v2 root.")
    sp.add_argument("--channels", default="", help="Optional comma-separated channel subset.")
    sp.add_argument("--rows-per-shard", type=int, default=1_000_000, help="Target train rows per output shard.")
    sp.add_argument("--scale", type=float, default=1.0, help="Multiply default per-channel row counts by this factor.")
    sp.add_argument("--val-rows", type=int, default=16_384, help="Validation rows per channel.")
    sp.add_argument("--holdout-gibuu", action="store_true", help="Exclude GiBUU train rows for Hold-Out-GiBUU evaluation.")
    sp.add_argument("--seed", type=int, default=20261130, help="PRNG seed for shard sampling.")

    sb = sub.add_parser("build", help="Build shards and parser_inputs in parallel across CPU workers.")
    sb.add_argument("--plan", required=True, help="Path to plan.json created by 'plan'.")
    sb.add_argument("--outdir", "--out-dir", "--output-dir", "--out", "-o", dest="outdir", required=True, help="Output dataset directory.")
    sb.add_argument("--workers", type=int, default=32, help="Parallel CPU worker processes.")
    sb.add_argument("--splits", default="train,val", help="Comma-separated splits to build.")
    sb.add_argument("--channels", default="", help="Optional comma-separated channel subset.")

    sf = sub.add_parser("finalize", help="Recompute exact grid cell_w and verify m2_receipt.json.")
    sf.add_argument("--plan", required=True, help="Path to plan.json.")
    sf.add_argument("--outdir", "--out-dir", "--output-dir", "--out", "-o", dest="outdir", required=True, help="Dataset directory to finalize.")

    ss = sub.add_parser("strip", help="Create matched Hold-Out-GiBUU dataset by stripping GiBUU train rows.")
    ss.add_argument("--src", required=True, help="All-Generators dataset directory.")
    ss.add_argument("--dst", required=True, help="Hold-Out-GiBUU output directory.")
    return p


def h5_contract_main(argv: list[str] | None = None) -> int:
    """Inspect or validate a NUTMEG v2 HDF5 event shard contract."""
    clean, prog, early_rc = prepare_subcommand_cli(argv, "h5-contract")
    if early_rc is not None:
        return early_rc

    build_h5_contract_parser(prog).parse_args(clean)

    prev = sys.argv
    try:
        from nutmeg.data.h5_contract import main as _impl

        sys.argv = [prog, *clean]
        return int(_impl(clean, prog=prog) or 0)
    except Exception as exc:
        return print_cli_error(prog, exc)
    finally:
        sys.argv = prev


def h5_explorer_main(argv: list[str] | None = None) -> int:
    """Compute and cache physics observables from NUTMEG v2 HDF5 event shards."""
    clean, prog, early_rc = prepare_subcommand_cli(argv, "h5-explorer")
    if early_rc is not None:
        return early_rc

    parser = build_h5_explorer_parser(prog)
    args = parser.parse_args(clean)
    if not args.command:
        parser.print_help()
        return 0
    normalized = normalize_flag_aliases(clean, _H5_EXPLORER_ALIASES)

    prev = sys.argv
    try:
        from nutmeg.evaluation.h5_physics_explorer import main as _impl

        sys.argv = [prog, *normalized]
        return int(_impl(normalized, prog=prog) or 0)
    except Exception as exc:
        return print_cli_error(prog, exc)
    finally:
        sys.argv = prev


def build_shards_main(argv: list[str] | None = None) -> int:
    """Build multi-channel M2 training/validation shards and world registry."""
    clean, prog, early_rc = prepare_subcommand_cli(argv, "build-shards")
    if early_rc is not None:
        return early_rc

    parser = build_shards_parser(prog)
    args = parser.parse_args(clean)
    if not args.cmd:
        parser.print_help()
        return 0

    if args.cmd == "plan":
        normalized = normalize_flag_aliases(clean, _BUILD_SHARDS_PLAN_ALIASES)
    elif args.cmd in {"build", "finalize"}:
        normalized = normalize_flag_aliases(clean, _BUILD_SHARDS_DIR_ALIASES)
    else:
        normalized = list(clean)

    prev = sys.argv
    try:
        from nutmeg.m2.shard_cli import main as _shard_main

        sys.argv = [prog, *normalized]
        return int(_shard_main(normalized, prog=prog) or 0)
    except Exception as exc:
        return print_cli_error(prog, exc)
    finally:
        sys.argv = prev
