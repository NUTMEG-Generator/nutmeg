"""Unified ``nutmeg`` CLI router and standalone utility commands."""
from __future__ import annotations

import argparse
import difflib
import json
import os
import platform
import sys
from collections.abc import Callable, Mapping, Sequence

from nutmeg.cli._common import (
    BANNER_STYLES,
    extract_global_flags,
    get_version,
    prepare_subcommand_cli,
    print_cli_error,
    should_suppress_banner,
)
from nutmeg.cli.banner import format_banner, print_banner

# Ordered command registry: (subcommand, summary, callable_path)
_COMMAND_REGISTRY: tuple[tuple[str, str, str], ...] = (
    ("info", "Show installation, device, channel, and model-hub details", "nutmeg.cli.main:info_main"),
    ("banner", "Display the NUTMEG Ouroboros Chipmunk terminal banner", "nutmeg.cli.banner:banner_main"),
    ("models", "List NUTMEG models available on Hugging Face Hub", "nutmeg.cli.hf:models_main"),
    ("download", "Download a NUTMEG checkpoint from Hugging Face Hub", "nutmeg.cli.hf:download_main"),
    ("sample", "Sample neutrino-nucleus events from a NUTMEG model", "nutmeg.cli.sample:sample_main"),
    ("adapt", "Adapt a pretrained NUTMEG model to experimental data releases", "nutmeg.cli.adapt:adapt_main"),
    ("train", "Train a multi-channel NUTMEG M2 event generator", "nutmeg.cli.train:train_main"),
    ("validate", "Run physics validation and generate master_plots.pdf", "nutmeg.cli.validate:validate_main"),
    ("validate-matrix", "Run full multi-channel validation matrix", "nutmeg.cli.validate:validate_matrix_main"),
    ("convert-gst", "Convert GENIE GST ROOT files to NUTMEG v2 HDF5 shards", "nutmeg.cli.convert:convert_gst_main"),
    ("convert-nuisflat", "Convert NUISANCE flat ROOT trees (NuWro/NEUT/GiBUU/GENIE) to v2 HDF5", "nutmeg.cli.convert:convert_nuisflat_main"),
    ("build-shards", "Build multi-channel M2 training shards and world registry", "nutmeg.cli.h5_tools:build_shards_main"),
    ("h5-contract", "Inspect or validate a NUTMEG v2 HDF5 event shard contract", "nutmeg.cli.h5_tools:h5_contract_main"),
    ("h5-explorer", "Compute and cache physics observables from v2 HDF5 files", "nutmeg.cli.h5_tools:h5_explorer_main"),
    ("uq", "Run uncertainty quantification and sensitivity-bundle pipelines", "nutmeg.cli.uq:uq_main"),
    ("check-defaults", "Verify registered M2 and UQ default JSON profiles", "nutmeg.cli.uq:check_defaults_main"),
    ("config-dump", "Resolve and print a YAML/JSON configuration file", "nutmeg.cli.main:config_dump_main"),
    ("log", "Inspect a training log CSV", "nutmeg.cli.main:log_main"),
)

_COMMAND_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Setup & Discovery", ("info", "banner", "models", "download")),
    ("Generation & Adaptation", ("sample", "adapt")),
    ("Data Conversion & HDF5 Tools", ("convert-gst", "convert-nuisflat", "build-shards", "h5-contract", "h5-explorer")),
    ("Training, Validation & UQ", ("train", "validate", "validate-matrix", "uq", "check-defaults")),
    ("Utilities", ("config-dump", "log")),
)


def _load_entrypoint(spec: str) -> Callable[[list[str] | None], int | None]:
    module_name, func_name = spec.split(":", 1)
    mod = __import__(module_name, fromlist=[func_name])
    return getattr(mod, func_name)


def _command_table() -> str:
    desc_map = {cmd: desc for cmd, desc, _ in _COMMAND_REGISTRY}
    width = max(len(cmd) for cmd, _, _ in _COMMAND_REGISTRY) + 2
    lines = ["Available commands (also available as nutmeg-<command>):"]
    for group_name, cmds in _COMMAND_GROUPS:
        lines.append("")
        lines.append(f"  {group_name}:")
        for cmd in cmds:
            lines.append(f"    {cmd:<{width}}{desc_map[cmd]}")
    lines.append("")
    lines.append("Run `nutmeg <command> --help` or `nutmeg help <command>` for detailed options.")
    lines.append(
        f"Banner options: `--no-banner`, `--banner {{{','.join(BANNER_STYLES)}}}`, or `NUTMEG_NO_BANNER=1`."
    )
    return "\n".join(lines)


def _build_top_parser(version: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nutmeg",
        description="NUTMEG — A Neural Neutrino Event Generator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_command_table(),
    )
    parser.add_argument("-V", "--version", action="version", version=f"NUTMEG {version}")
    parser.add_argument("--no-banner", action="store_true", help="Suppress the terminal chipmunk banner.")
    parser.add_argument(
        "--banner",
        choices=BANNER_STYLES,
        default="auto",
        help="Terminal chipmunk banner style.",
    )
    parser.add_argument("command", metavar="COMMAND", choices=[c for c, _, _ in _COMMAND_REGISTRY])
    return parser


def _unknown_command(cmd: str, cmd_map: Mapping[str, str]) -> int:
    print(f"nutmeg: unknown command {cmd!r}", file=sys.stderr)
    matches = difflib.get_close_matches(cmd, cmd_map.keys(), n=3, cutoff=0.5)
    if matches:
        print(f"Did you mean: {', '.join(matches)}?", file=sys.stderr)
    print(file=sys.stderr)
    print(_command_table(), file=sys.stderr)
    return 2


def _current_rank() -> int:
    try:
        return int(os.environ.get("RANK", "0") or 0)
    except ValueError:
        return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Unified entrypoint for ``nutmeg <command> [args...]``."""
    raw_args = list(sys.argv[1:] if argv is None else argv)
    args, banner_style, show_version, err = extract_global_flags(raw_args, allow_anywhere=True)

    if err is not None:
        print(f"nutmeg: error: {err}", file=sys.stderr)
        return 2

    version = get_version()
    rank = _current_rank()

    if not args and show_version:
        print(f"NUTMEG {version}")
        return 0

    is_top_help = (
        not args
        or args[0] in {"-h", "--help"}
        or (args[0] == "help" and (len(args) == 1 or args[1] in {"-h", "--help"}))
    )
    if is_top_help:
        if rank == 0 and banner_style != "none":
            banner = format_banner(style=banner_style, version=version, stream=sys.stdout)
            if banner:
                print(banner)
                print()
        _build_top_parser(version).print_help()
        return 0

    cmd_map = {cmd: spec for cmd, _, spec in _COMMAND_REGISTRY}
    if args[0] == "help":
        cmd = args[1]
        forwarded_args: list[str] = ["--help"]
    else:
        cmd = args[0]
        forwarded_args = args[1:]

    if cmd not in cmd_map:
        return _unknown_command(cmd, cmd_map)

    if show_version and not any(t in {"-h", "--help"} for t in forwarded_args):
        print(f"NUTMEG {version}")
        return 0

    # Display chipmunk banner on stderr before dispatching (unless suppressed or rank != 0)
    if (
        cmd != "banner"
        and banner_style != "none"
        and rank == 0
        and not should_suppress_banner(forwarded_args)
    ):
        print_banner(style=banner_style, version=version, stream=sys.stderr)

    fn = _load_entrypoint(cmd_map[cmd])
    prev_argv0 = sys.argv[0]
    try:
        sys.argv[0] = f"nutmeg {cmd}"
        rc = fn(forwarded_args)
        return 0 if rc is None else int(rc)
    finally:
        sys.argv[0] = prev_argv0


def info_main(argv: Sequence[str] | None = None) -> int:
    """Display runtime environment, hardware acceleration, and channel support."""
    clean_argv, prog, early_rc = prepare_subcommand_cli(argv, "info")
    if early_rc is not None:
        return early_rc

    parser = argparse.ArgumentParser(
        prog=prog,
        description="Inspect the local NUTMEG installation, PyTorch backend, and supported channels.",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    parser.add_argument(
        "--all-channels",
        action="store_true",
        help="List all 18 supported physics channels instead of a truncated summary.",
    )
    parser.add_argument(
        "--check-cuda",
        action="store_true",
        help="Run a representative CUDA kernel smoke test when CUDA is available.",
    )
    args = parser.parse_args(clean_argv)

    import torch

    from nutmeg.m2.channels import CHANNELS, NUISANCE_CHANNELS

    mps_available = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    cuda_available = bool(torch.cuda.is_available())
    devices = ["cpu"]
    if cuda_available:
        devices.insert(0, f"cuda ({torch.cuda.device_count()}x {torch.cuda.get_device_name(0)})")
    if mps_available:
        devices.insert(0, "mps (Apple Silicon, hybrid Metal NN + FP64 CPU closure)")

    payload: dict[str, object] = {
        "package": "nutmeg-generator",
        "version": get_version(),
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "torch": torch.__version__,
        "devices": devices,
        "recommended_device": "cuda" if cuda_available else "cpu",
        "standalone_runtime": True,
        "channels_total": len(CHANNELS),
        "default_channels": list(NUISANCE_CHANNELS),
        "github": "https://github.com/NUTMEG-Generator/nutmeg",
        "huggingface": "https://huggingface.co/NUTMEG-Generator",
    }
    if args.check_cuda:
        from nutmeg.utils.cuda_runtime import inspect_cuda_runtime

        cuda_rep = inspect_cuda_runtime(torch)
        payload["cuda_check"] = cuda_rep.to_dict() if hasattr(cuda_rep, "to_dict") else vars(cuda_rep)

    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    channels_list = list(NUISANCE_CHANNELS)
    if args.all_channels or len(channels_list) <= 6:
        channels_summary = ", ".join(channels_list)
    else:
        channels_summary = f"{', '.join(channels_list[:6])}, ..."

    print(f"NUTMEG version      : {payload['version']}")
    print(f"Python / OS         : {payload['python']} ({payload['platform']})")
    print(f"PyTorch             : {payload['torch']}")
    print(f"Available backends  : {', '.join(devices)}")
    print(f"Supported channels  : {len(channels_list)} default ({channels_summary})")
    if "cuda_check" in payload:
        print(f"CUDA runtime check  : {json.dumps(payload['cuda_check'])}")
    print(f"GitHub              : {payload['github']}")
    print(f"Model Hub           : {payload['huggingface']}")
    return 0


def config_dump_main(argv: Sequence[str] | None = None) -> int:
    """Resolve and display a YAML/JSON configuration."""
    from nutmeg.cli.config_dump import build_config_dump_parser, run_config_dump

    clean_argv, prog, early_rc = prepare_subcommand_cli(argv, "config-dump")
    if early_rc is not None:
        return early_rc

    build_config_dump_parser(prog=prog).parse_args(clean_argv)
    try:
        return int(run_config_dump(clean_argv, prog=prog) or 0)
    except Exception as exc:
        return print_cli_error(prog, exc)


def _build_log_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Pretty-print or follow a NUTMEG training_log.csv.",
    )
    parser.add_argument("path", nargs="?", help="training_log.csv path; defaults to the newest artifacts/*/diagnostics log")
    parser.add_argument("-f", "--follow", action="store_true", help="keep watching for appended rows")
    parser.add_argument("-n", "--last", type=int, default=20, help="number of most recent rows to show first; use 0 for all rows")
    parser.add_argument("--all", action="store_true", help="show every CSV column instead of the default training dashboard columns")
    parser.add_argument("--columns", help="comma-separated column list to show")
    parser.add_argument("--interval", type=float, default=2.0, help="seconds between checks in --follow mode")
    parser.add_argument("--speed-window", type=int, default=5, help="number of recent log updates to average for speed estimates")
    parser.add_argument("--width", type=int, help="render width; defaults to the current terminal width")
    return parser


def log_main(argv: Sequence[str] | None = None) -> int:
    """Inspect a NUTMEG training log CSV."""
    clean_argv, prog, early_rc = prepare_subcommand_cli(argv, "log")
    if early_rc is not None:
        return early_rc

    _build_log_parser(prog=prog).parse_args(clean_argv)
    try:
        from nutmeg.utils.log_view import main as _impl

        return int(_impl(clean_argv, prog=prog) or 0)
    except Exception as exc:
        return print_cli_error(prog, exc)


if __name__ == "__main__":
    raise SystemExit(main())
