"""Unified ``nutmeg`` CLI router and standalone utility commands."""
from __future__ import annotations

import argparse
import json
import platform
import sys
from importlib.metadata import PackageNotFoundError, distribution
from typing import Callable, Sequence

from nutmeg import __version__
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


def _load_entrypoint(spec: str) -> Callable[[list[str] | None], int | None]:
    module_name, func_name = spec.split(":", 1)
    mod = __import__(module_name, fromlist=[func_name])
    return getattr(mod, func_name)


def _strip_global_banner_flags(argv: Sequence[str]) -> tuple[list[str], str]:
    """Extract leading ``--no-banner`` / ``--banner=<style>`` flags."""
    remaining: list[str] = []
    style = "auto"
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--no-banner":
            style = "none"
            i += 1
            continue
        if tok.startswith("--banner="):
            style = tok.split("=", 1)[1]
            i += 1
            continue
        if tok == "--banner" and i + 1 < len(argv):
            style = argv[i + 1]
            i += 2
            continue
        remaining.extend(argv[i:])
        break
    return remaining, style


def _command_table() -> str:
    width = max(len(cmd) for cmd, _, _ in _COMMAND_REGISTRY) + 2
    lines = ["Available commands (also available as nutmeg-<command>):"]
    for cmd, desc, _ in _COMMAND_REGISTRY:
        lines.append(f"  {cmd:<{width}}{desc}")
    lines.append("")
    lines.append("Run `nutmeg <command> --help` for detailed options.")
    lines.append("Banner options: `--no-banner`, `--banner {auto,full,compact,ascii,plain,none}`, or `NUTMEG_NO_BANNER=1`.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Unified entrypoint for ``nutmeg <command> [args...]``."""
    raw_args = list(sys.argv[1:] if argv is None else argv)
    args, banner_style = _strip_global_banner_flags(raw_args)

    try:
        version = distribution("nutmeg-generator").version
    except PackageNotFoundError:
        version = __version__

    # Show banner on top-level help or bare `nutmeg`
    if not args or args[0] in {"-h", "--help"}:
        banner = format_banner(style=banner_style, version=version, stream=sys.stdout)
        if banner:
            print(banner)
            print()
        parser = argparse.ArgumentParser(
            prog="nutmeg",
            description="NUTMEG — A Neural Neutrino Event Generator",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog=_command_table(),
        )
        parser.add_argument("--version", action="version", version=f"NUTMEG {version}")
        parser.add_argument("--no-banner", action="store_true", help="Suppress the terminal chipmunk banner.")
        parser.add_argument(
            "--banner",
            choices=("auto", "full", "compact", "ascii", "plain", "none"),
            default="auto",
            help="Terminal chipmunk banner style.",
        )
        parser.add_argument("command", metavar="COMMAND", choices=[c for c, _, _ in _COMMAND_REGISTRY])
        parser.print_help()
        return 0

    if args[0] in {"-V", "--version"}:
        print(f"NUTMEG {version}")
        return 0

    cmd_map = {cmd: spec for cmd, _, spec in _COMMAND_REGISTRY}
    cmd = args[0]
    if cmd not in cmd_map:
        print(f"nutmeg: unknown command {cmd!r}\n", file=sys.stderr)
        print(_command_table(), file=sys.stderr)
        return 2

    # Display chipmunk banner on stderr before dispatching (unless command handles banner itself)
    if cmd != "banner" and banner_style != "none":
        print_banner(style=banner_style, version=version, stream=sys.stderr)

    fn = _load_entrypoint(cmd_map[cmd])
    prev_argv0 = sys.argv[0]
    try:
        sys.argv[0] = f"nutmeg {cmd}"
        rc = fn(args[1:])
        return 0 if rc is None else int(rc)
    finally:
        sys.argv[0] = prev_argv0


def info_main(argv: list[str] | None = None) -> int:
    """Display runtime environment, hardware acceleration, and channel support."""
    parser = argparse.ArgumentParser(
        prog="nutmeg info",
        description="Inspect the local NUTMEG installation, PyTorch backend, and supported channels.",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    args = parser.parse_args(argv)

    import torch

    import nutmeg._runtime  # noqa: F401
    from nutmeg.m2.channels import CHANNELS, NUISANCE_CHANNELS

    mps_available = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    cuda_available = bool(torch.cuda.is_available())
    devices = ["cpu"]
    if cuda_available:
        devices.insert(0, f"cuda ({torch.cuda.device_count()}x {torch.cuda.get_device_name(0)})")
    if mps_available:
        devices.insert(0, "mps (Apple Silicon, float32 only)")

    payload = {
        "package": "nutmeg-generator",
        "version": __version__,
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
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    print(f"NUTMEG version      : {payload['version']}")
    print(f"Python / OS         : {payload['python']} ({payload['platform']})")
    print(f"PyTorch             : {payload['torch']}")
    print(f"Available backends  : {', '.join(payload['devices'])}")
    print(f"Supported channels  : {len(NUISANCE_CHANNELS)} default ({', '.join(list(NUISANCE_CHANNELS)[:6])}, ...)")
    print(f"GitHub              : {payload['github']}")
    print(f"Model Hub           : {payload['huggingface']}")
    return 0


def config_dump_main(argv: list[str] | None = None) -> int:
    """Resolve and display a YAML/JSON configuration."""
    from nutmeg.utils.config import config_dump_main as _impl

    prev = sys.argv
    try:
        sys.argv = ["nutmeg config-dump", *(argv or [])]
        return int(_impl() or 0)
    finally:
        sys.argv = prev


def log_main(argv: list[str] | None = None) -> int:
    """Inspect a NUTMEG training log CSV."""
    from nutmeg.utils.log_view import main as _impl

    prev = sys.argv
    try:
        sys.argv = ["nutmeg log", *(argv or [])]
        return int(_impl() or 0)
    finally:
        sys.argv = prev
