"""Branded NUTMEG data-conversion CLIs for GENIE GST and NUISANCE flat ROOT files (<350 ms --help)."""
from __future__ import annotations

import argparse
import sys

from nutmeg.cli._common import normalize_flag_aliases, prepare_subcommand_cli, print_cli_error

_CONVERT_ALIASES: dict[str, str] = {
    "--data-dir": "--input-dir",
    "--out-dir": "--output-dir",
    "--outdir": "--output-dir",
    "--out": "--output-dir",
    "-o": "--output-dir",
}


def _has_flag(args: list[str], flag: str) -> bool:
    before_dd = args[: args.index("--")] if "--" in args else args
    return any(tok == flag or tok.startswith(f"{flag}=") for tok in before_dd)


def build_convert_parser(prog: str, flavor: str) -> argparse.ArgumentParser:
    if flavor == "gst":
        description = "Convert GENIE GST ROOT files (*.gst.root) into schema-compatible NUTMEG v2 HDF5 shards."
        epilog = (
            "Examples:\n"
            f"  {prog} --input-dir /path/to/gst_root --output-dir /path/to/h5_shards --prefix numu_ar40\n"
            f"  {prog} --input-dir /path/to/gst_root --output-dir /path/to/h5_shards --workers 8 --dry-run"
        )
    else:
        description = (
            "Convert NUISANCE flat ROOT trees (*_NUISFLAT.root; NuWro, NEUT, GiBUU, GENIE) "
            "into schema-compatible NUTMEG v2 HDF5 shards."
        )
        epilog = (
            "Examples:\n"
            f"  {prog} --input-dir /path/to/nuisflat_root --output-dir /path/to/h5_shards --prefix nuwro_ar40\n"
            f"  {prog} --input-dir /path/to/nuisflat_root --output-dir /path/to/h5_shards --nuisflat-rate auto --workers 8"
        )

    parser = argparse.ArgumentParser(
        prog=prog,
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=epilog,
    )
    g_input = parser.add_argument_group("Input & Format")
    g_input.add_argument("--input-dir", "--data-dir", dest="input_dir", required=True, help="Directory containing input ROOT files.")
    g_input.add_argument("--input-format", choices=("gst", "nuisflat"), default=flavor, help="Input ROOT tree flavor.")
    g_input.add_argument("--input-recursive", action=argparse.BooleanOptionalAction, default=None, help="Search --input-dir recursively.")
    g_input.add_argument("--nuisflat-config", help="Override NUISANCE configuration name inferred from paths.")
    g_input.add_argument("--nuisflat-piece-entries", type=int, default=250_000, help="NUISFLAT chunk size per worker task.")
    g_input.add_argument("--nuisflat-rate", choices=("auto", "on", "off"), default="auto", help="Build /rate contract from NUISANCE fScaleFactor.")
    g_input.add_argument("--nuisflat-allow-target-mismatch", action="store_true", help="Permit per-event (A, Z) vs filename mismatch.")
    g_input.add_argument("--exclude-projectile-energy-ranges-GeV", default="auto", help="Drop rows in closed true-energy ranges, e.g. '9:10'.")
    g_input.add_argument("--projectile-energy-ranges-GeV", help="Keep only rows inside closed energy ranges, e.g. '0:9'.")
    g_input.add_argument("--assume-events-per-file", type=int, help="Assume fixed events per GST file without pre-counting.")
    g_input.add_argument("--max-files", type=int, help="Use only the first N sorted files.")

    g_output = parser.add_argument_group("Output & Sharding")
    g_output.add_argument(
        "--output-dir",
        "--out-dir",
        "--outdir",
        "--out",
        "-o",
        dest="output_dir",
        required=True,
        help="Directory where split shard folders and manifest are written.",
    )
    g_output.add_argument("--artifact-dir", help="Optional artifact directory for vocabulary JSON files.")
    g_output.add_argument("--prefix", default="nutmeg_v2_shard", help="Filename prefix for written HDF5 shards.")
    g_output.add_argument("--target-events-per-shard", type=int, default=1_000_000, help="Target event count per output HDF5 shard.")
    g_output.add_argument("--split-mode", choices=("auto", "event", "file"), default="auto", help="Event-level or file-level train/val/test split.")
    g_output.add_argument("--seed", type=int, default=12345, help="Deterministic PRNG seed for splitting.")
    g_output.add_argument("--train-fraction", type=float, default=0.90, help="Fraction assigned to train split.")
    g_output.add_argument("--val-fraction", type=float, default=0.05, help="Fraction assigned to val split.")
    g_output.add_argument("--compression", default="lzf", help="HDF5 compression filter name or 'none'.")
    g_output.add_argument("--h5-shuffle", action=argparse.BooleanOptionalAction, default=True, help="Enable HDF5 shuffle filter.")
    g_output.add_argument("--only-shard", help="Only write one planned shard, e.g. train:4.")
    g_output.add_argument("--source-file-list", help="Text file listing exact input ROOT files for this shard.")
    g_output.add_argument("--source-split", choices=("train", "val", "test", "audit"), help="Split name for --source-file-list mode.")
    g_output.add_argument("--source-index", type=int, help="Shard index for --source-file-list mode.")
    g_output.add_argument("--skip-artifacts", action="store_true", help="Do not write optional legacy vocabulary artifact JSONs.")

    g_physics = parser.add_argument_group("Physics & Particle Contract")
    g_physics.add_argument("--max-final-particles", type=int, default=32, help="Maximum final-state particle slot capacity per event.")
    g_physics.add_argument("--rare-particle-min-count", type=int, default=1000)
    g_physics.add_argument("--map-rare-particles-to-other", action=argparse.BooleanOptionalAction, default=True)
    g_physics.add_argument("--particle-contract-version", choices=("1.0.0", "2.0.0"), default="2.0.0", help="HDF5 contract schema version.")
    g_physics.add_argument("--target-recoil-policy", default="auto", help="Coherent target-ion recoil policy.")
    g_physics.add_argument("--include-truth-only", "--include-pre-fsi", dest="include_pre_fsi", action=argparse.BooleanOptionalAction, default=None)
    g_physics.add_argument("--particle-property-overrides", help="JSON overrides for custom unregistered PDGs.")
    g_physics.add_argument("--allowed-final-species-path", help="Optional allowed_final_species.json path.")
    g_physics.add_argument("--rate-campaign-spec", help="Explicit JSON/YAML rate campaign spec.")
    g_physics.add_argument("--selection-conditions-json", help="JSON file or inline JSON describing event selection support.")
    g_physics.add_argument("--allow-missing-generator-weight", action="store_true")

    g_exec = parser.add_argument_group("Parallelism & Execution")
    g_exec.add_argument("--workers", type=int, default=4, help="Parallel workers for ROOT reads/conversion.")
    g_exec.add_argument("--source-validation", choices=("convert", "metadata"), default="convert")
    g_exec.add_argument("--rate-validation", choices=("structural", "full"), default="structural")
    g_exec.add_argument("--write-batch-files", type=int, default=1)
    g_exec.add_argument("--write-batch-bytes", default="0")
    g_exec.add_argument("--dry-run", action="store_true", help="Plan shards without writing HDF5 data.")
    g_exec.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True, help="Skip already-completed shards.")
    g_exec.add_argument("--retry-transient-errors", type=int, default=0)
    g_exec.add_argument("--quiet", action="store_true")
    return parser


def _run_gst_shards(argv: list[str], prog: str, flavor: str) -> int:
    build_convert_parser(prog, flavor).parse_args(argv)
    normalized = normalize_flag_aliases(argv, _CONVERT_ALIASES)
    if not _has_flag(normalized, "--input-format"):
        normalized = ["--input-format", flavor, *normalized]

    prev_argv = sys.argv
    try:
        from nutmeg.data import gst_shards

        sys.argv = [prog, *normalized]
        gst_shards.main(argv=normalized, prog=prog, flavor=flavor)
        return 0
    except Exception as exc:
        return print_cli_error(prog, exc)
    finally:
        sys.argv = prev_argv


def convert_gst_main(argv: list[str] | None = None) -> int:
    """Convert GENIE GST ROOT files (``*.gst.root``) into NUTMEG v2 HDF5 shards."""
    clean, prog, early_rc = prepare_subcommand_cli(argv, "convert-gst")
    if early_rc is not None:
        return early_rc
    return _run_gst_shards(clean, prog, "gst")


def convert_nuisflat_main(argv: list[str] | None = None) -> int:
    """Convert NUISANCE flat ROOT trees (NuWro, NEUT, GiBUU, GENIE) into NUTMEG v2 HDF5 shards."""
    clean, prog, early_rc = prepare_subcommand_cli(argv, "convert-nuisflat")
    if early_rc is not None:
        return early_rc
    return _run_gst_shards(clean, prog, "nuisflat")
