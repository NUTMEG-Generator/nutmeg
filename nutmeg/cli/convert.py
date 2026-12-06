"""Branded NUTMEG data-conversion CLIs for GENIE GST and NUISANCE flat ROOT files."""
from __future__ import annotations

import sys

from nutmeg.cli.banner import print_banner


def _run_gst_shards(argv: list[str], prog: str) -> int:
    from nutmeg.data import gst_shards

    prev_argv = sys.argv
    try:
        sys.argv = [prog, *argv]
        gst_shards.main()
        return 0
    finally:
        sys.argv = prev_argv


def convert_gst_main(argv: list[str] | None = None) -> int:
    """Convert GENIE GST ROOT files (``*.gst.root``) into NUTMEG v2 HDF5 shards."""
    if sys.argv[0].endswith("nutmeg-convert-gst"):
        print_banner(stream=sys.stderr)
    args = list(sys.argv[1:] if argv is None else argv)
    if "--input-format" not in args and "-h" not in args and "--help" not in args:
        args = ["--input-format", "gst", *args]
    return _run_gst_shards(args, "nutmeg convert-gst")


def convert_nuisflat_main(argv: list[str] | None = None) -> int:
    """Convert NUISANCE flat ROOT trees (NuWro, NEUT, GiBUU, GENIE) into NUTMEG v2 HDF5 shards."""
    if sys.argv[0].endswith("nutmeg-convert-nuisflat"):
        print_banner(stream=sys.stderr)
    args = list(sys.argv[1:] if argv is None else argv)
    if "--input-format" not in args and "-h" not in args and "--help" not in args:
        args = ["--input-format", "nuisflat", *args]
    return _run_gst_shards(args, "nutmeg convert-nuisflat")
