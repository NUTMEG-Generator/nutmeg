"""Branded NUTMEG HDF5 contract, exploration, and shard-building CLI commands."""
from __future__ import annotations

import sys

from nutmeg.cli._scripts import load_repo_script
from nutmeg.cli.banner import print_banner


def h5_contract_main(argv: list[str] | None = None) -> int:
    """Inspect or validate a NUTMEG v2 HDF5 event shard contract."""
    if sys.argv[0].endswith("nutmeg-h5-contract"):
        print_banner(stream=sys.stderr)
    from nutmeg.data.h5_contract import main as _impl

    args = list(sys.argv[1:] if argv is None else argv)
    return int(_impl(args) or 0)


def h5_explorer_main(argv: list[str] | None = None) -> int:
    """Compute and cache physics observables from NUTMEG v2 HDF5 event shards."""
    if sys.argv[0].endswith("nutmeg-h5-explorer"):
        print_banner(stream=sys.stderr)
    from nutmeg.evaluation.h5_physics_explorer import main as _impl

    args = list(sys.argv[1:] if argv is None else argv)
    return int(_impl(args) or 0)


def build_shards_main(argv: list[str] | None = None) -> int:
    """Build multi-channel M2 training/validation shards and world registry."""
    if sys.argv[0].endswith("nutmeg-build-shards"):
        print_banner(stream=sys.stderr)
    _mod = load_repo_script("build_m2_multichan_shards")

    args = list(sys.argv[1:] if argv is None else argv)
    prev = sys.argv
    try:
        sys.argv = ["nutmeg build-shards", *args]
        return int(_mod.main() or 0)
    finally:
        sys.argv = prev
