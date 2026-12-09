"""Branded NUTMEG UQ (T1 x T2 / JVP release) and defaults-preflight CLI entrypoints."""
from __future__ import annotations

import argparse
import sys

from nutmeg.cli._scripts import load_repo_script
from nutmeg.cli.banner import print_banner


def uq_main(argv: list[str] | None = None) -> int:
    """Run NUTMEG UQ JVP release and T1 x T2 uncertainty pipelines."""
    if sys.argv[0].endswith("nutmeg-uq"):
        print_banner(stream=sys.stderr)
    import nutmeg._runtime  # noqa: F401
    _mod = load_repo_script("run_uq_jvp_release_pipeline")

    args = list(sys.argv[1:] if argv is None else argv)
    prev = sys.argv
    try:
        sys.argv = ["nutmeg uq", *args]
        return int(_mod.main() or 0)
    finally:
        sys.argv = prev


def check_defaults_main(argv: list[str] | None = None) -> int:
    """Verify registered M2 training, validation, and UQ JSON default profiles."""
    if sys.argv[0].endswith("nutmeg-check-defaults"):
        print_banner(stream=sys.stderr)
    parser = argparse.ArgumentParser(
        prog="nutmeg check-defaults",
        description="Preflight registered NUTMEG M2 and UQ default JSON profiles.",
    )
    parser.add_argument(
        "suite",
        choices=("m2-train", "m2-val", "uq"),
        help="Default profile suite to check.",
    )
    args, rest = parser.parse_known_args(argv)
    prev = sys.argv
    try:
        if args.suite == "m2-train":
            mod = load_repo_script("check_m2_train_defaults")

            sys.argv = ["nutmeg check-defaults m2-train", *rest]
            return int(mod.main() or 0)
        if args.suite == "m2-val":
            mod = load_repo_script("check_m2_validation_settings")

            sys.argv = ["nutmeg check-defaults m2-val", *rest]
            return int(mod.main() or 0)
        mod = load_repo_script("check_uq_defaults")

        sys.argv = ["nutmeg check-defaults uq", *rest]
        return int(mod.main() or 0)
    finally:
        sys.argv = prev
