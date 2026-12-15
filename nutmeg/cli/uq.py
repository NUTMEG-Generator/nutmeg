"""Branded NUTMEG UQ (T1 x T2 / JVP release) and defaults-preflight CLI entrypoints (wheel-self-contained, <350 ms --help)."""
from __future__ import annotations

import argparse
import sys

from nutmeg.cli._common import prepare_subcommand_cli, print_cli_error
from nutmeg.cli.defaults_check import check_defaults_cli


def build_uq_parser(prog: str) -> argparse.ArgumentParser:
    from nutmeg.uq.release_pipeline import build_parser

    return build_parser(prog=prog)


def uq_main(argv: list[str] | None = None) -> int:
    """Run NUTMEG UQ JVP release and T1 x T2 uncertainty pipelines."""
    clean, prog, early_rc = prepare_subcommand_cli(argv, "uq")
    if early_rc is not None:
        return early_rc

    build_uq_parser(prog).parse_args(clean)

    prev = sys.argv
    try:
        from nutmeg.uq.release_pipeline import main as _uq_main

        sys.argv = [prog, *clean]
        return int(_uq_main(clean) or 0)
    except Exception as exc:
        return print_cli_error(prog, exc)
    finally:
        sys.argv = prev


def check_defaults_main(argv: list[str] | None = None) -> int:
    """Verify packaged NUTMEG M2 training, validation, inference, and UQ JSON default profiles."""
    clean, prog, early_rc = prepare_subcommand_cli(argv, "check-defaults")
    if early_rc is not None:
        return early_rc

    try:
        return int(check_defaults_cli(clean, prog) or 0)
    except Exception as exc:
        return print_cli_error(prog, exc)
