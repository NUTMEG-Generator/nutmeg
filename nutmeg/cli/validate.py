"""Branded NUTMEG physics validation CLI entrypoints."""
from __future__ import annotations

import sys

from nutmeg.cli.banner import print_banner


def validate_main(argv: list[str] | None = None) -> int:
    """Run high-statistics multi-channel physics validation and generate master_plots.pdf."""
    if sys.argv[0].endswith("nutmeg-validate"):
        print_banner(stream=sys.stderr)
    import nutmeg._runtime  # noqa: F401
    from nutmeg.evaluation import m2_physics_validation

    args = list(sys.argv[1:] if argv is None else argv)
    prev = sys.argv
    try:
        sys.argv = ["nutmeg validate", *args]
        m2_physics_validation.main()
        return 0
    finally:
        sys.argv = prev


def validate_matrix_main(argv: list[str] | None = None) -> int:
    """Run the full multi-channel validation matrix across channels and worlds."""
    if sys.argv[0].endswith("nutmeg-validate-matrix"):
        print_banner(stream=sys.stderr)
    import nutmeg._runtime  # noqa: F401
    from nutmeg.evaluation import m2_full_matrix

    args = list(sys.argv[1:] if argv is None else argv)
    prev = sys.argv
    try:
        sys.argv = ["nutmeg validate-matrix", *args]
        m2_full_matrix.main()
        return 0
    finally:
        sys.argv = prev
