"""Branded NUTMEG M2 multi-channel training CLI entrypoint."""
from __future__ import annotations

import os
import sys

from nutmeg.cli.banner import print_banner


def train_main(argv: list[str] | None = None) -> int:
    """Launch multi-channel NUTMEG M2 training (single device or torchrun DDP)."""
    rank = int(os.environ.get("RANK", "0"))
    if rank == 0 and sys.argv[0].endswith("nutmeg-train"):
        print_banner(stream=sys.stderr)

    import nutmeg._runtime  # noqa: F401
    from nutmeg.m2 import trainer

    args = list(sys.argv[1:] if argv is None else argv)
    prev = sys.argv
    try:
        sys.argv = ["nutmeg train", *args]
        trainer.main()
        return 0
    finally:
        sys.argv = prev
