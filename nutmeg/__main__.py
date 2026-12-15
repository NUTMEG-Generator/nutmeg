"""Allow invoking the NUTMEG CLI via ``python -m nutmeg``."""
from __future__ import annotations

from nutmeg.cli.main import main

if __name__ == "__main__":
    raise SystemExit(main())
