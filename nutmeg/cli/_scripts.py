"""Helpers for locating and loading repository helper scripts from CLI commands."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import ModuleType


def load_repo_script(module_name: str) -> ModuleType:
    """Import ``scripts.<module_name>`` from an editable install or cloned repo tree."""
    rel = Path("scripts") / f"{module_name}.py"
    candidates = [Path(__file__).resolve().parents[2], Path.cwd(), *Path.cwd().parents]
    seen: set[Path] = set()
    for root in candidates:
        resolved = root.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if (resolved / rel).is_file():
            root_str = str(resolved)
            if root_str not in sys.path:
                sys.path.insert(0, root_str)
            return importlib.import_module(f"scripts.{module_name}")

    raise FileNotFoundError(
        f"Could not locate {rel}. Run from inside a cloned NUTMEG repository "
        f"or use an editable install (`pip install -e .`)."
    )
