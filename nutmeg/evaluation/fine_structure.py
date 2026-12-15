"""Compatibility re-export of :mod:`nutmeg.observables.fine_structure`."""
from __future__ import annotations

from typing import Any

from nutmeg.observables import fine_structure as _fs

globals().update({key: value for key, value in vars(_fs).items() if not key.startswith("__")})


def __getattr__(name: str) -> Any:
    return getattr(_fs, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_fs)))
