"""NUTMEG house plot style and validation figure helpers (lazy matplotlib loading)."""
from __future__ import annotations

import importlib
from typing import Any

PALETTE: tuple[str, ...] = ("#4059AD", "#C25576", "#BA7D0E", "#0B8A76")

_STYLE_EXPORTS = {
    "diverging_cmap",
    "gvae_diverging_cmap",
    "gvae_rc",
    "gvae_sequential_cmap",
    "nutmeg_diverging_cmap",
    "nutmeg_rc",
    "nutmeg_sequential_cmap",
    "sequential_cmap",
    "style_context",
    "theme_colors",
    "use_style",
}

__all__ = [
    "PALETTE",
    "diverging_cmap",
    "gvae_diverging_cmap",
    "gvae_rc",
    "gvae_sequential_cmap",
    "nutmeg_diverging_cmap",
    "nutmeg_rc",
    "nutmeg_sequential_cmap",
    "sequential_cmap",
    "style_context",
    "theme_colors",
    "use_style",
]


def __getattr__(name: str) -> Any:
    if name in _STYLE_EXPORTS:
        style = importlib.import_module("nutmeg.plotting.style")
        return getattr(style, name)
    if name == "validation":
        return importlib.import_module("nutmeg.plotting.validation")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | {"validation"})
