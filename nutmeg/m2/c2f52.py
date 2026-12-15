"""Backward-compatible shim exporting ``C2FHead`` for LoRA/UQ consumers."""
from __future__ import annotations

from .charts.c2f import C2FHead

__all__ = ["C2FHead"]
