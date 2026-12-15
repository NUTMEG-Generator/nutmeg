"""Backward-compatible shim exporting ``RMSInLinear``, ``wd_params``, and ``aux_cos``."""
from __future__ import annotations

import math

import torch.nn as nn

from .models.kinematics_k91 import RMSInLinear


def wd_params(mdl: nn.Module, mods: tuple[str, ...]) -> list[tuple[str, nn.Parameter]]:
    """Return weight matrices (dim >= 2, excluding embeddings) of the named top-level submodules."""
    emb = {id(m.weight) for m in mdl.modules() if isinstance(m, nn.Embedding)}
    return [
        (n, p)
        for n, p in mdl.named_parameters()
        if n.split(".")[0] in mods and p.dim() >= 2 and id(p) not in emb
    ]


def aux_cos(p: float, aux_lambda: float = 0.3, end: float = 0.3) -> float:
    """Cosine decay schedule for auxiliary loss weight."""
    return aux_lambda * 0.5 * (1.0 + math.cos(math.pi * p / end)) if p < end else 0.0


__all__ = ["RMSInLinear", "aux_cos", "wd_params"]
