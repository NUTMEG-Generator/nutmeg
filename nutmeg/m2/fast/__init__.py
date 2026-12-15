"""M2 fast training configuration, DDP flat-grad overlap, and K91 compile installers."""
from __future__ import annotations

from .config import M2FastConfig, load_defaults_json
from .k_fast import install_fast_k, install_fast_trunk90
from .trainer_fast import FastFlatGrad, configure_inductor

__all__ = [
    "FastFlatGrad",
    "M2FastConfig",
    "configure_inductor",
    "install_fast_k",
    "install_fast_trunk90",
    "load_defaults_json",
]
