"""Unified multi-channel M2 DDP trainer (facade over ``nutmeg.m2.training``)."""
from __future__ import annotations

from .training import *  # noqa: F403
from .training import main

if __name__ == "__main__":
    main()
