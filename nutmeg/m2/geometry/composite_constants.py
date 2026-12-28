"""Single-source-of-truth constants for composite-object vocabulary and K91 composite split geometry."""
from __future__ import annotations

import json
from importlib import resources

# Term & rest-system kinds
K_MT: int = 0
K_OT: int = 1
K_MEM: int = 2
K_SOT: int = 3

REST_FREE: int = 0
REST_VARDEP: int = 1
REST_FIXED: int = 2

# Feature dimensions & caps
NT_ROW: int = 6
NSUB: int = 3
N_ROLE: int = 12
N_X: int = 8
N_GF: int = 6
N_PF: int = 6
OCAP: int = 3
MCAP: float = 1.0e9
NSP: int = 25

# Excess-mass window cap from packaged SIG65.json
DELTA: float = float(
    json.loads(
        resources.files("nutmeg.m2.reference").joinpath("SIG65.json").read_text(encoding="utf-8")
    )["delta"]
)

__all__ = [
    "DELTA",
    "K_MEM",
    "K_MT",
    "K_OT",
    "K_SOT",
    "MCAP",
    "NSUB",
    "NSP",
    "NT_ROW",
    "N_GF",
    "N_PF",
    "N_ROLE",
    "N_X",
    "OCAP",
    "REST_FIXED",
    "REST_FREE",
    "REST_VARDEP",
]
