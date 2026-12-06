"""Verify standalone zero-PYTHONPATH import of the vendored ``nutmeg._runtime`` kernels."""
from __future__ import annotations

import importlib
import sys

import pytest


@pytest.mark.parametrize(
    "module_name",
    [
        "nutmeg",
        "nutmeg._runtime",
        "nutmeg.m2",
        "nutmeg.m2.channels",
        "nutmeg.m2.composition",
        "nutmeg.m2.trainer",
        "nutmeg.m2.fast",
        "nutmeg.theory",
        "nutmeg.uq",
        "nutmeg.data",
        "nutmeg.evaluation",
        "topo76",
        "bld65",
        "stab70",
        "eval24",
        "k91",
        "sampler91",
        "chart91",
        "geom91",
        "zp.zmap",
        "open_remnant91.composition",
        "open_remnant91.fast_completion",
        "night_draws.exact_topology",
    ],
)
def test_standalone_module_imports(module_name: str):
    mod = importlib.import_module(module_name)
    assert mod is not None


def test_runtime_finder_does_not_shadow_stdlib():
    import json
    import math
    import pathlib

    assert "nutmeg/_runtime" not in str(getattr(json, "__file__", ""))
    assert "nutmeg/_runtime" not in str(getattr(pathlib, "__file__", ""))
    assert math.isfinite(1.0)
    # Standard missing module still raises normal ModuleNotFoundError
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("nonexistent_nutmeg_probe_xyz_999")
    assert "nonexistent_nutmeg_probe_xyz_999" not in sys.modules
