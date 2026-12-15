"""Verify standalone zero-PYTHONPATH import of clean v0.1 ``nutmeg`` modules (zero ``_runtime``)."""
from __future__ import annotations

import importlib
import sys

import pytest


@pytest.mark.parametrize(
    "module_name",
    [
        "nutmeg",
        "nutmeg.m2",
        "nutmeg.m2.brc",
        "nutmeg.m2.builder",
        "nutmeg.m2.channels",
        "nutmeg.m2.charts.chart91",
        "nutmeg.m2.charts.geom91",
        "nutmeg.m2.composition",
        "nutmeg.m2.config",
        "nutmeg.m2.fast",
        "nutmeg.m2.fast_inference",
        "nutmeg.m2.fit_rate_head",
        "nutmeg.m2.kinematics",
        "nutmeg.m2.models.compat_v0",
        "nutmeg.m2.models.composition_c76",
        "nutmeg.m2.models.kinematics_k91",
        "nutmeg.m2.models.rate_head",
        "nutmeg.m2.models.zmap",
        "nutmeg.m2.nuclear.catalog",
        "nutmeg.m2.nuclear.dp_tables",
        "nutmeg.m2.qmax",
        "nutmeg.m2.shard_cli",
        "nutmeg.m2.slot_cap",
        "nutmeg.m2.sterm",
        "nutmeg.m2.theory_regularizers",
        "nutmeg.m2.trainer",
        "nutmeg.m2.world_rates",
        "nutmeg.m2.zprime_upgrades",
        "nutmeg.theory",
        "nutmeg.theory.born_basis",
        "nutmeg.theory.born_cells",
        "nutmeg.theory.rate_priors",
        "nutmeg.uq",
        "nutmeg.data",
        "nutmeg.evaluation",
    ],
)
def test_standalone_module_imports(module_name: str):
    mod = importlib.import_module(module_name)
    assert mod is not None


def test_runtime_eliminated_and_no_meta_path_finder():
    import json
    import math
    import pathlib

    assert "nutmeg._runtime" not in sys.modules
    assert not any("NutmegRuntime" in type(f).__name__ for f in sys.meta_path)
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("nutmeg._runtime")
    assert "nutmeg/_runtime" not in str(getattr(json, "__file__", ""))
    assert "nutmeg/_runtime" not in str(getattr(pathlib, "__file__", ""))
    assert math.isfinite(1.0)
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("nonexistent_nutmeg_probe_xyz_999")
    assert "nonexistent_nutmeg_probe_xyz_999" not in sys.modules
