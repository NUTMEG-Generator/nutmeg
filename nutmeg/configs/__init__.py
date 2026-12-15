"""Packaged runtime configuration profiles for NUTMEG v0.1 (`importlib.resources`)."""
from __future__ import annotations

import json
from importlib import resources
from pathlib import Path
from typing import Any

PROFILE_FILENAMES: dict[str, str] = {
    "m2-inference": "m2_multichan_inference_defaults.json",
    "m2_multichan_inference_defaults": "m2_multichan_inference_defaults.json",
    "m2_multichan_inference_defaults.json": "m2_multichan_inference_defaults.json",
    "m2-multichan-inference-v1": "m2_multichan_inference_defaults.json",
    "m2-train": "m2_train_fast_defaults.json",
    "m2_train_fast_defaults": "m2_train_fast_defaults.json",
    "m2_train_fast_defaults.json": "m2_train_fast_defaults.json",
    "m2-train-fast-v1": "m2_train_fast_defaults.json",
    "m2-val": "m2_validation_defaults.json",
    "m2_validation_defaults": "m2_validation_defaults.json",
    "m2_validation_defaults.json": "m2_validation_defaults.json",
    "m2-headline-validation-v1": "m2_validation_defaults.json",
    "uq-eval": "uq_eval_defaults.json",
    "eval": "uq_eval_defaults.json",
    "uq_eval_defaults": "uq_eval_defaults.json",
    "uq_eval_defaults.json": "uq_eval_defaults.json",
    "uq-eval-fast-v1": "uq_eval_defaults.json",
    "uq-solver": "uq_solver_defaults.json",
    "solver": "uq_solver_defaults.json",
    "uq_solver_defaults": "uq_solver_defaults.json",
    "uq_solver_defaults.json": "uq_solver_defaults.json",
    "uq-solver-fast-v1": "uq_solver_defaults.json",
}

REGISTERED_PROFILE_FILES: tuple[str, ...] = (
    "m2_multichan_inference_defaults.json",
    "m2_train_fast_defaults.json",
    "m2_validation_defaults.json",
    "uq_eval_defaults.json",
    "uq_solver_defaults.json",
)


def resolve_profile_filename(name: str) -> str:
    """Resolve a short alias, profile ID, or JSON filename to its packaged filename."""
    key = name.strip()
    if key in PROFILE_FILENAMES:
        return PROFILE_FILENAMES[key]
    lower = key.lower()
    if lower in PROFILE_FILENAMES:
        return PROFILE_FILENAMES[lower]
    raise KeyError(
        f"Unknown NUTMEG config profile {name!r}. "
        f"Registered profiles: {', '.join(REGISTERED_PROFILE_FILES)}"
    )


def load_profile(name_or_path: str | Path) -> dict[str, Any]:
    """Load a packaged NUTMEG JSON profile by name/alias or from an explicit filesystem path."""
    if isinstance(name_or_path, Path):
        return json.loads(name_or_path.read_text(encoding="utf-8"))
    cand = Path(name_or_path)
    if cand.is_file():
        return json.loads(cand.read_text(encoding="utf-8"))
    filename = resolve_profile_filename(str(name_or_path))
    ref = resources.files("nutmeg.configs").joinpath(filename)
    return json.loads(ref.read_text(encoding="utf-8"))


def list_profiles() -> list[str]:
    """Return all packaged JSON profile filenames in deterministic order."""
    return list(REGISTERED_PROFILE_FILES)


__all__ = [
    "PROFILE_FILENAMES",
    "REGISTERED_PROFILE_FILES",
    "list_profiles",
    "load_profile",
    "resolve_profile_filename",
]
