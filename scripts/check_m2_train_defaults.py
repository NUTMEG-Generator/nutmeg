#!/usr/bin/env python3
"""Preflight & configuration checker for M2 training speed optimizations (m2_train_fast).

Examples:
    uv run python scripts/check_m2_train_defaults.py --tier exact
    uv run python scripts/check_m2_train_defaults.py --tier bf16 --print-env
    uv run python scripts/check_m2_train_defaults.py --trainer /path/to/trainzp_m2.py --strict
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nutmeg.m2.fast.config import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    M2FastConfig,
    load_defaults_json,
)
from nutmeg.m2.fast.trainer_fast import patch_trainzp_m2_source  # noqa: E402


def _env_exports_for_tier(tier: str, cfg: M2FastConfig) -> dict[str, str]:
    out = {
        "M2_FAST_TIER": tier,
        "SC_TF32": "1",
        "SC_BF16": "0",
        "SC_COMPILE": "1",
        "SC_ZP_WARMUP_VAL": "0",
        "SC_ZP_WARMUP_COMPILE": "0",
        "SC_ZP_WARMUP_FIRST": "1",
        "TORCHINDUCTOR_FX_GRAPH_CACHE": "1" if cfg.inductor_fx_cache else "0",
        "TORCHINDUCTOR_AUTOGRAD_CACHE": "1" if cfg.inductor_fx_cache else "0",
    }
    if tier == "off":
        out["SC_ZP_WARMUP_VAL"] = "1"
    return out


def run_preflight(
    *,
    tier: str | None = None,
    defaults_path: Path = DEFAULT_CONFIG_PATH,
    trainer_path: Path | None = None,
) -> dict:
    effective_tier = (tier or os.environ.get("M2_FAST_TIER", "exact")).strip().lower()
    cfg = M2FastConfig.for_tier(effective_tier) if tier is not None else M2FastConfig.from_env(effective_tier)
    defaults = load_defaults_json(defaults_path)

    warnings: list[str] = []
    errors: list[str] = []

    if os.environ.get("SC_BF16", "0") == "1" and cfg.tier in ("exact", "bf16"):
        warnings.append(
            "SC_BF16=1 enables blanket BF16 autocast over geometry/charts/losses; "
            "set SC_BF16=0 and use M2_FAST_TIER=bf16 for selective Tensor-Core-only BF16."
        )
    if cfg.bf16_k_heads:
        warnings.append(
            "M2_FAST_BF16_K_HEADS=1 is enabled; benchmarks showed +37 ms/step regression "
            "and 0.34 nat max row diff across the 14 tiny K head MLPs. Keep it 0."
        )
    if cfg.tier != "off" and os.environ.get("SC_ZP_CANON", "1") == "0" and cfg.single_canon_build:
        warnings.append("SC_ZP_CANON=0 disables canonical build; single_canon_build will auto-bypass.")

    runtime = {"python": sys.version.split()[0]}
    try:
        import torch

        runtime["torch"] = torch.__version__
        runtime["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            runtime["gpu_count"] = int(torch.cuda.device_count())
            runtime["gpu_0"] = torch.cuda.get_device_name(0)
            runtime["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
            if cfg.tier == "bf16" and not runtime["bf16_supported"]:
                errors.append("M2_FAST_TIER=bf16 requested but GPU does not report BF16 support.")
    except Exception as exc:
        warnings.append(f"Could not inspect torch runtime: {exc}")

    trainer_check = None
    if trainer_path is not None:
        if not trainer_path.is_file():
            errors.append(f"Trainer script not found: {trainer_path}")
        else:
            src = trainer_path.read_text(encoding="utf-8")
            try:
                patched = patch_trainzp_m2_source(src, cfg)
                compile(patched, str(trainer_path) + " [m2_train_fast_check]", "exec")
                trainer_check = {
                    "path": str(trainer_path),
                    "patched_ok": True,
                    "bytes_in": len(src),
                    "bytes_out": len(patched),
                }
            except Exception as exc:
                errors.append(f"Trainer patch check failed: {exc}")
                trainer_check = {"path": str(trainer_path), "patched_ok": False, "error": str(exc)}

    return {
        "ok": len(errors) == 0,
        "tier": cfg.tier,
        "config": cfg.to_dict(),
        "recommended_env": _env_exports_for_tier(cfg.tier, cfg),
        "defaults_file": str(defaults_path),
        "defaults_loaded": bool(defaults),
        "runtime": runtime,
        "trainer_check": trainer_check,
        "warnings": warnings,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check M2 training speed optimization defaults and environment.")
    ap.add_argument("--tier", choices=("off", "exact", "bf16"), default=None, help="Optimization tier to inspect.")
    ap.add_argument("--defaults", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to m2_train_fast_defaults.json.")
    ap.add_argument("--trainer", type=Path, default=None, help="Optional trainzp_m2.py path to verify patch anchors.")
    ap.add_argument("--print-env", action="store_true", help="Print shell export commands for the selected tier.")
    ap.add_argument("--json", action="store_true", help="Emit JSON report.")
    ap.add_argument("--strict", action="store_true", help="Exit non-zero if any warnings or errors are present.")
    args = ap.parse_args(argv)

    report = run_preflight(tier=args.tier, defaults_path=args.defaults, trainer_path=args.trainer)

    if args.print_env:
        for k, v in report["recommended_env"].items():
            print(f"export {k}={v}")
        return 0 if report["ok"] else 1

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"M2 Fast Training Preflight (tier={report['tier']})")
        print(f"  status: {'OK' if report['ok'] else 'FAILED'}")
        print(f"  runtime: {json.dumps(report['runtime'])}")
        print(f"  defaults_file: {report['defaults_file']} (loaded={report['defaults_loaded']})")
        if report["trainer_check"] is not None:
            print(f"  trainer_check: {json.dumps(report['trainer_check'])}")
        if report["warnings"]:
            print("  warnings:")
            for w in report["warnings"]:
                print(f"    - {w}")
        if report["errors"]:
            print("  errors:")
            for e in report["errors"]:
                print(f"    - {e}")

    if not report["ok"]:
        return 1
    if args.strict and report["warnings"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
