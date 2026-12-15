"""Wheel-self-contained validator and preflight checker for packaged NUTMEG default JSON profiles."""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from nutmeg.configs import list_profiles, load_profile, resolve_profile_filename

_DEFAULT_SUITES: tuple[str, ...] = ("m2-train", "m2-val", "m2-inference", "uq")


def validate_profile_record(record: Mapping[str, Any], profile: Mapping[str, Any]) -> None:
    """Verify a resolved run record against a packaged NUTMEG default profile and explicit override ledger."""
    expected_id = profile.get("profile") or profile.get("profile_name")
    actual_id = record.get("profile") or record.get("profile_name")
    if actual_id != expected_id:
        raise ValueError(f"Expected profile {expected_id!r}, got {actual_id!r}")

    defaults = profile.get("settings")
    settings = record.get("settings")
    if not isinstance(defaults, Mapping) or not isinstance(settings, Mapping):
        raise ValueError("Both profile and record must contain a 'settings' mapping")
    if set(defaults.keys()) != set(settings.keys()):
        raise ValueError(f"Missing or unknown settings: {sorted(set(defaults.keys()) ^ set(settings.keys()))}")

    overrides = record.get("overrides", {})
    if not isinstance(overrides, Mapping):
        raise ValueError("Record 'overrides' must be a mapping")
    changed = {key for key in defaults if settings[key] != defaults[key]}
    if set(overrides.keys()) != changed:
        raise ValueError(f"Missing or stale overrides: {sorted(changed ^ set(overrides.keys()))}")

    for key, default_val in defaults.items():
        value = settings[key]
        if key == "cache_gb":
            is_num = isinstance(value, (int, float)) and not isinstance(value, bool)
            if not (isinstance(value, str) or is_num):
                raise ValueError(f"Invalid type for {key}: {type(value).__name__}")
        elif type(value) is not type(default_val):
            raise ValueError(
                f"Invalid type for {key}: expected {type(default_val).__name__}, got {type(value).__name__}"
            )
        if key in changed:
            entry = overrides[key]
            if not isinstance(entry, Mapping):
                raise ValueError(f"Override for {key} must be a mapping")
            if entry.get("from") != default_val or entry.get("to") != value:
                raise ValueError(f"Override values for {key} differ from the profile or resolved run")
            for field in ("scope", "reason"):
                val_str = entry.get(field)
                if not isinstance(val_str, str) or not val_str.strip():
                    raise ValueError(f"Override for {key} needs a non-empty {field}")


# Backward-compatible alias matching check_m2_validation_settings.check / check_uq_defaults.check
check = validate_profile_record


def _env_exports_for_tier(tier: str, tier_cfg: Mapping[str, Any]) -> dict[str, str]:
    inductor_cache = bool(tier_cfg.get("inductor_fx_cache", tier != "off"))
    return {
        "M2_FAST_TIER": tier,
        "SC_TF32": "1",
        "SC_BF16": "0",
        "SC_COMPILE": "0" if tier == "off" else "1",
        "TORCHINDUCTOR_FX_GRAPH_CACHE": "1" if inductor_cache else "0",
        "TORCHINDUCTOR_AUTOGRAD_CACHE": "1" if inductor_cache else "0",
    }


def run_m2_train_preflight(
    *,
    tier: str | None = None,
    defaults_path: Path | None = None,
    inspect_torch: bool = True,
) -> dict[str, Any]:
    """Inspect M2 fast training tier settings and optional local PyTorch/CUDA runtime."""
    effective_tier = (tier or os.environ.get("M2_FAST_TIER", "exact")).strip().lower()
    defaults = load_profile(defaults_path if defaults_path is not None else "m2_train_fast_defaults.json")
    tiers = defaults.get("tiers", {})
    if effective_tier not in tiers:
        raise ValueError(f"Unsupported M2 fast tier {effective_tier!r}; choose from {sorted(tiers)}")
    tier_cfg = dict(tiers[effective_tier])

    # Apply M2_FAST_BF16_K_HEADS env override if explicitly set
    if os.environ.get("M2_FAST_BF16_K_HEADS", "0").strip() == "1":
        tier_cfg["bf16_k_heads"] = True

    warnings: list[str] = []
    errors: list[str] = []

    if os.environ.get("SC_BF16", "0") == "1" and effective_tier in ("exact", "bf16"):
        warnings.append(
            "SC_BF16=1 enables blanket BF16 autocast over geometry/charts/losses; "
            "set SC_BF16=0 and use M2_FAST_TIER=bf16 for selective Tensor-Core-only BF16."
        )
    if tier_cfg.get("bf16_k_heads"):
        warnings.append(
            "M2_FAST_BF16_K_HEADS=1 is enabled; keep small K density heads in FP32 and use M2_FAST_TIER=bf16."
        )

    runtime: dict[str, Any] = {"python": sys.version.split()[0]}
    if inspect_torch:
        try:
            import torch

            runtime["torch"] = torch.__version__
            runtime["cuda_available"] = bool(torch.cuda.is_available())
            if torch.cuda.is_available():
                runtime["gpu_count"] = int(torch.cuda.device_count())
                runtime["gpu_0"] = torch.cuda.get_device_name(0)
                runtime["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
                if effective_tier == "bf16" and not runtime["bf16_supported"]:
                    errors.append("M2_FAST_TIER=bf16 requested but GPU does not report BF16 support.")
        except Exception as exc:
            warnings.append(f"Could not inspect torch runtime: {exc}")

    defaults_label = (
        str(defaults_path)
        if defaults_path is not None
        else f"nutmeg.configs:{resolve_profile_filename('m2-train')}"
    )
    return {
        "ok": len(errors) == 0,
        "profile": defaults.get("profile", "m2-train-fast-v1"),
        "tier": effective_tier,
        "config": tier_cfg,
        "recommended_env": _env_exports_for_tier(effective_tier, tier_cfg),
        "defaults_file": defaults_label,
        "defaults_loaded": bool(defaults),
        "runtime": runtime,
        "warnings": warnings,
        "errors": errors,
    }


def _run_m2_train_cli(argv: Sequence[str], prog: str) -> int:
    ap = argparse.ArgumentParser(
        prog=prog,
        description="Check packaged NUTMEG M2 training speed optimization defaults and environment.",
    )
    ap.add_argument("--tier", choices=("off", "exact", "bf16"), default=None, help="Optimization tier to inspect.")
    ap.add_argument("--defaults", type=Path, default=None, help="Optional override path to m2_train_fast_defaults.json.")
    ap.add_argument("--print-profile", action="store_true", help="Print the packaged m2-train JSON profile and exit.")
    ap.add_argument("--print-env", action="store_true", help="Print shell export commands for the selected tier.")
    ap.add_argument("--json", action="store_true", help="Emit JSON report.")
    ap.add_argument("--strict", action="store_true", help="Exit non-zero if any warnings or errors are present.")
    args = ap.parse_args(list(argv))

    if args.print_profile:
        prof = load_profile(args.defaults if args.defaults is not None else "m2-train")
        print(json.dumps(prof, indent=2))
        return 0

    report = run_m2_train_preflight(
        tier=args.tier,
        defaults_path=args.defaults,
        inspect_torch=not args.print_env,
    )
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


def _run_record_suite_cli(argv: Sequence[str], prog: str, *, profile_key: str, label: str) -> int:
    ap = argparse.ArgumentParser(
        prog=prog,
        description=f"Compare a resolved {label} run record against its packaged NUTMEG default profile.",
    )
    ap.add_argument("record", nargs="?", type=Path, default=None, help="Path to resolved run settings JSON.")
    ap.add_argument("--print-profile", action="store_true", help="Print the packaged default JSON profile and exit.")
    args = ap.parse_args(list(argv))

    profile = load_profile(profile_key)
    if args.print_profile:
        print(json.dumps(profile, indent=2))
        return 0
    if args.record is None:
        ap.error("either pass a record JSON path or --print-profile")
    try:
        record = json.loads(args.record.read_text(encoding="utf-8"))
        validate_profile_record(record, profile)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        ap.exit(1, f"Invalid {label} record: {exc}\n")
    prof_id = record.get("profile") or record.get("profile_name")
    print(f"Verified {prof_id} with {len(record.get('overrides', {}))} override(s)")
    return 0


def _run_uq_cli(argv: Sequence[str], prog: str) -> int:
    ap = argparse.ArgumentParser(
        prog=prog,
        description="Compare a resolved UQ eval or solver run record against its packaged default profile.",
    )
    ap.add_argument("kind", choices=("eval", "solver"), help="Profile kind: eval or solver.")
    ap.add_argument("record", nargs="?", type=Path, default=None, help="Path to resolved run settings JSON.")
    ap.add_argument("--print-profile", action="store_true", help="Print the packaged default JSON profile and exit.")
    args = ap.parse_args(list(argv))

    profile_key = "uq-eval" if args.kind == "eval" else "uq-solver"
    profile = load_profile(profile_key)
    if args.print_profile:
        print(json.dumps(profile, indent=2))
        return 0
    if args.record is None:
        ap.error("either pass a record JSON path or --print-profile")
    try:
        record = json.loads(args.record.read_text(encoding="utf-8"))
        validate_profile_record(record, profile)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        ap.exit(1, f"Invalid UQ {args.kind} record: {exc}\n")
    print(f"Verified {record['profile']} with {len(record.get('overrides', {}))} override(s)")
    return 0


def check_defaults_cli(clean_argv: Sequence[str], prog: str) -> int:
    """Dispatch ``nutmeg check-defaults`` across ``m2-train``, ``m2-val``, ``m2-inference``, and ``uq``."""
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Preflight and verify packaged NUTMEG M2 and UQ default JSON profiles.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            f"  {prog} m2-train --tier exact\n"
            f"  {prog} m2-train --tier bf16 --print-env\n"
            f"  {prog} m2-val --print-profile\n"
            f"  {prog} m2-inference --print-profile\n"
            f"  {prog} uq eval --print-profile\n"
            f"  {prog} uq solver --print-profile"
        ),
    )
    parser.add_argument(
        "--list-profiles",
        action="store_true",
        help="List all packaged JSON default profiles in nutmeg.configs and exit.",
    )
    parser.add_argument(
        "suite",
        nargs="?",
        choices=_DEFAULT_SUITES,
        help="Default profile suite to check (m2-train, m2-val, m2-inference, or uq).",
    )
    args_list = list(clean_argv)
    if not args_list:
        parser.print_help()
        return 0

    if "--list-profiles" in args_list:
        for name in list_profiles():
            print(name)
        return 0

    if args_list[0] in _DEFAULT_SUITES:
        suite = args_list[0]
        rest = args_list[1:]
    else:
        parsed, rest = parser.parse_known_args(args_list)
        if parsed.suite is None:
            parser.error(f"suite is required (choose from {', '.join(_DEFAULT_SUITES)})")
        suite = parsed.suite

    suite_prog = f"{prog} {suite}"
    if suite == "m2-train":
        return _run_m2_train_cli(rest, suite_prog)
    if suite == "m2-val":
        return _run_record_suite_cli(rest, suite_prog, profile_key="m2-val", label="M2 validation")
    if suite == "m2-inference":
        return _run_record_suite_cli(rest, suite_prog, profile_key="m2-inference", label="M2 inference")
    return _run_uq_cli(rest, suite_prog)


__all__ = [
    "check",
    "check_defaults_cli",
    "run_m2_train_preflight",
    "validate_profile_record",
]
