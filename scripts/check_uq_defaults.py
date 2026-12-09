"""Compare a resolved UQ eval or solver run record against the registered default profile.

Mirrors scripts/check_m2_validation_settings.py for uq-eval-fast-v1 and uq-solver-fast-v1.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PROFILES = {
    "eval": REPO_ROOT / "configs" / "uq_eval_defaults.json",
    "solver": REPO_ROOT / "configs" / "uq_solver_defaults.json",
}


def check(record: dict, profile: dict) -> None:
    if record["profile"] != profile["profile"]:
        raise ValueError(f"Expected profile {profile['profile']!r}, got {record['profile']!r}")
    defaults = profile["settings"]
    settings = record["settings"]
    if defaults.keys() != settings.keys():
        raise ValueError(f"Missing or unknown settings: {sorted(defaults.keys() ^ settings.keys())}")
    overrides = record.get("overrides", {})
    changed = {key for key in defaults if settings[key] != defaults[key]}
    if overrides.keys() != changed:
        raise ValueError(f"Missing or stale overrides: {sorted(changed ^ overrides.keys())}")
    for key in defaults:
        value = settings[key]
        # Allow cache_gb to be either "auto" (str) or a positive numeric GB override
        if key == "cache_gb":
            if not (isinstance(value, str) or isinstance(value, (int, float)) and not isinstance(value, bool)):
                raise ValueError(f"Invalid type for {key}: {type(value).__name__}")
        elif type(value) is not type(defaults[key]):
            raise ValueError(f"Invalid type for {key}: expected {type(defaults[key]).__name__}, got {type(value).__name__}")
        if key in changed:
            entry = overrides[key]
            if entry["from"] != defaults[key] or entry["to"] != value:
                raise ValueError(f"Override values for {key} differ from the profile or resolved run")
            for field in ("scope", "reason"):
                if not isinstance(entry.get(field), str) or not entry[field].strip():
                    raise ValueError(f"Override for {key} needs a non-empty {field}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=sorted(PROFILES.keys()), help="Profile kind: eval or solver")
    parser.add_argument("record", nargs="?", type=Path, default=None, help="Path to resolved run settings JSON")
    parser.add_argument(
        "--print-profile",
        action="store_true",
        help="Print the registered default JSON profile for this suite and exit.",
    )
    args = parser.parse_args()
    if args.print_profile:
        profile = json.loads(PROFILES[args.kind].read_text())
        print(json.dumps(profile, indent=2))
        return
    if args.record is None:
        parser.error("either pass a record JSON path or --print-profile")
    try:
        record = json.loads(args.record.read_text())
        profile = json.loads(PROFILES[args.kind].read_text())
        check(record, profile)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.exit(1, f"Invalid UQ {args.kind} record: {exc}\n")
    print(f"Verified {record['profile']} with {len(record.get('overrides', {}))} override(s)")


if __name__ == "__main__":
    main()
