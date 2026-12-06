"""Compare a resolved M2 validation record with the registered profile."""

import argparse
import json
from pathlib import Path

PROFILE = Path(__file__).resolve().parents[1] / "configs" / "m2_validation_defaults.json"


def check(record, profile):
    if record["profile"] != profile["profile"]:
        raise ValueError(f"Expected profile {profile['profile']}")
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
        if type(value) is not type(defaults[key]):
            raise ValueError(f"Invalid type for {key}")
        if key in changed:
            entry = overrides[key]
            if entry["from"] != defaults[key] or entry["to"] != value:
                raise ValueError(f"Override values for {key} differ from the profile or resolved run")
            for field in ("scope", "reason"):
                if not isinstance(entry[field], str) or not entry[field].strip():
                    raise ValueError(f"Override for {key} needs a {field}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    args = parser.parse_args()
    try:
        record = json.loads(args.record.read_text())
        check(record, json.loads(PROFILE.read_text()))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.exit(1, f"Invalid M2 validation record: {exc}\n")
    print(f"Verified {record['profile']} with {len(record.get('overrides', {}))} override(s)")


if __name__ == "__main__":
    main()
