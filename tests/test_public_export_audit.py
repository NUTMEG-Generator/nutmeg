"""Hygiene tests ensuring the public package contains zero legacy or internal cluster tokens."""
from __future__ import annotations

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Build forbidden patterns dynamically so this test file itself never contains literal legacy tokens.
_FORBIDDEN = [
    re.compile("genie" + "_setvae", re.IGNORECASE),
    re.compile("genie" + "-setvae", re.IGNORECASE),
    re.compile("genie" + "-vae", re.IGNORECASE),
    re.compile("genie" + "_vae", re.IGNORECASE),
    re.compile(r"\b" + "set" + r"vae\b", re.IGNORECASE),
    re.compile(r"\b" + "ep" + r"[-_]?nu\b", re.IGNORECASE),
    re.compile("pbar" + "hama", re.IGNORECASE),
    re.compile("/pscratch/" + "sd/p/", re.IGNORECASE),
    re.compile("/global/" + "homes/p/", re.IGNORECASE),
]

_PUBLIC_ROOTS = ("nutmeg", "configs", "clusters", "docs", "examples")
_TEXT_SUFFIXES = {".py", ".md", ".json", ".yaml", ".yml", ".toml", ".sh", ".sub", ".slurm"}


def test_public_tree_has_no_legacy_or_internal_leaks():
    violations: list[str] = []
    for root_name in _PUBLIC_ROOTS:
        root = REPO_ROOT / root_name
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            if path.suffix.lower() not in _TEXT_SUFFIXES:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for idx, line in enumerate(text.splitlines(), 1):
                for rx in _FORBIDDEN:
                    if rx.search(line):
                        rel = path.relative_to(REPO_ROOT).as_posix()
                        violations.append(f"{rel}:{idx}: matched {rx.pattern}")
    assert not violations, "Legacy/internal tokens found:\n" + "\n".join(violations[:25])


def test_public_json_configs_parse_cleanly():
    config_dir = REPO_ROOT / "configs"
    json_files = sorted(config_dir.glob("*.json"))
    assert json_files, "Expected registered JSON default profiles in configs/"
    for path in json_files:
        data = json.loads(path.read_text(encoding="utf-8"))
        assert isinstance(data, dict)
