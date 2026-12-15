"""Self-contained YAML/JSON configuration resolver (`extends:` inheritance) and CLI for `nutmeg config-dump`."""
from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

ANSI_RESET = "\033[0m"
ANSI_BOLD = "\033[1m"
ANSI_DIM = "\033[2m"
ANSI_GREEN = "\033[32m"
ANSI_CYAN = "\033[36m"


def deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        elif key != "extends":
            out[key] = deepcopy(value)
    return out


def load_raw_config(path: str | Path) -> dict[str, Any]:
    import yaml

    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"config file not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"expected YAML/JSON mapping in {resolved}, got {type(cfg).__name__}")
    return cfg


def load_config(path: str | Path) -> dict[str, Any]:
    resolved_path = Path(path)
    cfg = load_raw_config(resolved_path)
    parent = cfg.get("extends")
    if parent:
        parent_path = Path(parent)
        if not parent_path.is_absolute():
            parent_path = resolved_path.parent / parent_path
        cfg = deep_update(load_config(parent_path), cfg)
    return cfg


def parent_config_path(path: str | Path) -> Path | None:
    resolved_path = Path(path)
    cfg = load_raw_config(resolved_path)
    parent = cfg.get("extends")
    if not parent:
        return None
    parent_path = Path(parent)
    if not parent_path.is_absolute():
        parent_path = resolved_path.parent / parent_path
    return parent_path


def config_paths(value: Any, prefix: tuple[str, ...] = ()) -> set[tuple[str, ...]]:
    paths: set[tuple[str, ...]] = set()
    if isinstance(value, dict):
        for key, child in value.items():
            if key == "extends":
                continue
            child_path = (*prefix, str(key))
            paths.add(child_path)
            paths.update(config_paths(child, child_path))
    return paths


def _path_value(value: Any, path: tuple[str, ...]) -> Any:
    cur = value
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


def _has_path(value: Any, path: tuple[str, ...]) -> bool:
    cur = value
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return False
        cur = cur[key]
    return True


def _inline_yaml(value: Any) -> str:
    import yaml

    dumped = yaml.safe_dump(value, default_flow_style=True, sort_keys=False).splitlines()
    lines = [line for line in dumped if line != "..."]
    return lines[0] if lines else "null"


def _plain_yaml(value: Any, indent: int = 0) -> list[tuple[str, tuple[str, ...]]]:
    import yaml

    lines: list[tuple[str, tuple[str, ...]]] = []
    pad = " " * indent
    if isinstance(value, dict):
        for key, child in value.items():
            path = (str(key),)
            if isinstance(child, dict):
                lines.append((f"{pad}{key}:", path))
                for child_line, child_path in _plain_yaml(child, indent + 2):
                    lines.append((child_line, (*path, *child_path)))
            else:
                lines.append((f"{pad}{key}: {_inline_yaml(child)}", path))
    else:
        for line in yaml.safe_dump(value, sort_keys=False).splitlines():
            lines.append((f"{pad}{line}", ()))
    return lines


def dump_config_yaml(
    path: str | Path,
    *,
    color: bool = True,
    inherited_color: str = ANSI_DIM,
    override_color: str = ANSI_GREEN,
    same_color: str = ANSI_CYAN,
    header_color: str = ANSI_BOLD,
    legend: bool = True,
) -> str:
    resolved = load_config(path)
    parent_path = parent_config_path(path)
    parent_resolved = load_config(parent_path) if parent_path is not None else {}
    local_paths = config_paths(load_raw_config(path))
    rendered = _plain_yaml(resolved)
    if not color:
        lines = [line for line, _path in rendered]
        if legend:
            lines.append("# legend: inherited | same as parent | overrides parent")
        return "\n".join(lines) + "\n"

    out: list[str] = []
    for line, value_path in rendered:
        if value_path in local_paths:
            matches_parent = _has_path(parent_resolved, value_path) and _path_value(resolved, value_path) == _path_value(
                parent_resolved, value_path
            )
            if matches_parent:
                out.append(f"{same_color}{line}{ANSI_RESET}")
            else:
                out.append(f"{override_color}{line}{ANSI_RESET}")
        elif any(local_path[: len(value_path)] == value_path for local_path in local_paths):
            out.append(f"{header_color}{line}{ANSI_RESET}")
        else:
            out.append(f"{inherited_color}{line}{ANSI_RESET}")
    if legend:
        out.append(
            "# legend: "
            f"{inherited_color}inherited{ANSI_RESET} | "
            f"{same_color}same as parent{ANSI_RESET} | "
            f"{override_color}overrides parent{ANSI_RESET}"
        )
    return "\n".join(out) + "\n"


def build_config_dump_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Resolve a NUTMEG YAML/JSON config (expanding `extends:` inheritance) and print the merged result.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            f"  {prog or 'nutmeg config-dump'} path/to/config.json\n"
            f"  {prog or 'nutmeg config-dump'} path/to/child.yaml --color never"
        ),
    )
    parser.add_argument("config", help="Config YAML or JSON file to resolve.")
    parser.add_argument(
        "--color",
        choices=("auto", "always", "never"),
        default="auto",
        help="Color target-file values green, matching parent values cyan, and inherited values dim (default: auto).",
    )
    return parser


def run_config_dump(argv: Sequence[str] | None = None, *, prog: str | None = None) -> int:
    parser = build_config_dump_parser(prog=prog)
    args = parser.parse_args(list(argv) if argv is not None else None)
    use_color = args.color == "always" or (args.color == "auto" and sys.stdout.isatty())
    sys.stdout.write(dump_config_yaml(args.config, color=use_color))
    return 0


__all__ = [
    "build_config_dump_parser",
    "config_paths",
    "deep_update",
    "dump_config_yaml",
    "load_config",
    "load_raw_config",
    "parent_config_path",
    "run_config_dump",
]
