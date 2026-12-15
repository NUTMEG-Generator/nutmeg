"""Shared CLI helpers for banner/version handling, program naming, flag aliasing, and clean error reporting."""
from __future__ import annotations

import os
import sys
from collections.abc import Mapping, Sequence
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

from nutmeg import __version__
from nutmeg.cli.banner import print_banner

BANNER_STYLES: tuple[str, ...] = ("auto", "full", "compact", "ascii", "plain", "none")


def get_version() -> str:
    """Return the installed ``nutmeg-generator`` version or package fallback."""
    try:
        return distribution("nutmeg-generator").version
    except PackageNotFoundError:
        return __version__


def resolve_prog(subcmd: str, standalone_name: str | None = None) -> str:
    """Resolve user-facing ``prog`` for unified (`nutmeg <cmd>`) or standalone (`nutmeg-<cmd>`) invocation."""
    argv0 = sys.argv[0] if sys.argv else ""
    if argv0 == f"nutmeg {subcmd}":
        return argv0
    expected_standalone = standalone_name or f"nutmeg-{subcmd}"
    base = Path(argv0).name if argv0 else ""
    if base == expected_standalone or base == f"{expected_standalone}.exe":
        return expected_standalone
    return f"nutmeg {subcmd}"


def normalize_flag_aliases(argv: Sequence[str], alias_map: Mapping[str, str]) -> list[str]:
    """Rewrite standardized CLI flag aliases (e.g. ``--model`` -> ``--checkpoint``) before ``--``."""
    out: list[str] = []
    for idx, tok in enumerate(argv):
        if tok == "--":
            out.extend(argv[idx:])
            break
        if tok in alias_map:
            out.append(alias_map[tok])
            continue
        if tok.startswith("--") and "=" in tok:
            head, tail = tok.split("=", 1)
            if head in alias_map:
                out.append(f"{alias_map[head]}={tail}")
                continue
        out.append(tok)
    return out


def extract_global_flags(
    argv: Sequence[str],
    *,
    allow_anywhere: bool = True,
) -> tuple[list[str], str, bool, str | None]:
    """Strip ``--no-banner``, ``--banner <style>``, and ``-V/--version`` from ``argv``.

    Returns ``(remaining_args, banner_style, show_version, error_message)``.
    Flags appearing after ``--`` are left untouched.
    """
    remaining: list[str] = []
    style = "auto"
    show_version = False
    i = 0
    seen_double_dash = False

    while i < len(argv):
        tok = argv[i]
        if tok == "--":
            seen_double_dash = True
            remaining.extend(argv[i:])
            break
        if not allow_anywhere and remaining:
            remaining.extend(argv[i:])
            break

        if tok == "--no-banner":
            style = "none"
            i += 1
            continue
        if tok.startswith("--banner="):
            cand = tok.split("=", 1)[1].strip().lower()
            if cand not in BANNER_STYLES:
                opts = ", ".join(BANNER_STYLES)
                return [], style, False, f"argument --banner: invalid choice: {cand!r} (choose from {opts})"
            style = cand
            i += 1
            continue
        if tok == "--banner":
            if i + 1 >= len(argv):
                return [], style, False, "argument --banner: expected one argument"
            cand = argv[i + 1].strip().lower()
            if cand not in BANNER_STYLES:
                opts = ", ".join(BANNER_STYLES)
                return [], style, False, f"argument --banner: invalid choice: {cand!r} (choose from {opts})"
            style = cand
            i += 2
            continue
        if tok in {"-V", "--version"}:
            show_version = True
            i += 1
            continue

        remaining.append(tok)
        if not allow_anywhere and not seen_double_dash:
            remaining.extend(argv[i + 1 :])
            break
        i += 1

    return remaining, style, show_version, None


def should_suppress_banner(args: Sequence[str]) -> bool:
    """Return True when the banner should be suppressed for clean machine/help output."""
    for tok in args:
        if tok == "--":
            break
        if tok in {"-h", "--help", "-V", "--version", "--json"}:
            return True
    return False


def prepare_subcommand_cli(
    argv: Sequence[str] | None,
    subcmd: str,
    *,
    standalone_name: str | None = None,
    emit_banner: bool = True,
) -> tuple[list[str], str, int | None]:
    """Normalize argv, resolve ``prog``, handle global banner/version flags, and optionally print banner.

    Returns ``(clean_argv, prog, early_exit_code)``. If ``early_exit_code`` is not ``None``,
    the caller should immediately return that integer exit code.
    """
    raw = list(sys.argv[1:] if argv is None else argv)
    prog = resolve_prog(subcmd, standalone_name=standalone_name)
    clean, banner_style, show_version, err = extract_global_flags(raw, allow_anywhere=True)

    if err is not None:
        print(f"{prog}: error: {err}", file=sys.stderr)
        return [], prog, 2

    version = get_version()
    # Respect standalone `--version` when not requesting help
    if show_version and not any(t in {"-h", "--help"} for t in clean):
        print(f"NUTMEG {version}")
        return [], prog, 0

    # Standalone entrypoints emit banner on stderr unless suppressed or outputting help/json/version
    is_standalone = bool(sys.argv and Path(sys.argv[0]).name.startswith("nutmeg-"))
    rank = int(os.environ.get("RANK", "0") or 0)
    if (
        emit_banner
        and is_standalone
        and rank == 0
        and banner_style != "none"
        and not should_suppress_banner(clean)
    ):
        print_banner(style=banner_style, version=version, stream=sys.stderr)

    return clean, prog, None


def print_cli_error(prog: str, exc: BaseException) -> int:
    """Print a concise CLI error to stderr (or re-raise when ``NUTMEG_DEBUG`` is enabled)."""
    if os.environ.get("NUTMEG_DEBUG", "").strip().lower() in {"1", "true", "yes"}:
        raise exc
    msg = str(exc).strip() or exc.__class__.__name__
    print(f"{prog}: error: {msg}", file=sys.stderr)
    return 1
