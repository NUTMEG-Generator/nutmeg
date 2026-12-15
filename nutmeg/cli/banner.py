"""NUTMEG terminal chipmunk banner (28x30 full, 16x18 compact, and 7-bit ASCII).

Reproduces the hand-finished Ouroboros Chipmunk terminal sprites using Unicode
half-block character cells (``▀`` / ``▄``) with 24-bit ANSI truecolor (no inline
image protocols), plus a strict 7-bit ASCII fallback for ``NO_COLOR`` / dumb
terminals and a single-line header for non-TTY batch logs.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from typing import TextIO

from nutmeg import __version__

# 11-color chipmunk sprite palette (hex RGB, without '#')
_PALETTE: dict[str, str] = {
    "0": "683a14",  # medium-dark chestnut
    "1": "100608",  # dark outline / pupil
    "2": "824817",  # nutmeg brown
    "3": "472910",  # dark dorsal stripe
    "4": "a66121",  # warm fur
    "5": "cb7d2c",  # bright fur orange
    "6": "e6ad65",  # light golden fur
    "7": "fbda9f",  # belly cream
    "8": "b28a56",  # tan highlight
    "W": "ffffff",  # eye glint
    "P": "e3968c",  # inner ear pink
}

# Brand text accents
_CREAM = "fcda9e"
_NUTMEG = "7e4718"
_FUR = "cb8030"
_MUTED = "b9a693"

# Hand-finished 28x30 Ouroboros Chipmunk sprite ('.' = transparent)
_CHIPMUNK_28X30: tuple[str, ...] = (
    ".......1.....11.............",
    "......151...15P1............",
    "......1111115P61............",
    "......12225555511111........",
    "....112255555553333711......",
    "....12522775541333333711....",
    "...122521W155542277333721...",
    "...1252711155555227733371...",
    "...15577117577755222733361..",
    "..1257757777777555522773321.",
    "..1377777777777555552273351.",
    "...116117767765555555227331.",
    "..12215111111755552555273351",
    ".122261....17775547755227351",
    ".12271.....17611167775527331",
    "12271......111...16155527331",
    "12271.............1555557331",
    "12271.............1555557331",
    "12271...........111555557331",
    "12271...........166555557321",
    "122771...........1555550331.",
    "122771............155552331.",
    ".122771...........17752331..",
    ".12227711.......1177553321..",
    "..122277711...11777553331...",
    "...122277771117777553331....",
    "....1222277777777033331.....",
    ".....11222220000003311......",
    ".......1112200001111........",
    "..........111111............",
)

# Hand-finished 16x18 compact Ouroboros Chipmunk sprite ('.' = transparent)
_CHIPMUNK_16X18: tuple[str, ...] = (
    "....5..51.......",
    "...1215P1.......",
    "...225551311....",
    "..222555433371..",
    "..255W155227331.",
    ".15777777552732.",
    ".117777755552331",
    ".227117755552731",
    ".22...1715775233",
    "227.......655231",
    "221.......155531",
    "221......1655532",
    "227.......555331",
    "1277......17533.",
    ".22771..177533..",
    "..22777777333...",
    "...222200003....",
    ".....11001......",
)

# 7-row pixel bitmap glyphs for "NUTMEG" (doubled vertically -> 14 px tall)
_GLYPHS: dict[str, tuple[str, ...]] = {
    "N": ("##...##", "###..##", "####.##", "##.####", "##..###", "##...##", "##...##"),
    "U": ("##..##", "##..##", "##..##", "##..##", "##..##", "######", ".####."),
    "T": ("######", "######", "..##..", "..##..", "..##..", "..##..", "..##.."),
    "M": ("##....##", "###..###", "########", "##.##.##", "##....##", "##....##", "##....##"),
    "E": ("######", "##....", "##....", "#####.", "##....", "##....", "######"),
    "G": (".#####.", "##...##", "##.....", "##..###", "##...##", "##...##", ".#####."),
}

# Strict 7-bit ASCII shading map for palette indices (no Unicode, no ANSI escapes)
_ASCII_SHADE: dict[str, str] = {
    ".": " ",
    "1": "@",
    "3": "#",
    "0": "%",
    "2": "*",
    "4": "+",
    "5": "=",
    "8": ":",
    "6": "-",
    "7": ".",
    "W": "o",
    "P": ",",
}


def _rgb_sgr(hex_color: str) -> str:
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    return f"{r};{g};{b}"


def _halfblock_cell(top: str | None, bottom: str | None) -> str:
    if top is None and bottom is None:
        return "\x1b[0m "
    if top is not None and bottom is not None:
        if top == bottom:
            return f"\x1b[38;2;{_rgb_sgr(top)}m\x1b[48;2;{_rgb_sgr(bottom)}m "
        # Use lower half-block (▄) with bg=top and fg=bottom rather than upper
        # half-block (▀) with fg=top and bg=bottom: macOS SF Mono / Menlo place
        # ascender leading above ▀ (causing bg to bleed as a stripe above the top
        # pixel), whereas ▄ sits flush against the bottom cell edge (gap_bot=0).
        return f"\x1b[48;2;{_rgb_sgr(top)}m\x1b[38;2;{_rgb_sgr(bottom)}m\u2584"
    if top is not None:
        return f"\x1b[0m\x1b[38;2;{_rgb_sgr(top)}m\u2580"
    assert bottom is not None
    return f"\x1b[0m\x1b[38;2;{_rgb_sgr(bottom)}m\u2584"


def render_full_banner(version: str = __version__, subtitle: str | None = None) -> str:
    """Render the full 77x15 truecolor half-block NUTMEG chipmunk banner."""
    cw = len(_CHIPMUNK_28X30[0])
    ch = len(_CHIPMUNK_28X30)
    word = "NUTMEG"
    ww = sum(len(_GLYPHS[c][0]) for c in word) + len(word) - 1 + 1
    width = cw + 3 + ww
    height = ch

    canvas: list[list[str | None]] = [[None] * width for _ in range(height)]
    for y, row in enumerate(_CHIPMUNK_28X30):
        for x, ch_code in enumerate(row):
            if ch_code != ".":
                canvas[y][x] = _PALETTE[ch_code]

    # Letters: 7 rows doubled -> 14 px tall, vertically centered, shifted up for tagline
    top = (height - 14) // 2 - 2
    top -= top % 2
    x0 = cw + 3
    cells: set[tuple[int, int]] = set()
    x = x0
    for letter in word:
        for r, grow in enumerate(_GLYPHS[letter]):
            for i, mark in enumerate(grow):
                if mark == "#":
                    cells.add((x + i, top + 2 * r))
                    cells.add((x + i, top + 2 * r + 1))
        x += len(_GLYPHS[letter][0]) + 1

    # Drop shadow then cream letter fill
    for cx, cy in cells:
        if (cx + 1, cy + 1) not in cells and 0 <= cx + 1 < width and 0 <= cy + 1 < height:
            canvas[cy + 1][cx + 1] = _NUTMEG
    for cx, cy in cells:
        if 0 <= cx < width and 0 <= cy < height:
            canvas[cy][cx] = _CREAM

    tag_row = (top + 14) // 2 + 1
    tag = subtitle or f"a neural neutrino event generator \u00b7 v{version}"

    lines: list[str] = []
    for cy in range(height // 2):
        if cy == tag_row:
            prefix = "".join(_halfblock_cell(canvas[2 * cy][cx], canvas[2 * cy + 1][cx]) for cx in range(x0))
            line = f"{prefix}\x1b[0m\x1b[38;2;{_rgb_sgr(_FUR)}m{tag}\x1b[0m"
        else:
            line = "".join(_halfblock_cell(canvas[2 * cy][cx], canvas[2 * cy + 1][cx]) for cx in range(width)) + "\x1b[0m"
        lines.append(line)
    return "\n".join(lines)


def render_compact_banner(version: str = __version__, subtitle: str | None = None) -> str:
    """Render the compact 49x9 truecolor half-block NUTMEG banner for narrow terminals."""
    cw = len(_CHIPMUNK_16X18[0])
    ch = len(_CHIPMUNK_16X18)
    sub = subtitle or "a neural neutrino event generator"
    text_rows: dict[int, list[tuple[str, str, bool]]] = {
        3: [("NUTMEG", _CREAM, True), (f" v{version}", _MUTED, False)],
        4: [(sub, _FUR, False)],
    }

    lines: list[str] = []
    for cy in range(ch // 2):
        row_t = _CHIPMUNK_16X18[2 * cy]
        row_b = _CHIPMUNK_16X18[2 * cy + 1]
        cells = "".join(
            _halfblock_cell(
                None if row_t[cx] == "." else _PALETTE[row_t[cx]],
                None if row_b[cx] == "." else _PALETTE[row_b[cx]],
            )
            for cx in range(cw)
        )
        line = cells + "\x1b[0m"
        if cy in text_rows:
            rendered_text = "".join(
                ("\x1b[1m" if bold else "") + f"\x1b[38;2;{_rgb_sgr(color)}m{txt}\x1b[0m"
                for txt, color, bold in text_rows[cy]
            )
            line += "  " + rendered_text
        lines.append(line)
    return "\n".join(lines)


def render_ascii_banner(version: str = __version__, subtitle: str | None = None) -> str:
    """Render a strict 7-bit printable ASCII chipmunk banner (no Unicode, no ANSI)."""
    sub = subtitle or "a neural neutrino event generator"
    # Downsample 16x18 vertically by 2 so terminal cell aspect ratio (~1:2) stays round
    rows = []
    for cy in range(len(_CHIPMUNK_16X18) // 2):
        r_top = _CHIPMUNK_16X18[2 * cy]
        r_bot = _CHIPMUNK_16X18[2 * cy + 1]
        chars = []
        for a, b in zip(r_top, r_bot):
            code = a if a != "." else b
            chars.append(_ASCII_SHADE.get(code, "."))
        rows.append("".join(chars))

    side_text = {
        3: f"  NUTMEG v{version}",
        4: f"  {sub}",
    }
    return "\n".join(row + side_text.get(i, "") for i, row in enumerate(rows))


def render_plain_header(version: str = __version__, subtitle: str | None = None) -> str:
    """Single-line strict ASCII header suitable for Slurm/HTCondor batch logs."""
    sub = subtitle or "a neural neutrino event generator"
    return f"NUTMEG v{version} -- {sub}"


def _supports_color(stream: TextIO) -> bool:
    if os.environ.get("NO_COLOR") is not None:
        return False
    if os.environ.get("TERM", "").lower() in {"", "dumb"}:
        return False
    force = os.environ.get("FORCE_COLOR", "").strip().lower()
    if force in {"1", "true", "yes"}:
        return True
    try:
        return bool(stream.isatty())
    except Exception:
        return False


def format_banner(
    *,
    style: str = "auto",
    version: str = __version__,
    subtitle: str | None = None,
    columns: int | None = None,
    stream: TextIO | None = None,
) -> str:
    """Select and format the appropriate NUTMEG CLI banner."""
    env_off = os.environ.get("NUTMEG_NO_BANNER", "").strip().lower()
    if style == "none" or env_off in {"1", "true", "yes"}:
        return ""

    effective = style
    if effective == "auto":
        env_style = os.environ.get("NUTMEG_BANNER", "").strip().lower()
        if env_style in {"full", "compact", "ascii", "plain", "none"}:
            effective = env_style

    if effective == "none":
        return ""
    if effective == "full":
        return render_full_banner(version=version, subtitle=subtitle)
    if effective == "compact":
        return render_compact_banner(version=version, subtitle=subtitle)
    if effective == "ascii":
        return render_ascii_banner(version=version, subtitle=subtitle)
    if effective == "plain":
        return render_plain_header(version=version, subtitle=subtitle)

    # Auto selection based on terminal capability and width
    target = stream if stream is not None else sys.stderr
    is_tty = False
    try:
        is_tty = bool(target.isatty())
    except Exception:
        is_tty = False

    if not is_tty and os.environ.get("NUTMEG_BANNER", "").strip().lower() != "force":
        return render_plain_header(version=version, subtitle=subtitle)
    if not _supports_color(target):
        return render_ascii_banner(version=version, subtitle=subtitle)

    cols = columns if columns is not None else shutil.get_terminal_size(fallback=(80, 24)).columns
    if cols >= 78:
        return render_full_banner(version=version, subtitle=subtitle)
    return render_compact_banner(version=version, subtitle=subtitle)


def print_banner(
    *,
    style: str = "auto",
    version: str = __version__,
    subtitle: str | None = None,
    stream: TextIO | None = None,
) -> None:
    """Print the NUTMEG banner to ``stream`` (defaults to ``sys.stderr``)."""
    target = stream if stream is not None else sys.stderr
    rendered = format_banner(style=style, version=version, subtitle=subtitle, stream=target)
    if rendered:
        print(rendered, file=target)


def banner_main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``nutmeg banner`` / ``nutmeg-banner``."""
    from nutmeg.cli._common import get_version, prepare_subcommand_cli

    clean_argv, prog, early_rc = prepare_subcommand_cli(argv, "banner", emit_banner=False)
    if early_rc is not None:
        return early_rc

    version = get_version()
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Display the NUTMEG Ouroboros Chipmunk terminal banner.",
    )
    parser.add_argument(
        "--style",
        choices=("auto", "full", "compact", "ascii", "plain"),
        default="full",
        help="Banner rendering mode (default: full).",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"NUTMEG {version}",
        help="Show the NUTMEG version and exit.",
    )
    args = parser.parse_args(clean_argv)
    rendered = format_banner(style=args.style, version=version, stream=sys.stdout)
    if rendered:
        print(rendered)
    return 0
