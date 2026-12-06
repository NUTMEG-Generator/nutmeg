"""Unit tests for the NUTMEG Ouroboros Chipmunk terminal banner."""
from __future__ import annotations

import io
import re

import pytest

from nutmeg.cli.banner import (
    _CHIPMUNK_16X18,
    _CHIPMUNK_28X30,
    _halfblock_cell,
    format_banner,
    render_ascii_banner,
    render_compact_banner,
    render_full_banner,
    render_plain_header,
)

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


class _FakeTTY(io.StringIO):
    def isatty(self) -> bool:
        return True


class _FakePipe(io.StringIO):
    def isatty(self) -> bool:
        return False


def test_chipmunk_sprite_dimensions():
    assert len(_CHIPMUNK_28X30) == 30
    assert all(len(row) == 28 for row in _CHIPMUNK_28X30)
    assert len(_CHIPMUNK_16X18) == 18
    assert all(len(row) == 16 for row in _CHIPMUNK_16X18)


def test_halfblock_two_color_uses_lower_half_block():
    # Two distinct colors must use ▄ (bg=top, fg=bottom) to avoid ascender-leading
    # color bleed above ▀ on macOS SF Mono / Menlo terminals.
    cell = _halfblock_cell("ffffff", "100608")
    assert cell == "\x1b[48;2;255;255;255m\x1b[38;2;16;6;8m\u2584"
    # Identical top/bottom colors render as a solid background space
    assert _halfblock_cell("cb7d2c", "cb7d2c").endswith(" ")
    # Single-pixel transparent transitions
    assert _halfblock_cell("cb7d2c", None).endswith("\u2580")
    assert _halfblock_cell(None, "cb7d2c").endswith("\u2584")
    assert _halfblock_cell(None, None) == "\x1b[0m "


def test_render_full_banner_layout_and_truecolor():
    rendered = render_full_banner(version="0.1.0")
    lines = rendered.splitlines()
    assert len(lines) == 15
    assert "\x1b[38;2;" in rendered
    assert "\u2580" in rendered or "\u2584" in rendered
    # Never emit inline image escape sequences (Kitty / iTerm2 / Sixel)
    assert "\x1b_G" not in rendered
    assert "\x1b]1337" not in rendered
    plain = ANSI_RE.sub("", rendered)
    assert "a neural neutrino event generator" in plain
    assert "0.1.0" in plain
    assert "GENIE" not in plain.upper()


def test_render_compact_banner_layout():
    rendered = render_compact_banner(version="0.1.0")
    lines = rendered.splitlines()
    assert len(lines) == 9
    plain = ANSI_RE.sub("", rendered)
    assert "NUTMEG v0.1.0" in plain
    assert "a neural neutrino event generator" in plain


def test_render_ascii_banner_strict_7bit_ascii():
    rendered = render_ascii_banner(version="0.1.0")
    lines = rendered.splitlines()
    assert len(lines) == 9
    assert "\x1b" not in rendered
    assert all(ord(ch) < 128 for ch in rendered)
    assert "NUTMEG v0.1.0" in rendered
    assert "a neural neutrino event generator" in rendered


def test_render_plain_header_single_line_ascii():
    header = render_plain_header(version="0.1.0")
    assert "\n" not in header
    assert "\x1b" not in header
    assert all(ord(ch) < 128 for ch in header)
    assert header == "NUTMEG v0.1.0 -- a neural neutrino event generator"


def test_auto_banner_selection_rules(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("NUTMEG_NO_BANNER", raising=False)
    monkeypatch.delenv("NUTMEG_BANNER", raising=False)
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")

    # Non-TTY batch log -> plain single line
    pipe_out = format_banner(style="auto", version="0.1.0", stream=_FakePipe())
    assert pipe_out == render_plain_header(version="0.1.0")

    # Wide TTY -> 15-row full banner
    wide = format_banner(style="auto", version="0.1.0", columns=100, stream=_FakeTTY())
    assert len(wide.splitlines()) == 15

    # Narrow TTY -> 9-row compact banner
    narrow = format_banner(style="auto", version="0.1.0", columns=60, stream=_FakeTTY())
    assert len(narrow.splitlines()) == 9

    # NO_COLOR on TTY -> strict 7-bit ASCII chipmunk
    monkeypatch.setenv("NO_COLOR", "1")
    no_color = format_banner(style="auto", version="0.1.0", columns=100, stream=_FakeTTY())
    assert "\x1b" not in no_color
    assert all(ord(ch) < 128 for ch in no_color)
    assert len(no_color.splitlines()) == 9

    # NUTMEG_NO_BANNER=1 suppresses output
    monkeypatch.setenv("NUTMEG_NO_BANNER", "1")
    assert format_banner(style="auto", version="0.1.0", columns=100, stream=_FakeTTY()) == ""
