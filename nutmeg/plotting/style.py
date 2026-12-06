"""NUTMEG house plot style.

Manuscript-style axes (left/bottom spines, dotted grid, warm ink), the
validated Studio categorical palette, and Computer Modern mathtext.

Usage::

    from nutmeg.plotting import use_style, style_context, PALETTE

    use_style()                       # paper figures (white background)
    use_style(scale=1.4)              # presentation figures (larger fonts)
    with style_context(paper=True):   # warm-paper variant, scoped
        ...

Every font size is multiplied by ``scale``; nothing else changes, so the
same plotting code serves papers and talks.

The categorical palette was machine-validated (lightness band, chroma
floor, CVD separation, normal-vision separation, contrast) against both
the white and warm-paper surfaces. Assign series colors in palette order
and do not cycle past it; the truth/reference series should use the
theme ``ink`` with a ``faint`` fill, not a palette color.

Text fonts fall back Charter -> Iowan Old Style -> Georgia -> DejaVu
Serif, so cluster renders (NERSC/LXPLUS) degrade gracefully; mathtext is
Computer Modern, which ships with matplotlib and is identical everywhere.
"""
from __future__ import annotations

import contextlib
from typing import Iterator

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

#: Categorical palette, fixed assignment order: indigo, rose, amber, teal.
PALETTE: tuple[str, ...] = ("#4059AD", "#C25576", "#BA7D0E", "#0B8A76")

_WHITE_THEME = {
    "surface": "#ffffff",
    "ink": "#24211d",
    "muted": "#6b655c",
    "faint": "#ebe8e2",
    "grid": "#ddd8ce",
    "spine": "#4a453c",
}
_PAPER_THEME = {
    "surface": "#FAF6EE",
    "ink": "#2c2620",
    "muted": "#6b6156",
    "faint": "#e7dfd0",
    "grid": "#d9d0bf",
    "spine": "#4a4238",
}


def theme_colors(paper: bool = False) -> dict[str, str]:
    """Non-palette theme colors: surface, ink, muted, faint, grid, spine."""
    return dict(_PAPER_THEME if paper else _WHITE_THEME)


def sequential_cmap(paper: bool = False) -> LinearSegmentedColormap:
    """Single-hue indigo ramp from the surface color, for 2D densities."""
    theme = _PAPER_THEME if paper else _WHITE_THEME
    return LinearSegmentedColormap.from_list(
        "gvae_indigo_paper" if paper else "gvae_indigo",
        [theme["surface"], "#b3bce4", "#4059AD", "#1E2B5C"],
    )


def genie_vae_rc(scale: float = 1.0, paper: bool = False) -> dict:
    """rcParams for the house style.

    ``scale=1.0`` for paper figures; ~1.3-1.4 for presentation figures.
    ``paper=True`` switches to the warm-paper background variant.
    """
    theme = _PAPER_THEME if paper else _WHITE_THEME
    return {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.family": "serif",
        "font.serif": ["Charter", "Iowan Old Style", "Georgia", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "figure.facecolor": theme["surface"],
        "axes.facecolor": theme["surface"],
        "savefig.facecolor": theme["surface"],
        "axes.edgecolor": theme["spine"],
        "axes.labelcolor": theme["ink"],
        "text.color": theme["ink"],
        "xtick.color": theme["spine"],
        "ytick.color": theme["spine"],
        "axes.linewidth": 1.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 4.0,
        "ytick.major.size": 4.0,
        "axes.grid": True,
        "grid.color": theme["grid"],
        "grid.linewidth": 0.9,
        "grid.linestyle": ":",
        "axes.axisbelow": True,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "legend.frameon": False,
        "lines.solid_capstyle": "round",
        "axes.unicode_minus": True,
        "font.size": 10.5 * scale,
        "xtick.labelsize": 9.5 * scale,
        "ytick.labelsize": 9.5 * scale,
        "axes.labelsize": 11.0 * scale,
        "axes.titlesize": 11.5 * scale,
        "legend.fontsize": 9.5 * scale,
        "figure.titlesize": 16.5 * scale,
        "lines.linewidth": 2.0,
        "lines.markersize": 4.2,
        "axes.prop_cycle": mpl.cycler(color=list(PALETTE)),
    }


def use_style(scale: float = 1.0, paper: bool = False) -> None:
    """Apply the house style to the global rcParams."""
    mpl.rcParams.update(genie_vae_rc(scale=scale, paper=paper))


@contextlib.contextmanager
def style_context(scale: float = 1.0, paper: bool = False) -> Iterator[None]:
    """Scoped variant of :func:`use_style`."""
    with mpl.rc_context(genie_vae_rc(scale=scale, paper=paper)):
        yield
