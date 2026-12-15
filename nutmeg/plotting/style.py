"""NUTMEG house plot style.

Manuscript-style axes (left/bottom spines, dotted grid, warm ink), the
validated Studio categorical palette, and Computer Modern mathtext.
Matplotlib is imported lazily inside functions so importing ``nutmeg.plotting``
does not eagerly initialize font/backend machinery.
"""
from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any, Iterator

if TYPE_CHECKING:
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
    from matplotlib.colors import LinearSegmentedColormap

    theme = _PAPER_THEME if paper else _WHITE_THEME
    return LinearSegmentedColormap.from_list(
        "nutmeg_indigo_paper" if paper else "nutmeg_indigo",
        [theme["surface"], "#b3bce4", "#4059AD", "#1E2B5C"],
    )


def diverging_cmap(paper: bool = False) -> LinearSegmentedColormap:
    """Indigo (negative) - surface - rose (positive) ramp for pulls and signed residuals."""
    from matplotlib.colors import LinearSegmentedColormap

    surface = theme_colors(paper=paper)["surface"]
    return LinearSegmentedColormap.from_list(
        "nutmeg_diverging",
        ["#1E2B5C", PALETTE[0], "#b3bce4", surface, "#e7b8c6", PALETTE[1], "#6e2440"],
    )


def nutmeg_rc(scale: float = 1.0, paper: bool = False) -> dict[str, Any]:
    """rcParams for the NUTMEG house style.

    ``scale=1.0`` for paper figures; ~1.3-1.4 for presentation figures.
    ``paper=True`` switches to the warm-paper background variant.
    """
    import matplotlib as mpl

    theme = _PAPER_THEME if paper else _WHITE_THEME
    return {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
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
    import matplotlib as mpl

    mpl.rcParams.update(nutmeg_rc(scale=scale, paper=paper))


@contextlib.contextmanager
def style_context(scale: float = 1.0, paper: bool = False) -> Iterator[None]:
    """Scoped variant of :func:`use_style`."""
    import matplotlib as mpl

    with mpl.rc_context(nutmeg_rc(scale=scale, paper=paper)):
        yield


# Branded & backward-compatibility aliases
nutmeg_sequential_cmap = sequential_cmap
nutmeg_diverging_cmap = diverging_cmap
# Backward-compatible gvae_* aliases
gvae_rc = nutmeg_rc
gvae_sequential_cmap = sequential_cmap
gvae_diverging_cmap = diverging_cmap
