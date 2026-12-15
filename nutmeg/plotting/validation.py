"""House conventions for physics-validation pages.

Every page of the validation suites (multi-sample, three-way and the shared
pages of the two-way validator) is drawn through these helpers, so a sample
keeps one colour and line style on every page and the pages read as one
document:

- **Page.** ``PAGE_SIZE`` (11 x 7 in, landscape) at ``PAGE_DPI``; a header
  band with a bold title, an optional muted subtitle and one legend row for
  the whole page; panels in a fixed content rectangle (no tight layout, so
  every PNG has the same pixel size).
- **Series.** ``series_styles(labels)``: the first label is the reference,
  drawn in the theme ink with a faint fill (never a palette colour); models
  take the Studio palette in order with solid, dashed, dash-dot and dotted
  lines.
- **Ratio panels.** Below the main panel (height ratio 3:1): an ink line at
  1, the reference relative statistical error as a faint band, and every
  model as ``sample / reference``. The y range is the smallest of
  ``RATIO_RANGES`` that holds 90 % of the well-measured bins; clipped bins
  get a small triangle at the edge.
- **2D.** Densities on a log scale with ``sequential_cmap``; differences as
  pulls ``(sample - reference) / sigma`` with ``diverging_cmap`` on +-5.
- **Text.** Axis labels carry units, symbols go through mathtext
  (``axis_label`` / ``observable_title``).
"""
from __future__ import annotations

import contextlib
import contextvars
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PathCollection, QuadMesh
from matplotlib.colors import LogNorm, Normalize
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from nutmeg.plotting.style import (
    PALETTE,
    diverging_cmap,
    nutmeg_rc,
    sequential_cmap,
    theme_colors,
)

PAGE_SIZE: tuple[float, float] = (11.0, 7.0)
PAGE_DPI = 150
_DENSE_SCATTER_RASTER_THRESHOLD = 300
_PAGE_OUTPUT_MODE: contextvars.ContextVar[tuple[bool, bool] | None] = contextvars.ContextVar(
    "nutmeg_page_output_mode",
    default=None,
)
_COLLECTED_FIGURES: contextvars.ContextVar[list[tuple[Path, Figure]] | None] = contextvars.ContextVar(
    "nutmeg_collected_figures",
    default=None,
)
#: Model line styles in assignment order (solid, dashed, dash-dot, dotted).
MODEL_DASHES: tuple[Any, ...] = ("-", (0, (4.2, 1.7)), (0, (6.0, 1.8, 1.4, 1.8)), (0, (1.3, 1.5)))
MODEL_MARKERS = ("o", "s", "D", "^")
RATIO_RANGES: tuple[tuple[float, float], ...] = ((0.8, 1.2), (0.5, 1.5), (0.0, 2.0))
PULL_LIMIT = 5.0
REFERENCE_LINEWIDTH = 1.5
MODEL_LINEWIDTH = 1.9
RATIO_YLABEL = "ratio"

# header geometry (inches)
_HEADER_TOP = 0.16
_TITLE_H = 0.34
_SUBTITLE_H = 0.25
_LEGEND_H = 0.32
_HEADER_GAP = 0.16
_LEFT, _RIGHT, _BOTTOM = 0.85, 0.30, 0.62


@dataclass(frozen=True)
class SeriesStyle:
    label: str
    color: str
    linestyle: Any
    linewidth: float
    reference: bool
    fill: str | None
    marker: str
    index: int

    def line_kw(self) -> dict[str, Any]:
        return {"color": self.color, "linestyle": self.linestyle, "linewidth": self.linewidth}


def series_styles(labels: Sequence[str]) -> list[SeriesStyle]:
    """One style per sample. The first label is the reference (ink + faint fill), the rest take the palette in order."""
    theme = theme_colors()
    styles: list[SeriesStyle] = []
    for i, label in enumerate(labels):
        if i == 0:
            styles.append(SeriesStyle(str(label), theme["ink"], "-", REFERENCE_LINEWIDTH, True, theme["faint"], "o", 0))
            continue
        k = i - 1
        dash = MODEL_DASHES[(k + k // len(PALETTE)) % len(MODEL_DASHES)]
        styles.append(
            SeriesStyle(str(label), PALETTE[k % len(PALETTE)], dash, MODEL_LINEWIDTH, False, None,
                        MODEL_MARKERS[k % len(MODEL_MARKERS)], i)
        )
    return styles


def validation_rc(scale: float = 1.0) -> dict[str, Any]:
    """House rc for validation pages. The colour cycle starts with the ink so legacy two-series pages that draw the
    reference first get the reference convention for free."""
    rc = nutmeg_rc(scale=scale)
    rc["axes.prop_cycle"] = mpl.cycler(color=[theme_colors()["ink"], *PALETTE])
    rc["savefig.dpi"] = PAGE_DPI
    rc["figure.dpi"] = 100
    rc["legend.handlelength"] = 2.4
    rc["pdf.fonttype"] = 42
    rc["ps.fonttype"] = 42
    rc["pdf.compression"] = 9
    return rc


@contextlib.contextmanager
def validation_style(scale: float = 1.0) -> Iterator[None]:
    with mpl.rc_context(validation_rc(scale=scale)):
        yield


def current_page_output_mode() -> tuple[bool, bool]:
    """Return active ``(write_pdf, write_png)`` page output settings.

    Outside an explicit :func:`page_output_mode` scope, standalone calls write
    both vector ``.pdf`` pages and ``.png`` files for backwards compatibility.
    Validation entrypoints enter ``page_output_mode(pdf=True, png=keep_pngs)``
    with ``keep_pngs=False`` by default.
    """
    mode = _PAGE_OUTPUT_MODE.get()
    return (True, True) if mode is None else mode


@contextlib.contextmanager
def page_output_mode(*, pdf: bool = True, png: bool = False) -> Iterator[None]:
    """Scope which per-page artifacts :func:`save_page` emits (vector PDF and/or PNG)."""
    token = _PAGE_OUTPUT_MODE.set((bool(pdf), bool(png)))
    try:
        yield
    finally:
        _PAGE_OUTPUT_MODE.reset(token)


@contextlib.contextmanager
def collect_saved_figures() -> Iterator[list[tuple[Path, Figure]]]:
    """Collect live ``(path, Figure)`` pairs passed to :func:`save_page` for multi-page ``PdfPages`` assembly."""
    bucket: list[tuple[Path, Figure]] = []
    token = _COLLECTED_FIGURES.set(bucket)
    try:
        yield bucket
    finally:
        _COLLECTED_FIGURES.reset(token)


def _rasterize_heavy_artists(fig: Figure) -> None:
    """Rasterize 2D meshes/images and dense scatters only, keeping 1D lines and text vector."""
    for ax in fig.axes:
        for image in getattr(ax, "images", ()):
            if isinstance(image, AxesImage):
                image.set_rasterized(True)
        for coll in getattr(ax, "collections", ()):
            if isinstance(coll, QuadMesh):
                coll.set_rasterized(True)
            elif isinstance(coll, PathCollection):
                try:
                    n_pts = len(coll.get_offsets())
                except Exception:  # noqa: BLE001
                    n_pts = 0
                if n_pts > _DENSE_SCATTER_RASTER_THRESHOLD:
                    coll.set_rasterized(True)


# --------------------------------------------------------------------------------------------- labels
_SPECIES_TEX = {
    "p": "p",
    "n": "n",
    "pi": r"$\pi^\pm$",
    "pi_plus": r"$\pi^+$",
    "pi_minus": r"$\pi^-$",
    "pi0": r"$\pi^0$",
    "gamma": r"$\gamma$",
    "k": "K",
}
_SPECIES_WORD = {
    "p": "proton",
    "n": "neutron",
    "pi": r"charged pion",
    "pi_plus": r"$\pi^+$",
    "pi_minus": r"$\pi^-$",
    "pi0": r"$\pi^0$",
    "gamma": "photon",
    "k": "kaon",
}

# name: (axis label with unit, page title)
_LABELS: dict[str, tuple[str, str]] = {
    "projectile_energy_GeV": (r"$E_{\mathrm{beam}}$ [GeV]", "Incoming lepton energy"),
    "q": (r"$|\vec{q}\,|$ [GeV]", r"Momentum transfer $|\vec{q}\,|$"),
    "omega": (r"$\omega$ [GeV]", r"Energy transfer $\omega$"),
    "Q2": (r"$Q^2$ [GeV$^2$]", r"Four-momentum transfer $Q^2$"),
    "W_leptonic": (r"$W$ from the lepton [GeV]", r"Hadronic invariant mass $W$ (from the lepton)"),
    "x": (r"Bjorken $x$", r"Bjorken $x$"),
    "y": (r"inelasticity $y$", r"Inelasticity $y$"),
    "lepton_p": (r"$p_\ell$ [GeV]", r"Outgoing lepton momentum $p_\ell$"),
    "lepton_theta_deg": (r"$\theta_\ell$ [deg]", r"Outgoing lepton angle $\theta_\ell$"),
    "lepton_costheta": (r"$\cos\theta_\ell$", r"Outgoing lepton $\cos\theta_\ell$"),
    "lepton_phi_deg": (r"$\phi_\ell$ [deg]", r"Outgoing lepton azimuth $\phi_\ell$"),
    "lepton_pt": (r"$p_{T,\ell}$ [GeV]", r"Outgoing lepton $p_T$"),
    "lepton_pz": (r"$p_{z,\ell}$ [GeV]", r"Outgoing lepton $p_z$"),
    "multiplicity": ("final-state multiplicity", "Final-state multiplicity"),
    "n_p": (r"$N_p$", "Proton multiplicity"),
    "n_n": (r"$N_n$", "Neutron multiplicity"),
    "n_pi": (r"$N_\pi$", "Pion multiplicity"),
    "n_gamma": (r"$N_\gamma$", "Photon multiplicity"),
    "n_k": (r"$N_K$", "Kaon multiplicity"),
    "n_other": (r"$N_{\mathrm{other}}$", "Other-particle multiplicity"),
    "h_visible_E": (r"$E_{\mathrm{vis}}$ [GeV]", "Visible hadronic energy"),
    "sum_visible_p": (r"$|\sum\vec{p}_{\mathrm{vis}}|$ [GeV]", "Visible hadronic momentum sum"),
    "sum_visible_pt": (r"$p_T^{\mathrm{vis}}$ [GeV]", r"Visible hadronic $p_T$"),
    "sum_visible_pz": (r"$p_z^{\mathrm{vis}}$ [GeV]", r"Visible hadronic $p_z$"),
    "sum_visible_theta_deg": (r"$\theta_{\mathrm{vis}}$ [deg]", "Visible hadronic momentum-sum angle"),
    "missing_energy": (r"$E_{\mathrm{miss}}$ [GeV]", "Missing energy"),
    "missing_momentum": (r"$p_{\mathrm{miss}}$ [GeV]", "Missing momentum"),
    "delta_pT": (r"$\delta p_T$ [GeV]", r"TKI $\delta p_T$"),
    "delta_phi_T_deg": (r"$\delta\phi_T$ [deg]", r"TKI $\delta\phi_T$"),
    "delta_alpha_T_deg": (r"$\delta\alpha_T$ [deg]", r"TKI $\delta\alpha_T$"),
    "cc0pi1p_delta_pT": (r"$\delta p_T$ [GeV]", r"TKI $\delta p_T$, CC$0\pi1p$ (mockexp thresholds)"),
    "cc0pi1p_delta_phi_T_deg": (r"$\delta\phi_T$ [deg]", r"TKI $\delta\phi_T$, CC$0\pi1p$ (mockexp thresholds)"),
    "cc0pi1p_delta_alpha_T_deg": (r"$\delta\alpha_T$ [deg]", r"TKI $\delta\alpha_T$, CC$0\pi1p$ (mockexp thresholds)"),
    "leading_hadron_momentum_fraction": ("leading-hadron momentum fraction", "Leading-hadron momentum fraction"),
    "top2_hadron_momentum_fraction": ("top-2 hadron momentum fraction", "Top-2 hadron momentum fraction"),
    "top3_hadron_momentum_fraction": ("top-3 hadron momentum fraction", "Top-3 hadron momentum fraction"),
    "remnant_A": (r"remnant $A$", r"Remnant mass number $A$"),
    "remnant_Z": (r"remnant $Z$", r"Remnant charge $Z$"),
    "remnant_N": (r"remnant $N$", r"Remnant neutron number $N$"),
    "remnant_px": (r"$p_{x,\mathrm{rem}}$ [GeV]", r"Remnant $p_x$"),
    "remnant_py": (r"$p_{y,\mathrm{rem}}$ [GeV]", r"Remnant $p_y$"),
    "remnant_pz": (r"$p_{z,\mathrm{rem}}$ [GeV]", r"Remnant $p_z$"),
    "remnant_pt": (r"$p_{T,\mathrm{rem}}$ [GeV]", r"Remnant $p_T$"),
    "remnant_p": (r"$p_{\mathrm{rem}}$ [GeV]", "Remnant momentum"),
    "remnant_E": (r"$E_{\mathrm{rem}}$ [GeV]", "Remnant energy"),
    "remnant_mass": (r"$M_{\mathrm{rem}}$ [GeV]", "Remnant mass"),
    "remnant_excitation": (r"$E^*_{\mathrm{rem}}$ [GeV]", "Remnant excitation energy"),
    "remnant_theta_deg": (r"$\theta_{\mathrm{rem}}$ [deg]", "Remnant angle"),
    "remnant_missing_mass": (r"$M_{\mathrm{miss}}$ [GeV]", "Remnant missing mass"),
    "remnant_missing_mass_minus_ground": (r"$M_{\mathrm{miss}} - M_{\mathrm{g.s.}}$ [GeV]", "Missing mass above the ground state"),
    "closure_norm": (r"$|\Delta p^\mu|_{\mathrm{closure}}$ [GeV]", "Four-momentum closure residual"),
    "closure_E": (r"$\Delta E_{\mathrm{closure}}$ [GeV]", "Closure residual, energy"),
    "closure_px": (r"$\Delta p_{x,\mathrm{closure}}$ [GeV]", r"Closure residual, $p_x$"),
    "closure_py": (r"$\Delta p_{y,\mathrm{closure}}$ [GeV]", r"Closure residual, $p_y$"),
    "closure_pz": (r"$\Delta p_{z,\mathrm{closure}}$ [GeV]", r"Closure residual, $p_z$"),
    "p4_residual_E": (r"$\Delta E$ [GeV]", "Four-momentum residual, energy"),
    "p4_residual_px": (r"$\Delta p_x$ [GeV]", r"Four-momentum residual, $p_x$"),
    "p4_residual_py": (r"$\Delta p_y$ [GeV]", r"Four-momentum residual, $p_y$"),
    "p4_residual_pz": (r"$\Delta p_z$ [GeV]", r"Four-momentum residual, $p_z$"),
    "p4_residual_norm": (r"$|\Delta p^\mu|$ [GeV]", "Four-momentum residual norm"),
    "charge_residual": (r"$\Delta Q$", "Charge residual"),
    "baryon_residual": (r"$\Delta B$", "Baryon-number residual"),
}

_RATE_LABELS = {
    "topology_0pi": r"$0\pi$",
    "topology_1pi": r"$1\pi$",
    "topology_multi_pi": r"$\geq2\pi$",
    "topology_Np": r"$\geq1p$",
    "topology_1p0pi": r"$1p0\pi$",
    "topology_multip0pi": r"$\geq2p\,0\pi$",
    "topology_qe_like": "QE-like",
    "topology_photon_rich": r"$\gamma$-rich",
    "topology_neutron_rich": "n-rich",
    "topology_other": "other",
    "continuation_cc_like": "CC-like",
    "continuation_nc_like": "NC-like",
    "missing_continuation": "missing lepton",
    "extra_continuation": "extra lepton",
    "negative_omega": r"$\omega<0$",
    "negative_y": r"$y<0$",
    "empty_event": "empty event",
    "near_empty_event": "near-empty event",
    "remnant_present": "remnant present",
    "invalid_remnant_AZ": r"invalid remnant $A/Z$",
    "invalid_remnant_closure": "invalid remnant closure",
    "remnant_mass_approximated": "remnant mass approx.",
    "has_nonfinite": "non-finite values",
    "has_negative_energy": "negative energy",
}


def rate_label(name: str) -> str:
    return _RATE_LABELS.get(name, name.replace("topology_", "").replace("_", " "))


def _hadron_label(name: str) -> tuple[str, str] | None:
    for rank in ("leading", "subleading"):
        if not name.startswith(rank + "_"):
            continue
        rest = name[len(rank) + 1:]
        for prefix in sorted(_SPECIES_TEX, key=len, reverse=True):
            if not rest.startswith(prefix + "_"):
                continue
            quantity = rest[len(prefix) + 1:]
            sp = _SPECIES_TEX[prefix]
            word = _SPECIES_WORD[prefix]
            if quantity == "p":
                return (r"$p$ [GeV]", f"{rank.capitalize()} {word} momentum")
            if quantity == "theta_deg":
                return (r"$\theta$ [deg]", f"{rank.capitalize()} {word} angle")
            if quantity in {"px", "py", "pz"}:
                comp = quantity[1]
                return (fr"$p_{comp}$ [GeV]", f"{rank.capitalize()} {word} $p_{comp}$")
            _ = sp
    return None


def axis_label(name: str) -> str:
    """Axis label with unit for an observable-table column."""
    if name in _LABELS:
        return _LABELS[name][0]
    if name in _RATE_LABELS:
        return f"{rate_label(name)} fraction"
    hadron = _hadron_label(name)
    if hadron is not None:
        return hadron[0]
    return name.replace("_", " ")


def observable_title(name: str) -> str:
    """Short page / panel title for an observable-table column."""
    if name in _LABELS:
        return _LABELS[name][1]
    if name in _RATE_LABELS:
        return f"{rate_label(name)} fraction"
    hadron = _hadron_label(name)
    if hadron is not None:
        return hadron[1]
    text = name.replace("_", " ")
    return text[:1].upper() + text[1:]


def density_ylabel(xlabel: str, what: str = "fraction of events") -> str:
    """'fraction of events / <unit>' from the unit in brackets of an axis label ('/ unit' when there is none)."""
    import re

    match = re.search(r"\[([^\]]+)\]\s*$", xlabel.split(" (")[0].strip()) or re.search(r"\[([^\]]+)\]", xlabel)
    unit = match.group(1) if match else "unit"
    return f"{what} / {unit}"


def species_label(prefix: str) -> str:
    return _SPECIES_TEX.get(prefix, prefix)


_SPECIES_TITLE = {
    "p": "Protons",
    "n": "Neutrons",
    "pi": r"Charged pions",
    "pi_plus": r"$\pi^+$",
    "pi_minus": r"$\pi^-$",
    "pi0": r"$\pi^0$",
    "gamma": "Photons",
    "k": "Kaons",
}


def species_title(prefix: str) -> str:
    return _SPECIES_TITLE.get(prefix, prefix)


# ---------------------------------------------------------------------------------------------- pages
def _inch(fig: Figure, x: float, axis: str) -> float:
    w, h = fig.get_size_inches()
    return x / (w if axis == "x" else h)


def legend_handles(styles: Sequence[SeriesStyle]) -> list[Any]:
    handles: list[Any] = []
    for s in styles:
        if s.reference:
            handles.append(Patch(facecolor=s.fill, edgecolor=s.color, linewidth=s.linewidth, label=s.label))
        else:
            handles.append(Line2D([], [], color=s.color, linestyle=s.linestyle, linewidth=s.linewidth, label=s.label))
    return handles


def new_page(
    title: str,
    *,
    subtitle: str | None = None,
    styles: Sequence[SeriesStyle] | None = None,
    size: tuple[float, float] = PAGE_SIZE,
    legend: bool = True,
) -> tuple[Figure, tuple[float, float, float, float]]:
    """A blank validation page with its header drawn. Returns (figure, content rect (left, bottom, right, top))."""
    fig = Figure(figsize=size)
    FigureCanvasAgg(fig)
    theme = theme_colors()
    w, h = size
    y = h - _HEADER_TOP
    left = _LEFT / w
    fig.text(left, y / h, title, ha="left", va="top", fontsize=mpl.rcParams["axes.titlesize"] * 1.18,
             fontweight="bold", color=theme["ink"])
    y -= _TITLE_H
    if subtitle:
        fig.text(left, y / h, subtitle, ha="left", va="top", fontsize=mpl.rcParams["legend.fontsize"],
                 color=theme["muted"])
        y -= _SUBTITLE_H
    if legend and styles:
        handles = legend_handles(styles)
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(left - 0.006, (y + 0.04) / h),
                   ncol=len(handles), frameon=False, borderaxespad=0.0, columnspacing=1.6, handletextpad=0.6)
        y -= _LEGEND_H
    top = (y - _HEADER_GAP) / h
    rect = (left, _BOTTOM / h, 1.0 - _RIGHT / w, top)
    return fig, rect


@dataclass
class Panel:
    main: Any
    ratio: Any | None = None


def panel_grid(
    fig: Figure,
    rect: tuple[float, float, float, float],
    nrows: int = 1,
    ncols: int = 1,
    *,
    ratio: bool = False,
    wspace: float = 0.30,
    hspace: float = 0.42,
    ratio_height: float = 1.0,
    main_height: float = 3.0,
) -> list[list[Panel]]:
    left, bottom, right, top = rect
    grid = fig.add_gridspec(nrows, ncols, left=left, right=right, bottom=bottom, top=top, wspace=wspace, hspace=hspace)
    panels: list[list[Panel]] = []
    for r in range(nrows):
        row: list[Panel] = []
        for c in range(ncols):
            if ratio:
                sub = grid[r, c].subgridspec(2, 1, height_ratios=(main_height, ratio_height), hspace=0.06)
                ax = fig.add_subplot(sub[0])
                rax = fig.add_subplot(sub[1], sharex=ax)
                ax.tick_params(labelbottom=False)
                row.append(Panel(ax, rax))
            else:
                row.append(Panel(fig.add_subplot(grid[r, c])))
        panels.append(row)
    return panels


def save_page(
    fig: Figure,
    path: str | Path,
    *,
    write_pdf: bool | None = None,
    write_png: bool | None = None,
    dpi: int = PAGE_DPI,
    facecolor: str | None = None,
) -> Path:
    """Save a validation page as a vector PDF (default) and optionally a PNG.

    Returns ``Path(path)`` (the canonical manifest path, typically ``*.png``)
    so downstream manifest registration is unchanged regardless of whether
    standalone PNGs are retained.
    """
    path = Path(path)
    default_pdf, default_png = current_page_output_mode()
    do_pdf = default_pdf if write_pdf is None else bool(write_pdf)
    do_png = default_png if write_png is None else bool(write_png)
    fc = theme_colors()["surface"] if facecolor is None else facecolor
    if path.suffix.lower() == ".pdf":
        pdf_path = path
        png_path = path.with_suffix(".png")
        do_pdf = True
    else:
        pdf_path = path.with_suffix(".pdf")
        png_path = path
    if do_pdf or do_png:
        path.parent.mkdir(parents=True, exist_ok=True)
    if do_pdf:
        _rasterize_heavy_artists(fig)
        with mpl.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42, "pdf.compression": 9}):
            fig.savefig(pdf_path, format="pdf", dpi=dpi, facecolor=fc)
    if do_png:
        fig.savefig(png_path, dpi=dpi, facecolor=fc)
    bucket = _COLLECTED_FIGURES.get()
    if bucket is not None:
        bucket.append((path, fig))
    return path


def panel_title(ax: Any, text: str) -> None:
    ax.set_title(text, loc="left", fontsize=mpl.rcParams["axes.titlesize"] * 0.92, fontweight="bold")


def empty_panel(ax: Any, text: str = "no entries") -> None:
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", color=theme_colors()["muted"],
            fontsize=mpl.rcParams["legend.fontsize"])


# ----------------------------------------------------------------------------------------- histograms
def draw_hist(ax: Any, edges: np.ndarray, values: np.ndarray, style: SeriesStyle) -> None:
    edges = np.asarray(edges, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if style.reference:
        ax.stairs(np.nan_to_num(values, nan=0.0), edges, fill=True, color=style.fill, linewidth=0)
        ax.stairs(values, edges, color=style.color, linewidth=style.linewidth)
    else:
        ax.stairs(values, edges, color=style.color, linestyle=style.linestyle, linewidth=style.linewidth)


def _ratio_arrays(values: np.ndarray, ref: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.asarray(values, dtype=np.float64) / np.asarray(ref, dtype=np.float64)
    out[~np.isfinite(out)] = np.nan
    return out


def choose_ratio_range(ratios: Iterable[np.ndarray], informative: np.ndarray | None = None) -> tuple[float, float]:
    """Smallest of RATIO_RANGES holding 90 % of the informative ratio values (all finite ones when no mask is given)."""
    pooled: list[np.ndarray] = []
    for r in ratios:
        r = np.asarray(r, dtype=np.float64)
        sel = np.isfinite(r)
        if informative is not None and informative.shape == r.shape:
            sel &= informative
        pooled.append(np.abs(r[sel] - 1.0))
    dev = np.concatenate(pooled) if pooled else np.asarray([])
    if dev.size == 0:
        return RATIO_RANGES[1]
    q = float(np.percentile(dev, 90.0))
    for lo, hi in RATIO_RANGES:
        if q <= 0.85 * (hi - 1.0):
            return (lo, hi)
    return RATIO_RANGES[-1]


def ratio_ticks(lim: tuple[float, float]) -> list[float]:
    """Interior ticks only, so ratio tick labels never collide with the main panel above."""
    lo, hi = lim
    half = 0.5 * (hi - lo)
    return [1.0 - 0.5 * half, 1.0, 1.0 + 0.5 * half] if lo < 1.0 < hi else [0.5 * (lo + hi)]


def _finish_ratio_axis(rax: Any, lim: tuple[float, float]) -> None:
    rax.set_ylim(*lim)
    rax.set_yticks(ratio_ticks(lim))
    rax.set_ylabel(RATIO_YLABEL, fontsize=mpl.rcParams["ytick.labelsize"])
    rax.grid(True, axis="y")
    rax.grid(False, axis="x")


def _mark_clipped(rax: Any, x: np.ndarray, r: np.ndarray, lim: tuple[float, float], color: str,
                  informative: np.ndarray | None = None) -> None:
    lo, hi = lim
    span = hi - lo
    keep = np.isfinite(r)
    if informative is not None and informative.shape == r.shape:
        keep &= informative
    up = keep & (r > hi)
    dn = keep & (r < lo)
    if up.any():
        rax.plot(x[up], np.full(int(up.sum()), hi - 0.06 * span), linestyle="none", marker="^", markersize=3.2,
                 color=color, clip_on=False)
    if dn.any():
        rax.plot(x[dn], np.full(int(dn.sum()), lo + 0.06 * span), linestyle="none", marker="v", markersize=3.2,
                 color=color, clip_on=False)


def draw_ratio(
    rax: Any,
    edges: np.ndarray,
    ref: np.ndarray,
    ref_err: np.ndarray | None,
    series: Sequence[tuple[SeriesStyle, np.ndarray]],
    *,
    ylim: tuple[float, float] | None = None,
    max_bins: int | None = None,
) -> tuple[float, float]:
    """Ratio panel for histograms: reference band, ink line at 1, model / reference stairs. Returns the y range.
    Ratios are drawn only where the reference relative error is below 50 %. max_bins merges adjacent bins of the
    (per-unit) densities for the ratio only, for very fine main panels."""
    theme = theme_colors()
    edges = np.asarray(edges, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    if max_bins is not None and ref.size > max_bins:
        native = edges
        edges, ref, ref_err = rebin_for_display(native, ref, ref_err, max_bins, density=True)
        series = [(style, rebin_for_display(native, values, None, max_bins, density=True)[1]) for style, values in series]
    centers = 0.5 * (edges[1:] + edges[:-1])
    informative = np.zeros(ref.shape, dtype=bool)
    if ref_err is not None:
        rel = np.abs(_ratio_arrays(np.asarray(ref_err, dtype=np.float64), ref))
        informative = np.isfinite(rel) & (rel < 0.2)
        band = np.where(np.isfinite(rel) & (rel < 0.5), rel, np.nan)
        rax.stairs(1.0 + band, edges, baseline=1.0 - band, fill=True, color=theme["faint"], linewidth=0)
    else:
        informative = ref > 0
    rax.axhline(1.0, color=theme["ink"], linewidth=0.9)
    drawable = np.ones(ref.shape, dtype=bool)
    if ref_err is not None:
        drawable = np.isfinite(rel) & (rel < 0.5)
    ratios = []
    for style, values in series:
        r = _ratio_arrays(values, ref)
        ratios.append(r)
        rax.stairs(np.where(drawable, r, np.nan), edges, baseline=None, color=style.color, linestyle=style.linestyle,
                   linewidth=max(style.linewidth - 0.6, 1.0))
    lim = ylim or choose_ratio_range(ratios, informative if informative.any() else None)
    for (style, _values), r in zip(series, ratios):
        _mark_clipped(rax, centers, r, lim, style.color, informative if informative.any() else None)
    _finish_ratio_axis(rax, lim)
    return lim


def draw_ratio_points(
    rax: Any,
    x: np.ndarray,
    ref: np.ndarray,
    ref_err: np.ndarray | None,
    series: Sequence[tuple[SeriesStyle, np.ndarray, np.ndarray | None]],
    *,
    offsets: Sequence[float] | None = None,
    band_halfwidth: float | np.ndarray | None = None,
    ylim: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """Ratio panel for point estimates (rates, profile means): reference band, model / reference points with error bars."""
    theme = theme_colors()
    x = np.asarray(x, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    informative = ref > 0
    if ref_err is not None:
        rel = np.abs(_ratio_arrays(np.asarray(ref_err, dtype=np.float64), ref))
        informative = np.isfinite(rel) & (rel < 0.2) & (ref > 0)
        if band_halfwidth is None:
            rax.fill_between(x, 1.0 - np.nan_to_num(rel, nan=0.0), 1.0 + np.nan_to_num(rel, nan=0.0), color=theme["faint"],
                             linewidth=0, step=None)
        else:
            hw = np.broadcast_to(np.asarray(band_halfwidth, dtype=np.float64), x.shape)
            for xi, ri, hwi in zip(x, rel, hw):
                if np.isfinite(ri):
                    rax.fill_between([xi - hwi, xi + hwi], [1 - ri, 1 - ri], [1 + ri, 1 + ri], color=theme["faint"], linewidth=0)
    rax.axhline(1.0, color=theme["ink"], linewidth=0.9)
    ratios = []
    for k, (style, values, errors) in enumerate(series):
        r = _ratio_arrays(values, ref)
        ratios.append(r)
        e = None if errors is None else np.abs(_ratio_arrays(np.asarray(errors, dtype=np.float64), ref))
        dx = 0.0 if offsets is None else float(offsets[k])
        ok = np.isfinite(r)
        rax.errorbar(x[ok] + dx, r[ok], yerr=None if e is None else np.nan_to_num(e[ok], nan=0.0), fmt=style.marker,
                     markersize=3.4, color=style.color, elinewidth=0.9, capsize=0, linestyle="none")
    lim = ylim or choose_ratio_range(ratios, informative if informative.any() else None)
    for k, ((style, _v, _e), r) in enumerate(zip(series, ratios)):
        dx = 0.0 if offsets is None else float(offsets[k])
        _mark_clipped(rax, x + dx, r, lim, style.color)
    _finish_ratio_axis(rax, lim)
    return lim


def draw_profile(ax: Any, x: np.ndarray, mean: np.ndarray, sem: np.ndarray | None, style: SeriesStyle,
                 *, offset: float = 0.0) -> None:
    """Profile / rate curve: reference as an ink line over a faint +-1 sigma band, models as markers with error bars."""
    x = np.asarray(x, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    ok = np.isfinite(mean)
    if not ok.any():
        return
    if style.reference:
        if sem is not None:
            s = np.nan_to_num(np.asarray(sem, dtype=np.float64), nan=0.0)
            ax.fill_between(x[ok], (mean - s)[ok], (mean + s)[ok], color=style.fill, linewidth=0)
        ax.plot(x[ok], mean[ok], color=style.color, linewidth=style.linewidth)
        return
    ax.plot(x[ok] + offset, mean[ok], color=style.color, linestyle=style.linestyle, linewidth=max(style.linewidth - 0.5, 1.0))
    ax.errorbar(x[ok] + offset, mean[ok], yerr=None if sem is None else np.nan_to_num(np.asarray(sem)[ok], nan=0.0),
                fmt=style.marker, markersize=3.0, color=style.color, elinewidth=0.8, capsize=0, linestyle="none")


def draw_grouped_bars(
    ax: Any,
    styles: Sequence[SeriesStyle],
    values: Sequence[np.ndarray],
    errors: Sequence[np.ndarray] | None = None,
    *,
    width_total: float = 0.82,
) -> np.ndarray:
    """Grouped bars, one group per category. Reference bar = faint fill + ink edge. Returns the per-series x offsets."""
    n = max(len(styles), 1)
    width = min(width_total / n, 0.3)
    offsets = (np.arange(n, dtype=np.float64) - (n - 1) / 2.0) * width
    idx = np.arange(len(np.asarray(values[0])), dtype=np.float64) if values else np.asarray([])
    for k, style in enumerate(styles):
        v = np.asarray(values[k], dtype=np.float64)
        e = None if errors is None else np.nan_to_num(np.asarray(errors[k], dtype=np.float64), nan=0.0)
        if style.reference:
            ax.bar(idx + offsets[k], v, width=width, color=style.fill, edgecolor=style.color, linewidth=1.0)
        else:
            ax.bar(idx + offsets[k], v, width=width, color=style.color, edgecolor="none", alpha=0.92)
        if e is not None:
            ax.errorbar(idx + offsets[k], v, yerr=e, fmt="none", ecolor=theme_colors()["spine"], elinewidth=0.8, capsize=0)
    return offsets


def draw_density(ax: Any, x_edges: np.ndarray, y_edges: np.ndarray, density: np.ndarray, *, vmax: float,
                 vmin: float | None = None) -> Any:
    d = np.asarray(density, dtype=np.float64)
    vmin = vmin if vmin is not None else max(vmax * 1.0e-4, 1.0e-12)
    masked = np.ma.masked_where(~(d > 0), d)
    return ax.pcolormesh(x_edges, y_edges, masked.T, cmap=sequential_cmap(), norm=LogNorm(vmin=vmin, vmax=max(vmax, vmin * 10)),
                         rasterized=True)


def draw_pull(ax: Any, x_edges: np.ndarray, y_edges: np.ndarray, pull: np.ndarray) -> Any:
    p = np.asarray(pull, dtype=np.float64)
    masked = np.ma.masked_where(~np.isfinite(p), p)
    return ax.pcolormesh(x_edges, y_edges, masked.T, cmap=diverging_cmap(), norm=Normalize(-PULL_LIMIT, PULL_LIMIT),
                         rasterized=True)


def style_colorbar(cbar: Any, label: str) -> None:
    theme = theme_colors()
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(labelsize=0.85 * mpl.rcParams["ytick.labelsize"], length=2.5, color=theme["muted"])
    cbar.set_label(label, fontsize=0.9 * mpl.rcParams["legend.fontsize"], color=theme["muted"])


def finite_quantile_range(values: Iterable[np.ndarray], lo: float = 0.5, hi: float = 99.5) -> tuple[float, float] | None:
    pooled = [np.asarray(v, dtype=np.float64).reshape(-1) for v in values]
    pooled = [v[np.isfinite(v)] for v in pooled]
    pooled = [v for v in pooled if v.size]
    if not pooled:
        return None
    allv = np.concatenate(pooled)
    a, b = float(np.percentile(allv, lo)), float(np.percentile(allv, hi))
    if not (math.isfinite(a) and math.isfinite(b)) or b <= a:
        return None
    return a, b


def reference_subtitle(reference_label: str, extra: str | None = None) -> str:
    parts = [f"ratio = sample / {reference_label}; band = reference stat. error"]
    if extra:
        parts.insert(0, extra)
    return "  ·  ".join(parts)


def rebin_for_display(edges: np.ndarray, values: np.ndarray, errors: np.ndarray | None, max_bins: int,
                      *, density: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Merge adjacent bins (factor ceil(n / max_bins)) for display only; sidecars keep the native binning.
    density=True: values are per unit and are width-averaged; otherwise they are summed. Errors add in quadrature."""
    edges = np.asarray(edges, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    n = values.size
    k = int(math.ceil(n / max(int(max_bins), 1)))
    if k <= 1:
        return edges, values, errors
    idx = np.arange(0, n, k)
    new_edges = np.append(edges[idx], edges[-1])
    widths = np.diff(edges)
    if density:
        content = np.add.reduceat(np.nan_to_num(values) * widths, idx)
        new_values = content / np.diff(new_edges)
    else:
        new_values = np.add.reduceat(np.nan_to_num(values), idx)
    new_errors = None
    if errors is not None:
        err = np.nan_to_num(np.asarray(errors, dtype=np.float64))
        if density:
            new_errors = np.sqrt(np.add.reduceat((err * widths) ** 2, idx)) / np.diff(new_edges)
        else:
            new_errors = np.sqrt(np.add.reduceat(err ** 2, idx))
    return new_edges, new_values, new_errors


def rate_bars_page(
    plot_path: str | Path,
    names: Sequence[str],
    labels: Sequence[str],
    rates: Sequence[np.ndarray],
    errors: Sequence[np.ndarray],
    *,
    title: str,
    extra: str | None = None,
    log_scale: bool = True,
    tick_labels: Sequence[str] | None = None,
) -> Path:
    """Grouped-bar page of event fractions (one group per name, one bar per sample) with a ratio panel below."""
    styles = series_styles(list(labels))
    with validation_style():
        fig, rect = new_page(title, subtitle=reference_subtitle(labels[0], extra), styles=styles)
        rect = (rect[0], rect[1] + 0.55 / fig.get_size_inches()[1], rect[2], rect[3])
        ((panel,),) = panel_grid(fig, rect, 1, 1, ratio=True, main_height=2.4, ratio_height=1.0)
        offsets = draw_grouped_bars(panel.main, styles, rates, errors)
        idx = np.arange(len(names), dtype=np.float64)
        pooled = np.concatenate([np.asarray(r, dtype=np.float64) for r in rates]) if len(rates) else np.asarray([])
        positive = pooled[np.isfinite(pooled) & (pooled > 0.0)]
        if log_scale and positive.size:
            panel.main.set_yscale("log")
            panel.main.set_ylim(max(float(positive.min()) * 0.5, 1.0e-6), 1.6)
        else:
            top = float(np.nanmax(pooled)) if pooled.size and np.isfinite(pooled).any() else 1.0
            panel.main.set_ylim(0.0, max(top * 1.15, 1.0e-3))
        panel.main.set_ylabel("event fraction")
        panel.main.grid(False, axis="x")
        draw_ratio_points(
            panel.ratio,
            idx,
            rates[0],
            errors[0],
            [(style, rates[k], errors[k]) for k, style in enumerate(styles) if k > 0],
            offsets=list(offsets[1:]),
            band_halfwidth=0.42,
        )
        panel.ratio.set_xticks(idx)
        panel.ratio.set_xticklabels(list(tick_labels) if tick_labels is not None else [rate_label(n) for n in names],
                                    rotation=40 if len(names) > 4 else 0, ha="right" if len(names) > 4 else "center")
        panel.ratio.set_xlim(-0.6, len(names) - 0.4)
        return save_page(fig, plot_path)


def overlay_page(
    plot_path: str | Path,
    edges: np.ndarray,
    labels: Sequence[str],
    densities: Sequence[np.ndarray | None],
    errors: Sequence[np.ndarray | None],
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    extra: str | None = None,
    max_display_bins: int = 120,
    density: bool = True,
) -> Path:
    """Single overlay page: reference fill + ink, models in palette styles, ratio panel below."""
    styles = series_styles(list(labels))
    native = np.asarray(edges, dtype=np.float64)
    with validation_style():
        fig, rect = new_page(title, subtitle=reference_subtitle(labels[0], extra), styles=styles)
        ((panel,),) = panel_grid(fig, rect, 1, 1, ratio=True)
        shown: list[np.ndarray | None] = []
        shown_err: list[np.ndarray | None] = []
        e_draw = native
        for style, d, e in zip(styles, densities, errors):
            if d is None:
                shown.append(None)
                shown_err.append(None)
                continue
            e_draw, dd, ee = rebin_for_display(native, d, e, max_display_bins, density=density)
            shown.append(dd)
            shown_err.append(ee)
            draw_hist(panel.main, e_draw, dd, style)
        panel.main.set_ylabel(ylabel)
        panel.main.set_ylim(bottom=0.0)
        panel.main.set_xlim(float(native[0]), float(native[-1]))
        panel.main.grid(False, axis="x")
        if shown and shown[0] is not None:
            draw_ratio(panel.ratio, e_draw, shown[0], shown_err[0],
                       [(style, d) for style, d in zip(styles[1:], shown[1:]) if d is not None])
        panel.ratio.set_xlabel(xlabel)
        return save_page(fig, plot_path)


def cross_section_page(
    plot_path: str | Path,
    curve_e_gev: np.ndarray,
    curve_sigma_over_e: Sequence[np.ndarray],
    labels: Sequence[str],
    *,
    truth_e_gev: np.ndarray | None = None,
    truth_sigma_over_e: np.ndarray | None = None,
    truth_sigma_over_e_err: np.ndarray | None = None,
    truth_x_halfwidth: np.ndarray | None = None,
    truth_label: str = "Truth H5 / spline",
    title: str = r"Total cross section $\sigma_{\mathrm{tot}}(E) / E$",
    subtitle: str | None = None,
    vlines_gev: Sequence[tuple[float, str]] | None = None,
    log_x: bool = True,
) -> Path:
    """Publication-grade total cross section sigma(E)/E page with model/truth ratio panel below."""
    e_curve = np.asarray(curve_e_gev, dtype=np.float64)
    has_truth = (
        truth_e_gev is not None
        and truth_sigma_over_e is not None
        and np.asarray(truth_e_gev).size > 0
        and np.isfinite(np.asarray(truth_sigma_over_e, dtype=np.float64)).any()
    )
    all_labels = [truth_label, *[str(lbl) for lbl in labels]] if has_truth else [str(lbl) for lbl in labels]
    styles = series_styles(all_labels)
    model_styles = styles[1:] if has_truth else styles
    theme = theme_colors()

    with validation_style():
        sub_text = subtitle or (reference_subtitle(truth_label) if has_truth else None)
        fig, rect = new_page(title, subtitle=sub_text, styles=styles)
        ((panel,),) = panel_grid(fig, rect, 1, 1, ratio=has_truth)

        if has_truth:
            t_e = np.asarray(truth_e_gev, dtype=np.float64)
            t_y = np.asarray(truth_sigma_over_e, dtype=np.float64)
            t_err = None if truth_sigma_over_e_err is None else np.asarray(truth_sigma_over_e_err, dtype=np.float64)
            t_xerr = None if truth_x_halfwidth is None else np.asarray(truth_x_halfwidth, dtype=np.float64)
            ok_t = np.isfinite(t_e) & np.isfinite(t_y) & (t_e > 0.0) & (t_y > 0.0)
            if ok_t.any():
                if t_xerr is None and ok_t.sum() >= 15:
                    if t_err is not None:
                        s_err = np.nan_to_num(t_err[ok_t], nan=0.0)
                        panel.main.fill_between(
                            t_e[ok_t],
                            t_y[ok_t] - s_err,
                            t_y[ok_t] + s_err,
                            color=styles[0].fill,
                            linewidth=0,
                            zorder=1,
                        )
                    panel.main.plot(
                        t_e[ok_t],
                        t_y[ok_t],
                        color=styles[0].color,
                        linewidth=styles[0].linewidth,
                        zorder=2,
                    )
                else:
                    panel.main.errorbar(
                        t_e[ok_t],
                        t_y[ok_t],
                        xerr=None if t_xerr is None else np.nan_to_num(t_xerr[ok_t], nan=0.0),
                        yerr=None if t_err is None else np.nan_to_num(t_err[ok_t], nan=0.0),
                        fmt="o",
                        markersize=3.6,
                        color=styles[0].color,
                        markerfacecolor=styles[0].fill,
                        markeredgewidth=1.0,
                        elinewidth=0.9,
                        capsize=0,
                        zorder=3,
                    )

        for style, vals in zip(model_styles, curve_sigma_over_e):
            y_m = np.asarray(vals, dtype=np.float64)
            ok_m = np.isfinite(e_curve) & np.isfinite(y_m) & (e_curve > 0.0)
            if ok_m.any():
                panel.main.plot(
                    e_curve[ok_m],
                    y_m[ok_m],
                    color=style.color,
                    linestyle=style.linestyle,
                    linewidth=style.linewidth,
                    zorder=4,
                )

        if vlines_gev:
            for xv, vlab in vlines_gev:
                if math.isfinite(float(xv)) and float(xv) > 0.0:
                    panel.main.axvline(float(xv), color=theme["muted"], linestyle="--", linewidth=0.9, alpha=0.75)
                    if panel.ratio is not None:
                        panel.ratio.axvline(float(xv), color=theme["muted"], linestyle="--", linewidth=0.9, alpha=0.75)
                    if vlab:
                        panel.main.text(
                            float(xv),
                            0.97,
                            f" {vlab}",
                            transform=panel.main.get_xaxis_transform(),
                            ha="left",
                            va="top",
                            fontsize=0.82 * mpl.rcParams["legend.fontsize"],
                            color=theme["muted"],
                        )

        panel.main.set_ylabel(r"$\sigma_{\mathrm{tot}}(E) / E$ [$10^{-38}\,\mathrm{cm}^2\,/\,\mathrm{GeV}\,/\,\mathrm{target}$]")
        panel.main.set_ylim(bottom=0.0)
        if log_x:
            panel.main.set_xscale("log")
        panel.main.grid(True, axis="y")
        panel.main.grid(False, axis="x")

        if has_truth and panel.ratio is not None:
            t_e = np.asarray(truth_e_gev, dtype=np.float64)
            t_y = np.asarray(truth_sigma_over_e, dtype=np.float64)
            t_err = None if truth_sigma_over_e_err is None else np.asarray(truth_sigma_over_e_err, dtype=np.float64)
            ok_t = np.isfinite(t_e) & np.isfinite(t_y) & (t_e > 0.0) & (t_y > 0.0)
            if ok_t.any() and e_curve.size >= 2:
                ord_c = np.argsort(e_curve)
                ec_s = e_curve[ord_c]
                ratio_series = []
                for style, vals in zip(model_styles, curve_sigma_over_e):
                    ym_s = np.asarray(vals, dtype=np.float64)[ord_c]
                    ok_c = np.isfinite(ec_s) & np.isfinite(ym_s) & (ec_s > 0.0)
                    if ok_c.sum() >= 2:
                        interp_y = np.interp(
                            np.log(t_e[ok_t]),
                            np.log(ec_s[ok_c]),
                            ym_s[ok_c],
                            left=np.nan,
                            right=np.nan,
                        )
                        ratio_series.append((style, interp_y, None))
                if ratio_series:
                    draw_ratio_points(
                        panel.ratio,
                        t_e[ok_t],
                        t_y[ok_t],
                        None if t_err is None else t_err[ok_t],
                        ratio_series,
                    )
            if log_x:
                panel.ratio.set_xscale("log")
            panel.ratio.set_xlabel(r"$E_{\mathrm{beam}}$ [GeV]")
        else:
            panel.main.set_xlabel(r"$E_{\mathrm{beam}}$ [GeV]")

        return save_page(fig, plot_path)
