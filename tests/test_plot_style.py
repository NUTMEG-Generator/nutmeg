from __future__ import annotations

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pytest

from nutmeg.plotting import (
    PALETTE,
    diverging_cmap,
    gvae_diverging_cmap,
    gvae_rc,
    gvae_sequential_cmap,
    nutmeg_rc,
    sequential_cmap,
    style_context,
    theme_colors,
    use_style,
)


def test_rc_builds_for_both_surfaces_and_scales():
    for paper in (False, True):
        for scale in (1.0, 1.4):
            rc = nutmeg_rc(scale=scale, paper=paper)
            assert rc["axes.labelsize"] == pytest.approx(11.0 * scale)
            assert rc["mathtext.fontset"] == "cm"
            assert rc["pdf.fonttype"] == 42
            assert rc["ps.fonttype"] == 42
            assert not rc["axes.spines.top"]
            # Backward-compatible gvae_rc alias returns identical settings
            assert gvae_rc(scale=scale, paper=paper) == rc


def test_palette_and_theme_are_consistent():
    assert len(PALETTE) == 4
    for paper in (False, True):
        theme = theme_colors(paper=paper)
        assert {"surface", "ink", "muted", "faint", "grid", "spine"} <= set(theme)
        cmap = sequential_cmap(paper=paper)
        assert cmap(0.0) != cmap(1.0)
        assert cmap.name == ("nutmeg_indigo_paper" if paper else "nutmeg_indigo")
        assert gvae_sequential_cmap(paper=paper).name == cmap.name
    div = diverging_cmap()
    assert div.name == "nutmeg_diverging"
    assert gvae_diverging_cmap().name == "nutmeg_diverging"


def test_style_context_renders_mathtext_figure(tmp_path):
    with style_context(scale=1.2):
        fig, ax = plt.subplots(figsize=(3, 2))
        ax.plot([1, 2, 3], [1, 4, 9])
        ax.set_xlabel(r"$p_\mu\;[\mathrm{GeV}/c]$")
        ax.set_title("smoke")
        fig.savefig(tmp_path / "smoke.png")
        plt.close(fig)


def test_use_style_sets_and_is_recoverable():
    original = dict(mpl.rcParams)
    try:
        use_style(scale=1.0, paper=False)
        assert mpl.rcParams["grid.linestyle"] == ":"
        assert mpl.rcParams["figure.facecolor"] == "#ffffff"
    finally:
        mpl.rcParams.update(original)


def test_validation_series_styles_reference_is_ink_and_models_follow_palette():
    import numpy as np

    from nutmeg.plotting import validation as vs

    styles = vs.series_styles(["truth", "a", "b", "c", "d"])
    assert styles[0].reference and styles[0].color == theme_colors()["ink"] and styles[0].fill == theme_colors()["faint"]
    assert [s.color for s in styles[1:]] == list(PALETTE)
    assert len({str(s.linestyle) for s in styles[1:]}) == 4
    # the same label keeps the same style on every page
    assert vs.series_styles(["truth", "a", "b"])[2] == styles[2]
    assert np.isclose(sum(vs.rebin_for_display(np.linspace(0, 1, 301), np.ones(300), None, 60, density=True)[1] * (1 / 60)), 1.0)


def test_validation_ratio_range_and_labels():
    import numpy as np

    from nutmeg.plotting import validation as vs

    assert vs.choose_ratio_range([np.full(50, 1.05)]) == (0.8, 1.2)
    assert vs.choose_ratio_range([np.full(50, 1.3)]) == (0.5, 1.5)
    assert vs.choose_ratio_range([np.full(50, 3.0)]) == (0.0, 2.0)
    assert vs.ratio_ticks((0.8, 1.2)) == [0.9, 1.0, 1.1]
    assert vs.axis_label("Q2") == r"$Q^2$ [GeV$^2$]"
    assert vs.density_ylabel(vs.axis_label("lepton_theta_deg")) == "fraction of events / deg"
    assert "$" in vs.axis_label("leading_pi_plus_p") and "GeV" in vs.axis_label("leading_pi_plus_p")
    assert vs.rate_label("topology_0pi") == r"$0\pi$"


def test_validation_page_has_fixed_size(tmp_path):
    import numpy as np
    from PIL import Image

    from nutmeg.plotting import validation as vs

    styles = vs.series_styles(["truth", "model"])
    with vs.validation_style():
        fig, rect = vs.new_page("page", subtitle="sub", styles=styles)
        ((panel,),) = vs.panel_grid(fig, rect, 1, 1, ratio=True)
        edges = np.linspace(0, 1, 11)
        vs.draw_hist(panel.main, edges, np.ones(10), styles[0])
        vs.draw_hist(panel.main, edges, np.ones(10) * 1.02, styles[1])
        vs.draw_ratio(panel.ratio, edges, np.ones(10), np.full(10, 0.01), [(styles[1], np.ones(10) * 1.02)])
        path = vs.save_page(fig, tmp_path / "p.png")
    with Image.open(path) as image:
        assert image.size == (int(vs.PAGE_SIZE[0] * vs.PAGE_DPI), int(vs.PAGE_SIZE[1] * vs.PAGE_DPI))
