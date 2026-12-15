"""Fine-structure validation: line counting on exact synthetic decays, ragged subsetting, the misfit null and the page writer."""

from __future__ import annotations

import json

import numpy as np
import pytest

from nutmeg.evaluation import fine_structure as FS
from nutmeg.evaluation import observables as PV

M_PI, M_PI0, M_ETA, M_P = 0.13957039, 0.1349768, 0.547862, 0.938272


def _decay(rng, P, m1, m2):
    """Isotropic two-body decay of parents P [n, 4] (E, p) in their rest frame, boosted back."""
    M = np.sqrt(P[:, 0] ** 2 - (P[:, 1:] ** 2).sum(1))
    p = np.sqrt(np.maximum((M ** 2 - (m1 + m2) ** 2) * (M ** 2 - (m1 - m2) ** 2), 0.0)) / (2 * M)
    u = rng.normal(size=(len(P), 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    a = np.c_[np.sqrt(p ** 2 + m1 ** 2), p[:, None] * u]
    b = np.c_[np.sqrt(p ** 2 + m2 ** 2), -p[:, None] * u]
    beta = P[:, 1:] / P[:, :1]
    b2 = (beta ** 2).sum(1, keepdims=True)
    g = 1 / np.sqrt(1 - b2)

    def boost(x):
        bp = (beta * x[:, 1:]).sum(1, keepdims=True)
        return np.c_[g * (x[:, :1] + bp), x[:, 1:] + ((g - 1) * bp / np.maximum(b2, 1e-15) + g * x[:, :1]) * beta]

    return boost(a), boost(b)


def _parent(rng, M, n):
    pv = rng.normal(scale=0.4, size=(n, 3))
    return np.c_[np.sqrt(M ** 2 + (pv ** 2).sum(1)), pv]


def _events(n=600, seed=0, smear=0.0):
    """Half the events: eta -> pi+ pi- pi0 with a final-state pi0; the other half: the same with pi0 -> gamma gamma.
    Every event also has eta -> gamma gamma and a proton. smear > 0 smears the photon momenta (a 'model')."""
    rng = np.random.default_rng(seed)
    eta = _parent(rng, M_ETA, n)
    pp, pi0 = np.zeros((n, 4)), np.zeros((n, 4))
    for i in range(n):            # eta -> (pi pi system of random mass) + pi0
        mpp = rng.uniform(2 * M_PI + 0.01, M_ETA - M_PI0 - 0.01)
        a, b = _decay(rng, eta[i:i + 1], mpp, M_PI0)
        pp[i], pi0[i] = a[0], b[0]
    pip, pim = _decay(rng, pp, M_PI, M_PI)
    g1, g2 = _decay(rng, pi0, 0.0, 0.0)
    e1, e2 = _decay(rng, _parent(rng, M_ETA, n), 0.0, 0.0)
    nested = np.arange(n) >= n // 2
    pdg = np.zeros((n, 8), np.int64)
    p4 = np.zeros((n, 8, 4))
    mask = np.zeros((n, 8), bool)
    pdg[:, 0], pdg[:, 1] = 211, -211
    p4[:, 0], p4[:, 1] = pip, pim
    pdg[~nested, 2] = 111
    p4[~nested, 2] = pi0[~nested]
    pdg[nested, 2], pdg[nested, 3] = 22, 22
    p4[nested, 2], p4[nested, 3] = g1[nested], g2[nested]
    pdg[:, 4], pdg[:, 5] = 22, 22
    p4[:, 4], p4[:, 5] = e1, e2
    pdg[:, 6] = 2212
    p4[:, 6] = [1.2, 0.1, 0.2, np.sqrt(1.2 ** 2 - 0.05 - M_P ** 2)]
    mask[:, :3] = True
    mask[nested, 3] = True
    mask[:, 4:7] = True
    if smear > 0:
        photon = (pdg == 22) & mask
        scale = 1.0 + rng.normal(scale=smear, size=photon.shape)
        p4[..., 1:] = np.where(photon[..., None], p4[..., 1:] * scale[..., None], p4[..., 1:])
        p4[..., 0] = np.where(photon, np.linalg.norm(p4[..., 1:], axis=-1), p4[..., 0])
    return pdg, p4, mask


def _table(seed=0, smear=0.0, n=600):
    pdg, p4, mask = _events(n=n, seed=seed, smear=smear)
    t = FS.event_columns(pdg, p4, mask)
    rng = np.random.default_rng(seed + 100)
    t["sample_weight"] = np.ones(n, np.float32)
    t["W_leptonic"] = rng.uniform(0.85, 2.0, n)
    t["Q2"] = rng.exponential(0.4, n)
    return t


def test_line_counts_on_exact_decays():
    n = 600
    t = _table(n=n)
    peak = {ln: int(t[f"fsl_{ln}"][:, 0].sum()) for ln in FS.FINE_LINES}
    assert peak["eta_gg"] >= n                      # every event has an exact eta -> gamma gamma
    assert peak["eta_pipipi0"] == n
    assert peak["eta_pipipi0_fs"] == n // 2
    assert peak["eta_pipipi0_gg"] == n // 2         # nested: pi0 rebuilt from two photons in the pi0 window
    assert peak["pi0_gg"] >= n // 2
    assert peak["sig0_Lg"] == 0
    for ln in FS.FINE_LINES:
        assert t[f"fsl_{ln}"].shape == (n, len(FS.REGIONS)) and t[f"fsm_{ln}"].shape == (n, FS.ENVELOPE_SLOTS)
    # every peak combination's mass is stored in the envelope slots (no overflow here)
    m = t["fsm_eta_pipipi0"]
    a, b = FS.LINE_REGIONS["eta_pipipi0"]["peak"]
    assert int(((m >= a) & (m < b)).sum()) == n
    assert int(t["fs_overflow"].sum()) == 0




def test_observables_from_arrays_adds_columns_only_on_request():
    pdg, p4, mask = _events(n=40, seed=5)
    n = len(pdg)
    initial_pdg = np.tile(np.array([[14, 1000180400]]), (n, 1))
    initial_p4 = np.tile(np.array([[[3.0, 0.0, 0.0, 3.0], [37.2, 0.0, 0.0, 0.0]]]), (n, 1, 1))
    plain = PV.observables_from_arrays(initial_pdg, initial_p4, pdg, final_p4=p4, final_mask=mask)
    assert not any(k.startswith(("fsl_", "fsm_", "fsx_")) for k in plain)
    fine = PV.observables_from_arrays(initial_pdg, initial_p4, pdg, final_p4=p4, final_mask=mask, fine_structure=True)
    assert FS.has_columns(fine) and fine["fsl_eta_gg"].shape == (n, len(FS.REGIONS))


def test_line_stats_detect_smeared_photons():
    ref, same, smeared = _table(seed=1), _table(seed=2), _table(seed=1, smear=0.02)
    s_same = FS.line_stats(ref, same, "eta_pipipi0_fs", n_boot=300)
    lo, hi = s_same["ci95"]["yield_"]
    assert lo <= 1.0 <= hi
    s_bad = FS.line_stats(ref, smeared, "eta_pipipi0_gg", n_boot=300)
    assert s_bad["ci95"]["yield_"][1] < 1.0          # smeared photons lose nested-line yield
    assert np.isnan(s_bad["point"]["contrast"])     # no reference sideband: contrast not quoted


def test_general_misfit_null_is_small_and_distortion_is_large():
    ref, same, smeared = _table(seed=11, n=1500), _table(seed=12, n=1500), _table(seed=11, smear=0.05, n=1500)
    h = {name: FS.family_histograms(t, "fsx_pair") for name, t in (("ref", ref), ("same", same), ("bad", smeared))}
    null = FS.misfit_summary(FS.chi2_by_family(h["same"], h["ref"]))
    bad = FS.misfit_summary(FS.chi2_by_family(h["bad"], h["ref"]))
    assert null["8MeV"]["sum_zpos2"] < 5 * max(null["8MeV"]["families"], 1)
    assert bad["2MeV"]["sum_zpos2"] > 10 * max(null["2MeV"]["sum_zpos2"], 1.0)


@pytest.mark.slow
def test_writer_outputs_manifest_sidecars_and_summary(tmp_path):
    samples = [("truth", _table(seed=21)), ("model", _table(seed=22, smear=0.02))]
    rows = FS.write_fine_structure_plots(samples, tmp_path, n_boot=200)
    kinds = {r["kind"] for r in rows}
    assert {"fine_structure_two_body_lines", "fine_structure_line_yields", "fine_structure_lepton_windows",
            "fine_structure_general_misfit"} <= kinds
    for r in rows:
        assert (tmp_path / r["plot"]).exists() and (tmp_path / r["data"]).exists()
    summary = json.loads((tmp_path / "fine_structure_summary.json").read_text())
    assert summary["reference"] == "truth" and "model" in summary["lines"]
    assert "## Fine structure" in (tmp_path / "fine_structure_summary.md").read_text()


def test_writer_skips_tables_without_columns(tmp_path):
    t = _table(seed=1)
    old = {k: v for k, v in t.items() if not k.startswith(("fsl_", "fsx_"))}
    assert FS.write_fine_structure_plots([("truth", t), ("model", old)], tmp_path) == []
    assert "predate" in (tmp_path / "fine_structure_summary.md").read_text()




@pytest.mark.slow
def test_writer_adds_line_rate_excess_and_family_spectra_pages(tmp_path):
    samples = [("truth", _table(seed=31)), ("model", _table(seed=32, smear=0.02)), ("model 2", _table(seed=33))]
    rows = FS.write_fine_structure_plots(samples, tmp_path, n_boot=100)
    kinds = {r["kind"] for r in rows}
    assert {"fine_structure_line_rate_vs_W", "fine_structure_line_excess", "fine_structure_family_spectra_fine",
            "fine_structure_family_spectra_coarse"} <= kinds
    for r in rows:
        assert (tmp_path / r["plot"]).exists() and (tmp_path / r["data"]).exists()
    import csv

    with (tmp_path / "plot_data" / "fine_structure" / "08_line_rate_vs_W.csv").open() as fh:
        rate = list(csv.DictReader(fh))
    assert {r["sample"] for r in rate} == {"truth", "model", "model 2"} and set(FS.RATE_VS_W_LINES) == {r["line"] for r in rate}
    with (tmp_path / "plot_data" / "fine_structure" / "10_family_spectra_photons_fine.csv").open() as fh:
        spec = list(csv.DictReader(fh))
    gg = [r for r in spec if r["family"] == "gg" and r["sample"] == "truth"]
    # every event has an exact eta -> gamma gamma: the 2 MeV bin holding m_eta carries the peak of the reference spectrum
    peak = max(gg, key=lambda r: float(r["density_per_event_per_GeV"]))
    assert float(peak["m_lo_GeV"]) <= M_ETA < float(peak["m_hi_GeV"])
    summary = json.loads((tmp_path / "fine_structure_summary.json").read_text())
    assert summary["line_excess"]["model"]["eta_gg"]["point"]["excess"] > 0


def test_line_excess_subtracts_a_flat_sideband():
    n = 400
    t = {"fs_overflow": np.zeros(n, np.int16), "sample_weight": np.ones(n)}
    counts = np.zeros((n, len(FS.REGIONS)), np.int16)
    counts[:, 0] = 2                      # two peak combinations per event
    counts[:, 1] = counts[:, 2] = 1       # one combination in each sideband
    t["fsl_omega_pi0g"] = counts
    k = FS._side_scale("omega_pi0g")
    peak, side, exc = FS._event_excess(t, "omega_pi0g")
    assert np.allclose(exc, 2 - 2 * k)
    stats = FS.line_excess_stats(t, t, "omega_pi0g", n_boot=50)
    assert stats["point"]["excess"] == pytest.approx(1.0)
    assert stats["ref_excess_per_1k"] == pytest.approx(1e3 * (2 - 2 * k))


@pytest.mark.parametrize("line", FS.FINE_LINES)
def test_line_bins_cover_the_envelope(line):
    edges = FS.line_bins(line)
    lo, hi = FS.LINE_ENVELOPE[line]
    assert np.all(np.diff(edges) > 0) and abs(edges[0] - lo) < 1e-12 and abs(edges[-1] - hi) < 1e-12
