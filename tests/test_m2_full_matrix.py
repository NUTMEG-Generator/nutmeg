"""Tests for unclipped M2 validation histograms and 3-stage m2_full_matrix reporting/summarization."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")
import numpy as np
import torch
from matplotlib.backends.backend_pdf import PdfPages

from nutmeg.evaluation import m2_full_matrix as mfm
from nutmeg.evaluation import m2_physics_validation as mpv
from nutmeg.physics.nuclear import ground_state_nuclear_mass
from nutmeg.physics.registry import p4_from_pdg_p3_numpy


def test_m2_physics_validation_panel_grid_unclipped_and_keep_pngs(tmp_path: Path) -> None:
    """Out-of-range underflow/overflow events must NOT pile into first/last bins!"""
    # 10 in-range events in [0, 4] (all inside bin [1, 2]) + 3 underflows (-2.0) + 5 overflows (+9.0)
    vt = np.asarray([1.5] * 10 + [-2.0] * 3 + [9.0] * 5, dtype=np.float64)
    vg = np.asarray([1.5] * 12 + [-1.0] * 2 + [8.0] * 4, dtype=np.float64)
    specs = [("E_lep", "E_lep [GeV]", (0.0, 4.0), 4, False)]

    # Case 1: keep_pngs=False (default) -> vector PDF written, zero standalone PNGs
    pdf_no_png = tmp_path / "no_png" / "master_plots.pdf"
    pdf_no_png.parent.mkdir(parents=True)
    pdata_dir = tmp_path / "no_png" / "plot_data"
    pdata_dir.mkdir(parents=True)
    manifest_rows: list[dict] = []
    with PdfPages(pdf_no_png) as pdf:
        metrics = mpv._plot_panel_grid(
            "Test Panel",
            {"E_lep": vt},
            {"E_lep": vg},
            specs,
            tmp_path / "no_png" / "plots" / "02_kin.png",
            pdata_dir,
            "test_kin",
            manifest_rows,
            pdf,
            keep_pngs=False,
        )
    assert pdf_no_png.is_file() and pdf_no_png.stat().st_size > 1000
    assert not (tmp_path / "no_png" / "plots" / "02_kin.png").exists()

    m_elep = metrics["E_lep"]
    assert m_elep["underflow_truth"] == 3
    assert m_elep["overflow_truth"] == 5
    assert m_elep["underflow_gen"] == 2
    assert m_elep["overflow_gen"] == 4

    with (pdata_dir / "test_kin__E_lep.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4
    # First bin [0, 1) and last bin [3, 4] must have ZERO counts (no np.clip edge pileup!)
    assert int(rows[0]["truth_count"]) == 0
    assert int(rows[0]["gen_count"]) == 0
    assert int(rows[-1]["truth_count"]) == 0
    assert int(rows[-1]["gen_count"]) == 0
    assert int(rows[1]["truth_count"]) == 10
    assert int(rows[1]["gen_count"]) == 12
    assert int(rows[0]["underflow_truth"]) == 3
    assert int(rows[0]["overflow_truth"]) == 5

    # Case 2: keep_pngs=True -> standalone PNG retained
    png_yes = tmp_path / "with_png" / "plots" / "02_kin.png"
    with PdfPages(tmp_path / "with_png.pdf") as pdf:
        mpv._plot_panel_grid(
            "Test Panel PNG",
            {"E_lep": vt},
            {"E_lep": vg},
            specs,
            png_yes,
            tmp_path / "with_png" / "plot_data",
            "test_kin",
            [],
            pdf,
            keep_pngs=True,
        )
    assert png_yes.is_file()


def test_m2_full_matrix_repo_root_and_self_contained_helpers() -> None:
    assert (mfm._REPO_ROOT / "pyproject.toml").is_file()

    # _pad_cat pads differing slot capacities cleanly
    a = {"W": torch.tensor([2.0, 3.0]), "classes": torch.ones((2, 3), dtype=torch.long)}
    b = {"W": torch.tensor([4.0]), "classes": torch.full((1, 5), 2, dtype=torch.long)}
    cat = mfm._pad_cat([a, b])
    assert cat["W"].shape == (3,)
    assert cat["classes"].shape == (3, 5)
    assert cat["classes"][0, 3:].tolist() == [0, 0]

    # _to_lab roundtrip on identity basis + rest-frame P
    p_cm = torch.tensor([[[1.2, 0.1, -0.2, 0.5]]], dtype=torch.float64)
    P_rest = torch.tensor([[3.5, 0.0, 0.0, 0.0]], dtype=torch.float64)
    basis_eye = torch.eye(3, dtype=torch.float64)[None]
    np.testing.assert_allclose(mfm._to_lab(p_cm, P_rest, basis_eye).numpy(), p_cm.numpy(), atol=1e-14)

    # _signed_mass_margin near threshold
    floor = torch.tensor([37.2155], dtype=torch.float64)
    p_rem = torch.tensor([[np.sqrt(37.2155**2 + 0.25) + 1e-9, 0.3, 0.4, 0.0]], dtype=torch.float64)
    assert float(mfm._signed_mass_margin(p_rem, floor)[0]) > 0.0


def _synthetic_m2_obs_pair(seed: int, n: int = 80) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    m_ar40 = ground_state_nuclear_mass(40, 18)
    m_ar39 = ground_state_nuclear_mass(39, 18)
    nuc_ref = {1000180390: m_ar39, 1000180400: m_ar40}

    def _make_one(offset: float) -> dict[str, np.ndarray]:
        e_nu = rng.uniform(1.2, 5.0, size=n)
        pdg = np.zeros((n, 4), dtype=np.int64)
        pdg[:, 0] = 13
        pdg[:, 1] = 2212
        pdg[:, 2] = 111
        pdg[:, 3] = 1000180390  # Ar39 remnant (A=39, Z=18) conserving Q=18, B=40 with mu- + p + pi0
        slot_mask = np.ones((n, 4), dtype=bool)

        p3 = np.zeros((n, 4, 3), dtype=np.float64)
        p3[:, 0, 0] = rng.normal(0.0, 0.2, size=n)
        p3[:, 0, 2] = 0.55 * e_nu + offset
        p3[:, 1, 0] = -p3[:, 0, 0] + rng.normal(0.0, 0.1, size=n)
        p3[:, 1, 2] = 0.25 * e_nu
        p3[:, 2, 1] = rng.normal(0.0, 0.08, size=n)
        p3[:, 2, 2] = 0.10 * e_nu
        p4_vis = p4_from_pdg_p3_numpy(pdg[:, :3], p3[:, :3])

        p4 = np.zeros((n, 4, 4), dtype=np.float64)
        p4[:, :3] = p4_vis
        init_p4 = np.zeros((n, 2, 4), dtype=np.float64)
        init_p4[:, 0, 0] = e_nu
        init_p4[:, 0, 3] = e_nu
        init_p4[:, 1, 0] = m_ar40
        rem_p3 = init_p4.sum(axis=1)[:, 1:] - p4_vis.sum(axis=1)[:, 1:]
        rem_m = m_ar39 + rng.uniform(0.0, 0.03, size=n)
        p4[:, 3, 0] = np.sqrt(rem_m**2 + (rem_p3**2).sum(axis=1))
        p4[:, 3, 1:] = rem_p3

        return mfm._m2_events_to_pv_observables(
            p4,
            pdg,
            slot_mask,
            init_p4,
            proj_pdg=14,
            tgt_pdg=1000180400,
            is_free_target=False,
            nuc_ref_map=nuc_ref,
        )

    return _make_one(0.0), _make_one(0.01)


@pytest.mark.slow
def test_m2_full_matrix_report_and_summarize_stages_end_to_end(tmp_path: Path) -> None:
    truth_obs, gen_obs = _synthetic_m2_obs_pair(seed=101, n=90)
    assert np.all(truth_obs["remnant_present"])
    assert np.allclose(truth_obs["charge_residual"], 0.0)
    assert np.allclose(truth_obs["baryon_residual"], 0.0)
    assert any(k.startswith("fsl_") for k in truth_obs)

    out_dir = tmp_path / "matrix_run"
    for ch, gen, slug, sel in (
        ("nu14_Ar40", "GENIE/AR23_20i_00_000", "GENIE_AR23_20i_00_000", "incl"),
        ("nu14_Ar40", "GiBUU/default", "GiBUU_default", "cc"),
    ):
        pdir = out_dir / "pairs" / ch / slug
        pdir.mkdir(parents=True, exist_ok=True)
        mfm._save_obs_npz_atomic(pdir / "truth_observables.npz", truth_obs)
        mfm._save_obs_npz_atomic(pdir / "generated_observables.npz", gen_obs)
        inv = {
            "channel": ch,
            "generator": gen,
            "gen_slug": slug,
            "selection": sel,
            "cc_only_rejection": sel == "cc",
            "checkpoint": "checkpoints/step_0080000.pt",
            "step": 80000,
            "weights": "EMA",
            "temperature": 1.0,
            "e_lo_gev": 0.11,
            "e_hi_gev": 9.0,
            "flux_mode": "inv_e",
            "flux_label": "1/E [0.11, 9) GeV, sampled E_beam",
            "energy_sampling": "rate_head",
            "n_truth": 90,
            "n_gen_total": 90,
            "n_valid": 90,
            "valid_frac": 1.0,
            "max_lab_closure_GeV": 2.4e-14,
            "max_cm_closure_GeV": 1.1e-14,
            "max_on_shell_GeV2": 3.0e-15,
            "ledger_exact_frac": 1.0,
            "inclusive_cc_frac_first_attempt": 0.74,
            "load_meta": {"used_test_overflow": False},
        }
        (pdir / "invariants.json").write_text(json.dumps(inv, indent=2))
        if sel == "incl":
            e_grid = np.geomspace(0.2, 8.5, 25)
            (pdir / "cross_section.json").write_text(
                json.dumps(
                    {
                        "title": "Total cross section sigma(E)/E",
                        "truth_label": "Truth spline",
                        "model_label": "M2 RateHeadM2",
                        "curve_e_gev": e_grid.tolist(),
                        "curve_sigma_over_e": (0.8 * np.ones_like(e_grid)).tolist(),
                        "truth_e_gev": [0.5, 1.5, 4.0],
                        "truth_sigma_over_e": [0.79, 0.81, 0.80],
                        "log_x": True,
                    }
                )
            )

    # Stage 2 + Stage 3 with default keep_pngs=False: vector PDFs + sidecars, 0 PNGs!
    args = argparse.Namespace(
        out_dir=out_dir,
        data_dir=tmp_path,
        channels="",
        generators="",
        bins=20,
        plot_detail="summary",
        seed=20261130,
        overwrite=True,
        keep_pngs=False,
        workers=1,
    )
    mfm.run_report(args)

    ar_pair = out_dir / "pairs" / "nu14_Ar40" / "GENIE_AR23_20i_00_000"
    assert (ar_pair / "master_plots.pdf").is_file()
    assert (ar_pair / "master_plots.pdf").read_bytes().startswith(b"%PDF-")
    assert (ar_pair / "metrics.json").is_file()
    assert (ar_pair / "summary.md").is_file()
    assert (ar_pair / "selection_counts.json").is_file()
    assert (ar_pair / "plot_data" / "manifest.csv").is_file()
    assert list(ar_pair.rglob("*.png")) == []

    sum_dir = out_dir / "summary"
    assert (sum_dir / "summary_matrix.json").is_file()
    assert (sum_dir / "summary_matrix.csv").is_file()
    assert (sum_dir / "summary_plots.pdf").is_file()
    assert (sum_dir / "plot_data" / "manifest.csv").is_file()
    assert list(sum_dir.rglob("*.png")) == []
    matrix_rows = json.loads((sum_dir / "summary_matrix.json").read_text())
    assert len(matrix_rows) == 2
    assert all(np.isfinite(r["lepton_p_ks"]) for r in matrix_rows)

    # Re-run one pair with keep_pngs=True and verify standalone PNGs are retained
    res_png = mfm._render_one_pair_suite(
        {
            "pair_dir": str(ar_pair),
            "data_dir": str(tmp_path),
            "bins": 20,
            "plot_detail": "summary",
            "seed": 20261130,
            "overwrite": True,
            "keep_pngs": True,
        }
    )
    assert res_png["status"] == "rendered"
    assert len(list((ar_pair / "plots").rglob("*.png"))) > 5
