"""Tests for the public experimental adaptation pipeline and ``nutmeg adapt`` CLI."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from nutmeg.adapt import (
    CustomExperimentalRelease,
    evaluate_events_on_release,
    list_builtin_releases,
    load_experimental_release,
    run_offline_adaptation_demo,
)
from nutmeg.cli.main import main as nutmeg_main

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_list_and_load_bundled_experimental_releases():
    names = {r.name for r in list_builtin_releases()}
    assert {"t2k_nd280_cc0pi_stv", "minerva_le_cc0pi_stv", "microboone_cc0pi_np", "microboone_cc_incl"} <= names

    t2k = load_experimental_release("t2k_nd280_cc0pi_stv")
    assert t2k.n_bins == 8
    assert t2k.channel == "nu14_C12"
    assert t2k.covariance.shape == (8, 8)

    minerva = load_experimental_release("minerva_le_cc0pi_stv")
    assert minerva.n_bins == 24
    assert minerva.channel == "nu14_C12"
    assert minerva.covariance.shape == (24, 24)


def test_custom_experimental_release_evaluation():
    custom = CustomExperimentalRelease(
        name="toy_ar40",
        channel="nu14_Ar40",
        beamline="toy_beam",
        data=np.array([1.0, 2.0, 1.5]),
        covariance=np.diag([0.1, 0.2, 0.15]) ** 2,
        flux_e_lo=np.array([0.2, 1.0]),
        flux_e_hi=np.array([1.0, 3.0]),
        flux_weights=np.array([0.6, 0.4]),
        observable_fn=lambda ev, w=None: np.array([1.0, 2.0, 1.5]),
    )
    loaded = load_experimental_release(custom)
    events = {
        "final_pdg": np.zeros((4, 2), dtype=np.int64),
        "final_p4": np.zeros((4, 2, 4), dtype=np.float64),
        "final_mask": np.ones((4, 2), dtype=bool),
    }
    ev = evaluate_events_on_release(loaded, events)
    assert ev["chi2"] == pytest.approx(0.0, abs=1e-10)
    assert ev["ndof"] == 3


def test_offline_adaptation_demo_improves_chi2_and_builds_uncertainty():
    res = run_offline_adaptation_demo("t2k_nd280_cc0pi_stv")
    assert res.chi2_after < res.chi2_before
    assert np.all(res.sigma_total >= res.sigma_fit_only)
    assert res.ndof == 8


def test_adapt_cli_subcommands(capsys: pytest.CaptureFixture[str]):
    assert nutmeg_main(["--no-banner", "adapt", "list-releases", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload) >= 4

    assert nutmeg_main(["--no-banner", "adapt", "inspect-release", "t2k_nd280_cc0pi_stv", "--json"]) == 0
    insp = json.loads(capsys.readouterr().out)
    assert insp["n_bins"] == 8

    assert nutmeg_main(["--no-banner", "adapt", "demo", "--release", "minerva_le_cc0pi_stv", "--json"]) == 0
    demo = json.loads(capsys.readouterr().out)
    assert demo["chi2_after"] < demo["chi2_before"]


def test_showcase_carousel_images_present():
    showcase_dir = REPO_ROOT / "assets" / "showcase"
    expected = [
        "01_multichannel_kinematics.png",
        "02_multigenerator_fidelity.png",
        "03_generator_latent_manifold.png",
        "04_latent_space_navigation.png",
        "05_experimental_adaptation_microboone.png",
        "06_cross_experiment_transfer.png",
        "07_oscillation_uncertainty_coverage.png",
        "08_theory_constrained_adaptation.png",
    ]
    for fname in expected:
        p = showcase_dir / fname
        assert p.is_file() and p.stat().st_size > 50_000, f"Missing or empty showcase plot: {fname}"
