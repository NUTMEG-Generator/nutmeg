"""Tests for the declarative ``nutmeg.experiments`` release registry, offline bundling, and schema."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import nutmeg.experiments as exp
from nutmeg.adapt import releases as adapt_releases
from nutmeg.experiments.kinematics import MUON_MASS_GEV, MUON_PDG, PROTON_MASS_GEV, PROTON_PDG
from nutmeg.uq.tension import ExperimentBlockSpec


def _p4(px: float, py: float, pz: float, mass: float) -> list[float]:
    e = float(np.sqrt(px * px + py * py + pz * pz + mass * mass))
    return [e, px, py, pz]


def test_registry_covers_all_eight_published_releases():
    infos = exp.list_builtin_releases()
    names = [info.name for info in infos]
    assert len(names) == 8
    assert set(names) == {
        "t2k_nd280_cc0pi_stv",
        "t2k_nd280_cc1pi",
        "minerva_le_cc0pi_stv",
        "minerva_le_cc1pi",
        "minerva_le_ccinc",
        "microboone_cc0pi_np",
        "microboone_cc_incl",
        "microboone_gki_cc1p0pi",
    }
    for name in names:
        info = exp.describe_release(name)
        plugin = exp.get_release_plugin(name)
        assert plugin.info == info
        assert info.beamline
        assert info.channel
        assert info.channels
        assert info.observables


def test_adapt_releases_thin_reexport_contract():
    assert adapt_releases.BUILTIN_RELEASES is exp.BUILTIN_RELEASES
    assert adapt_releases.CustomExperimentalRelease is exp.CustomExperimentalRelease
    assert adapt_releases.ExperimentalReleaseInfo is exp.ExperimentalReleaseInfo
    assert adapt_releases.LoadedExperimentalRelease is exp.LoadedExperimentalRelease
    assert adapt_releases.describe_release is exp.describe_release
    assert adapt_releases.list_builtin_releases is exp.list_builtin_releases
    assert adapt_releases.load_experimental_release is exp.load_experimental_release


def test_offline_wheel_mode_without_data_experimental_or_uproot(tmp_path: Path):
    """Subprocess check: empty NUTMEG_DATA_DIR, outside repo CWD, and uproot blocked."""
    env = dict(os.environ, NUTMEG_DATA_DIR=str(tmp_path))
    script = """
import sys
sys.modules["uproot"] = None
import nutmeg.experiments as exp

# Lazy import check: importing nutmeg.experiments must not pull scipy or torch
assert "torch" not in sys.modules
assert len(exp.list_builtin_releases()) == 8

for key, expected_bins in (
    ("t2k_nd280_cc0pi_stv", 8),
    ("minerva_le_cc0pi_stv", 24),
    ("t2k_nd280_cc1pi", 20),
    ("minerva_le_cc1pi", 14),
    ("minerva_le_ccinc", 67),
):
    info = exp.describe_release(key)
    assert info.bundled_offline is True
    loaded = exp.load_experimental_release(key)
    assert loaded.n_bins == expected_bins
    assert loaded.covariance.shape == (expected_bins, expected_bins)
    summary = loaded.summary_dict()
    assert summary["covariance_min_eig"] > 0.0
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Offline subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_bundled_data_directory_under_150_kib():
    data_dir = Path(exp.__file__).resolve().parent / "data"
    files = [p for p in data_dir.iterdir() if p.is_file()]
    assert any(p.suffix == ".npz" for p in files)
    total_bytes = sum(p.stat().st_size for p in files)
    assert total_bytes < 150 * 1024, f"Bundled data {total_bytes} B exceeds 150 KiB budget"


def test_uniform_predict_events_and_to_block_spec_on_bundled_releases():
    pdg = np.array([[MUON_PDG, PROTON_PDG, 211]], dtype=np.int64)
    p4 = np.array(
        [
            [
                _p4(0.25, 0.0, 2.2, MUON_MASS_GEV),
                _p4(-0.15, 0.05, 0.65, PROTON_MASS_GEV),
                _p4(-0.10, -0.05, 0.45, 0.13957039),
            ]
        ],
        dtype=np.float64,
    )
    mask = np.array([[True, True, False]], dtype=bool)
    init_p4 = np.zeros((1, 2, 4), dtype=np.float64)
    init_p4[0, 0] = [3.0, 0.0, 0.0, 3.0]
    events_cc0pi = {
        "initial_p4": init_p4,
        "final_pdg": pdg,
        "final_p4": p4,
        "final_mask": mask,
    }

    for name in ("t2k_nd280_cc0pi_stv", "minerva_le_cc0pi_stv"):
        rel = exp.load_experimental_release(name)
        pred = rel.predict_events(events_cc0pi, mean_sigma_tot_1e38=8.5)
        assert pred.pred.shape == (rel.n_bins,)
        assert pred.cov_mc is not None and pred.cov_mc.shape == (rel.n_bins, rel.n_bins)
        assert pred.n_events == 1 and pred.n_signal == 1
        spec = rel.to_block_spec()
        assert isinstance(spec, ExperimentBlockSpec)
        assert spec.y_data.shape[0] == rel.n_bins

    mask_1pi = np.array([[True, False, True]], dtype=bool)
    events_1pi = {
        "initial_p4": init_p4,
        "final_pdg": pdg,
        "final_p4": p4,
        "final_mask": mask_1pi,
    }
    for name in ("t2k_nd280_cc1pi", "minerva_le_cc1pi", "minerva_le_ccinc"):
        rel = exp.load_experimental_release(name)
        pred = rel.predict_events(
            events_1pi,
            mean_sigma_tot_1e38=8.5,
            extra_channel_events={"nu14_p": events_1pi, "mean_sigma_tot_p_1e38": 1.2},
        )
        assert pred.pred.shape == (rel.n_bins,)
        spec = rel.to_block_spec()
        assert isinstance(spec, ExperimentBlockSpec)


def test_compound_target_combiner_ch_and_h2o():
    c12_per_nuc = np.array([1.0, 2.0])
    p_xs = np.array([0.5, 1.5])
    ch = exp.combine_ch_per_nucleon(c12_per_nuc, p_xs)
    ch_gen = exp.combine_compound_target_per_nucleon(
        {"C12": 12.0 * c12_per_nuc, "p": p_xs},
        exp.CH_STOICHIOMETRY,
    )
    ch_gen_pn = exp.combine_compound_target_per_nucleon(
        {"C12": c12_per_nuc, "p": p_xs},
        exp.CH_STOICHIOMETRY,
        inputs_are_per_nucleon=True,
    )
    np.testing.assert_allclose(ch, (12.0 * c12_per_nuc + p_xs) / 13.0, atol=1e-15)
    np.testing.assert_allclose(ch_gen, ch, atol=1e-15)
    np.testing.assert_allclose(ch_gen_pn, ch, atol=1e-15)

    h2o = exp.combine_compound_target_per_nucleon(
        {"O16": 16.0, "p": 1.0},  # note: per-constituent total in formula unit when inputs_are_per_nucleon=True
        exp.H2O_STOICHIOMETRY,
        inputs_are_per_nucleon=True,
    )
    assert h2o == pytest.approx((16.0 * 16.0 + 2.0 * 1.0) / 18.0)


def test_published_generator_chi2_json_loaded():
    all_tables = exp.load_published_generator_chi2()
    assert {
        "t2k_nd280_cc0pi_stv",
        "minerva_le_cc0pi_stv",
        "nustec_prd105_ch",
        "microboone_2402_19216_prd_table4",
        "microboone_gki_2310_prd109",
    } <= set(all_tables.keys())
    assert all_tables["t2k_nd280_cc0pi_stv"]["dpt"]["ndof"] == 8
