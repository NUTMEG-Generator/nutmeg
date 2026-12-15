"""Unit and integration tests for nutmeg.mockexp v0.1 cleanup and optimizations."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from nutmeg.data.h5_writer import write_generated_h5_shard
from nutmeg.mockexp import GeneratorConfig, InputSampleSpec, MeasurementSpec, generate_mock_dataset
from nutmeg.mockexp.event_table import (
    EventData,
    combine_event_data,
    load_h5_event_shard,
    load_input_sample,
)
from nutmeg.mockexp.schema import NormalizationSpec, ObservableSpec, SelectionSpec, Thresholds
from nutmeg.mockexp.selections import (
    compute_event_summary,
    compute_event_summary_vectorized,
    filter_sample_projectile_target_flux,
    signal_mask,
)
from nutmeg.mockexp.validation import validate_dataset
from nutmeg.physics.constants import MUON_MASS_GEV, PROTON_MASS_GEV, TAU_MASS_GEV
from nutmeg.physics.nuclear import ground_state_nuclear_mass
from nutmeg.physics.registry import p4_from_pdg_p3_numpy


def test_mockexp_import_has_no_uq_cycle_or_path_mutation(monkeypatch, tmp_path: Path) -> None:
    assert importlib.util.find_spec("nutmeg.mockexp.compare") is None
    assert importlib.util.find_spec("nutmeg.mockexp.cli") is None

    fake_repo = tmp_path / "hijack_repo"
    (fake_repo / "nutmeg" / "mockexp").mkdir(parents=True)
    code = (
        "import os, sys\n"
        f"os.environ['NUTMEG_ACCEPTED_REPO'] = {str(fake_repo)!r}\n"
        "import nutmeg.mockexp as m\n"
        "assert 'nutmeg.uq' not in sys.modules\n"
        f"assert not any({str(fake_repo)!r} in p for p in m.__path__)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_vectorized_selections_fix_signed_antibaryons_and_nutau_cc() -> None:
    """Antiproton (-2212) / antineutron (-2112) must not count as p/n, and nu_tau (16) -> tau- (15) + e- is CC!"""
    # Event 0: nu_mu (14) -> mu- (13) + pbar (-2212) + nbar (-2112) (antibaryons must go to n_other, NOT n_protons/n_neutrons!)
    # Event 1: nu_tau (16) -> tau- (15, p=2.0) + e- (11, p=0.6) + p (2212, p=0.8)
    # Event 2: nu_mu (14) -> mu- (13, p=1.5) + p (2212, p=0.7) (standard CC0pi1p)
    offsets = np.asarray([0, 3, 6, 8], dtype=np.int64)
    pdgs = np.asarray(
        [
            13, -2212, -2112,
            15, 11, 2212,
            13, 2212,
        ],
        dtype=np.int32,
    )
    pz = np.asarray([1.5, 0.8, 0.6, 2.0, 0.6, 0.8, 1.5, 0.7], dtype=np.float32)
    px = np.zeros_like(pz)
    py = np.zeros_like(pz)
    masses = np.asarray(
        [
            MUON_MASS_GEV, PROTON_MASS_GEV, 0.939565,
            TAU_MASS_GEV, 0.000511, PROTON_MASS_GEV,
            MUON_MASS_GEV, PROTON_MASS_GEV,
        ],
        dtype=np.float32,
    )
    energies = np.sqrt(pz * pz + masses * masses).astype(np.float32)

    data = EventData(
        events={
            "event_index": np.arange(3, dtype=np.int64),
            "projectile_pdg": np.asarray([14, 16, 14], dtype=np.int32),
            "projectile_E": np.asarray([3.5, 5.0, 2.5], dtype=np.float32),
            "projectile_px": np.zeros(3, dtype=np.float32),
            "projectile_py": np.zeros(3, dtype=np.float32),
            "projectile_pz": np.asarray([3.5, 5.0, 2.5], dtype=np.float32),
            "target_pdg": np.asarray([1000180400, 1000180400, 1000180400], dtype=np.int32),
            "target_A": np.asarray([40, 40, 40], dtype=np.int32),
            "target_Z": np.asarray([18, 18, 18], dtype=np.int32),
            "particle_offset": offsets,
            "event_weight": np.ones(3, dtype=np.float64),
            "total_xsec_weight": np.ones(3, dtype=np.float64),
            "source_index": np.zeros(3, dtype=np.int32),
        },
        particles={
            "event_index": np.asarray([0, 0, 0, 1, 1, 1, 2, 2], dtype=np.int64),
            "pdg": pdgs,
            "px": px,
            "py": py,
            "pz": pz,
            "E": energies,
        },
        source_metadata=[{"sample_id": "s0", "target_label": "Ar40"}],
    )

    thresholds = Thresholds()
    vec = compute_event_summary_vectorized(data, thresholds)
    ref = compute_event_summary(data, thresholds)

    # Event 0: antibaryons excluded from protons & neutrons!
    assert int(vec.counts["N_p_above_threshold"][0]) == 0
    assert int(vec.counts["N_n_above_threshold"][0]) == 0
    assert bool(vec.leading_proton_valid[0]) is False
    cc0pi1p = signal_mask(data, vec, "cc0pi1p")
    assert cc0pi1p.tolist() == [False, True, True]

    # Event 1: nu_tau CC selects tau- (15) despite secondary e- (11) above threshold!
    assert bool(vec.lepton_valid[1]) is True
    assert int(vec.lepton_pdg[1]) == 15

    # Vectorized and scalar summaries match across all 3 events
    np.testing.assert_array_equal(vec.lepton_valid, ref.lepton_valid)
    np.testing.assert_array_equal(vec.lepton_pdg, ref.lepton_pdg)
    np.testing.assert_array_equal(vec.counts["N_p_above_threshold"], ref.counts["N_p_above_threshold"])
    np.testing.assert_array_equal(vec.counts["N_n_above_threshold"], ref.counts["N_n_above_threshold"])


def _write_test_v2_shard(
    path: Path,
    *,
    target_pdg: int,
    n_events: int = 12,
    only_remnant_p4: bool = False,
) -> Path:
    rng = np.random.default_rng(42 + target_pdg)
    m_tgt = PROTON_MASS_GEV if target_pdg == 2212 else ground_state_nuclear_mass(40, 18)
    e_nu = rng.uniform(1.5, 4.0, size=n_events).astype(np.float32)
    initial_pdg = np.column_stack([np.full(n_events, 14, dtype=np.int64), np.full(n_events, target_pdg, dtype=np.int64)])
    initial_p4 = np.zeros((n_events, 2, 4), dtype=np.float32)
    initial_p4[:, 0, 0] = e_nu
    initial_p4[:, 0, 3] = e_nu
    initial_p4[:, 1, 0] = m_tgt

    final_pdg = np.tile(np.asarray([[13, 2212, 0]], dtype=np.int64), (n_events, 1))
    final_p3 = np.zeros((n_events, 3, 3), dtype=np.float32)
    final_p3[:, 0, 0] = 0.15
    final_p3[:, 0, 2] = 0.6 * e_nu
    final_p3[:, 1, 0] = -0.15
    final_p3[:, 1, 2] = 0.55
    final_mask = final_pdg != 0
    final_p4 = p4_from_pdg_p3_numpy(final_pdg, final_p3).astype(np.float32)
    final_p4[~final_mask] = 0.0

    rem_p3 = np.column_stack([np.zeros(n_events), np.zeros(n_events), np.full(n_events, 0.12)]).astype(np.float32)
    rem_m = 0.0 if target_pdg == 2212 else ground_state_nuclear_mass(39, 17)
    rem_e = np.sqrt(rem_m**2 + (rem_p3**2).sum(axis=-1)).astype(np.float32)
    rem_p4 = np.column_stack([rem_e, rem_p3]).astype(np.float32)

    write_generated_h5_shard(
        path,
        {
            "initial_pdg": initial_pdg,
            "initial_p4": initial_p4,
            "initial_mask": np.ones((n_events, 2), dtype=np.bool_),
            "final_pdg": final_pdg,
            "final_p3": final_p3,
            "final_p4": final_p4,
            "final_mask": final_mask,
            "remnant_present": np.full(n_events, target_pdg != 2212, dtype=np.bool_),
            "remnant_A": np.full(n_events, 0 if target_pdg == 2212 else 39, dtype=np.int64),
            "remnant_Z": np.full(n_events, 0 if target_pdg == 2212 else 17, dtype=np.int64),
            "remnant_N": np.full(n_events, 0 if target_pdg == 2212 else 22, dtype=np.int64),
            "remnant_ground_mass": np.full(n_events, rem_m, dtype=np.float32),
            "remnant_p3": rem_p3,
            "remnant_p4": rem_p4,
            "remnant_excitation": np.zeros(n_events, dtype=np.float32),
            "remnant_valid_AZ": np.ones(n_events, dtype=np.bool_),
            "remnant_valid_closure": np.ones(n_events, dtype=np.bool_),
        },
        split="val",
    )
    if only_remnant_p4:
        with h5py.File(path, "r+") as handle:
            del handle["val/remnant_p3"]
    return path


def test_h5_event_shard_fast_load_no_object_columns_and_opt_in_hash(tmp_path: Path) -> None:
    ar_h5 = _write_test_v2_shard(tmp_path / "ar40.h5", target_pdg=1000180400, n_events=10, only_remnant_p4=True)
    p_h5 = _write_test_v2_shard(tmp_path / "proton.h5", target_pdg=2212, n_events=6)

    # Default verify_hash=False skips full-file SHA-256 re-read
    spec_ar = InputSampleSpec(
        sample_id="ar40_genie",
        h5_path=ar_h5,
        h5_split="val",
        generator="GENIE",
        generator_tune="AR23_20i",
        flux_id="bnb_fhc",
    )
    data_ar = load_h5_event_shard(spec_ar)
    assert data_ar.source_metadata[0]["content_hash"] is None

    # Zero dtype=object string arrays anywhere in events or particles!
    for col_name, arr in data_ar.events.items():
        assert arr.dtype != object, f"events[{col_name!r}] unexpectedly has dtype=object"
    for col_name, arr in data_ar.particles.items():
        assert arr.dtype != object, f"particles[{col_name!r}] unexpectedly has dtype=object"

    # Momenta stay native float32 and remnant_p4[:, 1:4] fallback populates remnant_p3[:, 2]
    for k in ("px", "py", "pz", "E"):
        assert data_ar.particles[k].dtype == np.float32
    np.testing.assert_allclose(data_ar.events["remnant_p3"][:, 2], 0.12, atol=1e-6)
    assert data_ar.events["target_A"].tolist() == [40] * 10
    assert data_ar.events["target_Z"].tolist() == [18] * 10

    # Opt-in verify_hash=True computes sha256
    data_hashed = load_h5_event_shard(InputSampleSpec(sample_id="ar40_hashed", h5_path=ar_h5, h5_split="val", verify_hash=True))
    assert str(data_hashed.source_metadata[0]["content_hash"]).startswith("sha256:")

    # Bare proton target 2212 decodes target_A=1, target_Z=1
    spec_p = InputSampleSpec(
        sample_id="p_nuwro",
        h5_path=p_h5,
        h5_split="val",
        generator="NuWro",
        flux_id="minerva_le",
    )
    data_p = load_input_sample(spec_p)
    assert data_p.events["target_A"].tolist() == [1] * 6
    assert data_p.events["target_Z"].tolist() == [1] * 6
    assert data_p.events["target_pdg"].tolist() == [2212] * 6

    # Multi-shard combine_event_data + shard-level source_metadata filtering
    combined = combine_event_data([data_ar, data_p])
    assert combined.n_events == 16
    mask_ar = filter_sample_projectile_target_flux(
        combined,
        SimpleNamespace(
            truth_sample_id="ar40_genie",
            projectile={"pdg": 14},
            target={"label": "Ar40"},
            beam={"flux_id": "bnb_fhc"},
        ),
    )
    assert mask_ar.sum() == 10 and mask_ar[:10].all() and not mask_ar[10:].any()

    mask_p = filter_sample_projectile_target_flux(
        combined,
        SimpleNamespace(
            truth_sample_id="p_nuwro",
            projectile={"pdg": 14},
            target={"A": 1, "Z": 1},
            beam={"flux_id": "minerva_le"},
        ),
    )
    assert mask_p.sum() == 6 and not mask_p[:10].any() and mask_p[10:].all()


def test_generate_mock_dataset_and_validate_end_to_end(tmp_path: Path) -> None:
    ar_h5 = _write_test_v2_shard(tmp_path / "ar40_mock.h5", target_pdg=1000180400, n_events=24)
    out_dir = tmp_path / "mock_out"
    spec = InputSampleSpec(
        sample_id="ar40_sample",
        h5_path=ar_h5,
        h5_split="val",
        generator="GENIE",
        flux_id="flat",
        target_label="Ar40",
    )
    custom_meas = MeasurementSpec(
        measurement_id="cc0pi1p_p_mu_shape",
        suite_id="unit_test_suite",
        split="validation",
        support=SelectionSpec(signal="cc0pi1p"),
        observables=(ObservableSpec(name="lepton_p", bins=[0.0, 1.0, 2.0, 4.0], unit="GeV"),),
        normalization=NormalizationSpec(kind="shape", bin_width_normalized=True),
        projectile={"pdg": 14},
        target={"label": "Ar40"},
    )
    out_bundle = generate_mock_dataset(
        [spec],
        suite_ids=(),
        output_dir=out_dir,
        config=GeneratorConfig(dataset_id="slice1_unit_mock", overwrite=True),
        extra_measurements=(custom_meas,),
    )
    assert len(out_bundle["manifest"]["measurements"]) == 1
    report = validate_dataset(out_dir)
    assert not report.errors
    npz_data = np.load(out_dir / "measurements" / "cc0pi1p_p_mu_shape.npz")
    assert float(np.sum(npz_data["values"])) == pytest.approx(1.0, rel=1e-6)
