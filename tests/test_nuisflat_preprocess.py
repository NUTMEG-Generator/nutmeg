"""NUISANCE flat-tree (NUISFLAT) input for the GST -> H5 converter.

Synthetic NUISFLAT files are written with uproot in the layout NUISANCE's
GenericFlux_Vectors uses (shared ``nfsp``/``ninitp``/``nvertp`` counters, GeV
units) and reproduce the generator conventions found in the IoP-review files:
GENIE ion in the initial stack, hA compound clusters and MEC cluster nucleons
listed as initial state, a bindino pseudo-particle, a coherent target recoil,
NEUT Pauli-blocked rows with an empty final state, NuWro 2p2h and 3-nucleon
MEC, and GiBUU's tgt=0 / weighted / stale-vertex output.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import awkward as ak
import h5py
import numpy as np
import pytest

from nutmeg.data.gst import (
    TARGET_RECOIL_POLICY,
    ConversionOptions,
    _convert_arrays,
    _SplitWriter,
    build_v2_particle_signatures,
    count_particle_and_final_pdgs,
)
from nutmeg.data.nuisflat import (
    NuisflatOptions,
    nuisance_mode_flags,
    parse_nuisflat_filename,
    read_nuisflat_file,
    resolve_target,
)
from nutmeg.data.remnant import ground_state_nuclear_mass
from nutmeg.data.truth_only import (
    TRAINING_USE_ATTR,
    TRAINING_USE_FORBIDDEN,
    TRUTH_ONLY_GROUP,
)

EXCLUDE_9_10 = NuisflatOptions(exclude_energy_ranges_GeV=((9.0, 10.0),))

REPO_ROOT = Path(__file__).resolve().parents[1]
AR40 = 1000180400
M_AR40 = ground_state_nuclear_mass(40, 18)
M_P = 0.938272
M_N = 0.939565


def _p(pdg, E, px=0.0, py=0.0, pz=None):
    if pz is None:
        pz = 0.0
    return {"pdg": pdg, "E": E, "px": px, "py": py, "pz": pz}


def _event(
    *,
    mode,
    final,
    init,
    vert,
    nu=14,
    enu=2.0,
    tgt=AR40,
    tgta=40,
    tgtz=18,
    weight=1.0,
    pdglep=None,
):
    leptons = [p for p in final if 11 <= abs(p["pdg"]) <= 16]
    if pdglep is None:
        pdglep = max(leptons, key=lambda p: p["E"])["pdg"] if leptons else 0
    return {
        "Mode": mode,
        "cc": int(abs(mode) <= 30),
        "PDGnu": nu,
        "Enu_true": enu,
        "tgt": tgt,
        "tgta": tgta,
        "tgtz": tgtz,
        "PDGLep": pdglep,
        "Weight": weight,
        "InputWeight": weight,
        "RWWeight": 1.0,
        "final": final,
        "init": init,
        "vert": vert,
    }


def write_nuisflat(
    path: Path, events: list[dict], *, fscale: float = 1.0e-43, flux=None, evt=None, flux_edges=None
) -> Path:
    import uproot

    def stack(key):
        return ak.zip(
            {
                "px": [[float(p["px"]) for p in ev[key]] for ev in events],
                "py": [[float(p["py"]) for p in ev[key]] for ev in events],
                "pz": [[float(p["pz"]) for p in ev[key]] for ev in events],
                "E": [[float(p["E"]) for p in ev[key]] for ev in events],
                "pdg": ak.values_astype(ak.Array([[int(p["pdg"]) for p in ev[key]] for ev in events]), np.int32),
            }
        )

    scalars = {
        "Mode": np.int32,
        "cc": np.int8,
        "PDGnu": np.int32,
        "Enu_true": np.float32,
        "tgt": np.int32,
        "tgta": np.int32,
        "tgtz": np.int32,
        "PDGLep": np.int32,
        "Weight": np.float32,
        "InputWeight": np.float32,
        "RWWeight": np.float32,
    }
    data = {key: np.asarray([ev[key] for ev in events], dtype=dtype) for key, dtype in scalars.items()}
    data["fScaleFactor"] = np.full(len(events), fscale, dtype=np.float64)
    data["fsp"] = stack("final")
    data["init"] = stack("init")
    data["vert"] = stack("vert")
    counters = {"fsp": "nfsp", "init": "ninitp", "vert": "nvertp"}
    with uproot.recreate(path) as handle:
        handle.mktree(
            "FlatTree_VARS",
            {key: (value.type if isinstance(value, ak.Array) else value.dtype) for key, value in data.items()},
            counter_name=lambda counted: counters[counted],
            field_name=lambda outer, inner: inner if outer == "fsp" else f"{inner}_{outer}",
        )
        handle["FlatTree_VARS"].extend(data)
        edges = np.asarray(flux_edges if flux_edges is not None else [0.0, 1.0, 2.0, 3.0, 4.0])
        handle["FlatTree_FLUX"] = (np.asarray(flux if flux is not None else [0.0, 2.0, 0.0, 0.0]), edges)
        handle["FlatTree_EVT"] = (np.asarray(evt if evt is not None else np.zeros(len(edges) - 1)), edges)
    return path


def genie_like_events() -> list[dict]:
    nu = _p(14, 2.0, pz=2.0)
    target = _p(AR40, M_AR40)
    hit_n = _p(2112, 0.92, px=0.1)
    # 0: CC QE (+ hA compound cluster listed as initial state, not primary).
    mu0 = _p(13, 1.2, px=0.3, pz=1.1)
    p0 = _p(2212, 1.0, px=-0.2, pz=0.4)
    p0_post = _p(2212, 0.99, px=-0.19, pz=0.39)
    ev0 = _event(
        mode=1,
        final=[mu0, p0_post, _p(2000000101, 0.008)],
        init=[nu, target, hit_n, _p(2000000300, 0.4)],
        vert=[nu, target, hit_n, mu0, p0],
    )
    # 1: NC single pi0 with an e+e- pair whose electron outruns the neutrino.
    nu_out = _p(14, 0.4, pz=0.4)
    e_minus = _p(11, 0.5, pz=0.5)
    ev1 = _event(
        mode=32,
        final=[nu_out, _p(2212, 1.1, pz=0.5), _p(111, 0.3, pz=0.2), e_minus, _p(-11, 0.1, pz=0.1)],
        init=[nu, target, _p(2212, 0.93)],
        vert=[nu, target, _p(2212, 0.93), nu_out, _p(2212, 1.1, pz=0.5), _p(111, 0.3, pz=0.2)],
    )
    # 2: CC coherent pi+ with an exact target recoil in the final state.
    mu2 = _p(13, 1.2, px=0.1, pz=1.15)
    pi2 = _p(211, 0.75, px=-0.05, pz=0.7)
    recoil_p = np.asarray([2.0 + M_AR40, 0.0, 0.0, 2.0]) - np.asarray([1.2, 0.1, 0.0, 1.15]) - np.asarray([0.75, -0.05, 0.0, 0.7])
    recoil = _p(AR40, float(recoil_p[0]), px=float(recoil_p[1]), py=float(recoil_p[2]), pz=float(recoil_p[3]))
    ev2 = _event(mode=16, final=[mu2, pi2, recoil], init=[nu, target], vert=[nu, target, mu2, pi2, recoil])
    # 3: NEUT-style Pauli-blocked row: empty final state, PDGLep = 0.
    ev3 = _event(mode=11, final=[], init=[nu, _p(2212, 0.95)], vert=[nu, _p(2212, 0.95), _p(13, 1.0), _p(2212, 1.0), _p(211, 0.3)])
    # 4: inside the default 9-10 GeV exclusion window.
    ev4 = _event(
        mode=1,
        enu=9.5,
        final=[_p(13, 8.0, pz=8.0), _p(2212, 1.5, pz=1.0)],
        init=[_p(14, 9.5, pz=9.5), target, hit_n],
        vert=[_p(14, 9.5, pz=9.5), target, hit_n, _p(13, 8.0, pz=8.0), _p(2212, 1.5, pz=1.0)],
    )
    # 5: GENIE MEC: cluster plus its two nucleons are filed as initial state.
    cluster = _p(2000000201, 1.85, px=0.2)
    n_a, n_b = _p(2212, 1.1, pz=0.3), _p(2212, 1.0, px=0.1)
    mu5 = _p(13, 1.0, pz=0.9)
    ev5 = _event(
        mode=2,
        final=[mu5, n_a, n_b],
        init=[nu, target, cluster, n_a, n_b],
        vert=[nu, target, cluster, n_a, n_b, mu5],
    )
    return [ev0, ev1, ev2, ev3, ev4, ev5]


def test_filename_parsing_and_config_registry():
    mono = parse_nuisflat_filename(
        "/x/monoenergetic/NUWRO_LFGRPA/MONOENSEMBLE_-12_Ar40_0.105GeV_NUWRO_LFGRPA_100k_0000_NUISFLAT.root"
    )
    assert mono["kind"] == "monoenergetic"
    assert (mono["nu_pdg_file"], mono["target_token"], mono["energy_nominal_GeV"]) == (-12, "Ar40", 0.105)
    assert (mono["generator"], mono["generator_version"], mono["id"]) == ("NuWro", "19.02.2", 7)
    exp = parse_nuisflat_filename("DUNEND_FHC_numu_neutron_GENIEv3_G18_10a_00_000_1M_0003_NUISFLAT.root")
    assert (exp["kind"], exp["flux"], exp["target_token"], exp["replica"]) == ("experiment", "DUNEND_FHC_numu", "neutron", 3)
    assert (exp["config"], exp["nu_pdg_file"]) == ("GENIEv3_G18_10a_00_000", 14)
    sk = parse_nuisflat_filename("T2KSK_osc_RHC_nuebar_H2O_GiBUU_1M_0000_NUISFLAT.root")
    assert (sk["flux"], sk["target_token"], sk["generator"], sk["nu_pdg_file"]) == ("T2KSK_osc_RHC_nuebar", "H2O", "GiBUU", -12)
    tut = parse_nuisflat_filename("GENIEv3_AR23_MINERvA_LE_FHC_numu_NUISFLAT.root")
    assert (tut["kind"], tut["config"], tut["flux"]) == ("tutorial", "GENIEv3_AR23", "MINERvA_LE_FHC_numu")


def test_mode_flags_follow_neut_codes_and_gibuu_exception():
    modes = np.asarray([1, -1, 2, 53, 11, -13, 10, 30, 21, 26, -46, 16, 36, 15, 54, 55, 42, 52])
    flags = nuisance_mode_flags(modes, "GENIE")
    assert flags["qel"].tolist() == [m in (1, -1, 52) for m in modes]
    assert flags["mec"].tolist() == [m in (2, 53) for m in modes]
    assert flags["res"].tolist() == [m in (11, -13, 10, 30, 42) for m in modes]
    assert flags["dis"].tolist() == [m in (21, 26, -46) for m in modes]
    assert flags["coh"].tolist() == [m in (16, 36) for m in modes]
    gibuu = nuisance_mode_flags(np.asarray([42, 10]), "GiBUU")
    assert gibuu["mec"].tolist() == [True, False]
    assert gibuu["res"].tolist() == [False, True]


def test_target_resolution_conventions():
    A, Z, pdg, leptonic = resolve_target(
        np.asarray([40, 1, 1, 0, 0, 12]), np.asarray([18, 1, 0, 1, 0, 6]), np.asarray([0, 2212, 0, 2112, 11, 1000010010])
    )
    assert pdg.tolist() == [AR40, 2212, 2112, 2112, 11, 1000060120]
    assert A.tolist() == [40, 1, 1, 1, 0, 12]
    assert Z.tolist() == [18, 1, 0, 0, 0, 6]
    assert leptonic.tolist() == [False, False, False, False, True, False]


def test_genie_like_nuisflat_translation(tmp_path):
    path = write_nuisflat(tmp_path / "MONOENSEMBLE_14_Ar40_2.000GeV_GENIEv3_G18_10a_00_000_100k_0000_NUISFLAT.root", genie_like_events())
    # Explicit exclusion window (the default keeps full energy ranges).
    arrays, extra = read_nuisflat_file(path, EXCLUDE_9_10)
    record = extra["file_record"]
    assert record["n_entries_file"] == 6
    assert record["n_rows_kept"] == 4
    assert record["n_dropped_no_final_lepton"] == 1
    assert record["n_dropped_energy_window"] == 1
    assert arrays["iev"].tolist() == [0, 1, 2, 5]
    # Primary lepton by flavour, not by NUISANCE's highest-momentum PDGLep.
    assert arrays["fspl"].tolist() == [13, 14, 13, 13]
    assert record["n_pdglep_not_primary"] == 1
    assert arrays["cc"].tolist() == [True, False, True, True]
    # Bindino dropped, outgoing e+e- kept as ordinary final particles.
    assert ak.to_list(arrays["pdgf"]) == [[2212], [2212, 111, 11, -11], [211, AR40], [2212, 2212]]
    assert arrays["qel"].tolist() == [True, False, False, False]
    assert arrays["coh"].tolist() == [False, False, True, False]
    assert arrays["mec"].tolist() == [False, False, False, True]
    assert arrays["tgt"].tolist() == [AR40] * 4
    meta = extra["metadata"]
    truth = extra["truth_only"]
    assert not {"hitnuc", "hitnuc_p4", "hitnuc_count", "pre_fsi_valid"} & set(meta)
    assert truth["struck_nucleon/pdg"].tolist() == [2112, 2212, 0, 2000000201]
    assert truth["struck_nucleon/count"].tolist() == [1, 1, 0, 2]
    assert meta["nuis_mode"].tolist() == [1, 32, 16, 2]
    # Pre-FSI: QE nucleon; NC hadrons; coherent pion + recoil; MEC cluster nucleons.
    assert [sorted(row) for row in ak.to_list(arrays["pdgi"])] == [[2212], [111, 2212], [211, AR40], [2212, 2212]]
    assert truth["pre_fsi/valid"].tolist() == [True] * 4
    # GST-calc kinematics from the beam and lepton four-vectors.
    k1 = np.asarray([2.0, 0.0, 0.0, 2.0])
    k2 = np.asarray([1.2, 0.3, 0.0, 1.1])
    q = k1 - k2
    Q2 = -(q[0] ** 2 - q[1:] @ q[1:])
    assert np.isclose(arrays["Q2"][0], Q2, rtol=1e-6)
    assert record["sigma_kept_cm2_per_nucleon"] == pytest.approx(1.0e-43 * 4)

    signatures = build_v2_particle_signatures([14, 13, 11, -11, 2212, 111, 211, AR40])
    chunk = _convert_arrays(
        arrays,
        path.name,
        set(),
        8,
        particle_signatures=signatures,
        target_recoil_policy=True,
        include_pre_fsi=True,
        extra=extra,
    )
    # Coherent recoil leaves the ordinary final state and closes exactly.
    assert chunk["target_recoil_present"].tolist() == [False, False, True, False]
    assert chunk["final_pdg"][2].tolist()[:3] == [13, 211, 0]
    assert chunk["remnant_A"][2] == 40 and chunk["remnant_Z"][2] == 18
    assert chunk["metadata_attrs"]["wght_source"].startswith("nuisflat:Weight")
    assert np.isnan(chunk["metadata"]["XSec"]).all()
    assert chunk[f"{TRUTH_ONLY_GROUP}/pre_fsi/mask"].sum(axis=1).tolist() == [1, 2, 2, 2]
    assert not any(key.startswith("pre_fsi") for key in chunk)
    assert chunk["file_record"]["config"] == "GENIEv3_G18_10a_00_000"

    out = tmp_path / "genie.h5"
    writer = _SplitWriter(out, "train", 4, 8, "lzf", particle_signatures=signatures, source_format="nuisflat", target_recoil_policy=True)
    writer.write(chunk, np.ones(4, dtype=np.bool_))
    writer.close()
    with h5py.File(out, "r") as handle:
        assert handle.attrs["nutmeg_source_format"] == "nuisflat"
        group = handle["train"]
        assert group.attrs["target_recoil_policy"] == TARGET_RECOIL_POLICY
        assert group["metadata/source_file_index"][:].tolist() == [0, 0, 0, 0]
        truth_group = group[TRUTH_ONLY_GROUP]
        assert truth_group.attrs[TRAINING_USE_ATTR] == TRAINING_USE_FORBIDDEN
        assert truth_group.attrs["description"]
        for sub in ("pre_fsi", "struck_nucleon"):
            assert truth_group[sub].attrs[TRAINING_USE_ATTR] == TRAINING_USE_FORBIDDEN
        assert truth_group["struck_nucleon/p4"].shape == (4, 4)
        assert truth_group["pre_fsi/pdg"].shape == (4, 8)
        assert truth_group["pre_fsi/valid"][:].tolist() == [True] * 4
        assert "pre_fsi" not in group and "hitnuc" not in group["metadata"]
        assert group["diagnostics/target_recoil_present"][:].tolist() == [False, False, True, False]
        table = handle["source_files"]
        assert table.attrs["split"] == "train"
        assert table["n_rows_this_split"][:].tolist() == [4]
        assert table["n_dropped_no_final_lepton"][:].tolist() == [1]
        assert table["config_id"][:].tolist() == [1]
        assert table["flux_hist_values_len"][:].tolist() == [4]
        assert table["fScaleFactor"][0] == pytest.approx(1.0e-43)


def test_nuisflat_v2_ledger_counts_match_conversion(tmp_path):
    path = write_nuisflat(tmp_path / "MONOENSEMBLE_14_Ar40_2.000GeV_GENIEv3_G18_10a_00_000_100k_0000_NUISFLAT.root", genie_like_events())
    options = ConversionOptions(input_format="nuisflat", target_recoil_policy=True, include_pre_fsi=True)
    all_counts, final_counts = count_particle_and_final_pdgs([path], options=options)
    # Coherent recoil and bindino excluded; the Pauli-blocked row is not counted
    # and no energy window applies by default (the 9.5 GeV row counts).
    assert final_counts == {13: 4, 2212: 5, 14: 1, 111: 1, 11: 1, -11: 1, 211: 1}
    assert all_counts[AR40] == 5 and all_counts[14] == 6


def test_neut_nuwro_struck_pairs_and_three_nucleon_mec(tmp_path):
    nu = _p(14, 2.0, pz=2.0)
    mu = _p(13, 1.0, pz=0.9)
    events = [
        _event(mode=2, final=[mu, _p(2212, 1.0), _p(2212, 1.1)], init=[nu, _p(2112, 0.93), _p(2212, 0.94)], vert=[nu, _p(2112, 0.93), _p(2212, 0.94), mu, _p(2212, 1.0), _p(2212, 1.1)]),
        _event(mode=2, final=[mu, _p(2212, 1.0), _p(2112, 1.1)], init=[nu, _p(2112, 0.93), _p(2112, 0.94)], vert=[nu, _p(2112, 0.93), _p(2112, 0.94), mu, _p(2212, 1.0), _p(2112, 1.1)]),
        _event(
            mode=2,
            final=[mu, _p(2212, 1.0), _p(2212, 1.1), _p(2112, 1.0)],
            init=[nu, _p(2112, 0.93), _p(2112, 0.94), _p(2212, 0.94)],
            vert=[nu, _p(2112, 0.93), _p(2112, 0.94), _p(2212, 0.94), mu, _p(2212, 1.0), _p(2212, 1.1), _p(2112, 1.0)],
        ),
        # NuWro coherent: only the probe in the initial stack, no recoil ion.
        _event(mode=16, final=[mu, _p(211, 1.0, pz=1.0)], init=[nu], vert=[nu, mu, _p(211, 1.0, pz=1.0)]),
    ]
    path = write_nuisflat(tmp_path / "MONOENSEMBLE_14_Ar40_2.000GeV_NUWROv25.3.1_100k_0000_NUISFLAT.root", events)
    arrays, extra = read_nuisflat_file(path, NuisflatOptions())
    truth = extra["truth_only"]
    assert truth["struck_nucleon/pdg"].tolist() == [2000000201, 2000000200, 0, 0]
    assert truth["struck_nucleon/count"].tolist() == [2, 2, 3, 0]
    np.testing.assert_allclose(
        truth["struck_nucleon/p4"][:, 0], [0.93 + 0.94, 0.93 + 0.94, 0.93 + 0.94 + 0.94, 0.0], rtol=1e-6
    )
    assert extra["file_record"]["n_struck_nucleons_ge3"] == 1
    assert [sorted(row) for row in ak.to_list(arrays["pdgi"])] == [[2212, 2212], [2112, 2212], [2112, 2212, 2212], [211]]


def test_gibuu_like_weights_target_code_and_missing_pre_fsi(tmp_path):
    nu = _p(14, 2.0, pz=2.0)
    events = []
    for i, weight in enumerate((0.002, 1.5, 27.0)):
        mu = _p(13, 1.0 + 0.1 * i, pz=0.9)
        p = _p(2212, 1.05, pz=0.3)
        # Stale vertex flags: the vertex stack repeats init + final.
        events.append(
            _event(mode=(1, 10, 2)[i], final=[mu, p], init=[nu, _p(2112, 0.92)], vert=[nu, _p(2112, 0.92), mu, p], tgt=0, weight=weight)
        )
    path = write_nuisflat(tmp_path / "MONOENSEMBLE_14_Ar40_2.000GeV_GiBUU_100k_0000_NUISFLAT.root", events, fscale=2.0e-43)
    arrays, extra = read_nuisflat_file(path, NuisflatOptions())
    assert arrays["tgt"].tolist() == [AR40] * 3
    assert extra["file_record"]["n_tgt_branch_disagrees"] == 3
    assert extra["file_record"]["pre_fsi_available"] is False
    assert arrays["ni"].tolist() == [0, 0, 0]
    assert extra["truth_only"]["pre_fsi/valid"].tolist() == [False] * 3
    np.testing.assert_allclose(arrays["wght"], [0.002, 1.5, 27.0], rtol=1e-6)
    assert extra["file_record"]["sigma_kept_cm2_per_nucleon"] == pytest.approx(2.0e-43 * 28.502, rel=1e-6)
    assert arrays["res"].tolist() == [False, True, False]


def _run_cli(src: Path, out: Path, *extra: str) -> None:
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "preprocess_gst_shards.py"),
            "--input-format",
            "nuisflat",
            "--input-dir",
            str(src),
            "--output-dir",
            str(out),
            "--prefix",
            "tiny",
            "--max-final-particles",
            "8",
            "--workers",
            "2",
            "--skip-artifacts",
            "--quiet",
            *extra,
        ],
        check=True,
        env=env,
    )


def test_cli_end_to_end_audit_and_loader(tmp_path):
    src = tmp_path / "src" / "GENIEv3_G18_10a_00_000"
    src.mkdir(parents=True)
    events = genie_like_events()
    for rep in range(3):
        write_nuisflat(src / f"MONOENSEMBLE_14_Ar40_2.000GeV_GENIEv3_G18_10a_00_000_100k_{rep:04d}_NUISFLAT.root", events)
    out = tmp_path / "h5"
    # 2-entry pieces: three pieces per file merge into one source-file record.
    _run_cli(
        tmp_path / "src",
        out,
        "--target-events-per-shard",
        "4",
        "--train-fraction",
        "0.34",
        "--val-fraction",
        "0.33",
        "--write-batch-files",
        "2",
        "--nuisflat-piece-entries",
        "2",
        "--nuisflat-rate",
        "off",
        "--split-mode",
        "file",
    )
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["input_format"] == "nuisflat"
    assert manifest["conversion_options"]["nuisflat_exclude_energy_ranges_GeV"] == []
    assert manifest["conversion_options"]["target_recoil_policy"] == TARGET_RECOIL_POLICY
    assert manifest["n_events"] == 15
    shards = sorted(out.glob("*/*.h5"))
    assert {p.parent.name for p in shards} >= {"train", "val", "test", "audit"}
    for shard in shards:
        with h5py.File(shard, "r") as handle:
            split = shard.parent.name
            group = handle[split]
            assert handle.attrs["nutmeg_h5_contract_version"] == "2.0.0"
            assert group.attrs["nuisflat_adapter_version"] == "1"
            assert json.loads(group.attrs["projectile_energy_exclusion_GeV_json"]) == []
            assert group.attrs["nutmeg_shard_complete"]
            assert int(group.attrs["nutmeg_shard_events"]) == group["initial_pdg"].shape[0] == 5
            table = handle["source_files"]
            assert table["n_pieces"][:].tolist() == [3]
            assert table["n_rows_this_split"][:].tolist() == [5]
            assert table["n_dropped_energy_window"][:].tolist() == [0]
            assert table["n_pdglep_not_primary"][:].tolist() == [1]
            assert group["metadata/iev"][:].tolist() == [0, 1, 2, 4, 5]
            assert group[TRUTH_ONLY_GROUP].attrs[TRAINING_USE_ATTR] == TRAINING_USE_FORBIDDEN
            assert "rate" not in handle
            assert group.attrs["nutmeg_split_mode"] == "file"
            assert json.loads(handle.attrs["contract_extensions"]) == ["source_files_v1", "truth_only_not_for_training_v1"]
    audit_json = tmp_path / "audit.json"
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "audit_h5_tree.py"), str(out), "--output", str(audit_json), "--workers", "1"],
        check=True,
        env=env,
        stdout=subprocess.DEVNULL,
    )
    report = json.loads(audit_json.read_text())
    assert report["summary"]["status_counts"] == {"ok": len(shards)}

    from nutmeg.data.h5_contract import validate_h5_contract
    from nutmeg.data.truth_only import is_truth_only_path

    train = next(p for p in shards if p.parent.name == "train")
    validate_h5_contract(train)
    with h5py.File(train, "r") as handle:
        grp = handle["train"]
        assert grp["initial_pdg"].shape[0] == 5
        meta_keys = set(grp["metadata"].keys())
        assert "nuis_mode" in meta_keys
        assert not {"hitnuc", "hitnuc_p4", "hitnuc_count", "pre_fsi_valid"} & meta_keys
        assert is_truth_only_path(f"{TRUTH_ONLY_GROUP}/pre_fsi/n_raw")




def test_default_keeps_full_energy_range(tmp_path):
    path = write_nuisflat(tmp_path / "MONOENSEMBLE_14_Ar40_2.000GeV_GENIEv3_G18_10a_00_000_100k_0000_NUISFLAT.root", genie_like_events())
    arrays, extra = read_nuisflat_file(path, NuisflatOptions())
    record = extra["file_record"]
    assert record["n_dropped_energy_window"] == 0
    assert record["n_rows_kept"] == 5
    assert arrays["iev"].tolist() == [0, 1, 2, 4, 5]
    assert 9.5 in np.round(np.asarray(arrays["Ev"]), 6).tolist()
    assert record["sigma_kept_cm2_per_nucleon"] == pytest.approx(1.0e-43 * 5)


def test_no_truth_only_content_without_opt_in(tmp_path):
    path = write_nuisflat(tmp_path / "MONOENSEMBLE_14_Ar40_2.000GeV_GENIEv3_G18_10a_00_000_100k_0000_NUISFLAT.root", genie_like_events())
    arrays, extra = read_nuisflat_file(path, NuisflatOptions(include_pre_fsi=False))
    assert extra["truth_only"] == {}
    signatures = build_v2_particle_signatures([14, 13, 11, -11, 2212, 111, 211, AR40])
    chunk = _convert_arrays(arrays, path.name, set(), 8, particle_signatures=signatures, extra=extra)
    assert not any(TRUTH_ONLY_GROUP in key for key in chunk)


def test_gst_recoil_policy_default_on_for_v2_contract():
    target_mass = ground_state_nuclear_mass(40, 18)
    arrays = ak.Array(
        {
            "neu": [14],
            "fspl": [13],
            "tgt": [AR40],
            "Z": [18],
            "A": [40],
            "Ev": [1.0],
            "pxv": [0.0],
            "pyv": [0.0],
            "pzv": [1.0],
            "El": [0.6],
            "pxl": [0.0],
            "pyl": [0.0],
            "pzl": [0.6],
            "pdgf": [[211, AR40]],
            "Ef": [[0.4, target_mass]],
            "pxf": [[0.0, 0.0]],
            "pyf": [[0.0, 0.0]],
            "pzf": [[0.4, 0.0]],
            "wght": [0.75],
            "XSec": [2.5e-38],
            "cc": [True],
            "nc": [False],
            "coh": [True],
        }
    )
    signatures = build_v2_particle_signatures([14, 13, 211, AR40])
    # Explicit opt-out and legacy v1 output (no signature table) keep the recoil.
    for legacy in (
        _convert_arrays(arrays, "coh.gst.root", set(), 4, particle_signatures=signatures, target_recoil_policy=False),
        _convert_arrays(arrays, "coh.gst.root", {13, 211, AR40}, 4),
    ):
        assert legacy["final_pdg"][0].tolist()[:3] == [13, 211, AR40]
        assert "target_recoil_present" not in legacy
    # Default (v2): coherent target recoil is factorized.
    chunk = _convert_arrays(arrays, "coh.gst.root", set(), 4, particle_signatures=signatures)
    assert chunk["final_pdg"][0].tolist() == [13, 211, 0, 0]
    assert chunk["target_recoil_present"].tolist() == [True]
    assert chunk["remnant_A"].tolist() == [40] and chunk["remnant_Z"].tolist() == [18]
    assert np.isclose(chunk["remnant_missing_mass"][0], target_mass, atol=5e-5)
    assert chunk["metadata_attrs"]["target_recoil_policy"] == TARGET_RECOIL_POLICY


def test_entry_pieces_reproduce_whole_file(tmp_path):
    from nutmeg.data.nuisflat import RECORD_ADDITIVE_KEYS, file_entry_pieces

    path = write_nuisflat(tmp_path / "MONOENSEMBLE_14_Ar40_2.000GeV_GENIEv3_G18_10a_00_000_100k_0000_NUISFLAT.root", genie_like_events())
    whole, whole_extra = read_nuisflat_file(path, NuisflatOptions())
    pieces = file_entry_pieces(path, 4)
    assert pieces == [(0, 4), (4, 6)]
    parts = [read_nuisflat_file(path, NuisflatOptions(), entry_start=a, entry_stop=b) for a, b in pieces]
    joined = ak.concatenate([arrays for arrays, _ in parts])
    assert ak.to_list(joined) == ak.to_list(whole)
    for key in RECORD_ADDITIVE_KEYS:
        assert sum(extra["file_record"][key] for _, extra in parts) == whole_extra["file_record"][key]
    for key in ("n_entries_file", "n_rows_kept", "n_dropped_no_final_lepton", "sum_weight_kept", "sigma_kept_cm2_per_nucleon"):
        assert {extra["file_record"][key] for _, extra in parts} == {whole_extra["file_record"][key]}


def _mono_events(enu: float, n: int, *, weight: float = 1.0) -> list[dict]:
    target = _p(AR40, M_AR40)
    out = []
    for i in range(n):
        mu = _p(13, 0.6 * enu, px=0.01 * i, pz=0.55 * enu)
        proton = _p(2212, 1.0, pz=0.2)
        out.append(
            _event(
                mode=1,
                enu=enu,
                weight=weight,
                final=[mu, proton],
                init=[_p(14, enu, pz=enu), target, _p(2112, 0.92)],
                vert=[_p(14, enu, pz=enu), target, _p(2112, 0.92), mu, proton],
            )
        )
    return out


def test_mono_rate_closure_reproduces_sigma_at_every_grid_point(tmp_path):
    from nutmeg.data.nuisflat_rate import CM2_PER_GEV_MINUS2, rate_closure_rows
    from nutmeg.data.rate_contract import validate_rate_contract
    from nutmeg.data.rate_exposure import ExposureRateDataset

    src = tmp_path / "src" / "NEUT580"
    src.mkdir(parents=True)
    # Unequal files per energy and file-dependent fScaleFactor/weights.
    layout = {0.5: 3, 1.0: 1, 2.5: 2}
    sigma_pn = {0.5: 0.4e-38, 1.0: 0.9e-38, 2.5: 2.2e-38}
    expected = {}
    for energy, n_files in layout.items():
        per_file = []
        for rep in range(n_files):
            n = 4 + rep
            weight = 1.0 + 0.25 * rep
            fscale = sigma_pn[energy] / (n * weight) * (1.0 + 0.01 * rep)
            per_file.append(fscale * n * weight * 40.0 / CM2_PER_GEV_MINUS2)
            write_nuisflat(
                src / f"MONOENSEMBLE_14_Ar40_{energy:.3f}GeV_NEUT580_100k_{rep:04d}_NUISFLAT.root",
                _mono_events(energy, n, weight=weight),
                fscale=fscale,
            )
        expected[energy] = per_file
    out = tmp_path / "h5"
    _run_cli(tmp_path / "src", out, "--target-events-per-shard", "5", "--train-fraction", "0.5", "--val-fraction", "0.25")
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["rate_contract"]["enabled"] and manifest["rate_contract"]["rate_validation"] == "full"
    spec = json.loads((out / "rate_spec.json").read_text())
    (group,) = spec["groups"]
    assert group["event_weight"]["kind"] == "nuisance_fscale_wght"
    assert group["reference"]["energies_GeV"] == [0.5, 1.0, 2.5]
    sigma_all = dict((float(e), v) for e, v in group["nuisance"]["sigma_by_cell_all_files_GeV_minus2"])
    for energy, values in expected.items():
        assert sigma_all[energy] == pytest.approx(np.mean(values), rel=1e-12)
    (norm,) = spec["normalization"]
    assert norm["integral_target"] == pytest.approx(sum(np.mean(v) for v in expected.values()), rel=1e-12)
    hashes = set()
    for split in ("train", "val", "test"):
        shards = sorted((out / split).glob("*.h5"))
        if not shards:
            continue
        for shard in shards:
            with h5py.File(shard, "r") as handle:
                diag = validate_rate_contract(handle, split, scan_rows=True)
                assert diag["target_group_mismatch_count"] == 0
                assert diag["nuisance_fscale_wght_mismatch_groups"] == []
                hashes.add(handle["rate"].attrs["rate_contract_hash"])
        rows = rate_closure_rows(shards, split)
        # Event-level splits: every file and every grid energy reaches every split.
        assert sorted(float(row["cell"]) for row in rows) == [0.5, 1.0, 2.5]
        for row in rows:
            assert row["files_in_split"] == layout[float(row["cell"])]
            assert abs(row["rel_dev_rate_vs_split"]) < 1e-9, row
            assert abs(row["rel_dev_rate_vs_all"]) < 1e-9, row
        with h5py.File(shards[0], "r") as handle:
            assert handle["rate"].attrs["reference_measure"] == "discrete_energy_points_unit_fluence"
            assert json.loads(handle.attrs["contract_extensions"])[-1] == "nuisance_fscale_rate_v1"
            assert handle[split].attrs["nutmeg_split_mode"] == "event"
        dataset = ExposureRateDataset(shards, split=split)
        info = dataset.group_info[0]
        assert info["normalization_has_anchor"]
        assert info["log_integral_target"] == pytest.approx(np.log(norm["integral_target"]))
    assert len(hashes) == 1
    assert spec["split"] == {"mode": "event", "seed": 12345, "train_fraction": 0.5, "val_fraction": 0.25}


def test_experiment_flux_rate_splits_composite_target_per_nucleus(tmp_path):
    from nutmeg.data.nuisflat_rate import CM2_PER_GEV_MINUS2, rate_closure_rows
    from nutmeg.data.rate_contract import validate_rate_contract

    src = tmp_path / "src" / "GENIEv3_G18_10a_00_000"
    src.mkdir(parents=True)
    edges = [0.0, 0.5, 1.0, 2.0, 4.0]
    flux = [2.0, 4.0, 1.0, 0.25]  # density per GeV
    o16 = 1000080160
    events = []
    for i in range(6):
        enu = 0.7 + 0.3 * i
        hydrogen = i % 3 == 0
        events.append(
            _event(
                mode=1,
                enu=enu,
                tgt=2212 if hydrogen else o16,
                tgta=1 if hydrogen else 16,
                tgtz=1 if hydrogen else 8,
                final=[_p(13, 0.5 * enu, pz=0.45 * enu), _p(2212, 1.0, pz=0.1)],
                init=[_p(14, enu, pz=enu)] + ([] if hydrogen else [_p(o16, ground_state_nuclear_mass(16, 8))]),
                vert=[_p(14, enu, pz=enu), _p(13, 0.5 * enu, pz=0.45 * enu), _p(2212, 1.0, pz=0.1)],
            )
        )
    fscale = 1.0e-39
    for rep in range(2):
        write_nuisflat(
            src / f"T2KND_FHC_numu_H2O_GENIEv3_G18_10a_00_000_1M_{rep:04d}_NUISFLAT.root",
            events,
            fscale=fscale,
            flux=flux,
            flux_edges=edges,
        )
    out = tmp_path / "h5"
    _run_cli(tmp_path / "src", out, "--train-fraction", "0.5", "--val-fraction", "0.25")
    spec = json.loads((out / "rate_spec.json").read_text())
    groups = {g["target_pdg_or_code"]: g for g in spec["groups"]}
    assert set(groups) == {2212, o16}
    phi_tot = float(np.sum(np.asarray(flux) * np.diff(edges)))
    norm = {row["group_id"]: row for row in spec["normalization"]}
    sigma = {}
    for code, n_rows, n_t in ((o16, 4, 1), (2212, 2, 2)):
        g = groups[code]
        assert g["event_weight"]["params"]["per_target_factor"] == pytest.approx(18.0 / n_t)
        assert g["reference"]["bin_volumes_GeV"] == np.diff(edges).tolist()
        sigma[code] = fscale * n_rows * 18.0 / n_t / CM2_PER_GEV_MINUS2
        assert norm[g["group_id"]]["integral_target"] == pytest.approx(phi_tot * sigma[code], rel=1e-12)
    # Per nucleon of H2O: (1 x sigma_O + 2 x sigma_H) / 18 = fScaleFactor x sum(Weight).
    per_nucleon = (sigma[o16] + 2.0 * sigma[2212]) / 18.0 * CM2_PER_GEV_MINUS2
    assert per_nucleon == pytest.approx(fscale * 6, rel=1e-12)
    train = sorted((out / "train").glob("*.h5"))
    with h5py.File(train[0], "r") as handle:
        validate_rate_contract(handle, "train", scan_rows=True)
        assert handle["rate/reference"][f"{groups[o16]['name']}_reference"]["rate_ref_bin_volume"][:].tolist() == np.diff(edges).tolist()
    with h5py.File(train[0], "r") as handle:
        assert handle["rate"].attrs["reference_measure"] == "flux_histogram_with_bin_widths"
    for split in ("train", "val", "test"):
        shards = sorted((out / split).glob("*.h5"))
        rows = rate_closure_rows(shards, split)
        assert {row["group_id"] for row in rows} == {0, 1}
        for row in rows:
            assert abs(row["rel_dev_rate_vs_split"]) < 1e-9, row
            # (sigma_O + 2 sigma_H) / 18 from /rate = fScaleFactor x sum(Weight), per split.
            assert abs(row["rel_dev_per_nucleon"]) < 1e-9, row


def test_gibuu_weighted_event_split_closure(tmp_path):
    from nutmeg.data.nuisflat_rate import rate_closure_rows
    from nutmeg.data.rate_contract import validate_rate_contract

    src = tmp_path / "src" / "GiBUU"
    src.mkdir(parents=True)
    rng = np.random.default_rng(7)
    for energy, n_files in {0.6: 2, 1.4: 3}.items():
        for rep in range(n_files):
            events = []
            for ev in _mono_events(energy, 40):
                weight = float(rng.lognormal(-1.0, 1.5))
                events.append(dict(ev, tgt=0, Weight=weight, InputWeight=weight))
            write_nuisflat(src / f"MONOENSEMBLE_14_Ar40_{energy:.3f}GeV_GiBUU_100k_{rep:04d}_NUISFLAT.root", events, fscale=3.0e-42)
    out = tmp_path / "h5"
    _run_cli(tmp_path / "src", out)
    for split in ("train", "val", "test", "audit"):
        shards = sorted((out / split).glob("*.h5"))
        assert shards
        for shard in shards:
            with h5py.File(shard, "r") as handle:
                validate_rate_contract(handle, split, scan_rows=True)
                table = handle["source_files"]
                assert (table["sum_weight_this_split"][:] < table["sum_weight_kept"][:]).all()
        rows = rate_closure_rows(shards, split)
        assert len(rows) == 2
        for row in rows:
            assert row["group"].endswith("_CConly")
            assert abs(row["rel_dev_rate_vs_all"]) < 1e-9, row


def test_event_split_is_deterministic_piece_independent_and_complete(tmp_path):
    src = tmp_path / "src" / "NEUT580"
    src.mkdir(parents=True)
    for rep in range(3):
        write_nuisflat(
            src / f"MONOENSEMBLE_14_Ar40_1.000GeV_NEUT580_100k_{rep:04d}_NUISFLAT.root", _mono_events(1.0, 40), fscale=1e-43
        )
    outs = {}
    for name, piece in (("whole", "0"), ("pieces", "7")):
        outs[name] = tmp_path / name
        _run_cli(tmp_path / "src", outs[name], "--nuisflat-piece-entries", piece, "--target-events-per-shard", "80")
    layout = {}
    for name, out in outs.items():
        manifest = json.loads((out / "manifest.json").read_text())
        assert manifest["split_mode"] == "event"
        rows = {}
        for split in ("train", "val", "test", "audit"):
            for shard in sorted((out / split).glob("*.h5")):
                with h5py.File(shard, "r") as handle:
                    g = handle[split]
                    table = handle["source_files"]
                    names = [v.decode() if isinstance(v, bytes) else str(v) for v in table["basename"][:]]
                    idx = g["metadata/source_file_index"][:]
                    for file_idx, basename in enumerate(names):
                        rows.setdefault(split, {}).setdefault(basename, []).extend(g["metadata/iev"][:][idx == file_idx].tolist())
                        # Full-file record plus this split's share.
                        assert table["n_rows_kept"][file_idx] == 40
                        assert table["n_rows_this_split"][file_idx] == int((idx == file_idx).sum())
        layout[name] = rows
    assert layout["whole"] == layout["pieces"]
    rows = layout["whole"]
    assert rows["audit"] == rows["test"]
    for basename in rows["train"]:
        entries = sorted(rows["train"][basename] + rows["val"][basename] + rows["test"][basename])
        assert entries == list(range(40))
        assert len(rows["train"][basename]) == 36 and len(rows["val"][basename]) == 2
    # Two tasks (80-row target); resume skips every shard of a complete task.
    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "preprocess_gst_shards.py"),
            "--input-format",
            "nuisflat",
            "--input-dir",
            str(tmp_path / "src"),
            "--output-dir",
            str(outs["whole"]),
            "--prefix",
            "tiny",
            "--max-final-particles",
            "8",
            "--target-events-per-shard",
            "80",
            "--nuisflat-piece-entries",
            "0",
            "--resume",
            "--skip-artifacts",
            "--quiet",
        ],
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
        check=True,
    )
    assert result.returncode == 0
    manifest = json.loads((outs["whole"] / "manifest.json").read_text())
    assert manifest["written_shards"] and all(item["skipped"] for item in manifest["written_shards"])
    assert {item["index"] for item in manifest["written_shards"]} == {0, 1}


def test_gibuu_rate_group_declares_cc_only(tmp_path):
    from nutmeg.data.nuisflat_rate import build_nuisflat_rate_spec, scan_nuisflat_rate_files

    paths = []
    for rep in range(2):
        paths.append(
            write_nuisflat(
                tmp_path / f"MONOENSEMBLE_14_Ar40_1.000GeV_GiBUU_100k_{rep:04d}_NUISFLAT.root",
                [dict(ev, tgt=0) for ev in _mono_events(1.0, 3, weight=0.3 + rep)],
                fscale=2.0e-42,
            )
        )
    scans = scan_nuisflat_rate_files(paths, NuisflatOptions())
    spec = build_nuisflat_rate_spec(scans, {"train": paths})
    (group,) = spec["groups"]
    assert group["nuisance"]["process_coverage"] == "CC_only"
    assert group["exposure_domain"]["process_coverage"] == "CC_only"
    assert group["name"].endswith("_CConly")
    assert "coverage=CC_only" in spec["normalization"][0]["source"]




