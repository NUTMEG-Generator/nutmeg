"""Event-intensity ``/rate`` contract for NUISANCE NUISFLAT banks.

The bank's absolute normalisation comes from NUISANCE, not from GENIE XML
splines: for every source file ``f``

    sigma_f [cm^2 per nucleon of the target formula unit] = fScaleFactor_f * sum_{kept rows} Weight

(NUISANCE integrates its FLUX/EVT histograms with bin widths; FLUX is a density
per GeV).  The project's rate contract (``event_intensity_v1``, see
:mod:`nutmeg.data.rate_contract`) uses the GENIE spline convention:
cross-sections in GeV^-2 per target nucleus (per target electron for the
atomic-electron target code 11), so

    sigma_t [GeV^-2 per target t] = sigma_f * (A_formula / n_t) * (event fraction of target t) / 0.3893793721e-27

where ``A_formula`` is the number of nucleons and ``n_t`` the number of targets
``t`` in one formula unit of the file's target (Ar40: 40/1; H2O: 18/1 for O16
and 18/2 for hydrogen).  Per row this is the event weight

    rate_event_weight = wght * fScaleFactor_f * (A_formula / n_t) / 0.3893793721e-27
                        * q_c * (W_f / W_{f, split}) / F_{c, split}

for the reference cell ``c`` of the file: a monoenergetic grid point (``q_c`` =
1 projectile per grid point; a discrete delta flux) or the whole experiment
flux (``q_c`` = integral of FlatTree_FLUX).  ``W_f`` is the file's kept weight
sum, ``W_{f, split}`` the weight sum of its rows in the split (both in
``/source_files``), and ``F_{c, split}`` the number of source files of cell
``c`` with rows in the split.  With event-level splits (the default) every file
contributes to every split; with whole-file splits ``W_f / W_{f, split}`` = 1.
Either way the weighted row sum of a split reproduces ``q_c`` times the mean
of its files' sigma at every cell, whatever the number of files per energy and
for unit or generator weights.  The event-weight kind is
``nuisance_fscale_wght``; everything else is the existing contract.
"""

from __future__ import annotations

import math
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from nutmeg.physics.constants import CM2_PER_GEV_MINUS2

NUISANCE_RATE_EVENT_WEIGHT_KIND = "nuisance_fscale_wght"
NUISANCE_RATE_SPEC_VERSION = "nuisflat_rate_v1"
GEV_MINUS2_PER_CM2 = 1.0 / CM2_PER_GEV_MINUS2
SIGMA_UNIT = "GeV^-2 per target nucleus (per target electron for target code 11); GENIE spline convention"
MONO_CELL_RTOL = 1.0e-9
FLUX_CELL_KEY = "flux"
REFERENCE_MEASURE_MONO = "discrete_energy_points_unit_fluence"
REFERENCE_MEASURE_FLUX = "flux_histogram_with_bin_widths"
RATE_CONTRACT_EXTENSION = "nuisance_fscale_rate_v1"
SPLIT_WEIGHT_RTOL = 1.0e-9

# Targets per formula unit for every target token of the IoP sample set.
FORMULA_COMPOSITION: dict[str, dict[int, int]] = {
    "Ar40": {1000180400: 1},
    "O16": {1000080160: 1},
    "C12": {1000060120: 1},
    "H1": {2212: 1},
    "proton": {2212: 1},
    "neutron": {2112: 1},
    "CH": {1000060120: 1, 2212: 1},
    "CH2": {1000060120: 1, 2212: 2},
    "C8H8": {1000060120: 8, 2212: 8},
    "H2O": {1000080160: 1, 2212: 2},
    "Fe56": {1000260560: 1},
    "Pb208": {1000822080: 1},
}
ELECTRON_TARGET_CODE = 11
CC_ONLY_GENERATORS = frozenset({"GiBUU"})
SCAN_BRANCHES = ("Enu_true", "PDGLep", "Weight", "fScaleFactor", "PDGnu", "tgta", "tgtz", "tgt", "Mode")


def _target_A_Z(code: int) -> tuple[int, int]:
    if code == 2212:
        return 1, 1
    if code == 2112:
        return 1, 0
    if code == ELECTRON_TARGET_CODE:
        return 0, 0
    return (code // 10) % 1000, (code // 10000) % 1000


def formula_unit(token: str) -> dict[str, Any]:
    """Nucleons and per-target multiplicities of one formula unit."""

    if token not in FORMULA_COMPOSITION:
        raise ValueError(f"no formula composition for NUISFLAT target token {token!r}")
    composition = dict(FORMULA_COMPOSITION[token])
    nucleons = sum(count * _target_A_Z(code)[0] for code, count in composition.items())
    electrons = sum(count * _target_A_Z(code)[1] for code, count in composition.items())
    if electrons:
        composition[ELECTRON_TARGET_CODE] = electrons
    return {"token": token, "nucleons": int(nucleons), "multiplicity": composition}


def scan_nuisflat_rate_file(path: str | Path, options: Any, split: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Per-file inputs of the rate contract (scalar branches and FLUX only).

    With ``split = {"mode": "event", "seed", "train_fraction", "val_fraction"}``
    the scan also returns the kept rows and weight sums of every split (the
    converter's labels), which size the split writers and the spec's
    per-split file counts.
    """

    import uproot

    from .nuisflat import NUISFLAT_FLUX_HIST, parse_nuisflat_filename, resolve_target, row_keep_mask

    path = Path(path)
    info = parse_nuisflat_filename(path, config_override=getattr(options, "config_override", None))
    with uproot.open(path) as handle:
        if "FlatTree_VARS" not in handle:
            # e.g. a 635-byte empty ROOT file published on the NUISANCE portal.
            return {
                "path": str(path),
                "basename": path.name,
                **{key: info[key] for key in ("kind", "config", "generator", "target_token", "nu_pdg_file", "energy_nominal_GeV", "flux")},
                "unreadable": "no FlatTree_VARS tree",
                "n_rows_kept": 0,
                "split_rows": {name: 0 for name in ("train", "val", "test", "audit")},
                "split_sum_w": {},
            }
        tree = handle["FlatTree_VARS"]
        arrays = tree.arrays(list(SCAN_BRANCHES), library="np")
        flux_values, flux_edges = (
            handle[NUISFLAT_FLUX_HIST].to_numpy() if NUISFLAT_FLUX_HIST in handle else (np.zeros(0), np.zeros(0))
        )
    keep, _ = row_keep_mask(arrays["Enu_true"], arrays["PDGLep"], options)
    _, _, target_pdg, _ = resolve_target(arrays["tgta"], arrays["tgtz"], np.asarray(arrays["tgt"], dtype=np.int64))
    weight = np.asarray(arrays["Weight"], dtype=np.float64)[keep]
    projectile = np.asarray(arrays["PDGnu"], dtype=np.int64)[keep]
    target = np.asarray(target_pdg, dtype=np.int64)[keep]
    mode = np.abs(np.asarray(arrays["Mode"], dtype=np.int64))[keep]
    scale = np.unique(np.asarray(arrays["fScaleFactor"], dtype=np.float64))
    if scale.size != 1:
        raise ValueError(f"{path.name}: fScaleFactor is not constant ({scale.size} values)")
    pairs: dict[str, dict[str, float]] = {}
    for proj, tgt in sorted({(int(p), int(t)) for p, t in zip(projectile.tolist(), target.tolist(), strict=True)}):
        rows = (projectile == proj) & (target == tgt)
        pairs[f"{proj}:{tgt}"] = {"rows": int(rows.sum()), "sum_w": float(weight[rows].sum())}
    enu = np.asarray(arrays["Enu_true"], dtype=np.float64)[keep]
    split_rows: dict[str, int] = {}
    split_sum_w: dict[str, float] = {}
    if split is not None and str(split.get("mode")) == "event":
        from .nuisflat import SPLIT_NAMES, event_split_labels

        labels = event_split_labels(
            int(keep.shape[0]),
            path.name,
            seed=int(split["seed"]),
            train_fraction=float(split["train_fraction"]),
            val_fraction=float(split["val_fraction"]),
        )[keep]
        for code, name in enumerate(SPLIT_NAMES):
            split_rows[name] = int((labels == code).sum())
            split_sum_w[name] = float(weight[labels == code].sum())
        split_rows["audit"] = split_rows["test"]
        split_sum_w["audit"] = split_sum_w["test"]
    return {
        "path": str(path),
        "basename": path.name,
        **{key: info[key] for key in ("kind", "config", "generator", "target_token", "nu_pdg_file", "energy_nominal_GeV", "flux")},
        "fScaleFactor": float(scale[0]),
        "n_rows_kept": int(keep.sum()),
        "sum_w_kept": float(weight.sum()),
        "pairs": pairs,
        "n_cc_rows": int((mode <= 30).sum()),
        "n_nc_rows": int((mode > 30).sum()),
        "enu_kept_min_GeV": float(enu.min()) if enu.size else float("nan"),
        "enu_kept_max_GeV": float(enu.max()) if enu.size else float("nan"),
        "flux_edges": np.asarray(flux_edges, dtype=np.float64).tolist(),
        "flux_values": np.asarray(flux_values, dtype=np.float64).tolist(),
        "split_rows": split_rows,
        "split_sum_w": split_sum_w,
    }


def _scan_task(args: tuple[str, Any, Any]) -> dict[str, Any]:
    return scan_nuisflat_rate_file(*args)


def event_split_files(scans: Sequence[Mapping[str, Any]]) -> dict[str, list[str]]:
    """Files with rows in each split under event-level splitting."""

    out: dict[str, list[str]] = {}
    for scan in scans:
        for split, rows in scan.get("split_rows", {}).items():
            if int(rows) > 0:
                out.setdefault(split, []).append(str(scan["path"]))
    return out


def scan_nuisflat_rate_files(
    paths: Sequence[str | Path], options: Any, *, workers: int = 1, split: Mapping[str, Any] | None = None
) -> list[dict[str, Any]]:
    tasks = [(str(path), options, dict(split) if split is not None else None) for path in paths]
    if int(workers) <= 1 or len(tasks) <= 1:
        return [_scan_task(task) for task in tasks]
    with ProcessPoolExecutor(max_workers=int(workers)) as executor:
        return list(executor.map(_scan_task, tasks, chunksize=1))


def _cell_key(scan: Mapping[str, Any]) -> Any:
    return float(scan["energy_nominal_GeV"]) if scan["kind"] == "monoenergetic" else FLUX_CELL_KEY


def build_nuisflat_rate_spec(
    scans: Sequence[Mapping[str, Any]],
    split_files: Mapping[str, Sequence[str | Path]],
    *,
    description: str | None = None,
    split: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Rate-campaign payload for one bank (one config, kind, target, flux).

    ``split_files`` lists the source files of every split (whole-file splits);
    the payload is identical for every shard of the bank, so all shards share
    one ``rate_contract_hash``.
    """

    from .gst import _target_mass

    split_block = dict(split) if split is not None else {"mode": "file"}
    if not scans:
        raise ValueError("NUISFLAT rate spec needs at least one scanned file")
    by_path = {str(Path(scan["path"])): scan for scan in scans}
    for field in ("kind", "config", "generator", "target_token"):
        values = sorted({str(scan[field]) for scan in scans})
        if len(values) != 1:
            raise ValueError(f"NUISFLAT rate bank mixes {field} values {values}; convert one bank per invocation")
    kind = str(scans[0]["kind"])
    config = str(scans[0]["config"])
    generator = str(scans[0]["generator"])
    token = str(scans[0]["target_token"])
    mono = kind == "monoenergetic"
    formula = formula_unit(token)
    if not mono:
        fluxes = {str(scan["flux"]) for scan in scans}
        if len(fluxes) != 1:
            raise ValueError(f"NUISFLAT rate bank mixes fluxes {sorted(fluxes)}")
        edges0, values0 = np.asarray(scans[0]["flux_edges"]), np.asarray(scans[0]["flux_values"])
        for scan in scans[1:]:
            if not (np.array_equal(np.asarray(scan["flux_edges"]), edges0) and np.array_equal(np.asarray(scan["flux_values"]), values0)):
                raise ValueError(f"{scan['basename']}: FlatTree_FLUX differs from the bank's first file")
        if edges0.size < 2:
            raise ValueError("experiment NUISFLAT bank lacks a FlatTree_FLUX histogram")

    # Cells and per-split file counts (whole-file splits; a file may appear in
    # several splits only through the audit duplicate of test).
    cell_of_file = {path: _cell_key(scan) for path, scan in by_path.items()}
    cells = sorted(set(cell_of_file.values()), key=lambda key: (isinstance(key, str), key))
    split_counts: dict[Any, dict[str, int]] = {cell: {} for cell in cells}
    for split, files in sorted(split_files.items()):
        for path in {str(Path(p)) for p in files}:
            if path not in cell_of_file:
                raise ValueError(f"split {split!r} lists {path} which was not scanned")
            counts = split_counts[cell_of_file[path]]
            counts[split] = counts.get(split, 0) + 1
    if mono:
        fluence = {cell: 1.0 for cell in cells}
        energies = np.asarray(cells, dtype=np.float64)
        widths = None
        ref_weights = np.ones_like(energies)
        domain = [float(energies.min()), float(energies.max())]
        for scan in scans:
            nominal = float(scan["energy_nominal_GeV"])
            for key in ("enu_kept_min_GeV", "enu_kept_max_GeV"):
                if scan["n_rows_kept"] and not math.isclose(float(scan[key]), nominal, rel_tol=1.0e-5, abs_tol=1.0e-6):
                    raise ValueError(f"{scan['basename']}: kept Enu {scan[key]} differs from nominal {nominal} GeV")
        flux_block = {"kind": "discrete_delta_grid", "params": {"fluence_per_point": 1.0, "points_GeV": energies.tolist()}}
    else:
        all_widths = np.diff(edges0)
        all_weights = values0 * all_widths
        # NUISANCE normalises by the whole FlatTree_FLUX integral, but generators
        # may stop below the histogram's top edge (IoP GENIE: 50 GeV of a 0-70 GeV
        # DUNE flux), i.e. sigma_eff = 0 there.  The reference keeps the bins up
        # to the bank's highest kept energy; the cell fluence stays the full flux
        # integral, so sum(rows) = integral_target = int_gen(flux x sigma).
        e_gen_max = max(float(scan["enu_kept_max_GeV"]) for scan in scans if scan["n_rows_kept"])
        in_range = edges0[:-1] < e_gen_max
        widths = all_widths[in_range]
        energies = (0.5 * (edges0[:-1] + edges0[1:]))[in_range]
        ref_weights = all_weights[in_range]
        fluence = {FLUX_CELL_KEY: float(all_weights.sum())}
        domain = [float(edges0[0]), float(edges0[1:][in_range][-1])]
        flux_block = {
            "kind": "histogram",
            "params": {
                "source": "FlatTree_FLUX (density per GeV; NUISANCE integrates with bin widths)",
                "flux_name": str(scans[0]["flux"]),
                "integral_with_widths": float(all_weights.sum()),
                "integral_reference_bins": float(ref_weights.sum()),
                "histogram_range_GeV": [float(edges0[0]), float(edges0[-1])],
                "generation_energy_max_GeV": e_gen_max,
                "reference_bins": int(in_range.sum()),
                "histogram_bins": int(in_range.size),
            },
        }

    pair_keys = sorted({key for scan in scans for key, value in scan["pairs"].items() if value["rows"] > 0},
                       key=lambda key: tuple(int(x) for x in key.split(":")))
    n_cc = sum(int(scan["n_cc_rows"]) for scan in scans)
    n_nc = sum(int(scan["n_nc_rows"]) for scan in scans)
    coverage = "CC+NC" if n_cc and n_nc else ("CC_only" if n_cc else "NC_only")
    if generator in CC_ONLY_GENERATORS and coverage != "CC_only":
        raise ValueError(f"{generator} bank expected CC-only but has {n_nc} NC rows")
    groups: list[dict[str, Any]] = []
    normalization: list[dict[str, Any]] = []
    unique_files = sorted(by_path)
    for group_id, key in enumerate(pair_keys):
        proj, tgt = (int(x) for x in key.split(":"))
        n_t = int(formula["multiplicity"].get(tgt, 0))
        if n_t <= 0:
            raise ValueError(f"target {tgt} is not part of formula unit {token!r}")
        factor = float(formula["nucleons"]) / float(n_t)
        sigma_by_cell: dict[Any, float] = {}
        rel_err_by_cell: dict[Any, float] = {}
        for cell in cells:
            values = []
            for path in unique_files:
                if cell_of_file[path] != cell:
                    continue
                scan = by_path[path]
                pair = scan["pairs"].get(key, {"sum_w": 0.0})
                values.append(float(scan["fScaleFactor"]) * float(pair["sum_w"]) * factor * GEV_MINUS2_PER_CM2)
            arr = np.asarray(values, dtype=np.float64)
            sigma_by_cell[cell] = float(arr.mean())
            rel_err_by_cell[cell] = (
                float(arr.std(ddof=1) / math.sqrt(arr.size) / arr.mean()) if arr.size > 1 and arr.mean() > 0 else float("nan")
            )
        integral = float(sum(fluence[cell] * sigma_by_cell[cell] for cell in cells))
        name = f"{config}_{kind}_{proj}_{token}_tgt{tgt}" + ("_CConly" if coverage == "CC_only" else "")
        A_t, Z_t = _target_A_Z(tgt)
        target_mass = float(_target_mass(A_t, Z_t, tgt)[0])
        e0 = float(energies[0])
        cell_rows = [
            {
                "key": cell,
                "fluence": float(fluence[cell]),
                "files_by_split": dict(sorted(split_counts[cell].items())),
            }
            for cell in cells
        ]
        reference: dict[str, Any] = {
            "name": f"{name}_reference",
            "energies_GeV": energies.tolist(),
            "weights": ref_weights.tolist(),
            "measure": REFERENCE_MEASURE_MONO if mono else REFERENCE_MEASURE_FLUX,
        }
        if widths is not None:
            reference["bin_volumes_GeV"] = widths.tolist()
        group = {
            "group_id": group_id,
            "name": name,
            "norm_group_id": group_id,
            "projectile_pdg": proj,
            "target_pdg_or_code": tgt,
            "support": {"conditions": []},
            "exposure_domain": {"bounds": {"projectile_energy_GeV": domain}, "process_coverage": coverage},
            "flux": flux_block,
            "proposal": {
                "kind": "nuisance_generator_files",
                "params": {"bank_kind": kind, "files_total": len(unique_files), "cells": len(cells)},
            },
            "event_weight": {
                "kind": NUISANCE_RATE_EVENT_WEIGHT_KIND,
                "source": "metadata/wght",
                "params": {
                    "fscale_source": "source_files/fScaleFactor",
                    "file_index_source": "metadata/source_file_index",
                    "cell_source": "source_files/energy_nominal_GeV" if mono else FLUX_CELL_KEY,
                    "per_target_factor": factor,
                    "unit_scale_cm2_to_GeV_minus2": GEV_MINUS2_PER_CM2,
                    "cells": cell_rows,
                },
            },
            "reference": reference,
            "initial_state": {
                "initial_pdg": [proj, tgt],
                "initial_p4": [[e0, 0.0, 0.0, e0], [target_mass, 0.0, 0.0, 0.0]],
                "initial_mask": [True, True],
            },
            "absolute_calibrated": True,
            "absolute_normalization_mode": "integral_anchor",
            "nuisance": {
                "generator": generator,
                "config": config,
                "bank_kind": kind,
                "target_token": token,
                "formula_nucleons": int(formula["nucleons"]),
                "targets_per_formula_unit": n_t,
                "process_coverage": coverage,
                "process_coverage_note": (
                    "CC only: do not compare with CC+NC totals" if coverage == "CC_only" else "all processes the generator simulates"
                ),
                "sigma_unit": SIGMA_UNIT,
                "sigma_by_cell_all_files_GeV_minus2": [[cell, sigma_by_cell[cell]] for cell in cells],
                "sigma_rel_stat_error_by_cell": [[cell, rel_err_by_cell[cell]] for cell in cells],
                "normalization_reference": "NUISANCE fScaleFactor x sum(Weight) per source file (not GENIE XML splines)",
            },
        }
        groups.append(group)
        rel_errs = [rel_err_by_cell[cell] for cell in cells if math.isfinite(rel_err_by_cell[cell])]
        normalization.append(
            {
                "group_id": group_id,
                "norm_group_id": group_id,
                "mode": "integral_anchor",
                "integral_target": integral,
                "log_integral_target": float(math.log(max(integral, 1.0e-300))),
                "uncertainty_log": float(max(rel_errs)) if rel_errs else float("nan"),
                "weight": 1.0,
                "exposure": float(ref_weights.sum()),
                "observed_weight_sum": float("nan"),
                "absolute_calibrated": True,
                "source": (
                    f"nuisance_fscalefactor:sigma_f=fScaleFactor*sum(Weight);files={len(unique_files)};cells={len(cells)};"
                    f"unit=GeV^-2_per_target;factor=A_formula/n_t={factor:.8g};coverage={coverage};"
                    f"flux={flux_block['kind']}"
                ),
            }
        )
    return {
        "description": description or f"NUISANCE {generator} {config} {kind} {token} event-intensity contract",
        "nuisance_rate_spec_version": NUISANCE_RATE_SPEC_VERSION,
        "sigma_unit": SIGMA_UNIT,
        "reference_measure": REFERENCE_MEASURE_MONO if mono else REFERENCE_MEASURE_FLUX,
        "split": split_block,
        "groups": groups,
        "normalization": normalization,
    }


def _split_name(split_group: Any) -> str:
    return str(split_group.name).strip("/").split("/")[-1]


def nuisance_event_weights(split_group: Any, group: Mapping[str, Any], rows: np.ndarray) -> np.ndarray:
    """``rate_event_weight`` of the rows of one group (kind ``nuisance_fscale_wght``)."""

    params = dict((group.get("event_weight") or {}).get("params", {}))
    split = _split_name(split_group)
    meta = split_group["metadata"]
    for key in ("wght", "source_file_index"):
        if key not in meta:
            raise ValueError(f"{split_group.name}/metadata/{key} is required by {NUISANCE_RATE_EVENT_WEIGHT_KIND}")
    handle = split_group.file
    if "source_files" not in handle:
        raise ValueError(f"{NUISANCE_RATE_EVENT_WEIGHT_KIND} requires the root /source_files table")
    table = handle["source_files"]
    fscale = np.asarray(table["fScaleFactor"][:], dtype=np.float64)
    cells = list(params.get("cells", []))
    if not cells:
        raise ValueError(f"{NUISANCE_RATE_EVENT_WEIGHT_KIND} group {group.get('group_id')} declares no cells")
    if str(params.get("cell_source")) == FLUX_CELL_KEY:
        file_cell = np.zeros(fscale.shape[0], dtype=np.int64)
        if len(cells) != 1:
            raise ValueError("experiment-flux NUISFLAT groups must declare exactly one cell")
    else:
        energy = np.asarray(table["energy_nominal_GeV"][:], dtype=np.float64)
        keys = np.asarray([float(cell["key"]) for cell in cells], dtype=np.float64)
        match = np.isclose(energy[:, None], keys[None, :], rtol=MONO_CELL_RTOL, atol=0.0)
        if not bool(match.any(axis=1).all()):
            missing = sorted(set(energy[~match.any(axis=1)].tolist()))
            raise ValueError(f"source files at energies {missing} GeV have no reference cell")
        file_cell = np.argmax(match, axis=1)
    fluence = np.asarray([float(cell["fluence"]) for cell in cells], dtype=np.float64)
    files_in_split = np.asarray([int(cell["files_by_split"].get(split, 0)) for cell in cells], dtype=np.float64)
    used = np.unique(file_cell)
    if bool((files_in_split[used] <= 0).any()):
        raise ValueError(f"split {split!r} has source files in cells the spec counts as empty for that split")
    wght = np.asarray(meta["wght"][:], dtype=np.float64)
    index = np.asarray(meta["source_file_index"][:], dtype=np.int64)
    # W_f / W_{f, split}: the split's rows of a file stand for the whole file.
    weight_file = np.asarray(table["sum_weight_kept"][:], dtype=np.float64)
    if "sum_weight_this_split" in table:
        weight_split = np.asarray(table["sum_weight_this_split"][:], dtype=np.float64)
        observed = np.bincount(index[index >= 0], weights=wght[index >= 0], minlength=weight_split.shape[0])
        if not np.allclose(observed[: weight_split.shape[0]], weight_split, rtol=SPLIT_WEIGHT_RTOL, atol=0.0):
            raise ValueError("/source_files/sum_weight_this_split disagrees with the split's metadata/wght rows")
    else:
        weight_split = weight_file
    ratio = np.divide(weight_file, weight_split, out=np.zeros_like(weight_file), where=weight_split > 0.0)
    per_file = (
        fscale
        * float(params["per_target_factor"])
        * float(params["unit_scale_cm2_to_GeV_minus2"])
        * fluence[file_cell]
        * ratio
        / np.where(files_in_split[file_cell] > 0, files_in_split[file_cell], np.nan)
    )
    selected = np.asarray(rows, dtype=np.bool_)
    if bool(((index[selected] < 0) | (index[selected] >= per_file.shape[0])).any()):
        raise ValueError("rows point outside /source_files")
    out = wght[selected] * per_file[index[selected]]
    if out.size and (not np.isfinite(out).all() or (out < 0.0).any()):
        raise ValueError(f"{NUISANCE_RATE_EVENT_WEIGHT_KIND} produced non-finite or negative weights")
    return out


def rate_closure_rows(
    shards: Sequence[str | Path],
    split: str,
) -> list[dict[str, Any]]:
    """Per group and cell of one split: sigma from /rate rows vs sigma from fScaleFactor.

    ``sigma_rate`` = sum of ``rate_event_weight`` over the split's rows in the
    cell / cell fluence.  ``sigma_fscale_split`` = mean over the split's files
    of ``fScaleFactor x W_f x (W_{f,t,split} / W_{f,split})`` x unit factor,
    i.e. each file's full-file sigma apportioned to target ``t`` by the split's
    rows (exactly the full-file sigma for single-target banks).
    ``sigma_fscale_all`` = the bank value in the spec (all files, all rows).
    ``per_formula_nucleon_*`` sums ``n_t x sigma_t / A_formula`` over the
    groups of a cell, which must equal fScaleFactor x W_f exactly.
    """

    import json

    import h5py

    from .rate_contract import _decode_attr

    sums: dict[tuple[int, Any], float] = defaultdict(float)
    per_file: dict[tuple[int, Any], list[float]] = defaultdict(list)
    per_nucleon_rate: dict[Any, float] = defaultdict(float)
    per_nucleon_fscale: dict[Any, list[float]] = defaultdict(list)
    groups: dict[int, Mapping[str, Any]] = {}
    fluence_by_cell: dict[Any, float] = {}
    for shard in shards:
        with h5py.File(shard, "r") as handle:
            spec = json.loads(_decode_attr(handle["rate"].attrs["spec_json"]))
            for group in spec["groups"]:
                groups[int(group["group_id"])] = group
            g = handle[split]
            rate = g["rate"]
            gid = np.asarray(rate["rate_group_id"][:], dtype=np.int64)
            weight = np.asarray(rate["rate_event_weight"][:], dtype=np.float64)
            mask = np.asarray(rate["rate_learning_mask"][:], dtype=np.bool_)
            wght = np.asarray(g["metadata/wght"][:], dtype=np.float64)
            index = np.asarray(g["metadata/source_file_index"][:], dtype=np.int64)
            table = handle["source_files"]
            fscale = np.asarray(table["fScaleFactor"][:], dtype=np.float64)
            energy = np.asarray(table["energy_nominal_GeV"][:], dtype=np.float64)
            w_file = np.asarray(table["sum_weight_kept"][:], dtype=np.float64)
            w_split = (
                np.asarray(table["sum_weight_this_split"][:], dtype=np.float64)
                if "sum_weight_this_split" in table
                else w_file
            )
            for file_idx in range(fscale.shape[0]):
                file_rows = index == file_idx
                cell_key = None
                for group_id, group in groups.items():
                    params = group["event_weight"]["params"]
                    mono = str(params["cell_source"]) != FLUX_CELL_KEY
                    cell = next(
                        (
                            c
                            for c in params["cells"]
                            if (not mono) or np.isclose(energy[file_idx], float(c["key"]), rtol=MONO_CELL_RTOL, atol=0.0)
                        ),
                        None,
                    )
                    if cell is None:
                        continue
                    cell_key = cell["key"]
                    fluence_by_cell[cell_key] = float(cell["fluence"])
                    sel = file_rows & (gid == group_id)
                    sums[(group_id, cell_key)] += float(weight[mask & sel].sum())
                    share = float(wght[sel].sum()) / w_split[file_idx] if w_split[file_idx] > 0 else 0.0
                    sigma_t = float(fscale[file_idx] * w_file[file_idx] * share * float(params["per_target_factor"]) * GEV_MINUS2_PER_CM2)
                    per_file[(group_id, cell_key)].append(sigma_t)
                if cell_key is not None:
                    per_nucleon_fscale[cell_key].append(float(fscale[file_idx] * w_file[file_idx]))
    out: list[dict[str, Any]] = []
    for group_id, group in sorted(groups.items()):
        params = group["event_weight"]["params"]
        nucleus = group["nuisance"]
        spec_sigma = {
            (row[0] if isinstance(row[0], str) else float(row[0])): float(row[1])
            for row in nucleus["sigma_by_cell_all_files_GeV_minus2"]
        }
        for cell in params["cells"]:
            key = cell["key"]
            files = per_file.get((group_id, key), [])
            if not files:
                continue
            sigma_rate = sums[(group_id, key)] / float(cell["fluence"])
            sigma_split = float(np.mean(files))
            sigma_all = spec_sigma[key if isinstance(key, str) else float(key)]
            contribution = (
                sigma_rate * CM2_PER_GEV_MINUS2 * float(nucleus["targets_per_formula_unit"]) / float(nucleus["formula_nucleons"])
            )
            per_nucleon_rate[key] += contribution
            out.append(
                {
                    "group_id": group_id,
                    "group": group["name"],
                    "cell": key,
                    "split": split,
                    "files_in_split": len(files),
                    "sigma_rate_GeV_minus2": sigma_rate,
                    "sigma_fscale_split_GeV_minus2": sigma_split,
                    "sigma_fscale_all_files_GeV_minus2": sigma_all,
                    "rel_dev_rate_vs_split": _rel_dev(sigma_rate, sigma_split),
                    "rel_dev_rate_vs_all": _rel_dev(sigma_rate, sigma_all),
                    "contribution_1e38_cm2_per_formula_nucleon": contribution / 1.0e-38,
                }
            )
    for row in out:
        key = row["cell"]
        expected = float(np.mean(per_nucleon_fscale[key])) if per_nucleon_fscale.get(key) else float("nan")
        row["per_formula_nucleon_rate_cm2"] = per_nucleon_rate[key]
        row["per_formula_nucleon_fscale_cm2"] = expected
        row["rel_dev_per_nucleon"] = _rel_dev(per_nucleon_rate[key], expected)
    return out


def _rel_dev(value: float, reference: float) -> float:
    """Relative deviation; 0 when both are 0 (a target with no rows in the split)."""

    if reference:
        return (value - reference) / reference
    return 0.0 if value == 0.0 else float("inf")
