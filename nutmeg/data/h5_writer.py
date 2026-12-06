"""Utilities for converting generated event tables into NUTMEG v2 HDF5 shards."""
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import h5py
import numpy as np
import torch

from nutmeg.data.continuation import (
    CHARGED_LEPTON_BY_NEUTRINO,
    CHARGED_LEPTON_PDGS,
    NEUTRINO_PDGS,
    PROCESS_METADATA_KEYS,
)
from nutmeg.data.continuation import (
    CURRENT_METADATA_KEYS as _CURRENT_PROCESS_METADATA_KEYS,
)
from nutmeg.data.h5_contract import (
    CONTRACT_CREATED_AT_ATTR,
    CONTRACT_HASH_ATTR,
    CONTRACT_JSON_ATTR,
    CONTRACT_NAME_ATTR,
    CONTRACT_VERSION_ATTR,
    CONTRACT_WRITER_ATTR,
    canonical_contract_json,
    contract_hash,
    load_contract_spec,
)
from nutmeg.evaluation.observables import p4_from_pdg_p3_numpy


def _tensor_to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def tensor_table_to_h5_arrays(
    table: Mapping[str, Any],
    *,
    initial_pdg: np.ndarray,
    initial_p4: np.ndarray,
    initial_mask: np.ndarray,
    metadata: Mapping[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    final_pdg = _tensor_value(table, "final_pdg", dtype=np.int64)
    final_mask = _tensor_value(table, "final_mask", dtype=np.bool_)
    if "final_p4" in table:
        final_p4 = _tensor_value(table, "final_p4", dtype=np.float32)
    else:
        final_p4 = p4_from_pdg_p3_numpy(
            final_pdg, _tensor_value(table, "final_p3", dtype=np.float64)
        ).astype(np.float32)
    n = int(final_pdg.shape[0])
    out = {
        "initial_pdg": np.asarray(initial_pdg, dtype=np.int64),
        "initial_p4": np.asarray(initial_p4, dtype=np.float32),
        "initial_mask": np.asarray(initial_mask, dtype=np.bool_),
        "final_pdg": final_pdg,
        "final_p3": np.asarray(final_p4[..., 1:4], dtype=np.float32),
        "final_p4": final_p4,
        "final_mask": final_mask,
        "remnant_present": _tensor_value(
            table, "remnant_present", dtype=np.bool_, default=np.zeros(n, dtype=np.bool_)
        ),
        "remnant_A": _tensor_value(
            table, "remnant_A", dtype=np.int64, default=np.zeros(n, dtype=np.int64)
        ),
        "remnant_Z": _tensor_value(
            table, "remnant_Z", dtype=np.int64, default=np.zeros(n, dtype=np.int64)
        ),
        "remnant_N": _tensor_value(
            table, "remnant_N", dtype=np.int64, default=np.zeros(n, dtype=np.int64)
        ),
        "remnant_ground_mass": _tensor_value(
            table, "remnant_ground_mass", dtype=np.float32, default=np.zeros(n, dtype=np.float32)
        ),
        "remnant_p3": _tensor_value(
            table, "remnant_p3", dtype=np.float32, default=np.zeros((n, 3), dtype=np.float32)
        ),
        "remnant_p4": _tensor_value(
            table, "remnant_p4", dtype=np.float32, default=np.zeros((n, 4), dtype=np.float32)
        ),
        "remnant_excitation": _tensor_value(
            table, "remnant_excitation", dtype=np.float32, default=np.zeros(n, dtype=np.float32)
        ),
        "remnant_valid_AZ": _tensor_value(
            table, "remnant_valid_AZ", dtype=np.bool_, default=np.ones(n, dtype=np.bool_)
        ),
        "remnant_valid_closure": _tensor_value(
            table, "remnant_valid_closure", dtype=np.bool_, default=np.ones(n, dtype=np.bool_)
        ),
        "remnant_mass_approximated": _tensor_value(
            table, "remnant_mass_approximated", dtype=np.bool_, default=np.zeros(n, dtype=np.bool_)
        ),
        "p4_residual": _tensor_value(
            table, "p4_residual", dtype=np.float32, default=np.zeros((n, 4), dtype=np.float32)
        ),
    }
    for key in ("final_distinguished_mask", "accepted"):
        if key in table:
            out[key] = _tensor_value(table, key)
    for key, value in (metadata or {}).items():
        out[f"metadata_{key}"] = np.asarray(value)
    return out


def event_records_to_h5_arrays(
    events: Sequence[Mapping[str, Any]],
    *,
    initial_pdg: np.ndarray,
    initial_p4: np.ndarray,
    initial_mask: np.ndarray,
    metadata: Mapping[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    n = len(events)
    max_particles = max((len(event.get("ordinary", [])) for event in events), default=0)
    final_pdg = np.zeros((n, max_particles), dtype=np.int64)
    final_p4 = np.zeros((n, max_particles, 4), dtype=np.float32)
    final_mask = np.zeros((n, max_particles), dtype=np.bool_)
    remnant_present = np.zeros(n, dtype=np.bool_)
    remnant_A = np.zeros(n, dtype=np.int64)
    remnant_Z = np.zeros(n, dtype=np.int64)
    remnant_N = np.zeros(n, dtype=np.int64)
    remnant_ground_mass = np.zeros(n, dtype=np.float32)
    remnant_p3 = np.zeros((n, 3), dtype=np.float32)
    remnant_p4 = np.zeros((n, 4), dtype=np.float32)
    remnant_excitation = np.zeros(n, dtype=np.float32)
    p4_residual = np.zeros((n, 4), dtype=np.float32)
    remnant_valid_AZ = np.ones(n, dtype=np.bool_)
    remnant_valid_closure = np.ones(n, dtype=np.bool_)
    remnant_mass_approximated = np.zeros(n, dtype=np.bool_)

    for i, event in enumerate(events):
        for j, particle in enumerate(event.get("ordinary", [])[:max_particles]):
            final_pdg[i, j] = int(particle.get("pdg", 0))
            if "p4" in particle:
                final_p4[i, j] = np.asarray(particle["p4"], dtype=np.float32)
            else:
                p3 = np.asarray(particle.get("p3", [0.0, 0.0, 0.0]), dtype=np.float32)
                final_p4[i, j] = p4_from_pdg_p3_numpy(
                    np.asarray([final_pdg[i, j]]), p3.reshape(1, 3)
                )[0]
            final_mask[i, j] = True
        remnant = event.get("remnant", {})
        remnant_present[i] = bool(remnant.get("present", False))
        remnant_valid_AZ[i] = bool(remnant.get("valid_remnant_AZ", True))
        remnant_valid_closure[i] = bool(remnant.get("valid_remnant_closure", True))
        remnant_mass_approximated[i] = bool(remnant.get("mass_approximated", False))
        if remnant_present[i]:
            remnant_A[i] = int(remnant.get("A", 0))
            remnant_Z[i] = int(remnant.get("Z", 0))
            remnant_N[i] = int(remnant.get("N", max(remnant_A[i] - remnant_Z[i], 0)))
            remnant_ground_mass[i] = float(remnant.get("ground_mass", 0.0))
            remnant_p3[i] = np.asarray(remnant.get("p3", [0.0, 0.0, 0.0]), dtype=np.float32)
            remnant_p4[i] = np.asarray(
                remnant.get("p4", [0.0, *remnant_p3[i].tolist()]), dtype=np.float32
            )
            remnant_excitation[i] = float(remnant.get("excitation", 0.0))
        if "p4_residual" in remnant:
            p4_residual[i] = np.asarray(
                remnant.get("p4_residual", [0.0, 0.0, 0.0, 0.0]), dtype=np.float32
            )

    out = {
        "initial_pdg": np.asarray(initial_pdg, dtype=np.int64),
        "initial_p4": np.asarray(initial_p4, dtype=np.float32),
        "initial_mask": np.asarray(initial_mask, dtype=np.bool_),
        "final_pdg": final_pdg,
        "final_p3": np.asarray(final_p4[..., 1:4], dtype=np.float32),
        "final_p4": final_p4,
        "final_mask": final_mask,
        "remnant_present": remnant_present,
        "remnant_A": remnant_A,
        "remnant_Z": remnant_Z,
        "remnant_N": remnant_N,
        "remnant_ground_mass": remnant_ground_mass,
        "remnant_p3": remnant_p3,
        "remnant_p4": remnant_p4,
        "remnant_excitation": remnant_excitation,
        "remnant_valid_AZ": remnant_valid_AZ,
        "remnant_valid_closure": remnant_valid_closure,
        "remnant_mass_approximated": remnant_mass_approximated,
        "p4_residual": p4_residual,
    }
    for key, value in (metadata or {}).items():
        out[f"metadata_{key}"] = np.asarray(value)
    return out


def _filter_invalid_generated_continuation_rows(
    arrays: Mapping[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Drop generated rows whose sampled continuation target is unusable."""

    n = int(np.asarray(arrays["initial_pdg"]).shape[0])
    if "generated_continuation_target_valid" not in arrays:
        return dict(arrays), {
            "input_events": n,
            "output_events": n,
            "dropped_events": 0,
            "invalid_events": 0,
            "ambiguous_events": 0,
        }
    valid = np.asarray(arrays["generated_continuation_target_valid"], dtype=np.bool_).reshape(n)
    ambiguous = np.asarray(
        arrays.get("generated_continuation_target_ambiguous", np.zeros(n, dtype=np.bool_)),
        dtype=np.bool_,
    ).reshape(n)
    keep = valid & ~ambiguous
    dropped = int(n - int(keep.sum()))
    if dropped == 0:
        return dict(arrays), {
            "input_events": n,
            "output_events": n,
            "dropped_events": 0,
            "invalid_events": int((~valid).sum()),
            "ambiguous_events": int(ambiguous.sum()),
        }
    if not np.any(keep):
        raise ValueError(
            "generated sampled-continuation contract rejected every generated row; "
            f"invalid_events={int((~valid).sum())}, ambiguous_events={int(ambiguous.sum())}"
        )
    filtered: dict[str, np.ndarray] = {}
    for key, value in arrays.items():
        arr = np.asarray(value)
        if arr.shape[:1] == (n,):
            filtered[key] = arr[keep]
        else:
            filtered[key] = arr
    return filtered, {
        "input_events": n,
        "output_events": int(keep.sum()),
        "dropped_events": dropped,
        "invalid_events": int((~valid).sum()),
        "ambiguous_events": int(ambiguous.sum()),
    }


def write_generated_h5_shard(
    output_h5: str | Path,
    arrays: Mapping[str, np.ndarray],
    *,
    split: str = "train",
    overwrite: bool = False,
    compression: str | None = "lzf",
    source_info: Mapping[str, Any] | None = None,
    preserve_invalid_generated_continuation_rows: bool = False,
) -> dict[str, Any]:
    output = Path(output_h5)
    if output.exists():
        if not overwrite:
            raise FileExistsError(f"output H5 already exists: {output}")
        output.unlink()
    output.parent.mkdir(parents=True, exist_ok=True)
    if "final_p3" not in arrays and "final_p4" in arrays:
        arrays = {
            **dict(arrays),
            "final_p3": np.asarray(arrays["final_p4"])[..., 1:4].astype(np.float32, copy=False),
        }
    n = int(np.asarray(arrays["initial_pdg"]).shape[0])
    if (
        "diagnostics_sampled_distinguished_pdg" in arrays
        and "generated_continuation_target_pdg" not in arrays
    ):
        source_metadata = {
            key: np.asarray(arrays[f"metadata_{key}"])
            for key in PROCESS_METADATA_KEYS
            if f"metadata_{key}" in arrays
            and np.asarray(arrays[f"metadata_{key}"]).shape[:1] == (n,)
        }
        metadata, generated_continuation = _generated_sampled_continuation_contract(
            initial_pdg=np.asarray(arrays["initial_pdg"]),
            initial_p4=np.asarray(arrays["initial_p4"]),
            initial_mask=np.asarray(arrays["initial_mask"]),
            diagnostics={
                key: np.asarray(value)
                for key, value in arrays.items()
                if key.startswith("diagnostics_")
            },
            source_metadata=source_metadata,
        )
        arrays = {
            **dict(arrays),
            **{f"metadata_{key}": value for key, value in metadata.items()},
            **generated_continuation,
        }
    if preserve_invalid_generated_continuation_rows:
        arrays = dict(arrays)
        valid = np.asarray(
            arrays.get("generated_continuation_target_valid", np.ones(n, dtype=np.bool_)),
            dtype=np.bool_,
        ).reshape(n)
        ambiguous = np.asarray(
            arrays.get("generated_continuation_target_ambiguous", np.zeros(n, dtype=np.bool_)),
            dtype=np.bool_,
        ).reshape(n)
        generated_filter = {
            "input_events": n,
            "output_events": n,
            "dropped_events": 0,
            "invalid_events": int((~valid).sum()),
            "ambiguous_events": int(ambiguous.sum()),
        }
    else:
        arrays, generated_filter = _filter_invalid_generated_continuation_rows(arrays)
    n = int(np.asarray(arrays["initial_pdg"]).shape[0])
    has_generated_continuation = "generated_continuation_target_pdg" in arrays
    max_final = (
        int(np.asarray(arrays["final_pdg"]).shape[1])
        if np.asarray(arrays["final_pdg"]).ndim >= 2
        else 0
    )
    with h5py.File(output, "w") as handle:
        _stamp_gst_event_shard(handle)
        group = handle.create_group(split)
        group.attrs["nutmeg_shard_complete"] = True
        group.attrs["nutmeg_shard_events"] = n
        group.attrs["nutmeg_generated_sample"] = True
        group.attrs["nutmeg_generated_max_final_slots"] = max_final
        if source_info is not None:
            semantics = source_info.get("remnant_excitation_semantics")
            if semantics is not None:
                handle.attrs["population_remnant_excitation_semantics"] = str(semantics)
                group.attrs["population_remnant_excitation_semantics"] = str(semantics)
        if has_generated_continuation:
            group.attrs["nutmeg_generated_continuation_policy"] = (
                "generated_sampled_continuation_v1"
            )
            group.attrs["nutmeg_generated_continuation_row_policy"] = (
                "preserve_diagnostic"
                if preserve_invalid_generated_continuation_rows
                else "filter_invalid"
            )
            group.attrs["nutmeg_generated_continuation_input_events"] = int(
                generated_filter["input_events"]
            )
            group.attrs["nutmeg_generated_continuation_dropped_events"] = int(
                generated_filter["dropped_events"]
            )
            group.attrs["nutmeg_generated_continuation_invalid_events"] = int(
                generated_filter["invalid_events"]
            )
            group.attrs["nutmeg_generated_continuation_ambiguous_events"] = int(
                generated_filter["ambiguous_events"]
            )
        for key in (
            "initial_pdg",
            "initial_p4",
            "initial_mask",
            "final_pdg",
            "final_p3",
            "final_p4",
            "final_mask",
            "remnant_present",
            "remnant_A",
            "remnant_Z",
            "remnant_N",
            "remnant_ground_mass",
            "remnant_p3",
            "remnant_p4",
            "remnant_excitation",
            "remnant_valid_AZ",
            "remnant_valid_closure",
            "remnant_mass_approximated",
            "p4_residual",
            "final_distinguished_mask",
            "generated_continuation_target_pdg",
            "generated_continuation_target_valid",
            "generated_continuation_target_ambiguous",
        ):
            if key in arrays:
                dataset = _write_dataset(
                    group, key, np.asarray(arrays[key]), compression=compression
                )
                if key.startswith("generated_continuation_target_"):
                    dataset.attrs["policy"] = "generated_sampled_continuation_v1"
                    dataset.attrs["source"] = "diagnostics/sampled_distinguished_pdg"
        metadata = group.create_group("metadata")
        sampled_energy_source_row_rate = _sampled_energy_source_row_rate_context(source_info)
        weights = np.asarray(
            arrays.get("sample_weight", np.ones(n, dtype=np.float64)), dtype=np.float64
        ).reshape(n)
        _write_dataset(metadata, "wght", weights, compression=compression)
        xsec = np.asarray(
            arrays.get("metadata_XSec", np.full(n, np.nan, dtype=np.float64)), dtype=np.float64
        ).reshape(n)
        xsec_dataset = _write_dataset(metadata, "XSec", xsec, compression=compression)
        if sampled_energy_source_row_rate:
            xsec_dataset.attrs["generated_source_row_field"] = True
            xsec_dataset.attrs["sampled_projectile_energy_rate_valid"] = False
            xsec_dataset.attrs["interpretation"] = (
                "copied source-row XSec; diagnostic only for sampled projectile-energy generated rows"
            )
        for key, value in arrays.items():
            if key.startswith("metadata_"):
                name = key.removeprefix("metadata_")
                if name in {"wght", "XSec"}:
                    continue
                arr = np.asarray(value)
                if arr.shape[:1] == (n,):
                    dataset = _write_dataset(metadata, name, arr, compression=compression)
                    if (
                        name in _CURRENT_PROCESS_METADATA_KEYS
                        and "generated_continuation_target_pdg" in arrays
                    ):
                        dataset.attrs["generated_sampled_continuation_policy"] = (
                            "generated_sampled_continuation_v1"
                        )
                        dataset.attrs["source_row_metadata_role"] = "provenance_only"
                        dataset.attrs["interpretation"] = (
                            "inferred generated-event current-process flag from sampled distinguished continuation"
                        )
        source_rate = {
            key.removeprefix("source_rate_"): np.asarray(value)
            for key, value in arrays.items()
            if key.startswith("source_rate_") and np.asarray(value).shape[:1] == (n,)
        }
        if source_rate:
            rate_group = group.create_group("rate")
            rate_group.attrs["rate_event_weight_kind"] = "generated_source_row"
            rate_group.attrs["rate_event_weight_source"] = "source_split_rate"
            if sampled_energy_source_row_rate:
                rate_group.attrs["generated_source_row_field"] = True
                rate_group.attrs["sampled_projectile_energy_rate_valid"] = False
                rate_group.attrs["interpretation"] = (
                    "copied source-row rate fields; diagnostic only for sampled "
                    "projectile-energy generated rows"
                )
            for key, value in sorted(source_rate.items()):
                _write_dataset(rate_group, key, value, compression=compression)
        diagnostics = group.create_group("diagnostics")
        final_mask = np.asarray(arrays["final_mask"], dtype=np.bool_)
        _write_dataset(
            diagnostics,
            "n_final_kept",
            final_mask.sum(axis=1).astype(np.int64),
            compression=compression,
        )
        if "accepted" in arrays:
            _write_dataset(
                diagnostics,
                "accepted",
                np.asarray(arrays["accepted"], dtype=np.bool_),
                compression=compression,
            )
        for key, value in arrays.items():
            if not key.startswith("diagnostics_"):
                continue
            name = key.removeprefix("diagnostics_")
            if name in diagnostics:
                continue
            arr = np.asarray(value)
            if arr.shape[:1] == (n,):
                _write_dataset(diagnostics, name, arr, compression=compression)
        if "source_event_index" in arrays:
            _write_dataset(
                group,
                "source_event_index",
                np.asarray(arrays["source_event_index"], dtype=np.int64),
                compression=compression,
            )
    provenance_path = None
    if source_info:
        provenance_path = output.with_suffix(output.suffix + ".provenance.json")
        provenance_path.write_text(
            json.dumps(_json_plain(source_info), indent=2, sort_keys=True), encoding="utf-8"
        )
    return {
        "output_h5": str(output),
        "split": split,
        "events": n,
        "events_before_generated_continuation_filter": int(generated_filter["input_events"]),
        "generated_continuation_dropped_events": int(generated_filter["dropped_events"]),
        "generated_continuation_invalid_events": int(generated_filter["invalid_events"]),
        "generated_continuation_ambiguous_events": int(generated_filter["ambiguous_events"]),
        "max_final_slots": max_final,
        "provenance_json": str(provenance_path) if provenance_path is not None else None,
    }


def _tensor_value(
    table: Mapping[str, Any],
    key: str,
    *,
    dtype: Any | None = None,
    default: np.ndarray | None = None,
) -> np.ndarray:
    if key not in table:
        if default is None:
            raise KeyError(key)
        value = np.asarray(default)
    else:
        value = _tensor_to_numpy(table[key])
    return np.asarray(value, dtype=dtype) if dtype is not None else np.asarray(value)


def _stamp_gst_event_shard(handle: h5py.File) -> None:
    spec = load_contract_spec("gst_event_shard", "1.0.0")
    handle.attrs[CONTRACT_NAME_ATTR] = "gst_event_shard"
    handle.attrs[CONTRACT_VERSION_ATTR] = "1.0.0"
    handle.attrs[CONTRACT_HASH_ATTR] = contract_hash(spec)
    handle.attrs[CONTRACT_JSON_ATTR] = canonical_contract_json(spec)
    handle.attrs[CONTRACT_WRITER_ATTR] = "nutmeg.data.h5_writer"
    handle.attrs[CONTRACT_CREATED_AT_ATTR] = datetime.now(UTC).isoformat()


def _write_dataset(
    group: h5py.Group, name: str, values: np.ndarray, *, compression: str | None
) -> h5py.Dataset:
    arr = np.asarray(values)
    kwargs: dict[str, Any] = {}
    if compression and arr.ndim > 0 and arr.size > 0:
        kwargs["compression"] = compression
        if arr.dtype.kind in {"b", "i", "u", "f"}:
            kwargs["shuffle"] = True
    return group.create_dataset(name, data=arr, **kwargs)


def _json_plain(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(key): _json_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_plain(item) for item in value]
    return value


def _projectile_pdg_from_initial_arrays(
    initial_pdg: np.ndarray,
    initial_p4: np.ndarray,
    initial_mask: np.ndarray,
) -> np.ndarray:
    pdg = np.asarray(initial_pdg, dtype=np.int64)
    p4 = np.asarray(initial_p4, dtype=np.float64)
    mask = np.asarray(initial_mask, dtype=bool)
    beam_pdgs = tuple(sorted(set(NEUTRINO_PDGS) | set(CHARGED_LEPTON_PDGS)))
    beam_mask = np.isin(pdg, beam_pdgs) & mask
    masked_energy = np.where(beam_mask, p4[..., 0], -np.inf)
    idx = np.argmax(masked_energy, axis=1)
    missing = ~np.isfinite(masked_energy[np.arange(pdg.shape[0]), idx])
    if np.any(missing):
        fallback = np.where(mask, p4[..., 0], -np.inf)
        idx[missing] = np.argmax(fallback[missing], axis=1)
    return pdg[np.arange(pdg.shape[0]), idx]


def _generated_sampled_continuation_contract(
    *,
    initial_pdg: np.ndarray,
    initial_p4: np.ndarray,
    initial_mask: np.ndarray,
    diagnostics: Mapping[str, np.ndarray],
    source_metadata: Mapping[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    sampled_pdg = diagnostics.get("diagnostics_sampled_distinguished_pdg")
    if sampled_pdg is None:
        return dict(source_metadata), {}
    n = int(np.asarray(initial_pdg).shape[0])
    target_pdg = np.asarray(sampled_pdg, dtype=np.int64).reshape(n)
    sampled_mask = np.asarray(
        diagnostics.get("diagnostics_sampled_distinguished_mask", target_pdg != 0),
        dtype=bool,
    ).reshape(n)
    projectile = _projectile_pdg_from_initial_arrays(initial_pdg, initial_p4, initial_mask)

    cc = np.zeros(n, dtype=np.bool_)
    nc = np.zeros(n, dtype=np.bool_)
    em = np.zeros(n, dtype=np.bool_)
    neutrino = np.isin(projectile, tuple(NEUTRINO_PDGS))
    charged_lepton = np.isin(projectile, tuple(CHARGED_LEPTON_PDGS))
    for beam_pdg, charged_pdg in CHARGED_LEPTON_BY_NEUTRINO.items():
        rows = sampled_mask & neutrino & (projectile == int(beam_pdg))
        cc[rows] = target_pdg[rows] == int(charged_pdg)
        nc[rows] = target_pdg[rows] == int(beam_pdg)
    em = sampled_mask & charged_lepton & (target_pdg == projectile)
    resolved = cc | nc | em | ~sampled_mask
    ambiguous = ~resolved

    metadata = dict(source_metadata)
    metadata.update({"em": em, "cc": cc, "nc": nc})
    extras: dict[str, np.ndarray] = {
        "generated_continuation_target_pdg": np.where(sampled_mask, target_pdg, 0).astype(np.int64),
        "generated_continuation_target_valid": resolved.astype(np.bool_),
        "generated_continuation_target_ambiguous": ambiguous.astype(np.bool_),
    }
    for key in _CURRENT_PROCESS_METADATA_KEYS:
        if key in source_metadata:
            extras[f"diagnostics_source_metadata_{key}"] = np.asarray(
                source_metadata[key], dtype=np.bool_
            ).reshape(n)
    return metadata, extras


def _sampled_energy_source_row_rate_context(source_info: Mapping[str, Any] | None) -> bool:
    if not source_info:
        return False
    if bool(source_info.get("force_projectile_energy_from_initial", False)):
        return False
    lepton_conditioning = str(source_info.get("lepton_conditioning", "sampled") or "sampled")
    return lepton_conditioning.strip().lower() not in {"oracle", "oracle-class"}
