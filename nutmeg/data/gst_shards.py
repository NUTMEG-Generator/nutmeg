#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import h5py
import numpy as np

from nutmeg.data.gst import (
    DEFAULT_CONVERSION_OPTIONS,
    TARGET_RECOIL_POLICY,
    ConversionOptions,
    V2DynamicSignatures,
    _count_rows_for_file,
    _ensure_directory,
    _entry_counts,
    _iter_converted_files,
    _SplitWriter,
    _tree,
    allowed_model_pdgs,
    count_final_pdgs,
    gst_files,
    normalize_h5_compression,
    update_contract_extensions,
)
from nutmeg.data.nuisflat import (
    NUISFLAT_ADAPTER_VERSION,
    NuisflatOptions,
    event_split_labels,
    nuisflat_files,
    nuisflat_natural_key,
)
from nutmeg.data.rate_contract import (
    RateCampaignSpec,
    load_rate_campaign_spec,
    write_rate_contract_to_h5,
)
from nutmeg.data.selection import SELECTION_ATTR, canonical_selection_json
from nutmeg.data.vocab import (
    allowed_final_species_from_dict,
    allowed_final_species_from_pdgs,
    default_species_table,
    particle_registry_v2_species_table,
)
from nutmeg.utils.io import read_json, write_json

_NUMERIC_SUFFIX_RE = re.compile(r"_(\d+)\.gst\.root$")
_BYTE_SIZE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([kmgt]?i?b?|b)?\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class ShardPlan:
    split: str
    index: int
    files: tuple[Path, ...]
    n_events: int
    output: Path


def _natural_gst_key(path: Path) -> tuple[str, int | str]:
    match = _NUMERIC_SUFFIX_RE.search(path.name)
    if match:
        return path.name[: match.start()], int(match.group(1))
    return path.name, path.name


def _split_by_events(
    files: list[Path],
    counts: dict[Path, int],
    train_fraction: float,
    val_fraction: float,
    seed: int,
) -> dict[str, list[Path]]:
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between 0 and 1")
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")
    if train_fraction + val_fraction >= 1.0:
        raise ValueError("train_fraction + val_fraction must be less than 1")

    shuffled = np.array(files, dtype=object)
    np.random.default_rng(seed).shuffle(shuffled)
    total = sum(int(counts[path]) for path in files)
    train_target = int(round(total * train_fraction))
    val_target = int(round(total * val_fraction))
    out: dict[str, list[Path]] = {"train": [], "val": [], "test": []}
    running = {"train": 0, "val": 0}
    split = "train"
    for path in shuffled.tolist():
        n = int(counts[path])
        if split == "train" and running["train"] >= train_target:
            split = "val"
        if split == "val" and running["val"] >= val_target:
            split = "test"
        out[split].append(path)
        if split in running:
            running[split] += n
    return out


def _make_shards(
    split_files: dict[str, list[Path]],
    counts: dict[Path, int],
    output_dir: Path,
    prefix: str,
    target_events_per_shard: int,
) -> list[ShardPlan]:
    plans: list[ShardPlan] = []
    for split in ("train", "val", "test"):
        files = split_files[split]
        bucket: list[Path] = []
        bucket_events = 0
        index = 0
        for path in files:
            bucket.append(path)
            bucket_events += int(counts[path])
            if bucket_events >= target_events_per_shard:
                plans.append(
                    ShardPlan(
                        split=split,
                        index=index,
                        files=tuple(bucket),
                        n_events=bucket_events,
                        output=output_dir / split / f"{prefix}_{split}_{index:04d}.h5",
                    )
                )
                index += 1
                bucket = []
                bucket_events = 0
        if bucket:
            plans.append(
                ShardPlan(
                    split=split,
                    index=index,
                    files=tuple(bucket),
                    n_events=bucket_events,
                    output=output_dir / split / f"{prefix}_{split}_{index:04d}.h5",
                )
            )

    for plan in [p for p in plans if p.split == "test"]:
        plans.append(
            ShardPlan(
                split="audit",
                index=plan.index,
                files=plan.files,
                n_events=plan.n_events,
                output=output_dir / "audit" / f"{prefix}_audit_{plan.index:04d}.h5",
            )
        )
    return plans


def _read_observed_final_pdgs_from_shard(path: Path, split: str) -> list[int]:
    if not path.exists():
        return []
    try:
        with h5py.File(path, "r") as handle:
            if split in handle:
                raw_json = handle[split].attrs.get("observed_final_pdgs_json")
                if raw_json:
                    if isinstance(raw_json, bytes):
                        raw_json = raw_json.decode("utf-8")
                    return [int(x) for x in json.loads(str(raw_json))]
            if "particle_signatures" in handle and "raw_pdg" in handle["particle_signatures"]:
                return [int(x) for x in handle["particle_signatures"]["raw_pdg"][:] if int(x) != 0]
    except Exception:
        return []
    return []


def write_conversion_artifacts(
    artifact_dir: Path,
    species_table: Any,
    allowed_final: Any,
) -> dict[str, str]:
    """Write species_table.json and allowed_final_species.json conversion artifacts."""
    _ensure_directory(artifact_dir)
    species_path = artifact_dir / "species_table.json"
    allowed_path = artifact_dir / "allowed_final_species.json"
    write_json(
        species_path,
        {
            **species_table.contract_dict(),
            "records": species_table.to_records(),
        },
    )
    write_json(allowed_path, allowed_final.to_dict())
    return {
        "species_table": str(species_path),
        "allowed_final_species": str(allowed_path),
    }


def _completed_h5(
    path: Path,
    split: str,
    expected_events: int,
    rate_contract_hash: str | None = None,
    particle_contract_version: str = "1.0.0",
    selection_conditions_json: str | None = None,
    source_format: str = "gst",
) -> bool:
    if not path.exists():
        return False
    try:
        with h5py.File(path, "r") as handle:
            if split not in handle:
                return False
            group = handle[split]
            complete = bool(group.attrs.get("nutmeg_shard_complete", False)) and int(group["initial_pdg"].shape[0]) == int(expected_events)
            if not complete:
                return False
            if str(particle_contract_version).startswith("2"):
                if str(handle.attrs.get("nutmeg_h5_contract_version", "")) != "2.0.0":
                    return False
                if "particle_signatures" not in handle:
                    return False
            if rate_contract_hash is not None:
                if "rate" not in handle:
                    return False
                if str(handle["rate"].attrs.get("rate_contract_hash", "")) != str(rate_contract_hash):
                    return False
            if selection_conditions_json is not None:
                if str(handle.attrs.get(SELECTION_ATTR, "")) != selection_conditions_json:
                    return False
                if str(group.attrs.get(SELECTION_ATTR, "")) != selection_conditions_json:
                    return False
            if str(handle.attrs.get("nutmeg_source_format", "gst")) != str(source_format):
                return False
            return True
    except (KeyError, OSError):
        return False


def _validate_source_files(
    files: tuple[Path, ...],
    expected_total_events: int,
    conversion_options: ConversionOptions | None = None,
) -> None:
    bad: list[str] = []
    counts: dict[Path, int] = {}
    opts = conversion_options or DEFAULT_CONVERSION_OPTIONS
    for path in files:
        try:
            counts[path] = (
                int(_tree(path).num_entries)
                if opts.input_format == "gst"
                else _count_rows_for_file((str(path), opts))
            )
        except Exception as exc:
            first_line = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
            bad.append(f"{path}: {type(exc).__name__}: {first_line}")

    total = sum(counts.values())
    if total != int(expected_total_events):
        mismatched = [
            f"{path}: entries={n}"
            for path, n in counts.items()
            if n != int(expected_total_events) // max(len(files), 1)
        ]
        bad.append(
            f"source event total mismatch: expected={expected_total_events} observed={total}; "
            f"nonstandard_counts={mismatched[:10]}"
        )

    if bad:
        preview = "\n  ".join(bad[:20])
        suffix = "" if len(bad) <= 20 else f"\n  ... {len(bad) - 20} more"
        raise RuntimeError(
            "source GST validation failed before opening an H5 writer "
            f"({len(bad)} issue(s) across {len(files)} file(s)):\n  {preview}{suffix}"
        )


def _metadata_default(meta_key: str, n: int, dtype: np.dtype) -> np.ndarray:
    if meta_key == "source_file":
        return np.asarray([""] * n, dtype=object)
    if dtype.kind == "b":
        return np.zeros(n, dtype=np.bool_)
    if dtype.kind in {"i", "u"}:
        return np.zeros(n, dtype=dtype)
    if dtype.kind == "f":
        return np.zeros(n, dtype=dtype)
    return np.asarray([""] * n, dtype=object)


def _parse_byte_size(value: str | int | None) -> int:
    if value is None:
        return 0
    if isinstance(value, int):
        return max(int(value), 0)
    text = str(value).strip()
    if text.lower() in {"", "0", "none", "off", "false"}:
        return 0
    match = _BYTE_SIZE_RE.match(text)
    if match is None:
        raise argparse.ArgumentTypeError(f"invalid byte size {value!r}; use bytes or suffixes like 256M")
    number = float(match.group(1))
    suffix = (match.group(2) or "").lower()
    multipliers = {
        "": 1,
        "b": 1,
        "k": 1 << 10,
        "kb": 1 << 10,
        "kib": 1 << 10,
        "m": 1 << 20,
        "mb": 1 << 20,
        "mib": 1 << 20,
        "g": 1 << 30,
        "gb": 1 << 30,
        "gib": 1 << 30,
        "t": 1 << 40,
        "tb": 1 << 40,
        "tib": 1 << 40,
    }
    return max(int(number * multipliers[suffix]), 0)


def _converted_chunk_nbytes(chunk: dict[str, Any]) -> int:
    total = 0
    for key, value in chunk.items():
        if key == "metadata_attrs":
            continue
        if key == "metadata":
            total += sum(int(np.asarray(meta_value).nbytes) for meta_value in value.values())
            continue
        total += int(np.asarray(value).nbytes)
    return total


def _concatenate_converted_chunks(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    if not chunks:
        raise ValueError("cannot concatenate an empty converted-chunk batch")
    if len(chunks) == 1:
        return chunks[0]

    row_counts = [int(chunk["initial_pdg"].shape[0]) for chunk in chunks]
    combined: dict[str, Any] = {}
    first = chunks[0]
    for key, value in first.items():
        if key in {"metadata", "metadata_attrs"}:
            continue
        combined[key] = np.concatenate([np.asarray(chunk[key]) for chunk in chunks], axis=0)

    metadata_keys = sorted({meta_key for chunk in chunks for meta_key in chunk.get("metadata", {})})
    metadata: dict[str, np.ndarray] = {}
    for meta_key in metadata_keys:
        present = [np.asarray(chunk["metadata"][meta_key]) for chunk in chunks if meta_key in chunk.get("metadata", {})]
        dtype = np.asarray(present[0]).dtype if present else np.dtype(np.float32)
        parts = [
            np.asarray(chunk["metadata"][meta_key])
            if meta_key in chunk.get("metadata", {})
            else _metadata_default(meta_key, row_count, dtype)
            for chunk, row_count in zip(chunks, row_counts, strict=True)
        ]
        metadata[meta_key] = np.concatenate(parts, axis=0)
    combined["metadata"] = metadata

    attr_keys = sorted({attr_key for chunk in chunks for attr_key in chunk.get("metadata_attrs", {})})
    attrs: dict[str, str] = {}
    for attr_key in attr_keys:
        values = [str(chunk.get("metadata_attrs", {}).get(attr_key, "")) for chunk in chunks]
        nonempty = [value for value in values if value]
        attrs[attr_key] = nonempty[0] if nonempty and all(value == nonempty[0] for value in nonempty) else "mixed"
    combined["metadata_attrs"] = attrs
    return combined


_RETRYABLE_SHARD_ERROR_SNIPPETS = (
    "Can't synchronously write data",
    "Can't synchronously read data",
    "Protocol error",
    "filter returned failure during read",
    "No such file or directory",
    "unable to open file",
    "FileExistsError",
)


def _exception_chain_text(exc: BaseException) -> str:
    parts: list[str] = []
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        parts.append(f"{type(current).__name__}: {current}")
        current = current.__cause__ or current.__context__
    return "\n".join(parts)


def _is_retryable_shard_error(exc: BaseException) -> bool:
    text = _exception_chain_text(exc)
    if isinstance(exc, (FileExistsError, FileNotFoundError)):
        return True
    return any(snippet in text for snippet in _RETRYABLE_SHARD_ERROR_SNIPPETS)


def _cleanup_shard_artifacts(output: Path) -> None:
    output = Path(output)
    candidates = [output]
    candidates.extend(sorted(output.parent.glob(f".{output.name}.partial.*")))
    for candidate in candidates:
        try:
            candidate.unlink(missing_ok=True)
        except FileNotFoundError:
            pass


def _write_shard_once(
    plan: ShardPlan,
    keep_pdgs: set[int],
    max_final_particles: int,
    compression: str | None,
    workers: int,
    progress: bool,
    rate_spec: RateCampaignSpec | None = None,
    allow_missing_generator_weight: bool = False,
    source_validation: str = "convert",
    rate_validation: str = "structural",
    write_batch_files: int = 1,
    write_batch_bytes: int = 0,
    h5_shuffle: bool = True,
    particle_signatures: Any | None = None,
    selection_conditions_json: str | None = None,
    conversion_options: ConversionOptions | None = None,
    group_attrs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    start = time.monotonic()
    opts = conversion_options or DEFAULT_CONVERSION_OPTIONS
    if source_validation == "metadata":
        if opts.input_format == "gst":
            _validate_source_files(plan.files, plan.n_events)
        else:
            _validate_source_files(plan.files, plan.n_events, opts)
    elif source_validation != "convert":
        raise ValueError("source_validation must be 'convert' or 'metadata'")
    tmp_output = plan.output.with_name(f".{plan.output.name}.partial.{os.getpid()}.{time.time_ns()}")
    writer: _SplitWriter | None = None
    trunc_raw = 0
    source_read_convert_s = 0.0
    h5_write_s = 0.0
    h5_write_batches = 0
    rate_contract_s = 0.0
    finalize_publish_s = 0.0
    try:
        writer_kwargs: dict[str, Any] = (
            {"particle_signatures": particle_signatures}
            if particle_signatures is not None
            else {}
        )
        if opts != DEFAULT_CONVERSION_OPTIONS or group_attrs:
            writer_kwargs.update(
                source_format=opts.input_format,
                target_recoil_policy=bool(opts.target_recoil_policy),
                group_attrs=dict(group_attrs or {}),
            )
        writer = _SplitWriter(
            tmp_output,
            plan.split,
            plan.n_events,
            max_final_particles,
            compression,
            h5_shuffle,
            **writer_kwargs,
        )
        write_batch: list[dict[str, Any]] = []
        write_batch_nbytes = 0

        def flush_write_batch() -> float:
            nonlocal h5_write_batches, write_batch, write_batch_nbytes
            if not write_batch:
                return 0.0
            write_start = time.monotonic()
            if hasattr(writer, "write_batch"):
                writer.write_batch(write_batch)
            else:
                combined = _concatenate_converted_chunks(write_batch)
                mask = np.ones(combined["initial_pdg"].shape[0], dtype=np.bool_)
                writer.write(combined, mask)
            h5_write_batches += 1
            write_batch = []
            write_batch_nbytes = 0
            return time.monotonic() - write_start

        max_batch_files = max(int(write_batch_files), 1)
        max_batch_bytes = max(int(write_batch_bytes), 0)
        file_index = 0
        for file_index, (path, chunk, convert_elapsed) in enumerate(
            _iter_converted_files(
                list(plan.files),
                keep_pdgs,
                max_final_particles,
                max(int(workers), 1),
                allow_missing_generator_weight=bool(allow_missing_generator_weight),
                particle_signatures=particle_signatures,
                options=opts,
            ),
            start=1,
        ):
            write_batch.append(chunk)
            write_batch_nbytes += _converted_chunk_nbytes(chunk)
            write_elapsed = 0.0
            if (
                len(write_batch) >= max_batch_files
                or (max_batch_bytes > 0 and write_batch_nbytes >= max_batch_bytes)
                or file_index == len(plan.files)
            ):
                write_elapsed = flush_write_batch()
                h5_write_s += write_elapsed
            source_read_convert_s += float(convert_elapsed)
            trunc_raw += int(chunk["was_truncated"].sum())
            if progress and (file_index == 1 or file_index == len(plan.files) or file_index % 25 == 0):
                print(
                    f"[shard {plan.split}:{plan.index:04d}] "
                    f"piece {file_index} ({len(plan.files)} files) {path.name} "
                    f"events={chunk['initial_pdg'].shape[0]} converted={convert_elapsed:.1f}s "
                    f"wrote={write_elapsed:.1f}s",
                    flush=True,
                )
        # NUISFLAT files may arrive as several entry-range pieces, so the
        # per-file flush above can fire before the last piece; flush the rest.
        h5_write_s += flush_write_batch()
        finalize_start = time.monotonic()
        writer.close()
        with h5py.File(tmp_output, "r+") as handle:
            if rate_spec is not None:
                if rate_validation not in {"structural", "full"}:
                    raise ValueError("rate_validation must be 'structural' or 'full'")
                rate_start = time.monotonic()
                write_rate_contract_to_h5(
                    handle,
                    plan.split,
                    rate_spec,
                    force=True,
                    compression=compression,
                    validate_scan_rows=(rate_validation == "full"),
                )
                rate_contract_s += time.monotonic() - rate_start
            group = handle[plan.split]
            if selection_conditions_json is not None:
                handle.attrs[SELECTION_ATTR] = selection_conditions_json
                group.attrs[SELECTION_ATTR] = selection_conditions_json
            update_contract_extensions(handle)
            group.attrs["nutmeg_split_mode"] = "file"
            group.attrs["nutmeg_shard_complete"] = True
            group.attrs["nutmeg_shard_source_files"] = len(plan.files)
            group.attrs["nutmeg_shard_events"] = int(plan.n_events)
        tmp_output.replace(plan.output)
        finalize_publish_s += time.monotonic() - finalize_start
    except Exception:
        if writer is not None:
            writer.abort()
        raise

    verify_start = time.monotonic()
    with h5py.File(plan.output, "r") as handle:
        group = handle[plan.split]
        if not bool(group.attrs.get("nutmeg_shard_complete", False)):
            raise RuntimeError(f"{plan.output} was published without a completion marker")
    finalize_publish_s += time.monotonic() - verify_start

    return {
        "split": plan.split,
        "index": plan.index,
        "path": str(plan.output),
        "n_files": len(plan.files),
        "n_events": plan.n_events,
        "source_files": [path.name for path in plan.files],
        "truncated_events": trunc_raw,
        "truncated_fraction": float(trunc_raw / max(plan.n_events, 1)),
        "elapsed_s": time.monotonic() - start,
        "source_read_convert_s": source_read_convert_s,
        "h5_write_s": h5_write_s,
        "h5_write_batches": h5_write_batches,
        "rate_contract_s": rate_contract_s,
        "finalize_publish_s": finalize_publish_s,
        "skipped": False,
        "rate_contract_hash": rate_spec.hash if rate_spec is not None else None,
        "selection_conditions_json": selection_conditions_json,
        "input_format": opts.input_format,
        "observed_final_pdgs": sorted(getattr(writer, "observed_final_pdgs", ())),
    }


def _write_shard(
    plan: ShardPlan,
    keep_pdgs: set[int],
    max_final_particles: int,
    compression: str | None,
    workers: int,
    resume: bool,
    progress: bool,
    rate_spec: RateCampaignSpec | None = None,
    transient_retries: int = 0,
    allow_missing_generator_weight: bool = False,
    source_validation: str = "convert",
    rate_validation: str = "structural",
    write_batch_files: int = 1,
    write_batch_bytes: int = 0,
    h5_shuffle: bool = True,
    particle_signatures: Any | None = None,
    particle_contract_version: str = "1.0.0",
    selection_conditions_json: str | None = None,
    conversion_options: ConversionOptions | None = None,
    group_attrs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    opts = conversion_options or DEFAULT_CONVERSION_OPTIONS
    if resume and _completed_h5(
        plan.output,
        plan.split,
        plan.n_events,
        rate_spec.hash if rate_spec is not None else None,
        particle_contract_version,
        selection_conditions_json,
        opts.input_format,
    ):
        return {
            "split": plan.split,
            "index": plan.index,
            "path": str(plan.output),
            "n_files": len(plan.files),
            "n_events": plan.n_events,
            "skipped": True,
            "rate_contract_hash": rate_spec.hash if rate_spec is not None else None,
            "selection_conditions_json": selection_conditions_json,
            "observed_final_pdgs": _read_observed_final_pdgs_from_shard(plan.output, plan.split),
        }

    attempts = max(int(transient_retries), 0) + 1
    for attempt in range(1, attempts + 1):
        try:
            result = _write_shard_once(
                plan,
                keep_pdgs,
                max_final_particles,
                compression,
                workers,
                progress,
                rate_spec,
                bool(allow_missing_generator_weight),
                str(source_validation),
                str(rate_validation),
                int(write_batch_files),
                int(write_batch_bytes),
                bool(h5_shuffle),
                particle_signatures,
                selection_conditions_json,
                opts,
                group_attrs,
            )
            result["transient_attempts"] = attempt
            return result
        except Exception as exc:
            if attempt >= attempts or not _is_retryable_shard_error(exc):
                raise
            _cleanup_shard_artifacts(plan.output)
            delay = min(30.0, 2.0 * attempt)
            print(
                f"[shard {plan.split}:{plan.index:04d}] retryable shard failure on attempt "
                f"{attempt}/{attempts}: {_exception_chain_text(exc).splitlines()[0]}; "
                f"deleted partial/target artifacts and retrying in {delay:.1f}s",
                flush=True,
            )
            time.sleep(delay)

    raise RuntimeError("unreachable shard retry loop exit")


EVENT_SPLITS = ("train", "val", "test", "audit")


@dataclass(frozen=True)
class EventTask:
    """One file group read once and written to its train/val/test/audit shards."""

    index: int
    files: tuple[Path, ...]
    split_events: dict[str, int]
    outputs: dict[str, Path]

    @property
    def n_events(self) -> int:
        return int(sum(self.split_events[split] for split in ("train", "val", "test")))


def build_event_tasks(
    files: Sequence[Path],
    scans_by_path: dict[Path, dict[str, Any]],
    output_dir: Path,
    prefix: str,
    target_events_per_task: int,
    *,
    start_index: int = 0,
) -> list[EventTask]:
    """Greedy whole-file groups of about ``target_events_per_task`` kept rows."""

    tasks: list[EventTask] = []
    bucket: list[Path] = []
    events = 0

    def flush() -> None:
        nonlocal bucket, events
        if not bucket:
            return
        index = start_index + len(tasks)
        split_events = {
            split: int(sum(int(scans_by_path[path]["split_rows"][split]) for path in bucket)) for split in EVENT_SPLITS
        }
        tasks.append(
            EventTask(
                index=index,
                files=tuple(bucket),
                split_events=split_events,
                outputs={split: output_dir / split / f"{prefix}_{split}_{index:04d}.h5" for split in EVENT_SPLITS},
            )
        )
        bucket, events = [], 0

    for path in files:
        if int(scans_by_path[path]["n_rows_kept"]) <= 0:
            continue
        bucket.append(path)
        events += int(scans_by_path[path]["n_rows_kept"])
        if events >= int(target_events_per_task):
            flush()
    flush()
    return tasks


def _event_split_masks(
    chunk: dict[str, Any], split_params: dict[str, Any], cache: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    record = chunk["file_record"]
    key = str(record["path"])
    labels = cache.get(key)
    if labels is None:
        labels = event_split_labels(
            int(record["n_entries_file"]),
            str(record["basename"]),
            seed=int(split_params["seed"]),
            train_fraction=float(split_params["train_fraction"]),
            val_fraction=float(split_params["val_fraction"]),
        )
        cache.clear()
        cache[key] = labels
    row_labels = labels[np.asarray(chunk["metadata"]["iev"], dtype=np.int64)]
    return {"train": row_labels == 0, "val": row_labels == 1, "test": row_labels == 2, "audit": row_labels == 2}


def _write_event_task_once(
    task: EventTask,
    keep_pdgs: set[int],
    max_final_particles: int,
    compression: str | None,
    workers: int,
    progress: bool,
    rate_spec: RateCampaignSpec | None,
    allow_missing_generator_weight: bool,
    rate_validation: str,
    h5_shuffle: bool,
    particle_signatures: Any | None,
    selection_conditions_json: str | None,
    conversion_options: ConversionOptions,
    group_attrs: dict[str, Any] | None,
    split_params: dict[str, Any],
) -> list[dict[str, Any]]:
    start = time.monotonic()
    opts = conversion_options
    splits = [split for split in EVENT_SPLITS if int(task.split_events[split]) > 0]
    tmp = {
        split: task.outputs[split].with_name(f".{task.outputs[split].name}.partial.{os.getpid()}.{time.time_ns()}")
        for split in splits
    }
    writers: dict[str, _SplitWriter] = {}
    read_convert_s = write_s = rate_s = 0.0
    try:
        writer_kwargs: dict[str, Any] = {"particle_signatures": particle_signatures} if particle_signatures is not None else {}
        writer_kwargs.update(
            source_format=opts.input_format,
            target_recoil_policy=opts.target_recoil_policy,
            group_attrs={**dict(group_attrs or {}), "nutmeg_split_mode": "event"},
        )
        for split in splits:
            _ensure_directory(task.outputs[split].parent)
            writers[split] = _SplitWriter(
                tmp[split], split, int(task.split_events[split]), max_final_particles, compression, h5_shuffle, **writer_kwargs
            )
        cache: dict[str, np.ndarray] = {}
        for piece_index, (path, chunk, convert_elapsed) in enumerate(
            _iter_converted_files(
                list(task.files),
                keep_pdgs,
                max_final_particles,
                max(int(workers), 1),
                allow_missing_generator_weight=bool(allow_missing_generator_weight),
                particle_signatures=particle_signatures,
                options=opts,
            ),
            start=1,
        ):
            read_convert_s += float(convert_elapsed)
            write_start = time.monotonic()
            masks = _event_split_masks(chunk, split_params, cache)
            for split, writer in writers.items():
                writer.write(chunk, masks[split])
            write_s += time.monotonic() - write_start
            if progress and (piece_index == 1 or piece_index % 25 == 0):
                print(f"[event task {task.index:04d}] piece {piece_index} {path.name}", flush=True)
        for split, writer in writers.items():
            if int(writer.offset) != int(task.split_events[split]):
                raise RuntimeError(
                    f"event task {task.index}: {split} received {writer.offset} rows, planned {task.split_events[split]}"
                )
            writer.close()
        results = []
        for split in splits:
            with h5py.File(tmp[split], "r+") as handle:
                if rate_spec is not None:
                    rate_start = time.monotonic()
                    write_rate_contract_to_h5(
                        handle,
                        split,
                        rate_spec,
                        force=True,
                        compression=compression,
                        validate_scan_rows=(rate_validation == "full"),
                    )
                    rate_s += time.monotonic() - rate_start
                group = handle[split]
                if selection_conditions_json is not None:
                    handle.attrs[SELECTION_ATTR] = selection_conditions_json
                    group.attrs[SELECTION_ATTR] = selection_conditions_json
                update_contract_extensions(handle)
                group.attrs["nutmeg_shard_complete"] = True
                group.attrs["nutmeg_shard_source_files"] = len(task.files)
                group.attrs["nutmeg_shard_events"] = int(task.split_events[split])
            tmp[split].replace(task.outputs[split])
            results.append(
                {
                    "split": split,
                    "index": task.index,
                    "path": str(task.outputs[split]),
                    "n_files": len(task.files),
                    "n_events": int(task.split_events[split]),
                    "source_files": [path.name for path in task.files],
                    "skipped": False,
                    "rate_contract_hash": rate_spec.hash if rate_spec is not None else None,
                    "input_format": opts.input_format,
                    "observed_final_pdgs": sorted(getattr(writers[split], "observed_final_pdgs", ())),
                }
            )
        elapsed = time.monotonic() - start
        for result in results:
            result.update(
                task_elapsed_s=elapsed,
                task_source_read_convert_s=read_convert_s,
                task_h5_write_s=write_s,
                task_rate_contract_s=rate_s,
            )
        return results
    except Exception:
        for writer in writers.values():
            try:
                writer.abort()
            except Exception:
                pass
        for path in tmp.values():
            Path(path).unlink(missing_ok=True)
        raise


def _write_event_task(
    task: EventTask,
    *,
    resume: bool,
    transient_retries: int,
    rate_spec: RateCampaignSpec | None,
    particle_contract_version: str,
    selection_conditions_json: str | None,
    conversion_options: ConversionOptions,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    splits = [split for split in EVENT_SPLITS if int(task.split_events[split]) > 0]
    if resume and all(
        _completed_h5(
            task.outputs[split],
            split,
            int(task.split_events[split]),
            rate_spec.hash if rate_spec is not None else None,
            particle_contract_version,
            selection_conditions_json,
            conversion_options.input_format,
        )
        for split in splits
    ):
        return [
            {
                "split": split,
                "index": task.index,
                "path": str(task.outputs[split]),
                "n_files": len(task.files),
                "n_events": int(task.split_events[split]),
                "skipped": True,
                "rate_contract_hash": rate_spec.hash if rate_spec is not None else None,
                "observed_final_pdgs": _read_observed_final_pdgs_from_shard(task.outputs[split], split),
            }
            for split in splits
        ]
    attempts = max(int(transient_retries), 0) + 1
    for attempt in range(1, attempts + 1):
        try:
            results = _write_event_task_once(
                task,
                rate_spec=rate_spec,
                selection_conditions_json=selection_conditions_json,
                conversion_options=conversion_options,
                **kwargs,
            )
            for result in results:
                result["transient_attempts"] = attempt
            return results
        except Exception as exc:
            if attempt >= attempts or not _is_retryable_shard_error(exc):
                raise
            for split in splits:
                _cleanup_shard_artifacts(task.outputs[split])
            time.sleep(min(30.0, 2.0 * attempt))
    raise RuntimeError("unreachable event-task retry loop exit")


def _count_events_by_split(plans: Iterable[ShardPlan]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for plan in plans:
        counts[plan.split] += int(plan.n_events)
    return dict(counts)


def _parse_shard_selector(text: str) -> tuple[str, int]:
    split, sep, index = text.partition(":")
    if sep != ":" or split not in {"train", "val", "test", "audit"}:
        raise ValueError("--only-shard must have form train:0, val:0, test:0, or audit:0")
    return split, int(index)


def _keep_pdgs_from_allowed_final_species(path: str | Path) -> set[int]:
    payload = read_json(path)
    if not isinstance(payload, dict):
        raise ValueError(f"allowed-final species file is not a JSON object: {path}")
    allowed = allowed_final_species_from_dict(payload, default_species_table())
    return {int(allowed.species_table.pdg_for_id(species_id)) for species_id in allowed.species_ids}


def build_shard_plan(
    files: list[Path],
    counts: dict[Path, int],
    output_dir: Path,
    prefix: str,
    target_events_per_shard: int,
    train_fraction: float,
    val_fraction: float,
    seed: int,
) -> list[ShardPlan]:
    split_files = _split_by_events(files, counts, train_fraction, val_fraction, seed)
    return _make_shards(split_files, counts, output_dir, prefix, target_events_per_shard)


def _files_from_list(path: str | Path) -> list[Path]:
    files: list[Path] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                candidate = Path(stripped)
                if candidate.name.startswith(".sys.v#."):
                    continue
                files.append(candidate)
    if not files:
        raise ValueError(f"source file list is empty: {path}")
    return files


def _parse_energy_ranges(value: str | None) -> tuple[tuple[float, float], ...]:
    """Parse ``"9:10,12:15"`` into closed [lo, hi] GeV ranges; ``none`` -> ()."""

    if value is None:
        return ()
    text = str(value).strip().lower()
    if text in {"", "none", "off", "false", "0"}:
        return ()
    ranges: list[tuple[float, float]] = []
    for item in text.split(","):
        lo_text, sep, hi_text = item.partition(":")
        if not sep:
            raise ValueError(f"energy range {item!r} must have form LO:HI in GeV")
        lo, hi = float(lo_text), float(hi_text)
        if not (np.isfinite(lo) and np.isfinite(hi)) or hi < lo:
            raise ValueError(f"invalid energy range {item!r}")
        ranges.append((lo, hi))
    return tuple(ranges)


def _energy_default(value: str | None) -> str | None:
    """``auto`` (the CLI default) = no exclusion: keep full energy ranges."""

    return None if value in (None, "auto") else value


def conversion_options_from_args(args: argparse.Namespace) -> ConversionOptions:
    input_format = str(args.input_format)
    nuisflat = input_format == "nuisflat"
    include_pre_fsi = nuisflat if args.include_pre_fsi is None else bool(args.include_pre_fsi)
    recoil = str(args.target_recoil_policy)
    if recoil == "auto":
        # On for the v2 contract (both input formats); off only for deliberate
        # legacy v1 reproduction.
        target_recoil_policy = str(getattr(args, "particle_contract_version", "2.0.0")).startswith("2")
    else:
        target_recoil_policy = recoil == TARGET_RECOIL_POLICY
    if not nuisflat:
        if _parse_energy_ranges(_energy_default(args.exclude_projectile_energy_ranges_GeV)) or args.projectile_energy_ranges_GeV:
            raise ValueError("projectile-energy row filters are only implemented for --input-format nuisflat")
        return ConversionOptions(
            input_format="gst",
            target_recoil_policy=target_recoil_policy,
            include_pre_fsi=include_pre_fsi,
        )
    exclude = _parse_energy_ranges(_energy_default(args.exclude_projectile_energy_ranges_GeV))
    nuis = NuisflatOptions(
        exclude_energy_ranges_GeV=exclude,
        include_energy_ranges_GeV=_parse_energy_ranges(args.projectile_energy_ranges_GeV),
        include_pre_fsi=include_pre_fsi,
        config_override=args.nuisflat_config,
        require_target_match=not bool(args.nuisflat_allow_target_mismatch),
        piece_entries=int(args.nuisflat_piece_entries),
    )
    return ConversionOptions(
        input_format="nuisflat",
        target_recoil_policy=target_recoil_policy,
        include_pre_fsi=include_pre_fsi,
        nuisflat=nuis,
    )


def nuisflat_group_attrs(options: ConversionOptions) -> dict[str, Any]:
    if options.input_format != "nuisflat":
        return {}
    nuis = options.nuisflat_options()
    return {
        "nuisflat_adapter_version": NUISFLAT_ADAPTER_VERSION,
        "projectile_energy_exclusion_GeV_json": json.dumps([list(r) for r in nuis.exclude_energy_ranges_GeV]),
        "projectile_energy_inclusion_GeV_json": json.dumps([list(r) for r in nuis.include_energy_ranges_GeV]),
        "projectile_energy_window_semantics": "rows dropped at conversion; closed [lo, hi] GeV intervals on Enu_true",
        "truth_only_not_for_training_included": bool(options.include_pre_fsi),
        "normalisation_convention": (
            "NUISANCE: sigma [cm^2 per target nucleon] = source_files/fScaleFactor * sum(metadata/wght) "
            "over the written rows of one source file (metadata/source_file_index); rows without a final-state "
            "lepton were dropped and contribute zero"
        ),
    }


def _split_mode(args: argparse.Namespace, options: ConversionOptions) -> str:
    mode = str(getattr(args, "split_mode", "auto"))
    if mode == "auto":
        return "event" if options.input_format == "nuisflat" else "file"
    if mode == "event" and options.input_format != "nuisflat":
        raise ValueError("--split-mode event is implemented for --input-format nuisflat only")
    return mode


def _nuisflat_rate_enabled(args: argparse.Namespace, options: ConversionOptions) -> bool:
    mode = str(getattr(args, "nuisflat_rate", "auto"))
    if options.input_format != "nuisflat":
        if mode == "on":
            raise ValueError("--nuisflat-rate on requires --input-format nuisflat")
        return False
    return mode in {"auto", "on"}


def build_nuisflat_rate_campaign_spec(
    files: Sequence[Path],
    split_files: dict[str, list[Path]],
    options: ConversionOptions,
    output_dir: Path,
    *,
    workers: int = 1,
    description: str | None = None,
    scans: Sequence[dict[str, Any]] | None = None,
    split: dict[str, Any] | None = None,
) -> tuple[RateCampaignSpec, Path]:
    """Bank-wide event-intensity spec from NUISANCE fScaleFactor (written to output_dir/rate_spec.json)."""

    from nutmeg.data.nuisflat_rate import build_nuisflat_rate_spec, scan_nuisflat_rate_files

    if scans is None:
        scans = scan_nuisflat_rate_files(list(dict.fromkeys(files)), options.nuisflat_options(), workers=workers, split=split)
    payload = build_nuisflat_rate_spec(scans, split_files, description=description, split=split)
    _ensure_directory(Path(output_dir))
    spec_path = Path(output_dir) / "rate_spec.json"
    spec_path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    return load_rate_campaign_spec(spec_path), spec_path


def discover_input_files(input_dir: Path, input_format: str, *, recursive: bool) -> list[Path]:
    if input_format == "nuisflat":
        return sorted(nuisflat_files(input_dir, recursive=recursive), key=nuisflat_natural_key)
    if recursive:
        files = sorted(path for path in Path(input_dir).rglob("*.gst.root") if not path.name.startswith(".sys.v#."))
        if not files:
            raise FileNotFoundError(f"no *.gst.root files found under {input_dir}")
        return sorted(files, key=_natural_gst_key)
    return sorted(gst_files(input_dir), key=_natural_gst_key)


def _load_selection_conditions_json(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.lstrip()
    if stripped.startswith(("{", "[")):
        payload = value
    else:
        candidate = Path(value)
        payload = candidate.read_text(encoding="utf-8") if candidate.is_file() else value
    return canonical_selection_json(payload)


def main(
    argv: Sequence[str] | None = None,
    *,
    prog: str | None = None,
    flavor: str | None = None,
) -> None:
    resolved_prog = prog or (Path(sys.argv[0]).name if sys.argv and sys.argv[0] else "nutmeg convert-gst")
    resolved_flavor = (flavor or os.environ.get("NUTMEG_CONVERT_FLAVOR", "")).strip().lower() or None
    if resolved_flavor is None:
        lower_prog = resolved_prog.lower()
        if "nuisflat" in lower_prog:
            resolved_flavor = "nuisflat"
        elif "convert-gst" in lower_prog:
            resolved_flavor = "gst"

    if resolved_flavor == "gst":
        description = "Convert GENIE GST ROOT files (*.gst.root) into schema-compatible NUTMEG v2 HDF5 shards."
        epilog = (
            "Examples:\n"
            f"  {resolved_prog} --input-dir /path/to/gst_root --output-dir /path/to/h5_shards --prefix numu_ar40\n"
            f"  {resolved_prog} --input-dir /path/to/gst_root --output-dir /path/to/h5_shards --workers 8 --dry-run"
        )
    elif resolved_flavor == "nuisflat":
        description = (
            "Convert NUISANCE flat ROOT trees (*_NUISFLAT.root; NuWro, NEUT, GiBUU, GENIE) "
            "into schema-compatible NUTMEG v2 HDF5 shards."
        )
        epilog = (
            "Examples:\n"
            f"  {resolved_prog} --input-dir /path/to/nuisflat_root --output-dir /path/to/h5_shards --prefix nuwro_ar40\n"
            f"  {resolved_prog} --input-dir /path/to/nuisflat_root --output-dir /path/to/h5_shards "
            "--nuisflat-rate on --workers 8"
        )
    else:
        description = "Preprocess GENIE GST or NUISANCE NUISFLAT ROOT files into schema-compatible HDF5 shards."
        epilog = (
            "Examples:\n"
            f"  {resolved_prog} --input-format gst --input-dir /path/to/gst_root --output-dir /path/to/h5_shards\n"
            f"  {resolved_prog} --input-format nuisflat --input-dir /path/to/nuisflat_root --output-dir /path/to/h5_shards"
        )

    parser = argparse.ArgumentParser(
        prog=resolved_prog,
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=epilog,
    )

    g_input = parser.add_argument_group("Input & Format")
    g_input.add_argument("--input-dir", required=True, help="Directory containing *.gst.root or *_NUISFLAT.root files.")
    g_input.add_argument(
        "--input-format",
        choices=("gst", "nuisflat"),
        default="gst",
        help="gst: GENIE gntpc gst trees (default); nuisflat: NUISANCE FlatTree_VARS (any generator).",
    )
    g_input.add_argument(
        "--input-recursive",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Search --input-dir recursively (default: on for nuisflat, off for gst).",
    )
    g_input.add_argument("--nuisflat-config", help="Override the NUISANCE configuration name inferred from paths.")
    g_input.add_argument(
        "--nuisflat-piece-entries",
        type=int,
        default=250_000,
        help="Translate NUISFLAT files in entry ranges of this size to bound worker memory (~10 kB/entry); 0 = whole files.",
    )
    g_input.add_argument(
        "--nuisflat-rate",
        choices=("auto", "on", "off"),
        default="auto",
        help=(
            "Build the event-intensity /rate contract (absolute normalization from NUISANCE fScaleFactor) in the "
            "conversion pass. auto = on for nuisflat unless --rate-campaign-spec is given."
        ),
    )
    g_input.add_argument(
        "--nuisflat-allow-target-mismatch",
        action="store_true",
        help="Do not fail when per-event (A, Z) disagrees with the file-name target token.",
    )
    g_input.add_argument(
        "--exclude-projectile-energy-ranges-GeV",
        default="auto",
        help=(
            "nuisflat only: drop rows whose true neutrino energy lies in these closed ranges, e.g. '9:10'. "
            "Default (auto/none): keep full energy ranges; drop a region only once it is proven pathological."
        ),
    )
    g_input.add_argument(
        "--projectile-energy-ranges-GeV",
        help="nuisflat only: keep only rows inside these closed ranges, e.g. '0:9'.",
    )
    g_input.add_argument(
        "--assume-events-per-file",
        type=int,
        help="Assume every selected GST file has this many events instead of opening every ROOT file to count entries.",
    )
    g_input.add_argument("--max-files", type=int, help="Only use the first N naturally sorted GST files; intended for smoke tests.")

    g_output = parser.add_argument_group("Output & Sharding")
    g_output.add_argument("--output-dir", required=True, help="Directory where split shard folders and manifest are written.")
    g_output.add_argument("--artifact-dir", help="Optional artifact directory for species/vocabulary JSON files.")
    g_output.add_argument(
        "--prefix",
        default="ar40_uniformE_1to7GeV_q2_0_25",
        help="Filename prefix for written HDF5 shards (default: %(default)s).",
    )
    g_output.add_argument(
        "--target-events-per-shard",
        type=int,
        default=1_000_000,
        help="Target event count per output HDF5 shard (default: %(default)s).",
    )
    g_output.add_argument(
        "--split-mode",
        choices=("auto", "event", "file"),
        default="auto",
        help=(
            "auto = event for nuisflat, file for gst. event: every source file is split train/val/test by "
            "event (gst _split_labels with a per-file seed), so every file and grid energy reaches every split; "
            "one task reads a file group once and writes its train/val/test/audit shards. file: whole-file splits."
        ),
    )
    g_output.add_argument("--seed", type=int, default=12345, help="Deterministic PRNG seed for file/event splitting (default: %(default)s).")
    g_output.add_argument("--train-fraction", type=float, default=0.90, help="Fraction of events/files assigned to train split (default: %(default)s).")
    g_output.add_argument("--val-fraction", type=float, default=0.05, help="Fraction of events/files assigned to val split (default: %(default)s).")
    g_output.add_argument("--compression", default="lzf", help="HDF5 compression filter name or 'none' (default: %(default)s).")
    g_output.add_argument(
        "--h5-shuffle",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable the HDF5 shuffle filter for compressed numeric datasets; --no-h5-shuffle keeps compression but skips shuffle.",
    )
    g_output.add_argument("--only-shard", help="Only write one planned shard, e.g. train:4 or val:0.")
    g_output.add_argument("--source-file-list", help="Text file containing the exact GST files for this shard, one path per line.")
    g_output.add_argument("--source-split", choices=("train", "val", "test", "audit"), help="Split name for --source-file-list mode.")
    g_output.add_argument("--source-index", type=int, help="Shard index for --source-file-list mode.")
    g_output.add_argument("--skip-artifacts", action="store_true", help="Do not write shared preprocessing artifact JSON files.")

    g_physics = parser.add_argument_group("Physics & Particle Contract")
    g_physics.add_argument(
        "--max-final-particles",
        type=int,
        default=32,
        help="Maximum final-state particle slot capacity per event (default: %(default)s).",
    )
    g_physics.add_argument(
        "--rare-particle-min-count",
        type=int,
        default=1000,
        help="Minimum corpus occurrence threshold before mapping rare PDGs to OTHER (default: %(default)s).",
    )
    g_physics.add_argument(
        "--map-rare-particles-to-other",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Map rare final-state species below threshold into OTHER (default: %(default)s).",
    )
    g_physics.add_argument(
        "--particle-contract-version",
        choices=("1.0.0", "2.0.0"),
        default="2.0.0",
        help="Particle/H5 schema. New conversions default to stamped, lossless v2.",
    )
    g_physics.add_argument(
        "--target-recoil-policy",
        choices=("auto", "none", TARGET_RECOIL_POLICY),
        default="auto",
        help=(
            "Coherent target-ion recoil policy of the v2 contract. auto = on for both input formats with "
            "--particle-contract-version 2.0.0, off for legacy 1.0.0 reproduction; none = off."
        ),
    )
    g_physics.add_argument(
        "--include-truth-only",
        "--include-pre-fsi",
        dest="include_pre_fsi",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Write generator-internal truth (pre-FSI primary-vertex stack and struck nucleon) under "
            "<split>/truth_only_not_for_training/ (training_use=forbidden). Default: on for nuisflat, off for gst."
        ),
    )
    g_physics.add_argument(
        "--particle-property-overrides",
        help=(
            "JSON mapping from otherwise unresolved signed PDGs to complete OTHER properties, "
            "or overrides for named runtime-mass particles."
        ),
    )
    g_physics.add_argument(
        "--allowed-final-species-path",
        help="Use an existing allowed_final_species.json to choose kept PDGs instead of recounting final-state PDGs.",
    )
    g_physics.add_argument(
        "--rate-campaign-spec",
        help="Explicit JSON/YAML event-intensity rate campaign spec to materialize into each HDF5 shard.",
    )
    g_physics.add_argument(
        "--selection-conditions-json",
        help=(
            "JSON file or inline JSON describing the event selection/support for this bank. "
            "The canonical payload is stamped on both the HDF5 root and split group."
        ),
    )
    g_physics.add_argument(
        "--allow-missing-generator-weight",
        action="store_true",
        help=(
            "Permit legacy/non-GENIE inputs without GST branch 'wght' by writing unity metadata/wght. "
            "Production GENIE conversions should leave this unset."
        ),
    )

    g_exec = parser.add_argument_group("Parallelism & Execution")
    g_exec.add_argument("--workers", type=int, default=4, help="Parallel workers for ROOT reads/conversion; HDF5 writes remain serialized.")
    g_exec.add_argument(
        "--source-validation",
        choices=("convert", "metadata"),
        default="convert",
        help=(
            "convert validates sources while reading them for conversion; metadata restores the older "
            "preflight pass that opens every GST once before writing the partial HDF5 shard."
        ),
    )
    g_exec.add_argument(
        "--rate-validation",
        choices=("structural", "full"),
        default="structural",
        help=(
            "For --rate-campaign-spec, structural validates the generated /rate layout without "
            "rescanning every event row; full recomputes row-level diagnostics immediately."
        ),
    )
    g_exec.add_argument(
        "--write-batch-files",
        type=int,
        default=1,
        help="Concatenate this many converted GST files before each HDF5 dataset write; default preserves one-file-at-a-time writes.",
    )
    g_exec.add_argument(
        "--write-batch-bytes",
        type=_parse_byte_size,
        default=0,
        help=(
            "Flush a converted GST write batch once its approximate NumPy payload reaches this byte budget. "
            "Accepts suffixes like 256M; 0 disables the byte cap."
        ),
    )
    g_exec.add_argument("--dry-run", action="store_true", help="Plan shards and write no HDF5 data.")
    g_exec.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True, help="Skip already-completed shards (default: %(default)s).")
    g_exec.add_argument(
        "--retry-transient-errors",
        type=int,
        default=0,
        help="Retry a shard after transient EOS/HDF5 write/read or directory-race failures.",
    )
    g_exec.add_argument("--quiet", action="store_true", help="Suppress progress log lines.")
    args = parser.parse_args(argv)

    start = time.monotonic()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    _ensure_directory(output_dir)
    compression = normalize_h5_compression(args.compression)
    selection_conditions_json = _load_selection_conditions_json(args.selection_conditions_json)
    conversion_options = conversion_options_from_args(args)
    group_attrs = nuisflat_group_attrs(conversion_options)
    input_recursive = (
        conversion_options.input_format == "nuisflat" if args.input_recursive is None else bool(args.input_recursive)
    )
    if args.source_file_list:
        if args.source_index is None or (args.source_split is None and _split_mode(args, conversion_options) == "file"):
            raise ValueError("--source-file-list requires --source-index (and --source-split in --split-mode file)")
        files = _files_from_list(args.source_file_list)
    else:
        files = discover_input_files(input_dir, conversion_options.input_format, recursive=input_recursive)
        if args.max_files is not None:
            files = files[: max(int(args.max_files), 0)]
    if not files:
        raise FileNotFoundError(f"no input files selected from {input_dir}")

    def log(message: str) -> None:
        if not args.quiet:
            print(f"[sharded preprocess {time.monotonic() - start:8.1f}s] {message}", flush=True)

    log(f"selected {len(files)} {conversion_options.input_format} files under {input_dir}")
    if conversion_options != DEFAULT_CONVERSION_OPTIONS:
        log(f"conversion options {conversion_options}")
    write_batch_files = max(int(args.write_batch_files), 1)
    write_batch_bytes = max(int(args.write_batch_bytes), 0)
    log(
        f"using HDF5 compression={compression or 'none'} source_validation={args.source_validation} "
        f"write_batch_files={write_batch_files} write_batch_bytes={write_batch_bytes}"
    )
    if args.assume_events_per_file is not None:
        if conversion_options.input_format != "gst":
            raise ValueError("--assume-events-per-file is only valid for gst input; nuisflat rows are filtered per file")
        log(f"assuming {int(args.assume_events_per_file)} events per input file")
        counts = {path: int(args.assume_events_per_file) for path in files}
    split_mode = _split_mode(args, conversion_options)
    rate_spec = load_rate_campaign_spec(args.rate_campaign_spec) if args.rate_campaign_spec else None
    split_params: dict[str, Any] | None = None
    scans_by_path: dict[Path, dict[str, Any]] = {}
    if split_mode == "event":
        split_params = {
            "mode": "event",
            "seed": int(args.seed),
            "train_fraction": float(args.train_fraction),
            "val_fraction": float(args.val_fraction),
        }
        spec_split = (rate_spec.payload.get("split") if rate_spec is not None else None) or None
        if spec_split is not None:
            if str(spec_split.get("mode")) != "event":
                raise ValueError(f"rate spec was planned with split mode {spec_split.get('mode')!r}, not 'event'")
            if {k: spec_split[k] for k in split_params} != split_params:
                log(f"using the rate spec's event-split parameters {spec_split} (CLI had {split_params})")
            split_params = {k: spec_split[k] for k in split_params}
    if split_mode == "event" and args.assume_events_per_file is None:
        from nutmeg.data.nuisflat_rate import scan_nuisflat_rate_files

        log("scanning kept rows, weights and event-split sizes per file")
        scans = scan_nuisflat_rate_files(
            files, conversion_options.nuisflat_options(), workers=max(int(args.workers), 1), split=split_params
        )
        scans_by_path = {Path(scan["path"]): scan for scan in scans}
        counts = {path: int(scans_by_path[Path(path)]["n_rows_kept"]) for path in files}
    elif args.assume_events_per_file is None:
        log("counting input entries" + (" (rows kept after nuisflat filters)" if conversion_options.input_format != "gst" else ""))
        counts = _entry_counts(files, conversion_options, num_workers=max(int(args.workers), 1))
    total_events = sum(int(value) for value in counts.values())
    log(f"counted {total_events} total events")
    event_tasks: list[EventTask] = []
    if split_mode == "event":
        if args.only_shard:
            raise ValueError("--only-shard is not available with --split-mode event; use --source-file-list/--source-index")
        if args.source_file_list:
            if args.source_index is None:
                raise ValueError("--source-file-list with --split-mode event requires --source-index")
            if args.source_split not in (None, "event"):
                raise ValueError("--source-split is a file-mode option; event tasks write every split")
            event_tasks = build_event_tasks(
                files, scans_by_path, output_dir, args.prefix, 1 << 62, start_index=int(args.source_index)
            )
        else:
            event_tasks = build_event_tasks(files, scans_by_path, output_dir, args.prefix, int(args.target_events_per_shard))
        plans = [
            ShardPlan(
                split=split,
                index=task.index,
                files=task.files,
                n_events=int(task.split_events[split]),
                output=task.outputs[split],
            )
            for task in event_tasks
            for split in EVENT_SPLITS
            if int(task.split_events[split]) > 0
        ]
    elif args.source_file_list:
        split = str(args.source_split)
        index = int(args.source_index)
        plans = [
            ShardPlan(
                split=split,
                index=index,
                files=tuple(files),
                n_events=total_events,
                output=output_dir / split / f"{args.prefix}_{split}_{index:04d}.h5",
            )
        ]
    else:
        plans = build_shard_plan(
            files,
            counts,
            output_dir,
            args.prefix,
            int(args.target_events_per_shard),
            float(args.train_fraction),
            float(args.val_fraction),
            int(args.seed),
        )
    # Split membership of the full plan (before --only-shard), used by the
    # NUISFLAT /rate contract to count source files per cell and split: whole
    # files in file mode, files with rows in the split in event mode.
    plan_split_files: dict[str, list[Path]] = {}
    if split_mode == "event":
        for path, scan in scans_by_path.items():
            for split, rows in scan["split_rows"].items():
                if int(rows) > 0:
                    plan_split_files.setdefault(split, []).append(path)
    else:
        for plan in plans:
            plan_split_files.setdefault(plan.split, []).extend(plan.files)
    if args.only_shard:
        only_split, only_index = _parse_shard_selector(args.only_shard)
        plans = [plan for plan in plans if plan.split == only_split and plan.index == only_index]
        if not plans:
            raise ValueError(f"planned shard not found: {args.only_shard}")
    split_sizes = _count_events_by_split(plans)
    log(
        "planned "
        + " ".join(f"{split}={split_sizes.get(split, 0)}" for split in ("train", "val", "test", "audit"))
        + f" across {len(plans)} shard files"
    )
    use_v2 = str(args.particle_contract_version).startswith("2")
    particle_signatures: Any = None
    if use_v2:
        overrides = None
        if args.particle_property_overrides:
            override_payload = read_json(args.particle_property_overrides)
            if not isinstance(override_payload, dict):
                raise ValueError("particle property override JSON must contain an object")
            raw_overrides = override_payload.get("particles", override_payload)
            if not isinstance(raw_overrides, dict):
                raise ValueError("particle property overrides must be a signed-PDG mapping")
            overrides = {int(pdg): dict(value) for pdg, value in raw_overrides.items()}
        particle_signatures = V2DynamicSignatures(overrides=overrides)
        keep_pdgs: set[int] = set()
        mapped_to_other: dict[int, int] = {}
        log(
            "single-pass v2 conversion enabled; building per-shard /particle_signatures "
            "without two-pass ROOT PDG pre-scan"
        )
        if args.allowed_final_species_path:
            log(
                "ignoring --allowed-final-species-path for H5 identity preservation under v2; "
                "the observed full final vocabulary will be emitted"
            )
    elif args.allowed_final_species_path:
        keep_pdgs = _keep_pdgs_from_allowed_final_species(args.allowed_final_species_path)
        mapped_to_other = {}
        pdg_counts = count_final_pdgs(files, num_workers=max(int(args.workers), 1), options=conversion_options)
        log(f"loaded {len(keep_pdgs)} kept PDGs from {args.allowed_final_species_path}")
    else:
        log("counting final-state PDGs for rare-particle mapping")
        pdg_counts = count_final_pdgs(files, num_workers=max(int(args.workers), 1), options=conversion_options)
        keep_pdgs = allowed_model_pdgs(
            pdg_counts,
            rare_particle_min_count=int(args.rare_particle_min_count),
            map_rare_particles_to_other=bool(args.map_rare_particles_to_other),
        )
        mapped_to_other = {int(pdg): int(count) for pdg, count in pdg_counts.items() if int(pdg) not in keep_pdgs}
        log(f"kept {len(keep_pdgs)} PDGs; mapped {sum(mapped_to_other.values())} final particles to OTHER")

    artifact_dir = Path(args.artifact_dir) if args.artifact_dir else output_dir / "artifacts"
    species_table = particle_registry_v2_species_table() if use_v2 else default_species_table()
    if rate_spec is not None:
        log(f"loaded event-intensity rate campaign spec hash={rate_spec.hash} path={args.rate_campaign_spec}")
    rate_validation = str(args.rate_validation)
    nuisflat_rate = _nuisflat_rate_enabled(args, conversion_options)
    rate_build_s = 0.0
    if nuisflat_rate and rate_spec is None:
        if args.source_file_list:
            raise ValueError(
                "single-shard NUISFLAT conversion cannot count the bank's files per split: pass the bank's "
                "--rate-campaign-spec from scripts/plan_nuisflat_h5_campaign.py, or --nuisflat-rate off"
            )
        rate_start = time.monotonic()
        rate_spec, rate_spec_path = build_nuisflat_rate_campaign_spec(
            files,
            plan_split_files,
            conversion_options,
            output_dir,
            workers=max(int(args.workers), 1),
            scans=list(scans_by_path.values()) or None,
            split=split_params,
        )
        rate_build_s = time.monotonic() - rate_start
        log(
            f"built NUISFLAT event-intensity /rate spec hash={rate_spec.hash} groups={len(rate_spec.payload['groups'])} "
            f"in {rate_build_s:.2f}s -> {rate_spec_path}"
        )
    if nuisflat_rate and rate_validation != "full":
        rate_validation = "full"
        log("NUISFLAT /rate contracts are validated row by row (rate_validation=full)")
    if selection_conditions_json is not None:
        log(f"loaded selection/support conditions {selection_conditions_json}")

    shard_results: list[dict[str, Any]] = []
    if args.dry_run:
        log("dry run requested; no shard HDF5 files written")
    elif split_mode == "event":
        for task_number, task in enumerate(event_tasks, start=1):
            log(
                f"writing event task {task_number}/{len(event_tasks)} index={task.index:04d} files={len(task.files)} "
                + " ".join(f"{split}={task.split_events[split]}" for split in EVENT_SPLITS)
            )
            shard_results.extend(
                _write_event_task(
                    task,
                    resume=bool(args.resume),
                    transient_retries=int(args.retry_transient_errors),
                    rate_spec=rate_spec,
                    particle_contract_version=str(args.particle_contract_version),
                    selection_conditions_json=selection_conditions_json,
                    conversion_options=conversion_options,
                    keep_pdgs=set(int(pdg) for pdg in keep_pdgs),
                    max_final_particles=int(args.max_final_particles),
                    compression=compression,
                    workers=max(int(args.workers), 1),
                    progress=not args.quiet,
                    allow_missing_generator_weight=bool(args.allow_missing_generator_weight),
                    rate_validation=rate_validation,
                    h5_shuffle=bool(args.h5_shuffle),
                    particle_signatures=particle_signatures,
                    group_attrs=group_attrs,
                    split_params=dict(split_params or {}),
                )
            )
    else:
        for plan_index, plan in enumerate(plans, start=1):
            log(
                f"writing shard {plan_index}/{len(plans)} {plan.split}:{plan.index:04d} "
                f"files={len(plan.files)} events={plan.n_events} -> {plan.output}"
            )
            shard_results.append(
                _write_shard(
                    plan,
                    set(int(pdg) for pdg in keep_pdgs),
                    int(args.max_final_particles),
                    compression,
                    max(int(args.workers), 1),
                    bool(args.resume),
                    not args.quiet,
                    rate_spec,
                    int(args.retry_transient_errors),
                    bool(args.allow_missing_generator_weight),
                    str(args.source_validation),
                    rate_validation,
                    write_batch_files,
                    write_batch_bytes,
                    bool(args.h5_shuffle),
                    particle_signatures,
                    str(args.particle_contract_version),
                    selection_conditions_json,
                    conversion_options,
                    group_attrs,
                )
            )

    if use_v2 and shard_results:
        keep_pdgs = {
            int(pdg)
            for item in shard_results
            for pdg in item.get("observed_final_pdgs", ())
        }
    allowed_final = allowed_final_species_from_pdgs(keep_pdgs, species_table)
    if not args.skip_artifacts:
        write_conversion_artifacts(artifact_dir, species_table, allowed_final)

    manifest = {
        "schema": (
            "nutmeg_gst_hdf5_shards_v2"
            if use_v2
            else "nutmeg_gst_hdf5_shards_v1"
        ),
        "particle_contract_version": str(args.particle_contract_version),
        "particle_registry_version": species_table.registry_version,
        "particle_registry_hash": species_table.registry_hash,
        "particle_property_schema_version": species_table.property_schema_version,
        "particle_property_schema_hash": species_table.property_schema_hash,
        "input_dir": str(input_dir),
        "input_format": conversion_options.input_format,
        "conversion_options": {
            "target_recoil_policy": TARGET_RECOIL_POLICY if conversion_options.target_recoil_policy else None,
            "include_pre_fsi": bool(conversion_options.include_pre_fsi),
            **(
                {
                    "nuisflat_exclude_energy_ranges_GeV": [
                        list(r) for r in conversion_options.nuisflat_options().exclude_energy_ranges_GeV
                    ],
                    "nuisflat_include_energy_ranges_GeV": [
                        list(r) for r in conversion_options.nuisflat_options().include_energy_ranges_GeV
                    ],
                    "nuisflat_config_override": conversion_options.nuisflat_options().config_override,
                    "nuisflat_adapter_version": NUISFLAT_ADAPTER_VERSION,
                }
                if conversion_options.input_format == "nuisflat"
                else {}
            ),
        },
        "output_dir": str(output_dir),
        "artifact_dir": str(artifact_dir),
        "n_files": len(files),
        "n_events": total_events,
        "splits": split_sizes,
        "target_events_per_shard": int(args.target_events_per_shard),
        "max_final_particles": int(args.max_final_particles),
        "seed": int(args.seed),
        "train_fraction": float(args.train_fraction),
        "val_fraction": float(args.val_fraction),
        "rare_particle_min_count": int(args.rare_particle_min_count),
        "map_rare_particles_to_other": bool(args.map_rare_particles_to_other),
        "compression": compression or "none",
        "allow_missing_generator_weight": bool(args.allow_missing_generator_weight),
        "source_validation": str(args.source_validation),
        "rate_validation": str(args.rate_validation),
        "write_batch_files": write_batch_files,
        "write_batch_bytes": write_batch_bytes,
        "h5_shuffle": bool(args.h5_shuffle),
        "selection_conditions_json": selection_conditions_json,
        "kept_pdgs": sorted(int(pdg) for pdg in keep_pdgs),
        "mapped_to_other": dict(sorted(mapped_to_other.items(), key=lambda item: item[0])),
        "rate_contract": {
            "enabled": rate_spec is not None,
            "nuisflat_rate_build_s": rate_build_s,
            "rate_validation": rate_validation,
            "spec_path": str(rate_spec.source_path) if rate_spec is not None and rate_spec.source_path is not None else None,
            "rate_contract_hash": rate_spec.hash if rate_spec is not None else None,
            "contract_version": "event_intensity_v1" if rate_spec is not None else None,
        },
        "split_mode": split_mode,
        "split_params": split_params,
        "planned_shards": [
            {
                "split": plan.split,
                "index": plan.index,
                "path": str(plan.output),
                "n_files": len(plan.files),
                "n_events": plan.n_events,
                "source_files": [path.name for path in plan.files],
            }
            for plan in plans
        ],
        "written_shards": shard_results,
        "elapsed_s": time.monotonic() - start,
    }
    if args.only_shard:
        manifest_dir = output_dir / "manifests"
        _ensure_directory(manifest_dir)
        safe_name = args.only_shard.replace(":", "_")
        write_json(manifest_dir / f"{safe_name}.json", manifest)
    else:
        write_json(output_dir / "manifest.json", manifest)
        (output_dir / "manifest.pretty.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    if args.dry_run:
        log(f"wrote dry-run manifest to {output_dir / 'manifest.json'}")
    else:
        log(f"completed shard preprocessing in {manifest['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
