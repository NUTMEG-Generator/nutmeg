#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import h5py
import numpy as np

SPLIT_NAMES = {"train", "val", "test", "audit"}
PREFERRED_ROW_DATASETS = (
    "initial_pdg",
    "initial_p4",
    "initial_mask",
    "final_pdg",
    "final_p4",
    "final_mask",
)


def _jsonable(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _dataset_paths(group: h5py.Group) -> list[str]:
    paths: list[str] = []

    def visit(name: str, obj: Any) -> None:
        if isinstance(obj, h5py.Dataset):
            paths.append(name)

    group.visititems(visit)
    return sorted(paths)


def _chunk_slices(rows: int, chunk_rows: int) -> list[tuple[int, int]]:
    step = max(int(chunk_rows), 1)
    return [(start, min(start + step, rows)) for start in range(0, rows, step)]


def _first_last_mask_stats(ds: h5py.Dataset, chunk_rows: int) -> dict[str, Any]:
    rows = int(ds.shape[0])
    blank = 0
    first_blank: int | None = None
    last_active: int | None = None
    for start, stop in _chunk_slices(rows, chunk_rows):
        arr = np.asarray(ds[start:stop]).astype(bool)
        active = arr.reshape((arr.shape[0], -1)).any(axis=1)
        inactive = ~active
        if inactive.any() and first_blank is None:
            first_blank = start + int(np.argmax(inactive))
        if active.any():
            last_active = start + int(np.where(active)[0][-1])
        blank += int(inactive.sum())
    return {
        "blank_rows": int(blank),
        "first_blank_row": first_blank,
        "last_active_row": last_active,
    }


def _allzero_initial_pdg_rows(group: h5py.Group, rows: int, chunk_rows: int) -> int | None:
    if "initial_pdg" not in group:
        return None
    mask_ds = group.get("initial_mask")
    pdg_ds = group["initial_pdg"]
    count = 0
    for start, stop in _chunk_slices(rows, chunk_rows):
        pdg = np.asarray(pdg_ds[start:stop])
        if mask_ds is not None:
            mask = np.asarray(mask_ds[start:stop]).astype(bool)
            active = mask.reshape((mask.shape[0], -1)).any(axis=1)
            zero = ((pdg == 0) | ~mask).all(axis=1)
            count += int((active & zero).sum())
        else:
            count += int((pdg == 0).all(axis=1).sum())
    return int(count)


def _active_final_zero_pdg_rows(group: h5py.Group, rows: int, chunk_rows: int) -> int | None:
    if "final_pdg" not in group or "final_mask" not in group:
        return None
    mask_ds = group["final_mask"]
    pdg_ds = group["final_pdg"]
    count = 0
    for start, stop in _chunk_slices(rows, chunk_rows):
        mask = np.asarray(mask_ds[start:stop]).astype(bool)
        pdg = np.asarray(pdg_ds[start:stop])
        bad = (mask & (pdg == 0)).any(axis=1)
        count += int(bad.sum())
    return int(count)


def _nonfinite_counts(group: h5py.Group, rows: int, chunk_rows: int) -> tuple[dict[str, int], dict[str, int]]:
    payload: dict[str, int] = {}
    metadata: dict[str, int] = {}
    for name in _dataset_paths(group):
        ds = group[name]
        if not np.issubdtype(ds.dtype, np.floating):
            continue
        if not ds.shape or int(ds.shape[0]) != rows:
            continue
        count = 0
        for start, stop in _chunk_slices(rows, chunk_rows):
            arr = np.asarray(ds[start:stop])
            count += int((~np.isfinite(arr)).sum())
        if count:
            if name.startswith("metadata/"):
                metadata[name] = int(count)
            else:
                payload[name] = int(count)
    return payload, metadata


def _decode_source_values(values: np.ndarray) -> list[str]:
    out: list[str] = []
    for value in values:
        if isinstance(value, bytes):
            out.append(value.decode("utf-8", errors="replace"))
        else:
            out.append(str(value))
    return out


def _source_block_stats(group: h5py.Group, rows: int, block_rows: int, max_examples: int) -> dict[str, Any]:
    source = group.get("metadata/source_file")
    iev = group.get("metadata/iev")
    stats: dict[str, Any] = {
        "available": source is not None,
        "iev_available": iev is not None,
        "block_rows": int(block_rows),
        "blank_blocks": 0,
        "mixed_blocks": 0,
        "repeated_blocks": 0,
        "iev_bad_blocks": 0,
        "distinct_source_blocks": 0,
        "examples": [],
    }
    if source is None:
        return stats
    seen: dict[str, int] = {}
    block_rows = max(int(block_rows), 1)
    for block_index, start in enumerate(range(0, rows, block_rows)):
        stop = min(start + block_rows, rows)
        values = _decode_source_values(np.asarray(source[start:stop]))
        unique = sorted(set(values))
        nonblank = [value for value in unique if value]
        if not nonblank:
            stats["blank_blocks"] += 1
            if len(stats["examples"]) < max_examples:
                stats["examples"].append({"block": block_index, "kind": "blank_source_file_block"})
        elif len(nonblank) != 1 or len(unique) != 1:
            stats["mixed_blocks"] += 1
            if len(stats["examples"]) < max_examples:
                stats["examples"].append({"block": block_index, "kind": "mixed_source_file_block", "values": unique[:5]})
        else:
            src = nonblank[0]
            stats["distinct_source_blocks"] += 1
            if src in seen and seen[src] != block_index - 1:
                stats["repeated_blocks"] += 1
                if len(stats["examples"]) < max_examples:
                    stats["examples"].append({"block": block_index, "kind": "repeated_source_file_block", "source_file": src})
            seen[src] = block_index
        if iev is not None:
            observed = np.asarray(iev[start:stop])
            expected = np.arange(stop - start, dtype=observed.dtype)
            if observed.shape != expected.shape or not np.array_equal(observed, expected):
                stats["iev_bad_blocks"] += 1
                if len(stats["examples"]) < max_examples:
                    bad = np.where(observed != expected)[0][:5].astype(int).tolist()
                    stats["examples"].append({"block": block_index, "kind": "iev_block_bad", "bad_offsets": bad})
    return stats


def _source_run_stats(handle: h5py.File, group: h5py.Group, rows: int, max_examples: int) -> dict[str, Any]:
    """Source-file run checks for NUISFLAT-derived shards.

    NUISFLAT files contribute a variable number of rows (filtered events,
    weighted GiBUU ensembles), so the fixed GST 10k-row block check does not
    apply.  Instead every source file must form one contiguous run whose
    ``iev`` (original entry index) strictly increases, and whose length equals
    the ``/source_files/n_rows_this_split`` record it points to.
    """

    source = group.get("metadata/source_file")
    iev = group.get("metadata/iev")
    index = group.get("metadata/source_file_index")
    stats: dict[str, Any] = {
        "available": source is not None,
        "iev_available": iev is not None,
        "block_rows": 0,
        "mode": "nuisflat_source_runs",
        "blank_blocks": 0,
        "mixed_blocks": 0,
        "repeated_blocks": 0,
        "iev_bad_blocks": 0,
        "distinct_source_blocks": 0,
        "record_mismatch_blocks": 0,
        "examples": [],
    }
    if source is None or index is None or iev is None:
        return stats
    file_index = np.asarray(index[:rows], dtype=np.int64)
    entry = np.asarray(iev[:rows], dtype=np.int64)
    table = handle.get("source_files")
    expected_rows = np.asarray(table["n_rows_this_split"][:], dtype=np.int64) if table is not None and "n_rows_this_split" in table else None
    expected_names = [str(v.decode() if isinstance(v, bytes) else v) for v in table["basename"][:]] if table is not None and "basename" in table else None
    if rows == 0:
        return stats
    starts = np.concatenate([[0], np.flatnonzero(np.diff(file_index)) + 1])
    stops = np.concatenate([starts[1:], [rows]])
    seen: set[int] = set()
    for run, (start, stop) in enumerate(zip(starts.tolist(), stops.tolist(), strict=True)):
        idx = int(file_index[start])
        stats["distinct_source_blocks"] += 1
        if idx in seen:
            stats["repeated_blocks"] += 1
            if len(stats["examples"]) < max_examples:
                stats["examples"].append({"block": run, "kind": "repeated_source_file_run", "source_file_index": idx})
        seen.add(idx)
        if np.any(np.diff(entry[start:stop]) <= 0) or entry[start] < 0:
            stats["iev_bad_blocks"] += 1
            if len(stats["examples"]) < max_examples:
                stats["examples"].append({"block": run, "kind": "iev_not_increasing", "source_file_index": idx})
        names = sorted(set(_decode_source_values(np.asarray(source[start:stop]))))
        if len(names) != 1 or not names[0]:
            stats["mixed_blocks"] += 1
        elif expected_names is not None and 0 <= idx < len(expected_names) and expected_names[idx] != names[0]:
            stats["record_mismatch_blocks"] += 1
        if expected_rows is not None and (idx < 0 or idx >= len(expected_rows) or int(expected_rows[idx]) != stop - start):
            stats["record_mismatch_blocks"] += 1
            if len(stats["examples"]) < max_examples:
                stats["examples"].append({"block": run, "kind": "run_length_disagrees_with_source_files", "source_file_index": idx})
    return stats


def _truth_only_stats(group: h5py.Group) -> dict[str, Any]:
    """Generator-internal truth must carry the structural forbidden-in-training label."""

    from nutmeg.data.truth_only import (
        TRAINING_USE_ATTR,
        TRAINING_USE_FORBIDDEN,
        TRUTH_ONLY_GROUP,
    )

    stats: dict[str, Any] = {"present": TRUTH_ONLY_GROUP in group, "datasets": [], "unstamped_groups": []}
    if not stats["present"]:
        return stats
    root = group[TRUTH_ONLY_GROUP]

    def visit(name: str, obj: Any) -> None:
        if isinstance(obj, h5py.Dataset):
            stats["datasets"].append(f"{TRUTH_ONLY_GROUP}/{name}")
        elif str(_jsonable(obj.attrs.get(TRAINING_USE_ATTR))) != TRAINING_USE_FORBIDDEN:
            stats["unstamped_groups"].append(f"{TRUTH_ONLY_GROUP}/{name}")

    if str(_jsonable(root.attrs.get(TRAINING_USE_ATTR))) != TRAINING_USE_FORBIDDEN:
        stats["unstamped_groups"].append(TRUTH_ONLY_GROUP)
    root.visititems(visit)
    stats["datasets"].sort()
    return stats


def _detect_split(handle: h5py.File, path: Path) -> tuple[str | None, list[str]]:
    groups = [key for key in handle.keys() if key != "rate" and isinstance(handle[key], h5py.Group)]
    preferred = [key for key in groups if key in SPLIT_NAMES]
    if len(preferred) == 1:
        return preferred[0], groups
    if len(groups) == 1:
        return groups[0], groups
    parent = path.parent.name
    if parent in groups:
        return parent, groups
    return None, groups


def _row_count(group: h5py.Group) -> tuple[int | None, dict[str, list[int]], list[str]]:
    shapes: dict[str, list[int]] = {}
    for name in _dataset_paths(group):
        shape = list(group[name].shape)
        if shape:
            shapes[name] = shape
    for name in PREFERRED_ROW_DATASETS:
        if name in group and group[name].shape:
            rows = int(group[name].shape[0])
            inconsistent = [key for key, shape in shapes.items() if shape and int(shape[0]) != rows]
            return rows, shapes, inconsistent
    if shapes:
        first = next(iter(shapes.values()))
        rows = int(first[0])
        inconsistent = [key for key, shape in shapes.items() if shape and int(shape[0]) != rows]
        return rows, shapes, inconsistent
    return None, shapes, []


def audit_file(args: tuple[str, str, int, int, int]) -> dict[str, Any]:
    path_s, root_s, chunk_rows, source_block_rows, max_examples = args
    path = Path(path_s)
    root = Path(root_s)
    started = time.monotonic()
    rel = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
    result: dict[str, Any] = {
        "path": str(path),
        "relative_path": rel,
        "file_size_bytes": None,
        "mtime": None,
        "status": "unknown",
        "issues": [],
        "warnings": [],
    }
    try:
        st = path.stat()
        result["file_size_bytes"] = int(st.st_size)
        result["mtime"] = int(st.st_mtime)
        with h5py.File(path, "r") as handle:
            split, groups = _detect_split(handle, path)
            result["top_level_groups"] = groups
            result["rate_present"] = "rate" in handle
            if "rate" in handle:
                result["rate_attrs"] = {key: _jsonable(value) for key, value in handle["rate"].attrs.items()}
            else:
                result["rate_attrs"] = {}
                result["warnings"].append("missing_rate_group")
            if split is None:
                result["status"] = "bad"
                result["issues"].append("could_not_detect_split_group")
                return result
            result["split"] = split
            group = handle[split]
            result["group_attrs"] = {key: _jsonable(value) for key, value in group.attrs.items()}
            rows, shapes, inconsistent = _row_count(group)
            result["rows"] = rows
            result["dataset_shapes"] = shapes
            if rows is None:
                result["status"] = "bad"
                result["issues"].append("no_event_datasets")
                return result
            if inconsistent:
                result["issues"].append("inconsistent_event_dataset_rows")
                result["inconsistent_event_dataset_rows"] = inconsistent[:max_examples]

            complete = group.attrs.get("nutmeg_shard_complete")
            result["completion_attr"] = None if complete is None else bool(complete)
            if complete is None:
                result["warnings"].append("missing_complete_attr")
            elif not bool(complete):
                result["issues"].append("completion_attr_false")

            events_attr = group.attrs.get("nutmeg_shard_events")
            result["events_attr"] = None if events_attr is None else int(events_attr)
            if events_attr is None:
                result["warnings"].append("missing_event_attr")
            elif int(events_attr) != int(rows):
                result["issues"].append("events_attr_mismatch")

            source_attr = group.attrs.get("nutmeg_shard_source_files")
            result["source_files_attr"] = None if source_attr is None else int(source_attr)
            if source_attr is None:
                result["warnings"].append("missing_source_file_attr")

            if "initial_mask" in group:
                result["initial_mask"] = _first_last_mask_stats(group["initial_mask"], chunk_rows)
                if result["initial_mask"]["blank_rows"]:
                    result["issues"].append("blank_initial_mask_rows")
            else:
                result["issues"].append("missing_initial_mask")

            if "final_mask" in group:
                result["final_mask"] = _first_last_mask_stats(group["final_mask"], chunk_rows)
                if result["final_mask"]["blank_rows"]:
                    result["issues"].append("blank_final_mask_rows")
            else:
                result["issues"].append("missing_final_mask")

            allzero_initial = _allzero_initial_pdg_rows(group, rows, chunk_rows)
            result["allzero_initial_pdg_rows"] = allzero_initial
            if allzero_initial:
                result["issues"].append("allzero_initial_pdg_rows")

            active_zero = _active_final_zero_pdg_rows(group, rows, chunk_rows)
            result["active_final_zero_pdg_rows"] = active_zero
            if active_zero:
                result["issues"].append("active_final_zero_pdg_rows")

            payload_nonfinite, metadata_nonfinite = _nonfinite_counts(group, rows, chunk_rows)
            result["nonfinite"] = payload_nonfinite
            result["metadata_nonfinite"] = metadata_nonfinite
            if payload_nonfinite:
                result["issues"].append("nonfinite_payload_dataset")

            source_format = str(handle.attrs.get("nutmeg_source_format", "gst"))
            result["source_format"] = source_format
            if source_format == "nuisflat":
                result["source_blocks"] = _source_run_stats(handle, group, rows, max_examples)
            else:
                result["source_blocks"] = _source_block_stats(group, rows, source_block_rows, max_examples)
            sb = result["source_blocks"]
            if not sb["available"]:
                result["warnings"].append("missing_source_file_dataset")
            if not sb["iev_available"]:
                result["warnings"].append("missing_iev_dataset")
            for key in ("blank_blocks", "mixed_blocks", "repeated_blocks", "iev_bad_blocks", "record_mismatch_blocks"):
                if sb.get(key):
                    result["issues"].append(f"source_{key}")
            result["truth_only"] = _truth_only_stats(group)
            if result["truth_only"]["unstamped_groups"]:
                result["issues"].append("truth_only_group_missing_training_forbidden_stamp")

            result["status"] = "bad" if result["issues"] else "ok"
    except Exception as exc:
        result["status"] = "error"
        result["issues"].append("open_or_audit_error")
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        result["elapsed_s"] = round(time.monotonic() - started, 3)
    return result


def summarize(
    root: Path,
    files: list[Path],
    results: list[dict[str, Any]],
    elapsed_s: float,
    *,
    total_discovered_files: int,
    file_index_modulo: int,
    file_index_remainder: int,
) -> dict[str, Any]:
    issue_counts: Counter[str] = Counter()
    warning_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    split_rows: Counter[str] = Counter()
    rate_hashes: Counter[str] = Counter()
    for item in results:
        status_counts[str(item.get("status", "unknown"))] += 1
        if item.get("split"):
            split_counts[str(item["split"])] += 1
        if item.get("rows") is not None and item.get("split"):
            split_rows[str(item["split"])] += int(item["rows"])
        for issue in item.get("issues", []):
            issue_counts[str(issue)] += 1
        for warning in item.get("warnings", []):
            warning_counts[str(warning)] += 1
        attrs = item.get("rate_attrs") or {}
        if attrs.get("rate_contract_hash"):
            rate_hashes[str(attrs["rate_contract_hash"])] += 1
        elif item.get("rate_present"):
            rate_hashes["present_without_hash"] += 1
        else:
            rate_hashes["missing"] += 1
    return {
        "schema": "genie_vae_h5_tree_audit_v1",
        "root": str(root),
        "created_at_unix": int(time.time()),
        "elapsed_s": round(elapsed_s, 3),
        "file_count": len(files),
        "total_discovered_file_count": int(total_discovered_files),
        "file_selection": {
            "file_index_modulo": int(file_index_modulo),
            "file_index_remainder": int(file_index_remainder),
        },
        "status_counts": dict(sorted(status_counts.items())),
        "split_file_counts": dict(sorted(split_counts.items())),
        "split_row_counts": dict(sorted(split_rows.items())),
        "issue_counts": dict(sorted(issue_counts.items())),
        "warning_counts": dict(sorted(warning_counts.items())),
        "rate_contract_counts": dict(sorted(rate_hashes.items())),
    }


def write_outputs(output: Path, summary: dict[str, Any], results: list[dict[str, Any]]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {"summary": summary, "files": results}
    tmp = output.with_name(f".{output.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(output)

    csv_path = output.with_suffix(".csv")
    tmp_csv = csv_path.with_name(f".{csv_path.name}.tmp.{os.getpid()}")
    with tmp_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "relative_path",
                "status",
                "split",
                "rows",
                "completion_attr",
                "events_attr",
                "source_files_attr",
                "initial_blank_rows",
                "final_blank_rows",
                "allzero_initial_pdg_rows",
                "active_final_zero_pdg_rows",
                "issues",
                "warnings",
            ],
        )
        writer.writeheader()
        for item in results:
            writer.writerow(
                {
                    "relative_path": item.get("relative_path"),
                    "status": item.get("status"),
                    "split": item.get("split"),
                    "rows": item.get("rows"),
                    "completion_attr": item.get("completion_attr"),
                    "events_attr": item.get("events_attr"),
                    "source_files_attr": item.get("source_files_attr"),
                    "initial_blank_rows": (item.get("initial_mask") or {}).get("blank_rows"),
                    "final_blank_rows": (item.get("final_mask") or {}).get("blank_rows"),
                    "allzero_initial_pdg_rows": item.get("allzero_initial_pdg_rows"),
                    "active_final_zero_pdg_rows": item.get("active_final_zero_pdg_rows"),
                    "issues": ";".join(item.get("issues", [])),
                    "warnings": ";".join(item.get("warnings", [])),
                }
            )
    tmp_csv.replace(csv_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit NUTMEG HDF5 shard trees for incomplete or corrupt files.")
    parser.add_argument("root", help="HDF5 tree or campaign directory to audit recursively.")
    parser.add_argument("--output", required=True, help="JSON report path. A CSV summary is written beside it.")
    parser.add_argument("--workers", type=int, default=4, help="Parallel file readers.")
    parser.add_argument("--chunk-rows", type=int, default=50000, help="Rows per chunk for dataset scans.")
    parser.add_argument("--source-block-rows", type=int, default=10000, help="Expected rows per source GST block.")
    parser.add_argument("--max-issue-examples", type=int, default=8)
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--progress-paths", action="store_true", help="Print the relative path of each completed file.")
    parser.add_argument(
        "--file-index-modulo",
        type=int,
        default=1,
        help="Only audit files whose sorted inventory index modulo this value equals --file-index-remainder.",
    )
    parser.add_argument("--file-index-remainder", type=int, default=0, help="Remainder used with --file-index-modulo.")
    args = parser.parse_args()

    if args.file_index_modulo < 1:
        parser.error("--file-index-modulo must be >= 1")
    if args.file_index_remainder < 0 or args.file_index_remainder >= args.file_index_modulo:
        parser.error("--file-index-remainder must satisfy 0 <= remainder < modulo")

    root = Path(args.root)
    output = Path(args.output)
    all_files = sorted(path for path in root.rglob("*.h5") if path.is_file())
    files = [
        path
        for index, path in enumerate(all_files)
        if index % int(args.file_index_modulo) == int(args.file_index_remainder)
    ]
    started = time.monotonic()
    print(f"[audit] root={root}", file=sys.stderr, flush=True)
    print(
        f"[audit] files={len(files)}/{len(all_files)} workers={args.workers} "
        f"selection={args.file_index_remainder}/{args.file_index_modulo}",
        file=sys.stderr,
        flush=True,
    )
    results: list[dict[str, Any]] = []
    tasks = [
        (str(path), str(root), int(args.chunk_rows), int(args.source_block_rows), int(args.max_issue_examples))
        for path in files
    ]
    if int(args.workers) <= 1:
        for index, task in enumerate(tasks, start=1):
            result = audit_file(task)
            results.append(result)
            if args.progress_paths:
                print(
                    f"[audit] file {index}/{len(tasks)} {result.get('status')} {result.get('relative_path')}",
                    file=sys.stderr,
                    flush=True,
                )
            if index % max(int(args.progress_every), 1) == 0:
                print(f"[audit] completed {index}/{len(tasks)}", file=sys.stderr, flush=True)
    else:
        with ProcessPoolExecutor(max_workers=max(int(args.workers), 1)) as pool:
            future_map = {pool.submit(audit_file, task): task[0] for task in tasks}
            for index, future in enumerate(as_completed(future_map), start=1):
                result = future.result()
                results.append(result)
                if args.progress_paths:
                    print(
                        f"[audit] file {index}/{len(tasks)} {result.get('status')} {result.get('relative_path')}",
                        file=sys.stderr,
                        flush=True,
                    )
                if index % max(int(args.progress_every), 1) == 0 or index == len(tasks):
                    print(f"[audit] completed {index}/{len(tasks)}", file=sys.stderr, flush=True)
    results.sort(key=lambda item: item.get("relative_path", ""))
    summary = summarize(
        root,
        files,
        results,
        time.monotonic() - started,
        total_discovered_files=len(all_files),
        file_index_modulo=int(args.file_index_modulo),
        file_index_remainder=int(args.file_index_remainder),
    )
    write_outputs(output, summary, results)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
