"""Local HDF5 v2 shard inspection and physics-observable caching utility."""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import h5py
import numpy as np

from nutmeg.observables.extract import (
    observables_from_arrays,
)
from nutmeg.observables.extract import (
    projectile_energy_from_initial_arrays as _projectile_energy_from_initial_arrays,
)

CACHE_VERSION = "nutmeg_h5_physics_explorer_v2_missing_tki"
DEFAULT_CACHE_DIR = Path("artifacts/notebook_h5_cache")


@dataclass(frozen=True)
class CacheResult:
    output_path: Path | None
    observables: dict[str, np.ndarray]
    metadata: dict[str, Any]


def bytes_from_gb(value: float | None) -> int | None:
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"max_size_gb must be positive when set, got {value!r}")
    return int(value * 1024**3)


def _normalize_limit_count(max_files: int | None) -> int | None:
    if max_files is None:
        return None
    max_files = int(max_files)
    if max_files <= 0:
        raise ValueError(f"max_files must be positive when set, got {max_files!r}")
    return max_files


def _normalize_limit_size(max_total_size_bytes: int | None) -> int | None:
    if max_total_size_bytes is None:
        return None
    max_total_size_bytes = int(max_total_size_bytes)
    if max_total_size_bytes <= 0:
        raise ValueError(f"max_total_size_bytes must be positive when set, got {max_total_size_bytes!r}")
    return max_total_size_bytes


def _apply_file_limits(
    paths: Sequence[Path],
    *,
    max_files: int | None = None,
    max_total_size_bytes: int | None = None,
) -> list[Path]:
    max_files = _normalize_limit_count(max_files)
    max_total_size_bytes = _normalize_limit_size(max_total_size_bytes)
    limited = list(paths)
    if max_files is not None:
        limited = limited[:max_files]
    if max_total_size_bytes is None:
        return limited
    selected: list[Path] = []
    total = 0
    for path in limited:
        size = int(path.stat().st_size)
        if total + size > max_total_size_bytes:
            if not selected:
                raise ValueError(
                    f"{path} is {size} bytes, exceeding max_total_size_bytes={max_total_size_bytes}"
                )
            break
        selected.append(path)
        total += size
    if not selected:
        raise ValueError(f"file limits selected zero files from {len(paths)} candidate(s)")
    return selected


def expand_h5_paths(
    path_or_glob: str | Path | Sequence[str | Path],
    *,
    max_files: int | None = None,
    max_total_size_bytes: int | None = None,
) -> list[Path]:
    if isinstance(path_or_glob, (str, Path)):
        raw_items: Sequence[str | Path] = [path_or_glob]
    else:
        raw_items = path_or_glob
    paths: list[Path] = []
    for item in raw_items:
        text = str(item)
        if any(char in text for char in "*?[]"):
            paths.extend(Path(match) for match in sorted(glob.glob(text)) if Path(match).is_file())
        else:
            paths.append(Path(text).expanduser())
    unique: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        unique.append(path)
    if not unique:
        raise FileNotFoundError(f"no H5 files matched {path_or_glob!r}")
    missing = [str(path) for path in unique if not path.exists()]
    if missing:
        raise FileNotFoundError(f"H5 file(s) do not exist: {missing}")
    non_files = [str(path) for path in unique if not path.is_file()]
    if non_files:
        raise IsADirectoryError(f"H5 path(s) are not regular files: {non_files}")
    return _apply_file_limits(unique, max_files=max_files, max_total_size_bytes=max_total_size_bytes)


def resolve_split(path: str | Path, split: str | None = None) -> str:
    with h5py.File(path, "r") as handle:
        if split:
            if split not in handle:
                raise KeyError(f"split {split!r} not found in {path}; available={list(handle.keys())}")
            return split
        for key, value in handle.items():
            if key in {"rate", "particle_signatures", "source_files"}:
                continue
            if isinstance(value, h5py.Group):
                return str(key)
    raise KeyError(f"no HDF5 group split found in {path}")


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def describe_h5(
    path_or_glob: str | Path | Sequence[str | Path],
    split: str | None = None,
    *,
    max_files: int | None = None,
    max_total_size_bytes: int | None = None,
) -> dict[str, Any]:
    files = []
    total_events = 0
    total_size_bytes = 0
    for path in expand_h5_paths(path_or_glob, max_files=max_files, max_total_size_bytes=max_total_size_bytes):
        file_size = int(path.stat().st_size)
        total_size_bytes += file_size
        group_name = resolve_split(path, split)
        with h5py.File(path, "r") as handle:
            group = handle[group_name]
            if "initial_pdg" not in group:
                raise KeyError(f"{path}:{group_name} does not contain initial_pdg")
            n_events = int(group["initial_pdg"].shape[0])
            total_events += n_events
            datasets = {}
            groups = {}
            for key, value in group.items():
                if isinstance(value, h5py.Dataset):
                    datasets[key] = {
                        "shape": tuple(int(x) for x in value.shape),
                        "dtype": str(value.dtype),
                        "chunks": tuple(int(x) for x in value.chunks) if value.chunks else None,
                    }
                elif isinstance(value, h5py.Group):
                    groups[key] = sorted(value.keys())
            files.append(
                {
                    "path": str(path),
                    "split": group_name,
                    "n_events": n_events,
                    "size_bytes": file_size,
                    "datasets": datasets,
                    "groups": groups,
                    "metadata_keys": groups.get("metadata", []),
                    "diagnostic_keys": groups.get("diagnostics", []),
                    "attrs": {key: _json_safe(value) for key, value in group.attrs.items()},
                }
            )
    return {
        "source": str(path_or_glob),
        "split": split,
        "n_events": total_events,
        "n_files": len(files),
        "total_size_bytes": total_size_bytes,
        "max_files": max_files,
        "max_total_size_bytes": max_total_size_bytes,
        "files": files,
    }


def _file_event_counts(paths: Sequence[Path], split: str | None) -> list[tuple[Path, str, int]]:
    out = []
    for path in paths:
        group_name = resolve_split(path, split)
        with h5py.File(path, "r") as handle:
            out.append((path, group_name, int(handle[group_name]["initial_pdg"].shape[0])))
    return out


def plan_event_indices(
    path_or_glob: str | Path | Sequence[str | Path],
    split: str | None = None,
    *,
    max_events: int | None = 50_000,
    sample_mode: str = "first",
    stride: int = 10,
    seed: int = 12345,
    max_files: int | None = None,
    max_total_size_bytes: int | None = None,
) -> dict[Path, np.ndarray]:
    paths = expand_h5_paths(path_or_glob, max_files=max_files, max_total_size_bytes=max_total_size_bytes)
    file_counts = _file_event_counts(paths, split)
    counts = np.asarray([count for _, _, count in file_counts], dtype=np.int64)
    total = int(counts.sum())
    if total <= 0:
        raise ValueError("selected H5 files contain zero events")
    mode = str(sample_mode).strip().lower()
    stride = max(int(stride), 1)
    if mode == "first":
        available = total
        n_use = available if not max_events else min(int(max_events), available)
        global_indices = np.arange(n_use, dtype=np.int64)
    elif mode == "stride":
        available = int(math.ceil(total / stride))
        n_use = available if not max_events else min(int(max_events), available)
        global_indices = np.arange(0, total, stride, dtype=np.int64)[:n_use]
    elif mode == "random":
        n_use = total if not max_events else min(int(max_events), total)
        rng = np.random.default_rng(int(seed))
        global_indices = np.sort(rng.choice(total, size=n_use, replace=False).astype(np.int64))
    else:
        raise ValueError("sample_mode must be one of: first, stride, random")

    offsets = np.concatenate(([0], np.cumsum(counts)))
    plan: dict[Path, list[np.ndarray]] = defaultdict(list)
    file_indices = np.searchsorted(offsets[1:], global_indices, side="right")
    for file_idx in range(len(file_counts)):
        mask = file_indices == file_idx
        if not np.any(mask):
            continue
        local = global_indices[mask] - offsets[file_idx]
        plan[file_counts[file_idx][0]].append(local.astype(np.int64))
    return {path: np.concatenate(pieces) for path, pieces in plan.items()}


def _selector_from_indices(indices: np.ndarray) -> slice | np.ndarray:
    indices = np.asarray(indices, dtype=np.int64)
    if indices.size == 0:
        return indices
    if indices.size == 1:
        return slice(int(indices[0]), int(indices[0]) + 1)
    if np.all(np.diff(indices) == 1):
        return slice(int(indices[0]), int(indices[-1]) + 1)
    return indices


def _read_dataset(group: h5py.Group, key: str, selector: slice | np.ndarray) -> np.ndarray | None:
    if key not in group:
        return None
    return np.asarray(group[key][selector])


def _read_observable_batch(
    group: h5py.Group,
    indices: np.ndarray,
    *,
    energy_min_GeV: float | None = None,
    energy_max_GeV: float | None = None,
) -> dict[str, np.ndarray] | None:
    selector = _selector_from_indices(indices)
    initial_pdg = _read_dataset(group, "initial_pdg", selector)
    initial_p4 = _read_dataset(group, "initial_p4", selector)
    if initial_pdg is None or initial_p4 is None:
        raise KeyError("H5 group must contain initial_pdg and initial_p4")
    initial_mask = _read_dataset(group, "initial_mask", selector)
    if initial_mask is None:
        initial_mask = np.ones(initial_pdg.shape, dtype=np.bool_)
    beam_E = _projectile_energy_from_initial_arrays(initial_pdg, initial_p4, initial_mask)
    keep = np.isfinite(beam_E)
    if energy_min_GeV is not None:
        keep &= beam_E >= float(energy_min_GeV)
    if energy_max_GeV is not None:
        keep &= beam_E <= float(energy_max_GeV)
    if not np.any(keep):
        return None

    def event_filter(value: np.ndarray | None) -> np.ndarray | None:
        if value is None:
            return None
        if value.shape[:1] == keep.shape:
            return value[keep]
        return value

    metadata = {}
    if "metadata" in group:
        for key, dataset in group["metadata"].items():
            if key == "source_file":
                continue
            value = np.asarray(dataset[selector])
            metadata[key] = event_filter(value)

    diagnostics = group.get("diagnostics")
    remnant_mass_approximated = None
    if diagnostics is not None and "remnant_mass_approximated" in diagnostics:
        remnant_mass_approximated = event_filter(np.asarray(diagnostics["remnant_mass_approximated"][selector]))

    obs = observables_from_arrays(
        initial_pdg=initial_pdg[keep],
        initial_p4=initial_p4[keep],
        initial_mask=initial_mask[keep],
        final_pdg=event_filter(_read_dataset(group, "final_pdg", selector)),
        final_p3=event_filter(_read_dataset(group, "final_p3", selector)),
        final_p4=event_filter(_read_dataset(group, "final_p4", selector)),
        final_mask=event_filter(_read_dataset(group, "final_mask", selector)),
        remnant_present=event_filter(_read_dataset(group, "remnant_present", selector)),
        remnant_A=event_filter(_read_dataset(group, "remnant_A", selector)),
        remnant_Z=event_filter(_read_dataset(group, "remnant_Z", selector)),
        remnant_N=event_filter(_read_dataset(group, "remnant_N", selector)),
        remnant_ground_mass=event_filter(_read_dataset(group, "remnant_ground_mass", selector)),
        remnant_p3=event_filter(_read_dataset(group, "remnant_p3", selector)),
        remnant_p4=event_filter(_read_dataset(group, "remnant_p4", selector)),
        remnant_excitation=event_filter(_read_dataset(group, "remnant_excitation", selector)),
        remnant_valid_AZ=event_filter(_read_dataset(group, "remnant_valid_AZ", selector)),
        remnant_valid_closure=event_filter(_read_dataset(group, "remnant_valid_closure", selector)),
        remnant_mass_approximated=remnant_mass_approximated,
        metadata=metadata,
    )
    obs["beam_E_GeV"] = beam_E[keep].astype(np.float64)
    obs["h5_event_index"] = np.asarray(indices, dtype=np.int64)[keep]
    return obs


def _concat_observables(tables: Iterable[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    pieces = list(tables)
    if not pieces:
        raise ValueError("selected zero events after filtering")
    keys = sorted({key for table in pieces for key in table})
    out = {}
    for key in keys:
        arrays = [np.asarray(table[key]) for table in pieces if key in table]
        if not arrays:
            continue
        out[key] = np.concatenate(arrays, axis=0)
    return out


def _source_fingerprint(paths: Sequence[Path]) -> list[dict[str, Any]]:
    files = []
    for path in paths:
        stat = path.stat()
        files.append({"path": str(path), "size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)})
    return files


def cache_signature(
    path_or_glob: str | Path | Sequence[str | Path],
    *,
    split: str | None,
    max_events: int | None,
    sample_mode: str,
    stride: int,
    seed: int,
    energy_min_GeV: float | None = None,
    energy_max_GeV: float | None = None,
    max_files: int | None = None,
    max_total_size_bytes: int | None = None,
) -> str:
    paths = expand_h5_paths(path_or_glob, max_files=max_files, max_total_size_bytes=max_total_size_bytes)
    payload = {
        "version": CACHE_VERSION,
        "source": str(path_or_glob),
        "files": _source_fingerprint(paths),
        "split": split,
        "max_events": max_events,
        "sample_mode": sample_mode,
        "stride": int(stride),
        "seed": int(seed),
        "energy_min_GeV": energy_min_GeV,
        "energy_max_GeV": energy_max_GeV,
        "max_files": max_files,
        "max_total_size_bytes": max_total_size_bytes,
    }
    data = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(data).hexdigest()


def default_cache_path(
    signature: str, *, label: str | None = None, cache_dir: str | Path = DEFAULT_CACHE_DIR
) -> Path:
    prefix = "".join(
        char if char.isalnum() or char in "-_" else "_" for char in str(label or "observables")
    ).strip("_")
    prefix = prefix or "observables"
    return Path(cache_dir) / "derived" / f"{prefix}_{signature[:16]}.npz"


def write_observable_cache(
    path: str | Path, observables: dict[str, np.ndarray], metadata: dict[str, Any]
) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {key: np.asarray(value) for key, value in observables.items()}
    payload["__metadata_json"] = np.asarray(json.dumps(metadata, sort_keys=True))
    with output.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    return output


def load_observable_cache(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    with np.load(path, allow_pickle=False) as handle:
        metadata = {}
        if "__metadata_json" in handle.files:
            metadata = json.loads(str(handle["__metadata_json"].item()))
        arrays = {key: handle[key] for key in handle.files if key != "__metadata_json"}
    return arrays, metadata


def build_observable_cache(
    path_or_glob: str | Path | Sequence[str | Path],
    *,
    split: str | None = None,
    output: str | Path | None = None,
    label: str | None = None,
    max_events: int | None = 50_000,
    sample_mode: str = "first",
    stride: int = 10,
    seed: int = 12345,
    chunk_size: int = 16_384,
    energy_min_GeV: float | None = None,
    energy_max_GeV: float | None = None,
    max_files: int | None = None,
    max_total_size_bytes: int | None = None,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
) -> CacheResult:
    paths = expand_h5_paths(path_or_glob, max_files=max_files, max_total_size_bytes=max_total_size_bytes)
    plan = plan_event_indices(
        paths, split, max_events=max_events, sample_mode=sample_mode, stride=stride, seed=seed
    )
    tables: list[dict[str, np.ndarray]] = []
    resolved_files = []
    chunk_size = max(int(chunk_size), 1)
    for path in paths:
        if path not in plan:
            continue
        group_name = resolve_split(path, split)
        indices = np.asarray(plan[path], dtype=np.int64)
        resolved_files.append(
            {"path": str(path), "split": group_name, "selected_before_filter": int(indices.size)}
        )
        with h5py.File(path, "r") as handle:
            group = handle[group_name]
            for start in range(0, indices.size, chunk_size):
                chunk = indices[start : start + chunk_size]
                table = _read_observable_batch(
                    group,
                    chunk,
                    energy_min_GeV=energy_min_GeV,
                    energy_max_GeV=energy_max_GeV,
                )
                if table is not None:
                    tables.append(table)
    observables = _concat_observables(tables)
    signature = cache_signature(
        paths,
        split=split,
        max_events=max_events,
        sample_mode=sample_mode,
        stride=stride,
        seed=seed,
        energy_min_GeV=energy_min_GeV,
        energy_max_GeV=energy_max_GeV,
        max_files=max_files,
        max_total_size_bytes=max_total_size_bytes,
    )
    metadata = {
        "version": CACHE_VERSION,
        "label": label,
        "source": str(path_or_glob),
        "signature": signature,
        "files": resolved_files,
        "split": split,
        "max_events": max_events,
        "sample_mode": sample_mode,
        "stride": int(stride),
        "seed": int(seed),
        "chunk_size": int(chunk_size),
        "energy_min_GeV": energy_min_GeV,
        "energy_max_GeV": energy_max_GeV,
        "max_files": max_files,
        "max_total_size_bytes": max_total_size_bytes,
        "total_size_bytes": int(sum(Path(item["path"]).stat().st_size for item in resolved_files)),
        "n_events": int(np.asarray(observables["beam_E_GeV"]).shape[0]),
    }
    output_path = (
        Path(output)
        if output is not None
        else default_cache_path(signature, label=label, cache_dir=cache_dir)
    )
    write_observable_cache(output_path, observables, metadata)
    return CacheResult(output_path=output_path, observables=observables, metadata=metadata)


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def _none_if_missing(value: float | None) -> float | None:
    return None if value is None else float(value)


def build_arg_parser(prog: str | None = None) -> argparse.ArgumentParser:
    resolved_prog = prog or (Path(sys.argv[0]).name if sys.argv and sys.argv[0] else "nutmeg h5-explorer")
    parser = argparse.ArgumentParser(
        prog=resolved_prog,
        description="Compute and cache physics observables from local NUTMEG v2 HDF5 event shards.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            f"  {resolved_prog} describe --path 'path/to/val/*.h5'\n"
            f"  {resolved_prog} cache --path 'path/to/val/*.h5' --max-events 50000 --sample-mode stride"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=False)

    describe = sub.add_parser("describe", help="Describe one local H5 path or glob.")
    describe.add_argument("--path", required=True, help="Local HDF5 file path or glob pattern.")
    describe.add_argument("--split", help="HDF5 split group name (defaults to first available split).")
    describe.add_argument("--max-files", type=int, help="Cap the number of matched files inspected.")
    describe.add_argument("--max-size-gb", type=float, help="Stop adding files after this cumulative size in GB.")
    describe.add_argument(
        "--max-size-bytes", type=int, help="Stop adding files after this cumulative size in bytes."
    )

    cache = sub.add_parser("cache", help="Build a compact observable cache from one local H5 path or glob.")
    cache.add_argument("--path", required=True, help="Local HDF5 file path or glob pattern.")
    cache.add_argument("--split", help="HDF5 split group name (defaults to first available split).")
    cache.add_argument("--output", help="Explicit output .npz cache file path.")
    cache.add_argument("--label", help="Optional label stored in cache metadata and default filename.")
    cache.add_argument(
        "--max-events", type=int, default=50_000, help="Maximum sampled events (default: %(default)s)."
    )
    cache.add_argument(
        "--sample-mode",
        choices=("first", "stride", "random"),
        default="first",
        help="Event sampling strategy (default: %(default)s).",
    )
    cache.add_argument(
        "--stride", type=int, default=10, help="Stride step when --sample-mode stride (default: %(default)s)."
    )
    cache.add_argument(
        "--seed", type=int, default=12345, help="PRNG seed when --sample-mode random (default: %(default)s)."
    )
    cache.add_argument(
        "--chunk-size", type=int, default=16_384, help="HDF5 read chunk size (default: %(default)s)."
    )
    cache.add_argument("--energy-min-GeV", type=float, help="Minimum projectile energy filter in GeV.")
    cache.add_argument("--energy-max-GeV", type=float, help="Maximum projectile energy filter in GeV.")
    cache.add_argument("--max-files", type=int, help="Cap the number of matched files read.")
    cache.add_argument("--max-size-gb", type=float, help="Stop adding files after this cumulative size in GB.")
    cache.add_argument(
        "--max-size-bytes", type=int, help="Stop adding files after this cumulative size in bytes."
    )
    cache.add_argument(
        "--cache-dir", default=str(DEFAULT_CACHE_DIR), help="Directory for output cache files (default: %(default)s)."
    )
    return parser


def _size_limit_from_args(args: argparse.Namespace) -> int | None:
    byte_limit = getattr(args, "max_size_bytes", None)
    gb_limit = getattr(args, "max_size_gb", None)
    if byte_limit is not None and gb_limit is not None:
        raise ValueError("set only one of --max-size-bytes or --max-size-gb")
    if byte_limit is not None:
        return _normalize_limit_size(byte_limit)
    return bytes_from_gb(gb_limit)


def main(argv: Sequence[str] | None = None, *, prog: str | None = None) -> int:
    parser = build_arg_parser(prog=prog)
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0
    if args.command == "describe":
        _print_json(
            describe_h5(
                args.path,
                split=args.split,
                max_files=args.max_files,
                max_total_size_bytes=_size_limit_from_args(args),
            )
        )
        return 0
    if args.command == "cache":
        result = build_observable_cache(
            args.path,
            split=args.split,
            output=args.output,
            label=args.label,
            max_events=args.max_events,
            sample_mode=args.sample_mode,
            stride=args.stride,
            seed=args.seed,
            chunk_size=args.chunk_size,
            energy_min_GeV=_none_if_missing(args.energy_min_GeV),
            energy_max_GeV=_none_if_missing(args.energy_max_GeV),
            max_files=args.max_files,
            max_total_size_bytes=_size_limit_from_args(args),
            cache_dir=args.cache_dir,
        )
        _print_json({"output": str(result.output_path), "metadata": result.metadata})
        return 0
    raise AssertionError(f"unhandled command {args.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
