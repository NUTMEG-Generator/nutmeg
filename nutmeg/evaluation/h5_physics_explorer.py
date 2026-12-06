from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import shlex
import subprocess
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import h5py
import numpy as np

from nutmeg.evaluation.observables import (
    _projectile_energy_from_initial_arrays,
    observables_from_arrays,
)

CACHE_VERSION = "nutmeg_h5_physics_explorer_v2_missing_tki"
DEFAULT_CACHE_DIR = Path("artifacts/notebook_h5_cache")
DEFAULT_LXPLUS_HOST = "lxplus.cern.ch"
DEFAULT_LXPLUS_REPO = Path(".")
DEFAULT_LXPLUS_VENV = DEFAULT_LXPLUS_REPO / ".venv-lxplus-gpu"
DEFAULT_REMOTE_CACHE_DIR = DEFAULT_LXPLUS_REPO / DEFAULT_CACHE_DIR / "remote"


@dataclass(frozen=True)
class CacheResult:
    output_path: Path | None
    observables: dict[str, np.ndarray]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class RemoteCacheCommands:
    ssh_command: tuple[str, ...]
    scp_command: tuple[str, ...]
    remote_output: str
    local_output: Path

    @property
    def ssh_shell(self) -> str:
        return " ".join(shlex.quote(part) for part in self.ssh_command)

    @property
    def scp_shell(self) -> str:
        return " ".join(shlex.quote(part) for part in self.scp_command)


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


def _apply_manifest_limits(
    rows: Sequence[dict[str, Any]],
    *,
    max_files: int | None = None,
    max_total_size_bytes: int | None = None,
) -> list[dict[str, Any]]:
    max_files = _normalize_limit_count(max_files)
    max_total_size_bytes = _normalize_limit_size(max_total_size_bytes)
    limited = list(rows)
    if max_files is not None:
        limited = limited[:max_files]
    if max_total_size_bytes is None:
        return limited
    selected: list[dict[str, Any]] = []
    total = 0
    for row in limited:
        size = int(row["size"])
        if total + size > max_total_size_bytes:
            if not selected:
                raise ValueError(
                    f"{row['path']} is {size} bytes, exceeding max_total_size_bytes={max_total_size_bytes}"
                )
            break
        selected.append(dict(row))
        total += size
    if not selected:
        raise ValueError(f"file limits selected zero files from {len(rows)} candidate(s)")
    return selected


def _remote_glob_manifest(pattern: str, *, ssh_host: str = DEFAULT_LXPLUS_HOST) -> list[dict[str, Any]]:
    script = (
        "import glob,json,os,sys;"
        "rows=[{'path':p,'size':os.path.getsize(p)} for p in sorted(glob.glob(sys.argv[1])) if os.path.isfile(p)];"
        "print(json.dumps(rows))"
    )
    command = f"python3 -c {shlex.quote(script)} {shlex.quote(pattern)}"
    result = subprocess.run(
        ["ssh", ssh_host, command],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    rows = json.loads(result.stdout or "[]")
    if not rows:
        raise FileNotFoundError(f"no remote H5 files matched {pattern!r} on {ssh_host}")
    return rows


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


def default_cache_path(signature: str, *, label: str | None = None, cache_dir: str | Path = DEFAULT_CACHE_DIR) -> Path:
    prefix = "".join(char if char.isalnum() or char in "-_" else "_" for char in str(label or "observables")).strip("_")
    prefix = prefix or "observables"
    return Path(cache_dir) / "derived" / f"{prefix}_{signature[:16]}.npz"


def write_observable_cache(path: str | Path, observables: dict[str, np.ndarray], metadata: dict[str, Any]) -> Path:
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
    plan = plan_event_indices(paths, split, max_events=max_events, sample_mode=sample_mode, stride=stride, seed=seed)
    tables: list[dict[str, np.ndarray]] = []
    resolved_files = []
    chunk_size = max(int(chunk_size), 1)
    for path in paths:
        if path not in plan:
            continue
        group_name = resolve_split(path, split)
        indices = np.asarray(plan[path], dtype=np.int64)
        resolved_files.append({"path": str(path), "split": group_name, "selected_before_filter": int(indices.size)})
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
    output_path = Path(output) if output is not None else default_cache_path(signature, label=label, cache_dir=cache_dir)
    write_observable_cache(output_path, observables, metadata)
    return CacheResult(output_path=output_path, observables=observables, metadata=metadata)


def local_raw_cache_path(remote_path: str | Path, *, cache_dir: str | Path = DEFAULT_CACHE_DIR) -> Path:
    remote = str(remote_path)
    digest = hashlib.sha1(remote.encode("utf-8")).hexdigest()[:12]
    basename = Path(remote).name or "remote.h5"
    return Path(cache_dir) / "raw" / f"{digest}_{basename}"


def ensure_local_h5(
    remote_path: str | Path,
    *,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    ssh_host: str = DEFAULT_LXPLUS_HOST,
    pull: bool = False,
    max_total_size_bytes: int | None = None,
    progress_fn: Callable[..., None] | None = None,
) -> Path:
    remote = str(remote_path)
    local_candidate = Path(remote).expanduser()
    if local_candidate.exists():
        _apply_file_limits([local_candidate], max_total_size_bytes=max_total_size_bytes)
        return local_candidate
    target = local_raw_cache_path(remote, cache_dir=cache_dir)
    if target.exists():
        _apply_file_limits([target], max_total_size_bytes=max_total_size_bytes)
        return target
    if not pull:
        raise FileNotFoundError(f"{remote} is not local and cached copy does not exist: {target}")
    max_total_size_bytes = _normalize_limit_size(max_total_size_bytes)
    remote_size: int | None = None
    if max_total_size_bytes is not None:
        stat = subprocess.run(
            ["ssh", ssh_host, "stat", "-c", "%s", remote],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
        )
        remote_size = int(stat.stdout.strip())
        if remote_size > max_total_size_bytes:
            raise ValueError(f"{remote} is {remote_size} bytes, exceeding max_total_size_bytes={max_total_size_bytes}")
    if progress_fn is not None:
        progress_fn("file_pull_start", path=remote, local=str(target), idx=1, total=1, size_bytes=remote_size or 0)
    t0 = time.monotonic()
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["scp", "-p", f"{ssh_host}:{remote}", str(target)], check=True)
    elapsed = time.monotonic() - t0
    if progress_fn is not None:
        progress_fn("file_pull_done", path=remote, local=str(target), idx=1, total=1, elapsed_s=elapsed, size_bytes=remote_size or 0)
    return target


def ensure_local_h5_set(
    path_or_glob: str | Path | Sequence[str | Path],
    *,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    ssh_host: str = DEFAULT_LXPLUS_HOST,
    pull: bool = False,
    max_files: int | None = None,
    max_total_size_bytes: int | None = None,
    progress_fn: Callable[..., None] | None = None,
) -> list[Path]:
    if isinstance(path_or_glob, (list, tuple)):
        local_paths = expand_h5_paths(path_or_glob, max_files=max_files, max_total_size_bytes=max_total_size_bytes)
        return local_paths
    text = str(path_or_glob)
    local_matches = glob.glob(text) if any(char in text for char in "*?[]") else []
    local_candidate = Path(text).expanduser()
    if local_matches or local_candidate.exists():
        return expand_h5_paths(text, max_files=max_files, max_total_size_bytes=max_total_size_bytes)
    if any(char in text for char in "*?[]"):
        if progress_fn is not None:
            progress_fn("manifest_start", pattern=text, ssh_host=ssh_host)
        rows = _apply_manifest_limits(
            _remote_glob_manifest(text, ssh_host=ssh_host),
            max_files=max_files,
            max_total_size_bytes=max_total_size_bytes,
        )
        if progress_fn is not None:
            progress_fn("manifest_done", n_files=len(rows), total_bytes=sum(r["size"] for r in rows))
        local_paths = [local_raw_cache_path(row["path"], cache_dir=cache_dir) for row in rows]
        missing_set = {str(local) for row, local in zip(rows, local_paths) if not local.exists()}
        if missing_set and not pull:
            missing_text = ", ".join(row["path"] for row, local in zip(rows, local_paths) if str(local) in missing_set)[:200]
            raise FileNotFoundError(f"cached copies missing for remote H5 path(s): {missing_text}")
        n_total = len(local_paths)
        for idx, (row, local) in enumerate(zip(rows, local_paths), start=1):
            if str(local) not in missing_set:
                if progress_fn is not None:
                    progress_fn("file_skip", path=row["path"], local=str(local), idx=idx, total=n_total, size_bytes=row["size"])
            else:
                if progress_fn is not None:
                    progress_fn("file_pull_start", path=row["path"], local=str(local), idx=idx, total=n_total, size_bytes=row["size"])
                t0 = time.monotonic()
                local.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(["scp", "-p", f"{ssh_host}:{row['path']}", str(local)], check=True)
                elapsed = time.monotonic() - t0
                if progress_fn is not None:
                    progress_fn("file_pull_done", path=row["path"], local=str(local), idx=idx, total=n_total, elapsed_s=elapsed, size_bytes=row["size"])
        return local_paths
    path = ensure_local_h5(
        text,
        cache_dir=cache_dir,
        ssh_host=ssh_host,
        pull=pull,
        max_total_size_bytes=max_total_size_bytes,
        progress_fn=progress_fn,
    )
    return _apply_file_limits([path], max_files=max_files, max_total_size_bytes=max_total_size_bytes)


def build_remote_cache_commands(
    remote_path: str | Path,
    *,
    split: str | None = None,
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
    ssh_host: str = DEFAULT_LXPLUS_HOST,
    remote_repo: str | Path = DEFAULT_LXPLUS_REPO,
    remote_venv: str | Path = DEFAULT_LXPLUS_VENV,
    remote_cache_dir: str | Path = DEFAULT_REMOTE_CACHE_DIR,
    local_cache_dir: str | Path = DEFAULT_CACHE_DIR,
) -> RemoteCacheCommands:
    remote = str(remote_path)
    remote_repo_path = Path(remote_repo)
    remote_venv_path = Path(remote_venv)
    remote_label = label or Path(remote).stem
    remote_payload = {
        "version": CACHE_VERSION,
        "remote_path": remote,
        "split": split,
        "label": remote_label,
        "max_events": max_events,
        "sample_mode": sample_mode,
        "stride": int(stride),
        "seed": int(seed),
        "chunk_size": int(chunk_size),
        "energy_min_GeV": energy_min_GeV,
        "energy_max_GeV": energy_max_GeV,
        "max_files": max_files,
        "max_total_size_bytes": max_total_size_bytes,
    }
    digest = hashlib.sha1(json.dumps(remote_payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    safe_label = "".join(char if char.isalnum() or char in "-_" else "_" for char in remote_label).strip("_") or "remote"
    remote_output = Path(remote_cache_dir) / f"{safe_label}_{digest}.npz"
    local_output = Path(local_cache_dir) / "remote" / remote_output.name
    cache_args = [
        "python",
        "-m",
        "nutmeg.evaluation.h5_physics_explorer",
        "cache",
        "--path",
        remote,
        "--output",
        str(remote_output),
        "--label",
        remote_label,
        "--sample-mode",
        sample_mode,
        "--stride",
        str(int(stride)),
        "--seed",
        str(int(seed)),
        "--chunk-size",
        str(int(chunk_size)),
    ]
    if split:
        cache_args.extend(["--split", split])
    if max_events is not None:
        cache_args.extend(["--max-events", str(int(max_events))])
    if energy_min_GeV is not None:
        cache_args.extend(["--energy-min-GeV", str(float(energy_min_GeV))])
    if energy_max_GeV is not None:
        cache_args.extend(["--energy-max-GeV", str(float(energy_max_GeV))])
    if max_files is not None:
        cache_args.extend(["--max-files", str(int(max_files))])
    if max_total_size_bytes is not None:
        cache_args.extend(["--max-size-bytes", str(int(max_total_size_bytes))])
    remote_command = (
        f"cd {shlex.quote(str(remote_repo_path))} && "
        f"source {shlex.quote(str(remote_venv_path / 'bin' / 'activate'))} && "
        f"mkdir -p {shlex.quote(str(remote_output.parent))} && "
        + " ".join(shlex.quote(part) for part in cache_args)
    )
    return RemoteCacheCommands(
        ssh_command=("ssh", ssh_host, remote_command),
        scp_command=("scp", "-p", f"{ssh_host}:{remote_output}", str(local_output)),
        remote_output=str(remote_output),
        local_output=local_output,
    )


def run_remote_cache_query(*args: Any, dry_run: bool = False, **kwargs: Any) -> RemoteCacheCommands:
    commands = build_remote_cache_commands(*args, **kwargs)
    if dry_run:
        return commands
    commands.local_output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(list(commands.ssh_command), check=True)
    subprocess.run(list(commands.scp_command), check=True)
    return commands


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def _none_if_missing(value: float | None) -> float | None:
    return None if value is None else float(value)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Explore converted GENIE HDF5 physics content cheaply.")
    sub = parser.add_subparsers(dest="command", required=True)

    describe = sub.add_parser("describe", help="Describe one local H5 path or glob.")
    describe.add_argument("--path", required=True)
    describe.add_argument("--split")
    describe.add_argument("--max-files", type=int)
    describe.add_argument("--max-size-gb", type=float)
    describe.add_argument("--max-size-bytes", type=int)

    cache = sub.add_parser("cache", help="Build a compact observable cache from one local H5 path or glob.")
    cache.add_argument("--path", required=True)
    cache.add_argument("--split")
    cache.add_argument("--output")
    cache.add_argument("--label")
    cache.add_argument("--max-events", type=int, default=50_000)
    cache.add_argument("--sample-mode", choices=("first", "stride", "random"), default="first")
    cache.add_argument("--stride", type=int, default=10)
    cache.add_argument("--seed", type=int, default=12345)
    cache.add_argument("--chunk-size", type=int, default=16_384)
    cache.add_argument("--energy-min-GeV", type=float)
    cache.add_argument("--energy-max-GeV", type=float)
    cache.add_argument("--max-files", type=int)
    cache.add_argument("--max-size-gb", type=float)
    cache.add_argument("--max-size-bytes", type=int)
    cache.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))

    remote = sub.add_parser("remote-command", help="Print the SSH/SCP commands for a bounded LXPLUS observable query.")
    remote.add_argument("--path", required=True)
    remote.add_argument("--split")
    remote.add_argument("--label")
    remote.add_argument("--max-events", type=int, default=50_000)
    remote.add_argument("--sample-mode", choices=("first", "stride", "random"), default="first")
    remote.add_argument("--stride", type=int, default=10)
    remote.add_argument("--seed", type=int, default=12345)
    remote.add_argument("--chunk-size", type=int, default=16_384)
    remote.add_argument("--energy-min-GeV", type=float)
    remote.add_argument("--energy-max-GeV", type=float)
    remote.add_argument("--max-files", type=int)
    remote.add_argument("--max-size-gb", type=float)
    remote.add_argument("--max-size-bytes", type=int)
    remote.add_argument("--ssh-host", default=DEFAULT_LXPLUS_HOST)

    return parser


def _size_limit_from_args(args: argparse.Namespace) -> int | None:
    byte_limit = getattr(args, "max_size_bytes", None)
    gb_limit = getattr(args, "max_size_gb", None)
    if byte_limit is not None and gb_limit is not None:
        raise ValueError("set only one of --max-size-bytes or --max-size-gb")
    if byte_limit is not None:
        return _normalize_limit_size(byte_limit)
    return bytes_from_gb(gb_limit)


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.command == "describe":
        _print_json(
            describe_h5(
                args.path,
                split=args.split,
                max_files=args.max_files,
                max_total_size_bytes=_size_limit_from_args(args),
            )
        )
        return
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
        return
    if args.command == "remote-command":
        commands = build_remote_cache_commands(
            args.path,
            split=args.split,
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
            ssh_host=args.ssh_host,
        )
        _print_json(
            {
                "ssh": commands.ssh_shell,
                "scp": commands.scp_shell,
                "remote_output": commands.remote_output,
                "local_output": str(commands.local_output),
            }
        )
        return
    raise AssertionError(f"unhandled command {args.command!r}")


if __name__ == "__main__":
    main()
