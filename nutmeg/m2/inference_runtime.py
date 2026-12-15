"""CPU/scheduler thread tuning, chunk/device helpers, and TF32 context managers for M2 inference."""
from __future__ import annotations

import contextlib
import json
import math
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import torch

from .config import load_m2_json_config

DEFAULT_INFERENCE_CHUNK: int = 16384
DEFAULT_A100_40GB_CHUNK: int = 32768
DEFAULT_K_MAX_SLOTS: int = 450_000
DEFAULT_CPU_K_MAX_SLOTS: int = 4096
DEFAULT_CPU_BATCH_SIZE: int = 1024
DEFAULT_SCORE_CHUNK: int = 2048
DEFAULT_MAX_SCORE_SLOTS: int = 131_072
DEFAULT_GEO_VRAM_RESERVE_GIB: float = 8.0
DEFAULT_VM_SYNC_STRIDE: int = 8
DEFAULT_FUSED_INVERSE_MODE: str = "both"

_PROFILE_PATH = Path(__file__).resolve().parents[2] / "configs" / "m2_multichan_inference_defaults.json"


def _parse_cgroup_v2_cpu_max(raw: str) -> Optional[int]:
    """Parse a cgroup v2 ``cpu.max`` line (``quota period``) into an integer core cap."""
    parts = raw.strip().split()
    if len(parts) < 2 or parts[0].lower() == "max":
        return None
    try:
        quota = int(parts[0])
        period = int(parts[1])
    except ValueError:
        return None
    if quota <= 0 or period <= 0:
        return None
    return max(1, int(math.ceil(quota / period)))


def _parse_cgroup_v1_quota(quota_raw: str, period_raw: str) -> Optional[int]:
    """Parse cgroup v1 ``cpu.cfs_quota_us`` and ``cpu.cfs_period_us`` into a core cap."""
    try:
        quota = int(quota_raw.strip())
        period = int(period_raw.strip())
    except ValueError:
        return None
    if quota <= 0 or period <= 0:
        return None
    return max(1, int(math.ceil(quota / period)))


@lru_cache(maxsize=1)
def _linux_effective_cpu_count() -> int:
    """Return the effective CPU budget respecting Linux affinity and cgroup v1/v2 quotas."""
    limits: list[int] = []
    if hasattr(os, "sched_getaffinity"):
        try:
            aff = len(os.sched_getaffinity(0))
            if aff > 0:
                limits.append(aff)
        except OSError:
            pass

    proc_cgroups: list[str] = [""]
    proc_cg_path = Path("/proc/self/cgroup")
    if proc_cg_path.is_file():
        try:
            for line in proc_cg_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                segs = line.split(":", 2)
                if len(segs) == 3:
                    sub = segs[2].strip().lstrip("/")
                    if sub and sub not in proc_cgroups:
                        proc_cgroups.append(sub)
        except OSError:
            pass

    for sub in proc_cgroups:
        cur_dir = Path("/sys/fs/cgroup") / sub if sub else Path("/sys/fs/cgroup")
        while True:
            cpu_max = cur_dir / "cpu.max"
            if cpu_max.is_file():
                try:
                    cap = _parse_cgroup_v2_cpu_max(cpu_max.read_text(encoding="utf-8"))
                    if cap is not None:
                        limits.append(cap)
                except OSError:
                    pass
            if cur_dir == Path("/sys/fs/cgroup") or cur_dir.parent == cur_dir:
                break
            cur_dir = cur_dir.parent

        cur_v1 = Path("/sys/fs/cgroup/cpu") / sub if sub else Path("/sys/fs/cgroup/cpu")
        while True:
            q_file = cur_v1 / "cpu.cfs_quota_us"
            p_file = cur_v1 / "cpu.cfs_period_us"
            if q_file.is_file() and p_file.is_file():
                try:
                    cap_v1 = _parse_cgroup_v1_quota(
                        q_file.read_text(encoding="utf-8"),
                        p_file.read_text(encoding="utf-8"),
                    )
                    if cap_v1 is not None:
                        limits.append(cap_v1)
                except OSError:
                    pass
            if cur_v1 == Path("/sys/fs/cgroup/cpu") or cur_v1.parent == cur_v1:
                break
            cur_v1 = cur_v1.parent

    if not limits:
        return max(1, int(os.cpu_count() or 4))
    return max(1, min(limits))


def _parse_condor_job_ad_cpus(raw: str) -> Optional[int]:
    """Parse ``Cpus`` or ``RequestCpus`` from an HTCondor ``.job.ad`` file."""
    for key in ("Cpus", "RequestCpus"):
        m = re.search(rf"^\s*{key}\s*=\s*\"?(\d+)\"?\s*(?:#.*)?$", raw, flags=re.MULTILINE)
        if m:
            val = int(m.group(1))
            if val > 0:
                return val
    return None


def _scheduler_cpu_limit() -> Optional[int]:
    """Return the batch-scheduler slot CPU cap from HTCondor/Slurm/PBS/LSF metadata, if set."""
    caps: list[int] = []
    job_ad = os.environ.get("_CONDOR_JOB_AD", "").strip()
    if job_ad:
        job_ad_path = Path(job_ad)
        if job_ad_path.is_file():
            try:
                cap = _parse_condor_job_ad_cpus(job_ad_path.read_text(encoding="utf-8", errors="ignore"))
                if cap is not None:
                    caps.append(cap)
            except OSError:
                pass
    for var in ("SLURM_CPUS_PER_TASK", "PBS_NP", "LSB_DJOB_NUMPROC"):
        raw = os.environ.get(var, "").strip()
        if not raw:
            continue
        m = re.match(r"^(\d+)", raw)
        if m:
            val = int(m.group(1))
            if val > 0:
                caps.append(val)
    return min(caps) if caps else None


@lru_cache(maxsize=1)
def _darwin_p_core_count() -> Optional[int]:
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "hw.perflevel0.physicalcpu"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=1.0,
        ).strip()
        p_cores = int(out)
        return p_cores if p_cores > 0 else None
    except Exception:
        return None


def recommended_cpu_threads() -> int:
    """Return an optimal intra-op CPU thread count respecting OMP/cgroup/scheduler/P-core limits."""
    env_threads = os.environ.get("OMP_NUM_THREADS", "").strip()
    if env_threads:
        try:
            return max(1, int(env_threads))
        except ValueError:
            pass
    if sys.platform == "darwin":
        p_cores = _darwin_p_core_count()
        if p_cores is not None:
            return p_cores
    eff_cpus = _linux_effective_cpu_count() if sys.platform.startswith("linux") else int(os.cpu_count() or 4)
    sched_cap = _scheduler_cpu_limit()
    if sched_cap is not None:
        eff_cpus = min(eff_cpus, sched_cap)
    return max(1, min(eff_cpus, 8))


def configure_cpu_inference_threads() -> int:
    """Configure intra-op CPU threads for M2 inference, honoring OMP_NUM_THREADS and cgroups."""
    target = recommended_cpu_threads()
    if int(torch.get_num_threads()) != target:
        torch.set_num_threads(target)
    return int(torch.get_num_threads())


def load_m2_multichan_inference_defaults(path: Optional[Path | str] = None) -> dict[str, Any]:
    """Load the registered ``m2-multichan-inference-v1`` JSON profile (wheel-safe)."""
    if path is not None:
        with Path(path).open("r", encoding="utf-8") as fh:
            return json.load(fh)
    return load_m2_json_config("m2_multichan_inference_defaults.json")


def partition_sorted_k_buckets(
    n_slots: torch.Tensor,
    max_slots: int = DEFAULT_K_MAX_SLOTS,
) -> list[torch.Tensor]:
    """Group row indices by slot count so ``B_b * max_M_b`` stays within ``max_slots``."""
    n = int(n_slots.shape[0])
    if n == 0 or max_slots <= 0:
        return [torch.arange(n, device=n_slots.device, dtype=torch.long)]
    max_m = int(n_slots.max().item())
    if n * max_m <= max_slots:
        return [torch.arange(n, device=n_slots.device, dtype=torch.long)]

    order = torch.argsort(n_slots, stable=True)
    n_sorted = n_slots[order].detach().cpu().tolist()
    buckets: list[torch.Tensor] = []
    start = 0
    while start < n:
        end = start + 1
        cur_max = int(n_sorted[start])
        while end < n:
            nxt_max = max(cur_max, int(n_sorted[end]))
            if (end - start + 1) * nxt_max > max_slots:
                break
            cur_max = nxt_max
            end += 1
        buckets.append(order[start:end])
        start = end
    return buckets


def pad_slot_dim(tensor: torch.Tensor, target_m: int, *, pad_value: Any = 0) -> torch.Tensor:
    """Pad dim=1 of a slot-indexed tensor up to ``target_m``."""
    cur_m = int(tensor.shape[1])
    if cur_m >= target_m:
        return tensor[:, :target_m]
    pad_shape = list(tensor.shape)
    pad_shape[1] = target_m - cur_m
    pad = torch.full(pad_shape, pad_value, dtype=tensor.dtype, device=tensor.device)
    return torch.cat([tensor, pad], dim=1)


def _move_tree_to_device(tree: Any, device: torch.device | str) -> Any:
    if torch.is_tensor(tree):
        return tree if tree.device == torch.device(device) else tree.to(device, non_blocking=True)
    if isinstance(tree, dict):
        return {k: _move_tree_to_device(v, device) for k, v in tree.items()}
    if isinstance(tree, tuple):
        return tuple(_move_tree_to_device(v, device) for v in tree)
    if isinstance(tree, list):
        return [_move_tree_to_device(v, device) for v in tree]
    return tree


def ensure_geo_chunk_on_device(
    r_sub: dict[str, Any],
    phys: dict[str, Any],
    geo: dict[str, Any],
    device: torch.device | str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Return on-device ``(rows, phys, geo)`` without copying GPU-resident chunks."""
    dev = torch.device(device)
    w_t = r_sub.get("W")
    if torch.is_tensor(w_t) and w_t.device == dev:
        return dict(r_sub), phys, geo
    return (
        _move_tree_to_device(r_sub, dev),
        _move_tree_to_device(phys, dev),
        _move_tree_to_device(geo, dev),
    )


def maybe_move_geo_chunk_to_device(
    r_sub: dict[str, Any],
    phys: dict[str, Any],
    geo: dict[str, Any],
    device: torch.device | str,
    *,
    reserve_gib: float = DEFAULT_GEO_VRAM_RESERVE_GIB,
) -> tuple[tuple[dict[str, Any], dict[str, Any], dict[str, Any]], bool]:
    """Move a geometry chunk onto CUDA when free VRAM stays above ``reserve_gib``."""
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return (r_sub, phys, geo), False
    try:
        free_bytes, _ = torch.cuda.mem_get_info(dev)
    except Exception:
        free_bytes, _ = torch.cuda.mem_get_info()
    if int(free_bytes) < int(float(reserve_gib) * float(1024**3)):
        return (r_sub, phys, geo), False
    moved = (
        _move_tree_to_device(r_sub, dev),
        _move_tree_to_device(phys, dev),
        _move_tree_to_device(geo, dev),
    )
    return moved, True


def take_geo_chunks_up_to_events(chunks: list[Any] | tuple[Any, ...], max_events: int) -> list[Any]:
    """Select consecutive chunks covering at least ``max_events`` rows."""
    seq = list(chunks)
    if not seq:
        return []
    target = max(int(max_events), 1)
    out: list[Any] = []
    seen = 0
    for ch in seq:
        out.append(ch)
        seen += int(ch[0]["W"].shape[0])
        if seen >= target:
            break
    return out


@contextlib.contextmanager
def cuda_tf32_ctx(enabled: bool) -> Iterator[None]:
    """Temporarily set CUDA matmul/cuDNN ``allow_tf32`` and restore prior flags on exit."""
    if not torch.cuda.is_available():
        yield
        return
    prev_matmul = bool(torch.backends.cuda.matmul.allow_tf32)
    prev_cudnn = bool(torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = bool(enabled)
    torch.backends.cudnn.allow_tf32 = bool(enabled)
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        torch.backends.cudnn.allow_tf32 = prev_cudnn


@contextlib.contextmanager
def exact_fp32_matmul_ctx() -> Iterator[None]:
    """Guarantee exact FP32 CUDA matmul and PyTorch MHA precision."""
    has_cuda = torch.cuda.is_available()
    has_mha = hasattr(torch.backends, "mha") and hasattr(torch.backends.mha, "get_fastpath_enabled")
    prev_matmul = bool(torch.backends.cuda.matmul.allow_tf32) if has_cuda else False
    prev_cudnn = bool(torch.backends.cudnn.allow_tf32) if has_cuda else False
    prev_mha = bool(torch.backends.mha.get_fastpath_enabled()) if has_mha else False
    if has_cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if has_mha:
        torch.backends.mha.set_fastpath_enabled(False)
    try:
        yield
    finally:
        if has_cuda:
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul
            torch.backends.cudnn.allow_tf32 = prev_cudnn
        if has_mha:
            torch.backends.mha.set_fastpath_enabled(prev_mha)


def tf32_sampling_ctx() -> contextlib.AbstractContextManager[None]:
    """Enable TF32 CUDA matmul/cuDNN inside sampling blocks while preserving caller precision."""
    return cuda_tf32_ctx(True)


def _enable_cuda_tf32(device: Optional[torch.device]) -> None:
    if device is None or device.type == "cuda":
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True


__all__ = [
    "DEFAULT_A100_40GB_CHUNK",
    "DEFAULT_CPU_BATCH_SIZE",
    "DEFAULT_CPU_K_MAX_SLOTS",
    "DEFAULT_FUSED_INVERSE_MODE",
    "DEFAULT_GEO_VRAM_RESERVE_GIB",
    "DEFAULT_INFERENCE_CHUNK",
    "DEFAULT_K_MAX_SLOTS",
    "DEFAULT_MAX_SCORE_SLOTS",
    "DEFAULT_SCORE_CHUNK",
    "DEFAULT_VM_SYNC_STRIDE",
    "_enable_cuda_tf32",
    "_linux_effective_cpu_count",
    "_parse_cgroup_v1_quota",
    "_parse_cgroup_v2_cpu_max",
    "_parse_condor_job_ad_cpus",
    "_scheduler_cpu_limit",
    "configure_cpu_inference_threads",
    "cuda_tf32_ctx",
    "ensure_geo_chunk_on_device",
    "exact_fp32_matmul_ctx",
    "load_m2_multichan_inference_defaults",
    "maybe_move_geo_chunk_to_device",
    "pad_slot_dim",
    "partition_sorted_k_buckets",
    "recommended_cpu_threads",
    "take_geo_chunks_up_to_events",
    "tf32_sampling_ctx",
]
