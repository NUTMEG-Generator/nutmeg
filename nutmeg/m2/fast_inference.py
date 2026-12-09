"""Fast inference helpers and default configuration for multi-channel M2."""

from __future__ import annotations

import contextlib
import inspect
import json
import math
import os
import re
import subprocess
import sys
import types
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator, Optional

import torch
import torch.nn as nn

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

_PROFILE_PATH = (
    Path(__file__).resolve().parents[2]
    / "configs"
    / "m2_multichan_inference_defaults.json"
)

_FAST91_INSTALLED: bool = False
_VM91_STRIDE: Optional[int] = None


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
        base_v2 = Path("/sys/fs/cgroup") / sub if sub else Path("/sys/fs/cgroup")
        cur_dir = base_v2
        # Walk up to /sys/fs/cgroup so parent slice quotas are also honored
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

        base_v1 = Path("/sys/fs/cgroup/cpu") / sub if sub else Path("/sys/fs/cgroup/cpu")
        cur_v1 = base_v1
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


def load_m2_multichan_inference_defaults(
    path: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Load the registered m2-multichan-inference-v1 defaults JSON profile."""
    target = Path(path) if path is not None else _PROFILE_PATH
    with target.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def partition_sorted_k_buckets(
    n_slots: torch.Tensor,
    max_slots: int = DEFAULT_K_MAX_SLOTS,
) -> list[torch.Tensor]:
    """Group row indices by slot count so B_b * max_M_b stays within max_slots."""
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
    """Pad dim=1 of a slot-indexed tensor up to target_m."""
    cur_m = int(tensor.shape[1])
    if cur_m >= target_m:
        return tensor[:, :target_m]
    pad_shape = list(tensor.shape)
    pad_shape[1] = target_m - cur_m
    pad = torch.full(pad_shape, pad_value, dtype=tensor.dtype, device=tensor.device)
    return torch.cat([tensor, pad], dim=1)


def _move_tree_to_device(tree: Any, device: torch.device | str) -> Any:
    """Move a nested dict/tuple/list of tensors onto ``device`` (non-blocking)."""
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
    """Return on-device ``(rows, phys, geo)`` without copying GPU-resident chunks or mutating cached ``r_sub``."""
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
    """Move a geometry chunk onto CUDA when free VRAM stays above ``reserve_gib``; else leave on CPU."""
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
    """Select consecutive chunks covering at least ``max_events`` rows (always >=1 chunk if non-empty)."""
    seq = list(chunks)
    if not seq:
        return []
    target = max(int(max_events), 1)
    out: list[Any] = []
    seen = 0
    for ch in seq:
        out.append(ch)
        r_sub = ch[0]
        seen += int(r_sub["W"].shape[0])
        if seen >= target:
            break
    return out


def sample_k_bucketed_multichan(
    k_model: torch.nn.Module,
    k_trainer: Any,
    context_mod: torch.nn.Module,
    zmap: Any,
    channel: str,
    tbl: Any,
    phys_d: dict[str, torch.Tensor],
    n_slots: torch.Tensor,
    proxy_tbl: torch.Tensor,
    *,
    device: torch.device | str,
    seed_base: int,
    slot_keys: tuple[str, ...] | list[str],
    max_slots: int = DEFAULT_K_MAX_SLOTS,
    nan_safe_ctx: Any = None,
    allow_tf32_sampling: bool = True,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, dict[str, Any], int]:
    """Run ``k.sample`` with length-sorted slot buckets and scatter back into exact original row order."""
    from contextlib import nullcontext

    from .kinematics import pack_k_encoded

    dev = torch.device(device)
    bsz = int(n_slots.shape[0])
    m_chunk = int(n_slots.max().item())
    buckets = partition_sorted_k_buckets(n_slots, max_slots=int(max_slots))

    def _trim_slots(src: dict[str, torch.Tensor], m_lim: int) -> dict[str, torch.Tensor]:
        out = dict(src)
        for sk in slot_keys:
            t = out.get(sk)
            if torch.is_tensor(t) and t.ndim >= 2 and t.shape[1] >= m_lim:
                out[sk] = t[:, :m_lim].contiguous()
        return out

    tf32_ctx = tf32_sampling_ctx() if (allow_tf32_sampling and dev.type == "cuda") else nullcontext()

    if len(buckets) <= 1:
        phys_m = _trim_slots(phys_d, m_chunk)
        physical_cls = phys_m["classes"].long()
        bt_proxy = dict(phys_m, classes=proxy_tbl[physical_cls].to(phys_m["classes"].dtype))
        enc = pack_k_encoded(context_mod(channel, tbl, phys_m), phys_m, zmap)
        g_k = [torch.Generator(device=dev).manual_seed(int(seed_base) + i) for i in range(3)]
        chart = k_trainer.C.chart(bt_proxy, m_chunk)
        with tf32_ctx, (nan_safe_ctx() if nan_safe_ctx is not None else nullcontext()):
            p_cm, st = k_model.sample(enc, chart, g_k[0], g_k[1], gen_c63=g_k[2])
        return phys_m, p_cm, st, m_chunk

    phys_m = _trim_slots(phys_d, m_chunk)
    p_cm_out: Optional[torch.Tensor] = None
    st_out: dict[str, Any] = {}

    with tf32_ctx, (nan_safe_ctx() if nan_safe_ctx is not None else nullcontext()):
        for bi, idx_b in enumerate(buckets):
            idx_b = idx_b.to(device=dev, dtype=torch.long)
            sub_b = {
                k: (v.index_select(0, idx_b) if torch.is_tensor(v) and v.ndim >= 1 and int(v.shape[0]) == bsz else v)
                for k, v in phys_m.items()
            }
            m_b = int(n_slots.index_select(0, idx_b).max().item())
            phys_b = _trim_slots(sub_b, m_b)
            cls_b = phys_b["classes"].long()
            bt_proxy_b = dict(phys_b, classes=proxy_tbl[cls_b].to(phys_b["classes"].dtype))
            enc_b = pack_k_encoded(context_mod(channel, tbl, phys_b), phys_b, zmap)
            g_k = [torch.Generator(device=dev).manual_seed(int(seed_base) + bi * 997 + i) for i in range(3)]
            chart_b = k_trainer.C.chart(bt_proxy_b, m_b)
            p_cm_b, st_b = k_model.sample(enc_b, chart_b, g_k[0], g_k[1], gen_c63=g_k[2])

            if p_cm_out is None:
                p_cm_out = torch.zeros((bsz, m_chunk, *p_cm_b.shape[2:]), dtype=p_cm_b.dtype, device=dev)
            p_cm_out[idx_b, :m_b] = p_cm_b

            for sk, sv in st_b.items():
                if not torch.is_tensor(sv):
                    st_out.setdefault(sk, sv)
                    continue
                if sk == "c63_perm":
                    if sk not in st_out:
                        st_out[sk] = (
                            torch.arange(m_chunk, device=dev, dtype=sv.dtype)
                            .unsqueeze(0)
                            .expand(bsz, m_chunk)
                            .clone()
                        )
                    st_out[sk][idx_b, :m_b] = sv
                elif sk == "c63_cls":
                    if sk not in st_out:
                        st_out[sk] = torch.zeros((bsz, m_chunk), dtype=sv.dtype, device=dev)
                    st_out[sk][idx_b, :m_b] = sv
                elif sv.ndim == 1 and int(sv.shape[0]) == int(idx_b.shape[0]):
                    if sk not in st_out:
                        st_out[sk] = torch.zeros((bsz,), dtype=sv.dtype, device=dev)
                    st_out[sk][idx_b] = sv
                elif sv.ndim >= 2 and int(sv.shape[0]) == int(idx_b.shape[0]):
                    tail_shape = list(sv.shape[1:])
                    if int(sv.shape[1]) == m_b and m_b != m_chunk:
                        tail_shape[0] = m_chunk
                    if sk not in st_out:
                        st_out[sk] = torch.zeros((bsz, *tail_shape), dtype=sv.dtype, device=dev)
                    if int(sv.shape[1]) == m_b:
                        st_out[sk][idx_b, :m_b] = sv
                    else:
                        st_out[sk][idx_b] = sv

    assert p_cm_out is not None
    return phys_m, p_cm_out, st_out, m_chunk


@contextlib.contextmanager
def cuda_tf32_ctx(enabled: bool) -> Iterator[None]:
    """Temporarily set CUDA matmul/cuDNN ``allow_tf32`` and always restore prior flags on exit."""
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
    """Guarantee exact FP32 CUDA matmul and PyTorch MHA precision (no TF32, no C++ MHA fastpath)."""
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
    """Enable TF32 CUDA matmul/cuDNN inside sampling blocks while preserving caller precision outside."""
    return cuda_tf32_ctx(True)


def _enable_cuda_tf32(device: Optional[torch.device]) -> None:
    if device is None or device.type == "cuda":
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True


def _load_sibling_uq_fast_module(module_name: str, file_name: str):
    import importlib.util
    import sys

    cached = sys.modules.get(module_name)
    if cached is not None:
        return cached
    path = Path(__file__).resolve().parents[1] / "uq" / file_name
    if not path.is_file():
        raise ImportError(f"Missing sibling uq module: {path}")
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _import_fast_uq_modules():
    try:
        from nutmeg.uq.fast_c_sample import install_fast_c_sample
        from nutmeg.uq.fast_uq_sampler import (
            install_fused_inverse,
            install_vm_strided_sync,
        )
        return install_fast_c_sample, install_fused_inverse, install_vm_strided_sync
    except ImportError:
        pass
    try:
        from uq_fast.fast_c_sample import install_fast_c_sample
        from uq_fast.fast_uq_sampler import (
            install_fused_inverse,
            install_vm_strided_sync,
        )
        return install_fast_c_sample, install_fused_inverse, install_vm_strided_sync
    except ImportError:
        pass
    c_mod = _load_sibling_uq_fast_module("_m2_uq_fast_c_sample", "fast_c_sample.py")
    k_mod = _load_sibling_uq_fast_module("_m2_uq_fast_uq_sampler", "fast_uq_sampler.py")
    return c_mod.install_fast_c_sample, k_mod.install_fused_inverse, k_mod.install_vm_strided_sync


def install_fast_m2_k_sample(
    device: Optional[torch.device] = None,
    *,
    vm_sync_stride: int = DEFAULT_VM_SYNC_STRIDE,
    fused_inverse_mode: str = DEFAULT_FUSED_INVERSE_MODE,
    allow_tf32: bool = True,
) -> None:
    """Install fast inverse chart91 + strided VM sync for CUDA, CPU, or hybrid MPS."""
    global _FAST91_INSTALLED, _VM91_STRIDE

    is_cuda = device is None or device.type == "cuda"
    _, install_fused_inverse, install_vm_strided_sync = _import_fast_uq_modules()

    if not is_cuda:
        import chart91

        chart91.select_inverse_implementation("reuse")
        if _VM91_STRIDE != int(vm_sync_stride):
            install_vm_strided_sync(int(vm_sync_stride))
            _VM91_STRIDE = int(vm_sync_stride)
        return

    if allow_tf32:
        _enable_cuda_tf32(device)

    if not _FAST91_INSTALLED:
        install_fused_inverse(fused_inverse_mode)
        _FAST91_INSTALLED = True
    if _VM91_STRIDE != int(vm_sync_stride):
        install_vm_strided_sync(int(vm_sync_stride))
        _VM91_STRIDE = int(vm_sync_stride)


def _wrap_fast_c_canonical_sample(c_model: torch.nn.Module, unified_catalog: dict[str, Any], fast_sample, *, use_tf32_ctx: bool):
    from .kinematics import canonicalize_closure_slot

    def fast_multi_canonical_sample(self_c, init, generator=None, free_s=False):
        samp_ctx = tf32_sampling_ctx() if use_tf32_ctx else contextlib.nullcontext()
        with samp_ctx:
            out = fast_sample(init, generator=generator, free_s=free_s)
        tbl = self_c.tables()
        cls = out["classes"]
        n = out["n"].clone()
        B, M = cls.shape
        if B > 0 and M > 0:
            ar = torch.arange(B, device=cls.device)
            if not tbl.free and tbl.allow_null_residual:
                has_pos = n > 0
                last_pos = (n - 1).clamp_min(0).clamp_max(M - 1)
                is_null = has_pos & (cls[ar, last_pos] == 0)
                n = torch.where(is_null, (n - 1).clamp_min(0), n)
            sm = torch.arange(M, device=cls.device)[None] < n[:, None]
            cls_clean = torch.where(sm, cls.clamp_min(0), torch.zeros_like(cls))
            cls_canon, _ = canonicalize_closure_slot(cls_clean, sm, unified_catalog)
            out["classes"] = torch.where(sm, cls_canon, torch.full_like(cls_canon, -1))
            out["n"] = n
        return out

    c_model.sample = types.MethodType(fast_multi_canonical_sample, c_model)
    c_model._m2_fast_c_sample_installed = True


def install_fast_m2_c_sample(
    c_model: torch.nn.Module,
    unified_catalog: dict[str, Any],
    *,
    device: Optional[torch.device] = None,
    allow_tf32_sampling: bool = True,
) -> bool:
    """Install cached compact fast composition sampling while preserving M2 canonicalization."""
    if device is not None and device.type not in ("cuda", "cpu"):
        return False
    if getattr(c_model, "_m2_fast_c_sample_installed", False):
        return False
    tr = getattr(c_model, "tr", None)
    if tr is None or not hasattr(tr, "layers"):
        return False

    install_fast_c_sample, _, _ = _import_fast_uq_modules()
    install_fast_c_sample(SimpleNamespace(c=c_model))
    fast_sample = c_model.sample
    use_tf32 = bool(allow_tf32_sampling and (device is None or device.type == "cuda"))
    _wrap_fast_c_canonical_sample(c_model, unified_catalog, fast_sample, use_tf32_ctx=use_tf32)
    return True


def install_mps_hybrid_inference(
    c_model: torch.nn.Module,
    k_model: Optional[torch.nn.Module],
    unified_catalog: dict[str, Any],
) -> bool:
    """Run C and K neural networks on Apple Silicon MPS while keeping FP64 tables/closure on CPU."""
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise RuntimeError("MPS device requested, but torch.backends.mps.is_available() is False.")
    if getattr(c_model, "_m2_mps_hybrid_installed", False):
        return False

    import math

    import lb67
    import torch.nn.functional as F

    from .kinematics import canonicalize_closure_slot

    mps = torch.device("mps")
    cpu = torch.device("cpu")

    # Move C sampling NN weights to MPS; keep completion tables, label_map, zp_inj, rate_head on CPU.
    for name in ("cls", "role", "eos", "pos", "cond", "s_in", "feat", "tr", "norm", "head", "mode_head", "s_head"):
        mod = getattr(c_model, name, None)
        if mod is not None:
            mod.to(mps)
    for buf_name in ("init_cls", "causal"):
        if hasattr(c_model, buf_name):
            setattr(c_model, buf_name, getattr(c_model, buf_name).to(mps))

    if getattr(c_model, "zp", False) and not getattr(c_model, "_m2_mps_zp_wrapped", False):
        def mps_zp_call(self_c, init, fn, scoring=False):
            from zp import install as ZI

            zm = self_c.__dict__["_zp_map"]
            if "zp_world" not in init:
                return fn()
            p = ZI.pack(init, zm).to(cpu)
            zc = self_c.zp_inj(ZI.z_of_payload(zm, p).float()).to(mps)
            saved = {kk: self_c.__dict__.get(kk) for kk in ("_zp_now", "_zp_sfac")}
            self_c.__dict__["_zp_now"] = zc
            self_c.__dict__["_zp_sfac"] = init["zp_sfac"].to(cpu).double() if (scoring and "zp_sfac" in init) else None
            try:
                return fn()
            finally:
                for kk, vv in saved.items():
                    if vv is None:
                        self_c.__dict__.pop(kk, None)
                    else:
                        self_c.__dict__[kk] = vv

        c_model._zp_call = types.MethodType(mps_zp_call, c_model)
        c_model._m2_mps_zp_wrapped = True

    def _tr_layer_step(layer, x: torch.Tensor, kv: tuple[torch.Tensor, torch.Tensor] | None, *, is_causal: bool):
        attn = layer.self_attn
        B, T, d = x.shape
        H = attn.num_heads
        dh = d // H
        h1 = layer.norm1(x)
        qkv = F.linear(h1, attn.in_proj_weight, attn.in_proj_bias)
        q, k_t, v = qkv.view(B, T, 3, H, dh).unbind(2)
        q = q.transpose(1, 2)
        k_t = k_t.transpose(1, 2)
        v = v.transpose(1, 2)
        if kv is not None:
            k_t = torch.cat((kv[0], k_t), dim=2)
            v = torch.cat((kv[1], v), dim=2)
        a = F.scaled_dot_product_attention(q, k_t, v, is_causal=(is_causal and kv is None and T > 1))
        a_out = attn.out_proj(a.transpose(1, 2).reshape(B, T, d))
        x = x + a_out
        x = x + layer.linear2(layer.activation(layer.linear1(layer.norm2(x))))
        return x, (k_t, v)

    def _tr_cached_forward(tr, norm, x: torch.Tensor, caches: list | None):
        new_caches = []
        if caches is None:
            for layer in tr.layers:
                x, kv = _tr_layer_step(layer, x, None, is_causal=True)
                new_caches.append(kv)
        else:
            for layer, kv_prev in zip(tr.layers, caches):
                x, kv = _tr_layer_step(layer, x, kv_prev, is_causal=True)
                new_caches.append(kv)
        return norm(x), new_caches

    def _compact_caches(caches: list, keep_idx: torch.Tensor) -> list:
        return [(k_t.index_select(0, keep_idx), v.index_select(0, keep_idx)) for k_t, v in caches]

    @torch.no_grad()
    def mps_c_sample_inner(self_c, init, generator=None, free_s=False):
        if free_s:
            raise ValueError("Hybrid MPS C sampler supports fixed-s sampling (free_s=False) only.")
        LB = self_c.tables()
        init_cpu = {kk: vv.to(cpu) for kk, vv in init.items()}
        cls_i_cpu, m_cpu, X0_cpu = self_c.initial(init_cpu)
        B = len(cls_i_cpu)
        zc = self_c.__dict__.get("_zp_now")
        zc_mps = zc.to(mps) if zc is not None else None

        pos_weight = self_c.pos.weight
        role0 = self_c.role.weight[0]
        role1 = self_c.role.weight[1]
        eos_emb = self_c.eos.weight[0]

        cls_i_mps = cls_i_cpu.to(mps)
        s_cpu = init_cpu["s"].double()
        W_cpu = init_cpu["W"].double()
        E_cpu = LB.energy(W_cpu)

        cf_cpu = self_c.cond_features(s_cpu, m_cpu[:, 0], m_cpu[:, 1])
        cf_mps = cf_cpu.to(mps)
        e_mps = self_c.cls(cls_i_mps) + role0
        prefix_mps = torch.cat((e_mps, self_c.s_in(cf_mps)[:, None]), dim=1)
        if zc_mps is not None:
            prefix_mps = prefix_mps + zc_mps[:, None].to(prefix_mps.dtype)
        cond_a = self_c.cond(cf_mps)

        alive = torch.arange(B, device=cpu, dtype=torch.long)
        X_a = X0_cpu.clone()
        X0_a = X0_cpu
        M_a = torch.zeros(B, dtype=torch.float64, device=cpu)
        W_a = W_cpu
        E_a = E_cpu
        jl_a = torch.zeros(B, dtype=torch.long, device=cpu)
        sl_a = torch.full((B,), lb67.S_MAX, dtype=torch.long, device=cpu)

        done = torch.zeros(B, dtype=torch.bool, device=cpu)
        dead = torch.zeros(B, dtype=torch.bool, device=cpu)
        n_out = torch.zeros(B, dtype=torch.long, device=cpu)
        lists = torch.full((B, lb67.S_MAX), -1, dtype=torch.long, device=cpu)
        lq = torch.zeros(B, dtype=torch.float64, device=cpu)
        X_fin = X0_cpu.clone()
        M_fin = torch.zeros(B, dtype=torch.float64, device=cpu)
        h_mode_mps = torch.zeros(B, prefix_mps.shape[2], dtype=torch.float32, device=mps)
        lps = None
        caches = None
        prev_y_a = None
        part_mps = LB.part.to(mps)

        for t in range(lb67.S_MAX + 1):
            n_act = int(alive.numel())
            if n_act == 0:
                break
            al_cpu, lcs_cpu = LB.masks(jl_a, sl_a, X_a, M_a, W_a, E_a)
            feat_mps = self_c.state_features(X_a, sl_a, M_a, W_a, lcs_cpu, X0_a).to(mps)
            feat_proj = self_c.feat(feat_mps)
            if t == 0:
                x_in = prefix_mps + pos_weight[None, :3]
                x_in[:, 2] = x_in[:, 2] + cond_a + feat_proj
                h_out, caches = _tr_cached_forward(self_c.tr, self_c.norm, x_in, None)
                s_head_cpu = self_c.s_head(h_out[:, 1]).float().cpu().double()
                h_step = h_out[:, 2]
            else:
                cl = part_mps[prev_y_a]
                et = self_c.cls(cl) + role1
                x_step = et + pos_weight[2 + t] + cond_a + feat_proj
                h_out, caches = _tr_cached_forward(self_c.tr, self_c.norm, x_step[:, None, :], caches)
                h_step = h_out[:, 0]

            lg_cpu = self_c.head(h_step).float().cpu()
            if t == 0:
                y_s, u_s, _ = self_c.chart(s_cpu)
                n_mix = s_head_cpu.shape[-1] // 3
                a_s, mu_s, ls_s = s_head_cpu.split(n_mix, -1)
                ls_s = ls_s.clamp(-10.0, 4.0)
                z_s = (y_s[:, None] - mu_s) * torch.exp(-ls_s)
                lpk_s = -z_s - ls_s - 2 * F.softplus(-z_s)
                lp_y = torch.logsumexp(torch.log_softmax(a_s, -1) + lpk_s, -1)
                lps = lp_y - torch.log(u_s) - torch.log1p(-u_s) - math.log(self_c.s_hi - self_c.s_lo)

            lg = lg_cpu.masked_fill(~al_cpu, float("-inf"))
            has_any = al_cpu.any(1)
            nd = ~has_any
            pr = torch.softmax(torch.where(has_any[:, None], lg, torch.zeros_like(lg)), -1)
            y = torch.multinomial(pr, 1, generator=generator)[:, 0]
            y = torch.where(~nd, y, torch.full_like(y, lb67.EOS))
            step_lp = torch.where(
                ~nd,
                torch.log_softmax(lg, -1).gather(1, y[:, None])[:, 0].double(),
                torch.zeros(n_act, dtype=torch.float64, device=cpu),
            )
            lq.index_add_(0, alive, step_lp)
            if bool(nd.any()):
                dead[alive[nd]] = True

            fin = y == lb67.EOS
            go = ~fin
            if bool(fin.any()):
                fin_local = fin.nonzero().flatten()
                fin_orig = alive[fin_local]
                done[fin_orig] = True
                X_fin[fin_orig] = X_a[fin_local]
                M_fin[fin_orig] = M_a[fin_local]
                fin_local_mps = fin_local.to(mps)
                x_eos = (
                    eos_emb[None, :]
                    + role1
                    + pos_weight[3 + t]
                    + cond_a[fin_local_mps]
                    + feat_proj[fin_local_mps]
                )
                fin_caches = _compact_caches(caches, fin_local_mps)
                h_eos_out, _ = _tr_cached_forward(self_c.tr, self_c.norm, x_eos[:, None, :], fin_caches)
                h_mode_mps[fin_orig.to(mps)] = h_eos_out[:, 0].float()

            if not bool(go.any()):
                alive = alive[:0]
                break

            go_local = go.nonzero().flatten()
            go_orig = alive[go_local]
            yc = y[go_local]
            lists[go_orig, t] = yc
            n_out[go_orig] = t + 1
            alive = go_orig
            X_a = X_a[go_local] - LB.qtok[yc]
            X0_a = X0_a[go_local]
            M_a = M_a[go_local] + LB.mtok[yc]
            W_a = W_a[go_local]
            E_a = E_a[go_local]
            jl_a = yc
            sl_a = sl_a[go_local] - 1
            go_local_mps = go_local.to(mps)
            cond_a = cond_a[go_local_mps]
            caches = _compact_caches(caches, go_local_mps)
            prev_y_a = yc.to(mps)

        dead |= ~done
        if int(alive.numel()):
            X_fin[alive] = X_a
            M_fin[alive] = M_a

        ar = torch.arange(B, device=cpu)
        mm = LB.mode_masks(X_fin, M_fin, W_cpu, E_cpu)
        ml_cpu = self_c.mode_head(h_mode_mps).float().cpu()
        ml = ml_cpu.masked_fill(~mm, float("-inf"))
        has_mm = mm.any(1)
        dead |= ~has_mm
        pm = torch.softmax(torch.where(has_mm[:, None], ml, torch.zeros_like(ml)), -1)
        mode = torch.multinomial(pm, 1, generator=generator)[:, 0]
        lq = lq + torch.where(
            has_mm,
            torch.log_softmax(ml, -1).gather(1, mode[:, None])[:, 0].double(),
            torch.zeros_like(lq),
        )
        rem = LB.remnant(X_fin)
        dead |= rem < 0
        classes = torch.full((B, lb67.S_MAX + 1), -1, dtype=torch.long, device=cpu)
        live = torch.arange(lb67.S_MAX, device=cpu)[None] < n_out[:, None]
        classes[:, : lb67.S_MAX] = torch.where(live, LB.part[lists.clamp_min(0)], torch.full_like(lists, -1))
        out = dict(mode=mode, dead=dead, tokens=lists, X=X_fin, M=M_fin, lq=lq, s=s_cpu, W=W_cpu, lq_s=lps)
        if LB.free:
            out.update(classes=classes, n=n_out)
        else:
            classes[ar, n_out] = rem
            out.update(classes=classes, n=n_out + 1)

        cls = out["classes"]
        n = out["n"].clone()
        B_, M_ = cls.shape
        if B_ > 0 and M_ > 0:
            ar_ = torch.arange(B_, device=cpu)
            if not LB.free and LB.allow_null_residual:
                has_pos = n > 0
                last_pos = (n - 1).clamp_min(0).clamp_max(M_ - 1)
                is_null = has_pos & (cls[ar_, last_pos] == 0)
                n = torch.where(is_null, (n - 1).clamp_min(0), n)
            sm = torch.arange(M_, device=cpu)[None] < n[:, None]
            cls_clean = torch.where(sm, cls.clamp_min(0), torch.zeros_like(cls))
            cls_canon, _ = canonicalize_closure_slot(cls_clean, sm, unified_catalog)
            out["classes"] = torch.where(sm, cls_canon, torch.full_like(cls_canon, -1))
            out["n"] = n
        return out

    def mps_c_sample(self_c, init, *a, **kw):
        if getattr(self_c, "zp", False):
            return self_c._zp_call(init, lambda: mps_c_sample_inner(self_c, init, *a, **kw), scoring=False)
        return mps_c_sample_inner(self_c, init, *a, **kw)

    c_model.sample = types.MethodType(mps_c_sample, c_model)
    c_model._m2_fast_c_sample_installed = True
    c_model._m2_mps_hybrid_installed = True

    if k_model is not None and not getattr(k_model, "_m2_mps_hybrid_installed", False):
        def _bridge_mod(mod: nn.Module):
            mod.to(mps)
            orig_fwd = mod.forward

            def bridged_fwd(*args, **kwargs):
                m_args = tuple(a.to(mps) if torch.is_tensor(a) else a for a in args)
                m_kw = {kk: (vv.to(mps) if torch.is_tensor(vv) else vv) for kk, vv in kwargs.items()}
                res = orig_fwd(*m_args, **m_kw)
                if torch.is_tensor(res):
                    return res.float().cpu() if res.is_floating_point() else res.cpu()
                if isinstance(res, tuple):
                    return tuple(
                        (x.float().cpu() if x.is_floating_point() else x.cpu()) if torch.is_tensor(x) else x
                        for x in res
                    )
                return res

            mod.forward = bridged_fwd

        trunk = getattr(k_model, "gru", None)
        if trunk is not None:
            trunk.to(mps)
            orig_trunk_fwd = trunk.forward

            def bridged_trunk_fwd(x, hx=None, mem=None, mem_mask=None):
                g, new_hx = orig_trunk_fwd(
                    x.to(mps),
                    hx=hx,
                    mem=None if mem is None else mem.to(mps),
                    mem_mask=None if mem_mask is None else mem_mask.to(mps),
                )
                return g.float().cpu(), new_hx

            trunk.forward = bridged_trunk_fwd

        for name, mod in k_model.named_children():
            if name in ("encoder", "gru", "step", "role", "zp_map", "zp_inj"):
                continue
            if name in ("xi_head", "q_head", "qout_head", "xs_head") and hasattr(mod, "mlp"):
                _bridge_mod(mod.mlp)
            elif name == "ch63":
                mod.to(mps)

                def ch63_bridged(feat, _mod=mod):
                    h = _mod.trunk(feat.to(mps))
                    out = _mod.species(h)
                    if _mod.n_extra:
                        out = torch.cat((out, _mod.extra(h)), -1)
                    return out.float().cpu().double()

                mod.forward = ch63_bridged
            else:
                _bridge_mod(mod)

        k_model._m2_mps_hybrid_installed = True

    return True


def enable_m2_multichan_fast_inference(
    c_model: Optional[torch.nn.Module],
    unified_catalog: Optional[dict[str, Any]] = None,
    *,
    device: Optional[torch.device] = None,
    k_model: Optional[torch.nn.Module] = None,
    vm_sync_stride: int = DEFAULT_VM_SYNC_STRIDE,
    fused_inverse_mode: str = DEFAULT_FUSED_INVERSE_MODE,
    allow_tf32: bool = True,
    allow_tf32_sampling: bool = True,
) -> dict[str, Any]:
    """Enable the standard fast M2 multi-channel C+K inference stack (CUDA, CPU, or hybrid MPS)."""
    dev = torch.device(device) if device is not None else None
    install_fast_m2_k_sample(
        device=dev,
        vm_sync_stride=vm_sync_stride,
        fused_inverse_mode=fused_inverse_mode,
        allow_tf32=allow_tf32,
    )
    c_installed = False
    if dev is not None and dev.type == "mps":
        if c_model is not None and unified_catalog is not None:
            c_installed = install_mps_hybrid_inference(c_model, k_model, unified_catalog)
    else:
        if dev is not None and dev.type == "cpu":
            configure_cpu_inference_threads()
        if c_model is not None and unified_catalog is not None:
            c_installed = install_fast_m2_c_sample(
                c_model,
                unified_catalog,
                device=dev,
                allow_tf32_sampling=allow_tf32_sampling,
            )
    return {
        "c_fast_sample": bool(getattr(c_model, "_m2_fast_c_sample_installed", c_installed))
        if c_model is not None
        else False,
        "mps_hybrid": bool(getattr(c_model, "_m2_mps_hybrid_installed", False)) if c_model is not None else False,
        "fast91": _FAST91_INSTALLED,
        "vm_sync_stride": _VM91_STRIDE,
        "tf32": bool(torch.cuda.is_available() and torch.backends.cuda.matmul.allow_tf32),
        "tf32_sampling_scoped": bool(allow_tf32_sampling and (dev is None or dev.type == "cuda")),
    }


def fast_score_channel_cached(
    c_mod: Any,
    channel: str,
    rows_d: dict[str, Any],
    *,
    geo: dict[str, Any] | None = None,
    geo_d: dict[str, Any] | None = None,
    r_sub: dict[str, Any] | None = None,
    device: Any = None,
    include_s_loss: bool | None = None,
    capture_prep: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Call ``c_mod.fast_score_channel`` with weight-independent ``_c_prep`` chunk caching when supported."""
    supports_prep = getattr(c_mod, "_supports_c_prep", None)
    if supports_prep is None:
        try:
            supports_prep = "c_prep" in inspect.signature(c_mod.fast_score_channel).parameters
        except (TypeError, ValueError):
            supports_prep = False
        try:
            c_mod._supports_c_prep = supports_prep
        except Exception:
            pass
    kwargs: dict[str, Any] = {"node_worlds": None, "want_mds_cache": False}
    if include_s_loss is not None:
        kwargs["include_s_loss"] = bool(include_s_loss)
    need_c_prep = False
    if supports_prep:
        c_prep_cached = geo_d.get("_c_prep") if isinstance(geo_d, dict) else None
        need_c_prep = bool(
            capture_prep
            and c_prep_cached is None
            and isinstance(geo, dict)
            and isinstance(r_sub, dict)
            and torch.is_tensor(r_sub.get("W"))
            and (device is None or r_sub["W"].device == device)
        )
        kwargs["c_prep"] = c_prep_cached
        kwargs["want_c_prep"] = need_c_prep
    cnll, c_info = c_mod.fast_score_channel(channel, rows_d, **kwargs)
    if need_c_prep and isinstance(geo, dict) and isinstance(c_info, dict) and "_c_prep" in c_info:
        geo["_c_prep"] = c_info["_c_prep"]
    return cnll, c_info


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
    "configure_cpu_inference_threads",
    "cuda_tf32_ctx",
    "enable_m2_multichan_fast_inference",
    "ensure_geo_chunk_on_device",
    "exact_fp32_matmul_ctx",
    "fast_score_channel_cached",
    "install_fast_m2_c_sample",
    "install_fast_m2_k_sample",
    "install_mps_hybrid_inference",
    "load_m2_multichan_inference_defaults",
    "maybe_move_geo_chunk_to_device",
    "pad_slot_dim",
    "partition_sorted_k_buckets",
    "recommended_cpu_threads",
    "sample_k_bucketed_multichan",
    "take_geo_chunks_up_to_events",
    "tf32_sampling_ctx",
]
