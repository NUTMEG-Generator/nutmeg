"""Fast inference helpers and default configuration for multi-channel M2."""

from __future__ import annotations

import contextlib
import inspect
import json
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator, Optional

import torch

DEFAULT_INFERENCE_CHUNK: int = 16384
DEFAULT_A100_40GB_CHUNK: int = 32768
DEFAULT_K_MAX_SLOTS: int = 450_000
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
    """Install fused inverse chart91 + strided VM sync (and optionally enable global TF32 on CUDA)."""
    global _FAST91_INSTALLED, _VM91_STRIDE

    if device is not None and device.type != "cuda":
        return

    if allow_tf32:
        _enable_cuda_tf32(device)
    _, install_fused_inverse, install_vm_strided_sync = _import_fast_uq_modules()

    if not _FAST91_INSTALLED:
        install_fused_inverse(fused_inverse_mode)
        _FAST91_INSTALLED = True
    if _VM91_STRIDE != int(vm_sync_stride):
        install_vm_strided_sync(int(vm_sync_stride))
        _VM91_STRIDE = int(vm_sync_stride)


def install_fast_m2_c_sample(
    c_model: torch.nn.Module,
    unified_catalog: dict[str, Any],
    *,
    device: Optional[torch.device] = None,
    allow_tf32_sampling: bool = True,
) -> bool:
    """Install cached compact fast composition sampling while preserving M2 canonicalization."""
    if device is not None and device.type != "cuda":
        return False
    if getattr(c_model, "_m2_fast_c_sample_installed", False):
        return False

    from .kinematics import canonicalize_closure_slot

    install_fast_c_sample, _, _ = _import_fast_uq_modules()
    install_fast_c_sample(SimpleNamespace(c=c_model))
    fast_sample = c_model.sample

    def fast_multi_canonical_sample(self_c, init, generator=None, free_s=False):
        samp_ctx = tf32_sampling_ctx() if allow_tf32_sampling else contextlib.nullcontext()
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
    return True


def enable_m2_multichan_fast_inference(
    c_model: Optional[torch.nn.Module],
    unified_catalog: Optional[dict[str, Any]] = None,
    *,
    device: Optional[torch.device] = None,
    vm_sync_stride: int = DEFAULT_VM_SYNC_STRIDE,
    fused_inverse_mode: str = DEFAULT_FUSED_INVERSE_MODE,
    allow_tf32: bool = True,
    allow_tf32_sampling: bool = True,
) -> dict[str, Any]:
    """Enable the standard fast M2 multi-channel C+K inference stack on CUDA."""
    install_fast_m2_k_sample(
        device=device,
        vm_sync_stride=vm_sync_stride,
        fused_inverse_mode=fused_inverse_mode,
        allow_tf32=allow_tf32,
    )
    c_installed = False
    if c_model is not None and unified_catalog is not None:
        c_installed = install_fast_m2_c_sample(
            c_model,
            unified_catalog,
            device=device,
            allow_tf32_sampling=allow_tf32_sampling,
        )
    return {
        "c_fast_sample": bool(getattr(c_model, "_m2_fast_c_sample_installed", c_installed))
        if c_model is not None
        else False,
        "fast91": _FAST91_INSTALLED,
        "vm_sync_stride": _VM91_STRIDE,
        "tf32": bool(torch.cuda.is_available() and torch.backends.cuda.matmul.allow_tf32),
        "tf32_sampling_scoped": bool(allow_tf32_sampling),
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
    "DEFAULT_FUSED_INVERSE_MODE",
    "DEFAULT_GEO_VRAM_RESERVE_GIB",
    "DEFAULT_INFERENCE_CHUNK",
    "DEFAULT_K_MAX_SLOTS",
    "DEFAULT_MAX_SCORE_SLOTS",
    "DEFAULT_SCORE_CHUNK",
    "DEFAULT_VM_SYNC_STRIDE",
    "cuda_tf32_ctx",
    "enable_m2_multichan_fast_inference",
    "ensure_geo_chunk_on_device",
    "exact_fp32_matmul_ctx",
    "fast_score_channel_cached",
    "install_fast_m2_c_sample",
    "install_fast_m2_k_sample",
    "load_m2_multichan_inference_defaults",
    "maybe_move_geo_chunk_to_device",
    "pad_slot_dim",
    "partition_sorted_k_buckets",
    "sample_k_bucketed_multichan",
    "take_geo_chunks_up_to_events",
    "tf32_sampling_ctx",
]
