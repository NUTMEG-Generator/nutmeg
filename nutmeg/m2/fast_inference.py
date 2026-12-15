"""Native v0.1 fast inference stack for multi-channel M2 (standalone, zero cross-package imports)."""
from __future__ import annotations

import contextlib
import inspect
import types
from typing import Any, Optional

import torch
import torch.nn as nn

from .channels import CHANNELS, lepton_family_codes
from .charts.chart91 import install_fused_inverse, select_inverse_implementation
from .charts.distributions import set_vm_sync_stride
from .inference_runtime import (
    DEFAULT_A100_40GB_CHUNK,
    DEFAULT_CPU_BATCH_SIZE,
    DEFAULT_CPU_K_MAX_SLOTS,
    DEFAULT_FUSED_INVERSE_MODE,
    DEFAULT_GEO_VRAM_RESERVE_GIB,
    DEFAULT_INFERENCE_CHUNK,
    DEFAULT_K_MAX_SLOTS,
    DEFAULT_MAX_SCORE_SLOTS,
    DEFAULT_SCORE_CHUNK,
    DEFAULT_VM_SYNC_STRIDE,
    _enable_cuda_tf32,
    _linux_effective_cpu_count,
    _parse_cgroup_v1_quota,
    _parse_cgroup_v2_cpu_max,
    _parse_condor_job_ad_cpus,
    _scheduler_cpu_limit,
    configure_cpu_inference_threads,
    cuda_tf32_ctx,
    ensure_geo_chunk_on_device,
    exact_fp32_matmul_ctx,
    load_m2_multichan_inference_defaults,
    maybe_move_geo_chunk_to_device,
    pad_slot_dim,
    partition_sorted_k_buckets,
    recommended_cpu_threads,
    take_geo_chunks_up_to_events,
    tf32_sampling_ctx,
)
from .models.composition_kv import sample_composition_kv

_FAST91_INSTALLED: bool = False
_VM91_STRIDE: Optional[int] = None


def _channel_lepton_mask_from_tbl(tbl: Any, channel: str, dev: torch.device) -> torch.Tensor:
    proj, _ = CHANNELS[channel]
    codes = lepton_family_codes(proj)
    pdg_t = torch.as_tensor(tbl.pdg, dtype=torch.long).abs()
    stock_size = int(getattr(tbl, "stock_size", len(pdg_t)))
    pdg_stock = pdg_t[:stock_size]
    return torch.isin(pdg_stock, torch.tensor(codes, dtype=pdg_stock.dtype)).to(dev)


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
    from .kinematics import pack_k_encoded

    dev = torch.device(device)
    bsz = int(n_slots.shape[0])
    m_chunk = int(n_slots.max().item())
    buckets = partition_sorted_k_buckets(n_slots, max_slots=int(max_slots))
    lep_mask = _channel_lepton_mask_from_tbl(tbl, channel, dev)

    def _trim_slots(src: dict[str, torch.Tensor], m_lim: int) -> dict[str, torch.Tensor]:
        out = dict(src)
        for sk in slot_keys:
            t = out.get(sk)
            if torch.is_tensor(t) and t.ndim >= 2 and t.shape[1] >= m_lim:
                out[sk] = t[:, :m_lim].contiguous()
        return out

    tf32_ctx = tf32_sampling_ctx() if (allow_tf32_sampling and dev.type == "cuda") else contextlib.nullcontext()

    if len(buckets) <= 1:
        phys_m = _trim_slots(phys_d, m_chunk)
        physical_cls = phys_m["classes"].long()
        bt_proxy = dict(phys_m, classes=proxy_tbl[physical_cls].to(phys_m["classes"].dtype))
        enc = pack_k_encoded(context_mod(channel, tbl, phys_m), phys_m, zmap)
        g_k = [torch.Generator(device=dev).manual_seed(int(seed_base) + i) for i in range(3)]
        chart = k_trainer.C.chart(bt_proxy, m_chunk)
        chart["lepton_mask"] = lep_mask
        with tf32_ctx, (nan_safe_ctx() if nan_safe_ctx is not None else contextlib.nullcontext()):
            p_cm, st = k_model.sample(enc, chart, g_k[0], g_k[1], gen_c63=g_k[2])
        return phys_m, p_cm, st, m_chunk

    phys_m = _trim_slots(phys_d, m_chunk)
    p_cm_out: Optional[torch.Tensor] = None
    st_out: dict[str, Any] = {}

    with tf32_ctx, (nan_safe_ctx() if nan_safe_ctx is not None else contextlib.nullcontext()):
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
            chart_b["lepton_mask"] = lep_mask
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


def install_fast_m2_k_sample(
    device: Optional[torch.device] = None,
    *,
    vm_sync_stride: int = DEFAULT_VM_SYNC_STRIDE,
    fused_inverse_mode: str = DEFAULT_FUSED_INVERSE_MODE,
    allow_tf32: bool = True,
) -> None:
    """Install native fast inverse chart91 + strided VM sync for CUDA, CPU, or hybrid MPS."""
    global _FAST91_INSTALLED, _VM91_STRIDE

    is_cuda = device is None or device.type == "cuda"
    if not is_cuda:
        select_inverse_implementation("reuse")
        if _VM91_STRIDE != int(vm_sync_stride):
            set_vm_sync_stride(int(vm_sync_stride))
            _VM91_STRIDE = int(vm_sync_stride)
        return

    if allow_tf32:
        _enable_cuda_tf32(device)

    if not _FAST91_INSTALLED:
        install_fused_inverse(fused_inverse_mode)
        _FAST91_INSTALLED = True
    if _VM91_STRIDE != int(vm_sync_stride):
        set_vm_sync_stride(int(vm_sync_stride))
        _VM91_STRIDE = int(vm_sync_stride)


def install_fast_m2_c_sample(
    c_model: torch.nn.Module,
    unified_catalog: dict[str, Any],
    *,
    device: Optional[torch.device] = None,
    allow_tf32_sampling: bool = True,
) -> bool:
    """Enable native KV-cached composition sampling with canonical closure slot ordering."""
    if device is not None and device.type not in ("cuda", "cpu"):
        return False
    if getattr(c_model, "_m2_fast_c_sample_installed", False):
        return False
    tr = getattr(c_model, "tr", None)
    if tr is None or not hasattr(tr, "layers"):
        return False

    use_tf32 = bool(allow_tf32_sampling and (device is None or device.type == "cuda"))

    def _fast_c_sample(self_c: Any, init: dict[str, Any], generator: Any = None, free_s: bool = False) -> dict[str, torch.Tensor]:
        samp_ctx = tf32_sampling_ctx() if use_tf32 else contextlib.nullcontext()
        with samp_ctx:
            return sample_composition_kv(
                self_c,
                init,
                generator=generator,
                free_s=free_s,
                canonicalize=True,
            )

    c_model.sample = types.MethodType(_fast_c_sample, c_model)  # type: ignore[method-assign]
    c_model._m2_fast_c_sample_installed = True
    return True


def install_mps_hybrid_inference(
    c_model: torch.nn.Module,
    k_model: Optional[torch.nn.Module],
    unified_catalog: dict[str, Any],
) -> bool:
    """Place FP32 neural weights on Apple Silicon MPS while keeping FP64 tables & charts on CPU."""
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        return False
    if getattr(c_model, "_m2_mps_hybrid_installed", False):
        return True

    mps = torch.device("mps")
    for attr in ("tr", "norm", "cls", "role", "eos", "pos", "s_in", "cond", "feat", "head", "mode_head", "s_head", "zp_inj"):
        mod = getattr(c_model, attr, None)
        if isinstance(mod, nn.Module):
            mod.to(mps)

    def _mps_c_sample(self_c: Any, init: dict[str, Any], generator: Any = None, free_s: bool = False) -> dict[str, torch.Tensor]:
        return sample_composition_kv(
            self_c,
            init,
            generator=generator,
            free_s=free_s,
            canonicalize=True,
        )

    c_model.sample = types.MethodType(_mps_c_sample, c_model)  # type: ignore[method-assign]
    c_model._m2_fast_c_sample_installed = True
    c_model._m2_mps_hybrid_installed = True

    if k_model is not None and not getattr(k_model, "_m2_mps_hybrid_installed", False):

        def _bridge_mod(mod: nn.Module) -> None:
            mod.to(mps)
            orig_fwd = mod.forward

            def bridged_fwd(*args: Any, **kwargs: Any) -> Any:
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

            mod.forward = bridged_fwd  # type: ignore[method-assign]

        trunk = getattr(k_model, "gru", None)
        if trunk is not None:
            trunk.to(mps)
            orig_trunk_fwd = trunk.forward

            def bridged_trunk_fwd(x: torch.Tensor, hx: Any = None, mem: Any = None, mem_mask: Any = None, **kw: Any):
                m_kw = {kk: (vv.to(mps) if torch.is_tensor(vv) else vv) for kk, vv in kw.items()}
                g, new_hx = orig_trunk_fwd(
                    x.to(mps),
                    hx=hx,
                    mem=None if mem is None else mem.to(mps),
                    mem_mask=None if mem_mask is None else mem_mask.to(mps),
                    **m_kw,
                )
                return g.float().cpu(), new_hx

            trunk.forward = bridged_trunk_fwd  # type: ignore[method-assign]

        for name, mod in k_model.named_children():
            if name in ("encoder", "gru", "step", "role", "zp_map", "zp_inj"):
                continue
            if name in ("xi_head", "q_head", "qout_head", "xs_head") and hasattr(mod, "mlp"):
                _bridge_mod(mod.mlp)
            elif name == "ch63":
                mod.to(mps)

                def ch63_bridged(feat: torch.Tensor, _mod: nn.Module = mod) -> torch.Tensor:
                    h = _mod.trunk(feat.to(mps))
                    out = _mod.species(h)
                    if getattr(_mod, "n_extra", 0):
                        out = torch.cat((out, _mod.extra(h)), -1)
                    return out.float().cpu().double()

                mod.forward = ch63_bridged  # type: ignore[method-assign]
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
    """Call ``c_mod.fast_score_channel`` with weight-independent ``_c_prep`` chunk caching."""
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
    "_linux_effective_cpu_count",
    "_parse_cgroup_v1_quota",
    "_parse_cgroup_v2_cpu_max",
    "_parse_condor_job_ad_cpus",
    "_scheduler_cpu_limit",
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
