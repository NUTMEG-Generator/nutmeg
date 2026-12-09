"""Unified multi-target, multi-projectile M2 DDP trainer (NERSC 4xA100 & 2xA100 GPU 2xA100).

Combines:
- SharedC76Multi + MultiChannelTables + MultiChannelFusedSupport + FastMultiC (exact FP32/TF32)
- MultiKinematicsContext + scratch K91 + M2_FAST_TIER=exact K optimizations
- KV-cached multi-flavor GiBUU CC-only option3 (warmup masking + per-row cert + zero-bias P(CC) gauge anchor)
- ObservableMDS (C nll_tok + K observable NLL, same-channel partners, gentle lambda_mds=0.03)
- Exact 10% z' convex-mixture supervision on inclusive non-dial rows (s-term masked, anchors detached)
- Process-isolated CPU K-geometry prefetch pool (polite low-priority mode on 2xA100 GPU, high-throughput on NERSC)
- FastFlatGrad with async K+context DDP overlap, fused Adam, adaptive clipping, ParameterEMA, TensorBoard,
  and exact atomic checkpointing & resume.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing as mp
import os
import random
import time
from collections import OrderedDict, deque
from collections.abc import Iterable, Mapping
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

try:
    from nutmeg.m2.fast.config import M2FastConfig
    from nutmeg.m2.fast.trainer_fast import FastFlatGrad, configure_inductor
except ImportError:
    from nutmeg.m2.fast.config import M2FastConfig
    from nutmeg.m2.fast.trainer_fast import FastFlatGrad, configure_inductor

from .channels import (
    CHANNELS,
    DEFAULT_E_HI,
    DEFAULT_E_LO,
    MAX_ALLOWED_E_HI,
    build_unified_open_catalog,
    cc_lepton_pdg,
    resolve_energy_support,
)
from .composition import (
    ChannelRateManager,
    load_multichan_c_state_dict,
    load_multichan_network_state_dict,
    make_multichan_composition,
)
from .kinematics import (
    K_BACKBONE_SPECS,
    _RMSNorm,
    build_multichan_context,
    build_multichan_k,
    k_compile_policy,
    k_geometry_multichan,
    k_observable_nll,
    pack_k_encoded,
)
from .option3_fast import GaugeAnchorCache, fast_p_cc_grad, fast_p_cc_nograd
from .qmax import (
    DEFAULT_QMAX,
    assert_qmax_checkpoint_compatible,
    install_k_qmax,
    parse_qmax_arg,
    validate_qmax,
)
from .slot_cap import (
    DEFAULT_SLOT_CAP,
    SUPPORTED_SLOT_CAPS,
    install_k_data_slot_cap,
    patch_fastsc_stream,
    resolve_slot_cap,
    upcast_ema_state_dict,
    upcast_slot_cap_state_dict,
    validate_slot_cap,
)
from .theory_regularizers import (
    DEFAULT_THEORY_PENALTY_MODE,
    M2TheoryRegularizerManager,
    TheoryRegularizerConfig,
)
from .zprime_upgrades import (
    ChannelSTermsManager,
    ObservableMDS,
    apply_zprime_convex_mixture,
)

# --------------------------------------------------------------------------- Worker-isolated CPU K geometry prefetch
_WORKER_STATE: dict[str, Any] = {}
_IPC_BF16_TAG = "__m2_ipc_bf16__"
_IPC_RAW_NP_TAG = "__m2_ipc_raw_np__"


def _to_np_tree(obj: Any) -> Any:
    """Recursively pack CPU PyTorch tensors to contiguous NumPy arrays for FD-free multiprocessing IPC."""
    if torch.is_tensor(obj):
        t = obj.detach().cpu().contiguous()
        if t.dtype == torch.bfloat16:
            return (_IPC_BF16_TAG, t.view(torch.uint16).numpy())
        return t.numpy()
    if isinstance(obj, np.ndarray):
        return (_IPC_RAW_NP_TAG, obj)
    if isinstance(obj, dict):
        return {k: _to_np_tree(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_to_np_tree(v) for v in obj)
    if isinstance(obj, list):
        return [_to_np_tree(v) for v in obj]
    return obj


def _from_np_tree(obj: Any, pin_memory: bool = False) -> Any:
    """Recursively unpack NumPy IPC trees back into zero-copy CPU PyTorch tensors (optionally pinned)."""
    do_pin = bool(pin_memory) and torch.cuda.is_available()
    if isinstance(obj, np.ndarray):
        arr = obj if obj.flags.writeable else obj.copy()
        t = torch.from_numpy(arr)
        return t.pin_memory() if do_pin else t
    if isinstance(obj, tuple):
        if len(obj) == 2 and isinstance(obj[0], str):
            if obj[0] == _IPC_BF16_TAG:
                arr = obj[1] if obj[1].flags.writeable else obj[1].copy()
                t = torch.from_numpy(arr).view(torch.bfloat16)
                return t.pin_memory() if do_pin else t
            if obj[0] == _IPC_RAW_NP_TAG:
                return obj[1]
        return tuple(_from_np_tree(v, pin_memory=pin_memory) for v in obj)
    if isinstance(obj, dict):
        return {k: _from_np_tree(v, pin_memory=pin_memory) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_from_np_tree(v, pin_memory=pin_memory) for v in obj]
    return obj


def _init_prefetch_worker(
    data_dir: str,
    lowprio: bool,
    max_resident: int = 24,
    slot_cap: int = DEFAULT_SLOT_CAP,
    qmax: float = DEFAULT_QMAX,
):
    """Initialize one isolated worker process with its own RaggedTable LRU, bld65, GF, and en50._LEP."""
    if lowprio:
        try:
            os.nice(10)
        except OSError:
            pass
    for _env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_env_k] = "1"
    torch.set_num_threads(1)
    cap = validate_slot_cap(slot_cap)
    qmax_val = validate_qmax(qmax)
    os.environ["SC_PARSE61"] = str(Path(data_dir) / "parse" / "parse61")
    os.environ["SC_PARSE65"] = str(Path(data_dir) / "parse" / "s0p")

    import fastsc as FS
    import trainzp_m2 as trainer
    from zp.gfchain import install_wrappers

    install_k_qmax(qmax_val)
    install_k_data_slot_cap(cap)
    patch_fastsc_stream(FS, cap)
    # trainzp_m2 import installs cfg62/63/65 & geom91; install_wrappers attaches c63cls/O65B to GF.geometry.
    install_wrappers(trainer.FS, trainer.GF, trainer.C, "O65B")
    ucat = build_unified_open_catalog()
    _WORKER_STATE.update(
        data_dir=Path(data_dir),
        FS=FS,
        trainer=trainer,
        ucat=ucat,
        lru=OrderedDict(),
        max_resident=max(1, int(max_resident)),
        slot_cap=cap,
        qmax=qmax_val,
    )


def _load_shard_in_worker(shard_path: str):
    lru: OrderedDict = _WORKER_STATE["lru"]
    hit = lru.pop(shard_path, None)
    if hit is None:
        import bld65

        FS = _WORKER_STATE["FS"]
        cap = int(_WORKER_STATE.get("slot_cap", DEFAULT_SLOT_CAP))
        bld65.attach_stream(FS)
        try:
            raw = torch.load(shard_path, map_location="cpu", weights_only=False, mmap=True)
        except Exception:
            raw = torch.load(shard_path, map_location="cpu", weights_only=False)
        tab = FS.RaggedTable(raw, "cpu") if cap == DEFAULT_SLOT_CAP else FS.RaggedTable(raw, "cpu", M=cap)
        tab.path = shard_path
        tab.c65 = bld65.Cand(bld65.side_path(shard_path, "train"), len(tab), "cpu", bld65.rid_base(shard_path))
        hit = tab
    lru[shard_path] = hit
    while len(lru) > _WORKER_STATE["max_resident"]:
        lru.popitem(last=False)
    return hit


def _prepare_microbatch_worker(
    channel: str,
    shard_path: str,
    row_offset: int,
    width: int,
    parse_code: int,
    t3_rows_limit: int = 0,
):
    """Gather `width` rows from shard_path and build CPU K91 geometry."""
    tab = _load_shard_in_worker(shard_path)
    n_tot = len(tab)
    idx = (torch.arange(width, dtype=torch.long) + (row_offset % n_tot)) % n_tot
    rows = tab.gather(idx)
    physical, geo = k_geometry_multichan(_WORKER_STATE["trainer"], _WORKER_STATE["ucat"], channel, rows, parse_code)
    k_keys = (
        "initial_p4",
        "initial_pdg",
        "initial_species_id",
        "initial_masses",
        "initial_mask",
        "classes",
        "fixed_mass",
        "variable",
        "modes",
        "slot_mask",
        "scalars",
        "W",
    )
    c_keys = (
        "classes",
        "slot_mask",
        "variable",
        "initial_p4",
        "initial_pdg",
        "initial_species_id",
        "initial_masses",
        "initial_mask",
        "W",
        "kmag",
        "zp_world",
        "zp_dial",
        "zp_sel",
        "zp_w",
        "zp_sfac",
        "zp_smode",
        "zp_scell",
        "source_row_id",
    )
    phys_sub = {k: physical[k] for k in k_keys if k in physical}
    rows_sub = {k: rows[k] for k in c_keys if k in rows}
    t3_raw = None
    if int(t3_rows_limit) > 0:
        n_t3 = min(width, int(t3_rows_limit))
        t3_rows = {
            k: v[:n_t3]
            for k, v in rows.items()
            if (not k.startswith("c65_")) and torch.is_tensor(v) and v.ndim >= 1 and int(v.shape[0]) == width
        }
        t3_phys = (
            {"g61_top": physical["g61_top"][:n_t3]}
            if ("g61_top" in physical and torch.is_tensor(physical["g61_top"]))
            else {}
        )
        t3_raw = (t3_rows, t3_phys)
    return channel, rows_sub, phys_sub, geo, t3_raw


def _prepare_microbatch_ipc(
    channel: str,
    shard_path: str,
    row_offset: int,
    width: int,
    parse_code: int,
    t3_rows_limit: int = 0,
):
    """Worker IPC wrapper returning contiguous NumPy arrays (avoids PyTorch file_descriptor DupFd storms)."""
    return _to_np_tree(_prepare_microbatch_worker(channel, shard_path, row_offset, width, parse_code, t3_rows_limit))


def _unpack_microbatch_ipc(payload: Any, pin_memory: bool = False):
    """Parent IPC unpacker converting NumPy payloads back to zero-copy CPU PyTorch tensors (optionally pinned)."""
    return _from_np_tree(payload, pin_memory=pin_memory)


# --------------------------------------------------------------------------- Helpers
class ParameterEMA:
    """FP32 exponential moving average over all trainable parameters."""

    def __init__(self, module: torch.nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        self.updates = 0
        self.shadow = {name: p.detach().float().clone() for name, p in module.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, module: torch.nn.Module):
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        w = 1.0 - d
        s_f32: list[torch.Tensor] = []
        p_f32: list[torch.Tensor] = []
        for name, p in module.named_parameters():
            sh = self.shadow.get(name)
            if sh is None:
                continue
            if p.dtype == torch.float32 and sh.device == p.device:
                s_f32.append(sh)
                p_f32.append(p.detach())
            else:
                sh.lerp_(p.detach().float(), w)
        if s_f32:
            torch._foreach_lerp_(s_f32, p_f32, w)

    def state_dict(self) -> dict[str, Any]:
        return dict(decay=self.decay, updates=self.updates, shadow={k: v.cpu() for k, v in self.shadow.items()})

    def load_state_dict(self, state: dict[str, Any], device: torch.device):
        self.decay = float(state["decay"])
        self.updates = int(state["updates"])
        upgraded = upcast_ema_state_dict(state, self.shadow)
        loaded = {}
        for k, v in upgraded["shadow"].items():
            if "rate_head." in k and (k not in self.shadow or tuple(v.shape) != tuple(self.shadow[k].shape)):
                continue
            loaded[k] = v.to(device=device, dtype=torch.float32)
        for k, v in self.shadow.items():
            if k not in loaded and "rate_head." in k:
                loaded[k] = v.to(device=device, dtype=torch.float32)
        self.shadow = loaded

    def swap_into(self, module: torch.nn.Module) -> dict[str, torch.Tensor]:
        backup = {}
        with torch.no_grad():
            for name, p in module.named_parameters():
                if name in self.shadow:
                    backup[name] = p.detach().clone()
                    p.copy_(self.shadow[name].to(dtype=p.dtype, device=p.device))
        return backup

    def restore_from(self, module: torch.nn.Module, backup: dict[str, torch.Tensor]):
        with torch.no_grad():
            for name, p in module.named_parameters():
                if name in backup:
                    p.copy_(backup[name])


def _upgrade_optimizer_state_for_rate_head(opt_state: dict[str, Any], c_model: torch.nn.Module, n_c_params: int) -> dict[str, Any]:
    """Allow seamless optimizer resume from pre-rate-head checkpoints by appending fresh Adam slots for ``c.rate_head``."""
    pgs = opt_state.get("param_groups", [])
    rate_head = getattr(c_model, "rate_head", None)
    if rate_head is None or len(pgs) < 2:
        return opt_state
    n_rh = sum(1 for _ in rate_head.parameters())
    old_c_ids = list(pgs[1]["params"])
    if len(old_c_ids) != n_c_params - n_rh:
        return opt_state
    max_id = max((max(pg["params"]) for pg in pgs if pg["params"]), default=-1)
    new_pgs = [dict(pg, params=list(pg["params"])) for pg in pgs]
    new_pgs[1]["params"].extend(range(max_id + 1, max_id + 1 + n_rh))
    return {"state": dict(opt_state.get("state", {})), "param_groups": new_pgs}


def should_step_gradients(
    gn_k: torch.Tensor | float,
    gn_c: torch.Tensor | float,
    *,
    skip_grad_norm_k: float = 500.0,
    skip_grad_norm_c: float = 100.0,
    ddp: bool = False,
) -> tuple[bool, str]:
    """Decide whether to execute an optimizer step or skip on non-finite / exploding gradients.

    Returns ``(step_ok, status)`` where ``status`` is ``"step"``, ``"skip_nonfinite"``, or
    ``"skip_exploding"``. Thresholds ``<= 0`` disable the corresponding exploding-norm check
    while always rejecting NaN/Inf gradients. Under DDP, synchronizes both finiteness and
    threshold checks across all ranks in a single ``dist.all_reduce(..., op=ReduceOp.MIN)``.
    """
    dev = gn_k.device if torch.is_tensor(gn_k) else (gn_c.device if torch.is_tensor(gn_c) else torch.device("cpu"))
    gk = gn_k.detach().double() if torch.is_tensor(gn_k) else torch.tensor(float(gn_k), dtype=torch.float64, device=dev)
    gc_ = gn_c.detach().double() if torch.is_tensor(gn_c) else torch.tensor(float(gn_c), dtype=torch.float64, device=dev)

    fin_local = torch.isfinite(gk) & torch.isfinite(gc_)
    skip_k = float(skip_grad_norm_k)
    skip_c = float(skip_grad_norm_c)
    k_ok = torch.ones_like(fin_local) if skip_k <= 0.0 else (gk <= skip_k)
    c_ok = torch.ones_like(fin_local) if skip_c <= 0.0 else (gc_ <= skip_c)
    step_local = fin_local & k_ok & c_ok

    flags = torch.stack((fin_local.to(torch.int32), step_local.to(torch.int32)))
    if ddp:
        dist.all_reduce(flags, op=dist.ReduceOp.MIN)
    fin_all = bool(flags[0].item() > 0)
    step_ok = bool(flags[1].item() > 0)
    if step_ok:
        return True, "step"
    return False, ("skip_nonfinite" if not fin_all else "skip_exploding")


def collect_wd_k_other_params(
    k: torch.nn.Module,
    context: torch.nn.Module | None,
    *,
    exclude_params: Iterable[Any] = (),
    zmap_params: Iterable[torch.nn.Parameter] = (),
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    """Collect remaining non-embedding ``k`` + ``context`` parameters for decoupled ``--wd-k-other`` decay.

    Returns ``(zero_decay_params, norm_one_decay_params)``:
      - Excludes all parameter ``id``s in ``exclude_params`` (e.g. ``stab70.wd_params`` tuples or raw
        ``nn.Parameter`` objects for ``role59/xin59/xs_head``), all ``id``s in ``zmap_params``, and all
        ``nn.Embedding.weight`` parameters.
      - Any remaining ``requires_grad`` ``.weight`` parameter belonging to a normalization layer
        (``nn.LayerNorm``, ``nn.RMSNorm``, ``_RMSNorm``, or custom ``RMSNorm``/``LayerNorm`` such as
        ``trunk90.RMSNorm``) goes into ``norm_one_decay_params`` (decayed toward ``1.0``).
      - Every other remaining ``requires_grad`` parameter (linear/attention weights and biases, including
        norm biases) goes into ``zero_decay_params`` (decayed toward ``0.0``).
    """
    excluded_ids: set[int] = {id(p) for p in zmap_params}
    for item in exclude_params:
        if isinstance(item, torch.nn.Parameter):
            excluded_ids.add(id(item))
        elif isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], torch.nn.Parameter):
            excluded_ids.add(id(item[1]))

    norm_types: tuple[type, ...] = (torch.nn.LayerNorm, _RMSNorm)
    torch_rmsnorm = getattr(torch.nn, "RMSNorm", None)
    if isinstance(torch_rmsnorm, type):
        norm_types = norm_types + (torch_rmsnorm,)

    norm_weight_ids: set[int] = set()
    mods = [m for m in (k, context) if m is not None]
    for root in mods:
        for mod in root.modules():
            if isinstance(mod, torch.nn.Embedding):
                w = getattr(mod, "weight", None)
                if isinstance(w, torch.nn.Parameter):
                    excluded_ids.add(id(w))
                continue
            is_norm = isinstance(mod, norm_types) or type(mod).__name__.lstrip("_").lower() in ("rmsnorm", "layernorm")
            if is_norm:
                w = getattr(mod, "weight", None)
                if isinstance(w, torch.nn.Parameter):
                    norm_weight_ids.add(id(w))

    seen: set[int] = set()
    zero_decay: list[torch.nn.Parameter] = []
    norm_one_decay: list[torch.nn.Parameter] = []
    for root in mods:
        for p in root.parameters():
            pid = id(p)
            if (not p.requires_grad) or pid in excluded_ids or pid in seen:
                continue
            seen.add(pid)
            if pid in norm_weight_ids:
                norm_one_decay.append(p)
            else:
                zero_decay.append(p)
    return zero_decay, norm_one_decay


def recover_from_ema_and_reset_optimizer(
    network: torch.nn.Module,
    ema: ParameterEMA,
    optimizer: torch.optim.Optimizer,
    *,
    k_group_idx: int = 0,
    ddp: bool = False,
) -> int:
    """Restore ``network`` parameters from ``ema.shadow``, broadcast rank 0 under DDP, and reset K Adam state.

    Returns the number of optimizer parameter states cleared from ``optimizer.param_groups[k_group_idx]``.
    Leaves all other optimizer parameter groups (e.g. ``C`` Adam moments) untouched.
    """
    with torch.no_grad():
        for name, p in network.named_parameters():
            sh = ema.shadow.get(name)
            if sh is not None:
                p.copy_(sh.to(dtype=p.dtype, device=p.device))
        if ddp:
            for p in network.parameters():
                dist.broadcast(p.data, src=0)
            for name, p in network.named_parameters():
                if name in ema.shadow:
                    ema.shadow[name].copy_(p.detach().float())
    cleared = 0
    if 0 <= int(k_group_idx) < len(optimizer.param_groups):
        for p in optimizer.param_groups[int(k_group_idx)]["params"]:
            if optimizer.state.pop(p, None) is not None:
                cleared += 1
    return cleared


@torch.no_grad()
def compute_k_weight_norms(k: torch.nn.Module) -> dict[str, float]:
    """Compute lightweight max-abs weight telemetry for ``K`` under ``no_grad``."""
    k_phi = 0.0
    k_psi = 0.0
    k_enc_norm2 = 0.0
    k_max = 0.0
    for name, p in k.named_parameters():
        if p.numel() == 0:
            continue
        v = float(p.detach().abs().max().item())
        if v > k_max:
            k_max = v
        if "phi_head" in name and v > k_phi:
            k_phi = v
        if "psi_head" in name and v > k_psi:
            k_psi = v
        if "encoder" in name and "norm2" in name and v > k_enc_norm2:
            k_enc_norm2 = v
    return dict(
        k_phi_max=round(k_phi, 4),
        k_psi_max=round(k_psi, 4),
        k_enc_norm2_max=round(k_enc_norm2, 4),
        k_max_param=round(k_max, 4),
    )


def _to_device(tree, device: torch.device):
    if torch.is_tensor(tree):
        return tree.to(device, non_blocking=True)
    if isinstance(tree, dict):
        return {k: _to_device(v, device) for k, v in tree.items()}
    if isinstance(tree, tuple):
        return tuple(_to_device(v, device) for v in tree)
    if isinstance(tree, list):
        return [_to_device(v, device) for v in tree]
    return tree


def _clone_tree(tree: Any) -> Any:
    if torch.is_tensor(tree):
        return tree.clone()
    if isinstance(tree, dict):
        return {k: _clone_tree(v) for k, v in tree.items()}
    if isinstance(tree, tuple):
        return tuple(_clone_tree(v) for v in tree)
    if isinstance(tree, list):
        return [_clone_tree(v) for v in tree]
    return tree


def extract_zmap_vocab_from_registry(registry: Mapping[str, Any]) -> dict[str, list[str]]:
    """Build exact ``{name, release, tune}`` sorted vocab lists matching ``build_zmap_from_registry`` / ``ZMap``."""
    worlds = registry.get("worlds")
    if not isinstance(worlds, (list, tuple)) or not worlds:
        raise ValueError("worlds registry must contain a non-empty 'worlds' list")
    return dict(
        name=sorted({str(w["name"]) for w in worlds}),
        release=sorted({str(w["release"]) for w in worlds}),
        tune=sorted({str(w["tune"]) for w in worlds}),
    )


def _extract_zmap_vocab_from_worlds_json(path: str | Path) -> dict[str, list[str]]:
    """Load a ``worlds.json`` registry file and return exact ``ZMap`` ``{name, release, tune}`` vocab lists."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Source worlds.json for warm-start ZMap vocab not found: {p}")
    return extract_zmap_vocab_from_registry(json.loads(p.read_text()))


def _remap_zmap_state_dict(
    zmap_mod: torch.nn.Module,
    z_sd: dict[str, torch.Tensor],
    src_vocab: Mapping[str, Any] | None,
) -> tuple[dict[str, torch.Tensor], bool, list[str]]:
    """Preserve target ``world_parts`` buffer and remap vocab embeddings by label string (fail-closed on mismatch)."""
    cur_sd = zmap_mod.state_dict()
    out = dict(z_sd)
    if "world_parts" in cur_sd:
        out["world_parts"] = cur_sd["world_parts"].detach().clone()

    remapped = False
    remapped_fields: list[str] = []
    dst_vocab = getattr(zmap_mod, "vocab", None)
    for field, key in (("name", "e_name.weight"), ("release", "e_release.weight"), ("tune", "e_tune.weight")):
        if key not in out or key not in cur_sd:
            continue
        src_w = out[key]
        dst_w = cur_sd[key]
        if src_w.ndim != 2 or dst_w.ndim != 2 or src_w.shape[1] != dst_w.shape[1]:
            raise RuntimeError(
                f"ZMap {key} embedding dim mismatch during warm-start: src={tuple(src_w.shape)} dst={tuple(dst_w.shape)}"
            )
        s_labels = src_vocab.get(field) if isinstance(src_vocab, Mapping) else None
        d_labels = dst_vocab.get(field) if isinstance(dst_vocab, Mapping) else None
        if not isinstance(s_labels, (list, tuple)) or not isinstance(d_labels, (list, tuple)):
            if src_w.shape != dst_w.shape:
                raise ValueError(
                    f"ZMap {key} shape mismatch during warm-start: checkpoint has {tuple(src_w.shape)}, "
                    f"target model has {tuple(dst_w.shape)}, and checkpoint has no embedded zmap_vocab[{field!r}]. "
                    "Pass --init-from-worlds <path/to/source/worlds.json> so ZMap embeddings can be remapped by label string."
                )
            continue
        if len(s_labels) != int(src_w.shape[0]):
            raise ValueError(
                f"Source zmap_vocab[{field!r}] length ({len(s_labels)}) does not match checkpoint {key} rows "
                f"({int(src_w.shape[0])}); verify --init-from-worlds points to the checkpoint's training worlds.json."
            )
        if list(s_labels) == list(d_labels):
            continue
        new_w = dst_w.detach().clone()
        src_idx = {str(lbl): i for i, lbl in enumerate(s_labels)}
        for j, lbl in enumerate(d_labels):
            i = src_idx.get(str(lbl))
            if i is not None:
                new_w[j].copy_(src_w[i].to(device=new_w.device, dtype=new_w.dtype))
        out[key] = new_w
        remapped = True
        remapped_fields.append(field)
    return out, remapped, remapped_fields


def warm_start_multichan_network(
    network: torch.nn.ModuleDict,
    ema: ParameterEMA,
    src_ckpt: str | Path | Mapping[str, Any],
    *,
    target_slot_cap: int,
    target_e_lo: float,
    target_e_hi: float,
    target_qmax: float = DEFAULT_QMAX,
    weights_mode: str = "ema",
    init_from_worlds: str | Path | None = None,
) -> dict[str, Any]:
    """Warm-start ``network`` (C/K/context/zmap) and reset ``ema`` from a source checkpoint.

    Supports:
      - Selecting source ``ema`` (default) or ``raw`` weights.
      - Zero-RNG ``slot_cap`` upcasting (``33 -> 64/120``, ``64 -> 120``; fails closed on downcast).
      - Exact Galerkin ``RateHeadM2`` knot/domain projection (e.g. ``K=5 [0.11, 9.0] -> K=8 [0.11, 50.0]``)
        and clean zero-offset init when warm-starting from pre-rate-head checkpoints.
      - Preserving target ``zmap.world_parts`` (for expanded world registries) and name-based vocab remapping.
      - Re-initializing ``ema`` from the loaded weights at ``updates = 0`` (caller keeps ``step = 0`` and fresh optimizer).
    """
    if weights_mode not in ("ema", "raw"):
        raise ValueError(f"Unsupported init_from_weights={weights_mode!r}; expected 'ema' or 'raw'")
    dst_cap = validate_slot_cap(target_slot_cap)

    if isinstance(src_ckpt, (str, Path)):
        src_path = Path(src_ckpt)
        if not src_path.is_file():
            raise FileNotFoundError(f"Warm-start checkpoint not found: {src_path}")
        saved: Mapping[str, Any] = torch.load(src_path, map_location="cpu", weights_only=False)
        src_label = str(src_path)
    elif isinstance(src_ckpt, Mapping):
        saved = src_ckpt
        src_label = "<in_memory>"
    else:
        raise TypeError(f"src_ckpt must be a path or checkpoint mapping, got {type(src_ckpt).__name__}")

    if "model" not in saved or not isinstance(saved["model"], Mapping):
        raise ValueError(f"Warm-start checkpoint {src_label} is missing a 'model' state_dict")
    src_contract = dict(saved.get("contract") or {})
    src_cap = validate_slot_cap(int(src_contract.get("slot_cap", DEFAULT_SLOT_CAP)))
    if src_cap > dst_cap:
        raise ValueError(f"Refusing slot_cap downcast during warm-start: src_slot_cap={src_cap} > target_slot_cap={dst_cap}")
    assert_qmax_checkpoint_compatible(target_qmax, src_contract, context=f"warm-start ({src_label})")

    src_e_lo, src_e_hi = resolve_energy_support(src_contract, default_e_lo=DEFAULT_E_LO, default_e_hi=DEFAULT_E_HI)
    dst_e_lo, dst_e_hi = float(target_e_lo), float(target_e_hi)

    src_sd: dict[str, torch.Tensor] = {
        k: (v.detach().cpu().clone() if torch.is_tensor(v) else v) for k, v in saved["model"].items()
    }
    if weights_mode == "ema":
        ema_state = saved.get("ema")
        if not isinstance(ema_state, Mapping) or not isinstance(ema_state.get("shadow"), Mapping):
            raise ValueError(
                f"Warm-start checkpoint {src_label} lacks ema.shadow weights (use --init-from-weights raw to override)"
            )
        shadow = ema_state["shadow"]
        for k, v in shadow.items():
            if not torch.is_tensor(v):
                continue
            if k in src_sd and torch.is_tensor(src_sd[k]):
                src_sd[k] = v.detach().cpu().to(dtype=src_sd[k].dtype).clone()
            else:
                src_sd[k] = v.detach().cpu().clone()
        # PyTorch named_parameters(remove_duplicate=True) stores shared submodules (e.g. zmap aliased at
        # composition.label_map.*, kinematics.zp_map.*, and zmap.*) once in ema.shadow under the first path.
        # Propagate the EMA tensor across every alias in src_sd so later submodule loads never overwrite EMA with raw!
        alias_groups: dict[int, list[str]] = {}
        for pname, param in network.named_parameters(remove_duplicate=False):
            alias_groups.setdefault(id(param), []).append(pname)
        for names in alias_groups.values():
            if len(names) <= 1:
                continue
            src_hit = next((nm for nm in names if nm in shadow and torch.is_tensor(shadow[nm])), None)
            if src_hit is None:
                continue
            ema_t = shadow[src_hit].detach().cpu()
            for nm in names:
                if nm in src_sd and torch.is_tensor(src_sd[nm]):
                    src_sd[nm] = ema_t.to(dtype=src_sd[nm].dtype).clone()

    # Validate top-level submodule prefixes fail-closed
    allowed_prefixes = ("composition.", "kinematics.", "context.", "zmap.")
    unexpected_top = sorted(k for k in src_sd if not k.startswith(allowed_prefixes))
    if unexpected_top:
        raise RuntimeError(f"Unexpected top-level state_dict key(s) in warm-start checkpoint: {unexpected_top}")

    # Remap shared zmap (world_parts preserved for target registry + optional label-name vocab remap) and
    # mirror onto every aliased zmap submodule (composition.label_map.*, kinematics.zp_map.*, zmap.*).
    zmap_mod = network["zmap"]
    z_sd_raw = {k[len("zmap.") :]: v for k, v in src_sd.items() if k.startswith("zmap.")}
    src_n_worlds = int(z_sd_raw["world_parts"].shape[0]) if "world_parts" in z_sd_raw else None
    cur_z_sd = zmap_mod.state_dict()
    dst_n_worlds = int(cur_z_sd["world_parts"].shape[0]) if "world_parts" in cur_z_sd else None
    # Resolve source ZMap vocab in priority order:
    #   (a) embedded saved["zmap_vocab"] or saved["contract"]["zmap_vocab"]
    #   (b) explicit init_from_worlds (--init-from-worlds path to source worlds.json)
    #   (c) auto-fallback to Path(saved["args"]["data_dir"]) / "worlds.json" if present on disk
    src_vocab = saved.get("zmap_vocab") or src_contract.get("zmap_vocab")
    src_vocab_source: str | None = "checkpoint" if isinstance(src_vocab, Mapping) else None
    if not isinstance(src_vocab, Mapping):
        worlds_spec = str(init_from_worlds).strip() if init_from_worlds is not None else ""
        if worlds_spec:
            src_vocab = _extract_zmap_vocab_from_worlds_json(worlds_spec)
            src_vocab_source = worlds_spec
        else:
            saved_args = saved.get("args")
            saved_data_dir = saved_args.get("data_dir") if isinstance(saved_args, Mapping) else None
            if saved_data_dir:
                cand_worlds = Path(str(saved_data_dir)) / "worlds.json"
                if cand_worlds.is_file():
                    src_vocab = _extract_zmap_vocab_from_worlds_json(cand_worlds)
                    src_vocab_source = str(cand_worlds)
    z_sd_ready, zmap_vocab_remapped, zmap_remapped_fields = _remap_zmap_state_dict(zmap_mod, z_sd_raw, src_vocab)
    for mname, mod in network.named_modules(remove_duplicate=False):
        if mod is zmap_mod and mname:
            pref = mname + "."
            for tail, tensor in z_sd_ready.items():
                full_key = pref + tail
                if full_key in src_sd or full_key in network.state_dict():
                    src_sd[full_key] = tensor.detach().cpu().clone()

    c_sd = {k[len("composition.") :]: v for k, v in src_sd.items() if k.startswith("composition.")}
    k_sd = {k[len("kinematics.") :]: v for k, v in src_sd.items() if k.startswith("kinematics.")}
    ctx_sd = {k[len("context.") :]: v for k, v in src_sd.items() if k.startswith("context.")}
    z_sd = {k[len("zmap.") :]: v for k, v in src_sd.items() if k.startswith("zmap.")}

    c_mod = network["composition"]
    rh_w_key = "rate_head.out_proj.weight" if "rate_head.out_proj.weight" in c_sd else "rate_head.net.2.weight"
    src_rate_knots = int(c_sd[rh_w_key].shape[0]) if rh_w_key in c_sd else 0
    dst_rh = getattr(c_mod, "rate_head", None)
    dst_rate_knots = int(dst_rh.rate_knots) if dst_rh is not None else 0

    if dst_rh is None:
        c_sd_load = {k: v for k, v in c_sd.items() if not k.startswith("rate_head.")}
        load_multichan_c_state_dict(
            c_mod,
            c_sd_load,
            allow_rate_knots_projection=False,
            allow_slot_cap_upcast=True,
        )
        rate_head_action = "dropped_target_disabled" if src_rate_knots > 0 else "disabled"
    else:
        src_is_direct = "rate_head.out_proj.weight" in c_sd
        dst_is_direct = getattr(dst_rh, "rate_mode", "s_head_residual") == "direct_log_sigma_over_e"
        mode_changed = (src_rate_knots > 0) and (src_is_direct != dst_is_direct)
        incomp = load_multichan_c_state_dict(
            c_mod,
            c_sd,
            allow_rate_knots_projection=not mode_changed,
            allow_rate_head_upgrade=mode_changed,
            src_rate_e_lo=src_e_lo,
            src_rate_e_hi=src_e_hi,
            allow_slot_cap_upcast=True,
        )
        if mode_changed:
            rate_head_action = "upgraded_zero_offset_init"
        elif src_rate_knots == 0 and getattr(incomp, "missing_keys", None):
            rate_head_action = "zero_offset_init_from_pre_rate_ckpt"
        elif (
            src_rate_knots != dst_rate_knots
            or abs(src_e_lo - dst_e_lo) > 1e-12
            or abs(src_e_hi - dst_e_hi) > 1e-12
        ):
            rate_head_action = "galerkin_projected"
        else:
            rate_head_action = "exact_copy"

    k_sd_up = upcast_slot_cap_state_dict(k_sd, network["kinematics"].state_dict())
    network["kinematics"].load_state_dict(k_sd_up, strict=True)

    ctx_sd_up = upcast_slot_cap_state_dict(ctx_sd, network["context"].state_dict())
    network["context"].load_state_dict(ctx_sd_up, strict=True)

    zmap_mod.load_state_dict(z_sd, strict=True)

    # Re-initialize EMA directly from the warm-started weights at updates = 0.
    ema.updates = 0
    ema.shadow = {name: p.detach().float().clone() for name, p in network.named_parameters() if p.requires_grad}

    return dict(
        stage="WARM_START",
        warm_start_from=src_label,
        weights_mode=weights_mode,
        src_step=int(saved.get("step", 0)),
        src_slot_cap=src_cap,
        dst_slot_cap=dst_cap,
        slot_cap_transition=f"{src_cap} -> {dst_cap}",
        src_rate_knots=src_rate_knots,
        dst_rate_knots=dst_rate_knots,
        rate_knots_transition=f"{src_rate_knots} -> {dst_rate_knots}",
        rate_head_action=rate_head_action,
        src_e_bounds=[src_e_lo, src_e_hi],
        dst_e_bounds=[dst_e_lo, dst_e_hi],
        e_bounds_transition=f"[{src_e_lo:g}, {src_e_hi:g}] -> [{dst_e_lo:g}, {dst_e_hi:g}]",
        src_n_worlds=src_n_worlds,
        dst_n_worlds=dst_n_worlds,
        zmap_vocab_remapped=bool(zmap_vocab_remapped),
        zmap_vocab_source=src_vocab_source,
        zmap_remapped_fields=zmap_remapped_fields,
        start_step=0,
    )


def resolve_max_resident(
    spec: str | int,
    *,
    slot_cap: int = DEFAULT_SLOT_CAP,
    mem_gib: int | None = None,
) -> int:
    """Resolve ``--max-resident`` (positive int or ``"auto"``) scaled safely for ``slot_cap`` and node RAM.

    Under ``"auto"``:
      - ``slot_cap <= 64``: ``96`` on ``>= 400 GiB`` (``gpu&hbm80g``) nodes, ``48`` on ``< 400 GiB`` (``251 GiB`` fallback).
      - ``slot_cap == 120``: ``72`` on ``>= 400 GiB`` nodes, ``36`` on ``< 400 GiB`` fallback nodes (reserving extra
        RAM headroom under ``Swap: 0B`` for two-word 128-bit ``c_mask``/``c_mask_hi`` sidecars and 120-slot gather buffers).
    """
    cap = validate_slot_cap(slot_cap)
    if isinstance(spec, str) and spec.strip().lower() == "auto":
        if mem_gib is None:
            mem_gib = 0
            try:
                with open("/proc/meminfo", encoding="utf-8") as fh:
                    for line in fh:
                        if line.startswith("MemTotal:"):
                            kb = int("".join(ch for ch in line if ch.isdigit()) or "0")
                            mem_gib = kb // 1048576
                            break
            except OSError:
                mem_gib = 0
        if cap >= 120:
            return 72 if int(mem_gib) >= 400 else 36
        return 96 if int(mem_gib) >= 400 else 48
    val = int(spec)
    if val < 1:
        raise ValueError(f"--max-resident must be >= 1 or 'auto', got {spec!r}")
    return val


def validate_trainer_slot_cap_against_registry(slot_cap: int, registry: Mapping[str, Any]) -> int:
    """Fail closed if trainer ``--slot-cap`` is smaller than dataset ``worlds.json`` ``slot_cap``.

    Allows ``slot_cap >= reg_cap`` so elevated-capacity runs (e.g. ``--slot-cap 64`` or ``120``) can
    still train directly on legacy ``slot_cap=33`` datasets via automatic slot padding.
    """
    cap = validate_slot_cap(slot_cap)
    reg_cap = resolve_slot_cap(registry)
    if cap < reg_cap:
        raise ValueError(
            f"Trainer --slot-cap {cap} is smaller than dataset worlds.json slot_cap={reg_cap}; "
            f"pass --slot-cap {reg_cap} (or higher)."
        )
    return reg_cap


def _atomic_save(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".pending")
    torch.save(payload, tmp)
    tmp.replace(path)


def build_zmap_from_registry(registry: dict, seed: int, device: torch.device):
    """Instantiate zp.zmap.ZMap deterministically from multi-channel worlds.json."""
    from zp.zmap import ZMap

    worlds = registry["worlds"]
    vocab = extract_zmap_vocab_from_registry(registry)
    names, releases, tunes = vocab["name"], vocab["release"], vocab["tune"]
    parts = [
        [names.index(str(w["name"])), releases.index(str(w["release"])), tunes.index(str(w["tune"]))]
        for w in worlds
    ]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(70000 + int(seed))
        zmap = ZMap(names, releases, tunes, parts, ndial=int(registry["ndial"]), zdim=int(registry["zdim"]))
    return zmap.to(device)


def rate_step_schedule(
    step: int,
    rate_every: int,
    *,
    rate_loss_weight: float,
    is_log_step: bool,
) -> tuple[bool, float, bool]:
    """Return ``(run_rate, ht_scale, want_stats)`` for exact Horvitz-Thompson ``--rate-every`` scheduling.

    When ``rate_loss_weight > 0`` and ``rate_every = R``:
      - Runs ``ChannelRateManager.loss_and_stats`` ONLY when ``step % R == 0`` with exact unbiased
        Horvitz-Thompson multiplier ``ht_scale = float(R)``, completely skipping its host sync and
        prefix forward/backward on the other ``R - 1`` steps.
      - Sets ``want_stats = True`` on active rate steps when ``R > 1`` (or on ``is_log_step`` when
        ``R == 1``) so windowed ``train/C_rate`` logging stays populated even if ``log_every % R != 0``.
    """
    r_ev = max(1, int(rate_every))
    if float(rate_loss_weight) > 0.0:
        do_rate = (int(step) % r_ev) == 0
        ht_scale = float(r_ev) if do_rate else 0.0
        want_stats = do_rate and (bool(is_log_step) or r_ev > 1)
        return do_rate, ht_scale, want_stats
    return bool(is_log_step), 0.0, bool(is_log_step)


def theory_step_want_stats(
    step: int,
    *,
    t1_every: int,
    log_every: int,
    goal_step: int,
    is_log_step: bool,
    has_t1: bool = True,
    is_periodic: bool = False,
) -> bool:
    """Return True iff theory regularizer should extract scalar telemetry on ``step``.

    Ensures at least one T1 stats capture per ``log_every`` logging window (even when
    ``t1_every > 1`` does not divide ``log_every``) and captures periodic ``grad_ratio_*``
    audits on active theory steps, while eliminating GPU-CPU syncs on all other steps.
    """
    st = int(step)
    t1_ev = max(1, int(t1_every))
    log_ev = max(1, int(log_every))
    is_t1 = bool(has_t1) and (st % t1_ev == 0)
    if not (is_t1 or bool(is_periodic)):
        return False
    if is_t1:
        if bool(is_log_step):
            return True
        if t1_ev > 1:
            next_log = min((((st - 1) // log_ev) + 1) * log_ev, int(goal_step))
            if (st + t1_ev) > next_log:
                return True
    if st in (1, 10, 50) or (st % 100 == 0):
        return True
    if is_t1 and t1_ev > 1 and (st == t1_ev or (st % 100) < t1_ev):
        return True
    return False


def select_diverse_ref_worlds(
    registry: dict[str, Any],
    active_channels: list[str],
    *,
    max_refs: int = 3,
) -> dict[str, list[int]]:
    """Select up to ``max_refs`` deduplicated inclusive reference worlds per channel, prioritizing family diversity."""
    out: dict[str, list[int]] = {}
    worlds = registry.get("worlds", [])
    cap = max(1, int(max_refs))
    for ch in active_channels:
        cands: list[tuple[int, str, tuple[str, str, str]]] = []
        seen_labels: set[tuple[str, str, str]] = set()
        for wi, w in enumerate(worlds):
            if (
                w.get("channel") == ch
                and not w.get("held_out")
                and w.get("selection", "incl") == "incl"
                and not w.get("dial_world")
            ):
                lab = (str(w["name"]), str(w["release"]), str(w["tune"]))
                if lab not in seen_labels:
                    seen_labels.add(lab)
                    cands.append((int(wi), str(w["name"]), lab))
        # Pass 1: 1 representative per unique generator family (e.g. GENIE, NEUT, NuWro)
        refs: list[int] = []
        used_idx: set[int] = set()
        seen_fams: set[str] = set()
        for wi, fam, _ in cands:
            if len(refs) >= cap:
                break
            if fam not in seen_fams:
                seen_fams.add(fam)
                refs.append(wi)
                used_idx.add(wi)
        # Pass 2: fill remaining slots with additional distinct tunes if fewer than cap families exist
        for wi, _, _ in cands:
            if len(refs) >= cap:
                break
            if wi not in used_idx:
                refs.append(wi)
                used_idx.add(wi)
        out[ch] = refs
    return out


def _resolve_ddp_env() -> tuple[bool, int, int, int]:
    """Resolve multi-node/single-node DDP topology from torchrun or Slurm srun env vars.

    Returns ``(ddp, rank, world_size, local_rank)`` and populates ``RANK``/``WORLD_SIZE``/``LOCAL_RANK``
    when launched directly via Slurm ``srun --ntasks=...`` without ``torchrun``.
    """
    if "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        return True, int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]), int(os.environ.get("LOCAL_RANK", "0"))
    if "SLURM_PROCID" in os.environ and int(os.environ.get("SLURM_NTASKS", "1")) > 1:
        rank = int(os.environ["SLURM_PROCID"])
        world_size = int(os.environ["SLURM_NTASKS"])
        local_rank = int(os.environ.get("SLURM_LOCALID", str(rank % max(torch.cuda.device_count(), 1))))
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        os.environ["LOCAL_RANK"] = str(local_rank)
        return True, rank, world_size, local_rank
    return False, 0, 1, 0


class DeterministicSchedule:
    """Resumable weighted schedule assigning (step, rank, microbatch) -> (channel, shard_path, row_offset)."""

    def __init__(self, data_dir: Path, registry: dict, seed: int):
        self.data_dir = data_dir
        self.channels = sorted(registry["channels"].keys())
        self.weights = np.array([float(registry["channels"][ch]["channel_weight"]) for ch in self.channels], dtype=np.float64)
        self.weights /= self.weights.sum()
        self.cdf = np.cumsum(self.weights)
        self.cdf[-1] = 1.0
        self.shards: dict[str, list[str]] = {}
        for ch in self.channels:
            pts = sorted(str(p) for p in (data_dir / "shards").glob(f"ar_mix_{ch}_train_*.pt"))
            if not pts:
                raise FileNotFoundError(f"No train shards found for channel {ch} in {data_dir / 'shards'}")
            self.shards[ch] = pts
        self.seed = int(seed)

    def slot(self, step: int, rank: int, micro_idx: int, world_size: int, n_micro: int, micro_rows: int) -> tuple[str, str, int]:
        """Deterministic assignment: identical channel across all ranks per (step, micro_idx) for zero
        straggler sync wait, with a shared per-slot shard permutation guaranteeing:
          - Strictly distinct shards across all ranks whenever ``len(shards[ch]) >= world_size``.
          - Contiguous strictly disjoint row windows whenever ``len(shards[ch]) < world_size``.
        """
        ch_slot = int(step) * int(n_micro) + int(micro_idx)
        rng_ch = np.random.default_rng(self.seed * 65537 + ch_slot)
        u = float(rng_ch.random())
        ch_idx = int(np.searchsorted(self.cdf, u, side="right"))
        ch = self.channels[min(ch_idx, len(self.channels) - 1)]

        sh_list = self.shards[ch]
        n_sh = len(sh_list)
        rng_sh = np.random.default_rng(self.seed * 131071 + ch_slot)
        perm = rng_sh.permutation(n_sh)
        sh_idx = int(perm[int(rank) % n_sh])
        replica_idx = int(rank) // n_sh
        n_replicas = (int(world_size) + n_sh - 1) // n_sh
        base_blocks = ch_slot * 7919 + sh_idx * 104729
        row_offset = int((base_blocks * n_replicas + replica_idx) * int(micro_rows))
        return ch, sh_list[sh_idx], row_offset


# --------------------------------------------------------------------------- Validation
@torch.no_grad()
def evaluate_validation(
    data_dir: Path,
    registry: dict,
    c,
    k,
    context,
    zmap,
    k_trainer,
    ucat: dict,
    device: torch.device,
    *,
    val_channels: list[str],
    val_rows: int = 1024,
    rate_mgr: ChannelRateManager | None = None,
    sterms: ChannelSTermsManager | None = None,
    gauge_cache: GaugeAnchorCache | None = None,
    step: int = 1,
    pcc_warmup: int = 0,
    ddp: bool = False,
    rank: int = 0,
    world_size: int = 1,
    slot_cap: int | None = None,
    val_cache: dict[tuple, tuple[dict, dict, dict]] | None = None,
) -> dict[str, Any]:
    """Evaluate raw or EMA C + K likelihood on validation shards (sharded across DDP ranks when ddp=True)."""
    import bld65
    import fastsc as FS

    cap_eff = (
        int(getattr(k, "slot_cap", getattr(c, "slot_cap", DEFAULT_SLOT_CAP)))
        if slot_cap is None
        else validate_slot_cap(slot_cap)
    )
    results: dict[str, Any] = {}
    worlds = registry["worlds"]
    trained_world_tbl = torch.tensor(
        [
            (not bool(w.get("held_out"))) and (float(w.get("share", 0.0) or 0.0) > 0.0)
            for w in worlds
        ],
        dtype=torch.bool,
        device=device,
    )
    by_gen_k: dict[str, list[float]] = {}
    by_gen_c: dict[str, list[float]] = {}
    local_channels = (
        [ch for i, ch in enumerate(val_channels) if i % int(world_size) == int(rank)]
        if (ddp and int(world_size) > 1)
        else list(val_channels)
    )

    with k_compile_policy(k, eager=True):
        for ch in local_channels:
            pts = sorted((data_dir / "shards").glob(f"ar_mix_{ch}_val_*.pt"))
            if not pts:
                continue
            cache_key = (str(pts[0]), ch, int(cap_eff), int(val_rows))
            cached = val_cache.get(cache_key) if val_cache is not None else None
            if cached is not None:
                rows, phys, geo = cached
                n_take = (
                    int(rows["zp_world"].shape[0])
                    if "zp_world" in rows
                    else next((int(v.shape[0]) for v in rows.values() if torch.is_tensor(v) and v.ndim >= 1), int(val_rows))
                )
            else:
                raw = torch.load(pts[0], map_location="cpu", weights_only=False)
                bld65.attach_stream(FS)
                tab = FS.RaggedTable(raw, "cpu") if cap_eff == DEFAULT_SLOT_CAP else FS.RaggedTable(raw, "cpu", M=cap_eff)
                tab.path = str(pts[0])
                tab.c65 = bld65.Cand(bld65.side_path(str(pts[0]), "train"), len(tab), "cpu", bld65.rid_base(str(pts[0])))
                n_take = min(len(tab), int(val_rows))
                rows = tab.gather(torch.arange(n_take, dtype=torch.long))
                phys, geo = k_geometry_multichan(k_trainer, ucat, ch, rows, 55021)
                if val_cache is not None:
                    val_cache[cache_key] = (rows, phys, geo)
            phys_d = _to_device(phys, device)
            geo_d = _to_device(geo, device)
            rows_d = _to_device(rows, device)
            if val_cache is not None and device.type == "cpu":
                phys_d = _clone_tree(phys_d)
                geo_d = _clone_tree(geo_d)
                rows_d = _clone_tree(rows_d)

            enc = pack_k_encoded(context(ch, c.reactions[ch], phys_d), rows_d, zmap)
            kloss, k_out = k.nll(enc, geo_d, aux=0.0)
            knll = k_out["nll59"] if "nll59" in k_out else -k_out["lp_split"].sum(1)
            ok_k = geo_d["row_ok"] & torch.isfinite(knll)

            cnll, c_info = c.fast_score_channel(ch, rows_d, node_worlds=None, want_mds_cache=False)
            ok_c = torch.isfinite(cnll) & ~c_info["masked_truth"]

            # Exclude held-out / zero-share worlds (untrained random embeddings!) from primary
            # summary & channel averages so train/* and val_*/* stay 1:1 apples-to-apples.
            zw = rows_d["zp_world"]
            is_trained = torch.where(
                zw >= 0,
                trained_world_tbl[zw.clamp(0, len(worlds) - 1)],
                torch.ones_like(zw, dtype=torch.bool),
            )
            ok_k_tr = ok_k & is_trained
            ok_c_tr = ok_c & is_trained

            ch_rate = float("nan")
            if rate_mgr is not None and getattr(c, "rate_head", None) is not None:
                lpc_val: dict[int, torch.Tensor | None] = {}
                if gauge_cache is not None:
                    if sterms is not None and ch in sterms.by_channel:
                        t_ch = sterms.by_channel[ch]
                        for wi_cc in t_ch.cc_worlds:
                            if step > pcc_warmup:
                                lpc_val[wi_cc] = gauge_cache.get_grid_cc_log_pcc(c, ch, wi_cc, t_ch.pcc_E, step)
                    for wi_cc in rate_mgr.cc_worlds_by_channel.get(ch, []):
                        if wi_cc not in lpc_val and step > pcc_warmup:
                            lpc_val[wi_cc] = gauge_cache.get_grid_cc_log_pcc(
                                c, ch, wi_cc, rate_mgr.specs[wi_cc]["e_grid"], step
                            )
                _, r_st = rate_mgr.loss_and_stats(
                    c,
                    ch,
                    rows_d,
                    mix_mask=None,
                    ok_c=ok_c_tr,
                    lpc_map=lpc_val,
                    step=step,
                    pcc_warmup=pcc_warmup,
                    global_batch=n_take,
                    want_stats=True,
                )
                if r_st["n_rows"] > 0:
                    ch_rate = float(r_st["mean_loss"])

            ch_k = float(knll[ok_k_tr].mean().item()) if bool(ok_k_tr.any()) else float("nan")
            ch_c = float(c_info["nll_list"][ok_c_tr].mean().item()) if bool(ok_c_tr.any()) else float("nan")
            ch_tok = float(c_info["nll_tok"][ok_c_tr].mean().item()) if bool(ok_c_tr.any()) else float("nan")
            ch_mode = float(c_info["nll_mode"][ok_c_tr].mean().item()) if bool(ok_c_tr.any()) else float("nan")
            ch_s = float(c_info["nll_s"][ok_c_tr].mean().item()) if bool(ok_c_tr.any()) else float("nan")
            ch_k_all = float(knll[ok_k].mean().item()) if bool(ok_k.any()) else float("nan")
            ch_c_all = float(c_info["nll_list"][ok_c].mean().item()) if bool(ok_c.any()) else float("nan")
            ch_rec = dict(
                K=round(ch_k, 4),
                C_list=round(ch_c, 4),
                C_tok=round(ch_tok, 4),
                C_mode=round(ch_mode, 4),
                C_s=round(ch_s, 4),
                C_rate=round(ch_rate, 5) if math.isfinite(ch_rate) else float("nan"),
                total_nll=round(ch_k + ch_c, 4),
                total_nll_with_s=round(ch_k + ch_c + ch_s, 4),
                all_rows_total_nll=round(ch_k_all + ch_c_all, 4),
                n=n_take,
                n_trained=int(is_trained.sum().item()),
            )
            if "beam" in rows_d:
                e_beam = rows_d["beam"][:, 0].float()
                for sname, smask in (
                    ("lt8", e_beam < 8.0),
                    ("8_10", (e_beam >= 8.0) & (e_beam < 10.0)),
                    ("ge10", e_beam >= 10.0),
                ):
                    m_tr = is_trained & smask
                    n_tr_s = int(m_tr.sum().item())
                    if n_tr_s > 0:
                        mk_s = ok_k_tr & smask
                        mc_s = ok_c_tr & smask
                        ch_rec[f"n_{sname}"] = n_tr_s
                        ch_rec[f"ok_k_frac_{sname}"] = round(float(mk_s.sum().item()) / float(n_tr_s), 5)
                        if bool(mk_s.any()):
                            ch_rec[f"K_{sname}"] = round(float(knll[mk_s].mean().item()), 4)
                        if bool(mc_s.any()):
                            ch_rec[f"C_list_{sname}"] = round(float(c_info["nll_list"][mc_s].mean().item()), 4)
            results[ch] = ch_rec

            # Per-generator summary (explicitly tracks held-out worlds like GiBUU / hf_qel separately!)
            for wi in torch.unique(zw).tolist():
                gname = f"{worlds[wi]['name']}/{worlds[wi]['tune']}"
                mk = (zw == wi) & ok_k
                mc = (zw == wi) & ok_c
                if bool(mk.any()):
                    by_gen_k.setdefault(gname, []).append(float(knll[mk].mean().item()))
                if bool(mc.any()):
                    by_gen_c.setdefault(gname, []).append(float(c_info["nll_list"][mc].mean().item()))

    if ddp and int(world_size) > 1:
        gathered: list[Any] = [None] * int(world_size)
        dist.all_gather_object(gathered, (results, by_gen_k, by_gen_c))
        merged_results: dict[str, Any] = {}
        merged_gk: dict[str, list[float]] = {}
        merged_gc: dict[str, list[float]] = {}
        for r_part, gk_part, gc_part in gathered:
            merged_results.update(r_part)
            for g, vals in gk_part.items():
                merged_gk.setdefault(g, []).extend(vals)
            for g, vals in gc_part.items():
                merged_gc.setdefault(g, []).extend(vals)
        results = {ch: merged_results[ch] for ch in val_channels if ch in merged_results}
        by_gen_k = merged_gk
        by_gen_c = merged_gc

    gen_summary = {
        g: dict(
            K=round(float(np.mean(by_gen_k[g])), 4) if g in by_gen_k else None,
            C_list=round(float(np.mean(by_gen_c[g])), 4) if g in by_gen_c else None,
        )
        for g in sorted(set(by_gen_k) | set(by_gen_c))
    }
    ch_vals = list(results.values())
    mean_k = float(np.nanmean([v["K"] for v in ch_vals])) if ch_vals else float("nan")
    mean_c = float(np.nanmean([v["C_list"] for v in ch_vals])) if ch_vals else float("nan")
    mean_tok = float(np.nanmean([v["C_tok"] for v in ch_vals])) if ch_vals else float("nan")
    mean_mode = float(np.nanmean([v["C_mode"] for v in ch_vals])) if ch_vals else float("nan")
    mean_s = float(np.nanmean([v["C_s"] for v in ch_vals])) if ch_vals else float("nan")
    finite_rates = [v["C_rate"] for v in ch_vals if math.isfinite(v.get("C_rate", float("nan")))]
    mean_rate = float(np.mean(finite_rates)) if finite_rates else float("nan")
    mean_all = float(np.nanmean([v["all_rows_total_nll"] for v in ch_vals])) if ch_vals else float("nan")
    summary = dict(
        K=round(mean_k, 4),
        C_list=round(mean_c, 4),
        C_tok=round(mean_tok, 4),
        C_mode=round(mean_mode, 4),
        C_s=round(mean_s, 4),
        C_rate=round(mean_rate, 5) if math.isfinite(mean_rate) else float("nan"),
        total_nll=round(mean_k + mean_c, 4),
        total_nll_with_s=round(mean_k + mean_c + mean_s, 4),
        all_rows_total_nll=round(mean_all, 4),
    )
    for sname in ("lt8", "8_10", "ge10"):
        for mkey in ("K", "C_list", "ok_k_frac"):
            key = f"{mkey}_{sname}"
            vals = [float(v[key]) for v in ch_vals if key in v and math.isfinite(float(v[key]))]
            if vals:
                summary[key] = round(float(np.mean(vals)), 5 if mkey == "ok_k_frac" else 4)
    return dict(summary=summary, by_channel=results, by_generator=gen_summary)


# --------------------------------------------------------------------------- Main DDP trainer
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Multi-target, multi-projectile M2 DDP trainer")
    p.add_argument("--data-dir", type=Path, required=True, help="Dataset directory containing worlds.json, shards/, parse/")
    p.add_argument("--run-dir", type=Path, required=True, help="Output directory for checkpoints, logs, and TensorBoard")
    p.add_argument("--updates", type=int, default=62400)
    p.add_argument("--global-batch", type=int, default=4096)
    p.add_argument("--microbatch", type=int, default=1024)
    p.add_argument("--lr-k", type=float, default=2e-3)
    p.add_argument("--lr-c", type=float, default=1e-3)
    p.add_argument(
        "--wd-k-other",
        type=float,
        default=0.0,
        help="Decoupled weight decay on non-embedding K+context params outside role59/xin59/xs_head (0.0=off; norm .weight decays toward 1.0)",
    )
    p.add_argument(
        "--aux-lambda",
        type=float,
        default=0.3,
        help="Initial weight on K auxiliary cosine loss (decayed to 0 over first 30%% of updates; default 0.3)",
    )
    p.add_argument(
        "--skip-grad-norm-k",
        type=float,
        default=500.0,
        help="Skip optimizer step if finite K grad norm exceeds this threshold (<=0 disables; excluded from contract)",
    )
    p.add_argument(
        "--skip-grad-norm-c",
        type=float,
        default=100.0,
        help="Skip optimizer step if finite C grad norm exceeds this threshold (<=0 disables; excluded from contract)",
    )
    p.add_argument(
        "--recover-after-skips",
        type=int,
        default=12,
        help="Auto-recover EMA->RAW and reset K Adam after this many consecutive skipped steps (<=0 disables; excluded from contract)",
    )
    p.add_argument(
        "--max-recovers",
        type=int,
        default=4,
        help="Abort cleanly with diagnostic checkpoint if auto-recoveries exceed this limit (<=0 unlimited; excluded from contract)",
    )
    p.add_argument(
        "--recover-lr-damp",
        type=float,
        default=0.75,
        help="Multiplicative damping applied to K LR on each EMA auto-recovery, in (0, 1] (excluded from contract)",
    )
    p.add_argument("--warmup-steps", type=int, default=300)
    p.add_argument("--pcc-warmup", type=int, default=300)
    p.add_argument("--pcc-lambda", type=float, default=0.10, help="Zero-bias P(CC) gauge anchor weight")
    p.add_argument("--pcc-sub", type=float, default=1.0, help="Fraction of GiBUU rows in P(CC) enumeration (1.0=exact)")
    p.add_argument("--pcc-every", type=int, default=1, help="Run GiBUU option3 every K steps with unbiased Kx Horvitz-Thompson weight")
    p.add_argument("--pcc-refresh-every", type=int, default=400, help="Refresh GaugeAnchorCache grid_cc/ref log P(CC) every N steps (channel-staggered)")
    p.add_argument("--mds-lambda", type=float, default=0.03)
    p.add_argument("--mds-rows", type=int, default=256)
    p.add_argument("--mds-cc-rows", type=int, default=64, help="Per-MDS-step CC-conditioned rows for selection-subset worlds (0=off)")
    p.add_argument("--mds-every", type=int, default=8)
    p.add_argument("--mds-huber-delta", type=float, default=6.0, help="Huber transition for MDS residuals (exact MSE below delta)")
    p.add_argument("--mds-tether-lambda", type=float, default=0.01, help="One-sided radius tether for degree-0 disconnected labels")
    p.add_argument("--mix-frac", type=float, default=0.10, help="Fraction of batch for exact z' convex-mixture supervision")
    p.add_argument("--rate-loss-weight", type=float, default=0.10, help="Weight on absolute cross-section log-rate loss C_rate")
    p.add_argument("--rate-every", type=int, default=1, help="Run C_rate supervision every R steps with exact Rx Horvitz-Thompson weight")
    p.add_argument("--disable-rate-head", action="store_true", help="Disable native C.rate_head attachment and supervision")
    p.add_argument("--rate-knots", type=int, default=5, help="Number of B-spline basis parameters in C.rate_head")
    p.add_argument(
        "--rate-mode",
        choices=("s_head_residual", "direct_log_sigma_over_e"),
        default="s_head_residual",
        help="RateHeadM2 parameterization ('s_head_residual' legacy, or 'direct_log_sigma_over_e' decoupled from s_head)",
    )
    p.add_argument("--rate-huber-delta", type=float, default=1.0, help="Huber transition (nats) for C_rate log-sigma residual")
    p.add_argument("--rate-smooth-weight", type=float, default=1e-3, help="Second-difference smoothness weight on C.rate_head shape")
    p.add_argument(
        "--rate-world-balance",
        choices=("row", "equal"),
        default="row",
        help="Per-world weighting inside C_rate ('row'=legacy batch-fraction weighting, 'equal'=undiluted equal weight per calibrated world)",
    )
    p.add_argument(
        "--rate-eval-all-worlds",
        action="store_true",
        help="Evaluate equal-weight C_rate across ALL calibrated worlds on ALL channels every rate step (~2-3 ms, eliminates channel-weight starvation)",
    )
    p.add_argument(
        "--rate-head-lr-mult",
        type=float,
        default=1.0,
        help="Dedicated LR multiplier for C.rate_head parameters relative to --lr-c (e.g. 5.0 for rapid rate-head convergence)",
    )
    p.add_argument(
        "--allow-rate-head-upgrade",
        action="store_true",
        help="With --init-from, cleanly replace incompatible legacy rate_head weights when upgrading rate_mode/rate_knots",
    )
    p.add_argument("--seed", type=int, default=20261130)
    p.add_argument("--prefetch-workers", type=int, default=2)
    p.add_argument("--prefetch-depth", type=int, default=4)
    p.add_argument("--prefetch-timeout", type=float, default=900.0, help="Per-microbatch prefetch future timeout in seconds (< 1800s NCCL timeout)")
    p.add_argument(
        "--max-resident",
        type=str,
        default="24",
        help="Max resident shards kept open in each prefetch worker's LRU cache (positive int or 'auto')",
    )
    p.add_argument("--lowprio-workers", action="store_true", help="Run prefetch workers at nice(+10) (recommended on shared 2xA100 GPU)")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--validate-every", type=int, default=2000)
    p.add_argument("--checkpoint-every", type=int, default=2000)
    p.add_argument("--stop-after", type=int, default=0, help="If >0, stop cleanly after this update step (smoke gate)")
    p.add_argument("--budget-seconds", type=float, default=0.0, help="If >0, save and exit cleanly before wall-clock limit")
    p.add_argument("--k-backbone", choices=sorted(K_BACKBONE_SPECS), default="base", help="K backbone size ('base' or targeted 'large')")
    p.add_argument(
        "--slot-cap",
        type=int,
        choices=SUPPORTED_SLOT_CAPS,
        default=DEFAULT_SLOT_CAP,
        help="Particle slot capacity (33=stock S_MAX=32, 64=native 64-bit S_MAX=63, 120=two-word 128-bit S_MAX=119)",
    )
    p.add_argument(
        "--qmax",
        type=str,
        default="default",
        help="K91 subsystem/pair excess C2F ceiling QMAX in GeV ('default'=10.0 backward-compatible, 'auto'=ceil(e_hi) for scratch high-E runs, or float in [10, 200])",
    )
    p.add_argument(
        "--init-from-ckpt",
        type=str,
        default="",
        help="Optional source checkpoint to warm-start C/K/context/zmap ONLY when $RUN/checkpoint.pt does not exist",
    )
    p.add_argument(
        "--init-from-worlds",
        type=str,
        default="",
        help="Optional source worlds.json path for remapping ZMap vocab embeddings from pre-zmap_vocab checkpoints",
    )
    p.add_argument(
        "--init-from-weights",
        choices=("ema", "raw"),
        default="ema",
        help="Which weights to load from --init-from-ckpt (default: ema)",
    )
    p.add_argument("--no-compile", action="store_true")
    # Fine-tuning initialization & soft theory penalty hooks (T1 promoted default; pass --theory-penalty-mode none to disable!)
    p.add_argument("--init-from", type=Path, default=None, help="Initialize fresh run_dir from an existing checkpoint for fine-tuning")
    p.add_argument("--init-from-raw", action="store_true", help="With --init-from, load raw weights instead of promoted EMA weights")
    p.add_argument("--ema-decay", type=float, default=0.999, help="EMA decay for ParameterEMA (default 0.999)")
    p.add_argument(
        "--theory-penalty-mode",
        type=str,
        default=DEFAULT_THEORY_PENALTY_MODE,
        help="Soft theory penalty mode: t1 (promoted default, rate_head_theory), none/off (opt-out), t1_t3/t1_t3_extrap, t2/interior_born_cone, t1_t2, t3/twin_stencil, t4/az_n3, or comma-separated",
    )
    p.add_argument("--theory-every", type=int, default=8, help="Run periodic T2/T3/T4 soft theory penalties every K steps")
    p.add_argument("--theory-warmup", type=int, default=0, help="Linear warmup steps for soft theory penalties")
    p.add_argument("--theory-t1-every", type=int, default=1, help="Run T1 zero-sampling rate-head theory penalty every K steps")
    p.add_argument("--theory-t1-weight", type=float, default=0.05, help="Weight on T1 rate-head structural prior")
    p.add_argument("--theory-t1-extrap-scale", type=float, default=1.55, help="Out-of-hull z' extrapolation chord scale for T1")
    p.add_argument("--theory-t1-grad-zmap", action="store_true", help="Allow T1 gradients into ZMap vertex embeddings (default detached)")
    p.add_argument(
        "--theory-t1-vertex-mode",
        choices=("all", "unsupervised_only"),
        default="all",
        help="T1 probe masking on generator vertices ('all'=legacy, 'unsupervised_only'=apply T1 on vertices strictly above E_cal_max while keeping full T1 on interior/extrap)",
    )
    p.add_argument("--theory-t2-weight", type=float, default=0.02, help="Weight on T2 interior/extrapolated Full-Born + Positivity Cone + LFU/CSym penalty")
    p.add_argument("--theory-t2-grad-scope", choices=("c_rate_only", "c_z_rate", "joint_zck"), default="c_z_rate")
    p.add_argument("--theory-t2-grad-routing", choices=("within_cell_centered", "naive", "decoupled_rate_lepton"), default="within_cell_centered")
    p.add_argument("--theory-t2-pool-refresh", type=int, default=200, help="Refresh EMA-drawn auxiliary continuous-z' pool every N steps")
    p.add_argument("--theory-t2-pool-size", type=int, default=8192, help="Unweighted EMA pool size per (channel, probe) for T2/T4")
    p.add_argument("--theory-t2-sample-chunk", type=int, default=16384, help="no_grad sampling batch size for T2 pool refresh (decoupled from backward score_chunk=512)")
    p.add_argument("--theory-t2-n-probes", type=int, default=2, help="Number of interior/extrapolated z' probes per pool refresh")
    p.add_argument("--theory-t2-extrap-frac", type=float, default=0.50, help="Fraction of T2 probes sampled out-of-hull (default 0.50 -> >=50%% extrap!)")
    p.add_argument("--theory-t2-extrap-lo", type=float, default=1.25, help="Lower bound of T2 out-of-hull z' extrapolation scale")
    p.add_argument("--theory-t2-extrap-hi", type=float, default=1.55, help="Upper bound of T2 out-of-hull z' extrapolation scale")
    p.add_argument("--theory-t2-born-n-min", type=float, default=50.0, help="Min Kish N_eff per cell for T2 BornFreeMultiChannel")
    p.add_argument("--theory-t2-dq-fine", type=float, default=0.20, help="Fine |q| cell width (GeV) for T2 BornFreeMultiChannel")
    p.add_argument("--theory-t2-dw-fine", type=float, default=0.10, help="Fine omega cell width (GeV) for T2 BornFreeMultiChannel")
    p.add_argument("--theory-t2-parent-factor", type=int, default=2, help="Coarse parent cell factor for T2 BornFreeMultiChannel")
    p.add_argument("--theory-t2-k-max", type=int, default=6, help="Max Legendre order K_max <= 8 for T2 Full-Born moments")
    p.add_argument("--theory-t2-channels", type=str, default="nu14_Ar40,nu12_Ar40,nu14_C12,nu-14_C12")
    p.add_argument("--theory-t2-max-grad-ratio", type=float, default=0.20, help="Cap ||grad_theory|| / ||grad_nll|| (0 disables cap)")
    p.add_argument("--theory-t3-weight", type=float, default=0.01, help="Weight on T3 4-point Full-Born Twin Stencil penalty")
    p.add_argument("--theory-t3-n-rows", type=int, default=64, help="Max CC rows per periodic T3 twin stencil step")
    p.add_argument("--theory-t3-tail-quantile", type=float, default=0.85, help="Tail-gating quantile for T3 twin stencil")
    p.add_argument("--theory-t3-grad-scope", choices=("joint_zck", "c_z_rate", "k_only"), default="joint_zck")
    p.add_argument("--theory-t3-extrap-frac", type=float, default=0.0, help="Fraction of T3 rows evaluated at detached out-of-hull z_extrap (default 0.0 -> vertex-only)")
    p.add_argument("--theory-t3-extrap-lo", type=float, default=1.25, help="Lower bound of T3 out-of-hull z' extrapolation scale")
    p.add_argument("--theory-t3-extrap-hi", type=float, default=1.55, help="Upper bound of T3 out-of-hull z' extrapolation scale")
    p.add_argument("--theory-t4-weight", type=float, default=0.01, help="Weight on T4 q-frame azimuthal n>=3 suppression")
    p.add_argument("--eval-theory-diagnostics", action="store_true", help="Log val_ema/theory_* diagnostics during validation even when --theory-penalty-mode none")
    p.add_argument(
        "--allow-unsupervised-high-e-rate",
        action="store_true",
        help="Explicit opt-out allowing >10 GeV training even when high-E worlds lack calibrated has_abs_rate=True supervision",
    )
    return p


def main(argv: list[str] | None = None):
    begin = time.monotonic()
    args = build_arg_parser().parse_args(argv)
    if args.wd_k_other < 0.0:
        raise ValueError(f"--wd-k-other must be >= 0.0, got {args.wd_k_other}")
    if args.aux_lambda < 0.0:
        raise ValueError(f"--aux-lambda must be >= 0.0, got {args.aux_lambda}")
    if not (0.0 < args.recover_lr_damp <= 1.0):
        raise ValueError(f"--recover-lr-damp must be in (0.0, 1.0], got {args.recover_lr_damp}")

    os.environ["SC_PARSE61"] = str(args.data_dir / "parse" / "parse61")
    os.environ["SC_PARSE65"] = str(args.data_dir / "parse" / "s0p")
    os.environ.setdefault("SC_CHART91", "1")
    os.environ.setdefault("SC_AZ91", "vm")
    os.environ.setdefault("SC_PRECISION91", "9")
    os.environ.setdefault("SC_TRAIN_PARTNER_WIDTH91", "broad_clip_v1")
    os.environ.setdefault("SC_EXACT_TOPOLOGY91", "1")
    os.environ.setdefault("SC_OPEN_REMNANT91", "1")
    os.environ.setdefault("SC_CHOOSER91", "0")

    # Keep Inductor compilation caches on node-local /tmp so multi-node jobs never contend on $PSCRATCH!
    if "TORCHINDUCTOR_CACHE_DIR" not in os.environ:
        job_id = os.environ.get("SLURM_JOB_ID", "local")
        node_id = os.environ.get("SLURM_NODEID", "0")
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"/tmp/inductor_m2_{job_id}_n{node_id}"

    fast_cfg = M2FastConfig.from_env(default_tier="exact")
    configure_inductor(fast_cfg)

    ddp, rank_env, world_size_env, local_rank = _resolve_ddp_env()
    if ddp:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        try:
            dist.init_process_group("nccl", timeout=timedelta(minutes=30), device_id=device)
        except TypeError:
            dist.init_process_group("nccl", timeout=timedelta(minutes=30))
        rank = dist.get_rank()
        world_size = dist.get_world_size()
    else:
        local_rank = 0
        device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
        rank = 0
        world_size = 1

    torch.set_float32_matmul_precision("high")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(2)
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed)

    assert args.global_batch % (world_size * args.microbatch) == 0, (
        f"global_batch={args.global_batch} must be divisible by world_size*microbatch={world_size * args.microbatch}"
    )
    n_micro = args.global_batch // (world_size * args.microbatch)

    registry = json.loads((args.data_dir / "worlds.json").read_text())
    validate_trainer_slot_cap_against_registry(args.slot_cap, registry)
    e_lo_eff, e_hi_eff = resolve_energy_support(registry)
    allow_high_e_eff = e_hi_eff > MAX_ALLOWED_E_HI + 1e-12
    has_warm_or_resume = bool((args.run_dir / "checkpoint.pt").exists() or args.init_from is not None or args.init_from_ckpt)
    qmax_eff = parse_qmax_arg(args.qmax, e_hi=e_hi_eff, has_warm_or_resume=has_warm_or_resume)
    campaign_profile = str(registry.get("campaign_profile", "v1"))
    active_channels = sorted(registry["channels"].keys())
    ucat = build_unified_open_catalog()

    zmap = build_zmap_from_registry(registry, args.seed, device)
    c = make_multichan_composition(
        ucat,
        zmap,
        channels=active_channels,
        device=device,
        seed=args.seed,
        s_loss=True,
        joint_support=True,
        compile_fast=not args.no_compile,
        rate_head=not args.disable_rate_head,
        rate_knots=args.rate_knots,
        rate_mode=str(args.rate_mode),
        e_lo=e_lo_eff,
        e_hi=e_hi_eff,
        slot_cap=args.slot_cap,
        allow_high_e_beyond_9_gev=allow_high_e_eff,
    )
    k, k_trainer = build_multichan_k(
        zmap,
        seed=args.seed,
        device=device,
        fast_cfg=fast_cfg,
        compile_k=not args.no_compile,
        k_backbone=args.k_backbone,
        slot_cap=args.slot_cap,
        qmax=qmax_eff,
    )
    context = build_multichan_context(ucat, k_backbone=args.k_backbone).to(device)
    context.device_checks = device.type == "cuda"

    # Keep all parameters inside one top-level ModuleDict for clean state_dict & EMA.
    network = torch.nn.ModuleDict({"composition": c, "kinematics": k, "context": context, "zmap": zmap})
    ema = ParameterEMA(network, decay=float(args.ema_decay))

    import stab70

    decay_params = stab70.wd_params(k, ("role59", "xin59", "xs_head"))
    zmap_params = list(zmap.parameters())
    wd_k_zero_params, wd_k_norm_one_params = collect_wd_k_other_params(
        k,
        context,
        exclude_params=decay_params,
        zmap_params=zmap_params,
    )
    zmap_ids = {id(x) for x in zmap_params}
    k_ctx_params = [p_ for p_ in list(k.parameters()) + list(context.parameters()) if id(p_) not in zmap_ids]
    c_params = [p_ for p_ in c.parameters() if id(p_) not in zmap_ids]
    k_group_params = k_ctx_params + zmap_params

    k_flat = FastFlatGrad(k_group_params, world_size, zmap_params=zmap_params, compute_noise=False)
    c_flat = FastFlatGrad(c_params, world_size, compute_noise=False)
    rate_head_lr_mult = float(args.rate_head_lr_mult)
    if rate_head_lr_mult <= 0.0:
        raise ValueError(f"--rate-head-lr-mult must be > 0, got {rate_head_lr_mult}")
    if (abs(rate_head_lr_mult - 1.0) > 1e-12) and (getattr(c, "rate_head", None) is not None):
        rh_ids = {id(x) for x in c.rate_head.parameters()}
        c_non_rh_params = [p_ for p_ in c_params if id(p_) not in rh_ids]
        c_rh_params = [p_ for p_ in c_params if id(p_) in rh_ids]
        opt_groups = [
            {"params": k_group_params, "lr": args.lr_k, "base_lr": args.lr_k},
            {"params": c_non_rh_params, "lr": args.lr_c, "base_lr": args.lr_c},
            {"params": c_rh_params, "lr": args.lr_c * rate_head_lr_mult, "base_lr": args.lr_c * rate_head_lr_mult},
        ]
    else:
        opt_groups = [
            {"params": k_group_params, "lr": args.lr_k, "base_lr": args.lr_k},
            {"params": c_params, "lr": args.lr_c, "base_lr": args.lr_c},
        ]
    optimizer = torch.optim.Adam(
        opt_groups,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=(device.type == "cuda"),
    )

    sterms = ChannelSTermsManager(registry, device=device)
    rate_mgr = (
        ChannelRateManager(
            registry,
            device=device,
            huber_delta=args.rate_huber_delta,
            smooth_weight=args.rate_smooth_weight,
            world_balance=str(args.rate_world_balance),
            e_lo=e_lo_eff,
            e_hi=e_hi_eff,
        )
        if not args.disable_rate_head
        else None
    )
    if (rate_mgr is not None) and allow_high_e_eff and e_hi_eff > 10.0 + 1e-6:
        from .builder import audit_high_e_rate_coverage

        hi_cov = audit_high_e_rate_coverage(registry, fail_if_missing=not bool(args.allow_unsupervised_high_e_rate))
        if rank == 0:
            print(json.dumps(dict(stage="HIGH_E_RATE_COVERAGE", **hi_cov)), flush=True)
    mds = ObservableMDS(
        registry["worlds"],
        lam=args.mds_lambda,
        s0=1.0,
        ema=0.99,
        rows=args.mds_rows,
        every=args.mds_every,
        seed=args.seed,
        rank=rank,
        device=device,
        estimate=True,
        cc_rows=args.mds_cc_rows,
        huber_delta=args.mds_huber_delta,
        tether_lambda=args.mds_tether_lambda,
    )
    gauge_cache = GaugeAnchorCache(
        refresh_every=max(1, int(args.pcc_refresh_every)),
        prune=1e-7,
        beam=64,
        tol=1e-3,
        n_anchor_grid=16,
        stagger_channels=True,
    )

    # Precompute per-channel inclusive reference worlds (family-diverse cap=3, for zero-bias GiBUU P(CC) gauge anchor).
    ref_worlds_by_ch = select_diverse_ref_worlds(registry, active_channels, max_refs=3)

    # Soft theory penalty manager (default T1 rate_head_theory; None when --theory-penalty-mode none -> exact no-op!).
    theory_cfg = TheoryRegularizerConfig(
        mode=str(args.theory_penalty_mode),
        every=int(args.theory_every),
        warmup_steps=int(args.theory_warmup),
        e_lo=e_lo_eff,
        e_hi=e_hi_eff,
        allow_high_e_beyond_9_gev=allow_high_e_eff,
        seed=int(args.seed),
        t1_every=int(args.theory_t1_every),
        t1_weight=float(args.theory_t1_weight),
        t1_extrap_scale=float(args.theory_t1_extrap_scale),
        t1_detach_z=not bool(args.theory_t1_grad_zmap),
        t1_vertex_mode=str(args.theory_t1_vertex_mode),
        t2_weight=float(args.theory_t2_weight),
        t2_grad_scope=str(args.theory_t2_grad_scope),
        t2_grad_routing=str(args.theory_t2_grad_routing),
        t2_pool_refresh_every=int(args.theory_t2_pool_refresh),
        t2_pool_size=int(args.theory_t2_pool_size),
        t2_sample_chunk=int(args.theory_t2_sample_chunk),
        t2_n_probes=int(args.theory_t2_n_probes),
        t2_extrap_frac=float(args.theory_t2_extrap_frac),
        t2_extrap_lo=float(args.theory_t2_extrap_lo),
        t2_extrap_hi=float(args.theory_t2_extrap_hi),
        t2_born_n_min=float(args.theory_t2_born_n_min),
        t2_dq_fine=float(args.theory_t2_dq_fine),
        t2_dw_fine=float(args.theory_t2_dw_fine),
        t2_parent_factor=int(args.theory_t2_parent_factor),
        t2_k_max=int(args.theory_t2_k_max),
        t2_channels=tuple(s.strip() for s in str(args.theory_t2_channels).split(",") if s.strip()),
        t2_max_grad_ratio=float(args.theory_t2_max_grad_ratio),
        t3_weight=float(args.theory_t3_weight),
        t3_n_rows=int(args.theory_t3_n_rows),
        t3_tail_quantile=float(args.theory_t3_tail_quantile),
        t3_grad_scope=str(args.theory_t3_grad_scope),
        t3_extrap_frac=float(args.theory_t3_extrap_frac),
        t3_extrap_lo=float(args.theory_t3_extrap_lo),
        t3_extrap_hi=float(args.theory_t3_extrap_hi),
        t4_weight=float(args.theory_t4_weight),
    )
    theory_mgr = (
        M2TheoryRegularizerManager(theory_cfg, registry, active_channels, c_model=c, device=device)
        if theory_cfg.enabled
        else None
    )
    theory_diag_mgr = (
        theory_mgr
        if theory_mgr is not None
        else (
            M2TheoryRegularizerManager(theory_cfg, registry, active_channels, c_model=c, device=device)
            if bool(args.eval_theory_diagnostics)
            else None
        )
    )

    nuc_table_dev = ucat["nuc"].to(device)
    pdg_table_dev = ucat["pdg"].to(device)
    schedule = DeterministicSchedule(args.data_dir, registry, args.seed)

    args.run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.run_dir / "checkpoint.pt"
    contract = dict(
        version="m2_multichan_trainer_v1",
        plan_sha256=registry["plan_sha256"],
        campaign_profile=campaign_profile,
        e_lo=e_lo_eff,
        e_hi=e_hi_eff,
        holdout_gibuu=bool(registry.get("holdout_gibuu", False)),
        zdim=int(registry["zdim"]),
        ndial=int(registry["ndial"]),
        channels=active_channels,
        updates=args.updates,
        global_batch=args.global_batch,
        microbatch=args.microbatch,
        lr_k=args.lr_k,
        lr_c=args.lr_c,
        pcc_warmup=args.pcc_warmup,
        pcc_lambda=args.pcc_lambda,
        mds_lambda=args.mds_lambda,
        mix_frac=args.mix_frac,
        rate_head=not args.disable_rate_head,
        rate_knots=int(args.rate_knots) if not args.disable_rate_head else 0,
        rate_loss_weight=float(args.rate_loss_weight) if not args.disable_rate_head else 0.0,
        fast_tier=fast_cfg.tier,
        k_backbone=args.k_backbone,
        slot_cap=int(args.slot_cap),
        qmax=float(qmax_eff),
        seed=args.seed,
    )
    if (not args.disable_rate_head) and str(args.rate_mode) != "s_head_residual":
        contract["rate_mode"] = str(args.rate_mode)
    if (not args.disable_rate_head) and bool(args.rate_eval_all_worlds):
        contract["rate_eval_all_worlds"] = True
    if (not args.disable_rate_head) and str(args.rate_world_balance) != "row":
        contract["rate_world_balance"] = str(args.rate_world_balance)
    if (not args.disable_rate_head) and abs(float(args.rate_smooth_weight) - 1e-3) > 1e-12:
        contract["rate_smooth_weight"] = float(args.rate_smooth_weight)
    if (not args.disable_rate_head) and abs(float(args.rate_head_lr_mult) - 1.0) > 1e-12:
        contract["rate_head_lr_mult"] = float(args.rate_head_lr_mult)
    if allow_high_e_eff:
        contract["allow_high_e_beyond_9_gev"] = True
        if registry.get("legacy_e_hi_cap") is not None:
            contract["legacy_e_hi_cap"] = float(registry["legacy_e_hi_cap"])
    if theory_mgr is not None:
        contract["theory_penalty"] = theory_cfg.to_contract_dict()
    if args.init_from is not None:
        contract["init_from"] = str(args.init_from)
        contract["init_from_ema"] = not bool(args.init_from_raw)
    if float(args.wd_k_other) > 0.0:
        contract["wd_k_other"] = float(args.wd_k_other)
    if abs(float(args.aux_lambda) - 0.3) > 1e-12:
        contract["aux_lambda"] = float(args.aux_lambda)

    # Adaptive gradient clipping ring buffers (matching stock M2).
    clip_k_ring = torch.zeros(256, dtype=torch.float32, device=device)
    clip_c_ring = torch.zeros(256, dtype=torch.float32, device=device)
    clip_k_n = 0
    clip_c_n = 0
    consec_skips = 0
    recover_count = 0
    k_lr_damp = 1.0
    start_step = 0

    if ckpt_path.exists():
        saved = torch.load(ckpt_path, map_location=device, weights_only=False)
        _resume_volatile_keys = {"microbatch", "fast_tier"}
        saved_cmp = {kk: vv for kk, vv in saved["contract"].items() if kk not in _resume_volatile_keys}
        saved_cmp.setdefault("k_backbone", "base")
        saved_cmp.setdefault("slot_cap", DEFAULT_SLOT_CAP)
        saved_cmp.setdefault("qmax", DEFAULT_QMAX)
        saved_cmp.setdefault("campaign_profile", "v1")
        saved_cmp.setdefault("e_lo", DEFAULT_E_LO)
        saved_cmp.setdefault("e_hi", DEFAULT_E_HI)
        has_saved_rate_head = any(kk.startswith("composition.rate_head.") for kk in saved["model"])
        if not has_saved_rate_head and "rate_head" not in saved_cmp:
            # Seamless resume from pre-rate-head checkpoints (e.g. step_0100000.pt)
            saved_cmp["rate_head"] = contract["rate_head"]
            saved_cmp["rate_knots"] = contract["rate_knots"]
            saved_cmp["rate_loss_weight"] = contract["rate_loss_weight"]
        now_cmp = {kk: vv for kk, vv in contract.items() if kk not in _resume_volatile_keys}
        if saved_cmp != now_cmp:
            raise ValueError(f"Checkpoint contract mismatch:\n  saved={saved['contract']}\n  now={contract}")
        load_multichan_network_state_dict(network, saved["model"])
        opt_sd = (
            _upgrade_optimizer_state_for_rate_head(saved["optimizer"], c, len(c_params))
            if not has_saved_rate_head
            else saved["optimizer"]
        )
        optimizer.load_state_dict(opt_sd)
        ema.load_state_dict(saved["ema"], device)
        mds.load_state_dict(saved["mds"])
        start_step = int(saved["step"])
        clip_k_ring.copy_(saved["clip_k_ring"].to(device))
        clip_c_ring.copy_(saved["clip_c_ring"].to(device))
        clip_k_n = int(saved["clip_k_n"])
        clip_c_n = int(saved["clip_c_n"])
        recover_count = int(saved.get("recover_count", 0))
        k_lr_damp = float(saved.get("k_lr_damp", 1.0))
        if rank == 0:
            print(
                json.dumps(
                    dict(
                        stage="RESUMED",
                        step=start_step,
                        ckpt=str(ckpt_path),
                        recover_count=recover_count,
                        k_lr_damp=round(k_lr_damp, 6),
                        fast_tier=fast_cfg.tier,
                        prev_fast_tier=saved["contract"].get("fast_tier"),
                    )
                ),
                flush=True,
            )
        del saved
    elif args.init_from is not None:
        init_saved = torch.load(args.init_from, map_location=device, weights_only=False)
        assert_qmax_checkpoint_compatible(qmax_eff, init_saved.get("contract"), context=f"--init-from ({args.init_from})")
        load_multichan_network_state_dict(
            network,
            init_saved["model"],
            allow_rate_head_upgrade=bool(args.allow_rate_head_upgrade),
        )
        used_ema = False
        if (not bool(args.init_from_raw)) and ("ema" in init_saved):
            tmp_ema = ParameterEMA(network, decay=float(args.ema_decay))
            tmp_ema.load_state_dict(init_saved["ema"], device)
            tmp_ema.swap_into(network)
            used_ema = True
        ema = ParameterEMA(network, decay=float(args.ema_decay))
        if "mds" in init_saved:
            try:
                saved_labels = init_saved["mds"].get("labels", [])
                if len(saved_labels) == mds.L:
                    mds.load_state_dict(init_saved["mds"])
            except Exception:
                pass
        if rank == 0:
            print(
                json.dumps(
                    dict(
                        stage="INIT_FROM",
                        ckpt=str(args.init_from),
                        source_step=int(init_saved.get("step", -1)),
                        from_ema=used_ema,
                        theory_modes=list(theory_cfg.modes),
                    )
                ),
                flush=True,
            )
        del init_saved
    elif args.init_from_ckpt:
        ws_receipt = warm_start_multichan_network(
            network,
            ema,
            Path(args.init_from_ckpt),
            target_slot_cap=int(args.slot_cap),
            target_e_lo=e_lo_eff,
            target_e_hi=e_hi_eff,
            target_qmax=qmax_eff,
            weights_mode=args.init_from_weights,
            init_from_worlds=args.init_from_worlds or None,
        )
        if rank == 0:
            print(json.dumps(ws_receipt), flush=True)

    goal_step = args.stop_after if args.stop_after > 0 else args.updates
    writer = None
    if rank == 0:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(str(args.run_dir / "tensorboard"), purge_step=start_step + 1 if start_step else None)
        print(json.dumps(dict(stage="START", start_step=start_step, goal_step=goal_step, world_size=world_size, n_micro=n_micro, contract=contract)), flush=True)

    # Ensure spawned prefetch workers inherit single-threaded BLAS/OpenMP before importing NumPy/PyTorch.
    for _env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_env_k] = "1"

    max_resident_eff = resolve_max_resident(args.max_resident, slot_cap=int(args.slot_cap))

    # Start isolated CPU K-geometry prefetch pool (NumPy IPC eliminates PyTorch DupFd/resource_sharer FD storms).
    pool = ProcessPoolExecutor(
        max_workers=max(1, args.prefetch_workers),
        mp_context=mp.get_context("spawn"),
        initializer=_init_prefetch_worker,
        initargs=(
            str(args.data_dir),
            bool(args.lowprio_workers),
            max_resident_eff,
            int(args.slot_cap),
            float(qmax_eff),
        ),
    )

    def _submit_step(step_idx: int):
        futs = []
        want_t3_step = (
            (theory_mgr is not None)
            and (theory_mgr.t3 is not None)
            and theory_mgr.is_periodic_step(step_idx + 1)
        )
        t3_lim = (
            min(args.microbatch, max(4 * int(theory_cfg.t3_n_rows), int(theory_cfg.t3_n_rows)))
            if want_t3_step
            else 0
        )
        for m_i in range(n_micro):
            ch, sh_path, roff = schedule.slot(step_idx, rank, m_i, world_size, n_micro, args.microbatch)
            lim_i = t3_lim if (m_i == n_micro - 1) else 0
            futs.append(pool.submit(_prepare_microbatch_ipc, ch, sh_path, roff, args.microbatch, step_idx + 1, lim_i))
        return futs

    pending = deque(_submit_step(s) for s in range(start_step, min(start_step + args.prefetch_depth, goal_step)))

    # Validation channel subset (representative across Ar40, C12, O16, p, all 4 flavors).
    val_channels = [ch for ch in ("nu14_Ar40", "nu-14_Ar40", "nu12_Ar40", "nu14_C12", "nu-12_O16", "nu14_p") if ch in active_channels]
    if not val_channels:
        val_channels = active_channels[: min(4, len(active_channels))]

    val_cache: dict[tuple, tuple[dict, dict, dict]] = {}
    pin_ipc = (device.type == "cuda") and (os.environ.get("M2_FAST_PIN_IPC", "1") != "0")

    t_report = time.monotonic()
    step_report = start_step
    t_wait_acc = 0.0
    t_k_acc = 0.0
    t_c_acc = 0.0
    t_mds_acc = 0.0
    t_theory_acc = 0.0
    t_sync_acc = 0.0
    c_rate_win_sum = 0.0
    c_rate_win_rows = 0
    theory_win_sum: dict[str, float] = {}
    theory_win_cnt: dict[str, int] = {}
    last_step = start_step
    gc_was = gc.isenabled()
    gc.disable()

    completed_cleanly = False
    try:
        for step_idx in range(start_step, goal_step):
            step = step_idx + 1
            progress = step_idx / max(args.updates, 1)
            lr_mult = min(step / max(args.warmup_steps, 1), 1.0) * 0.5 * (1.0 + math.cos(math.pi * progress))
            for pg_idx, pg in enumerate(optimizer.param_groups):
                pg["lr"] = pg["base_lr"] * lr_mult * (k_lr_damp if pg_idx == 0 else 1.0)
            aux_val = float(args.aux_lambda) * 0.5 * (1.0 + math.cos(math.pi * min(progress / 0.3, 1.0)))
            aux_arg = k_trainer.FS.aux_arg(aux_val, device) if (not args.no_compile and device.type == "cuda") else aux_val

            k_flat.zero()
            c_flat.zero()

            futs = pending.popleft()
            if step_idx + args.prefetch_depth < goal_step:
                pending.append(_submit_step(step_idx + args.prefetch_depth))
            _tw0 = time.monotonic()
            batches = [
                _unpack_microbatch_ipc(f.result(timeout=args.prefetch_timeout), pin_memory=pin_ipc)
                for f in futs
            ]
            t_wait_acc += time.monotonic() - _tw0

            is_log_step = (step == 1) or (step % args.log_every == 0) or (step >= goal_step)
            want_gpu_ev = is_log_step and (device.type == "cuda") and (rank == 0)
            gpu_k_evs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
            gpu_c_evs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
            gpu_th_evs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
            gpu_sync_evs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
            k_nll_sum = 0.0
            c_nll_sum = 0.0
            c_tok_sum = 0.0
            c_mode_sum = 0.0
            c_s_sum = 0.0
            n_ok_k = 0
            n_ok_c = 0
            gibuu_stats = dict(sel_rows=0, sel_cert=0, pcc_fail=0, pruned_max=0.0, log_pcc=[], log_pcc_ref=[], gauge_loss=0.0)
            mix_rows_total = 0

            do_mds_step = mds.on and (step % mds.every == 0)
            run_rate_step, rate_ht_scale, want_rate_stats = rate_step_schedule(
                step,
                args.rate_every,
                rate_loss_weight=args.rate_loss_weight,
                is_log_step=is_log_step,
            )
            do_all_worlds_rate = (rate_mgr is not None) and bool(args.rate_eval_all_worlds) and run_rate_step
            hold_k_async = (theory_mgr is not None) and theory_mgr.needs_k_grad_on_step(step)
            hold_c_async = ((theory_mgr is not None) and theory_mgr.needs_c_grad_on_step(step)) or do_all_worlds_rate
            last_batch_for_theory: tuple[str, dict[str, torch.Tensor], dict[str, torch.Tensor]] | None = None

            for m_i, (channel, rows_cpu, phys_cpu, geo_cpu, t3_raw_cpu) in enumerate(batches):
                _tk0 = time.monotonic()
                if want_gpu_ev:
                    _ev_k0 = torch.cuda.Event(enable_timing=True)
                    _ev_k0.record()
                rows_d = _to_device(rows_cpu, device)
                phys_d = _to_device(phys_cpu, device)
                geo_d = _to_device(geo_cpu, device)

                # 1. Exact 10% z' convex-mixture supervision on inclusive non-dial rows.
                rows_eff, mix_mask, mix_w_mult = apply_zprime_convex_mixture(
                    rows_d, zmap, mds, channel, step, mix_frac=args.mix_frac, seed=args.seed + 77 + rank * 13 + m_i
                )
                if is_log_step:
                    mix_rows_total += int(mix_mask.sum().item())
                w_base = rows_d["zp_w"].double() * mix_w_mult

                # 2. K forward + backward
                enc = pack_k_encoded(context(channel, c.reactions[channel], phys_d), rows_eff, zmap)
                kloss, k_out = k.nll(enc, geo_d, aux=aux_arg)
                knll = k_out["nll59"] if "nll59" in k_out else -k_out["lp_split"].sum(1)
                ok_k = geo_d["row_ok"] & torch.isfinite(kloss) & torch.isfinite(knll)
                loss_k_mb = torch.where(ok_k, kloss * w_base, torch.zeros_like(kloss)).sum() / float(args.global_batch)
                loss_k_mb.backward()

                if is_log_step:
                    k_nll_sum += float(torch.where(ok_k, knll.detach(), torch.zeros_like(knll)).sum().item())
                    n_ok_k += int(ok_k.sum().item())

                # Overlap async NCCL all-reduce on K+context (non-zmap) on the last microbatch!
                if ddp and m_i == n_micro - 1 and fast_cfg.ddp_overlap_k_sync and not hold_k_async:
                    k_flat.start_async_k_only()
                _tc0 = time.monotonic()
                if want_gpu_ev:
                    _ev_k1 = torch.cuda.Event(enable_timing=True)
                    _ev_k1.record()
                    gpu_k_evs.append((_ev_k0, _ev_k1))
                    _ev_c0 = torch.cuda.Event(enable_timing=True)
                    _ev_c0.record()
                t_k_acc += _tc0 - _tk0

                # 3. C forward + STerms + GiBUU option3 + zero-bias gauge anchor + backward
                node_worlds = sterms.node_worlds(channel)
                want_mds_mb = do_mds_step and (m_i == 0)
                cnll, c_info = c.fast_score_channel(
                    channel,
                    rows_eff,
                    node_worlds=node_worlds if len(node_worlds) > 0 else None,
                    want_mds_cache=want_mds_mb,
                )
                ok_c = torch.isfinite(cnll) & ~c_info["masked_truth"]

                # STerms (non-mixed rows only!)
                lpn = sterms.logp_nodes_from_hs(c, channel, c_info["_hs_nodes"])
                lpc_map: dict[int, torch.Tensor | None] = {}
                T_ch = sterms.by_channel[channel]
                if T_ch.cc_worlds:
                    for wi in T_ch.cc_worlds:
                        if step > args.pcc_warmup:
                            lpc_map[wi] = gauge_cache.get_grid_cc_log_pcc(c, channel, wi, T_ch.pcc_E, step)
                        else:
                            lpc_map[wi] = None
                s_ext, _ = sterms.s_extra(
                    channel,
                    rows_d["zp_world"],
                    rows_d["initial_p4"][:, 0, 0],
                    rows_d["zp_scell"],
                    lpn,
                    lpc_map,
                    ok_c & ~mix_mask,
                    sfac=rows_eff.get("zp_sfac"),
                    c_model=c,
                    h1=c_info.get("_h1"),
                )
                tl = cnll + s_ext

                # CC-only option3 (GiBUU & any selection="cc" world such as Pittsburgh G18_02a:
                # multi-flavor KV-cached + per-row cert + zero-bias gauge anchor)
                sel_rows = (rows_d["zp_sel"] == 1) & ~mix_mask
                w_c = torch.where(sel_rows, torch.zeros_like(w_base), w_base)
                gauge_loss = torch.zeros((), dtype=torch.float64, device=device)
                pcc_every = max(1, int(args.pcc_every))
                do_pcc_step = (step > args.pcc_warmup) and (step % pcc_every == 0)

                if sel_rows is not None and do_pcc_step and bool(sel_rows.any()):
                    idx_sel = (sel_rows & ok_c).nonzero().flatten()
                    if len(idx_sel) > 0:
                        # Unbiased Horvitz-Thompson importance weighting over pcc_every and pcc_sub
                        if args.pcc_sub < 1.0:
                            m_sub = max(1, int(math.ceil(args.pcc_sub * len(idx_sel))))
                            perm_s = torch.randperm(len(idx_sel), device=device)[:m_sub]
                            idx_enum = idx_sel[perm_s]
                            scale_pcc = float(pcc_every) * (float(len(idx_sel)) / float(m_sub))
                        else:
                            idx_enum = idx_sel
                            scale_pcc = float(pcc_every)
                        gibuu_stats["sel_rows"] += int(len(idx_enum))

                        import topo76

                        sub_rows = {kk: vv[idx_enum] for kk, vv in rows_d.items() if torch.is_tensor(vv) and vv.ndim and len(vv) == len(tl)}
                        sub_init = topo76.init_features(sub_rows)
                        for kk in ("zp_world", "zp_dial", "zp_free"):
                            if kk in sub_rows:
                                sub_init[kk] = sub_rows[kk]
                        with c.reaction(channel):
                            try:
                                res = fast_p_cc_grad(c, sub_init, prune=1e-7, beam=64)
                            except AssertionError:
                                res = None
                                gibuu_stats["pcc_fail"] += int(len(idx_enum))

                        if res is not None:
                            lP = res["logP"]
                            cert = (res["bound"] <= 1e-3 * lP.detach().exp()) & torch.isfinite(lP.detach())
                            n_cert = int(cert.sum().item())
                            gibuu_stats["sel_cert"] += n_cert
                            if is_log_step:
                                gibuu_stats["pruned_max"] = max(gibuu_stats["pruned_max"], float(res["bound"].max().item()))
                            if n_cert > 0:
                                cert_idx = idx_enum[cert]
                                lP_cert = lP[cert]
                                w_cert = rows_d["zp_w"][cert_idx].double()
                                w_c = w_c.index_copy(0, cert_idx, w_cert * scale_pcc)
                                tl = tl.index_add(0, cert_idx, lP_cert.to(tl.dtype))
                                if is_log_step:
                                    gibuu_stats["log_pcc"].append(float(lP_cert.detach().mean().item()))

                                # Zero-bias P(CC) gauge anchor toward detached inclusive reference!
                                if args.pcc_lambda > 0.0:
                                    E_cert = rows_d["initial_p4"][cert_idx, 0, 0]
                                    lp_ref = gauge_cache.get_ref_log_pcc(
                                        c, channel, ref_worlds_by_ch.get(channel, []), E_cert, step
                                    )
                                    if lp_ref is not None:
                                        g_term = args.pcc_lambda * ((lP_cert - lp_ref) ** 2) * w_cert * scale_pcc
                                        gauge_loss = g_term.sum() / float(args.global_batch)
                                        if is_log_step:
                                            gibuu_stats["log_pcc_ref"].append(float(lp_ref.mean().item()))
                                            gibuu_stats["gauge_loss"] += float(gauge_loss.detach().item())

                loss_c_mb = (torch.where(ok_c, tl * w_c, torch.zeros_like(tl)).sum() / float(args.global_batch)) + gauge_loss
                if rate_mgr is not None and run_rate_step and (not do_all_worlds_rate):
                    if rate_ht_scale > 0.0:
                        loss_rate_mb, r_stats = rate_mgr.loss_and_stats(
                            c,
                            channel,
                            rows_d,
                            mix_mask=mix_mask,
                            ok_c=ok_c,
                            lpc_map=lpc_map,
                            step=step,
                            pcc_warmup=args.pcc_warmup,
                            global_batch=args.global_batch,
                            want_stats=want_rate_stats,
                        )
                        if r_stats["n_rows"] > 0:
                            loss_c_mb = loss_c_mb + (float(args.rate_loss_weight) * rate_ht_scale) * loss_rate_mb
                    else:
                        with torch.no_grad():
                            _, r_stats = rate_mgr.loss_and_stats(
                                c,
                                channel,
                                rows_d,
                                mix_mask=mix_mask,
                                ok_c=ok_c,
                                lpc_map=lpc_map,
                                step=step,
                                pcc_warmup=args.pcc_warmup,
                                global_batch=args.global_batch,
                                want_stats=want_rate_stats,
                            )
                    if want_rate_stats and r_stats["n_rows"] > 0:
                        c_rate_win_sum += float(r_stats["loss_sum"])
                        c_rate_win_rows += int(r_stats["n_rows"])
                loss_c_mb.backward()
                # Overlap async NCCL all-reduce on C (zmap-free) with MDS re-scoring & penalty backward!
                if ddp and m_i == n_micro - 1 and fast_cfg.ddp_overlap_k_sync and not hold_c_async:
                    c_flat.start_async()
                if theory_mgr is not None and m_i == n_micro - 1 and theory_mgr.t3 is not None and t3_raw_cpu is not None:
                    t3_rows_cpu, t3_phys_cpu = t3_raw_cpu
                    last_batch_for_theory = (channel, t3_rows_cpu, t3_phys_cpu)
                if want_gpu_ev:
                    _ev_c1 = torch.cuda.Event(enable_timing=True)
                    _ev_c1.record()
                    gpu_c_evs.append((_ev_c0, _ev_c1))
                t_c_acc += time.monotonic() - _tc0

                if is_log_step:
                    c_nll_sum += float(torch.where(ok_c, c_info["nll_list"], torch.zeros_like(cnll)).sum().item())
                    c_tok_sum += float(torch.where(ok_c, c_info["nll_tok"], torch.zeros_like(cnll)).sum().item())
                    c_mode_sum += float(torch.where(ok_c, c_info["nll_mode"], torch.zeros_like(cnll)).sum().item())
                    c_s_sum += float(torch.where(ok_c, c_info["nll_s"], torch.zeros_like(cnll)).sum().item())
                    n_ok_c += int(ok_c.sum().item())

                # 4. Observable-only MDS v3 estimator (first microbatch only, no_grad; single shared K/C pass!)
                if want_mds_mb:
                    _tm0 = time.monotonic()
                    ch_mds = mds.choose(channel, rows_d, ok_k, ok_c, step, exclude_mask=mix_mask)
                    ch_cc = None
                    if (channel, "cc") in mds.slice_index and step > args.pcc_warmup:
                        cc_pdg = cc_lepton_pdg(CHANNELS[channel][0])
                        if cc_pdg is not None:
                            sm_b = rows_d["slot_mask"].bool()
                            cls_b = rows_d["classes"].long().clamp(0, len(pdg_table_dev) - 1)
                            is_cc_b = ((pdg_table_dev[cls_b] == int(cc_pdg)) & sm_b).any(dim=1)
                            excl_cc = mix_mask.clone()
                            if ch_mds is not None:
                                excl_cc[ch_mds[0]] = True
                            ch_cc = mds.choose_cc(channel, rows_d, ok_k, ok_c, is_cc_b, step, exclude_mask=excl_cc)

                    if ch_mds is not None or ch_cc is not None:
                        with torch.no_grad():
                            k_obs_own_all = k_observable_nll(k, k_out, geo_d, phys_d, nuc_table_dev)
                            rows_sw = dict(rows_d)
                            w_sw = rows_d["zp_world"].clone()
                            ri_parts, wj_parts = [], []
                            n_incl = 0
                            if ch_mds is not None:
                                ri_i, li_i, lj_i, wj_i = ch_mds
                                w_sw[ri_i] = wj_i
                                ri_parts.append(ri_i)
                                wj_parts.append(wj_i)
                                n_incl = int(len(ri_i))
                            if ch_cc is not None:
                                ri_c, li_c, lj_c, wj_c = ch_cc
                                w_sw[ri_c] = wj_c
                                ri_parts.append(ri_c)
                                wj_parts.append(wj_c)
                            rows_sw["zp_world"] = w_sw
                            n0_sc = k.encoder.scalar[0].in_features
                            base_enc = enc[:5] + (enc[5][:, :n0_sc],)
                            enc_sw = pack_k_encoded(base_enc, rows_sw, zmap)
                            _, o2 = k.nll(enc_sw, geo_d, aux=0.0)
                            k_obs_sw_all = k_observable_nll(k, o2, geo_d, phys_d, nuc_table_dev)
                            ri_cat = torch.cat(ri_parts, dim=0)
                            wj_cat = torch.cat(wj_parts, dim=0)
                            c_tok_sw_cat = c.fast_mds_c_nll_tok(c_info["_mds_c_cache"], ri_cat, wj_cat)

                            if ch_mds is not None:
                                ri_i, li_i, lj_i, _ = ch_mds
                                exc_i = (k_obs_sw_all[ri_i] - k_obs_own_all[ri_i]) + (
                                    c_tok_sw_cat[:n_incl] - c_info["nll_tok"][ri_i]
                                )
                                mds.add(li_i, lj_i, exc_i, channel=channel, selection="incl")

                            if ch_cc is not None:
                                import topo76

                                ri_c, li_c, lj_c, wj_c = ch_cc
                                m_cc = int(len(ri_c))
                                sub_cc = {
                                    kk: vv[ri_c]
                                    for kk, vv in rows_d.items()
                                    if torch.is_tensor(vv) and vv.ndim and len(vv) == len(tl)
                                }
                                sub_cc_init = topo76.init_features(sub_cc)
                                for kk in ("zp_dial", "zp_free"):
                                    if kk in sub_cc:
                                        sub_cc_init[kk] = sub_cc[kk]
                                # Double batch: [own worlds, swapped worlds] in ONE no-grad KV-cached call!
                                dbl_init = {
                                    kk: (torch.cat((vv, vv), dim=0) if torch.is_tensor(vv) and vv.ndim and len(vv) == m_cc else vv)
                                    for kk, vv in sub_cc_init.items()
                                }
                                dbl_init["zp_world"] = torch.cat((sub_cc["zp_world"], wj_c), dim=0)
                                with c.reaction(channel):
                                    try:
                                        res_cc = fast_p_cc_nograd(c, dbl_init, prune=1e-7, beam=64)
                                    except AssertionError:
                                        res_cc = None
                                if res_cc is not None:
                                    lp_all = res_cc["logP"].double()
                                    ct_all = (res_cc["bound"] <= 1e-3 * lp_all.exp()) & torch.isfinite(lp_all)
                                    lp_own, lp_sw = lp_all[:m_cc], lp_all[m_cc:]
                                    ct_both = ct_all[:m_cc] & ct_all[m_cc:]
                                    if bool(ct_both.any()):
                                        exc_c = (
                                            (k_obs_sw_all[ri_c].double() - k_obs_own_all[ri_c].double())
                                            + (c_tok_sw_cat[n_incl:].double() - c_info["nll_tok"][ri_c].double())
                                            + (lp_sw - lp_own)
                                        )
                                        mds.add(
                                            li_c[ct_both],
                                            lj_c[ct_both],
                                            exc_c[ct_both],
                                            channel=channel,
                                            selection="cc",
                                        )
                    t_mds_acc += time.monotonic() - _tm0

            # 5. Update MDS EMA + apply gentle MDS penalty (and log ||grad_mds|| / ||grad_nll|| ratio!)
            _tm1 = time.monotonic()
            mds_loss_val = 0.0
            mds_grad_ratio = None
            if do_mds_step:
                mds.update(ddp=ddp)
            pen = mds.penalty(zmap)
            if pen is not None:
                if is_log_step:
                    mds_loss_val = float(pen.detach().item())
                audit_grad = (step % 100 == 0) or (step in (10, 50, 350))
                if audit_grad:
                    z_slice = k_flat.flat[k_flat.k_only_end :]
                    pre_mds = z_slice.detach().clone()
                    g_nll_norm = float(torch.linalg.vector_norm(pre_mds).item())
                    (pen / float(world_size)).backward()
                    g_mds_norm = float(torch.linalg.vector_norm(z_slice.detach() - pre_mds).item())
                    mds_grad_ratio = g_mds_norm / max(g_nll_norm, 1e-12)
                else:
                    (pen / float(world_size)).backward()
            t_mds_acc += time.monotonic() - _tm1

            # 5a. Equal-weight all-worlds C_rate supervision across ALL channels (DDP-sharded, strictly BEFORE c_flat() sync!)
            if do_all_worlds_rate and rate_mgr is not None:
                _tr0 = time.monotonic()
                if want_gpu_ev:
                    _ev_r0 = torch.cuda.Event(enable_timing=True)
                    _ev_r0.record()
                all_lpc_map: dict[int, torch.Tensor | None] = {}
                if step > args.pcc_warmup:
                    for ch_cc, cc_wis in rate_mgr.cc_worlds_by_channel.items():
                        if ch_cc not in c.reactions:
                            continue
                        for wi_cc in cc_wis:
                            all_lpc_map[wi_cc] = gauge_cache.get_grid_cc_log_pcc(
                                c, ch_cc, wi_cc, rate_mgr.specs[wi_cc]["e_grid"], step
                            )
                if rate_ht_scale > 0.0:
                    loss_rate_all, r_all_st = rate_mgr.all_worlds_loss(
                        c,
                        lpc_map=all_lpc_map,
                        step=step,
                        pcc_warmup=args.pcc_warmup,
                        want_stats=want_rate_stats,
                        rank=rank,
                        world_size=world_size,
                        ddp=ddp,
                    )
                    if r_all_st.get("n_local_worlds", r_all_st["n_worlds"]) > 0 and loss_rate_all.requires_grad:
                        ((float(args.rate_loss_weight) * rate_ht_scale / float(world_size)) * loss_rate_all).backward()
                else:
                    with torch.no_grad():
                        _, r_all_st = rate_mgr.all_worlds_loss(
                            c,
                            lpc_map=all_lpc_map,
                            step=step,
                            pcc_warmup=args.pcc_warmup,
                            want_stats=want_rate_stats,
                            rank=rank,
                            world_size=world_size,
                            ddp=ddp,
                        )
                if want_rate_stats and r_all_st["n_worlds"] > 0:
                    c_rate_win_sum += float(r_all_st["loss_sum"])
                    c_rate_win_rows += int(r_all_st["n_worlds"])
                if want_gpu_ev:
                    _ev_r1 = torch.cuda.Event(enable_timing=True)
                    _ev_r1.record()
                    gpu_c_evs.append((_ev_r0, _ev_r1))
                t_c_acc += time.monotonic() - _tr0

            # 5b. Opt-in soft theory penalties (strictly BEFORE k_flat() / c_flat() DDP sync!)
            if theory_mgr is not None:
                _tth0 = time.monotonic()
                if want_gpu_ev:
                    _ev_th0 = torch.cuda.Event(enable_timing=True)
                    _ev_th0.record()
                want_theory_stats = (rank == 0) and theory_step_want_stats(
                    step,
                    t1_every=theory_cfg.t1_every,
                    log_every=args.log_every,
                    goal_step=goal_step,
                    is_log_step=is_log_step,
                    has_t1=(theory_mgr.t1 is not None),
                    is_periodic=theory_mgr.is_periodic_step(step),
                )
                th_m = theory_mgr.step_backward(
                    step,
                    network=network,
                    ema=ema,
                    k_trainer=k_trainer,
                    ucat=ucat,
                    device=device,
                    world_size=world_size,
                    rank=rank,
                    last_batch=last_batch_for_theory,
                    k_flat=k_flat,
                    c_flat=c_flat,
                    want_stats=want_theory_stats,
                )
                for tk, tv in th_m.items():
                    if math.isfinite(tv):
                        theory_win_sum[tk] = theory_win_sum.get(tk, 0.0) + float(tv)
                        theory_win_cnt[tk] = theory_win_cnt.get(tk, 0) + 1
                if want_gpu_ev:
                    _ev_th1 = torch.cuda.Event(enable_timing=True)
                    _ev_th1.record()
                    gpu_th_evs.append((_ev_th0, _ev_th1))
                t_theory_acc += time.monotonic() - _tth0

            # 6. Finish DDP gradient reduction, adaptive clipping, optimizer step, weight decay, EMA
            _ts0 = time.monotonic()
            if want_gpu_ev:
                _ev_s0 = torch.cuda.Event(enable_timing=True)
                _ev_s0.record()
            k_flat()
            c_flat()

            gn_k = torch.linalg.vector_norm(k_flat.flat)
            gn_c = torch.linalg.vector_norm(c_flat.flat)
            step_ok, grad_status = should_step_gradients(
                gn_k,
                gn_c,
                skip_grad_norm_k=args.skip_grad_norm_k,
                skip_grad_norm_c=args.skip_grad_norm_c,
                ddp=ddp,
            )

            if step_ok:
                consec_skips = 0
                clip_k_ring[clip_k_n % 256] = gn_k.float()
                clip_k_n += 1
                thr_k = 3.0 * clip_k_ring[: min(clip_k_n, 256)].median()
                k_flat.flat.mul_(torch.clamp(thr_k / (gn_k + 1e-6), max=1.0))

                clip_c_ring[clip_c_n % 256] = gn_c.float()
                clip_c_n += 1
                thr_c = 3.0 * clip_c_ring[: min(clip_c_n, 256)].median()
                c_flat.flat.mul_(torch.clamp(thr_c / (gn_c + 1e-6), max=1.0))

                optimizer.step()
                cur_lr_k = optimizer.param_groups[0]["lr"]
                with torch.no_grad():
                    if decay_params:
                        torch._foreach_mul_([param for _, param in decay_params], 1.0 - cur_lr_k * 0.1)
                    if args.wd_k_other > 0.0:
                        wd_factor = 1.0 - cur_lr_k * float(args.wd_k_other)
                        if wd_k_zero_params:
                            torch._foreach_mul_(wd_k_zero_params, wd_factor)
                        if wd_k_norm_one_params:
                            torch._foreach_mul_(wd_k_norm_one_params, wd_factor)
                            torch._foreach_add_(wd_k_norm_one_params, 1.0 - wd_factor)
                ema.update(network)
            else:
                consec_skips += 1
                k_flat.zero()
                c_flat.zero()
                if rank == 0:
                    if grad_status == "skip_exploding":
                        print(
                            json.dumps(
                                dict(
                                    stage="SKIP_EXPLODING_GRAD_STEP",
                                    step=step,
                                    consec_skips=consec_skips,
                                    gn_k=float(gn_k),
                                    gn_c=float(gn_c),
                                    skip_grad_norm_k=float(args.skip_grad_norm_k),
                                    skip_grad_norm_c=float(args.skip_grad_norm_c),
                                )
                            ),
                            flush=True,
                        )
                    else:
                        print(
                            json.dumps(
                                dict(
                                    stage="SKIP_NONFINITE_STEP",
                                    step=step,
                                    consec_skips=consec_skips,
                                    gn_k=float(gn_k),
                                    gn_c=float(gn_c),
                                )
                            ),
                            flush=True,
                        )
                if args.recover_after_skips > 0 and consec_skips >= int(args.recover_after_skips):
                    recover_count += 1
                    if args.max_recovers > 0 and recover_count > int(args.max_recovers):
                        abort_ckpt = args.run_dir / "checkpoints" / f"abort_step_{step:07d}.pt"
                        if rank == 0:
                            abort_state = dict(
                                contract=contract,
                                step=step,
                                model=network.state_dict(),
                                optimizer=optimizer.state_dict(),
                                ema=ema.state_dict(),
                                mds=mds.state_dict(),
                                zmap_vocab=getattr(zmap, "vocab", None) or extract_zmap_vocab_from_registry(registry),
                                clip_k_ring=clip_k_ring.cpu(),
                                clip_c_ring=clip_c_ring.cpu(),
                                clip_k_n=clip_k_n,
                                clip_c_n=clip_c_n,
                                recover_count=recover_count,
                                k_lr_damp=k_lr_damp,
                                abort_reason="consec_skips_exhausted",
                            )
                            _atomic_save(abort_ckpt, abort_state)
                            print(
                                json.dumps(
                                    dict(
                                        stage="ABORT_CONSEC_SKIPS_EXHAUSTED",
                                        step=step,
                                        consec_skips=consec_skips,
                                        recover_count=recover_count,
                                        max_recovers=int(args.max_recovers),
                                        k_lr_damp=round(k_lr_damp, 6),
                                        gn_k=float(gn_k),
                                        gn_c=float(gn_c),
                                        abort_ckpt=str(abort_ckpt),
                                        k_norms=compute_k_weight_norms(k),
                                    )
                                ),
                                flush=True,
                            )
                            if writer is not None:
                                writer.flush()
                        if ddp:
                            dist.barrier()
                        raise RuntimeError(
                            f"Aborted at step {step}: consec_skips={consec_skips} exhausted max_recovers={args.max_recovers} "
                            f"(diagnostic checkpoint saved to {abort_ckpt})"
                        )
                    cleared_k_opt = recover_from_ema_and_reset_optimizer(network, ema, optimizer, k_group_idx=0, ddp=ddp)
                    k_lr_damp *= float(args.recover_lr_damp)
                    clip_k_ring.zero_()
                    clip_k_n = 0
                    consec_skips = 0
                    if rank == 0:
                        print(
                            json.dumps(
                                dict(
                                    stage="AUTO_RECOVER_EMA_TO_RAW",
                                    step=step,
                                    recover_count=recover_count,
                                    max_recovers=int(args.max_recovers),
                                    k_lr_damp=round(k_lr_damp, 6),
                                    cleared_k_opt_states=cleared_k_opt,
                                    gn_k=float(gn_k),
                                    gn_c=float(gn_c),
                                    k_norms=compute_k_weight_norms(k),
                                )
                            ),
                            flush=True,
                        )

            last_step = step

            if want_gpu_ev:
                _ev_s1 = torch.cuda.Event(enable_timing=True)
                _ev_s1.record()
                gpu_sync_evs.append((_ev_s0, _ev_s1))
            t_sync_acc += time.monotonic() - _ts0

            # Budget check every 25 steps
            stop_now = step >= goal_step
            if args.budget_seconds > 0 and step % 25 == 0:
                due = torch.tensor(int(time.monotonic() - begin >= args.budget_seconds), dtype=torch.int32, device=device)
                if ddp:
                    dist.all_reduce(due, op=dist.ReduceOp.MAX)
                if bool(due.item()):
                    stop_now = True

            # Periodic logging
            if step == 1 or step % args.log_every == 0 or stop_now:
                now = time.monotonic()
                dt = max(now - t_report, 1e-6)
                n_rep = max(step - step_report, 1)
                s_per_upd = dt / n_rep
                rows_per_s = args.global_batch / s_per_upd
                ms_break = dict(
                    wait=round(1000.0 * t_wait_acc / n_rep, 1),
                    k=round(1000.0 * t_k_acc / n_rep, 1),
                    c=round(1000.0 * t_c_acc / n_rep, 1),
                    mds=round(1000.0 * t_mds_acc / n_rep, 1),
                    sync=round(1000.0 * t_sync_acc / n_rep, 1),
                )
                if theory_mgr is not None:
                    ms_break["theory"] = round(1000.0 * t_theory_acc / n_rep, 1)
                t_wait_acc = t_k_acc = t_c_acc = t_mds_acc = t_theory_acc = t_sync_acc = 0.0
                t_report, step_report = now, step
                win_rate_sum, win_rate_rows = c_rate_win_sum, c_rate_win_rows
                c_rate_win_sum, c_rate_win_rows = 0.0, 0
                win_theory_means = {
                    tk: theory_win_sum[tk] / float(theory_win_cnt[tk])
                    for tk in sorted(theory_win_sum.keys())
                    if theory_win_cnt.get(tk, 0) > 0
                }
                theory_win_sum.clear()
                theory_win_cnt.clear()

                if rank == 0:
                    gpu_ms_break = None
                    if want_gpu_ev and gpu_sync_evs:
                        gpu_sync_evs[-1][1].synchronize()
                        gpu_ms_break = dict(
                            k=round(sum(a.elapsed_time(b) for a, b in gpu_k_evs), 1),
                            c=round(sum(a.elapsed_time(b) for a, b in gpu_c_evs), 1),
                            sync=round(sum(a.elapsed_time(b) for a, b in gpu_sync_evs), 1),
                        )
                        if theory_mgr is not None and gpu_th_evs:
                            gpu_ms_break["theory"] = round(sum(a.elapsed_time(b) for a, b in gpu_th_evs), 1)
                    k_mean = k_nll_sum / max(n_ok_k, 1)
                    c_mean = c_nll_sum / max(n_ok_c, 1)
                    ct_mean = c_tok_sum / max(n_ok_c, 1)
                    cm_mean = c_mode_sum / max(n_ok_c, 1)
                    cs_mean = c_s_sum / max(n_ok_c, 1)
                    cr_mean = (win_rate_sum / win_rate_rows) if win_rate_rows > 0 else 0.0
                    mds_st = mds.stats()
                    lp_mean = float(np.mean(gibuu_stats["log_pcc"])) if gibuu_stats["log_pcc"] else None
                    lpr_mean = float(np.mean(gibuu_stats["log_pcc_ref"])) if gibuu_stats["log_pcc_ref"] else None
                    k_norms = compute_k_weight_norms(k)
                    rec = dict(
                        step=step,
                        K=round(k_mean, 4),
                        C_list=round(c_mean, 4),
                        C_tok=round(ct_mean, 4),
                        C_mode=round(cm_mean, 4),
                        C_s=round(cs_mean, 4),
                        C_rate=round(cr_mean, 5) if (rate_mgr is not None and win_rate_rows > 0) else None,
                        rate_rows=win_rate_rows,
                        gn_k=round(float(gn_k.item()), 3),
                        gn_c=round(float(gn_c.item()), 3),
                        lr_k=round(optimizer.param_groups[0]["lr"], 6),
                        k_norms=k_norms,
                        consec_skips=consec_skips,
                        recover_count=recover_count,
                        k_lr_damp=round(k_lr_damp, 6),
                        s_per_upd=round(s_per_upd, 4),
                        rows_per_s=round(rows_per_s, 1),
                        ms=ms_break,
                        mix_rows=mix_rows_total,
                        mds_loss=round(mds_loss_val, 5),
                        mds_D_mean=mds_st["D_mean"],
                        mds_D_max=mds_st["D_max"],
                        mds_cc_D_mean=mds_st.get("cc_D_mean"),
                        mds_cc_pairs=mds_st.get("cc_known_pairs", 0),
                        mds_grad_ratio=round(mds_grad_ratio, 4) if mds_grad_ratio is not None else None,
                        gibuu_sel=gibuu_stats["sel_rows"],
                        gibuu_cert=gibuu_stats["sel_cert"],
                        gibuu_fail=gibuu_stats["pcc_fail"],
                        gibuu_pruned_max=round(gibuu_stats["pruned_max"], 6),
                        gibuu_log_pcc=round(lp_mean, 4) if lp_mean is not None else None,
                        gibuu_log_pcc_ref=round(lpr_mean, 4) if lpr_mean is not None else None,
                        elapsed_s=round(now - begin, 1),
                    )
                    if win_theory_means:
                        rec["theory"] = {tk: round(tv, 5) for tk, tv in win_theory_means.items()}
                    if gpu_ms_break is not None:
                        rec["gpu_ms"] = gpu_ms_break
                    if device.type == "cuda":
                        rec["vram_gib"] = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
                        rec["vram_res_gib"] = round(torch.cuda.max_memory_reserved(device) / (1024**3), 2)
                    print(json.dumps(rec), flush=True)
                    if writer is not None:
                        writer.add_scalar("train/K", k_mean, step)
                        writer.add_scalar("train/C_list", c_mean, step)
                        writer.add_scalar("train/C_tok", ct_mean, step)
                        writer.add_scalar("train/C_mode", cm_mean, step)
                        writer.add_scalar("train/C_s", cs_mean, step)
                        if rate_mgr is not None and win_rate_rows > 0:
                            writer.add_scalar("train/C_rate", cr_mean, step)
                        writer.add_scalar("train/total_nll", k_mean + c_mean, step)
                        writer.add_scalar("train/total_nll_with_s", k_mean + c_mean + cs_mean, step)
                        writer.add_scalar("train/grad_norm_K", float(gn_k.item()), step)
                        writer.add_scalar("train/grad_norm_C", float(gn_c.item()), step)
                        writer.add_scalar("train/lr_K", optimizer.param_groups[0]["lr"], step)
                        writer.add_scalar("speed/s_per_update", s_per_upd, step)
                        writer.add_scalar("speed/rows_per_s", rows_per_s, step)
                        writer.add_scalar("mds/loss", mds_loss_val, step)
                        if mds_st["D_mean"] is not None:
                            writer.add_scalar("mds/D_mean", mds_st["D_mean"], step)
                            writer.add_scalar("mds/D_max", mds_st["D_max"], step)
                        if mds_st.get("cc_D_mean") is not None:
                            writer.add_scalar("mds/cc_D_mean", mds_st["cc_D_mean"], step)
                            writer.add_scalar("mds/cc_known_pairs", mds_st.get("cc_known_pairs", 0), step)
                        if mds_grad_ratio is not None:
                            writer.add_scalar("mds/grad_ratio", mds_grad_ratio, step)
                        if gibuu_stats["sel_rows"] > 0:
                            writer.add_scalar("gibuu/cert_frac", gibuu_stats["sel_cert"] / gibuu_stats["sel_rows"], step)
                            writer.add_scalar("gibuu/pruned_max", gibuu_stats["pruned_max"], step)
                            writer.add_scalar("gibuu/pcc_fail", gibuu_stats["pcc_fail"], step)
                        if lp_mean is not None:
                            writer.add_scalar("gibuu/P_cc", math.exp(lp_mean), step)
                        if lpr_mean is not None:
                            writer.add_scalar("gibuu/P_cc_ref", math.exp(lpr_mean), step)
                        for tk, tv in win_theory_means.items():
                            if math.isfinite(tv):
                                writer.add_scalar(f"train/theory_{tk}", tv, step)
                        writer.add_scalar("diag/k_phi_max", k_norms["k_phi_max"], step)
                        writer.add_scalar("diag/k_psi_max", k_norms["k_psi_max"], step)
                        writer.add_scalar("diag/k_enc_norm2_max", k_norms["k_enc_norm2_max"], step)
                        writer.add_scalar("diag/k_max_param", k_norms["k_max_param"], step)
                        writer.add_scalar("diag/consec_skips", consec_skips, step)
                        writer.add_scalar("diag/recover_count", recover_count, step)
                        writer.add_scalar("diag/k_lr_damp", k_lr_damp, step)
                        writer.flush()

            # Periodic validation + GC + checkpointing
            do_val = (step % args.validate_every == 0) or stop_now
            do_ckpt = (step % args.checkpoint_every == 0) or stop_now
            if do_val or do_ckpt:
                gc.collect()
            if do_val:
                network.eval()
                val_raw = evaluate_validation(
                    args.data_dir,
                    registry,
                    c,
                    k,
                    context,
                    zmap,
                    k_trainer,
                    ucat,
                    device,
                    val_channels=val_channels,
                    rate_mgr=rate_mgr,
                    sterms=sterms,
                    gauge_cache=gauge_cache,
                    step=step,
                    pcc_warmup=args.pcc_warmup,
                    ddp=ddp,
                    rank=rank,
                    world_size=world_size,
                    slot_cap=int(args.slot_cap),
                    val_cache=val_cache,
                )
                backup = ema.swap_into(network)
                val_ema = evaluate_validation(
                    args.data_dir,
                    registry,
                    c,
                    k,
                    context,
                    zmap,
                    k_trainer,
                    ucat,
                    device,
                    val_channels=val_channels,
                    rate_mgr=rate_mgr,
                    sterms=sterms,
                    gauge_cache=gauge_cache,
                    step=step,
                    pcc_warmup=args.pcc_warmup,
                    ddp=ddp,
                    rank=rank,
                    world_size=world_size,
                    slot_cap=int(args.slot_cap),
                    val_cache=val_cache,
                )
                val_theory_ema: dict[str, float] = {}
                if theory_diag_mgr is not None and rank == 0:
                    val_theory_ema = theory_diag_mgr.evaluate_validation_diagnostics(
                        network=network, k_trainer=k_trainer, ucat=ucat, device=device, step=step
                    )
                ema.restore_from(network, backup)
                network.train()
                if rank == 0:
                    val_payload = dict(stage="VAL", step=step, raw=val_raw, ema=val_ema)
                    if val_theory_ema:
                        val_payload["ema_theory"] = {tk: round(tv, 5) for tk, tv in val_theory_ema.items() if math.isfinite(tv)}
                    print(json.dumps(val_payload), flush=True)
                    if writer is not None:
                        for arm, vr in (("val_raw", val_raw), ("val_ema", val_ema)):
                            sm = vr.get("summary") or {}
                            for sk in (
                                "total_nll",
                                "total_nll_with_s",
                                "all_rows_total_nll",
                                "K",
                                "C_list",
                                "C_tok",
                                "C_mode",
                                "C_s",
                                "C_rate",
                                "K_lt8",
                                "K_8_10",
                                "K_ge10",
                                "C_list_lt8",
                                "C_list_8_10",
                                "C_list_ge10",
                                "ok_k_frac_ge10",
                            ):
                                if sk in sm and math.isfinite(sm[sk]):
                                    writer.add_scalar(f"{arm}/{sk}", sm[sk], step)
                            for ch_name, met in vr["by_channel"].items():
                                writer.add_scalar(f"{arm}/{ch_name}/K", met["K"], step)
                                writer.add_scalar(f"{arm}/{ch_name}/C_list", met["C_list"], step)
                                if "C_rate" in met and math.isfinite(met["C_rate"]):
                                    writer.add_scalar(f"{arm}/{ch_name}/C_rate", met["C_rate"], step)
                                if "total_nll" in met and math.isfinite(met["total_nll"]):
                                    writer.add_scalar(f"{arm}/{ch_name}/total_nll", met["total_nll"], step)
                                for sname in ("lt8", "8_10", "ge10"):
                                    for key in (f"K_{sname}", f"C_list_{sname}", f"ok_k_frac_{sname}"):
                                        if key in met and math.isfinite(float(met[key])):
                                            writer.add_scalar(f"{arm}/{ch_name}/{key}", float(met[key]), step)
                            for g_name, met in vr["by_generator"].items():
                                safe_g = g_name.replace("/", "_")
                                if met["K"] is not None:
                                    writer.add_scalar(f"{arm}_gen/{safe_g}/K", met["K"], step)
                                if met["C_list"] is not None:
                                    writer.add_scalar(f"{arm}_gen/{safe_g}/C_list", met["C_list"], step)
                                if met["K"] is not None and met["C_list"] is not None:
                                    writer.add_scalar(f"{arm}_gen/{safe_g}/total_nll", met["K"] + met["C_list"], step)
                        for tk, tv in val_theory_ema.items():
                            if math.isfinite(tv):
                                writer.add_scalar(f"val_ema/theory_{tk}", tv, step)
                        writer.flush()
            if do_val and ddp:
                dist.barrier()

            if do_ckpt and rank == 0:
                state = dict(
                    contract=contract,
                    step=step,
                    model=network.state_dict(),
                    optimizer=optimizer.state_dict(),
                    ema=ema.state_dict(),
                    mds=mds.state_dict(),
                    zmap_vocab=getattr(zmap, "vocab", None) or extract_zmap_vocab_from_registry(registry),
                    clip_k_ring=clip_k_ring.cpu(),
                    clip_c_ring=clip_c_ring.cpu(),
                    clip_k_n=clip_k_n,
                    clip_c_n=clip_c_n,
                    recover_count=recover_count,
                    k_lr_damp=k_lr_damp,
                )
                _atomic_save(ckpt_path, state)
                pinned = args.run_dir / "checkpoints" / f"step_{step:07d}.pt"
                pinned.parent.mkdir(parents=True, exist_ok=True)
                if not pinned.exists():
                    os.link(ckpt_path, pinned)
                print(json.dumps(dict(stage="CHECKPOINT", step=step, path=str(pinned), stop=stop_now)), flush=True)
            if do_ckpt and ddp:
                dist.barrier()

            if stop_now:
                break
        completed_cleanly = True
    finally:
        if gc_was:
            gc.enable()
        pool.shutdown(wait=True, cancel_futures=True)
        if writer is not None:
            writer.close()
        if rank == 0:
            print(json.dumps(dict(stage="DONE", step=last_step, goal=goal_step, elapsed_s=round(time.monotonic() - begin, 1))), flush=True)
        if ddp and completed_cleanly:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
