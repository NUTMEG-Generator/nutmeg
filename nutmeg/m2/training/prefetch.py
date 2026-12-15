"""Isolated CPU prefetch worker pool for M2 K91 teacher-forcing geometry (zero ``_runtime``)."""
from __future__ import annotations

import os
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..channels import build_unified_open_catalog
from ..data.ragged_stream import RaggedTable
from ..geometry.parse_candidates import Cand, rid_base
from ..kinematics import _make_k_trainer_handle, k_geometry_multichan
from ..qmax import DEFAULT_QMAX, validate_qmax
from ..slot_cap import DEFAULT_SLOT_CAP, validate_slot_cap

_WORKER_STATE: dict[str, Any] = {}
_IPC_BF16_TAG = "__m2_bf16_u16__"
_IPC_RAW_NP_TAG = "__m2_raw_np__"


def side_path_65(src: str | Path, kind: str, parse65_dir: str | Path) -> str:
    """Resolve S0P candidate sidecar path for shard ``src`` under ``parse65_dir/parse/``."""
    return str(Path(parse65_dir) / "parse" / f"{kind}__{Path(src).stem}.npz")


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
    """Initialize one isolated worker process with its own RaggedTable LRU and stateless K91 handle."""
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
    parse65_dir = str(Path(data_dir) / "parse" / "s0p")
    os.environ["SC_PARSE61"] = str(Path(data_dir) / "parse" / "parse61")
    os.environ["SC_PARSE65"] = parse65_dir
    ucat = build_unified_open_catalog()
    _WORKER_STATE.update(
        data_dir=Path(data_dir),
        parse65_dir=parse65_dir,
        trainer=_make_k_trainer_handle(qmax_val, cap),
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
        cap = int(_WORKER_STATE.get("slot_cap", DEFAULT_SLOT_CAP))
        try:
            raw = torch.load(shard_path, map_location="cpu", weights_only=False, mmap=True)
        except Exception:
            raw = torch.load(shard_path, map_location="cpu", weights_only=False)
        tab = RaggedTable(raw, "cpu", M=cap)
        tab.path = shard_path
        sp = side_path_65(shard_path, "train", _WORKER_STATE["parse65_dir"])
        if os.path.isfile(sp):
            tab.c65 = Cand(sp, len(tab), "cpu", rid_base(shard_path))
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
