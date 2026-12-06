from __future__ import annotations

from typing import Any

import numpy as np
import torch

FINAL_ORDERING_MOMENTUM_DESC = "momentum_desc"


def sort_final_particles_momentum_desc_event(event: dict[str, Any]) -> dict[str, Any]:
    """Sort one event's active ordinary final particles by descending physical |p3|."""

    if "final_mask" not in event or "final_p3" not in event:
        return dict(event)
    mask = event["final_mask"]
    p3 = event["final_p3"]
    if torch.is_tensor(mask) or torch.is_tensor(p3):
        return _sort_event_torch(event)
    return _sort_event_numpy(event)


def sort_final_particles_momentum_desc_batch(batch: dict[str, Any]) -> dict[str, Any]:
    """Sort batch final-particle fields whose leading dimensions are [B, K]."""

    if "final_mask" not in batch or "final_p3" not in batch:
        return dict(batch)
    mask = batch["final_mask"]
    p3 = batch["final_p3"]
    if torch.is_tensor(mask) or torch.is_tensor(p3):
        return _sort_batch_torch(batch)
    return _sort_batch_numpy(batch)


def _sort_event_torch(event: dict[str, Any]) -> dict[str, Any]:
    mask = torch.as_tensor(event["final_mask"], dtype=torch.bool).reshape(-1)
    p3 = torch.as_tensor(event["final_p3"], dtype=torch.float32).reshape(mask.shape[0], 3)
    order = _torch_order(mask.unsqueeze(0), p3.unsqueeze(0)).squeeze(0)
    out = dict(event)
    k = int(mask.shape[0])
    for key, value in event.items():
        if torch.is_tensor(value) and value.ndim >= 1 and value.shape[0] == k:
            out[key] = value.index_select(0, order.to(value.device))
    return out


def _sort_event_numpy(event: dict[str, Any]) -> dict[str, Any]:
    mask = np.asarray(event["final_mask"], dtype=bool).reshape(-1)
    p3 = np.asarray(event["final_p3"], dtype=np.float32).reshape(mask.shape[0], 3)
    order = _numpy_order(mask[None, :], p3[None, :, :])[0]
    out = dict(event)
    k = int(mask.shape[0])
    for key, value in event.items():
        arr = np.asarray(value)
        if arr.ndim >= 1 and arr.shape[0] == k:
            out[key] = arr[order]
    return out


def _sort_batch_torch(batch: dict[str, Any]) -> dict[str, Any]:
    mask = torch.as_tensor(batch["final_mask"], dtype=torch.bool)
    p3 = torch.as_tensor(batch["final_p3"], dtype=torch.float32)
    if mask.ndim != 2 or p3.ndim != 3:
        return dict(batch)
    order = _torch_order(mask, p3)
    out = dict(batch)
    b, k = mask.shape
    for key, value in batch.items():
        if not torch.is_tensor(value) or value.ndim < 2 or value.shape[0] != b or value.shape[1] != k:
            continue
        gather_index = order.to(value.device)
        while gather_index.ndim < value.ndim:
            gather_index = gather_index.unsqueeze(-1)
        gather_index = gather_index.expand(*value.shape)
        out[key] = value.gather(dim=1, index=gather_index)
    return out


def _sort_batch_numpy(batch: dict[str, Any]) -> dict[str, Any]:
    mask = np.asarray(batch["final_mask"], dtype=bool)
    p3 = np.asarray(batch["final_p3"], dtype=np.float32)
    if mask.ndim != 2 or p3.ndim != 3:
        return dict(batch)
    order = _numpy_order(mask, p3)
    out = dict(batch)
    b, k = mask.shape
    rows = np.arange(b)[:, None]
    for key, value in batch.items():
        arr = np.asarray(value)
        if arr.ndim < 2 or arr.shape[0] != b or arr.shape[1] != k:
            continue
        out[key] = arr[rows, order]
    return out


def _torch_order(mask: torch.Tensor, p3: torch.Tensor) -> torch.Tensor:
    pmag = torch.linalg.vector_norm(p3, dim=-1)
    sort_key = torch.where(mask.bool(), -pmag, torch.full_like(pmag, float("inf")))
    return torch.argsort(sort_key, dim=1, stable=True)


def _numpy_order(mask: np.ndarray, p3: np.ndarray) -> np.ndarray:
    pmag = np.linalg.norm(p3, axis=-1)
    sort_key = np.where(mask.astype(bool), -pmag, np.inf)
    return np.argsort(sort_key, axis=1, kind="stable")
