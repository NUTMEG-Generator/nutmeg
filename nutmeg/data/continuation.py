from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from torch import Tensor

CONTINUATION_TARGET_POLICY_METADATA_V2 = "metadata_continuation_v2"
CONTINUATION_TARGET_POLICY_HEURISTIC_V1 = "heuristic_v1"
CONTINUATION_TARGET_POLICY_GENERATED_SAMPLED_V1 = "generated_sampled_continuation_v1"

PROCESS_METADATA_KEYS = ("em", "cc", "nc", "qel", "mec", "res", "dis", "coh")
CURRENT_METADATA_KEYS = ("em", "cc", "nc")
METADATA_TENSOR_KEYS = tuple(f"metadata_{key}" for key in PROCESS_METADATA_KEYS)

NEUTRINO_PDGS = frozenset({12, -12, 14, -14, 16, -16})
CHARGED_LEPTON_PDGS = frozenset({11, -11, 13, -13, 15, -15})
LEPTON_PDGS = NEUTRINO_PDGS | CHARGED_LEPTON_PDGS

CHARGED_LEPTON_BY_NEUTRINO = {
    12: 11,
    -12: -11,
    14: 13,
    -14: -13,
    16: 15,
    -16: -15,
}

DEFAULT_EXPECTED_PDG_BY_PROJECTILE = {
    11: 11,
    -11: -11,
    13: 13,
    -13: -13,
    15: 15,
    -15: -15,
    12: 11,
    -12: -11,
    14: 13,
    -14: -13,
    16: 15,
    -16: -15,
}


def normalize_continuation_target_policy(value: Any | None) -> str:
    if value is None:
        return CONTINUATION_TARGET_POLICY_METADATA_V2
    policy = str(value).strip().lower()
    if policy in {"", "metadata", "metadata_continuation", "metadata_v2"}:
        return CONTINUATION_TARGET_POLICY_METADATA_V2
    if policy in {"heuristic", "legacy", "legacy_heuristic", "heuristic_v1"}:
        return CONTINUATION_TARGET_POLICY_HEURISTIC_V1
    if policy in {"generated", "generated_sampled", "generated_sampled_continuation", "generated_sampled_continuation_v1"}:
        return CONTINUATION_TARGET_POLICY_GENERATED_SAMPLED_V1
    if policy != CONTINUATION_TARGET_POLICY_METADATA_V2:
        raise ValueError(f"unknown flow.distinguished.target_policy={value!r}")
    return policy


def _fallback_numpy(projectile_pdg: np.ndarray, fallback_map: Mapping[int, int] | None = None) -> np.ndarray:
    mapping = dict(DEFAULT_EXPECTED_PDG_BY_PROJECTILE)
    if fallback_map:
        mapping.update({int(key): int(value) for key, value in fallback_map.items()})
    return np.asarray([mapping.get(int(pdg), int(pdg)) for pdg in projectile_pdg.reshape(-1)], dtype=np.int64).reshape(projectile_pdg.shape)


def _metadata_bool_numpy(metadata: Mapping[str, Any] | None, key: str, shape: tuple[int, ...]) -> np.ndarray | None:
    if not metadata or key not in metadata:
        return None
    value = np.asarray(metadata[key], dtype=bool)
    if value.shape == shape:
        return value.copy()
    if value.size == 1:
        return np.full(shape, bool(value.reshape(())), dtype=bool)
    if value.size == int(np.prod(shape)):
        return value.reshape(shape).copy()
    return np.broadcast_to(value, shape).copy()


def resolve_continuation_target_pdg_numpy(
    projectile_pdg: np.ndarray,
    metadata: Mapping[str, Any] | None = None,
    *,
    policy: str | None = None,
    fallback_map: Mapping[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return expected continuation PDG and a flag marking heuristic fallback rows."""

    projectile = np.asarray(projectile_pdg, dtype=np.int64)
    target = _fallback_numpy(projectile, fallback_map=fallback_map)
    fallback = np.ones(projectile.shape, dtype=bool)
    if normalize_continuation_target_policy(policy) == CONTINUATION_TARGET_POLICY_HEURISTIC_V1:
        return target, fallback

    cc = _metadata_bool_numpy(metadata, "cc", projectile.shape)
    nc = _metadata_bool_numpy(metadata, "nc", projectile.shape)
    em = _metadata_bool_numpy(metadata, "em", projectile.shape)
    if cc is None and nc is None and em is None:
        return target, fallback
    cc = np.zeros(projectile.shape, dtype=bool) if cc is None else cc
    nc = np.zeros(projectile.shape, dtype=bool) if nc is None else nc
    em = np.zeros(projectile.shape, dtype=bool) if em is None else em
    unambiguous = (cc.astype(np.int8) + nc.astype(np.int8) + em.astype(np.int8)) == 1
    neutrino = np.isin(projectile, tuple(NEUTRINO_PDGS))
    charged_lepton = np.isin(projectile, tuple(CHARGED_LEPTON_PDGS))

    nc_use = unambiguous & nc & neutrino
    target[nc_use] = projectile[nc_use]
    fallback[nc_use] = False

    cc_use = unambiguous & cc & neutrino
    if np.any(cc_use):
        charged = _fallback_numpy(projectile[cc_use], fallback_map=CHARGED_LEPTON_BY_NEUTRINO)
        target[cc_use] = charged
        fallback[cc_use] = False

    em_use = unambiguous & em & charged_lepton
    target[em_use] = projectile[em_use]
    fallback[em_use] = False
    return target, fallback


def _fallback_torch(projectile_pdg: Tensor, fallback_map: Mapping[int, int] | None = None) -> Tensor:
    mapping = dict(DEFAULT_EXPECTED_PDG_BY_PROJECTILE)
    if fallback_map:
        mapping.update({int(key): int(value) for key, value in fallback_map.items()})
    out = projectile_pdg.clone()
    for source, target in mapping.items():
        out = torch.where(projectile_pdg == int(source), torch.full_like(out, int(target)), out)
    return out


def metadata_flags_from_batch(batch: Mapping[str, Any], batch_size: int, device: torch.device | str | None = None) -> dict[str, Tensor]:
    flags: dict[str, Tensor] = {}
    for key in PROCESS_METADATA_KEYS:
        tensor_key = f"metadata_{key}"
        if tensor_key in batch:
            flags[key] = torch.as_tensor(batch[tensor_key], device=device, dtype=torch.bool).reshape(batch_size)
    raw = batch.get("metadata")
    if isinstance(raw, Mapping):
        for key in PROCESS_METADATA_KEYS:
            if key in flags or key not in raw:
                continue
            flags[key] = torch.as_tensor(raw[key], device=device, dtype=torch.bool).reshape(batch_size)
    return flags


def resolve_continuation_target_pdg_torch(
    projectile_pdg: Tensor,
    metadata: Mapping[str, Tensor] | None = None,
    *,
    policy: str | None = None,
    fallback_map: Mapping[int, int] | None = None,
) -> tuple[Tensor, Tensor]:
    """Torch equivalent of :func:`resolve_continuation_target_pdg_numpy`."""

    projectile = projectile_pdg.long()
    target = _fallback_torch(projectile, fallback_map=fallback_map)
    fallback = torch.ones(projectile.shape, dtype=torch.bool, device=projectile.device)
    if normalize_continuation_target_policy(policy) == CONTINUATION_TARGET_POLICY_HEURISTIC_V1:
        return target, fallback

    metadata = metadata or {}
    cc = metadata.get("cc")
    nc = metadata.get("nc")
    em = metadata.get("em")
    if cc is None and nc is None and em is None:
        return target, fallback
    cc_t = torch.zeros_like(fallback) if cc is None else cc.to(device=projectile.device, dtype=torch.bool).reshape(projectile.shape)
    nc_t = torch.zeros_like(fallback) if nc is None else nc.to(device=projectile.device, dtype=torch.bool).reshape(projectile.shape)
    em_t = torch.zeros_like(fallback) if em is None else em.to(device=projectile.device, dtype=torch.bool).reshape(projectile.shape)
    unambiguous = (cc_t.long() + nc_t.long() + em_t.long()) == 1

    neutrino = torch.zeros_like(fallback)
    for pdg in NEUTRINO_PDGS:
        neutrino |= projectile == int(pdg)
    charged_lepton = torch.zeros_like(fallback)
    for pdg in CHARGED_LEPTON_PDGS:
        charged_lepton |= projectile == int(pdg)

    nc_use = unambiguous & nc_t & neutrino
    target = torch.where(nc_use, projectile, target)
    fallback = torch.where(nc_use, torch.zeros_like(fallback), fallback)

    cc_use = unambiguous & cc_t & neutrino
    charged_target = _fallback_torch(projectile, fallback_map=CHARGED_LEPTON_BY_NEUTRINO)
    target = torch.where(cc_use, charged_target, target)
    fallback = torch.where(cc_use, torch.zeros_like(fallback), fallback)

    em_use = unambiguous & em_t & charged_lepton
    target = torch.where(em_use, projectile, target)
    fallback = torch.where(em_use, torch.zeros_like(fallback), fallback)
    return target, fallback
