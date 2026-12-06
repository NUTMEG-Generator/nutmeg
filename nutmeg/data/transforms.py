from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F

from .continuation import LEPTON_PDGS, resolve_continuation_target_pdg_torch


@dataclass(frozen=True)
class P4TransformConfig:
    E0_GeV: float = 1.0
    p0_GeV: float = 1.0
    epsilon: float = 1.0e-6
    p3_coordinates: str = "cartesian_asinh"

    def __post_init__(self) -> None:
        object.__setattr__(self, "p3_coordinates", normalize_p3_coordinates(self.p3_coordinates))


P3_COORDINATES_CARTESIAN_ASINH = "cartesian_asinh"
P3_COORDINATES_LOG_SPHERICAL_STEREOGRAPHIC = "log_spherical_stereographic"
P3_COORDINATES_Q_ALIGNED_SCALED_CARTESIAN = "q_aligned_scaled_cartesian"
P3_COORDINATES_HADRONIC_CM_SCALED_CARTESIAN = "hadronic_cm_scaled_cartesian"
P3_COORDINATES_HADRONIC_CM_SPHERICAL = "hadronic_cm_spherical"
P3_COORDINATES_HADRONIC_CM_UNIT_VECTOR = "hadronic_cm_unit_vector"
P3_COORDINATES_HADRONIC_CM_UNIT_VECTOR_SOFTPLUS = "hadronic_cm_unit_vector_softplus"
P3_COORDINATE_ALIASES = {
    "cartesian": P3_COORDINATES_CARTESIAN_ASINH,
    "asinh_cartesian": P3_COORDINATES_CARTESIAN_ASINH,
    P3_COORDINATES_CARTESIAN_ASINH: P3_COORDINATES_CARTESIAN_ASINH,
    "stereographic": P3_COORDINATES_LOG_SPHERICAL_STEREOGRAPHIC,
    "log_stereographic": P3_COORDINATES_LOG_SPHERICAL_STEREOGRAPHIC,
    "log_spherical": P3_COORDINATES_LOG_SPHERICAL_STEREOGRAPHIC,
    P3_COORDINATES_LOG_SPHERICAL_STEREOGRAPHIC: P3_COORDINATES_LOG_SPHERICAL_STEREOGRAPHIC,
    "q_frame": P3_COORDINATES_Q_ALIGNED_SCALED_CARTESIAN,
    "q_aligned": P3_COORDINATES_Q_ALIGNED_SCALED_CARTESIAN,
    "q_scaled_cartesian": P3_COORDINATES_Q_ALIGNED_SCALED_CARTESIAN,
    "q_frame_scaled_cartesian": P3_COORDINATES_Q_ALIGNED_SCALED_CARTESIAN,
    P3_COORDINATES_Q_ALIGNED_SCALED_CARTESIAN: P3_COORDINATES_Q_ALIGNED_SCALED_CARTESIAN,
    "hadronic_cm": P3_COORDINATES_HADRONIC_CM_SCALED_CARTESIAN,
    "hadronic_cm_frame": P3_COORDINATES_HADRONIC_CM_SCALED_CARTESIAN,
    "residual_cm": P3_COORDINATES_HADRONIC_CM_SCALED_CARTESIAN,
    "residual_cm_frame": P3_COORDINATES_HADRONIC_CM_SCALED_CARTESIAN,
    "cm_frame": P3_COORDINATES_HADRONIC_CM_SCALED_CARTESIAN,
    "cm_scaled_cartesian": P3_COORDINATES_HADRONIC_CM_SCALED_CARTESIAN,
    P3_COORDINATES_HADRONIC_CM_SCALED_CARTESIAN: P3_COORDINATES_HADRONIC_CM_SCALED_CARTESIAN,
    "hadcm_spherical": P3_COORDINATES_HADRONIC_CM_SPHERICAL,
    "residual_cm_spherical": P3_COORDINATES_HADRONIC_CM_SPHERICAL,
    P3_COORDINATES_HADRONIC_CM_SPHERICAL: P3_COORDINATES_HADRONIC_CM_SPHERICAL,
    "hadcm_unit": P3_COORDINATES_HADRONIC_CM_UNIT_VECTOR,
    "hadcm_unit_vector": P3_COORDINATES_HADRONIC_CM_UNIT_VECTOR,
    "hadronic_cm_unit": P3_COORDINATES_HADRONIC_CM_UNIT_VECTOR,
    "residual_cm_unit": P3_COORDINATES_HADRONIC_CM_UNIT_VECTOR,
    "residual_cm_unit_vector": P3_COORDINATES_HADRONIC_CM_UNIT_VECTOR,
    "hadronic_cm_mag_unit": P3_COORDINATES_HADRONIC_CM_UNIT_VECTOR,
    P3_COORDINATES_HADRONIC_CM_UNIT_VECTOR: P3_COORDINATES_HADRONIC_CM_UNIT_VECTOR,
    "hadcm_unit_softplus": P3_COORDINATES_HADRONIC_CM_UNIT_VECTOR_SOFTPLUS,
    "hadcm_unit_vector_softplus": P3_COORDINATES_HADRONIC_CM_UNIT_VECTOR_SOFTPLUS,
    "hadronic_cm_unit_softplus": P3_COORDINATES_HADRONIC_CM_UNIT_VECTOR_SOFTPLUS,
    "residual_cm_unit_softplus": P3_COORDINATES_HADRONIC_CM_UNIT_VECTOR_SOFTPLUS,
    "residual_cm_unit_vector_softplus": P3_COORDINATES_HADRONIC_CM_UNIT_VECTOR_SOFTPLUS,
    "hadcm_softplus_unit": P3_COORDINATES_HADRONIC_CM_UNIT_VECTOR_SOFTPLUS,
    P3_COORDINATES_HADRONIC_CM_UNIT_VECTOR_SOFTPLUS: P3_COORDINATES_HADRONIC_CM_UNIT_VECTOR_SOFTPLUS,
}
P3_EVENT_CONTEXT_COORDINATES = {
    P3_COORDINATES_Q_ALIGNED_SCALED_CARTESIAN,
    P3_COORDINATES_HADRONIC_CM_SCALED_CARTESIAN,
    P3_COORDINATES_HADRONIC_CM_SPHERICAL,
    P3_COORDINATES_HADRONIC_CM_UNIT_VECTOR,
    P3_COORDINATES_HADRONIC_CM_UNIT_VECTOR_SOFTPLUS,
}


def normalize_p3_coordinates(value: str | None) -> str:
    key = str(value or P3_COORDINATES_CARTESIAN_ASINH).strip().lower()
    try:
        return P3_COORDINATE_ALIASES[key]
    except KeyError as exc:
        valid = ", ".join(sorted(set(P3_COORDINATE_ALIASES.values())))
        raise ValueError(f"unknown preprocess.p3_coordinates={value!r}; expected one of: {valid}") from exc


def p3_coordinates_require_event_context(value: str | P4TransformConfig | None) -> bool:
    mode = value.p3_coordinates if isinstance(value, P4TransformConfig) else value
    return normalize_p3_coordinates(mode) in P3_EVENT_CONTEXT_COORDINATES


def p3_feature_dim(value: str | P4TransformConfig | None) -> int:
    mode = value.p3_coordinates if isinstance(value, P4TransformConfig) else value
    return 4 if normalize_p3_coordinates(mode) in {P3_COORDINATES_HADRONIC_CM_UNIT_VECTOR, P3_COORDINATES_HADRONIC_CM_UNIT_VECTOR_SOFTPLUS} else 3


def transform_config_from_mapping(data: dict[str, Any] | None) -> P4TransformConfig:
    data = data if isinstance(data, dict) else {}
    allowed = {key: data[key] for key in ("E0_GeV", "p0_GeV", "epsilon", "p3_coordinates") if key in data}
    # Accepted resolved configs can contain YAML scientific-notation scalars
    # such as ``1e-06`` that PyYAML 1.1 loads as strings. Dataclass type
    # annotations do not coerce them, so normalize the numeric fields before
    # they reach torch arithmetic.
    for key in ("E0_GeV", "p0_GeV", "epsilon"):
        if key in allowed:
            allowed[key] = float(allowed[key])
    if "momentum_coordinates" in data and "p3_coordinates" not in allowed:
        allowed["p3_coordinates"] = data["momentum_coordinates"]
    return P4TransformConfig(**allowed)


@dataclass(frozen=True)
class P4Stats:
    mean: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    std: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)

    @classmethod
    def from_tensor(cls, transformed: torch.Tensor, mask: torch.Tensor | None = None) -> "P4Stats":
        return cls.from_values(transformed, mask)

    @classmethod
    def from_values(cls, transformed: torch.Tensor, mask: torch.Tensor | None = None) -> "P4Stats":
        values = _masked_values(transformed, mask, 4)
        if values.numel() == 0:
            return cls()
        mean = values.mean(dim=0)
        std = _safe_std(values)
        return cls(tuple(float(x) for x in mean), tuple(float(x) for x in std))

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> "P4Stats":
        return cls(tuple(data.get("mean", (0, 0, 0, 0))), tuple(data.get("std", (1, 1, 1, 1))))

    def to_dict(self) -> dict[str, list[float]]:
        data = asdict(self)
        return {"mean": list(data["mean"]), "std": list(data["std"])}


@dataclass(frozen=True)
class P3Stats:
    mean: tuple[float, ...] = (0.0, 0.0, 0.0)
    std: tuple[float, ...] = (1.0, 1.0, 1.0)

    @classmethod
    def from_tensor(cls, transformed: torch.Tensor, mask: torch.Tensor | None = None) -> "P3Stats":
        feature_dim = int(transformed.shape[-1])
        values = _masked_values(transformed, mask, feature_dim)
        if values.numel() == 0:
            return cls((0.0,) * feature_dim, (1.0,) * feature_dim)
        mean = values.mean(dim=0)
        std = _safe_std(values)
        return cls(tuple(float(x) for x in mean), tuple(float(x) for x in std))

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> "P3Stats":
        return cls(tuple(data.get("mean", (0, 0, 0))), tuple(data.get("std", (1, 1, 1))))

    def to_dict(self) -> dict[str, list[float]]:
        data = asdict(self)
        return {"mean": list(data["mean"]), "std": list(data["std"])}


@dataclass(frozen=True)
class ScalarStats:
    mean: tuple[float] = (0.0,)
    std: tuple[float] = (1.0,)
    E0_GeV: float = 1.0

    @classmethod
    def from_tensor(cls, transformed: torch.Tensor, mask: torch.Tensor | None = None, E0_GeV: float = 1.0) -> "ScalarStats":
        values = transformed.reshape(-1, 1)
        if mask is not None:
            values = values[mask.reshape(-1)]
        if values.numel() == 0:
            return cls(E0_GeV=E0_GeV)
        mean = values.mean(dim=0)
        std = _safe_std(values)
        return cls((float(mean.item()),), (float(std.item()),), E0_GeV)

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> "ScalarStats":
        mean = data.get("mean", (0.0,))
        std = data.get("std", (1.0,))
        if isinstance(mean, (int, float)):
            mean = (float(mean),)
        if isinstance(std, (int, float)):
            std = (float(std),)
        return cls(tuple(mean), tuple(std), float(data.get("E0_GeV", 1.0)))

    def to_dict(self) -> dict[str, object]:
        return {"mean": list(self.mean), "std": list(self.std), "E0_GeV": self.E0_GeV}


def _masked_values(values: torch.Tensor, mask: torch.Tensor | None, dim: int) -> torch.Tensor:
    values = values.reshape(*values.shape[:-1], dim)
    if mask is not None:
        values = values[mask]
    return values.reshape(-1, dim)


def _safe_std(values: torch.Tensor) -> torch.Tensor:
    std = values.std(dim=0, unbiased=False).clamp_min(1.0e-8)
    return torch.where(std < 1.0e-6, torch.ones_like(std), std)


def _stats_tensors(stats: P4Stats | P3Stats | ScalarStats, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mean = torch.tensor(stats.mean, dtype=like.dtype, device=like.device)
    std = torch.tensor(stats.std, dtype=like.dtype, device=like.device).clamp_min(1.0e-8)
    return mean, std


def _safe_unit(vec: torch.Tensor, eps: float = 1.0e-12) -> torch.Tensor:
    norm = torch.linalg.vector_norm(vec, dim=-1, keepdim=True).clamp_min(float(eps))
    return vec / norm


def _softplus_inverse(x: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.clamp_min(float(eps))
    return torch.where(x > 20.0, x, x + torch.log(-torch.expm1(-x)))


def _is_in_int_set(values: torch.Tensor, allowed: set[int]) -> torch.Tensor:
    out = torch.zeros(values.shape, dtype=torch.bool, device=values.device)
    for value in sorted(allowed):
        out |= values == int(value)
    return out


def _mass_for_pdg_tensor(pdg: torch.Tensor) -> torch.Tensor:
    abs_pdg = pdg.long().abs()
    mass = torch.zeros(abs_pdg.shape, dtype=torch.float32, device=abs_pdg.device)
    for value, m in (
        (11, 0.00051099895),
        (13, 0.1056583755),
        (15, 1.77686),
        (22, 0.0),
        (111, 0.1349768),
        (211, 0.13957039),
        (311, 0.497611),
        (130, 0.497611),
        (310, 0.497611),
        (321, 0.493677),
        (2112, 0.9395654133),
        (2212, 0.9382720813),
    ):
        mass = torch.where(abs_pdg == int(value), torch.full_like(mass, float(m)), mass)
    # GENIE/PDG ion code: 10LZZZAAAI. This is only a fallback for transform
    # geometry; event-specific encoded masses are preferred when available.
    ion = abs_pdg >= 1_000_000_000
    approx_A = ((abs_pdg // 10) % 1000).to(dtype=mass.dtype)
    mass = torch.where(ion & (approx_A > 0), approx_A * 0.93149410242, mass)
    return mass


def _lorentz_boost(p4: torch.Tensor, beta: torch.Tensor, eps: float = 1.0e-12) -> torch.Tensor:
    """Boost p4 by velocity beta using E' = gamma(E - beta dot p)."""

    beta = beta.to(device=p4.device, dtype=p4.dtype)
    spatial = p4[..., 1:4]
    while beta.ndim < spatial.ndim:
        beta = beta.unsqueeze(-2)
    energy = p4[..., 0]
    beta2_raw = beta.square().sum(dim=-1, keepdim=True)
    max_beta2 = 1.0 - max(float(eps), 1.0e-9)
    beta = torch.where(beta2_raw > max_beta2, beta * torch.sqrt(torch.as_tensor(max_beta2, dtype=p4.dtype, device=p4.device) / beta2_raw.clamp_min(eps)), beta)
    beta2 = beta.square().sum(dim=-1)
    bp = (spatial * beta).sum(dim=-1)
    gamma = torch.rsqrt((1.0 - beta2).clamp_min(float(eps)))
    factor = ((gamma - 1.0) * bp / beta2.clamp_min(float(eps))) - gamma * energy
    boosted_spatial = spatial + factor.unsqueeze(-1) * beta
    boosted_energy = gamma * (energy - bp)
    return torch.cat((boosted_energy.unsqueeze(-1), boosted_spatial), dim=-1)


def _flatten_event_context_tensor(
    value: torch.Tensor | None,
    event_shape: tuple[int, ...],
    trailing_dims: int,
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
    name: str,
) -> torch.Tensor | None:
    if value is None:
        return None
    tensor = torch.as_tensor(value, device=device)
    if dtype is not None:
        tensor = tensor.to(dtype=dtype)
    if trailing_dims == 0:
        if event_shape:
            if tensor.shape != event_shape and tensor.numel() != math.prod(event_shape):
                raise ValueError(f"{name} must have event shape {event_shape}, got {tuple(tensor.shape)}")
            return tensor.reshape(-1)
        return tensor.reshape(1)
    if event_shape:
        if tuple(tensor.shape[: len(event_shape)]) != event_shape:
            raise ValueError(f"{name} must start with event shape {event_shape}, got {tuple(tensor.shape)}")
        return tensor.reshape(-1, *tensor.shape[-trailing_dims:])
    return tensor.reshape(1, *tensor.shape[-trailing_dims:])


def _flatten_event_scalar(
    value: torch.Tensor | None,
    event_shape: tuple[int, ...],
    *,
    device: torch.device,
    name: str,
) -> torch.Tensor | None:
    if value is None:
        return None
    tensor = torch.as_tensor(value, device=device)
    if event_shape:
        if tensor.shape == event_shape:
            return tensor.reshape(-1)
        if tensor.numel() == 1:
            return tensor.reshape(1).expand(math.prod(event_shape))
        raise ValueError(f"{name} must have event shape {event_shape}, got {tuple(tensor.shape)}")
    return tensor.reshape(1)


def _flatten_p3_target(p3: torch.Tensor, event_shape: tuple[int, ...], *, feature_dim: int = 3) -> tuple[torch.Tensor, tuple[int, ...]]:
    feature_dim = int(feature_dim)
    if p3.shape[-1] != feature_dim:
        raise ValueError(f"p3 target must have final dimension {feature_dim}, got {tuple(p3.shape)}")
    original_shape = tuple(p3.shape)
    if event_shape:
        if tuple(p3.shape[: len(event_shape)]) != event_shape:
            raise ValueError(f"p3 target must start with event shape {event_shape}, got {original_shape}")
        if p3.ndim == len(event_shape) + 1:
            return p3.reshape(-1, 1, feature_dim), original_shape
        if p3.ndim == len(event_shape) + 2:
            return p3.reshape(-1, p3.shape[-2], feature_dim), original_shape
        raise ValueError(f"p3 target has incompatible shape {original_shape} for event shape {event_shape}")
    if p3.ndim == 1:
        return p3.reshape(1, 1, feature_dim), original_shape
    if p3.ndim == 2:
        return p3.reshape(1, p3.shape[0], feature_dim), original_shape
    if p3.ndim == 3:
        return p3.reshape(p3.shape[0], p3.shape[1], feature_dim), original_shape
    raise ValueError(f"p3 target has incompatible shape {original_shape}")


def _flatten_slot_scalar(
    value: torch.Tensor | None,
    event_shape: tuple[int, ...],
    n_slots: int,
    *,
    dtype: torch.dtype | None,
    device: torch.device,
    name: str,
) -> torch.Tensor | None:
    if value is None:
        return None
    tensor = torch.as_tensor(value, device=device)
    if dtype is not None:
        tensor = tensor.to(dtype=dtype)
    if event_shape:
        # Keep symbolic event dimensions as SymInts under dynamic compilation;
        # constructing a tensor and calling item() forces a graph break.
        n_events = math.prod(event_shape)
        if tensor.numel() == 1:
            return tensor.reshape(1, 1).expand(n_events, n_slots)
        if tuple(tensor.shape[: len(event_shape)]) != event_shape:
            raise ValueError(f"{name} must start with event shape {event_shape}, got {tuple(tensor.shape)}")
        suffix = tuple(tensor.shape[len(event_shape) :])
        if not suffix:
            return tensor.reshape(n_events, 1).expand(n_events, n_slots)
        if len(suffix) == 1:
            flat = tensor.reshape(n_events, suffix[0])
            if suffix[0] == n_slots:
                return flat
            if suffix[0] == 1:
                return flat.expand(n_events, n_slots)
        raise ValueError(f"{name} must have shape {event_shape}, {event_shape + (1,)}, or {event_shape + (n_slots,)}, got {tuple(tensor.shape)}")
    if tensor.numel() == 1:
        return tensor.reshape(1, 1).expand(1, n_slots)
    if tensor.ndim == 1:
        if tensor.shape[0] == n_slots:
            return tensor.reshape(1, n_slots)
        if tensor.shape[0] == 1:
            return tensor.reshape(1, 1).expand(1, n_slots)
    if tensor.ndim == 2 and tensor.shape[0] == 1:
        if tensor.shape[1] == n_slots:
            return tensor
        if tensor.shape[1] == 1:
            return tensor.expand(1, n_slots)
    raise ValueError(f"{name} must have one scalar per p3 slot, got {tuple(tensor.shape)}")


def _metadata_for_event_shape(
    metadata: Mapping[str, Any] | None,
    event_shape: tuple[int, ...],
    *,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    if not metadata:
        return out
    for raw_key, raw_value in metadata.items():
        key = str(raw_key)
        if key.startswith("metadata_"):
            key = key[len("metadata_") :]
        value = _flatten_event_scalar(torch.as_tensor(raw_value, dtype=torch.bool), event_shape, device=device, name=f"metadata_{key}")
        if value is not None:
            out[key] = value.bool()
    return out


def _projectile_p4_and_pdg(
    initial_p4: torch.Tensor,
    initial_pdg: torch.Tensor | None,
    initial_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz = int(initial_p4.shape[0])
    mask = torch.ones(initial_p4.shape[:2], dtype=torch.bool, device=initial_p4.device) if initial_mask is None else initial_mask.bool()
    p_norm = torch.linalg.vector_norm(initial_p4[..., 1:4], dim=-1)
    candidate = mask
    if initial_pdg is not None:
        abs_pdg = initial_pdg.long().abs()
        # Ion PDGs are target nuclei; the projectile is the non-nuclear beam object.
        candidate = candidate & (abs_pdg < 1_000_000_000)
    score = p_norm.masked_fill(~candidate, -torch.inf)
    idx = score.argmax(dim=1)
    missing = ~torch.isfinite(score.gather(1, idx[:, None]).squeeze(1))
    if bool(missing.any().item()):
        fallback = p_norm.masked_fill(~mask, -torch.inf)
        idx = idx.clone()
        idx[missing] = fallback[missing].argmax(dim=1)
    rows = torch.arange(bsz, device=initial_p4.device)
    projectile = initial_p4[rows, idx]
    projectile_pdg = torch.zeros(bsz, dtype=torch.long, device=initial_p4.device)
    if initial_pdg is not None:
        projectile_pdg = initial_pdg.long()[rows, idx]
    return projectile, projectile_pdg


def _select_projectile_continuation_frame(
    *,
    projectile_pdg: torch.Tensor,
    beam_vec: torch.Tensor,
    final_p3: torch.Tensor | None,
    final_pdg: torch.Tensor | None,
    final_mask: torch.Tensor | None,
    frame_p3: torch.Tensor | None,
    frame_pdg: torch.Tensor | None,
    metadata: Mapping[str, torch.Tensor] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz = int(projectile_pdg.shape[0])
    if frame_p3 is not None:
        selected_p3 = frame_p3.reshape(bsz, 3)
        selected_pdg = torch.zeros(bsz, dtype=torch.long, device=projectile_pdg.device) if frame_pdg is None else frame_pdg.long().reshape(bsz)
        return selected_p3, selected_pdg

    if final_p3 is None or final_pdg is None:
        raise ValueError(
            "event-aware residual p3 coordinates require either frame_p3 "
            "or final_p3/final_pdg event context"
        )
    mask = torch.ones(final_pdg.shape, dtype=torch.bool, device=final_p3.device) if final_mask is None else final_mask.bool()
    expected_pdg, _fallback = resolve_continuation_target_pdg_torch(projectile_pdg, metadata or {})
    beam_unit = _safe_unit(beam_vec)
    abs_final = final_pdg.long().abs()
    lepton = _is_in_int_set(abs_final, {abs(pdg) for pdg in LEPTON_PDGS})
    p_parallel = (final_p3 * beam_unit[:, None, :]).sum(dim=-1)
    score = p_parallel
    score = score + 10_000.0 * (final_pdg.long() == expected_pdg[:, None]).to(dtype=score.dtype)
    same_family = (abs_final // 2) == (projectile_pdg.long().abs() // 2)[:, None]
    score = score + 100.0 * same_family.to(dtype=score.dtype)
    score = score.masked_fill(~(mask & lepton), -torch.inf)
    idx = score.argmax(dim=1)
    best = score.gather(1, idx[:, None]).squeeze(1)
    missing = ~torch.isfinite(best)
    rows = torch.arange(bsz, device=final_p3.device)
    selected_p3 = final_p3[rows, idx]
    selected_pdg = final_pdg.long()[rows, idx]
    selected_p3 = torch.where(missing[:, None], torch.zeros_like(selected_p3), selected_p3)
    selected_pdg = torch.where(missing, torch.zeros_like(selected_pdg), selected_pdg)
    return selected_p3, selected_pdg


def _q_frame_basis(
    *,
    initial_p4: torch.Tensor,
    initial_pdg: torch.Tensor | None,
    initial_mask: torch.Tensor | None,
    final_p3: torch.Tensor | None,
    final_pdg: torch.Tensor | None,
    final_mask: torch.Tensor | None,
    frame_p3: torch.Tensor | None,
    frame_pdg: torch.Tensor | None,
    metadata: Mapping[str, torch.Tensor] | None,
    cfg: P4TransformConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    projectile_p4, projectile_pdg = _projectile_p4_and_pdg(initial_p4, initial_pdg, initial_mask)
    beam_vec = projectile_p4[..., 1:4]
    beam_unit = _safe_unit(beam_vec)
    bsz = int(initial_p4.shape[0])

    selected_p3: torch.Tensor
    selected_pdg: torch.Tensor
    if frame_p3 is not None:
        selected_p3 = frame_p3.reshape(bsz, 3).to(device=initial_p4.device, dtype=initial_p4.dtype)
        selected_pdg = torch.zeros(bsz, dtype=torch.long, device=initial_p4.device) if frame_pdg is None else frame_pdg.long().reshape(bsz)
    else:
        if final_p3 is None or final_pdg is None:
            raise ValueError(
                "preprocess.p3_coordinates='q_aligned_scaled_cartesian' requires either frame_p3 "
                "or final_p3/final_pdg event context"
            )
        mask = torch.ones(final_pdg.shape, dtype=torch.bool, device=initial_p4.device) if final_mask is None else final_mask.bool()
        expected_pdg, _fallback = resolve_continuation_target_pdg_torch(
            projectile_pdg,
            metadata or {},
        )
        abs_final = final_pdg.long().abs()
        lepton = _is_in_int_set(abs_final, {abs(pdg) for pdg in LEPTON_PDGS})
        p_parallel = (final_p3.to(dtype=initial_p4.dtype) * beam_unit[:, None, :]).sum(dim=-1)
        score = p_parallel
        score = score + 10_000.0 * (final_pdg.long() == expected_pdg[:, None]).to(dtype=score.dtype)
        same_family = (abs_final // 2) == (projectile_pdg.long().abs() // 2)[:, None]
        score = score + 100.0 * same_family.to(dtype=score.dtype)
        score = score.masked_fill(~(mask & lepton), -torch.inf)
        idx = score.argmax(dim=1)
        best = score.gather(1, idx[:, None]).squeeze(1)
        missing = ~torch.isfinite(best)
        rows = torch.arange(bsz, device=initial_p4.device)
        selected_p3 = final_p3[rows, idx].to(device=initial_p4.device, dtype=initial_p4.dtype)
        selected_pdg = final_pdg.long()[rows, idx]
        selected_p3 = torch.where(missing[:, None], torch.zeros_like(selected_p3), selected_p3)
        selected_pdg = torch.where(missing, torch.zeros_like(selected_pdg), selected_pdg)

    q_vec = beam_vec - selected_p3
    q_norm = torch.linalg.vector_norm(q_vec, dim=-1)
    e_long = _safe_unit(torch.where(q_norm[:, None] > float(cfg.epsilon), q_vec, beam_vec))

    # Use the beam projection to define a stable scattering-plane transverse axis;
    # fall back to a global axis when q is nearly collinear with the beam.
    beam_proj = beam_unit - (beam_unit * e_long).sum(dim=-1, keepdim=True) * e_long
    global_z = torch.zeros_like(e_long)
    global_z[..., 2] = 1.0
    global_x = torch.zeros_like(e_long)
    global_x[..., 0] = 1.0
    fallback_ref = torch.where(e_long[..., 2:3].abs() < 0.9, global_z, global_x)
    ref = torch.where(torch.linalg.vector_norm(beam_proj, dim=-1, keepdim=True) > 1.0e-7, beam_proj, fallback_ref)
    e_t1 = _safe_unit(ref - (ref * e_long).sum(dim=-1, keepdim=True) * e_long)
    e_t2 = _safe_unit(torch.linalg.cross(e_long, e_t1, dim=-1))

    lepton_mass = _mass_for_pdg_tensor(selected_pdg).to(device=initial_p4.device, dtype=initial_p4.dtype)
    lepton_energy = safe_sqrt_nonnegative(selected_p3.square().sum(dim=-1) + lepton_mass.square())
    q0 = projectile_p4[..., 0] - lepton_energy
    q2 = (q_norm.square() - q0.square()).clamp_min(0.0)
    floor = max(float(cfg.p0_GeV), float(cfg.epsilon))
    s_long = q_norm.clamp_min(floor)
    s_trans = torch.sqrt(q2.clamp_min(0.0)).clamp_min(floor)
    return e_long, e_t1, e_t2, s_long, s_trans


def _q_frame_raw(
    p3: torch.Tensor,
    cfg: P4TransformConfig,
    *,
    inverse: bool,
    initial_p4: torch.Tensor | None = None,
    initial_pdg: torch.Tensor | None = None,
    initial_mask: torch.Tensor | None = None,
    final_p3: torch.Tensor | None = None,
    final_pdg: torch.Tensor | None = None,
    final_mask: torch.Tensor | None = None,
    frame_p3: torch.Tensor | None = None,
    frame_pdg: torch.Tensor | None = None,
    frame_mask: torch.Tensor | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> torch.Tensor:
    if initial_p4 is None:
        raise ValueError("q-aligned p3 coordinates require initial_p4 event context")
    initial_p4_t = torch.as_tensor(initial_p4, dtype=p3.dtype, device=p3.device)
    if initial_p4_t.ndim < 2 or initial_p4_t.shape[-1] != 4:
        raise ValueError(f"initial_p4 must have shape [..., I, 4], got {tuple(initial_p4_t.shape)}")
    event_shape = tuple(initial_p4_t.shape[:-2])
    initial_flat = _flatten_event_context_tensor(initial_p4_t, event_shape, 2, dtype=p3.dtype, device=p3.device, name="initial_p4")
    assert initial_flat is not None
    bsz = int(initial_flat.shape[0])
    initial_pdg_flat = _flatten_event_context_tensor(initial_pdg, event_shape, 1, dtype=torch.long, device=p3.device, name="initial_pdg")
    initial_mask_flat = _flatten_event_context_tensor(initial_mask, event_shape, 1, dtype=torch.bool, device=p3.device, name="initial_mask")

    target, original_shape = _flatten_p3_target(p3, event_shape)
    if target.shape[0] != bsz:
        raise ValueError(f"p3 target event count {target.shape[0]} does not match initial_p4 event count {bsz}")

    final_p3_flat = _flatten_event_context_tensor(final_p3, event_shape, 2, dtype=p3.dtype, device=p3.device, name="final_p3")
    final_pdg_flat = _flatten_event_context_tensor(final_pdg, event_shape, 1, dtype=torch.long, device=p3.device, name="final_pdg")
    final_mask_flat = _flatten_event_context_tensor(final_mask, event_shape, 1, dtype=torch.bool, device=p3.device, name="final_mask")
    if final_p3_flat is None and final_pdg_flat is not None and target.shape[1] == final_pdg_flat.shape[1]:
        final_p3_flat = target
    frame_p3_flat = _flatten_event_context_tensor(frame_p3, event_shape, 1, dtype=p3.dtype, device=p3.device, name="frame_p3")
    frame_pdg_flat = _flatten_event_context_tensor(frame_pdg, event_shape, 0, dtype=torch.long, device=p3.device, name="frame_pdg")
    if frame_mask is not None and frame_p3_flat is not None:
        frame_mask_flat = _flatten_event_scalar(torch.as_tensor(frame_mask, dtype=torch.bool), event_shape, device=p3.device, name="frame_mask")
        if frame_mask_flat is not None:
            frame_p3_flat = frame_p3_flat.masked_fill(~frame_mask_flat[:, None], 0.0)
            if frame_pdg_flat is not None:
                frame_pdg_flat = frame_pdg_flat.masked_fill(~frame_mask_flat, 0)
    metadata_flat = _metadata_for_event_shape(metadata, event_shape, device=p3.device)

    e_long, e_t1, e_t2, s_long, s_trans = _q_frame_basis(
        initial_p4=initial_flat,
        initial_pdg=initial_pdg_flat,
        initial_mask=initial_mask_flat,
        final_p3=final_p3_flat,
        final_pdg=final_pdg_flat,
        final_mask=final_mask_flat,
        frame_p3=frame_p3_flat,
        frame_pdg=frame_pdg_flat,
        metadata=metadata_flat,
        cfg=cfg,
    )
    if inverse:
        u = torch.sinh(target)
        out = (
            u[..., 0:1] * s_long[:, None, None] * e_long[:, None, :]
            + u[..., 1:2] * s_trans[:, None, None] * e_t1[:, None, :]
            + u[..., 2:3] * s_trans[:, None, None] * e_t2[:, None, :]
        )
    else:
        comp_long = (target * e_long[:, None, :]).sum(dim=-1) / s_long[:, None]
        comp_t1 = (target * e_t1[:, None, :]).sum(dim=-1) / s_trans[:, None]
        comp_t2 = (target * e_t2[:, None, :]).sum(dim=-1) / s_trans[:, None]
        out = torch.asinh(torch.stack((comp_long, comp_t1, comp_t2), dim=-1))
    output_shape = (*original_shape[:-1], int(out.shape[-1]))
    return out.reshape(output_shape)


def _hadronic_cm_basis(
    *,
    initial_p4: torch.Tensor,
    initial_pdg: torch.Tensor | None,
    initial_mask: torch.Tensor | None,
    final_p3: torch.Tensor | None,
    final_pdg: torch.Tensor | None,
    final_mask: torch.Tensor | None,
    frame_p3: torch.Tensor | None,
    frame_pdg: torch.Tensor | None,
    metadata: Mapping[str, torch.Tensor] | None,
    cfg: P4TransformConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    projectile_p4, projectile_pdg = _projectile_p4_and_pdg(initial_p4, initial_pdg, initial_mask)
    mask = torch.ones(initial_p4.shape[:2], dtype=torch.bool, device=initial_p4.device) if initial_mask is None else initial_mask.bool()
    p_initial = (initial_p4 * mask.to(dtype=initial_p4.dtype).unsqueeze(-1)).sum(dim=1)
    selected_p3, selected_pdg = _select_projectile_continuation_frame(
        projectile_pdg=projectile_pdg,
        beam_vec=projectile_p4[..., 1:4],
        final_p3=None if final_p3 is None else final_p3.to(device=initial_p4.device, dtype=initial_p4.dtype),
        final_pdg=final_pdg,
        final_mask=final_mask,
        frame_p3=frame_p3,
        frame_pdg=frame_pdg,
        metadata=metadata,
    )
    selected_mass = _mass_for_pdg_tensor(selected_pdg).to(device=initial_p4.device, dtype=initial_p4.dtype)
    selected_p4 = p4_from_p3_mass(selected_p3.to(device=initial_p4.device, dtype=initial_p4.dtype), selected_mass)
    residual_p4 = p_initial - selected_p4
    beta = residual_p4[..., 1:4] / residual_p4[..., 0:1].clamp_min(float(cfg.epsilon))

    q_p4 = projectile_p4 - selected_p4
    q_cm = _lorentz_boost(q_p4, beta, eps=cfg.epsilon)
    beam_cm = _lorentz_boost(projectile_p4, beta, eps=cfg.epsilon)
    q_vec = q_cm[..., 1:4]
    beam_vec = beam_cm[..., 1:4]
    q_norm = torch.linalg.vector_norm(q_vec, dim=-1, keepdim=True)
    beam_norm = torch.linalg.vector_norm(beam_vec, dim=-1, keepdim=True)
    e_z = _safe_unit(torch.where(q_norm > float(cfg.epsilon), q_vec, beam_vec))

    beam_proj = beam_vec - (beam_vec * e_z).sum(dim=-1, keepdim=True) * e_z
    global_z = torch.zeros_like(e_z)
    global_z[..., 2] = 1.0
    global_x = torch.zeros_like(e_z)
    global_x[..., 0] = 1.0
    fallback_ref = torch.where(e_z[..., 2:3].abs() < 0.9, global_z, global_x)
    ref = torch.where((beam_norm > float(cfg.epsilon)) & (torch.linalg.vector_norm(beam_proj, dim=-1, keepdim=True) > 1.0e-7), beam_proj, fallback_ref)
    e_x = _safe_unit(ref - (ref * e_z).sum(dim=-1, keepdim=True) * e_z)
    e_y = _safe_unit(torch.linalg.cross(e_z, e_x, dim=-1))
    return beta, e_x, e_y, e_z


def _hadronic_cm_raw(
    p3: torch.Tensor,
    cfg: P4TransformConfig,
    *,
    inverse: bool,
    spherical: bool = False,
    unit_vector: bool = False,
    softplus_radial: bool = False,
    initial_p4: torch.Tensor | None = None,
    initial_pdg: torch.Tensor | None = None,
    initial_mask: torch.Tensor | None = None,
    final_p3: torch.Tensor | None = None,
    final_pdg: torch.Tensor | None = None,
    final_mask: torch.Tensor | None = None,
    frame_p3: torch.Tensor | None = None,
    frame_pdg: torch.Tensor | None = None,
    frame_mask: torch.Tensor | None = None,
    target_pdg: torch.Tensor | None = None,
    target_mass: torch.Tensor | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> torch.Tensor:
    if initial_p4 is None:
        raise ValueError("hadronic-CM p3 coordinates require initial_p4 event context")
    initial_p4_t = torch.as_tensor(initial_p4, dtype=p3.dtype, device=p3.device)
    if initial_p4_t.ndim < 2 or initial_p4_t.shape[-1] != 4:
        raise ValueError(f"initial_p4 must have shape [..., I, 4], got {tuple(initial_p4_t.shape)}")
    event_shape = tuple(initial_p4_t.shape[:-2])
    initial_flat = _flatten_event_context_tensor(initial_p4_t, event_shape, 2, dtype=p3.dtype, device=p3.device, name="initial_p4")
    assert initial_flat is not None
    bsz = int(initial_flat.shape[0])
    initial_pdg_flat = _flatten_event_context_tensor(initial_pdg, event_shape, 1, dtype=torch.long, device=p3.device, name="initial_pdg")
    initial_mask_flat = _flatten_event_context_tensor(initial_mask, event_shape, 1, dtype=torch.bool, device=p3.device, name="initial_mask")

    target, original_shape = _flatten_p3_target(p3, event_shape, feature_dim=4 if inverse and unit_vector else 3)
    if target.shape[0] != bsz:
        raise ValueError(f"p3 target event count {target.shape[0]} does not match initial_p4 event count {bsz}")
    n_slots = int(target.shape[1])

    final_p3_flat = _flatten_event_context_tensor(final_p3, event_shape, 2, dtype=p3.dtype, device=p3.device, name="final_p3")
    final_pdg_flat = _flatten_event_context_tensor(final_pdg, event_shape, 1, dtype=torch.long, device=p3.device, name="final_pdg")
    final_mask_flat = _flatten_event_context_tensor(final_mask, event_shape, 1, dtype=torch.bool, device=p3.device, name="final_mask")
    if final_p3_flat is None and final_pdg_flat is not None and target.shape[1] == final_pdg_flat.shape[1]:
        final_p3_flat = target
    frame_p3_flat = _flatten_event_context_tensor(frame_p3, event_shape, 1, dtype=p3.dtype, device=p3.device, name="frame_p3")
    frame_pdg_flat = _flatten_event_context_tensor(frame_pdg, event_shape, 0, dtype=torch.long, device=p3.device, name="frame_pdg")
    if frame_mask is not None and frame_p3_flat is not None:
        frame_mask_flat = _flatten_event_scalar(torch.as_tensor(frame_mask, dtype=torch.bool), event_shape, device=p3.device, name="frame_mask")
        if frame_mask_flat is not None:
            frame_p3_flat = frame_p3_flat.masked_fill(~frame_mask_flat[:, None], 0.0)
            if frame_pdg_flat is not None:
                frame_pdg_flat = frame_pdg_flat.masked_fill(~frame_mask_flat, 0)
    metadata_flat = _metadata_for_event_shape(metadata, event_shape, device=p3.device)

    target_pdg_flat = _flatten_slot_scalar(target_pdg, event_shape, n_slots, dtype=torch.long, device=p3.device, name="target_pdg")
    if target_pdg_flat is None and final_pdg_flat is not None and final_pdg_flat.shape[1] == n_slots:
        target_pdg_flat = final_pdg_flat
    target_mass_flat = _flatten_slot_scalar(target_mass, event_shape, n_slots, dtype=p3.dtype, device=p3.device, name="target_mass")
    if target_mass_flat is None:
        if target_pdg_flat is None:
            target_mass_flat = torch.zeros(target.shape[:2], dtype=p3.dtype, device=p3.device)
        else:
            target_mass_flat = _mass_for_pdg_tensor(target_pdg_flat).to(device=p3.device, dtype=p3.dtype)

    beta, e_x, e_y, e_z = _hadronic_cm_basis(
        initial_p4=initial_flat,
        initial_pdg=initial_pdg_flat,
        initial_mask=initial_mask_flat,
        final_p3=final_p3_flat,
        final_pdg=final_pdg_flat,
        final_mask=final_mask_flat,
        frame_p3=frame_p3_flat,
        frame_pdg=frame_pdg_flat,
        metadata=metadata_flat,
        cfg=cfg,
    )
    if inverse:
        if unit_vector:
            if softplus_radial:
                p_mag = float(cfg.p0_GeV) * F.softplus(target[..., 0])
            else:
                p_mag = (float(cfg.p0_GeV) * torch.sinh(target[..., 0])).clamp_min(0.0)
            direction_raw = target[..., 1:4]
            direction_norm = torch.linalg.vector_norm(direction_raw, dim=-1, keepdim=True)
            fallback = torch.zeros_like(direction_raw)
            fallback[..., 2] = 1.0
            direction = torch.where(
                direction_norm > float(cfg.epsilon),
                direction_raw / direction_norm.clamp_min(float(cfg.epsilon)),
                fallback,
            )
            p_cm_components = p_mag.unsqueeze(-1) * direction
            p_cm = (
                p_cm_components[..., 0:1] * e_x[:, None, :]
                + p_cm_components[..., 1:2] * e_y[:, None, :]
                + p_cm_components[..., 2:3] * e_z[:, None, :]
            )
        elif spherical:
            p_mag = (float(cfg.p0_GeV) * torch.sinh(target[..., 0])).clamp_min(0.0)
            cos_theta = target[..., 1].clamp(-1.0, 1.0)
            sin_theta = torch.sqrt((1.0 - cos_theta.square()).clamp_min(float(cfg.epsilon) ** 2))
            phi = float(math.pi) * target[..., 2]
            comp_x = p_mag * sin_theta * torch.cos(phi)
            comp_y = p_mag * sin_theta * torch.sin(phi)
            comp_z = p_mag * cos_theta
            p_cm = comp_x[..., None] * e_x[:, None, :] + comp_y[..., None] * e_y[:, None, :] + comp_z[..., None] * e_z[:, None, :]
        else:
            p_cm_components = float(cfg.p0_GeV) * torch.sinh(target)
            p_cm = (
                p_cm_components[..., 0:1] * e_x[:, None, :]
                + p_cm_components[..., 1:2] * e_y[:, None, :]
                + p_cm_components[..., 2:3] * e_z[:, None, :]
            )
        p4_cm = p4_from_p3_mass(p_cm, target_mass_flat)
        out = _lorentz_boost(p4_cm, -beta, eps=cfg.epsilon)[..., 1:4]
    else:
        p4_lab = p4_from_p3_mass(target, target_mass_flat)
        p_cm = _lorentz_boost(p4_lab, beta, eps=cfg.epsilon)[..., 1:4]
        comp_x = (p_cm * e_x[:, None, :]).sum(dim=-1)
        comp_y = (p_cm * e_y[:, None, :]).sum(dim=-1)
        comp_z = (p_cm * e_z[:, None, :]).sum(dim=-1)
        if unit_vector:
            components = torch.stack((comp_x, comp_y, comp_z), dim=-1)
            p_mag = torch.linalg.vector_norm(components, dim=-1)
            eps_p = float(cfg.epsilon) * float(cfg.p0_GeV)
            direction = torch.where(
                (p_mag > eps_p).unsqueeze(-1),
                components / p_mag.clamp_min(eps_p).unsqueeze(-1),
                torch.zeros_like(components),
            )
            scaled_mag = p_mag / float(cfg.p0_GeV)
            rho = _softplus_inverse(scaled_mag, eps=float(cfg.epsilon)) if softplus_radial else torch.asinh(scaled_mag)
            out = torch.cat((rho.unsqueeze(-1), direction), dim=-1)
        elif spherical:
            p_mag = torch.linalg.vector_norm(torch.stack((comp_x, comp_y, comp_z), dim=-1), dim=-1)
            eps_p = float(cfg.epsilon) * float(cfg.p0_GeV)
            safe_mag = p_mag.clamp_min(eps_p)
            cos_theta = torch.where(p_mag > eps_p, comp_z / safe_mag, torch.ones_like(comp_z)).clamp(-1.0, 1.0)
            phi = torch.where(p_mag > eps_p, torch.atan2(comp_y, comp_x) / float(math.pi), torch.zeros_like(comp_z))
            rho = torch.asinh(p_mag / float(cfg.p0_GeV))
            out = torch.stack((rho, cos_theta, phi), dim=-1)
        else:
            out = torch.asinh(torch.stack((comp_x, comp_y, comp_z), dim=-1) / float(cfg.p0_GeV))
    output_shape = (*original_shape[:-1], int(out.shape[-1]))
    return out.reshape(output_shape)


def transform_p4_raw(p4: torch.Tensor, cfg: P4TransformConfig | None = None) -> torch.Tensor:
    cfg = cfg or P4TransformConfig()
    p4 = p4.to(dtype=torch.float32)
    e = torch.log(torch.clamp(p4[..., 0], min=cfg.epsilon) / cfg.E0_GeV)
    px = torch.asinh(p4[..., 1] / cfg.p0_GeV)
    py = torch.asinh(p4[..., 2] / cfg.p0_GeV)
    pz = torch.asinh(p4[..., 3] / cfg.p0_GeV)
    return torch.stack((e, px, py, pz), dim=-1)


def inverse_transform_p4_raw(u: torch.Tensor, cfg: P4TransformConfig | None = None) -> torch.Tensor:
    cfg = cfg or P4TransformConfig()
    u = u.to(dtype=torch.float32)
    e = cfg.E0_GeV * torch.exp(u[..., 0])
    px = cfg.p0_GeV * torch.sinh(u[..., 1])
    py = cfg.p0_GeV * torch.sinh(u[..., 2])
    pz = cfg.p0_GeV * torch.sinh(u[..., 3])
    return torch.stack((e, px, py, pz), dim=-1)


def transform_p4(p4: torch.Tensor, stats: P4Stats | None = None, cfg: P4TransformConfig | None = None) -> torch.Tensor:
    u = transform_p4_raw(p4, cfg)
    if stats is None:
        return u
    mean, std = _stats_tensors(stats, u)
    return (u - mean) / std


def inverse_transform_p4(u_std: torch.Tensor, stats: P4Stats | None = None, cfg: P4TransformConfig | None = None) -> torch.Tensor:
    if stats is not None:
        mean, std = _stats_tensors(stats, u_std)
        u_std = u_std * std + mean
    return inverse_transform_p4_raw(u_std, cfg)


def transform_p3_raw(
    p3: torch.Tensor,
    cfg: P4TransformConfig | None = None,
    *,
    initial_p4: torch.Tensor | None = None,
    initial_pdg: torch.Tensor | None = None,
    initial_mask: torch.Tensor | None = None,
    final_p3: torch.Tensor | None = None,
    final_pdg: torch.Tensor | None = None,
    final_mask: torch.Tensor | None = None,
    frame_p3: torch.Tensor | None = None,
    frame_pdg: torch.Tensor | None = None,
    frame_mask: torch.Tensor | None = None,
    target_pdg: torch.Tensor | None = None,
    target_mass: torch.Tensor | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> torch.Tensor:
    cfg = cfg or P4TransformConfig()
    p3 = p3.to(dtype=torch.float32)
    mode = normalize_p3_coordinates(cfg.p3_coordinates)
    if mode == P3_COORDINATES_CARTESIAN_ASINH:
        return torch.asinh(p3 / cfg.p0_GeV)
    if mode == P3_COORDINATES_LOG_SPHERICAL_STEREOGRAPHIC:
        p = torch.linalg.vector_norm(p3, dim=-1).clamp_min(float(cfg.epsilon) * float(cfg.p0_GeV))
        q_mag = torch.log(torch.clamp(p / float(cfg.p0_GeV), min=float(cfg.epsilon)))
        denom = (p + p3[..., 2]).clamp_min(float(cfg.epsilon) * float(cfg.p0_GeV))
        u = p3[..., 0] / denom
        v = p3[..., 1] / denom
        near_zero = torch.linalg.vector_norm(p3, dim=-1) <= float(cfg.epsilon) * float(cfg.p0_GeV)
        u = torch.where(near_zero, torch.zeros_like(u), u)
        v = torch.where(near_zero, torch.zeros_like(v), v)
        return torch.stack((q_mag, u, v), dim=-1)
    if mode == P3_COORDINATES_Q_ALIGNED_SCALED_CARTESIAN:
        return _q_frame_raw(
            p3,
            cfg,
            inverse=False,
            initial_p4=initial_p4,
            initial_pdg=initial_pdg,
            initial_mask=initial_mask,
            final_p3=final_p3,
            final_pdg=final_pdg,
            final_mask=final_mask,
            frame_p3=frame_p3,
            frame_pdg=frame_pdg,
            frame_mask=frame_mask,
            metadata=metadata,
        )
    if mode == P3_COORDINATES_HADRONIC_CM_SCALED_CARTESIAN:
        return _hadronic_cm_raw(
            p3,
            cfg,
            inverse=False,
            initial_p4=initial_p4,
            initial_pdg=initial_pdg,
            initial_mask=initial_mask,
            final_p3=final_p3,
            final_pdg=final_pdg,
            final_mask=final_mask,
            frame_p3=frame_p3,
            frame_pdg=frame_pdg,
            frame_mask=frame_mask,
            target_pdg=target_pdg,
            target_mass=target_mass,
            metadata=metadata,
        )
    if mode == P3_COORDINATES_HADRONIC_CM_SPHERICAL:
        return _hadronic_cm_raw(
            p3,
            cfg,
            inverse=False,
            spherical=True,
            initial_p4=initial_p4,
            initial_pdg=initial_pdg,
            initial_mask=initial_mask,
            final_p3=final_p3,
            final_pdg=final_pdg,
            final_mask=final_mask,
            frame_p3=frame_p3,
            frame_pdg=frame_pdg,
            frame_mask=frame_mask,
            target_pdg=target_pdg,
            target_mass=target_mass,
            metadata=metadata,
        )
    if mode == P3_COORDINATES_HADRONIC_CM_UNIT_VECTOR:
        return _hadronic_cm_raw(
            p3,
            cfg,
            inverse=False,
            unit_vector=True,
            initial_p4=initial_p4,
            initial_pdg=initial_pdg,
            initial_mask=initial_mask,
            final_p3=final_p3,
            final_pdg=final_pdg,
            final_mask=final_mask,
            frame_p3=frame_p3,
            frame_pdg=frame_pdg,
            frame_mask=frame_mask,
            target_pdg=target_pdg,
            target_mass=target_mass,
            metadata=metadata,
        )
    if mode == P3_COORDINATES_HADRONIC_CM_UNIT_VECTOR_SOFTPLUS:
        return _hadronic_cm_raw(
            p3,
            cfg,
            inverse=False,
            unit_vector=True,
            softplus_radial=True,
            initial_p4=initial_p4,
            initial_pdg=initial_pdg,
            initial_mask=initial_mask,
            final_p3=final_p3,
            final_pdg=final_pdg,
            final_mask=final_mask,
            frame_p3=frame_p3,
            frame_pdg=frame_pdg,
            frame_mask=frame_mask,
            target_pdg=target_pdg,
            target_mass=target_mass,
            metadata=metadata,
        )
    raise AssertionError(f"unreachable p3 coordinate mode: {mode}")


def inverse_transform_p3_raw(
    q: torch.Tensor,
    cfg: P4TransformConfig | None = None,
    *,
    initial_p4: torch.Tensor | None = None,
    initial_pdg: torch.Tensor | None = None,
    initial_mask: torch.Tensor | None = None,
    final_p3: torch.Tensor | None = None,
    final_pdg: torch.Tensor | None = None,
    final_mask: torch.Tensor | None = None,
    frame_p3: torch.Tensor | None = None,
    frame_pdg: torch.Tensor | None = None,
    frame_mask: torch.Tensor | None = None,
    target_pdg: torch.Tensor | None = None,
    target_mass: torch.Tensor | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> torch.Tensor:
    cfg = cfg or P4TransformConfig()
    q = q.to(dtype=torch.float32)
    mode = normalize_p3_coordinates(cfg.p3_coordinates)
    if mode == P3_COORDINATES_CARTESIAN_ASINH:
        return cfg.p0_GeV * torch.sinh(q)
    if mode == P3_COORDINATES_LOG_SPHERICAL_STEREOGRAPHIC:
        p = float(cfg.p0_GeV) * torch.exp(q[..., 0].clamp(max=80.0))
        u = q[..., 1]
        v = q[..., 2]
        r2 = u.square() + v.square()
        denom = (1.0 + r2).clamp_min(float(cfg.epsilon))
        nx = 2.0 * u / denom
        ny = 2.0 * v / denom
        nz = (1.0 - r2) / denom
        direction = torch.stack((nx, ny, nz), dim=-1)
        return p.unsqueeze(-1) * direction
    if mode == P3_COORDINATES_Q_ALIGNED_SCALED_CARTESIAN:
        return _q_frame_raw(
            q,
            cfg,
            inverse=True,
            initial_p4=initial_p4,
            initial_pdg=initial_pdg,
            initial_mask=initial_mask,
            final_p3=final_p3,
            final_pdg=final_pdg,
            final_mask=final_mask,
            frame_p3=frame_p3,
            frame_pdg=frame_pdg,
            frame_mask=frame_mask,
            metadata=metadata,
        )
    if mode == P3_COORDINATES_HADRONIC_CM_SCALED_CARTESIAN:
        return _hadronic_cm_raw(
            q,
            cfg,
            inverse=True,
            initial_p4=initial_p4,
            initial_pdg=initial_pdg,
            initial_mask=initial_mask,
            final_p3=final_p3,
            final_pdg=final_pdg,
            final_mask=final_mask,
            frame_p3=frame_p3,
            frame_pdg=frame_pdg,
            frame_mask=frame_mask,
            target_pdg=target_pdg,
            target_mass=target_mass,
            metadata=metadata,
        )
    if mode == P3_COORDINATES_HADRONIC_CM_SPHERICAL:
        return _hadronic_cm_raw(
            q,
            cfg,
            inverse=True,
            spherical=True,
            initial_p4=initial_p4,
            initial_pdg=initial_pdg,
            initial_mask=initial_mask,
            final_p3=final_p3,
            final_pdg=final_pdg,
            final_mask=final_mask,
            frame_p3=frame_p3,
            frame_pdg=frame_pdg,
            frame_mask=frame_mask,
            target_pdg=target_pdg,
            target_mass=target_mass,
            metadata=metadata,
        )
    if mode == P3_COORDINATES_HADRONIC_CM_UNIT_VECTOR:
        return _hadronic_cm_raw(
            q,
            cfg,
            inverse=True,
            unit_vector=True,
            initial_p4=initial_p4,
            initial_pdg=initial_pdg,
            initial_mask=initial_mask,
            final_p3=final_p3,
            final_pdg=final_pdg,
            final_mask=final_mask,
            frame_p3=frame_p3,
            frame_pdg=frame_pdg,
            frame_mask=frame_mask,
            target_pdg=target_pdg,
            target_mass=target_mass,
            metadata=metadata,
        )
    if mode == P3_COORDINATES_HADRONIC_CM_UNIT_VECTOR_SOFTPLUS:
        return _hadronic_cm_raw(
            q,
            cfg,
            inverse=True,
            unit_vector=True,
            softplus_radial=True,
            initial_p4=initial_p4,
            initial_pdg=initial_pdg,
            initial_mask=initial_mask,
            final_p3=final_p3,
            final_pdg=final_pdg,
            final_mask=final_mask,
            frame_p3=frame_p3,
            frame_pdg=frame_pdg,
            frame_mask=frame_mask,
            target_pdg=target_pdg,
            target_mass=target_mass,
            metadata=metadata,
        )
    raise AssertionError(f"unreachable p3 coordinate mode: {mode}")


def q_frame_linear_components(
    p3: torch.Tensor,
    cfg: P4TransformConfig | None = None,
    *,
    initial_p4: torch.Tensor | None = None,
    initial_pdg: torch.Tensor | None = None,
    initial_mask: torch.Tensor | None = None,
    final_p3: torch.Tensor | None = None,
    final_pdg: torch.Tensor | None = None,
    final_mask: torch.Tensor | None = None,
    frame_p3: torch.Tensor | None = None,
    frame_pdg: torch.Tensor | None = None,
    frame_mask: torch.Tensor | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> torch.Tensor:
    """Project physical p3 onto the q-frame without the outer asinh map."""

    cfg = cfg or P4TransformConfig()
    if normalize_p3_coordinates(cfg.p3_coordinates) != P3_COORDINATES_Q_ALIGNED_SCALED_CARTESIAN:
        raise ValueError("q_frame_linear_components requires preprocess.p3_coordinates='q_aligned_scaled_cartesian'")
    raw = transform_p3_raw(
        p3,
        cfg,
        initial_p4=initial_p4,
        initial_pdg=initial_pdg,
        initial_mask=initial_mask,
        final_p3=final_p3,
        final_pdg=final_pdg,
        final_mask=final_mask,
        frame_p3=frame_p3,
        frame_pdg=frame_pdg,
        frame_mask=frame_mask,
        metadata=metadata,
    )
    return torch.sinh(raw)


def inverse_q_frame_linear_components(
    qfrac: torch.Tensor,
    cfg: P4TransformConfig | None = None,
    *,
    initial_p4: torch.Tensor | None = None,
    initial_pdg: torch.Tensor | None = None,
    initial_mask: torch.Tensor | None = None,
    final_p3: torch.Tensor | None = None,
    final_pdg: torch.Tensor | None = None,
    final_mask: torch.Tensor | None = None,
    frame_p3: torch.Tensor | None = None,
    frame_pdg: torch.Tensor | None = None,
    frame_mask: torch.Tensor | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> torch.Tensor:
    """Invert linear signed q-frame fractions back to physical p3."""

    cfg = cfg or P4TransformConfig()
    if normalize_p3_coordinates(cfg.p3_coordinates) != P3_COORDINATES_Q_ALIGNED_SCALED_CARTESIAN:
        raise ValueError("inverse_q_frame_linear_components requires preprocess.p3_coordinates='q_aligned_scaled_cartesian'")
    return inverse_transform_p3_raw(
        torch.asinh(qfrac.to(dtype=torch.float32)),
        cfg,
        initial_p4=initial_p4,
        initial_pdg=initial_pdg,
        initial_mask=initial_mask,
        final_p3=final_p3,
        final_pdg=final_pdg,
        final_mask=final_mask,
        frame_p3=frame_p3,
        frame_pdg=frame_pdg,
        frame_mask=frame_mask,
        metadata=metadata,
    )


def transform_p3(
    p3: torch.Tensor,
    stats: P3Stats | None = None,
    cfg: P4TransformConfig | None = None,
    *,
    initial_p4: torch.Tensor | None = None,
    initial_pdg: torch.Tensor | None = None,
    initial_mask: torch.Tensor | None = None,
    final_p3: torch.Tensor | None = None,
    final_pdg: torch.Tensor | None = None,
    final_mask: torch.Tensor | None = None,
    frame_p3: torch.Tensor | None = None,
    frame_pdg: torch.Tensor | None = None,
    frame_mask: torch.Tensor | None = None,
    target_pdg: torch.Tensor | None = None,
    target_mass: torch.Tensor | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> torch.Tensor:
    q = transform_p3_raw(
        p3,
        cfg,
        initial_p4=initial_p4,
        initial_pdg=initial_pdg,
        initial_mask=initial_mask,
        final_p3=final_p3,
        final_pdg=final_pdg,
        final_mask=final_mask,
        frame_p3=frame_p3,
        frame_pdg=frame_pdg,
        frame_mask=frame_mask,
        target_pdg=target_pdg,
        target_mass=target_mass,
        metadata=metadata,
    )
    if stats is None:
        return q
    mean, std = _stats_tensors(stats, q)
    return (q - mean) / std


def inverse_transform_p3(
    q_std: torch.Tensor,
    stats: P3Stats | None = None,
    cfg: P4TransformConfig | None = None,
    *,
    initial_p4: torch.Tensor | None = None,
    initial_pdg: torch.Tensor | None = None,
    initial_mask: torch.Tensor | None = None,
    final_p3: torch.Tensor | None = None,
    final_pdg: torch.Tensor | None = None,
    final_mask: torch.Tensor | None = None,
    frame_p3: torch.Tensor | None = None,
    frame_pdg: torch.Tensor | None = None,
    frame_mask: torch.Tensor | None = None,
    target_pdg: torch.Tensor | None = None,
    target_mass: torch.Tensor | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> torch.Tensor:
    if stats is not None:
        mean, std = _stats_tensors(stats, q_std)
        q_std = q_std * std + mean
    return inverse_transform_p3_raw(
        q_std,
        cfg,
        initial_p4=initial_p4,
        initial_pdg=initial_pdg,
        initial_mask=initial_mask,
        final_p3=final_p3,
        final_pdg=final_pdg,
        final_mask=final_mask,
        frame_p3=frame_p3,
        frame_pdg=frame_pdg,
        frame_mask=frame_mask,
        target_pdg=target_pdg,
        target_mass=target_mass,
        metadata=metadata,
    )


def safe_sqrt_nonnegative(value: torch.Tensor, eps: float = 1.0e-12) -> torch.Tensor:
    eps2 = float(eps) * float(eps)
    safe = torch.sqrt(value.clamp_min(eps2))
    return torch.where(value > 0.0, safe, torch.zeros_like(safe))


def p4_from_p3_mass(p3: torch.Tensor, mass_GeV: torch.Tensor | float) -> torch.Tensor:
    """Construct mass-shell energy in FP64 before rounding to the output dtype.

    FP32 squared-norm reductions can lose an extra ULP before sqrt, leaving a
    massless stored p4 outside the component-rounding bound. MPS does not support
    FP64, so only this small calculation moves to CPU there; autograd, output
    device/dtype, and the supplied momentum components are preserved.
    """
    mass = torch.as_tensor(mass_GeV, dtype=p3.dtype, device=p3.device)
    while mass.ndim < p3.ndim - 1:
        mass = mass.unsqueeze(-1)
    calculation_device = torch.device("cpu") if p3.device.type == "mps" else p3.device
    # Separate the device transfer from casting: a combined MPS -> CPU/FP64
    # conversion still attempts an unsupported FP64 conversion on MPS.
    momentum = p3.to(device=calculation_device).to(dtype=torch.float64)
    physical_mass = mass.to(device=calculation_device).to(dtype=torch.float64)
    energy = safe_sqrt_nonnegative((momentum**2).sum(dim=-1) + physical_mass**2)
    energy = energy.to(dtype=p3.dtype).to(device=p3.device)
    return torch.cat((energy.unsqueeze(-1), p3), dim=-1)


def transform_excitation_raw(excitation: torch.Tensor, E0_GeV: float = 1.0) -> torch.Tensor:
    excitation = torch.clamp(excitation.to(dtype=torch.float32), min=0.0)
    return torch.log1p(excitation / float(E0_GeV))


def inverse_transform_excitation_raw(r: torch.Tensor, E0_GeV: float = 1.0) -> torch.Tensor:
    return torch.clamp(float(E0_GeV) * torch.expm1(r.to(dtype=torch.float32)), min=0.0)


def transform_excitation(excitation: torch.Tensor, stats: ScalarStats | None = None) -> torch.Tensor:
    r = transform_excitation_raw(excitation, stats.E0_GeV if stats is not None else 1.0)
    if stats is None:
        return r
    mean, std = _stats_tensors(stats, r)
    return (r - mean.squeeze(-1)) / std.squeeze(-1)


def inverse_transform_excitation(r_std: torch.Tensor, stats: ScalarStats | None = None) -> torch.Tensor:
    if stats is not None:
        mean, std = _stats_tensors(stats, r_std)
        r_std = r_std * std.squeeze(-1) + mean.squeeze(-1)
        return inverse_transform_excitation_raw(r_std, stats.E0_GeV)
    return inverse_transform_excitation_raw(r_std)


def stats_from_config(preprocess_stats: dict[str, Any], key: str) -> P4Stats:
    value = preprocess_stats.get(key, {})
    if isinstance(value, P4Stats):
        return value
    return P4Stats.from_mapping(value)


def p3_stats_from_config(preprocess_stats: dict[str, Any], key: str) -> P3Stats:
    value = preprocess_stats.get(key, {})
    if isinstance(value, P3Stats):
        return value
    return P3Stats.from_mapping(value)


def scalar_stats_from_config(preprocess_stats: dict[str, Any], key: str) -> ScalarStats:
    value = preprocess_stats.get(key, {})
    if isinstance(value, ScalarStats):
        return value
    return ScalarStats.from_mapping(value)
