"""Typed configuration and result dataclasses for ``nutmeg.adapt``."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class AdaptationConfig:
    """Configuration for adapting a pretrained multi-channel NUTMEG generator to experimental data.

    Modes
    -----
    * ``"zero-shot"`` — Flux-folded evaluation of the unadapted base generator (no parameter updates).
    * ``"latent"``    — Stage-1 ``z'`` family screening / spherical BMA + Stage-2 ``(z', theta_rate)``
                        equilibrated Woodbury Gauss-Newton updates (neural ``C``/``K`` weights frozen).
    * ``"lora"``      — Stage-1 + Stage-2 + Stage-3 ``RMSFixedLoRAAdapter`` PyTorch autograd updates
                        on ``C`` and ``K`` (with optional ``Stage23RuntimeTheoryHook`` regularization).
    * ``"full"``      — Stage-1 + Stage-2 + Stage-3 full-parameter PyTorch autograd fine-tuning of
                        ``C`` and ``K`` under KL trust-region anchoring and optional theory guardrails.
    """

    mode: str = "lora"  # "zero-shot" | "latent" | "lora" | "full"
    n_events: int = 16384
    steps: int = 8
    damping: float = 1.0
    kl_anchor_weight: float = 0.25
    lora_rank: int = 8
    lora_alpha: float = 8.0
    lora_profile: str = "expanded_v2"
    lr: float = 2e-3
    seed: int = 12345
    device: str = "auto"
    world_spec: str = "0"
    use_raw_weights: bool = False
    merge_lora_on_save: bool = True
    rate_knots: int = 5
    lock_norm_offset: bool = False
    screen_worlds: bool = True
    theory_recipe: str = "none"
    theory_lam_scale: float = 0.50
    emit_uq_bundle: bool = True
    n_uq_boot: int = 128

    def __post_init__(self) -> None:
        if self.mode not in {"zero-shot", "latent", "lora", "full"}:
            raise ValueError(
                f"Unsupported adaptation mode {self.mode!r}; expected one of zero-shot, latent, lora, full"
            )
        if int(self.rate_knots) < 0:
            raise ValueError(f"rate_knots must be >= 0, got {self.rate_knots!r}")


@dataclass
class AdaptationResult:
    """Structured outcome of an experimental adaptation run."""

    release_name: str
    channel: str
    mode: str
    n_bins: int
    n_events: int
    chi2_before: float
    chi2_after: float
    ndof: int
    pred_before: np.ndarray
    pred_after: np.ndarray
    data: np.ndarray
    sigma_data: np.ndarray
    sigma_fit_only: np.ndarray
    sigma_total: np.ndarray
    scale_factor: float
    elapsed_s: float
    holdout_evaluations: dict[str, dict[str, Any]] = field(default_factory=dict)
    checkpoint_out: str | None = None
    lora_adapter_out: str | None = None
    uq_bundle_out: str | None = None
    z_before: np.ndarray | None = None
    z_after: np.ndarray | None = None
    theta_rate: np.ndarray | None = None
    neural_update_norm: float = 0.0
    stage1_screening: dict[str, Any] = field(default_factory=dict)

    def summary_dict(self) -> dict[str, Any]:
        z_delta_l2 = 0.0
        if self.z_before is not None and self.z_after is not None and self.z_before.shape == self.z_after.shape:
            z_delta_l2 = float(np.linalg.norm(self.z_after - self.z_before))
        return {
            "release": self.release_name,
            "channel": self.channel,
            "mode": self.mode,
            "n_bins": self.n_bins,
            "ndof": self.ndof,
            "n_events": self.n_events,
            "chi2_before": float(self.chi2_before),
            "chi2_per_ndof_before": float(self.chi2_before / max(self.ndof, 1)),
            "chi2_after": float(self.chi2_after),
            "chi2_per_ndof_after": float(self.chi2_after / max(self.ndof, 1)),
            "scale_factor": float(self.scale_factor),
            "z_delta_l2": z_delta_l2,
            "neural_update_norm": float(self.neural_update_norm),
            "elapsed_s": float(self.elapsed_s),
            "checkpoint_out": self.checkpoint_out,
            "lora_adapter_out": self.lora_adapter_out,
            "uq_bundle_out": self.uq_bundle_out,
            "holdout_evaluations": self.holdout_evaluations,
            "stage1_screening": self.stage1_screening,
        }


__all__ = ["AdaptationConfig", "AdaptationResult"]
