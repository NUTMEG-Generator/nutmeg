"""Native v0.1 K91 TorchInductor compilation & selective BF16 wrappers (zero ``_runtime``)."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from ..models.trunk90 import CausalTrunk90, TargetedLargeTrunk90
from .config import M2FastConfig


def _wrap_bf16_module_out_fp32(mod: nn.Module) -> None:
    """Wrap ``mod.forward`` in CUDA BF16 autocast while casting outputs back to FP32."""
    if getattr(mod, "_m2_bf16_wrapped", False):
        return
    orig_fwd = mod.forward

    def bf16_fwd(*args: Any, **kwargs: Any) -> Any:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = orig_fwd(*args, **kwargs)
        if torch.is_tensor(out) and out.is_floating_point():
            return out.float()
        if isinstance(out, tuple):
            return tuple(x.float() if (torch.is_tensor(x) and x.is_floating_point()) else x for x in out)
        return out

    mod.forward = bf16_fwd  # type: ignore[method-assign]
    mod._m2_bf16_wrapped = True


def install_fast_trunk90(
    target: Any,
    *,
    compile_blocks: bool | None = None,
    compile_trunk: bool = True,
    use_bf16: bool = False,
) -> Any:
    """Enable compiled/BF16 fast path natively on ``CausalTrunk90`` / ``TargetedLargeTrunk90`` or holder."""
    trunk = target
    if not hasattr(trunk, "enable_fast_blocks"):
        for attr in ("trunk", "gru"):
            sub = getattr(target, attr, None)
            if sub is not None and hasattr(sub, "enable_fast_blocks"):
                trunk = sub
                break
    do_compile = bool(compile_trunk if compile_blocks is None else compile_blocks)
    trunk.enable_fast_blocks(compile_trunk=do_compile, use_bf16=use_bf16)
    return trunk


def install_fast_k(model: Any, cfg: M2FastConfig) -> Any:
    """Enable compiled trunk, compiled chooser, and optional Tier-2 BF16 on ``KinematicsGeneratorK91``."""
    if cfg.tier == "off":
        return model
    if hasattr(model, "trunk") and isinstance(model.trunk, (CausalTrunk90, TargetedLargeTrunk90)):
        if cfg.k_fast_trunk or cfg.k_compile_trunk or cfg.bf16_k_trunk:
            install_fast_trunk90(
                model.trunk,
                compile_blocks=bool(cfg.k_compile_trunk),
                use_bf16=bool(cfg.bf16_k_trunk),
            )
    if cfg.k_compile_chooser and hasattr(model, "install_fast_chooser"):
        model.install_fast_chooser(compile_chooser=True)
    if cfg.bf16_k_encoder and hasattr(model, "encoder"):
        _wrap_bf16_module_out_fp32(model.encoder)
    if cfg.bf16_k_heads:
        for attr in (
            "head_z",
            "head_c",
            "phi_head",
            "pair_in",
            "pair_net",
            "y_head",
            "psi_head",
            "role59",
            "xin59",
            "xcls62",
            "ch63",
        ):
            sub = getattr(model, attr, None)
            if isinstance(sub, nn.Module):
                _wrap_bf16_module_out_fp32(sub)
    return model


__all__ = ["install_fast_k", "install_fast_trunk90"]
