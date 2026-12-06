from __future__ import annotations

import torch


def masked_mean(values: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    mask_f = mask.to(dtype=values.dtype)
    while mask_f.ndim < values.ndim:
        mask_f = mask_f.unsqueeze(-1)
    denom = mask_f.sum(dim=dim).clamp_min(1.0)
    return (values * mask_f).sum(dim=dim) / denom


def assert_finite_tree(tree: dict[str, torch.Tensor]) -> None:
    for key, value in tree.items():
        if torch.is_tensor(value) and not torch.isfinite(value).all():
            raise FloatingPointError(f"non-finite tensor in {key}")
