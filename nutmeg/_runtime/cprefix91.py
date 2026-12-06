"""Serial FP64 mass sums for the C76 scorer (CUDA Triton with eager fallback)."""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _mass_prefix(
        masses,
        lengths,
        out,
        rows,
        mass_row,
        mass_column,
        length_row,
        out_row,
        out_column,
        SLOTS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        active = row < rows
        length = tl.load(lengths + row * length_row, mask=active, other=0)
        cumulative = tl.full((BLOCK,), 0.0, tl.float64)
        for slot in range(SLOTS):
            mass = tl.load(masses + row * mass_row + slot * mass_column, mask=active, other=0.0)
            cumulative = tl.where(slot < length, cumulative + mass, cumulative)
            tl.store(out + row * out_row + (slot + 1) * out_column, cumulative, mask=active)


def serial_prefix(masses, lengths, out):
    """Update columns 1..N with the same successive additions as the eager scorer."""
    rows, slots = masses.shape
    if not rows:
        return
    if not _HAS_TRITON or not masses.is_cuda:
        cumulative = torch.zeros(rows, dtype=torch.float64, device=masses.device)
        for slot in range(slots):
            active = slot < lengths
            cumulative = torch.where(active, cumulative + masses[:, slot].to(torch.float64), cumulative)
            out[:, slot + 1] = cumulative
        return
    block = 32
    _mass_prefix[(triton.cdiv(rows, block),)](
        masses,
        lengths,
        out,
        rows,
        *masses.stride(),
        lengths.stride(0),
        *out.stride(),
        slots,
        block,
        num_warps=1,
        enable_fp_fusion=False,
    )
