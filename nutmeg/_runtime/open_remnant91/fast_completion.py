"""Opt-in exact CUDA isotope reduction with portable PyTorch fallback."""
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

    @triton.jit(do_not_specialize=["N"])
    def _minimum(
        a,
        z,
        query,
        groups,
        costs,
        energy_ids,
        remnant,
        out,
        N,
        COUNT: tl.constexpr,
        SLOTS: tl.constexpr,
        TILE: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        idx = tl.arange(0, TILE)
        az = idx < COUNT
        valid_row = row < N
        group = tl.load(groups + row, valid_row, 0)
        q = tl.load(query + row * 4, valid_row, 0)
        b = tl.load(query + row * 4 + 1, valid_row, 0)
        e = tl.load(energy_ids + row, valid_row, 0)
        rb = tl.load(a + idx, az, 0)
        rq = tl.load(z + idx, az, 0)
        db = b[:, None] - rb[None, :]
        dq = q[:, None] - rq[None, :]
        good = az[None, :] & valid_row[:, None] & (tl.abs(db) <= SLOTS)
        good = good & (dq >= -SLOTS) & (dq <= 2 * SLOTS)
        address = (group[:, None] * (2 * SLOTS + 1) + db + SLOTS) * (3 * SLOTS + 1) + dq + SLOTS
        p = tl.load(costs + address, good, float("inf"))
        m = tl.load(remnant + e[:, None] * COUNT + idx[None, :], az[None, :] & valid_row[:, None], 0)
        total = tl.where(good, p + m, float("inf"))
        is_nan = total != total
        minimum = tl.min(tl.where(is_nan, float("inf"), total), axis=1)
        any_nan = tl.sum(is_nan.to(tl.int32), axis=1) != 0
        tl.store(out + row, tl.where(any_nan, float("nan"), minimum), valid_row)


def fused_completion(self, last, budget, X, E):
    """Reuse reference particle grids and FP64 mass arithmetic (CUDA Triton or eager fallback)."""
    if not len(X):
        return E.new_empty(0)
    if not _HAS_TRITON or not X.is_cuda:
        return self._completion_reference(last, budget, X, E)
    bits = E.contiguous().view(torch.int64)
    identity = torch.cat((last[:, None], budget[:, None], X, bits[:, None]), dim=1)
    queries, restore = torch.unique(identity, dim=0, return_inverse=True)
    x = queries[:, 2:6].contiguous()
    states = queries[:, [0, 1, 4, 5]]
    groups, group_map = torch.unique(states, dim=0, return_inverse=True)
    costs = torch.stack([self.particle_grid(*group) for group in groups.tolist()]).to(self.dev)
    unique_e, energy_ids = torch.unique(queries[:, 6].contiguous(), return_inverse=True)
    remnant = self.minimum_remnant_mass(unique_e.view(torch.float64)).contiguous()
    output = E.new_empty(len(queries))
    rows = 2
    _minimum[(triton.cdiv(len(queries), rows),)](
        self.nucA.contiguous(),
        self.nucZ.contiguous(),
        x,
        group_map,
        costs,
        energy_ids,
        remnant,
        output,
        len(queries),
        self.nucA.numel(),
        self.slots,
        triton.next_power_of_2(self.nucA.numel()),
        rows,
        enable_fp_fusion=False,
        num_warps=8,
    )
    return output[restore]
