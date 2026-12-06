"""Elevated particle-slot capacity support (slot_cap in {33, 64, 120}) for M2 multi-channel.

Provides a clean, self-contained port of both elevated slot capacities into `m2_multichan`
while keeping `slot_cap = 33` (`S_MAX = 32`) 100% bit-identical as the backward-compatible
default:

  - `slot_cap = 33` (`S_MAX = 32`): stock native 64-bit masks, dense `hadron_dp`, length edges
    `(4, 6, 9, 14, 21, 33)`. All installers are exact no-ops (or restore stock state).
  - `slot_cap = 64` (`S_MAX = 63`): native 64-bit masks with UB-free bit-62/63 helpers
    (`low_mask64`, `span_gaps64`, `K64SafeMask`), exact two-level `C` completion table
    (`B [-8, 63]`, `Q [-16, 72]`, `L [-3, 3]`), length edges `(4, 6, 9, 14, 21, 33, 48, 64)`.
  - `slot_cap = 120` (`S_MAX = 119`): two-word 128-bit slot masks (`mask128`, `int64 [..., 2]`,
    word 0 = slots 0-63, word 1 = slots 64-127), exact two-level `C` completion table
    (`B [-8, 119]`, `Q [-16, 72]`, `L [-3, 3]`), in-process K-data and K91 V2 / PRET63 sampler
    installers (`K128V2`), length edges `(4, 6, 9, 14, 21, 33, 48, 64, 90, 120)`.

Also provides:
  - `pad_event_slots_to_cap` & `count_cap_out_of_scope`: zero-pad legacy 32-slot H5 or encoded
    tables up to 63/119 slots without regenerating legacy shards, and validate/account for
    over-cap events (`cap_out_of_scope`) on 120-slot high-E shards.
  - `upcast_slot_cap_state_dict` & `upcast_ema_state_dict`: zero-padded, zero-RNG checkpoint
    upcasting (`33 -> 64`, `33 -> 120`, `64 -> 120`) keeping every other tensor bitwise identical.
"""
from __future__ import annotations

import functools
import hashlib
import math
import os
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn as nn

# ================================================================================================
# 1. Constants & Capacity Contract
# ================================================================================================
SUPPORTED_SLOT_CAPS: tuple[int, ...] = (33, 64, 120)
DEFAULT_SLOT_CAP: int = 33

_LENGTH_EDGES_BY_CAP: dict[int, tuple[int, ...]] = {
    33: (4, 6, 9, 14, 21, 33),
    64: (4, 6, 9, 14, 21, 33, 48, 64),
    120: (4, 6, 9, 14, 21, 33, 48, 64, 90, 120),
}

# Slot-indexed embedding keys subject to zero-padded upcasting across slot_cap upgrades.
_C_POS_SUFFIXES: tuple[str, ...] = ("pos.weight",)
_K_SLOT_SUFFIXES: tuple[str, ...] = ("step.weight", "encoder.rank.weight")


def validate_slot_cap(slot_cap: int) -> int:
    """Validate and return ``slot_cap`` in ``SUPPORTED_SLOT_CAPS`` (33, 64, 120)."""
    cap = int(slot_cap)
    if cap not in SUPPORTED_SLOT_CAPS:
        raise ValueError(f"Unsupported slot_cap={slot_cap!r}; expected one of {SUPPORTED_SLOT_CAPS}")
    return cap


def s_max_for_slot_cap(slot_cap: int) -> int:
    """Return ``S_MAX = slot_cap - 1`` (max ordinary non-remnant particles: 32, 63, or 119)."""
    return validate_slot_cap(slot_cap) - 1


def lmax_for_slot_cap(slot_cap: int) -> int:
    """Return ``topo67.LMAX = S_MAX + 2`` (34, 65, or 121)."""
    return s_max_for_slot_cap(slot_cap) + 2


def lmax76_for_slot_cap(slot_cap: int) -> int:
    """Return ``topo76.LMAX76 = S_MAX + 4`` (36, 67, or 123)."""
    return s_max_for_slot_cap(slot_cap) + 4


def uses_mask128(slot_cap: int) -> bool:
    """Return True iff ``slot_cap`` requires two-word 128-bit slot masks (``slot_cap == 120``)."""
    return validate_slot_cap(slot_cap) > 64


def length_edges_for_slot_cap(slot_cap: int) -> tuple[int, ...]:
    """Return canonical ``RaggedTable`` / ``fastsc.EDGES`` length buckets for ``slot_cap``."""
    return _LENGTH_EDGES_BY_CAP[validate_slot_cap(slot_cap)]


def residual_window_for_slot_cap(
    slot_cap: int,
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]]:
    """Return ``(b_range, q_range, l_range, win_a, win_z)`` matching ``tables120.py`` conventions.

    - ``b_range``: ``(-8, S_MAX)`` for elevated caps (`(-8, 36)` for cap 33)
    - ``q_range``: ``(-16, 72)`` for elevated caps (`(-16, 36)` for cap 33)
    - ``l_range``: ``(-3, 3)``
    - ``win_a``: ``(b_hi + S_MAX, -b_lo + S_MAX)`` covering ``A_T - 2*S_MAX .. A_T + ...``
    - ``win_z``: ``(q_hi + 2*S_MAX, -q_lo + 2*S_MAX)``
    """
    cap = validate_slot_cap(slot_cap)
    s_max = cap - 1
    b_range = (-8, 36) if cap == 33 else (-8, s_max)
    q_range = (-16, 36) if cap == 33 else (-16, 72)
    l_range = (-3, 3)
    win_a = (b_range[1] + s_max, -b_range[0] + s_max)
    win_z = (q_range[1] + 2 * s_max, -q_range[0] + 2 * s_max)
    return b_range, q_range, l_range, win_a, win_z


def resolve_slot_cap(mapping: Mapping[str, Any] | None, *, default: int = DEFAULT_SLOT_CAP) -> int:
    """Resolve ``slot_cap`` from a checkpoint contract, plan, or registry dict (default 33)."""
    if not isinstance(mapping, Mapping):
        return validate_slot_cap(default)
    val = mapping.get("slot_cap")
    if val is None:
        return validate_slot_cap(default)
    return validate_slot_cap(int(val))


# ================================================================================================
# 2. UB-Free 64-Bit Mask Helpers (native int64 up to slot 62 / n = 64, zero 1 << 63 UB)
# ================================================================================================
_BIT64_VALUES: tuple[int, ...] = tuple(1 << i for i in range(63)) + (-9223372036854775808,)
_LOW64_VALUES: tuple[int, ...] = tuple((1 << i) - 1 for i in range(63)) + (0x7FFFFFFFFFFFFFFF, -1)
_LUT_CACHE: dict[tuple[str, str], torch.Tensor] = {}


def _get_lut(name: str, device: torch.device | str) -> torch.Tensor:
    dev = torch.device(device)
    key = (name, str(dev))
    t = _LUT_CACHE.get(key)
    if t is None:
        vals = _BIT64_VALUES if name == "bit64" else _LOW64_VALUES
        t = torch.tensor(vals, dtype=torch.int64, device=dev)
        _LUT_CACHE[key] = t
    return t


def bit64(k: torch.Tensor | int, device: torch.device | str | None = None) -> torch.Tensor:
    """Return 64-bit bitmask ``1 << k`` (UB-free for ``k == 63``; ``0`` outside ``[0, 63]``)."""
    if not torch.is_tensor(k):
        dev = torch.device("cpu" if device is None else device)
        kk = int(k)
        val = _BIT64_VALUES[kk] if 0 <= kk <= 63 else 0
        return torch.tensor(val, dtype=torch.int64, device=dev)
    dev = k.device if device is None else torch.device(device)
    kl = k.to(device=dev, dtype=torch.int64)
    lut = _get_lut("bit64", dev)
    valid = (kl >= 0) & (kl < 64)
    return torch.where(valid, lut[kl.clamp(0, 63)], torch.zeros_like(kl))


def low_mask64(k: torch.Tensor | int, device: torch.device | str | None = None) -> torch.Tensor:
    """Return 64-bit mask with the lowest ``k`` bits set (UB-free for ``k == 63`` and ``k >= 64``)."""
    if not torch.is_tensor(k):
        dev = torch.device("cpu" if device is None else device)
        kk = max(0, min(int(k), 64))
        return torch.tensor(_LOW64_VALUES[kk], dtype=torch.int64, device=dev)
    dev = k.device if device is None else torch.device(device)
    kl = k.to(device=dev, dtype=torch.int64)
    lut = _get_lut("low64", dev)
    return lut[kl.clamp(0, 64)]


def range_mask64(lo: torch.Tensor | int, hi: torch.Tensor | int, device: torch.device | str | None = None) -> torch.Tensor:
    """Return 64-bit mask with bits ``[lo, hi)`` set (0 when ``hi <= lo``; UB-free up to 64)."""
    if not torch.is_tensor(lo) and not torch.is_tensor(hi):
        dev = torch.device("cpu" if device is None else device)
        return low_mask64(hi, dev) & ~low_mask64(lo, dev)
    if torch.is_tensor(lo):
        dev = lo.device if device is None else torch.device(device)
        lo_t = lo.to(device=dev, dtype=torch.int64)
        hi_t = hi.to(device=dev, dtype=torch.int64) if torch.is_tensor(hi) else torch.full_like(lo_t, int(hi))
    else:
        assert torch.is_tensor(hi)
        dev = hi.device if device is None else torch.device(device)
        hi_t = hi.to(device=dev, dtype=torch.int64)
        lo_t = torch.full_like(hi_t, int(lo))
    return low_mask64(hi_t, dev) & ~low_mask64(lo_t, dev)


def popcount64(x: torch.Tensor) -> torch.Tensor:
    """Exact branchless 64-bit SWAR popcount on ``int64`` bit patterns (all 64 bits incl. sign bit)."""
    # PyTorch right-shifts int64 arithmetically; mask off sign-extended high bits explicitly.
    m1 = 0x5555555555555555
    m2 = 0x3333333333333333
    m4 = 0x0F0F0F0F0F0F0F0F
    t = x - ((x >> 1) & m1)
    t = (t & m2) + ((t >> 2) & m2)
    t = (t + (t >> 4)) & m4
    t = t + (t >> 8)
    t = t + (t >> 16)
    t = t + (t >> 32)
    return t & 0x7F


def _unpack64_word(w: torch.Tensor, width: int) -> torch.Tensor:
    """Zero-LUT, torch.compile-friendly UB-free unpack of one signed int64 word into bool ``[..., width]`` (<= 64)."""
    if width <= 0:
        return torch.empty(w.shape + (0,), dtype=torch.bool, device=w.device)
    n_lo = min(width, 63)
    ar = torch.arange(n_lo, device=w.device)
    lo_bits = ((w[..., None] >> ar) & 1) != 0
    if width <= 63:
        return lo_bits
    # Bit 63 is the exact two's-complement sign bit of int64 (zero shift UB, zero LUT).
    bit63 = (w < 0)[..., None]
    return torch.cat((lo_bits, bit63), dim=-1)


def span_gaps64(bits: torch.Tensor, M: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """UB-free replacement for ``geo59.span_gaps`` handling slot 62 / ``n = 64`` without clamping."""
    dev = bits.device
    bm = _unpack64_word(bits, M)
    has = bm.any(1)
    first_ = torch.where(has, bm.long().argmax(1), torch.zeros_like(bits))
    last_ = torch.where(has, (M - 1) - bm.flip(1).long().argmax(1), torch.zeros_like(bits))
    span_bits = low_mask64(last_ + 1, dev) & ~low_mask64(first_, dev)
    gbits = torch.where(has, span_bits & ~bits, torch.zeros_like(bits))
    return first_, last_, gbits


# ================================================================================================
# 3. Two-Word 128-Bit Slot Mask Primitives (mask128, int64 [..., 2], for slot_cap = 120)
# ================================================================================================
_MASK64 = (1 << 64) - 1
_SIGN64 = 1 << 63
_U64_M1 = np.uint64(0x5555555555555555)
_U64_M2 = np.uint64(0x3333333333333333)
_U64_M4 = np.uint64(0x0F0F0F0F0F0F0F0F)
_U64_H01 = np.uint64(0x0101010101010101)
_C128_EMPTY = 128
_C128_NONE_FS = 1 << 20


def _u64_to_i64(u: int) -> int:
    u &= _MASK64
    return u - (1 << 64) if u >= _SIGN64 else u


def _i64_to_u64(v: int) -> int:
    return int(v) & _MASK64


def mask128_from_ints(xs, device: torch.device | str = "cpu") -> torch.Tensor:
    """Convert Python int (or iterable of arbitrary-width Python ints) -> ``int64 [..., 2]``."""
    dev = torch.device(device)
    if isinstance(xs, (int, np.integer)):
        iv = int(xs)
        return torch.tensor([_u64_to_i64(iv), _u64_to_i64(iv >> 64)], dtype=torch.int64, device=dev)
    flat = list(xs)
    if not flat:
        return torch.zeros((0, 2), dtype=torch.int64, device=dev)
    arr = np.empty((len(flat), 2), dtype=np.int64)
    for idx, x in enumerate(flat):
        iv = int(x)
        arr[idx, 0] = _u64_to_i64(iv)
        arr[idx, 1] = _u64_to_i64(iv >> 64)
    return torch.from_numpy(arr).to(dev)


def mask128_to_ints(m: torch.Tensor) -> list[int] | int:
    """Convert ``int64 [..., 2]`` two-word masks -> Python int (if 1-D) or nested list / flat list of ints."""
    a = m.detach().cpu().numpy()
    if a.ndim == 1:
        assert a.shape[0] == 2
        return _i64_to_u64(int(a[0])) | (_i64_to_u64(int(a[1])) << 64)
    if a.ndim == 2:
        assert a.shape[1] == 2
        return [_i64_to_u64(int(lo)) | (_i64_to_u64(int(hi)) << 64) for lo, hi in a.tolist()]
    flat = a.reshape(-1, 2)
    ints = np.empty(len(flat), dtype=object)
    for i, (lo, hi) in enumerate(flat.tolist()):
        ints[i] = _i64_to_u64(int(lo)) | (_i64_to_u64(int(hi)) << 64)
    return ints.reshape(a.shape[:-1]).tolist()


def mask128_zeros(shape: tuple[int, ...], device: torch.device | str = "cpu") -> torch.Tensor:
    """Return zero two-word mask tensor of shape ``(*shape, 2)``."""
    return torch.zeros(tuple(shape) + (2,), dtype=torch.int64, device=device)


def mask128_w2(x: torch.Tensor, *, batch_ndim: int | None = None) -> torch.Tensor:
    """Ensure ``x`` is a two-word ``[..., 2]`` mask (promoting legacy 64-bit ``[...]`` with ``hi = 0``).

    Pass ``batch_ndim`` (e.g. ``1`` for ``[N]`` vs ``[N, 2]``) when ``x`` is a batched mask so a
    batch of length 2 (shape ``(2,)``) is promoted to ``(2, 2)`` rather than treated as scalar.
    """
    if batch_ndim is not None:
        if x.ndim == batch_ndim + 1 and x.shape[-1] == 2:
            return x
        if x.ndim == batch_ndim:
            return torch.stack((x, torch.zeros_like(x)), dim=-1)
        raise ValueError(
            f"Expected mask with ndim in {{{batch_ndim}, {batch_ndim + 1}}} (last dim 2 when elevated), "
            f"got shape {tuple(x.shape)}"
        )
    if x.ndim >= 1 and x.shape[-1] == 2:
        return x
    return torch.stack((x, torch.zeros_like(x)), dim=-1)


def mask128_bit(j: torch.Tensor | int, device: torch.device | str | None = None) -> torch.Tensor:
    """Return two-word mask with only bit ``j`` set (``0`` outside ``[0, 127]``)."""
    if not torch.is_tensor(j):
        dev = torch.device("cpu" if device is None else device)
        jj = int(j)
        if 0 <= jj < 64:
            return torch.tensor([_BIT64_VALUES[jj], 0], dtype=torch.int64, device=dev)
        if 64 <= jj < 128:
            return torch.tensor([0, _BIT64_VALUES[jj - 64]], dtype=torch.int64, device=dev)
        return torch.zeros(2, dtype=torch.int64, device=dev)
    dev = j.device if device is None else torch.device(device)
    jl = j.to(device=dev, dtype=torch.int64)
    lo = bit64(jl, dev)
    hi = bit64(jl - 64, dev)
    return torch.stack((lo, hi), dim=-1)


def mask128_low(k: torch.Tensor | int, device: torch.device | str | None = None) -> torch.Tensor:
    """Return two-word mask with bits ``0 .. k-1`` set (clamped to ``[0, 128]``)."""
    if not torch.is_tensor(k):
        dev = torch.device("cpu" if device is None else device)
        kk = max(0, min(int(k), 128))
        lo = _LOW64_VALUES[min(kk, 64)]
        hi = _LOW64_VALUES[max(kk - 64, 0)]
        return torch.tensor([lo, hi], dtype=torch.int64, device=dev)
    dev = k.device if device is None else torch.device(device)
    kl = k.to(device=dev, dtype=torch.int64)
    lo = low_mask64(kl, dev)
    hi = low_mask64(kl - 64, dev)
    return torch.stack((lo, hi), dim=-1)


def mask128_range(lo: torch.Tensor | int, hi: torch.Tensor | int, device: torch.device | str | None = None) -> torch.Tensor:
    """Return two-word mask with bits ``[lo, hi)`` set."""
    if not torch.is_tensor(lo) and not torch.is_tensor(hi):
        dev = torch.device("cpu" if device is None else device)
        return mask128_low(hi, dev) & ~mask128_low(lo, dev)
    if torch.is_tensor(lo):
        dev = lo.device if device is None else torch.device(device)
        lo_t = lo.to(device=dev, dtype=torch.int64)
        hi_t = hi.to(device=dev, dtype=torch.int64) if torch.is_tensor(hi) else torch.full_like(lo_t, int(hi))
    else:
        assert torch.is_tensor(hi)
        dev = hi.device if device is None else torch.device(device)
        hi_t = hi.to(device=dev, dtype=torch.int64)
        lo_t = torch.full_like(hi_t, int(lo))
    return mask128_low(hi_t, dev) & ~mask128_low(lo_t, dev)


def mask128_test(m: torch.Tensor, j: torch.Tensor | int) -> torch.Tensor:
    """Test whether bit ``j`` is set in two-word mask ``m [..., 2]`` (broadcastable)."""
    dev = m.device
    w0, w1 = m[..., 0], m[..., 1]
    if not torch.is_tensor(j):
        jj = int(j)
        if 0 <= jj < 64:
            return (w0 & _BIT64_VALUES[jj]) != 0
        if 64 <= jj < 128:
            return (w1 & _BIT64_VALUES[jj - 64]) != 0
        return torch.zeros_like(w0, dtype=torch.bool)
    jl = j.to(device=dev, dtype=torch.int64)
    b0 = bit64(jl, dev)
    b1 = bit64(jl - 64, dev)
    return ((w0 & b0) != 0) | ((w1 & b1) != 0)


def mask128_unpack(m: torch.Tensor, M: int) -> torch.Tensor:
    """Unpack two-word mask ``m [..., 2]`` -> bool ``[..., M]`` (zero-LUT, torch.compile-safe, UB-free)."""
    if M <= 64:
        return _unpack64_word(m[..., 0], M)
    b0 = _unpack64_word(m[..., 0], 64)
    b1 = _unpack64_word(m[..., 1], M - 64)
    return torch.cat((b0, b1), dim=-1)


def mask128_pack(bm: torch.Tensor) -> torch.Tensor:
    """Pack bool tensor ``bm [..., M]`` (``M <= 128``) -> two-word ``int64 [..., 2]``."""
    dev = bm.device
    M = int(bm.shape[-1])
    if M > 128:
        raise ValueError(f"mask128_pack supports M <= 128, got M={M}")
    b_bool = bm.bool()
    lo_m = min(M, 64)
    ar0 = torch.arange(lo_m, device=dev)
    b0 = bit64(ar0, dev)
    # Sum over disjoint single-bit masks equals bitwise OR (wrap-around in int64 preserves bit 63!).
    w0 = (b_bool[..., :lo_m].to(torch.int64) * b0).sum(dim=-1) if lo_m > 0 else torch.zeros(b_bool.shape[:-1], dtype=torch.int64, device=dev)
    if M > 64:
        ar1 = torch.arange(M - 64, device=dev)
        b1 = bit64(ar1, dev)
        w1 = (b_bool[..., 64:M].to(torch.int64) * b1).sum(dim=-1)
    else:
        w1 = torch.zeros_like(w0)
    return torch.stack((w0, w1), dim=-1)


def mask128_any(m: torch.Tensor) -> torch.Tensor:
    """Return bool ``[...]`` indicating whether any bit is set in ``m [..., 2]``."""
    return (m[..., 0] != 0) | (m[..., 1] != 0)


def mask128_popcount(m: torch.Tensor, M: int | None = None) -> torch.Tensor:
    """Exact bit-count of two-word mask ``m [..., 2]`` (optional ``M`` kept for geo59 API parity)."""
    if m.ndim >= 1 and m.shape[-1] == 2:
        return popcount64(m[..., 0]) + popcount64(m[..., 1])
    return popcount64(m)


def mask128_lowest(m: torch.Tensor, M: int = 128) -> torch.Tensor:
    """Return index of lowest set bit in ``m [..., 2]`` (or ``M`` when ``m == 0``)."""
    bm = mask128_unpack(m, M)
    has = bm.any(dim=-1)
    first = bm.long().argmax(dim=-1)
    return torch.where(has, first, torch.full_like(first, M))


def mask128_masked_sum(a: torch.Tensor, rows: torch.Tensor, m: torch.Tensor, M: int) -> torch.Tensor:
    """Sum ``a[rows, :M, ...]`` over slots where bit mask ``m [N, 2]`` is set."""
    bm = mask128_unpack(m, M)
    sub = a[rows, :M]
    shape = bm.shape + (1,) * (sub.dim() - 2)
    return torch.where(bm.view(shape), sub, torch.zeros_like(sub)).sum(1)


def mask128_shl(m: torch.Tensor, k: torch.Tensor | int) -> torch.Tensor:
    """Exact 128-bit left shift ``m << k`` for two-word ``m [..., 2]`` and ``k >= 0`` (UB-free)."""
    dev = m.device
    w0, w1 = m[..., 0], m[..., 1]
    if not torch.is_tensor(k):
        kk = int(k)
        if kk <= 0:
            return m.clone()
        if kk >= 128:
            return torch.zeros_like(m)
        if kk == 64:
            return torch.stack((torch.zeros_like(w0), w0), dim=-1)
        if kk < 64:
            rshift = 64 - kk
            carry = (w0 >> rshift) & low_mask64(kk, dev)
            # PyTorch int64 left shift by kk in [1..63]: mask low (64-kk) bits first to stay UB-free.
            lo_masked = w0 & low_mask64(rshift, dev)
            hi_masked = w1 & low_mask64(rshift, dev)
            # Handle bit (rshift - 1) shifting into sign bit 63 explicitly!
            s_bit = bit64(rshift - 1, dev)
            lo_low = (lo_masked & ~s_bit) << kk
            lo_sign = torch.where((lo_masked & s_bit) != 0, _BIT64_VALUES[63], 0)
            hi_low = (hi_masked & ~s_bit) << kk
            hi_sign = torch.where((hi_masked & s_bit) != 0, _BIT64_VALUES[63], 0)
            return torch.stack((lo_low | lo_sign, (hi_low | hi_sign) | carry), dim=-1)
        # 64 < kk < 128
        sh = kk - 64
        rshift = 64 - sh
        lo_masked = w0 & low_mask64(rshift, dev)
        s_bit = bit64(rshift - 1, dev)
        hi_low = (lo_masked & ~s_bit) << sh
        hi_sign = torch.where((lo_masked & s_bit) != 0, _BIT64_VALUES[63], 0)
        return torch.stack((torch.zeros_like(w0), hi_low | hi_sign), dim=-1)

    kl = k.to(device=dev, dtype=torch.int64)
    # Exact bit-exact vectorized fallback via unpack/repack for arbitrary tensor shifts k (<= 128).
    # Fast path for scalar-equivalent / uniform k in tensor:
    if kl.numel() == 0:
        return torch.zeros_like(m)
    # Vectorized exact shift via 2-word arithmetic (no unpack overhead):
    k_cl = kl.clamp(0, 128)
    k0 = k_cl.clamp(0, 63)
    # Safe shift of a 64-bit word by s in [0..63]:
    def _shl64(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        # split top bit that lands at bit 63 from lower bits (which shift safely into 0..62)
        rem = (64 - s).clamp(1, 64)
        s_pos = (63 - s).clamp(0, 63)
        sb = bit64(s_pos, dev)
        keep_low = low_mask64(rem - 1, dev)
        low_part = (w & keep_low) << s
        sign_part = torch.where((w & sb) != 0, _BIT64_VALUES[63], 0)
        return torch.where(s == 0, w, torch.where(s >= 64, torch.zeros_like(w), low_part | sign_part))

    def _lshr64(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        sc = s.clamp(0, 63)
        mask = low_mask64(64 - sc, dev)
        return torch.where(s >= 64, torch.zeros_like(w), torch.where(s <= 0, w, (w >> sc) & mask))

    lt64 = k_cl < 64
    ge64 = (k_cl >= 64) & (k_cl < 128)
    out0 = torch.where(lt64, _shl64(w0, k0), torch.zeros_like(w0))
    carry = torch.where((k_cl > 0) & lt64, _lshr64(w0, 64 - k0), torch.zeros_like(w0))
    out1_lt = _shl64(w1, k0) | carry
    out1_ge = _shl64(w0, (k_cl - 64).clamp(0, 63))
    out1 = torch.where(lt64, out1_lt, torch.where(ge64, out1_ge, torch.zeros_like(w1)))
    return torch.stack((out0, out1), dim=-1)


def mask128_or_reduce(m: torch.Tensor, dim: int = 1) -> torch.Tensor:
    """Bitwise OR reduction of two-word mask ``m`` along ``dim`` (safe even when bit 63 is set)."""
    n = int(m.shape[dim])
    if n == 0:
        out_shape = list(m.shape)
        out_shape.pop(dim)
        return torch.zeros(out_shape, dtype=m.dtype, device=m.device)
    acc = m.select(dim, 0)
    for i in range(1, n):
        acc = acc | m.select(dim, i)
    return acc


def mask128_bits_to_mask(bits: torch.Tensor, M: int) -> torch.Tensor:
    """Drop-in replacement for ``geo59.bits_to_mask`` supporting both ``[N, 2]`` and ``[N]`` masks."""
    if bits.ndim >= 2 and bits.shape[-1] == 2:
        return mask128_unpack(bits, M)
    return _unpack64_word(bits, min(M, 64)) if M <= 64 else torch.cat(
        (_unpack64_word(bits, 64), torch.zeros(bits.shape + (M - 64,), dtype=torch.bool, device=bits.device)),
        dim=-1,
    )


def mask128_sum_m(m: torch.Tensor, rows: torch.Tensor, bits: torch.Tensor, M: int) -> torch.Tensor:
    """Drop-in replacement for ``geo59.sum_m`` on two-word masks ``bits [N, 2]``."""
    return mask128_masked_sum(m, rows, mask128_w2(bits, batch_ndim=1), M)


def mask128_sum_p(p: torch.Tensor, rows: torch.Tensor, bits: torch.Tensor, M: int) -> torch.Tensor:
    """Drop-in replacement for ``geo59.sum_p`` on two-word masks ``bits [N, 2]``."""
    return mask128_masked_sum(p, rows, mask128_w2(bits, batch_ndim=1), M)


def mask128_span_gaps(bits: torch.Tensor, M: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Drop-in replacement for ``geo59.span_gaps`` returning ``(first [N], last [N], gbits [N, 2])``."""
    b2 = mask128_w2(bits, batch_ndim=1)
    dev = b2.device
    bm = mask128_unpack(b2, M)
    has = bm.any(1)
    z = torch.zeros(len(b2), dtype=torch.int64, device=dev)
    first_ = torch.where(has, bm.long().argmax(1), z)
    last_ = torch.where(has, (M - 1) - bm.flip(1).long().argmax(1), z)
    span_bits = mask128_low(last_ + 1, dev) & ~mask128_low(first_, dev)
    gbits = torch.where(has[:, None], span_bits & ~b2, torch.zeros_like(b2))
    return first_, last_, gbits


# NumPy two-word helpers (for CPU parse65 / bld65 sidecars)
def _np_popcount64(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint64, copy=False)
    x = x - ((x >> np.uint64(1)) & _U64_M1)
    x = (x & _U64_M2) + ((x >> np.uint64(2)) & _U64_M2)
    x = (x + (x >> np.uint64(4))) & _U64_M4
    with np.errstate(over="ignore"):
        return ((x * _U64_H01) >> np.uint64(56)).astype(np.int64)


def _np_first_slot64(m: np.ndarray) -> np.ndarray:
    m = m.astype(np.uint64, copy=False)
    with np.errstate(over="ignore"):
        low = m & (~m + np.uint64(1))
    out = np.full(m.shape, 64, np.int64)
    nz = m != 0
    if nz.any():
        out[nz] = _np_popcount64(low[nz] - np.uint64(1))
    return out


def mask128_first_slot_np(m2: np.ndarray) -> np.ndarray:
    """First set bit of two-word uint64/int64 numpy array ``[..., 2]`` (128 if empty)."""
    u = m2.detach().cpu().numpy() if torch.is_tensor(m2) else np.asarray(m2)
    if u.ndim < 1 or u.shape[-1] != 2:
        raise ValueError(f"mask128_first_slot_np expects [..., 2], got shape {u.shape}")
    if u.dtype != np.uint64:
        u = np.ascontiguousarray(u.astype(np.int64)).view(np.uint64)
    lo, hi = u[..., 0], u[..., 1]
    return np.where(lo != 0, _np_first_slot64(lo), np.where(hi != 0, 64 + _np_first_slot64(hi), _C128_EMPTY))


def mask128_words_np(mask) -> np.ndarray:
    """Normalize ``c_mask`` ``[..., 2]`` or legacy 64-bit ``[...]`` -> ``uint64 [..., 2]``."""
    a = mask.detach().cpu().numpy() if torch.is_tensor(mask) else np.asarray(mask)
    if a.ndim == 2:
        a = np.stack((a, np.zeros_like(a)), axis=-1)
    elif a.ndim == 1 and a.shape[0] != 2:
        a = np.stack((a, np.zeros_like(a)), axis=-1)
    if a.dtype == np.uint64:
        return a
    return np.ascontiguousarray(a.astype(np.int64)).view(np.uint64)


def mask128_to_int_np(w2: np.ndarray) -> int:
    """One ``[2]`` uint64/int64 numpy pair -> Python int."""
    if w2.dtype != np.uint64:
        w2 = np.ascontiguousarray(w2, dtype=np.int64).view(np.uint64)
    return int(w2[0]) | (int(w2[1]) << 64)


def mask128_sidecar_words_np(side: Mapping[str, Any]) -> np.ndarray:
    """Sidecar dict -> ``[C, 2] int64`` two-word candidate masks (reads optional ``c_mask_hi``)."""
    lo = np.ascontiguousarray(np.asarray(side["c_mask"]).astype(np.uint64)).view(np.int64)
    if "c_mask_hi" in side:
        hi = np.ascontiguousarray(np.asarray(side["c_mask_hi"]).astype(np.uint64)).view(np.int64)
    else:
        hi = np.zeros_like(lo)
    return np.stack((lo, hi), axis=-1)


mask128 = SimpleNamespace(
    from_ints=mask128_from_ints,
    to_ints=mask128_to_ints,
    zeros=mask128_zeros,
    w2=mask128_w2,
    bit=mask128_bit,
    low=mask128_low,
    range_mask=mask128_range,
    test=mask128_test,
    unpack=mask128_unpack,
    pack=mask128_pack,
    any_=mask128_any,
    popcount=mask128_popcount,
    lowest=mask128_lowest,
    masked_sum=mask128_masked_sum,
    shl=mask128_shl,
    or_reduce=mask128_or_reduce,
    bits_to_mask=mask128_bits_to_mask,
    sum_m=mask128_sum_m,
    sum_p=mask128_sum_p,
    span_gaps=mask128_span_gaps,
    first_slot_np=mask128_first_slot_np,
    words_np=mask128_words_np,
    to_int_np=mask128_to_int_np,
    sidecar_words_np=mask128_sidecar_words_np,
)


# ================================================================================================
# 4. Two-Level Exact Completion Table for C (S_MAX = 63 / 119, 32-token incl. nu_e PDG=12)
# ================================================================================================
def dense_completion_layers(
    qtok: torch.Tensor,
    mtok: torch.Tensor,
    s_max: int,
    b_range: tuple[int, int],
    q_range: tuple[int, int],
    l_range: tuple[int, int],
) -> torch.Tensor:
    """Reference dense FP64 exact completion DP ``P[j, s, iB, iQ, iLe, iLm]`` (for tests & verification).

    ``qtok`` has shape ``[ntok, 4]`` with columns ``(Q, B, Le, Lmu)``; grid axes are ``(B, Q, Le, Lmu)``.
    """
    q_list = qtok.detach().cpu().long().tolist()
    m_list = mtok.detach().cpu().double().tolist()
    ntok = len(q_list)
    nB = b_range[1] - b_range[0] + 1
    nQ = q_range[1] - q_range[0] + 1
    nL = l_range[1] - l_range[0] + 1
    sh = (nB, nQ, nL, nL)
    P = torch.full((ntok + 1, int(s_max) + 1) + sh, math.inf, dtype=torch.float64)
    P[ntok, :, -b_range[0], -q_range[0], -l_range[0], -l_range[0]] = 0.0

    def _sl(d: int, n: int) -> tuple[slice, slice]:
        return (slice(0, n - d), slice(d, n)) if d >= 0 else (slice(-d, n), slice(0, n + d))

    for j in range(ntok - 1, -1, -1):
        P[j].copy_(P[j + 1])
        dq, db, dle, dlm = (int(v) for v in q_list[j])
        mj = float(m_list[j])
        if dq == 0 and db == 0 and dle == 0 and dlm == 0 and mj >= 0.0:
            continue
        if abs(db) >= nB or abs(dq) >= nQ or abs(dle) >= nL or abs(dlm) >= nL:
            continue
        sb, db_ = _sl(db, nB)
        sq, dq_ = _sl(dq, nQ)
        se, de_ = _sl(dle, nL)
        sm, dm_ = _sl(dlm, nL)
        Pj = P[j]
        for s in range(1, int(s_max) + 1):
            cand = Pj[s - 1, sb, sq, se, sm] + mj
            torch.minimum(Pj[s, db_, dq_, de_, dm_], cand, out=Pj[s, db_, dq_, de_, dm_])
    return P


def build_two_level_completion_dict(
    qtok: torch.Tensor,
    mtok: torch.Tensor,
    s_max: int,
    *,
    b_range: tuple[int, int] | None = None,
    q_range: tuple[int, int] | None = None,
    l_range: tuple[int, int] = (-3, 3),
    dtype: torch.dtype = torch.float64,
    build_sparse: bool = False,
) -> dict[str, Any]:
    """Build exact compact two-level completion table ``(Pinf, nsat, nmin, off, band)``.

    Exactness invariant: for every token suffix ``j in [0..ntok]``, slot budget ``s in [0..s_max]``,
    and grid state ``g = (B, Q, Le, Lm)`` inside ``(b_range, q_range, l_range)``:
      - ``nmin == 255``: unreachable at all ``s <= s_max`` -> ``+inf``
      - ``s < nmin``: unreachable at budget ``s`` -> ``+inf``
      - ``s >= nsat``: saturated -> ``Pinf[j, g]`` (including zero state ``nmin=0, nsat=0, Pinf=0.0``)
      - ``nmin <= s < nsat``: transition band -> ``band[off[j, g] + (s - nmin)]``

    Uses a single in-place ``[s_max + 1, nB, nQ, nLe, nLm]`` float64 working buffer so peak RAM
    stays ~0.55 GB even at ``s_max = 119`` (vs ~18 GB for a dense ``[33, 120, ...]`` table).
    """
    s_max = int(s_max)
    if s_max >= 255:
        raise ValueError(f"TwoLevelCompletionTable uint8 nmin/nsat requires s_max < 255, got {s_max}")
    q_list = qtok.detach().cpu().long().tolist()
    m_list = mtok.detach().cpu().double().tolist()
    ntok = len(q_list)
    if b_range is None:
        b_range = (-8, s_max)
    if q_range is None:
        q_range = (-16, 72)

    nB = b_range[1] - b_range[0] + 1
    nQ = q_range[1] - q_range[0] + 1
    nL = l_range[1] - l_range[0] + 1
    sh = (nB, nQ, nL, nL)
    G = nB * nQ * nL * nL

    Pinf = torch.full((ntok + 1, G), math.inf, dtype=dtype)
    nsat = torch.zeros((ntok + 1, G), dtype=torch.uint8)
    nmin = torch.full((ntok + 1, G), 255, dtype=torch.uint8)
    off = torch.zeros((ntok + 1, G), dtype=torch.int64)
    bands: list[torch.Tensor] = []

    # Working buffer P_cur[s, iB, iQ, iLe, iLm] for current suffix j (swept backward j = ntok .. 0).
    P_cur = torch.full((s_max + 1,) + sh, math.inf, dtype=torch.float64)
    P_cur[:, -b_range[0], -q_range[0], -l_range[0], -l_range[0]] = 0.0

    def _sl(d: int, n: int) -> tuple[slice, slice]:
        return (slice(0, n - d), slice(d, n)) if d >= 0 else (slice(-d, n), slice(0, n + d))

    # Zero-state linear index inside G
    g_zero = (((-b_range[0]) * nQ + (-q_range[0])) * nL + (-l_range[0])) * nL + (-l_range[0])

    # Snapshot helper for suffix j from P_cur
    def _record_suffix(j_idx: int, prev_identical: bool = False) -> None:
        if prev_identical:
            Pinf[j_idx].copy_(Pinf[j_idx + 1])
            nsat[j_idx].copy_(nsat[j_idx + 1])
            nmin[j_idx].copy_(nmin[j_idx + 1])
            # Reuse the exact same offsets in `band` (read-only) — saves ~20% band memory too!
            off[j_idx].copy_(off[j_idx + 1])
            return

        flat = P_cur.view(s_max + 1, G)
        pinf_64 = flat[s_max]
        reach = torch.isfinite(pinf_64)
        Pinf[j_idx] = pinf_64.to(dtype)
        if not bool(reach.any()):
            return

        # Compute exact nmin (first s with finite value) and nsat (first s reaching Pinf[g] in stored dtype)
        pinf_d = Pinf[j_idx]
        # Compare in stored dtype so band never stores redundant trailing entries equal to Pinf!
        flat_d = flat.to(dtype)
        fin = torch.isfinite(flat_d)
        nm_t = fin.to(torch.uint8).argmax(dim=0).to(torch.uint8)
        nm_t = torch.where(reach, nm_t, torch.full_like(nm_t, 255))
        eq_inf = fin & (flat_d == pinf_d[None, :])
        ns_t = eq_inf.to(torch.uint8).argmax(dim=0).to(torch.uint8)
        ns_t = torch.where(reach, ns_t, torch.zeros_like(ns_t))
        # Zero state is always nmin=0, nsat=0, Pinf=0
        nm_t[g_zero] = 0
        ns_t[g_zero] = 0
        nmin[j_idx] = nm_t
        nsat[j_idx] = ns_t

        # Pack transition band s in [nmin, nsat - 1]
        blen = (ns_t.to(torch.int64) - nm_t.to(torch.int64)).clamp_min(0)
        has_b = reach & (blen > 0)
        if bool(has_b.any()):
            cur_base = sum(int(b.numel()) for b in bands)
            gs = has_b.nonzero().flatten()
            lens = blen[gs]
            offs = torch.cumsum(lens, dim=0) - lens + cur_base
            off[j_idx, gs] = offs
            # Vectorized band gather via repeat_interleave
            tot = int(lens.sum().item())
            g_rep = torch.repeat_interleave(gs, lens)
            # Local offset within each state's band: arange(tot) - repeat_interleave(offs - cur_base, lens)
            local_starts = offs - cur_base
            s_rep = torch.arange(tot, dtype=torch.int64) - torch.repeat_interleave(local_starts, lens)
            s_rep = s_rep + torch.repeat_interleave(nm_t[gs].to(torch.int64), lens)
            bands.append(flat_d[s_rep, g_rep].contiguous())

    _record_suffix(ntok, prev_identical=False)
    for j in range(ntok - 1, -1, -1):
        dq, db, dle, dlm = (int(v) for v in q_list[j])
        mj = float(m_list[j])
        if (dq == 0 and db == 0 and dle == 0 and dlm == 0 and mj >= 0.0) or (
            abs(db) >= nB or abs(dq) >= nQ or abs(dle) >= nL or abs(dlm) >= nL
        ):
            _record_suffix(j, prev_identical=True)
            continue
        sb, db_ = _sl(db, nB)
        sq, dq_ = _sl(dq, nQ)
        se, de_ = _sl(dle, nL)
        sm, dm_ = _sl(dlm, nL)
        for s in range(1, s_max + 1):
            cand = P_cur[s - 1, sb, sq, se, sm] + mj
            torch.minimum(P_cur[s, db_, dq_, de_, dm_], cand, out=P_cur[s, db_, dq_, de_, dm_])
        _record_suffix(j, prev_identical=False)

    band = torch.cat(bands) if bands else torch.empty(0, dtype=dtype)
    out: dict[str, Any] = dict(
        Pinf=Pinf.contiguous(),
        nsat=nsat.contiguous(),
        nmin=nmin.contiguous(),
        off=off.contiguous(),
        band=band.contiguous(),
        s_max=s_max,
        ntok=ntok,
        b_range=b_range,
        q_range=q_range,
        l_range=l_range,
        shape=sh,
        G=G,
        dtype=str(dtype),
    )
    if build_sparse:
        st, ss, sm = _build_q_sparse_tables(out["Pinf"], out["nsat"], out["nmin"], sh)
        out["ST"], out["SS"], out["SM"] = st, ss, sm
    return out


def _build_q_sparse_tables(
    Pinf: torch.Tensor,
    nsat: torch.Tensor,
    nmin: torch.Tensor,
    shape: tuple[int, int, int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build 7-level sparse tables along the Q axis for O(1) range-min queries (matches ``tables120.py``)."""
    nB, nQ, nLe, nLm = shape
    K = int(math.floor(math.log2(max(nQ, 1)))) + 1
    # Reshape to [ntok+1, nB, nLe*nLm, nQ]
    nt1 = int(Pinf.shape[0])
    L2 = nLe * nLm
    p0 = Pinf.view(nt1, nB, nQ, L2).permute(0, 1, 3, 2).contiguous()
    s0 = nsat.view(nt1, nB, nQ, L2).permute(0, 1, 3, 2).contiguous()
    m0 = nmin.view(nt1, nB, nQ, L2).permute(0, 1, 3, 2).contiguous()

    ST = torch.full((K, nt1, nB, L2, nQ), math.inf, dtype=Pinf.dtype, device=Pinf.device)
    SS = torch.zeros((K, nt1, nB, L2, nQ), dtype=torch.uint8, device=Pinf.device)
    SM = torch.full((K, nt1, nB, L2, nQ), 255, dtype=torch.uint8, device=Pinf.device)
    ST[0].copy_(p0)
    SS[0].copy_(s0)
    SM[0].copy_(m0)
    for k in range(1, K):
        step = 1 << (k - 1)
        w = nQ - (1 << k) + 1
        if w <= 0:
            break
        ST[k, :, :, :, :w] = torch.minimum(ST[k - 1, :, :, :, :w], ST[k - 1, :, :, :, step : step + w])
        SS[k, :, :, :, :w] = torch.maximum(SS[k - 1, :, :, :, :w], SS[k - 1, :, :, :, step : step + w])
        SM[k, :, :, :, :w] = torch.minimum(SM[k - 1, :, :, :, :w], SM[k - 1, :, :, :, step : step + w])
    return ST.contiguous(), SS.contiguous(), SM.contiguous()


class TwoLevelCompletionTable:
    """Exact two-level completion table for ``C`` at elevated capacities (``S_MAX = 63`` or ``119``).

    Supports:
      - O(1) exact state lookup ``value(j, s, y)`` on CPU or CUDA.
      - Lazy 7-level Q-axis sparse range-min ``query_interval_min(j, s, ib, l_idx, iq_lo, iq_hi)``
        with exact band fallback (matching ``tables120.py``).
      - Sharing ONE table instance across all 18 channels on a device (~353 MB at cap 64,
        ~597 MB at cap 120 in exact float64).
    """

    def __init__(self, data: Mapping[str, Any], device: torch.device | str = "cpu"):
        self.dev = torch.device(device)
        self.Pinf: torch.Tensor = data["Pinf"].to(self.dev).contiguous()
        self.nsat: torch.Tensor = data["nsat"].to(self.dev).contiguous()
        self.nmin: torch.Tensor = data["nmin"].to(self.dev).contiguous()
        self.off: torch.Tensor = data["off"].to(self.dev).contiguous()
        self.band: torch.Tensor = data["band"].to(self.dev).contiguous()
        self.s_max = int(data["s_max"])
        self.ntok = int(data["ntok"])
        self.b_range: tuple[int, int] = tuple(int(v) for v in data["b_range"])  # type: ignore[assignment]
        self.q_range: tuple[int, int] = tuple(int(v) for v in data["q_range"])  # type: ignore[assignment]
        self.l_range: tuple[int, int] = tuple(int(v) for v in data["l_range"])  # type: ignore[assignment]
        self.shape: tuple[int, int, int, int] = tuple(int(v) for v in data["shape"])  # type: ignore[assignment]
        self.nB, self.nQ, self.nLe, self.nLm = self.shape
        self.G = int(data["G"])
        self._ST: torch.Tensor | None = data["ST"].to(self.dev).contiguous() if "ST" in data else None
        self._SS: torch.Tensor | None = data["SS"].to(self.dev).contiguous() if "SS" in data else None
        self._SM: torch.Tensor | None = data["SM"].to(self.dev).contiguous() if "SM" in data else None
        self._lg2: torch.Tensor | None = None

    def to(self, device: torch.device | str) -> "TwoLevelCompletionTable":
        dev = torch.device(device)
        if dev == self.dev:
            return self
        d: dict[str, Any] = dict(
            Pinf=self.Pinf,
            nsat=self.nsat,
            nmin=self.nmin,
            off=self.off,
            band=self.band,
            s_max=self.s_max,
            ntok=self.ntok,
            b_range=self.b_range,
            q_range=self.q_range,
            l_range=self.l_range,
            shape=self.shape,
            G=self.G,
        )
        if self._ST is not None and self._SS is not None and self._SM is not None:
            d["ST"], d["SS"], d["SM"] = self._ST, self._SS, self._SM
        return TwoLevelCompletionTable(d, device=dev)

    def ensure_sparse(self) -> None:
        if self._ST is None or self._SS is None or self._SM is None:
            self._ST, self._SS, self._SM = _build_q_sparse_tables(self.Pinf, self.nsat, self.nmin, self.shape)
        if self._lg2 is None:
            lg = [0] + [int(math.floor(math.log2(k))) for k in range(1, self.nQ + 1)]
            self._lg2 = torch.tensor(lg, dtype=torch.long, device=self.dev)

    def memory_bytes(self, *, include_sparse: bool = False) -> int:
        tot = sum(t.numel() * t.element_size() for t in (self.Pinf, self.nsat, self.nmin, self.off, self.band))
        if include_sparse and self._ST is not None and self._SS is not None and self._SM is not None:
            tot += sum(t.numel() * t.element_size() for t in (self._ST, self._SS, self._SM))
        return int(tot)

    def lookup_flat(self, j: torch.Tensor, s: torch.Tensor, g: torch.Tensor, in_grid: torch.Tensor) -> torch.Tensor:
        """Exact two-level lookup at flat grid indices ``g`` with mask ``in_grid`` -> float64."""
        jj = j.long().clamp(0, self.ntok)
        ss = s.long().clamp(0, self.s_max)
        gg = g.long().clamp(0, self.G - 1)
        ns = self.nsat[jj, gg].long()
        nm = self.nmin[jj, gg].long()
        ok = in_grid & (nm != 255) & (ss >= nm)
        is_sat = ok & (ss >= ns)
        is_band = ok & (ss < ns)
        out = torch.full(ok.shape, math.inf, dtype=torch.float64, device=self.dev)
        if bool(is_sat.any()):
            out[is_sat] = self.Pinf[jj[is_sat], gg[is_sat]].double()
        if bool(is_band.any()):
            idx_b = self.off[jj[is_band], gg[is_band]] + (ss[is_band] - nm[is_band])
            out[is_band] = self.band[idx_b].double()
        return out

    def value(self, j: torch.Tensor, s: torch.Tensor, y_bqll: torch.Tensor) -> torch.Tensor:
        """Exact ``P[j, s, y]`` for ``y_bqll [..., 4] = (B, Q, Le, Lmu)`` -> float64 ``[...]``."""
        yb = y_bqll[..., 0].long()
        yq = y_bqll[..., 1].long()
        yle = y_bqll[..., 2].long()
        ylm = y_bqll[..., 3].long()
        in_grid = (
            (yb >= self.b_range[0])
            & (yb <= self.b_range[1])
            & (yq >= self.q_range[0])
            & (yq <= self.q_range[1])
            & (yle >= self.l_range[0])
            & (yle <= self.l_range[1])
            & (ylm >= self.l_range[0])
            & (ylm <= self.l_range[1])
        )
        g = (
            ((yb - self.b_range[0]).clamp(0, self.nB - 1) * self.nQ + (yq - self.q_range[0]).clamp(0, self.nQ - 1))
            * self.nLe
            + (yle - self.l_range[0]).clamp(0, self.nLe - 1)
        ) * self.nLm + (ylm - self.l_range[0]).clamp(0, self.nLm - 1)
        return self.lookup_flat(j, s, g, in_grid)

    def query_interval_min(
        self,
        j: torch.Tensor,
        s: torch.Tensor,
        yb: torch.Tensor,
        yle: torch.Tensor,
        ylm: torch.Tensor,
        q_lo: torch.Tensor,
        q_hi: torch.Tensor,
    ) -> torch.Tensor:
        """Exact minimum of ``P[j, s, (yb, q, yle, ylm)]`` over ``q in [q_lo, q_hi]`` (inclusive).

        Uses O(1) 7-level Q-axis sparse tables whenever saturated (``s >= SS``) or provably
        infeasible (``s < SM``), and falls back to exact per-Q band lookup ONLY on the rare
        active transition-band states (matching ``tables120.py``).
        """
        self.ensure_sparse()
        assert self._ST is not None and self._SS is not None and self._SM is not None and self._lg2 is not None
        jj = j.long().to(self.dev)
        ss = s.long().to(self.dev).clamp(0, self.s_max)
        ib = yb.long().to(self.dev) - self.b_range[0]
        ile = yle.long().to(self.dev) - self.l_range[0]
        ilm = ylm.long().to(self.dev) - self.l_range[0]
        iql = (q_lo.long().to(self.dev) - self.q_range[0]).clamp(0, self.nQ - 1)
        iqh = (q_hi.long().to(self.dev) - self.q_range[0]).clamp(0, self.nQ - 1)

        in_range = (
            (ib >= 0)
            & (ib < self.nB)
            & (ile >= 0)
            & (ile < self.nLe)
            & (ilm >= 0)
            & (ilm < self.nLm)
            & (q_lo.long().to(self.dev) <= self.q_range[1])
            & (q_hi.long().to(self.dev) >= self.q_range[0])
            & (iql <= iqh)
        )
        out = torch.full(jj.shape, math.inf, dtype=torch.float64, device=self.dev)
        if not bool(in_range.any()):
            return out

        idx_ok = in_range.nonzero(as_tuple=False).flatten()
        j_v = jj[idx_ok]
        s_v = ss[idx_ok]
        ib_v = ib[idx_ok]
        l2_v = ile[idx_ok] * self.nLm + ilm[idx_ok]
        ql_v = iql[idx_ok]
        qh_v = iqh[idx_ok]
        span = (qh_v - ql_v + 1).clamp(1, self.nQ)
        kk = self._lg2[span]
        r0 = qh_v - (1 << kk) + 1

        p_min = torch.minimum(self._ST[kk, j_v, ib_v, l2_v, ql_v], self._ST[kk, j_v, ib_v, l2_v, r0]).double()
        s_max_rng = torch.maximum(self._SS[kk, j_v, ib_v, l2_v, ql_v], self._SS[kk, j_v, ib_v, l2_v, r0]).long()
        s_min_rng = torch.minimum(self._SM[kk, j_v, ib_v, l2_v, ql_v], self._SM[kk, j_v, ib_v, l2_v, r0]).long()

        # Fast-path O(1): (a) provably infeasible (s < min nmin or min Pinf == inf), (b) saturated (s >= max nsat)
        sat = (s_v >= s_max_rng) & torch.isfinite(p_min)
        need_fb = torch.isfinite(p_min) & (s_v >= s_min_rng) & ~sat

        res_v = torch.full_like(p_min, math.inf)
        res_v[sat] = p_min[sat]
        if bool(need_fb.any()):
            fb = need_fb.nonzero(as_tuple=False).flatten()
            lens = (qh_v[fb] - ql_v[fb] + 1).long()
            tot = int(lens.sum().item())
            starts = torch.cumsum(lens, dim=0) - lens
            q_exp = torch.repeat_interleave(ql_v[fb], lens) + (
                torch.arange(tot, device=self.dev) - torch.repeat_interleave(starts, lens)
            )
            j_exp = torch.repeat_interleave(j_v[fb], lens)
            s_exp = torch.repeat_interleave(s_v[fb], lens)
            ib_exp = torch.repeat_interleave(ib_v[fb], lens)
            l2_exp = torch.repeat_interleave(l2_v[fb], lens)
            g_exp = (ib_exp * self.nQ + q_exp) * (self.nLe * self.nLm) + l2_exp
            vals = self.lookup_flat(j_exp, s_exp, g_exp, torch.ones(tot, dtype=torch.bool, device=self.dev))
            seg_id = torch.repeat_interleave(torch.arange(len(fb), device=self.dev), lens)
            mins = torch.full((len(fb),), math.inf, dtype=torch.float64, device=self.dev)
            mins.scatter_reduce_(0, seg_id, vals, reduce="amin", include_self=True)
            res_v[fb] = mins

        out[idx_ok] = res_v
        return out


_TWO_LEVEL_TABLE_CACHE: dict[tuple, TwoLevelCompletionTable] = {}


def get_two_level_completion_table(
    qtok: torch.Tensor,
    mtok: torch.Tensor,
    slot_cap: int,
    *,
    device: torch.device | str = "cpu",
    b_range: tuple[int, int] | None = None,
    q_range: tuple[int, int] | None = None,
    l_range: tuple[int, int] | None = None,
    dtype: torch.dtype = torch.float64,
    cache_path: str | Path | None = None,
) -> TwoLevelCompletionTable:
    """Return a cached, channel-shared ``TwoLevelCompletionTable`` on ``device``."""
    cap = validate_slot_cap(slot_cap)
    s_max = s_max_for_slot_cap(cap)
    br_def, qr_def, lr_def, _, _ = residual_window_for_slot_cap(cap)
    br = br_def if b_range is None else tuple(int(v) for v in b_range)
    qr = qr_def if q_range is None else tuple(int(v) for v in q_range)
    lr = lr_def if l_range is None else tuple(int(v) for v in l_range)
    dev = torch.device(device)

    q_bytes = qtok.detach().cpu().long().contiguous().numpy().tobytes()
    m_bytes = mtok.detach().cpu().double().contiguous().numpy().tobytes()
    sig = hashlib.sha256(q_bytes + m_bytes).hexdigest()[:16]
    key = (cap, sig, br, qr, lr, str(dtype), str(dev))
    hit = _TWO_LEVEL_TABLE_CACHE.get(key)
    if hit is not None:
        return hit

    cpu_key = (cap, sig, br, qr, lr, str(dtype), "cpu")
    cpu_tbl = _TWO_LEVEL_TABLE_CACHE.get(cpu_key)
    if cpu_tbl is None:
        disk_path: Path | None = Path(cache_path) if cache_path is not None else None
        if disk_path is None:
            env_dir = os.environ.get("M2_TWO_LEVEL_CACHE_DIR", "").strip()
            if env_dir:
                disk_path = Path(env_dir) / f"two_level_cap{cap}_{sig}_{str(dtype).split('.')[-1]}.pt"
        if disk_path is not None and disk_path.exists():
            data = torch.load(disk_path, map_location="cpu", weights_only=False)
        else:
            data = build_two_level_completion_dict(
                qtok, mtok, s_max, b_range=br, q_range=qr, l_range=lr, dtype=dtype, build_sparse=False
            )
            if disk_path is not None:
                disk_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = disk_path.with_suffix(".pt.partial")
                torch.save(data, tmp)
                tmp.replace(disk_path)
        cpu_tbl = TwoLevelCompletionTable(data, device="cpu")
        _TWO_LEVEL_TABLE_CACHE[cpu_key] = cpu_tbl

    tbl = cpu_tbl if dev.type == "cpu" else cpu_tbl.to(dev)
    _TWO_LEVEL_TABLE_CACHE[key] = tbl
    return tbl


def _get_triton_two_level_kernels():
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    @triton.jit(do_not_specialize=["n"])
    def _tl_minimum(
        nuc_a,
        nuc_z,
        x,
        last_ptr,
        budget_ptr,
        energy_ids,
        minimum,
        pinf_ptr,
        nsat_ptr,
        nmin_ptr,
        off_ptr,
        band_ptr,
        output,
        n,
        isotopes: tl.constexpr,
        tile: tl.constexpr,
        rows: tl.constexpr,
        b_lo: tl.constexpr,
        b_hi: tl.constexpr,
        q_lo: tl.constexpr,
        q_hi: tl.constexpr,
        l_lo: tl.constexpr,
        l_hi: tl.constexpr,
        nQ: tl.constexpr,
        nLe: tl.constexpr,
        nLm: tl.constexpr,
        G: tl.constexpr,
    ):
        r = tl.program_id(0) * rows + tl.arange(0, rows)
        j = tl.arange(0, tile)
        live = r < n
        iso = j < isotopes
        last_r = tl.load(last_ptr + r, live, 0).to(tl.int64)
        bud_r = tl.load(budget_ptr + r, live, 0).to(tl.int64)
        e_id = tl.load(energy_ids + r, live, 0)
        eq = tl.load(x + 4 * r, live, 0).to(tl.int64)
        eb = tl.load(x + 4 * r + 1, live, 0).to(tl.int64)
        ele = tl.load(x + 4 * r + 2, live, 0).to(tl.int64)
        elm = tl.load(x + 4 * r + 3, live, 0).to(tl.int64)

        dq = eq[:, None] - tl.load(nuc_z + j, iso, 0).to(tl.int64)[None, :]
        db = eb[:, None] - tl.load(nuc_a + j, iso, 0).to(tl.int64)[None, :]
        le_ok = (ele >= l_lo) & (ele <= l_hi) & (elm >= l_lo) & (elm <= l_hi)
        in_grid = (
            live[:, None]
            & iso[None, :]
            & le_ok[:, None]
            & (db >= b_lo)
            & (db <= b_hi)
            & (dq >= q_lo)
            & (dq <= q_hi)
        )
        g = (((db - b_lo) * nQ + (dq - q_lo)) * nLe + (ele[:, None] - l_lo)) * nLm + (elm[:, None] - l_lo)
        idx = last_r[:, None] * G + g
        ns = tl.load(nsat_ptr + idx, in_grid, 0).to(tl.int64)
        nm = tl.load(nmin_ptr + idx, in_grid, 255).to(tl.int64)
        reach = in_grid & (nm != 255) & (bud_r[:, None] >= nm)
        is_sat = reach & (bud_r[:, None] >= ns)
        is_band = reach & (bud_r[:, None] < ns)
        p_sat = tl.load(pinf_ptr + idx, is_sat, float("inf")).to(tl.float64)
        b_off = tl.load(off_ptr + idx, is_band, 0).to(tl.int64)
        p_band = tl.load(band_ptr + b_off + (bud_r[:, None] - nm), is_band, float("inf")).to(tl.float64)
        particle = tl.where(is_sat, p_sat, tl.where(is_band, p_band, float("inf")))

        ej = e_id[:, None] * isotopes + j[None, :]
        min_rem = tl.load(minimum + ej, live[:, None] & iso[None, :], 0.0)
        cost = tl.where(reach, particle + min_rem, float("inf"))
        tl.store(output + r, tl.min(cost, 1), live)

    @triton.jit(do_not_specialize=["n"])
    def _tl_candidate(
        x,
        last_ptr,
        budget_ptr,
        energy_ids,
        energy,
        W,
        mass,
        nuc_a,
        nuc_z,
        ref,
        allow_ground,
        floor_e,
        lower,
        minimum,
        pinf_ptr,
        nsat_ptr,
        nmin_ptr,
        off_ptr,
        band_ptr,
        output,
        n,
        isotopes: tl.constexpr,
        tile: tl.constexpr,
        rows: tl.constexpr,
        allow_null: tl.constexpr,
        b_lo: tl.constexpr,
        b_hi: tl.constexpr,
        q_lo: tl.constexpr,
        q_hi: tl.constexpr,
        l_lo: tl.constexpr,
        l_hi: tl.constexpr,
        nQ: tl.constexpr,
        nLe: tl.constexpr,
        nLm: tl.constexpr,
        G: tl.constexpr,
    ):
        r = tl.program_id(0) * rows + tl.arange(0, rows)
        j = tl.arange(0, tile)
        live = r < n
        iso = j < isotopes
        last_r = tl.load(last_ptr + r, live, 0).to(tl.int64)
        bud_r = tl.load(budget_ptr + r, live, 0).to(tl.int64)
        e_id = tl.load(energy_ids + r, live, 0)
        eq = tl.load(x + 4 * r, live, 0).to(tl.int64)
        eb = tl.load(x + 4 * r + 1, live, 0).to(tl.int64)
        ele = tl.load(x + 4 * r + 2, live, 0).to(tl.int64)
        elm = tl.load(x + 4 * r + 3, live, 0).to(tl.int64)

        dq = eq[:, None] - tl.load(nuc_z + j, iso, 0).to(tl.int64)[None, :]
        db = eb[:, None] - tl.load(nuc_a + j, iso, 0).to(tl.int64)[None, :]
        le_ok = (ele >= l_lo) & (ele <= l_hi) & (elm >= l_lo) & (elm <= l_hi)
        in_grid = (
            live[:, None]
            & iso[None, :]
            & le_ok[:, None]
            & (db >= b_lo)
            & (db <= b_hi)
            & (dq >= q_lo)
            & (dq <= q_hi)
        )
        g = (((db - b_lo) * nQ + (dq - q_lo)) * nLe + (ele[:, None] - l_lo)) * nLm + (elm[:, None] - l_lo)
        idx = last_r[:, None] * G + g
        ns = tl.load(nsat_ptr + idx, in_grid, 0).to(tl.int64)
        nm = tl.load(nmin_ptr + idx, in_grid, 255).to(tl.int64)
        reach = in_grid & (nm != 255) & (bud_r[:, None] >= nm)
        is_sat = reach & (bud_r[:, None] >= ns)
        is_band = reach & (bud_r[:, None] < ns)
        p_sat = tl.load(pinf_ptr + idx, is_sat, float("inf")).to(tl.float64)
        b_off = tl.load(off_ptr + idx, is_band, 0).to(tl.int64)
        p_band = tl.load(band_ptr + b_off + (bud_r[:, None] - nm), is_band, float("inf")).to(tl.float64)
        particle = tl.where(is_sat, p_sat, tl.where(is_band, p_band, float("inf")))

        ej = e_id[:, None] * isotopes + j[None, :]
        minimum_rem = tl.load(minimum + ej, live[:, None] & iso[None, :], 0.0)
        cost = tl.where(reach, particle + minimum_rem, float("inf"))
        prefix = tl.load(mass + r, live, 0.0)
        w = tl.load(W + r, live, 1.0)
        ordinary = prefix + tl.min(cost, 1) < w

        gt = tl.load(ref + j, iso, 0.0)
        lt = tl.load(lower + ej, live[:, None] & iso[None, :], 0.0)
        floor = tl.load(floor_e + j, iso, 0.0)
        g_allowed = tl.load(allow_ground + j, iso, False)
        incident = tl.load(energy + 2 * e_id, live, 0.0)
        lab = tl.load(energy + 2 * e_id + 1, live, 1.0)
        gamma = (lab / w)[:, None]
        beta_gamma = (incident / w)[:, None]
        v = prefix[:, None] + particle
        v2 = v * v
        w2 = (w * w)[:, None]
        denominator = (2.0 * w)[:, None]
        ev_g = (w2 + v2 - gt[None, :] * gt[None, :]) / denominator
        ev_c_max = (w2 + v2 - lt * lt) / denominator
        gamma_v = gamma * v
        ev_c = tl.where((ev_c_max != ev_c_max) | (gamma_v != gamma_v), float("nan"), tl.minimum(ev_c_max, gamma_v))
        diff_g = ev_g * ev_g - v2
        diff_c = ev_c * ev_c - v2
        pg = libdevice.sqrt(tl.where(diff_g < 0, 0.0, diff_g))
        pc = libdevice.sqrt(tl.where(diff_c < 0, 0.0, diff_c))
        margin_g = lab[:, None] - gamma * ev_g + beta_gamma * pg - floor[None, :]
        margin_c = lab[:, None] - gamma * ev_c + beta_gamma * pc - floor[None, :]
        ground = g_allowed[None, :] & (v + gt[None, :] < w[:, None]) & (margin_g >= 0.0)
        continuum = (v + lt < w[:, None]) & (margin_c >= 0.0)
        possible = ground | continuum
        if allow_null:
            possible = tl.where(j[None, :] == 0, v < w[:, None], possible)
        closed = tl.sum((reach & possible).to(tl.int32), 1) != 0
        tl.store(output + r, ordinary & closed, live)

    return _tl_minimum, _tl_candidate


_TRITON_TWO_LEVEL_KERNELS = None


class MultiChannelTwoLevelFusedSupport:
    """Bitwise-exact Triton CUDA completion + joint-support masks reading ``TwoLevelCompletionTable`` directly."""

    def __init__(self, tables, two_level: TwoLevelCompletionTable):
        if torch.device(tables.dev).type != "cuda":
            raise ValueError("MultiChannelTwoLevelFusedSupport requires CUDA")
        global _TRITON_TWO_LEVEL_KERNELS
        import triton

        if _TRITON_TWO_LEVEL_KERNELS is None:
            _TRITON_TWO_LEVEL_KERNELS = _get_triton_two_level_kernels()
        self.tables = tables
        self.tl = two_level.to(tables.dev)
        self.dev = torch.device(tables.dev)
        self._triton = triton
        self._minimum, self._candidate = _TRITON_TWO_LEVEL_KERNELS
        self.n_iso = int(tables.nucA.numel())
        self.tile = int(triton.next_power_of_2(max(self.n_iso, 1)))
        self.tokens = torch.arange(len(tables.part), device=self.dev)

    def _energies(self, E: torch.Tensor):
        t = self.tables
        exact, mapping = torch.unique(E.contiguous().view(torch.int64), return_inverse=True)
        ue = exact.view(torch.float64)
        lower = t.continuum_floor(t.nucCls[None], ue[:, None]).contiguous()
        minimum = t.minimum_remnant_mass(ue).contiguous()
        lab = torch.stack((ue, ue + t.target_mass), dim=-1).contiguous()
        return mapping, lab, lower, minimum

    def _least(self, last, budget, X, eid, minimum):
        n = len(X)
        if n == 0:
            return minimum.new_empty(0)
        t = self.tables
        tl_t = self.tl
        output = minimum.new_empty(n)
        self._minimum[(self._triton.cdiv(n, 2),)](
            t.nucA,
            t.nucZ,
            X.contiguous(),
            last.long().contiguous(),
            budget.long().contiguous(),
            eid.contiguous(),
            minimum,
            tl_t.Pinf,
            tl_t.nsat,
            tl_t.nmin,
            tl_t.off,
            tl_t.band,
            output,
            n,
            self.n_iso,
            self.tile,
            2,
            tl_t.b_range[0],
            tl_t.b_range[1],
            tl_t.q_range[0],
            tl_t.q_range[1],
            tl_t.l_range[0],
            tl_t.l_range[1],
            tl_t.nQ,
            tl_t.nLe,
            tl_t.nLm,
            tl_t.G,
            enable_fp_fusion=False,
            num_warps=8,
        )
        return output

    def completion(self, last, budget, X, E):
        if not len(X):
            return E.new_empty(0)
        eid, _, _, minimum = self._energies(E)
        return self._least(last, budget, X, eid, minimum)

    def masks(self, last, budget, X, M, W, E, chunk=1024):
        t = self.tables
        tl_t = self.tl
        allowed = (self.tokens[None] >= last[:, None]) & (budget[:, None] >= 1)
        row, token = allowed.nonzero(as_tuple=True)
        eid, lab, lower, minimum = self._energies(E)
        if len(row):
            nx = (X[row] - t.qtok[token]).contiguous()
            result = torch.empty(len(token), dtype=torch.bool, device=self.dev)
            self._candidate[(self._triton.cdiv(len(token), 2),)](
                nx,
                token.long().contiguous(),
                (budget[row] - 1).long().contiguous(),
                eid[row].contiguous(),
                lab,
                W[row].contiguous(),
                (M[row] + t.mtok[token]).contiguous(),
                t.nucA,
                t.nucZ,
                t._iso_ref,
                t._iso_ground,
                t._iso_lab_floor,
                lower,
                minimum,
                tl_t.Pinf,
                tl_t.nsat,
                tl_t.nmin,
                tl_t.off,
                tl_t.band,
                result,
                len(token),
                self.n_iso,
                self.tile,
                2,
                t.allow_null_residual,
                tl_t.b_range[0],
                tl_t.b_range[1],
                tl_t.q_range[0],
                tl_t.q_range[1],
                tl_t.l_range[0],
                tl_t.l_range[1],
                tl_t.nQ,
                tl_t.nLe,
                tl_t.nLm,
                tl_t.G,
                enable_fp_fusion=False,
                num_warps=8,
            )
            allowed[row, token] = result
        eos = t.mode_masks(X, M, W, E).any(dim=1)
        least = self._least(last, budget, X, eid, minimum)
        return torch.cat((allowed, eos[:, None]), dim=1), least


# ================================================================================================
# 5. Event-Slot Zero Padding & Cap-Out-of-Scope Accounting (H5 & Encoded Tables)
# ================================================================================================
_H5_SLOT_KEYS: frozenset[str] = frozenset(
    {
        "final_p4",
        "final_pdg",
        "final_mask",
        "final_property_signature_id",
        "final_species_id",
        "final_mass",
        "final_masses",
        "final_charge",
        "final_status",
    }
)
_AR_SLOT_KEYS: frozenset[str] = frozenset(
    {
        "classes",
        "modes",
        "variable",
        "slot_mask",
        "fixed_mass",
        "fixed_mass64",
        "mass_lower",
        "reference",
        "p",
        "p_true",
        "p4",
    }
)


def _pad_or_trim_dim1(val: Any, target: int) -> Any:
    if torch.is_tensor(val):
        cur = int(val.shape[1])
        if cur == target:
            return val
        if cur > target:
            return val[:, :target].contiguous()
        pad_shape = (val.shape[0], target - cur) + tuple(val.shape[2:])
        return torch.cat((val, torch.zeros(pad_shape, dtype=val.dtype, device=val.device)), dim=1)
    if isinstance(val, np.ndarray):
        cur = int(val.shape[1])
        if cur == target:
            return val
        if cur > target:
            return np.ascontiguousarray(val[:, :target])
        pad_shape = (val.shape[0], target - cur) + tuple(val.shape[2:])
        return np.concatenate((val, np.zeros(pad_shape, dtype=val.dtype)), axis=1)
    return val


def count_cap_out_of_scope(rows: Mapping[str, Any], slot_cap: int) -> tuple[np.ndarray, int]:
    """Identify rows exceeding ``slot_cap`` (or ``s_max`` ordinary final slots).

    Works for both raw H5 dicts (``final_mask`` + optional ``remnant_present``) and encoded
    AR/M2 row dicts (``slot_mask``). Returns ``(over_cap_bool_mask [N], count_int)``.
    """
    cap = validate_slot_cap(slot_cap)
    s_max = cap - 1
    if "final_mask" in rows:
        fm = rows["final_mask"]
        fm_np = fm.detach().cpu().numpy().astype(bool) if torch.is_tensor(fm) else np.asarray(fm, dtype=bool)
        n_ord = fm_np.sum(axis=1)
        if "remnant_present" in rows and rows["remnant_present"] is not None:
            rp = rows["remnant_present"]
            rp_np = rp.detach().cpu().numpy().astype(bool) if torch.is_tensor(rp) else np.asarray(rp, dtype=bool)
            total_slots = n_ord + rp_np.astype(np.int64)
            over = (n_ord > s_max) | (total_slots > cap)
        else:
            over = n_ord > s_max
        return over.astype(bool), int(over.sum())
    if "slot_mask" in rows:
        sm = rows["slot_mask"]
        sm_np = sm.detach().cpu().numpy().astype(bool) if torch.is_tensor(sm) else np.asarray(sm, dtype=bool)
        n_tot = sm_np.sum(axis=1)
        over = n_tot > cap
        return over.astype(bool), int(over.sum())
    raise KeyError("Expected 'final_mask' (H5 dict) or 'slot_mask' (encoded table dict) in rows")


def pad_event_slots_to_cap(
    rows: Mapping[str, Any],
    target_slots: int,
    *,
    drop_out_of_scope: bool = False,
    return_stats: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, int]]:
    """Seamlessly zero-pad legacy 32-slot shards to ``target_slots`` (63/64/119/120) or trim wider shards.

    Supports both:
      1. Raw H5 v2 dicts (containing ``final_mask`` and ``final_*`` arrays/tensors):
         - ``target_slots`` is the ordinary final-particle width (e.g. ``63`` for cap 64, ``119`` for cap 120).
         - Legacy 32-slot shards are zero-padded on dim 1 to ``target_slots`` with zero data loss.
         - 120-slot high-E shards trimmed to e.g. ``target_slots = 63`` are checked for any active
           particles in slots ``>= target_slots`` (or total active slots ``> target_slots``),
           explicitly counting ``cap_out_of_scope`` (and dropping those rows if
           ``drop_out_of_scope=True``, else raising ``ValueError`` when ``return_stats=False``).
      2. Encoded AR/M2 table dicts (containing ``slot_mask``, ``classes``, ``p``, etc.):
         - ``target_slots`` is the total slot-table width (e.g. ``33``, ``64``, ``120``).
         - Checks active slots ``>= target_slots`` and counts ``cap_out_of_scope`` cleanly.
    """
    tgt = int(target_slots)
    if tgt < 1:
        raise ValueError(f"target_slots must be >= 1, got {target_slots!r}")

    is_h5 = "final_mask" in rows
    is_ar = "slot_mask" in rows
    if not is_h5 and not is_ar:
        raise KeyError("rows must contain 'final_mask' (H5) or 'slot_mask' (AR/M2)")

    mask_key = "final_mask" if is_h5 else "slot_mask"
    m_raw = rows[mask_key]
    m_np = m_raw.detach().cpu().numpy().astype(bool) if torch.is_tensor(m_raw) else np.asarray(m_raw, dtype=bool)
    N, cur_w = int(m_np.shape[0]), int(m_np.shape[1])

    # Count over-cap events: either total active count > tgt OR any active bit at index >= tgt.
    active_cnt = m_np.sum(axis=1)
    if cur_w > tgt:
        over = (active_cnt > tgt) | m_np[:, tgt:].any(axis=1)
    else:
        over = active_cnt > tgt
    n_out = int(over.sum())

    if n_out > 0 and not drop_out_of_scope and not return_stats:
        raise ValueError(
            f"Found {n_out}/{N} event(s) exceeding target_slots={tgt} (source width={cur_w}); "
            "pass drop_out_of_scope=True to filter and count them explicitly."
        )

    keep_np = ~over if (drop_out_of_scope and n_out > 0) else None
    keep_t = torch.from_numpy(keep_np) if keep_np is not None else None

    slot_keys = _H5_SLOT_KEYS if is_h5 else _AR_SLOT_KEYS
    out: dict[str, Any] = {}
    for k, v in rows.items():
        v_cur = v
        if keep_np is not None:
            if torch.is_tensor(v_cur) and v_cur.ndim >= 1 and int(v_cur.shape[0]) == N:
                assert keep_t is not None
                v_cur = v_cur[keep_t.to(v_cur.device)]
            elif isinstance(v_cur, np.ndarray) and v_cur.ndim >= 1 and int(v_cur.shape[0]) == N:
                v_cur = v_cur[keep_np]
        is_slot_field = (
            k in slot_keys
            and (
                (torch.is_tensor(v_cur) and v_cur.ndim >= 2 and int(v_cur.shape[1]) == cur_w)
                or (isinstance(v_cur, np.ndarray) and v_cur.ndim >= 2 and int(v_cur.shape[1]) == cur_w)
            )
        )
        if is_slot_field:
            v_cur = _pad_or_trim_dim1(v_cur, tgt)
        out[k] = v_cur

    stats = dict(
        rows_in=N,
        rows_out=int(N - n_out) if drop_out_of_scope else N,
        src_slots=cur_w,
        target_slots=tgt,
        cap_out_of_scope=n_out,
    )
    if return_stats:
        return out, stats
    return out


# ================================================================================================
# 6. Zero-Padded, Zero-RNG Checkpoint State-Dict Upcaster & Capacity Extension
# ================================================================================================
def _is_slot_upcast_key(key: str) -> bool:
    return any(key == s or key.endswith("." + s) for s in (_C_POS_SUFFIXES + _K_SLOT_SUFFIXES))


def upcast_slot_cap_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    target_state_dict: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Zero-pad slot-capacity embeddings in ``state_dict`` to match ``target_state_dict`` with zero RNG draw.

    Upcasts ONLY the exact slot-indexed embedding tables:
      - ``*pos.weight`` (``C`` positional embeddings: ``36 -> 67 -> 123``)
      - ``*step.weight`` (``K`` step embeddings: ``33 -> 64 -> 120``)
      - ``*encoder.rank.weight`` (``K`` rank embeddings: ``33 -> 64 -> 120``)

    Every other tensor is copied bitwise identically. Fails closed (``ValueError``) if a source
    embedding has MORE rows than the target (downcasting is forbidden) or if column widths differ.

    Note on forward semantics across ``slot_cap`` upgrades:
      - ``K`` upcast is strictly forward-invariant on short events (``n <= old_cap``) because all
        ``K`` positional indices ``0 .. n - 1`` hit unchanged embedding rows.
      - ``C`` rescales its normalized slot-budget feature ``s / S_MAX`` with the elevated ``S_MAX``,
        so ``C`` upcast is a clean fine-tuning warm-start rather than zero-shot logit-identical.
    """
    out: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        if not torch.is_tensor(v) or k not in target_state_dict or not torch.is_tensor(target_state_dict[k]):
            out[k] = v.clone() if torch.is_tensor(v) else v
            continue
        tgt = target_state_dict[k]
        if v.shape == tgt.shape:
            out[k] = v.clone()
            continue
        if _is_slot_upcast_key(k) and v.ndim == 2 and tgt.ndim == 2 and v.shape[1] == tgt.shape[1]:
            src_rows, dst_rows = int(v.shape[0]), int(tgt.shape[0])
            if src_rows > dst_rows:
                raise ValueError(
                    f"Cannot downcast slot-capacity tensor {k!r} from {src_rows} rows to {dst_rows} rows"
                )
            padded = torch.zeros((dst_rows, int(v.shape[1])), dtype=v.dtype, device=v.device)
            padded[:src_rows].copy_(v)
            out[k] = padded
            continue
        # Leave non-slot mismatches intact so strict load_state_dict reports the exact mismatch.
        out[k] = v.clone()
    return out


def upcast_ema_state_dict(
    ema_state: Mapping[str, Any],
    target_shadow: Mapping[str, torch.Tensor],
) -> dict[str, Any]:
    """Zero-pad ``ParameterEMA`` shadow tensors across a ``slot_cap`` upgrade (zero RNG draw)."""
    out = dict(ema_state)
    shadow = ema_state.get("shadow")
    if isinstance(shadow, Mapping):
        out["shadow"] = upcast_slot_cap_state_dict(shadow, target_shadow)
    return out


def _extend_embedding_zero_pad(emb: nn.Embedding, new_rows: int) -> nn.Embedding:
    """Resize ``nn.Embedding`` upward by zero-padding new rows with ZERO CPU or CUDA RNG consumption."""
    old_rows, dim = int(emb.num_embeddings), int(emb.embedding_dim)
    if new_rows < old_rows:
        raise ValueError(f"Cannot shrink embedding from {old_rows} to {new_rows}")
    if new_rows == old_rows:
        return emb
    padded = torch.zeros((new_rows, dim), device=emb.weight.device, dtype=emb.weight.dtype)
    with torch.no_grad():
        padded[:old_rows].copy_(emb.weight)
    padded.requires_grad_(bool(emb.weight.requires_grad))
    return nn.Embedding(
        new_rows,
        dim,
        padding_idx=emb.padding_idx,
        max_norm=emb.max_norm,
        norm_type=emb.norm_type,
        scale_grad_by_freq=emb.scale_grad_by_freq,
        sparse=emb.sparse,
        _weight=padded,
    )


def extend_c_capacity(model: nn.Module, slot_cap: int) -> nn.Module:
    """Zero-pad ``C.pos`` and resize ``C.causal`` to ``LMAX76 = slot_cap + 3`` with zero CPU/CUDA RNG draw.

    Because ``C`` conditions on the normalized slot-budget feature ``s / S_MAX``, loading a lower-cap
    checkpoint into a higher-cap ``C`` provides a clean fine-tuning warm-start (not zero-shot
    logit-identical), whereas ``K`` upcast via :func:`extend_k_capacity` is strictly forward-invariant
    on short events (``n <= old_cap``).
    """
    cap = validate_slot_cap(slot_cap)
    target_lmax = lmax76_for_slot_cap(cap)
    if hasattr(model, "pos") and isinstance(model.pos, nn.Embedding) and model.pos.num_embeddings < target_lmax:
        model.pos = _extend_embedding_zero_pad(model.pos, target_lmax)
    if hasattr(model, "causal") and torch.is_tensor(model.causal) and model.causal.shape[0] < target_lmax:
        dev = model.causal.device
        dt = model.causal.dtype
        model.register_buffer(
            "causal",
            torch.triu(torch.full((target_lmax, target_lmax), float("-inf"), device=dev, dtype=dt), 1),
            persistent=False,
        )
    if not getattr(model, "_slot_cap_pre_hook_installed", False):
        def _c_slot_upcast_hook(mod, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
            pos_k = prefix + "pos.weight"
            if pos_k in state_dict and hasattr(mod, "pos"):
                w = state_dict[pos_k]
                dst = int(mod.pos.num_embeddings)
                if w.ndim == 2 and w.shape[1] == mod.pos.embedding_dim and w.shape[0] < dst:
                    pad = torch.zeros((dst, w.shape[1]), dtype=w.dtype, device=w.device)
                    pad[: w.shape[0]].copy_(w)
                    state_dict[pos_k] = pad

        model._register_load_state_dict_pre_hook(_c_slot_upcast_hook, with_module=True)
        model._slot_cap_pre_hook_installed = True
    model.slot_cap = cap
    return model


def extend_k_capacity(model: nn.Module, slot_cap: int) -> nn.Module:
    """Zero-pad ``K.step`` and ``K.encoder.rank`` to ``slot_cap`` with zero RNG draw."""
    cap = validate_slot_cap(slot_cap)
    if hasattr(model, "step") and isinstance(model.step, nn.Embedding) and model.step.num_embeddings < cap:
        model.step = _extend_embedding_zero_pad(model.step, cap)
    enc = getattr(model, "encoder", None)
    if enc is not None and hasattr(enc, "rank") and isinstance(enc.rank, nn.Embedding) and enc.rank.num_embeddings < cap:
        enc.rank = _extend_embedding_zero_pad(enc.rank, cap)
    if not getattr(model, "_slot_cap_pre_hook_installed", False):
        def _k_slot_upcast_hook(mod, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
            for attr_k, emb_mod in (
                (prefix + "step.weight", getattr(mod, "step", None)),
                (prefix + "encoder.rank.weight", getattr(getattr(mod, "encoder", None), "rank", None)),
            ):
                if attr_k in state_dict and isinstance(emb_mod, nn.Embedding):
                    w = state_dict[attr_k]
                    dst = int(emb_mod.num_embeddings)
                    if w.ndim == 2 and w.shape[1] == emb_mod.embedding_dim and w.shape[0] < dst:
                        pad = torch.zeros((dst, w.shape[1]), dtype=w.dtype, device=w.device)
                        pad[: w.shape[0]].copy_(w)
                        state_dict[attr_k] = pad

        model._register_load_state_dict_pre_hook(_k_slot_upcast_hook, with_module=True)
        model._slot_cap_pre_hook_installed = True
    model.slot_cap = cap
    return model


# ================================================================================================
# 7. Self-Contained Runtime Installers (C globals, fastsc, K data builders, K64 / K128V2 models)
# ================================================================================================
def configure_c_slot_cap(slot_cap: int) -> int:
    """Configure ``lb67.S_MAX``, ``topo67.LMAX``, ``topo76.LMAX76`` safely for ``slot_cap``.

    If ``lb67`` is already importable, callers should ensure native 31-token ``lb67.tables("cpu")``
    is pre-populated before raising ``S_MAX`` when native tables are used. Idempotent and
    switchable across ``(33, 64, 120)`` in the same process.
    """
    cap = validate_slot_cap(slot_cap)
    s_max = s_max_for_slot_cap(cap)
    lmax = lmax_for_slot_cap(cap)
    lmax76 = lmax76_for_slot_cap(cap)
    try:
        import lb67

        lb67.S_MAX = s_max
    except ImportError:
        pass
    try:
        import topo67

        topo67.LMAX = lmax
    except ImportError:
        pass
    try:
        import topo76

        topo76.LMAX76 = lmax76
    except ImportError:
        pass
    return cap


_FASTSC_ORIG: dict[int, tuple[tuple[int, ...], Any]] = {}


def patch_fastsc_stream(FS, slot_cap: int) -> None:
    """Configure ``fastsc.EDGES`` and default ``RaggedTable`` width ``M`` for ``slot_cap``.

    Idempotent and cleanly reversible back to ``slot_cap = 33``.
    """
    cap = validate_slot_cap(slot_cap)
    key = id(FS)
    if key not in _FASTSC_ORIG:
        _FASTSC_ORIG[key] = (tuple(FS.EDGES), FS.RaggedTable.__init__)
    orig_edges, orig_init = _FASTSC_ORIG[key]

    FS.EDGES = orig_edges if cap == 33 else length_edges_for_slot_cap(cap)
    if cap == 33:
        FS.RaggedTable.__init__ = orig_init
        return

    def _ragged_init(self, d, dev, M=None, props=None):
        eff_M = cap if M is None else int(M)
        orig_init(self, d, dev, M=eff_M, props=props)
        if len(self.n) > 0:
            max_n = int(self.n.max().item())
            if max_n > eff_M:
                raise ValueError(
                    f"RaggedTable shard contains event with {max_n} slots > slot_cap={eff_M}"
                )

    FS.RaggedTable.__init__ = _ragged_init


# --- In-process K-data builder patchers (64-bit safe & full two-word 128-bit, zero test85 dep)
_K_DATA_SAVED: dict[tuple[str, str], Any] = {}
_K_DATA_ACTIVE_CAP: int = 33


def _save_attr(mod, name: str) -> None:
    key = (mod.__name__, name)
    if key not in _K_DATA_SAVED and hasattr(mod, name):
        _K_DATA_SAVED[key] = getattr(mod, name)


def _restore_k_data_originals() -> None:
    import sys

    for (mod_name, attr), orig in list(_K_DATA_SAVED.items()):
        mod = sys.modules.get(mod_name)
        if mod is not None:
            setattr(mod, attr, orig)


def _try_import(name: str):
    try:
        return __import__(name)
    except ImportError:
        return None


def _patch_k_data_cap64() -> None:
    """Patch ONLY the two signed-64-bit shift boundaries (slot 62 / n=64) in geo59 and bld59."""
    geo59 = _try_import("geo59")
    if geo59 is not None:
        _save_attr(geo59, "span_gaps")
        geo59.span_gaps = span_gaps64

    bld59 = _try_import("bld59")
    if bld59 is not None:
        _save_attr(bld59, "gate_fields")
        GO = bld59.GO
        CM = bld59.CM

        def gate_fields_cap64(rc, eb, gb, gkind, gj, gKC, gR, gns, Mb, budget, wl):
            """Verbatim bld59.gate_fields with UB-free 64-bit bit64 / range_mask64 at slot 62 / n=64."""
            p, m, n = rc["p"], rc["m"], rc["n"]
            dev = gb.device
            ar = torch.arange(Mb, device=dev)[None]
            nb = n[gb]
            main = gkind == 0
            C = torch.where(main, torch.zeros_like(gKC), gKC)
            firstC = torch.where(GO.bits_to_mask(C, Mb), ar, Mb).amin(1)
            win0 = torch.where(main, gj, firstC)
            offs = win0[:, None] + torch.arange(CM.LWIN, device=dev)[None]
            inb = (offs <= (nb - 2)[:, None]) & (offs < Mb)
            oc = offs.clamp_max(Mb - 1)
            bit = lambda X: ((X[:, None] & bit64(oc, dev)) != 0) & inb  # noqa: E731
            elig = bit(eb[gb])
            K = torch.where(main, gKC, torch.zeros_like(gKC))
            inC = bit(C)
            inR = bit(gR)
            emitted = inC & (oc < gj[:, None])
            wflags = torch.stack(
                (
                    inb,
                    torch.where(main[:, None], elig, inC),
                    torch.where(main[:, None], bit(K), inR),
                    torch.where(main[:, None], (oc == gj[:, None]) & inb, emitted),
                ),
                -1,
            ).double()
            suf = range_mask64(gj, (nb - 1).clamp_min(0), dev)
            sysb = torch.where(main, suf & ~K, gR)
            Ps = GO.sum_p(p, gb, sysb, Mb) + main.to(p.dtype)[:, None] * rc["pdep"][gb]
            Ms = bld59.mass_of(Ps)
            ms = GO.sum_m(m, gb, sysb, Mb) + main.to(p.dtype) * rc["mdep"][gb]
            MC = torch.where(main, torch.zeros_like(Ms), bld59.mass_of(GO.sum_p(p, gb, C, Mb)))
            feat = torch.stack(
                (
                    torch.log(Ms.clamp_min(1e-9)) / 5,
                    torch.log((Ms - ms).clamp_min(1e-9)) / 5,
                    torch.where(main, budget[gb, gj], torch.log(MC.clamp_min(1e-9)) / 5),
                    gns.double() / 3,
                    GO.popcount(sysb, Mb).double() / 10,
                    main.double(),
                ),
                -1,
            )
            return torch.cat((feat, wl[gb, gj].double()), -1), win0, wflags

        bld59.gate_fields = gate_fields_cap64


def _patch_k_data_cap120() -> None:
    """Self-contained two-word 128-bit in-process patcher for geo59/parse65/bld65/bld59/bld61/bld62/bld63/groupgeom91."""
    # 1. geo59
    geo59 = _try_import("geo59")
    if geo59 is not None:
        for attr, fn in (
            ("bits_to_mask", mask128_bits_to_mask),
            ("popcount", mask128_popcount),
            ("sum_m", mask128_sum_m),
            ("sum_p", mask128_sum_p),
            ("span_gaps", mask128_span_gaps),
        ):
            _save_attr(geo59, attr)
            setattr(geo59, attr, fn)
        _save_attr(geo59, "MASK128")
        geo59.MASK128 = True

    # 2. parse65
    parse65 = _try_import("parse65")
    if parse65 is not None:
        for attr in (
            "_first_slot",
            "resolve",
            "sample_groups",
            "logq_rows",
            "entropy_rows",
            "pad_rows",
            "words",
            "to_int",
            "sidecar_words",
            "MASK128",
        ):
            _save_attr(parse65, attr)

        def _resolve_128(mask, eff, w, level, inner):
            B, K = mask.shape[:2]
            sel = np.zeros((B, K), bool)
            if K == 0 or B == 0:
                return sel, 0
            lo, hi = mask[..., 0], mask[..., 1]
            neg = np.where(eff, -w, np.inf)
            order = np.argsort(neg, axis=1, kind="stable")
            used_lo = np.zeros(B, np.uint64)
            used_hi = np.zeros(B, np.uint64)
            rows = np.arange(B)
            for t in range(K):
                i = order[:, t]
                ml, mh = lo[rows, i], hi[rows, i]
                e = eff[rows, i]
                take = e & ((ml & used_lo) == 0) & ((mh & used_hi) == 0)
                sel[rows[take], i[take]] = True
                used_lo = np.where(take, used_lo | ml, used_lo)
                used_hi = np.where(take, used_hi | mh, used_hi)
            pc = np.where(eff, _np_popcount64(lo) + _np_popcount64(hi), 0).sum(1)
            orl = np.bitwise_or.reduce(np.where(eff, lo, np.uint64(0)), axis=1)
            orh = np.bitwise_or.reduce(np.where(eff, hi, np.uint64(0)), axis=1)
            conf = np.nonzero((pc > _np_popcount64(orl) + _np_popcount64(orh)) & (eff.sum(1) <= parse65.EXACT_MAX))[0]
            for b in conf.tolist():
                idx = np.nonzero(eff[b])[0]
                s_sel = parse65._pack_py([mask128_to_int_np(mask[b, x]) for x in idx], [float(x) for x in w[b, idx]])
                sel[b, :] = False
                sel[b, idx[np.asarray(s_sel, bool)]] = True
            return sel, len(conf)

        def _sample_groups_128(cand, seeds, return_info=False, want_logq=False, pi_override=None):
            n = parse65._np(cand["c_n"]).astype(np.int64)
            mask = mask128_words_np(cand["c_mask"])
            B, K = mask.shape[:2]
            pi = parse65._np(cand["c_pi"] if pi_override is None else pi_override).astype(np.float64)
            s = parse65._np(cand["c_s"]).astype(np.float64)
            level = parse65._np(cand["c_level"]).astype(np.int64)
            inner = parse65._np(cand["c_inner"]).astype(np.int64)
            u = parse65.uniforms(seeds, K)
            valid = np.arange(K)[None] < n[:, None]
            inc = valid & (u < pi)
            eff = inc.copy()
            w = s.copy()
            rows = np.arange(B)[:, None]
            for q in range(inner.shape[-1]):
                iq = inner[..., q]
                has = (level == 2) & (iq >= 0) & valid
                jc = np.where(has, iq, 0)
                eff &= ~has | inc[rows, jc]
                w = np.where(has, w + s[rows, jc], w)
            sel, nconf = _resolve_128(mask, eff, w, level, inner)
            tops = np.zeros((B, parse65.NT_ROW, 2), np.int64)
            subs = np.zeros((B, parse65.NT_ROW, parse65.NSUB, 2), np.int64)
            bb, jj = np.nonzero(sel)
            ov_t = ov_s = 0
            if len(bb):
                fs = mask128_first_slot_np(mask[bb, jj])
                ord_ = np.lexsort((jj, fs, bb))
                bb, jj = bb[ord_], jj[ord_]
                first = np.ones(len(bb), bool)
                first[1:] = bb[1:] != bb[:-1]
                start = np.maximum.accumulate(np.where(first, np.arange(len(bb)), 0))
                rank = np.arange(len(bb)) - start
                keep = rank < parse65.NT_ROW
                ov_t = int((~keep).sum())
                bk, jk, rk = bb[keep], jj[keep], rank[keep]
                tops[bk, rk] = mask[bk, jk].view(np.int64)
                l2 = keep & (level[bb, jj] == 2)
                if l2.any():
                    b2, j2, r2 = bb[l2], jj[l2], rank[l2]
                    im = np.zeros((len(b2), 3, 2), np.uint64)
                    ifs = np.full((len(b2), 3), _C128_NONE_FS, np.int64)
                    for q in range(3):
                        iq = inner[b2, j2, q]
                        okq = iq >= 0
                        im[okq, q] = mask[b2[okq], iq[okq]]
                        ifs[okq, q] = mask128_first_slot_np(im[okq, q])
                    oq = np.argsort(ifs, axis=1, kind="stable")
                    im = np.take_along_axis(im, oq[..., None], 1)
                    nin = (np.take_along_axis(ifs, oq, 1) < _C128_NONE_FS).sum(1)
                    for q in range(min(3, parse65.NSUB)):
                        okq = nin > q
                        subs[b2[okq], r2[okq], q] = im[okq, q].view(np.int64)
                    ov_s = int(np.maximum(nin - parse65.NSUB, 0).sum())
            if not return_info:
                return tops, subs
            info: dict[str, Any] = dict(
                n_conf=int(nconf),
                overflow_top=ov_t,
                overflow_sub=ov_s,
                sel=sel,
                n_sel=int(sel.sum()),
            )
            if want_logq:
                info["logq"] = _logq_rows_128(mask, pi, s, level, inner, n, sel)
            return tops, subs, info

        def _logq_rows_128(mask, pi, s, level, inner, n, sel):
            B = len(n)
            out = np.zeros(B)
            for b in range(B):
                k = int(n[b])
                if k == 0:
                    continue
                d = parse65._row_dist(
                    [mask128_to_int_np(mask[b, i]) for i in range(k)],
                    pi[b, :k].tolist(),
                    s[b, :k].tolist(),
                    level[b, :k].tolist(),
                    inner[b, :k].tolist(),
                )
                if d is None:
                    out[b] = np.nan
                else:
                    key = tuple(np.nonzero(sel[b, :k])[0].tolist())
                    p = d.get(key, 0.0)
                    out[b] = np.log(p) if p > 0 else -np.inf
            return out

        def _entropy_rows_128(cand, rows=None):
            n = parse65._np(cand["c_n"]).astype(np.int64)
            mask = mask128_words_np(cand["c_mask"])
            pi = parse65._np(cand["c_pi"]).astype(np.float64)
            s = parse65._np(cand["c_s"]).astype(np.float64)
            level = parse65._np(cand["c_level"]).astype(np.int64)
            inner = parse65._np(cand["c_inner"]).astype(np.int64)
            out = np.zeros(len(n))
            for b in range(len(n)):
                k = int(n[b])
                if k == 0:
                    continue
                d = parse65._row_dist(
                    [mask128_to_int_np(mask[b, i]) for i in range(k)],
                    pi[b, :k].tolist(),
                    s[b, :k].tolist(),
                    level[b, :k].tolist(),
                    inner[b, :k].tolist(),
                )
                out[b] = np.nan if d is None else -sum(p * np.log(p) for p in d.values() if p > 0)
            return out

        def _pad_rows_128(side, rows=None, K=None):
            ptr = side["c_ptr"]
            R = len(ptr) - 1
            rows = np.arange(R) if rows is None else np.asarray(rows, np.int64)
            a, b_ = ptr[rows], ptr[rows + 1]
            nn = b_ - a
            K = int(nn.max()) if K is None else int(K)
            j = np.arange(K)[None]
            ok = j < nn[:, None]
            gi = np.where(ok, a[:, None] + j, 0)
            out = dict(c_n=nn.astype(np.int64))
            out["c_mask"] = np.where(ok[..., None], mask128_sidecar_words_np(side)[gi], np.int64(0)).astype(np.int64)
            out["c_pi"] = np.where(ok, side["c_pi"][gi], 0).astype(np.float32)
            out["c_s"] = np.where(ok, side["c_s"][gi], 0).astype(np.float64)
            out["c_level"] = np.where(ok, side["c_level"][gi], 0).astype(np.int8)
            out["c_inner"] = np.where(ok[..., None], side["c_inner"][gi], -1).astype(np.int16)
            if "row_H" in side:
                out["row_H"] = side["row_H"][rows].astype(np.float64)
            return out

        parse65._first_slot = mask128_first_slot_np
        parse65.words = mask128_words_np
        parse65.to_int = mask128_to_int_np
        parse65.sidecar_words = mask128_sidecar_words_np
        parse65.resolve = _resolve_128
        parse65.sample_groups = _sample_groups_128
        parse65.logq_rows = _logq_rows_128
        parse65.entropy_rows = _entropy_rows_128
        parse65.pad_rows = _pad_rows_128
        parse65.MASK128 = True

    # 3. bld65
    bld65 = _try_import("bld65")
    if bld65 is not None:
        _save_attr(bld65, "Cand")
        _save_attr(bld65, "_stub_sample_groups")
        _save_attr(bld65, "MASK128")
        OrigCand = bld65.Cand

        class _Cand128(OrigCand):
            def __init__(self, path, nrows, dev, base=0):
                z = np.load(path, allow_pickle=False)
                ptr = z["c_ptr"].astype(np.int64)
                assert len(ptr) == nrows + 1, (path, len(ptr) - 1, nrows)
                ncand = np.diff(ptr)
                assert ncand.max(initial=0) <= bld65.K, f"{path}: a row has {int(ncand.max())} S0P candidates > SC_C65_K = {bld65.K}"
                C = int(ptr[-1])
                pad = lambda a: a if C else np.zeros((1,) + a.shape[1:], a.dtype)  # noqa: E731
                self.dev, self.nrows, self.base, self.path = dev, nrows, int(base), path
                self.ptr = torch.from_numpy(ptr).to(dev)
                self.hi = "c_mask_hi" in z.files
                self.t = dict(
                    mask=torch.from_numpy(pad(mask128_sidecar_words_np(z))).to(dev),
                    pi=torch.from_numpy(
                        pad((z["c_s0c"] if os.environ.get("SC_PARSE65_PI") == "s0c" else z["c_pi"]).astype(np.float32))
                    ).to(dev),
                    s=torch.from_numpy(pad(z["c_s"].astype(np.float32))).to(dev),
                    level=torch.from_numpy(pad(z["c_level"].astype(np.int64))).to(dev),
                    inner=torch.from_numpy(pad(z["c_inner"].astype(np.int64).reshape(-1, 3))).to(dev),
                    vclass=torch.from_numpy(
                        pad(z["c_vclass"].astype(np.int64) if "c_vclass" in z else np.full(C, -1, np.int64))
                    ).to(dev),
                )
                self.H = torch.from_numpy(z["row_H"].astype(np.float32)).to(dev) if "row_H" in z else torch.zeros(nrows, device=dev)

        def _stub_sample_groups_128(cand, seeds):
            n = cand["c65_n"]
            B = len(n)
            tops = np.zeros((B, bld65.NT_ROW, 2), np.int64)
            subs = np.zeros((B, bld65.NT_ROW, bld65.NSUB, 2), np.int64)
            rows = np.nonzero(n > 0)[0]
            if not len(rows):
                return tops, subs
            m2 = mask128_words_np(cand["c65_mask"])
            u = bld65.uniforms(seeds[rows], m2.shape[1])
            for i, b in enumerate(rows.tolist()):
                nb = int(n[b])
                pi, s, lev, inn = (
                    cand["c65_pi"][b, :nb],
                    cand["c65_s"][b, :nb],
                    cand["c65_level"][b, :nb],
                    cand["c65_inner"][b, :nb],
                )
                msk = [mask128_to_int_np(m2[b, c]) for c in range(nb)]
                inc = u[i, :nb] < pi
                w = s.astype(np.float64).copy()
                for c in range(nb):
                    if lev[c] == 2:
                        w[c] += sum(float(s[x]) for x in inn[c] if x >= 0)
                used, k = 0, 0
                for c in sorted(np.nonzero(inc)[0].tolist(), key=lambda c_: (-w[c_], c_)):
                    if k >= bld65.NT_ROW or (msk[c] & used):
                        continue
                    used |= msk[c]
                    tops[b, k] = m2[b, c].view(np.int64)
                    if lev[c] == 2:
                        for t_, x in enumerate([x for x in inn[c] if x >= 0][: bld65.NSUB]):
                            subs[b, k, t_] = m2[b, x].view(np.int64)
                    k += 1
            return tops, subs

        bld65.Cand = _Cand128
        bld65._stub_sample_groups = _stub_sample_groups_128
        bld65.MASK128 = True

    # 4. groupgeom91 (fix gbits broadcast in term_fields before wrapping bld59/bld61)
    gg91 = _try_import("groupgeom91")
    if gg91 is not None:
        _save_attr(gg91, "term_fields")
        orig_gg91_tf = _K_DATA_SAVED.get(("groupgeom91", "term_fields"), gg91.term_fields)

        def _gg91_term_fields_128(rc, tb, tj, kind, sysb, sysdep, objb, restb, restdep, depth, Sb, Mb, *, scales):
            import bld59 as B59

            GO, CM = B59.GO, B59.CM
            p, m = rc["p"], rc["m"]
            R = GO.sum_p(p, tb, sysb, Mb) + sysdep.to(p.dtype)[:, None] * rc["pdep"][tb]
            q = GO.sum_p(p, tb, objb, Mb)
            comp = (kind == CM.K_OT) | (kind == CM.K_SOT)
            px, mx = p[tb, :Mb], m[tb, :Mb]
            slots = torch.arange(Mb, device=p.device)[None]
            dep_slot = slots == rc["dep"][tb, None]
            vd = rc["var_dep"][tb]
            actual_m = torch.where(vd[:, None] & dep_slot, gg91.G.P.mass_of(px), mx)
            obj_mask = GO.bits_to_mask(objb, Mb)
            xs_raw, mo = gg91.group_mass(px, actual_m, obj_mask)
            m_o = torch.where(comp, mo, m[tb, tj])
            sys_mask = GO.bits_to_mask(sysb, Mb) | (sysdep[:, None] & dep_slot)
            sys_excess, M = gg91.group_mass(px, actual_m, sys_mask)
            rest_mask = GO.bits_to_mask(restb, Mb) | (restdep[:, None] & dep_slot)
            rest_actual_mass = torch.where(rest_mask, actual_m, 0.0).sum(-1)
            rest_kmm = gg91.G.sum_internal_kmm(gg91.G.pair_kmm_matrix(px, actual_m, rest_mask))
            nrest = GO.popcount(restb, Mb)
            srest = GO.sum_m(m, tb, restb, Mb)
            lo = srest + restdep.to(p.dtype) * rc["mdep"][tb]
            A = srest + restdep.to(p.dtype) * rc["adep"][tb]
            stable_above = (rest_actual_mass - lo) * (rest_actual_mass + lo) + 2 * rest_kmm
            single = (nrest == 1) & ~restdep
            deponly = (nrest == 0) & restdep
            rk = torch.where(
                deponly,
                torch.where(vd, GO.REST_VARDEP, GO.REST_FIXED),
                torch.where(single, GO.REST_FIXED, GO.REST_FREE),
            )
            m_rest = torch.where(deponly, rc["mdep"][tb], srest)
            km, k0 = gg91.bit_counts(m, tb, restb, Mb, GO)
            km = km + (restdep & (rc["mdep"][tb] > 0))
            k0 = k0 + (restdep & (rc["mdep"][tb] == 0))
            variable = vd & restdep
            fiber = gg91.G.above_fiber(gg91.G.rest_fiber(km, k0, variable, rc["mdep"][tb]).to(m), lo)
            recoil = GO.sum_p(p, tb, restb, Mb) + restdep.to(p.dtype)[:, None] * rc["pdep"][tb]
            recoil_mass = torch.where(rk == GO.REST_FIXED, m_rest, (rest_actual_mass.square() + 2 * rest_kmm).sqrt())
            pair_q, _ = gg91.G.pair_excess(q, recoil, m_o, recoil_mass)
            gm = GO.split_geometry(
                R,
                q,
                m_o,
                lo,
                A,
                rk,
                m_rest,
                rc["kmag"][tb],
                rc["W"][tb],
                fiber=fiber,
                parent_mass=M,
                stable_above=stable_above,
                object_rest_excess=pair_q,
            )
            sx = GO.sum_m(m, tb, objb, Mb)
            _, MS = gg91.group_mass(px, actual_m, GO.bits_to_mask(Sb, Mb))
            floor_is_partition = (sys_mask == (rest_mask | obj_mask)).all(1) & ~(rest_mask & obj_mask).any(1)
            floor_delta = torch.where(sys_mask, actual_m - mx, 0.0).sum(-1)
            phys = torch.where(comp & floor_is_partition, sys_excess + floor_delta, gm["M"] - lo - sx)
            cut = torch.minimum(torch.full_like(sx, CM.DELTA), CM.MCAP - sx)
            xshi_raw = torch.minimum(cut, phys)
            axm, ax0 = gg91.bit_counts(m, tb, objb, Mb, GO)
            ax = gg91.H.fiber_exponent(axm, ax0, object_mass=True).to(m)
            at = torch.where(phys <= cut, gg91.G.rest_fiber(km + 1, k0, variable, rc["mdep"][tb]).to(m), 0.0)
            left, right, xshi, jx = gg91._xs_distances(
                xs_raw, torch.zeros_like(sx), xshi_raw, scales["xs0"], scales["xs0"], ax, at
            )
            xs = torch.where(left <= right, left, xshi - right)
            code = torch.where(
                kind == CM.K_MT,
                0,
                torch.where(kind == CM.K_OT, 1, torch.where(kind == CM.K_SOT, 4, torch.where(depth == 2, 3, 2))),
            )
            sizeS = GO.popcount(Sb, Mb)
            role = GO.role_feats(code, gm["M"], MS, gm["kap"], nrest, sizeS, restdep, comp)
            role_x = GO.role_feats(
                code, gm["M"], torch.where(kind == CM.K_OT, 0.0, MS), gm["M"] - sx - lo, nrest, sizeS, restdep, comp
            )
            first, last, gbits = GO.span_gaps(objb, Mb)
            gbits = torch.where(comp[:, None] if gbits.ndim == 2 else comp, gbits, 0)
            xfeat = GO.xfeats(
                GO.popcount(objb, Mb), sx, xshi_raw, gm["M"], kind == CM.K_SOT, last - first + 1, GO.popcount(gbits, Mb)
            )
            obj_ok = ~comp | ((m_o > 0) & (xs_raw > 0) & (xs_raw <= xshi_raw) & (xshi > 0) & torch.isfinite(jx))
            return dict(
                gm=gm,
                comp=comp,
                m_o=m_o,
                xs=xs,
                xshi=xshi,
                xsleft=left,
                xsright=right,
                xlogjac=jx,
                role=role,
                role_x=role_x,
                xfeat=xfeat,
                gbits=gbits,
                ok=gm["ok"] & obj_ok,
                R=R,
                q=q,
                rk=rk,
                m_rest=m_rest,
                lo=lo,
                A=A,
                obj_ok=obj_ok,
            )

        gg91.term_fields = _gg91_term_fields_128
    else:
        orig_gg91_tf = None

    # 5. bld59
    bld59 = _try_import("bld59")
    if bld59 is not None:
        for attr in (
            "_elig_bits",
            "_m128",
            "term_fields",
            "term_geometry",
            "term_geometry_arr",
            "gate_fields",
            "pattern_fields",
            "MASK128",
        ):
            _save_attr(bld59, attr)
        GO = bld59.GO
        CM = bld59.CM

        def _elig_bits_128(n, ls, lok):
            out = np.zeros(len(n), dtype=object)
            for b in range(len(n)):
                e = (1 << (int(n[b]) - 1)) - 1
                if lok[b] and ls[b] < n[b] - 1:
                    e &= ~(1 << int(ls[b]))
                out[b] = e
            return out

        # Check whether groupgeom91.install() already bound a partial onto bld59.term_fields
        cur_tf = bld59.term_fields
        gg91_scales = None
        if gg91 is not None and isinstance(cur_tf, functools.partial) and cur_tf.func in (orig_gg91_tf, gg91.term_fields):
            gg91_scales = cur_tf.keywords.get("scales")

        def _m128_fn(x, dev):
            return mask128_from_ints(x, dev)

        if gg91_scales is not None and gg91 is not None:
            active_term_fields = functools.partial(gg91.term_fields, scales=gg91_scales)
        else:
            def active_term_fields(rc, tb, tj, kind, sysb, sysdep, objb, restb, restdep, depth, Sb, Mb):
                p, m = rc["p"], rc["m"]
                R = GO.sum_p(p, tb, sysb, Mb) + sysdep.to(p.dtype)[:, None] * rc["pdep"][tb]
                q = GO.sum_p(p, tb, objb, Mb)
                comp = (kind == CM.K_OT) | (kind == CM.K_SOT)
                m_o = torch.where(comp, bld59.mass_of(q), m[tb, tj])
                nrest = GO.popcount(restb, Mb)
                srest = GO.sum_m(m, tb, restb, Mb)
                lo = srest + restdep.to(p.dtype) * rc["mdep"][tb]
                A = srest + restdep.to(p.dtype) * rc["adep"][tb]
                single = (nrest == 1) & ~restdep
                deponly = (nrest == 0) & restdep
                rk = torch.where(
                    deponly,
                    torch.where(rc["var_dep"][tb], GO.REST_VARDEP, GO.REST_FIXED),
                    torch.where(single, GO.REST_FIXED, GO.REST_FREE),
                )
                m_rest = torch.where(deponly, rc["mdep"][tb], srest)
                gm = GO.split_geometry(R, q, m_o, lo, A, rk, m_rest, rc["kmag"][tb], rc["W"][tb])
                sx = GO.sum_m(m, tb, objb, Mb)
                MS = torch.where(mask128_any(Sb), bld59.mass_of(GO.sum_p(p, tb, Sb, Mb)), torch.zeros_like(sx))
                xshi = torch.minimum(torch.minimum(torch.full_like(sx, CM.DELTA), CM.MCAP - sx), gm["M"] - lo - sx)
                xs = m_o - sx
                code = torch.where(
                    kind == CM.K_MT,
                    0,
                    torch.where(kind == CM.K_OT, 1, torch.where(kind == CM.K_SOT, 4, torch.where(depth == 2, 3, 2))),
                )
                sizeS = GO.popcount(Sb, Mb)
                role = GO.role_feats(code, gm["M"], MS, gm["kap"], nrest, sizeS, restdep, comp)
                role_x = GO.role_feats(
                    code,
                    gm["M"],
                    torch.where(kind == CM.K_OT, torch.zeros_like(MS), MS),
                    gm["M"] - sx - lo,
                    nrest,
                    sizeS,
                    restdep,
                    comp,
                )
                f_, l_, gbits = GO.span_gaps(objb, Mb)
                gbits = torch.where(comp[:, None], gbits, torch.zeros_like(gbits))
                xfeat = GO.xfeats(
                    GO.popcount(objb, Mb), sx, xshi, gm["M"], kind == CM.K_SOT, l_ - f_ + 1, GO.popcount(gbits, Mb)
                )
                ok = gm["ok"] & (~comp | ((xs >= 0) & (xs <= xshi)))
                return dict(
                    gm=gm,
                    comp=comp,
                    m_o=m_o,
                    xs=xs,
                    xshi=xshi,
                    role=role,
                    role_x=role_x,
                    xfeat=xfeat,
                    gbits=gbits,
                    ok=ok,
                    R=R,
                    q=q,
                    rk=rk,
                    m_rest=m_rest,
                    lo=lo,
                    A=A,
                )

        def _term_geometry_128(bt, Mb, geo, T, dev):
            """Verbatim bld59m.term_geometry + K91 V2 groupgeom91 field pass-through."""
            if not T:
                z = torch.zeros(0, dtype=torch.int64, device=dev)
                return dict(t_b=z, t_n=0)
            rc = bld59.row_consts(bt, Mb, geo)
            A_arr = np.array([(t[0], t[1], t[2]) for t in T], dtype=np.int64)
            tb = torch.tensor(A_arr[:, 0], device=dev)
            kind = torch.tensor(A_arr[:, 1], device=dev)
            tj = torch.tensor(A_arr[:, 2], device=dev)
            sysb = _m128_fn([t[3] for t in T], dev)
            sysdep = torch.tensor([t[4] for t in T], dtype=torch.bool, device=dev)
            objb = _m128_fn([t[5] for t in T], dev)
            restb = _m128_fn([t[6] for t in T], dev)
            restdep = torch.tensor([t[7] for t in T], dtype=torch.bool, device=dev)
            depth = torch.tensor([t[8] for t in T], dtype=torch.int64, device=dev)
            Sb = _m128_fn([t[9] for t in T], dev)
            f = bld59.term_fields(rc, tb, tj, kind, sysb, sysdep, objb, restb, restdep, depth, Sb, Mb)
            gm = f["gm"]
            out = dict(
                t_b=tb,
                t_j=tj,
                t_kind=kind,
                t_depth=depth,
                t_ok=f["ok"],
                t_z=gm["z"],
                t_xi=gm["xi"],
                t_xlo=gm["xlo"],
                t_xhi=gm["xhi"],
                t_c=gm["c"],
                t_phi=gm["phi"],
                t_logY=gm["logY"],
                t_refp=gm["ref_phi"],
                t_refr=gm["ref_rho"],
                t_logrho=gm["logrho"],
                t_kap=gm["kap"],
                t_lo=gm["lo"],
                t_A=gm["A"],
                t_zpres=gm["zpres"],
                t_hp=gm["hp"],
                t_role=f["role"],
                t_rolex=f["role_x"],
                t_comp=f["comp"],
                t_xs=f["xs"],
                t_xshi=f["xshi"],
                t_xfeat=f["xfeat"],
                t_xbits=objb,
                t_gbits=f["gbits"],
                t_Mo=f["m_o"],
                t_n=len(T),
            )
            if "clo" in gm:
                out.update(
                    t_clo=gm["clo"],
                    t_chi=gm["chi"],
                    t_zlo=gm["zlo"],
                    t_zhi=gm["zhi"],
                    t_z91=gm["z91"],
                    t_zorigin=gm["zorigin"],
                    t_xleft=gm["xleft"],
                    t_xright=gm["xright"],
                    t_xwidth=gm["xwidth"],
                    t_xiphys=gm["xi_phys"],
                    t_rem_ok=gm["rem_ok"] & f["obj_ok"],
                    t_logrho_base=gm["logrho_base"],
                    t_xlogjac=f["xlogjac"],
                    t_xsleft=f["xsleft"],
                    t_xsright=f["xsright"],
                    t_xswidth=f["xshi"],
                )
            return out

        def _gate_fields_128(rc, eb_t, gb, gkind, gj, gKC, gR, gns, Mb, budget, wl):
            """Verbatim bld59m.gate_fields on two-word 128-bit slot masks."""
            p, m, n = rc["p"], rc["m"], rc["n"]
            dev = gb.device
            ar = torch.arange(Mb, device=dev)[None]
            nb = n[gb]
            main = gkind == 0
            eb2 = mask128_w2(eb_t, batch_ndim=1)
            gKC2 = mask128_w2(gKC, batch_ndim=1)
            gR2 = mask128_w2(gR, batch_ndim=1)
            C = torch.where(main[:, None], torch.zeros_like(gKC2), gKC2)
            firstC = torch.where(GO.bits_to_mask(C, Mb), ar, Mb).amin(1)
            win0 = torch.where(main, gj, firstC)
            offs = win0[:, None] + torch.arange(CM.LWIN, device=dev)[None]
            inb = (offs <= (nb - 2)[:, None]) & (offs < Mb)
            oc = offs.clamp_max(Mb - 1)
            bit = lambda X: mask128_test(X[:, None, :], oc) & inb  # noqa: E731
            elig = bit(eb2[gb])
            K = torch.where(main[:, None], gKC2, torch.zeros_like(gKC2))
            inC = bit(C)
            inR = bit(gR2)
            emitted = inC & (oc < gj[:, None])
            wflags = torch.stack(
                (
                    inb,
                    torch.where(main[:, None], elig, inC),
                    torch.where(main[:, None], bit(K), inR),
                    torch.where(main[:, None], (oc == gj[:, None]) & inb, emitted),
                ),
                -1,
            ).double()
            suf = mask128_range(gj, (nb - 1).clamp_min(0), dev)
            sysb = torch.where(main[:, None], suf & ~K, gR2)
            Ps = GO.sum_p(p, gb, sysb, Mb) + main.to(p.dtype)[:, None] * rc["pdep"][gb]
            Ms = bld59.mass_of(Ps)
            ms = GO.sum_m(m, gb, sysb, Mb) + main.to(p.dtype) * rc["mdep"][gb]
            MC = torch.where(main, torch.zeros_like(Ms), bld59.mass_of(GO.sum_p(p, gb, C, Mb)))
            feat = torch.stack(
                (
                    torch.log(Ms.clamp_min(1e-9)) / 5,
                    torch.log((Ms - ms).clamp_min(1e-9)) / 5,
                    torch.where(main, budget[gb, gj], torch.log(MC.clamp_min(1e-9)) / 5),
                    gns.double() / 3,
                    GO.popcount(sysb, Mb).double() / 10,
                    main.double(),
                ),
                -1,
            )
            return torch.cat((feat, wl[gb, gj].double()), -1), win0, wflags

        def _pattern_fields_128(rc, gb, gkind, gj, win0, ptg, ptbits, Mb):
            """Verbatim bld59m.pattern_fields on two-word 128-bit slot masks."""
            m = rc["m"]
            dev = ptg.device
            ptb = mask128_w2(ptbits, batch_ndim=1)
            offs = win0[ptg][:, None] + torch.arange(CM.LWIN, device=dev)[None]
            oc = offs.clamp_max(Mb - 1)
            inc = mask128_test(ptb[:, None, :], oc) & (offs < Mb)
            size = GO.popcount(ptb, Mb)
            sm = GO.sum_m(m, gb[ptg], ptb, Mb)
            f = torch.stack(
                (
                    size.double() / 6,
                    sm,
                    (gkind[ptg] == 1).double(),
                    torch.zeros_like(sm),
                    torch.zeros_like(sm),
                    torch.zeros_like(sm),
                ),
                -1,
            )
            return torch.cat((f, inc.double()), -1)

        bld59._elig_bits = _elig_bits_128
        bld59._m128 = _m128_fn
        bld59.term_fields = active_term_fields
        bld59.term_geometry = _term_geometry_128
        bld59.gate_fields = _gate_fields_128
        bld59.pattern_fields = _pattern_fields_128
        bld59.MASK128 = True

    # 6. bld61
    bld61 = _try_import("bld61")
    if bld61 is not None and bld59 is not None:
        for attr in (
            "mask_ints",
            "has_groups",
            "empty_gates_t",
            "side_groups",
            "programs",
            "gate_cols",
            "assemble",
            "_gate_geometry",
            "remx_fields",
            "_remx_geometry",
            "_step_geometry",
            "term_fields",
            "MASK128",
        ):
            _save_attr(bld61, attr)

        # Preserve outer groupgeom91.remx_geometry wrapper if already installed on bld61!
        cur_remx = bld61._remx_geometry
        gg91_remx_scales = None
        if gg91 is not None and isinstance(cur_remx, functools.partial) and cur_remx.func is gg91.remx_geometry:
            gg91_remx_scales = cur_remx.args[1] if len(cur_remx.args) > 1 else cur_remx.keywords.get("scales")

        def _mask_ints(t: torch.Tensor) -> np.ndarray:
            arr = t.detach().cpu().numpy()
            if arr.ndim >= 2 and arr.shape[-1] == 2:
                u = np.ascontiguousarray(arr, dtype=np.int64).view(np.uint64)
                flat = u.reshape(-1, 2)
                out = np.empty(len(flat), dtype=object)
                for i, (lo, hi) in enumerate(flat.tolist()):
                    out[i] = int(lo) | (int(hi) << 64)
                return out.reshape(arr.shape[:-1])
            flat = arr.reshape(-1)
            out = np.empty(len(flat), dtype=object)
            for i, x in enumerate(flat.tolist()):
                out[i] = int(x)
            return out.reshape(arr.shape)

        def _has_groups(gt: torch.Tensor) -> torch.Tensor:
            if gt.ndim == 3 and gt.shape[-1] == 2:
                return mask128_any(gt).any(1)
            return (gt != 0).any(1)

        def _side_groups_128(path, nrows=None):
            z = np.load(path)
            R = int(len(z["row_ptr"]) - 1)
            if nrows is not None:
                assert R == nrows, (path, R, nrows)
            tops = np.zeros((R, bld61.NT_ROW, 2), np.int64)
            subs = np.zeros((R, bld61.NT_ROW, bld61.NSUB, 2), np.int64)
            g_row = z["g_row"].astype(np.int64)
            par = z["g_parent"].astype(np.int64)
            gid = z["g_gid"].astype(np.int64)
            lo = z["g_mask"].astype(np.uint64).astype(np.int64)
            hi = z["g_mask_hi"].astype(np.uint64).astype(np.int64) if "g_mask_hi" in z.files else np.zeros_like(lo)
            msk = np.stack((lo, hi), -1)
            fst = z["g_first"].astype(np.int64)
            ov = dict(tops=0, subs=0)
            ti = np.nonzero(par < 0)[0]
            if len(ti):
                o = np.lexsort((fst[ti], g_row[ti]))
                ti = ti[o]
                rt = g_row[ti]
                start = np.r_[0, np.nonzero(np.diff(rt))[0] + 1]
                rank = np.arange(len(ti)) - np.repeat(start, np.diff(np.r_[start, len(ti)]))
                keep = rank < bld61.NT_ROW
                ov["tops"] = int((~keep).sum())
                tops[rt[keep], rank[keep]] = msk[ti[keep]]
                key_t = rt * 256 + gid[ti]
                ks = np.argsort(key_t)
                key_sorted = key_t[ks]
                rank_sorted = rank[ks]
                ii = np.nonzero(par >= 0)[0]
                if len(ii):
                    o = np.lexsort((fst[ii], par[ii], g_row[ii]))
                    ii = ii[o]
                    kp = g_row[ii] * 256 + par[ii]
                    pos = np.searchsorted(key_sorted, kp)
                    assert (key_sorted[pos] == kp).all()
                    prank = rank_sorted[pos]
                    grp = g_row[ii] * 256 + par[ii]
                    st2 = np.r_[0, np.nonzero(np.diff(grp))[0] + 1]
                    irank = np.arange(len(ii)) - np.repeat(st2, np.diff(np.r_[st2, len(ii)]))
                    keep = (irank < bld61.NSUB) & (prank < bld61.NT_ROW)
                    ov["subs"] = int((~keep).sum())
                    subs[g_row[ii][keep], prank[keep], irank[keep]] = msk[ii][keep]
            return tops, subs, ov

        def _empty_gates_t_128(sp, eb, n, Mb):
            dev = sp.device
            eb2 = mask128_w2(eb, batch_ndim=1)
            ar = torch.arange(Mb, device=dev)[None]
            elig = mask128_test(eb2[:, None, :], ar) & (ar < (n - 1)[:, None])
            bb, jj = elig.nonzero(as_tuple=True)
            if not len(bb):
                return bb, jj
            inw = (ar > jj[:, None]) & (ar < (jj + bld61.CM.LWIN)[:, None]) & (ar < (n[bb] - 1)[:, None])
            ok = inw & mask128_test(eb2[bb][:, None, :], ar)
            return bb[ok.any(1)], jj[ok.any(1)]

        def _gate_cols_128(Gt, eg_b, eg_j, dev):
            GA = torch.tensor([(g[0], g[1], g[2], g[5]) for g in Gt], dtype=torch.int64, device=dev).reshape(-1, 4)
            z_ = torch.zeros_like(eg_b)
            GE = torch.stack((eg_b, z_, eg_j, z_), 1)
            GA_all = torch.cat((GA, GE), 0)
            zm = mask128_zeros((len(eg_b),), dev)
            gKC = torch.cat((mask128_from_ints([g[3] for g in Gt], dev), zm), 0)
            gR = torch.cat((mask128_from_ints([g[4] for g in Gt], dev), zm), 0)
            return GA_all[:, 0], GA_all[:, 1], GA_all[:, 2], gKC, gR, GA_all[:, 3]

        def _gate_geometry_128(bt, Mb, geo, G_, Pt, eb_t, dev):
            gb, gkind, gj, gKC, gR, gns = G_
            if not len(gb):
                z = torch.zeros(0, dtype=torch.int64, device=dev)
                return dict(g_b=z, g_n=0, pt_n=0, pt_g=z)
            import en50

            rc = bld59.row_consts(bt, Mb, geo)
            budget = en50.b_scalar(en50.tf_budget(geo)[:, :Mb].double())
            feat, win0, wflags = bld59.gate_fields(rc, eb_t, gb, gkind, gj, gKC, gR, gns, Mb, budget, geo["wl50"][:, :Mb])
            ptg = torch.tensor([x[0] for x in Pt], dtype=torch.int64, device=dev)
            ptbits = mask128_from_ints([x[1] for x in Pt], dev)
            pf = (
                bld59.pattern_fields(rc, gb, gkind, gj, win0, ptg, ptbits, Mb)
                if len(Pt)
                else torch.zeros(0, bld59.N_PF + bld61.CM.LWIN, dtype=torch.float64, device=dev)
            )
            return dict(
                g_b=gb,
                g_kind=gkind,
                g_j=gj,
                g_KC=gKC,
                g_R=gR,
                g_feat=feat,
                g_win0=win0,
                g_wflags=wflags,
                g_n=len(gb),
                pt_g=ptg,
                pt_bits=ptbits,
                pt_feat=pf,
                pt_n=len(Pt),
                eb_t=eb_t,
            )

        def _remx_geometry_128_base(bt, Mb, geo, T, c61, dev):
            if not T:
                return dict(t_remx=torch.zeros(0, dtype=torch.bool, device=dev))
            remx = torch.tensor([t[10] if len(t) > 10 else 0 for t in T], dtype=torch.bool, device=dev)
            if not bool(remx.any()):
                return dict(t_remx=remx)
            rc = bld59.row_consts(bt, Mb, geo)
            tb = c61["t_b"]
            restb = mask128_from_ints([t[6] for t in T], dev)
            Sb = mask128_from_ints([t[9] for t in T], dev)
            M = c61["t_kap"] + c61["t_Mo"] + c61["t_lo"]
            MS = torch.where(
                mask128_any(Sb),
                bld59.mass_of(bld59.GO.sum_p(rc["p"], tb, Sb, Mb)),
                torch.zeros_like(M),
            )
            xshi, gbits, xfeat, role = _remx_fields_128(
                rc["m"], tb, M, c61["t_kap"], restb, MS, bld59.GO.popcount(Sb, Mb), Mb
            )
            return dict(
                t_remx=remx,
                t_xs2=c61["t_xi"],
                t_xshi2=xshi,
                t_xbits2=restb,
                t_gbits2=gbits,
                t_xfeat2=xfeat,
                t_rolex2=role,
            )

        bld61.mask_ints = _mask_ints
        bld61.has_groups = _has_groups
        bld61.side_groups = _side_groups_128
        bld61.empty_gates_t = _empty_gates_t_128
        bld61.gate_cols = _gate_cols_128
        bld61._gate_geometry = _gate_geometry_128
        bld61.remx_fields = _remx_fields_128
        bld61._remx_geometry = (
            functools.partial(gg91.remx_geometry, _remx_geometry_128_base, gg91_remx_scales)
            if (gg91 is not None and gg91_remx_scales is not None)
            else _remx_geometry_128_base
        )
        bld61.term_fields = bld59.term_fields
        bld61.MASK128 = True

    # 7. bld62
    bld62 = _try_import("bld62")
    if bld62 is not None and bld61 is not None and bld59 is not None:
        for attr in ("class_adm_t", "need_options_t", "empty_gates_t", "programs", "assemble", "_step_geometry", "MASK128"):
            _save_attr(bld62, attr)
        CM61 = bld62.CM61
        CM62 = bld62.CM

        def _class_adm_t_128(sp, eb, K, j, n):
            dev = sp.device
            N, Mb = sp.shape
            V = bld62._t("top", dev)
            if N == 0:
                return torch.zeros(0, CM62.NCLS, dtype=torch.bool, device=dev)
            eb2 = mask128_w2(eb, batch_ndim=1)
            K2 = mask128_w2(K, batch_ndim=1)
            ar = torch.arange(Mb, device=dev)[None]
            inw = (ar > j[:, None]) & (ar < (j + CM61.LWIN)[:, None]) & (ar < (n - 1)[:, None])
            ok = inw & mask128_test(eb2[:, None, :], ar) & ~mask128_test(K2[:, None, :], ar)
            oh = torch.nn.functional.one_hot(sp.clamp(0, CM62.NSP - 1), CM62.NSP)
            cnt = (oh * ok[..., None]).sum(1)
            spj = sp.gather(1, j.clamp_max(Mb - 1)[:, None])[:, 0]
            cnt = cnt + torch.nn.functional.one_hot(spj, CM62.NSP)
            has_j = V[:, spj].T >= 1
            fit = (cnt[:, None, :] >= V[None]).all(2)
            eligj = mask128_test(eb2, j) & (j < n - 1) & ok.any(1)
            return has_j & fit & eligj[:, None]

        def _need_options_t_128(cand, need, last, sp):
            dev = sp.device
            N, M = sp.shape
            ar = torch.arange(M, device=dev)[None]
            cm = mask128_test(mask128_w2(cand, batch_ndim=1)[:, None, :], ar) & (ar > last[:, None])
            oh = torch.nn.functional.one_hot(sp.clamp(0, CM62.NSP - 1), CM62.NSP) * cm[..., None]
            suf = oh.flip(1).cumsum(1).flip(1) - oh
            nk = need.gather(1, sp.clamp(0, CM62.NSP - 1))
            need2 = need[:, None, :] - torch.nn.functional.one_hot(sp.clamp(0, CM62.NSP - 1), CM62.NSP)
            return cm & (nk > 0) & (suf >= need2).all(-1)

        def _empty_gates_t_62_128(sp, eb, n, Mb):
            dev = sp.device
            B = sp.shape[0]
            bb = torch.arange(B, device=dev).repeat_interleave(Mb)
            jj = torch.arange(Mb, device=dev).repeat(B)
            adm = _class_adm_t_128(sp[bb], eb[bb], mask128_zeros((len(bb),), dev), jj, n[bb])
            ex = adm.any(1)
            return bb[ex], jj[ex], adm[ex]

        def _programs_62_128(bt, Mb, geo, drop_all=False):
            """Verbatim bld62m.programs on 128-bit group masks."""
            dev = bt["p"].device
            p = bt["p"][:, :Mb].double().cpu().numpy()
            m = geo["cst"]["m"][:, :Mb].double().cpu().numpy()
            n = geo["n"].cpu().numpy()
            ls = geo["wl50_slot"].cpu().numpy()
            lok = geo["wl50_ok"].cpu().numpy()
            trow = set(geo["trow"].cpu().tolist())
            eb = bld59._elig_bits(n, ls, lok)
            sp = bld61.spc_table(dev)[bt["classes"][:, :Mb].long()].cpu().numpy()
            has = np.zeros(len(n), bool)
            if not drop_all and "g61_top" in bt:
                has = bld61.has_groups(bt["g61_top"]).cpu().numpy()
                tops = bld61.mask_ints(bt["g61_top"])
                subs = bld61.mask_ints(bt["g61_sub"])
            progs, why, nkeep, ngrp = {}, {}, 0, 0
            for b in np.nonzero(has)[0].tolist():
                nb = int(n[b])
                gs = []
                for k in range(bld61.NT_ROW):
                    C = int(tops[b, k])
                    if C:
                        gs.append((C, tuple(int(x) for x in subs[b, k] if int(x))))
                ngrp += len(gs)
                kept, w = CM62.validate_groups(gs, p[b, :nb], m[b, :nb], sp[b, :nb], nb, int(eb[b]))
                for r, c_w in w.items():
                    why[r] = why.get(r, 0) + c_w
                if not kept:
                    has[b] = False
                    continue
                nkeep += len(kept)
                progs[b] = CM62.path_program(p[b, :nb], m[b, :nb], sp[b, :nb], nb, int(eb[b]), b in trow, kept)
                progs[b][0].z62 = {int(C_): int(cls_) for C_, ss_, cls_ in kept}
            return progs, has, eb, sp, dict(n_grp=ngrp, n_keep=nkeep, why=why)

        def _step_geometry_62_128(bt, Mb, geo, St, Op, c62, dev):
            """Verbatim bld62m._step_geometry on two-word 128-bit st_P."""
            NS, NO = len(St), len(Op)
            if NS == 0:
                z = torch.zeros(0, dtype=torch.int64, device=dev)
                return dict(st_n=0, op_n=0, st_g=z, op_s=z)
            S_ = torch.tensor(
                [(x[0], x[1], x[2], x[3], x[5], x[6], x[7], x[8]) for x in St],
                dtype=torch.int64,
                device=dev,
            )
            st_g, st_kind, st_cls, st_tgt, st_last, st_nopt, st_left, st_ch = (S_[:, k] for k in range(8))
            st_P = mask128_from_ints([x[4] for x in St], dev)
            O_ = torch.tensor(Op, dtype=torch.int64, device=dev)
            op_s, op_slot = O_[:, 0], O_[:, 1]
            gb = c62["g_b"][st_g]
            win0 = c62["g_win0"][st_g]
            m = geo["cst"]["m"][:, :Mb].double()
            sumP = bld59.GO.sum_m(m, gb, st_P, Mb)
            sizeP = bld59.GO.popcount(st_P, Mb).double()
            L = float(CM61.LWIN)
            st_feat = torch.stack(
                (
                    sizeP / CM61.KMAX,
                    sumP,
                    st_kind.double(),
                    (st_last - win0).double() / L,
                    st_nopt.double() / L,
                    st_left.double() / CM61.KMAX,
                ),
                -1,
            )
            ob = gb[op_s]
            mk = m[ob, op_slot.clamp(0, Mb - 1)]
            op_feat = torch.stack(
                (
                    torch.zeros_like(mk),
                    (op_slot - win0[op_s]).double() / L,
                    (op_slot - st_last[op_s]).double() / L,
                    mk,
                ),
                -1,
            )
            return dict(
                st_n=NS,
                op_n=NO,
                st_g=st_g,
                st_kind=st_kind,
                st_cls=st_cls,
                st_tgt=st_tgt,
                st_P=st_P,
                st_last=st_last,
                st_ch=st_ch,
                st_feat=st_feat,
                op_s=op_s,
                op_slot=op_slot,
                op_feat=op_feat,
                op_b=ob,
            )

        def _assemble_62_128(bt, Mb, geo, progs, has, eb, sp_np, info, struct_only=None):
            """Verbatim bld62m.assemble on two-word 128-bit slot masks."""
            struct_only = bld62.STRUCT_ONLY if struct_only is None else struct_only
            dev = bt["p"].device
            B = len(has)
            BM = B * Mb
            T, Gt, Dt, Id, Io, St, Op = [], [], [], [], [], [], []
            t_off, d_off, i_off, s_off = {}, {}, {}, {}
            prow, pref_kind, pref_val = [], [], []
            for b in sorted(progs):
                pr, refs = progs[b]
                t_off[b], d_off[b], i_off[b], s_off[b] = len(T), len(Dt), len(Id), len(St)
                g0 = len(Gt)
                for s_item in pr.terms:
                    T.append((b,) + s_item)
                for g_item in pr.gates:
                    Gt.append((b, g_item[0], g_item[1], g_item[2], g_item[3], g_item[4]))
                for gi, ch in pr.decs:
                    Dt.append((g0 + gi, ch))
                for gi, opts, ch, cls in pr.idecs:
                    di = len(Id)
                    r0 = len(Io)
                    for code in opts:
                        Io.append((di, code))
                    Id.append((g0 + gi, cls, r0 + ch))
                for gi, kind_, cls, tgt, P, last, opts, ch, left in pr.steps:
                    si = len(St)
                    r0 = len(Op)
                    for k_opt in opts:
                        Op.append((si, k_opt))
                    St.append((g0 + gi, kind_, cls, tgt, P, last, len(opts), left, r0 + ch))
                for kind_r, v_r in refs:
                    prow.append(b)
                    k_ = {"lp": 1, "lpt": 2, "t": 3, "d": 4, "i": 5, "s": 6}[kind_r]
                    pref_kind.append(k_)
                    pref_val.append(b * Mb + v_r if k_ <= 2 else {3: t_off, 4: d_off, 5: i_off, 6: s_off}[k_][b] + v_r)
            n = geo["n"]
            sp_t = torch.tensor(sp_np, dtype=torch.int64, device=dev)
            eb_t = mask128_from_ints([int(x) for x in eb], dev)
            has_t = torch.tensor(has, dtype=torch.bool, device=dev)
            eg_b, eg_j, eg_adm = _empty_gates_t_62_128(sp_t, eb_t, n, Mb)
            keep = ~has_t[eg_b]
            eg_b, eg_j, eg_adm = eg_b[keep], eg_j[keep], eg_adm[keep]
            NG0, ND0 = len(Gt), len(Dt)
            NE = len(eg_b)
            NT_, NG, ND, NI, NS = len(T), NG0 + NE, ND0 + NE, len(Id), len(St)
            o_t = 1 + 2 * BM
            o_d = o_t + NT_
            o_i = o_d + ND
            o_s = o_i + NI
            kind_a = np.asarray(pref_kind, np.int64)
            val_a = np.asarray(pref_val, np.int64)
            base_a = np.select(
                [kind_a == 1, kind_a == 2, kind_a == 3, kind_a == 4, kind_a == 5],
                [1, 1 + BM, o_t, o_d, o_i],
                o_s,
            )
            path_row = torch.tensor(np.asarray(prow, np.int64), dtype=torch.int64, device=dev)
            path_ref = torch.tensor(base_a + val_a, dtype=torch.int64, device=dev)
            sk = kind_a >= 4
            s_row = torch.tensor(np.asarray(prow, np.int64)[sk], dtype=torch.int64, device=dev)
            s_ref = torch.tensor((base_a + val_a)[sk] - o_d, dtype=torch.int64, device=dev)
            path_row = torch.cat((path_row, eg_b))
            path_ref = torch.cat((path_ref, o_d + ND0 + torch.arange(NE, device=dev)))
            s_row = torch.cat((s_row, eg_b))
            s_ref = torch.cat((s_ref, ND0 + torch.arange(NE, device=dev)))
            c62: dict[str, Any] = dict(
                B=B,
                Mb=Mb,
                NT=NT_,
                NG=NG,
                ND=ND,
                NI=NI,
                NS=NS,
                path_row=path_row,
                path_ref=path_ref,
                s_row=s_row,
                s_ref=s_ref,
                has_grp=has_t,
                n_grp=info["n_grp"],
                n_keep=info["n_keep"],
                drop_why=info["why"],
                struct_only=bool(struct_only),
            )
            if not struct_only:
                c62.update(bld59.term_geometry(bt, Mb, geo, T, dev))
                ch62 = _try_import("ch62")
                if ch62 is not None and ch62.enabled():
                    raise NotImplementedError("slot_cap=120 (mask128): ch62 (SC_CH62=1) is 64-bit only")
                pret62 = _try_import("pret62")
                if pret62 is not None and pret62.xscls_enabled():
                    c62.update(bld62.xcls_fields(T, progs, sp_np, dev))
            c62.update(bld61._gate_geometry(bt, Mb, geo, bld61.gate_cols(Gt, eg_b, eg_j, dev), [], eb_t, dev))
            if not struct_only:
                c62.update(bld61._remx_geometry(bt, Mb, geo, T, c62, dev))
            d_g = torch.tensor([d[0] for d in Dt], dtype=torch.int64, device=dev)
            d_cls = torch.tensor([d[1] for d in Dt], dtype=torch.int64, device=dev)
            c62["d_g"] = torch.cat((d_g, NG0 + torch.arange(NE, device=dev)))
            c62["d_cls"] = torch.cat((d_cls, torch.full((NE,), -1, dtype=torch.int64, device=dev)))
            if ND0:
                gb_, gj_, gK_ = c62["g_b"][d_g], c62["g_j"][d_g], c62["g_KC"][d_g]
                assert bool((c62["g_kind"][d_g] == 0).all())
                adm0 = _class_adm_t_128(sp_t[gb_], eb_t[gb_], gK_, gj_, n[gb_])
                dc = d_cls.clamp_min(0)
                assert bool(
                    torch.where(d_cls >= 0, adm0.gather(1, dc[:, None])[:, 0], torch.ones_like(d_cls, dtype=torch.bool)).all()
                )
                assert bool(adm0.any(1).all())
            else:
                adm0 = torch.zeros(0, CM62.NCLS, dtype=torch.bool, device=dev)
            c62["d_adm"] = torch.cat((adm0, eg_adm), 0)
            if NI:
                c62["id_g"] = torch.tensor([x[0] for x in Id], dtype=torch.int64, device=dev)
                c62["id_cls"] = torch.tensor([x[1] for x in Id], dtype=torch.int64, device=dev)
                c62["id_ch"] = torch.tensor([x[2] for x in Id], dtype=torch.int64, device=dev)
                IO_t = torch.tensor(Io, dtype=torch.int64, device=dev)
                c62["io_s"], c62["io_code"] = IO_t[:, 0], IO_t[:, 1]
            c62.update(_step_geometry_62_128(bt, Mb, geo, St, Op, c62, dev))
            return c62

        bld62.class_adm_t = _class_adm_t_128
        bld62.need_options_t = _need_options_t_128
        bld62.empty_gates_t = _empty_gates_t_62_128
        bld62.programs = _programs_62_128
        bld62.assemble = _assemble_62_128
        bld62._step_geometry = _step_geometry_62_128
        bld62.MASK128 = True

    # 8. bld63
    bld63 = _try_import("bld63")
    if bld63 is not None and bld61 is not None and bld59 is not None:
        for attr in ("row_perms", "c63_geometry", "MASK128"):
            _save_attr(bld63, attr)
        OB = bld63.OB
        CM62_63 = bld63.CM

        def _row_perms_128(rows):
            CM62_63.ensure()
            sm = rows["slot_mask"]
            N, M = sm.shape
            perm = torch.arange(M).repeat(N, 1)
            tops_i = np.zeros((N, bld61.NT_ROW), dtype=object)
            subs_i = np.zeros((N, bld61.NT_ROW, bld61.NSUB), dtype=object)
            tops_i[...] = 0
            subs_i[...] = 0
            st = dict(rows=N, rows_grp=0, groups=0, kept=0, changed=0)

            def _out():
                return (
                    perm,
                    mask128_from_ints(tops_i.reshape(-1).tolist()).reshape(N, bld61.NT_ROW, 2),
                    mask128_from_ints(subs_i.reshape(-1).tolist()).reshape(N, bld61.NT_ROW, bld61.NSUB, 2),
                    st,
                )

            if "g61_top" not in rows:
                return _out()
            gt = rows["g61_top"].cpu()
            has = bld61.has_groups(gt)
            idx = has.nonzero().flatten().tolist()
            if not idx:
                return _out()
            sel = torch.tensor(idx)
            p = rows["p"][sel.to(rows["p"].device)].double().cpu().numpy()
            sp = bld63._spc(rows["classes"][sel.to(rows["classes"].device)]).cpu().numpy()
            n = sm[sel.to(sm.device)].sum(1).cpu().numpy().astype(np.int64)
            ls = rows["lep_slot"][sel.to(rows["lep_slot"].device)].cpu().numpy()
            lok = rows["lep_ok"][sel.to(rows["lep_ok"].device)].cpu().numpy()
            eb = bld59._elig_bits(n, ls, lok)
            gt_i = bld61.mask_ints(gt[sel])
            gs_i = bld61.mask_ints(rows["g61_sub"].cpu()[sel])
            for i, b in enumerate(idx):
                nb = int(n[i])
                gs = [
                    (int(gt_i[i, k]), tuple(int(x) for x in gs_i[i, k] if int(x)))
                    for k in range(gt_i.shape[1])
                    if int(gt_i[i, k])
                ]
                res = OB.row_objects(p[i, :nb], OB.minv(p[i, :nb]), sp[i, :nb], nb, int(eb[i]), gs)
                st["rows_grp"] += 1
                st["groups"] += len(gs)
                st["kept"] += len(res["kept"])
                if res["perm"] != list(range(nb)):
                    st["changed"] += 1
                    perm[b, :nb] = torch.tensor(res["perm"])
                for k, (C, ss, _) in enumerate(res["kept"][: bld61.NT_ROW]):
                    tops_i[b, k] = int(C)
                    for t_, D in enumerate(ss[: bld61.NSUB]):
                        subs_i[b, k, t_] = int(D)
            return _out()

        def _c63_geometry_128(bt, Mb, geo):
            """Verbatim bld63m.c63_geometry on two-word 128-bit group masks."""
            CM62_63.ensure()
            dev = bt["p"].device
            sm = bt["slot_mask"][:, :Mb].bool()
            B = sm.shape[0]
            n = sm.sum(1)
            ar = torch.arange(Mb, device=dev)[None]
            ind = sm & (ar < (n - 1)[:, None])
            sp = bld63._spc(bt["classes"][:, :Mb]).clamp(0, CM62_63.NSP - 1)
            oh = torch.nn.functional.one_hot(sp, CM62_63.NSP) * ind[..., None]
            cnt = oh.flip(1).cumsum(1).flip(1)
            step = ind.clone()
            ncat = int(bld61.spc_table(dev).shape[0])
            tgt = bt["classes"][:, :Mb].long().clamp_min(0)
            ln = torch.ones(B, Mb, dtype=torch.int64, device=dev)
            has = torch.zeros(B, dtype=torch.bool, device=dev)
            if "g61_top" in bt:
                tops = bld61.mask_ints(bt["g61_top"])
                subs = bld61.mask_ints(bt["g61_sub"])
                spn = sp.cpu().numpy()
                rows_g = np.nonzero(bld61.has_groups(bt["g61_top"]).cpu().numpy())[0].tolist()
                if rows_g:
                    st_np = step.cpu().numpy()
                    tg_np = tgt.cpu().numpy()
                    ln_np = ln.cpu().numpy()
                    for b in rows_g:
                        for k in range(tops.shape[1]):
                            C = int(tops[b, k])
                            if not C:
                                continue
                            mem = [i for i in range(Mb) if (C >> i) & 1]
                            assert mem == list(range(mem[0], mem[-1] + 1)), ("group not contiguous", b, C)
                            assert (C >> Mb) == 0, ("group member beyond the batch slots", b, C, Mb)
                            ss = tuple(int(x) for x in subs[b, k] if int(x))
                            cls = CM62_63.class_of(C, ss, spn[b])
                            assert cls >= 0, ("kept group without a class", b, C)
                            st_np[b, mem[1:]] = False
                            tg_np[b, mem[0]] = ncat + cls
                            ln_np[b, mem[0]] = len(mem)
                    step = torch.from_numpy(st_np).to(dev)
                    tgt = torch.from_numpy(tg_np).to(dev)
                    ln = torch.from_numpy(ln_np).to(dev)
                    hb = torch.zeros(B, dtype=torch.bool)
                    hb[rows_g] = True
                    has = hb.to(dev)
            ob, oj = step.nonzero(as_tuple=True)
            return dict(
                o_n=int(len(ob)),
                o_b=ob,
                o_j=oj,
                o_tgt=tgt[ob, oj],
                o_len=ln[ob, oj],
                o_cnt=cnt[ob, oj],
                has_grp=has,
                ncat=ncat,
            )

        bld63.row_perms = _row_perms_128
        bld63.c63_geometry = _c63_geometry_128
        bld63.MASK128 = True


def install_k_data_slot_cap(slot_cap: int) -> int:
    """Install the exact K-data builder mask contract for ``slot_cap in (33, 64, 120)``.

    Idempotent and switchable in-process across all three capacities (restoring originals for 33).
    """
    global _K_DATA_ACTIVE_CAP
    cap = validate_slot_cap(slot_cap)
    _restore_k_data_originals()
    if cap == 64:
        _patch_k_data_cap64()
    elif cap == 120:
        _patch_k_data_cap120()
    _K_DATA_ACTIVE_CAP = cap
    return cap


def _unused_128(name: str):
    def _fn(self, *a, **kw):
        raise NotImplementedError(
            f"K128V2 (slot_cap=120): {name} belongs to an unforced pret59/pret61/pret62 sampler hook "
            "and has no 128-slot port; use object-order O65B (_c59_hook / forced hook)."
        )

    _fn.__name__ = name
    return _fn


def _remx_fields_128(m, tb, M, kap, restb, MS, sizeS, Mb):
    """Exact two-word 128-bit ``bld61.remx_fields`` (used by G3 ``K128V2._c59_draw_split``)."""
    import cmp61 as CM61
    import geo59 as GO

    rb2 = mask128_w2(restb, batch_ndim=1)
    xshi = torch.minimum(torch.full_like(kap, CM61.DELTA), kap.clamp_min(0))
    f_, l_, gbits = mask128_span_gaps(rb2, Mb)
    nrest = mask128_popcount(rb2, Mb)
    sx = mask128_sum_m(m, tb, rb2, Mb)
    xfeat = GO.xfeats(
        nrest,
        sx,
        xshi,
        M,
        torch.ones_like(nrest, dtype=torch.bool),
        l_ - f_ + 1,
        mask128_popcount(gbits, Mb),
    )
    one = torch.ones_like(nrest, dtype=torch.bool)
    role = GO.role_feats(torch.full_like(nrest, 4), M, MS, kap, nrest, sizeS, ~one, one)
    return xshi, gbits, xfeat, role


# --- K model mixins: K64SafeMask (native 64-bit, UB-free at slot 62 / n=64) & K128V2 (128-bit)
class K64SafeMask:
    """Lightweight mixin fixing signed 1<<63 shift UB for ``slot_cap = 64`` while keeping native 64-bit masks."""

    k64 = True

    def _c59_init(self, B, M, dev, chart, mask, n, m, var_dep, gen_ch, sig, adep):
        import en50

        super()._c59_init(B, M, dev, chart, mask, n, m, var_dep, gen_ch, sig, adep)
        st = self._c59
        if st is not None and M >= 64:
            lsl, lok = en50.lepton_slot(chart["classes"], mask)
            ar = torch.arange(M, device=dev)[None]
            elig = (ar < (n - 1)[:, None]) & ~((ar == lsl[:, None]) & lok[:, None])
            eb = (elig.to(torch.int64) * bit64(ar, dev)).sum(1)
            st["eb"] = eb
            st["ebl"] = eb.tolist()

    def _c59_open_top(self, orow, Csel, j, g, sig, K, n, md, mdep, adep, var_dep, P_main, kmag, W, M):
        """UB-free port of ``pret59._c59_open_top`` avoiding ``1 << 63`` when ``n == 64``."""
        from pret59 import GO

        st = self._c59
        dev = orow.device
        Pm = P_main()[orow]
        suf = range_mask64(j + 1, (n[orow] - 1).clamp_min(0), dev)
        rest = suf & ~K[orow] & ~Csel
        nrest = GO.popcount(rest, M)
        srest = GO.sum_m(md, orow, rest, M)
        lo, A = srest + mdep[orow], srest + adep[orow]
        rk = torch.where(
            nrest == 0,
            torch.where(
                var_dep[orow],
                torch.full_like(nrest, GO.REST_VARDEP),
                torch.full_like(nrest, GO.REST_FIXED),
            ),
            torch.full_like(nrest, GO.REST_FREE),
        )
        sx = GO.sum_m(md, orow, Csel, M)
        po, rec, ok, MX = self._c59_draw_obj(
            orow,
            g[orow],
            sig,
            Pm,
            sx,
            lo,
            A,
            rk,
            mdep[orow],
            kmag[orow],
            W[orow],
            j,
            Csel,
            1,
            torch.zeros_like(sx),
            nrest,
            GO.popcount(Csel, M),
            torch.ones_like(nrest, dtype=torch.bool),
            False,
        )
        s_new = self._c59_free(orow)
        st["act"][orow, s_new] = True
        st["bits"][orow, s_new] = Csel
        st["R"][orow, s_new] = Csel
        st["depth"][orow, s_new] = 1
        st["top"][orow, s_new] = s_new
        st["ns"][orow, s_new] = 0
        st["P"][orow, s_new] = torch.where(ok[:, None], po, torch.full_like(po, math.nan))
        st["Mc"][orow, s_new] = MX
        st["code"][orow, j] |= 1
        st["topbits"][orow, j] = Csel

    def _group_rest91(self, rows, j, xbits, dep, m_dep):
        import geo59 as GO
        import groupgeom91

        st = self._c59
        dev = rows.device
        claimed = torch.where(st["act"][rows], st["R"][rows], 0).sum(1)
        used = xbits | bit64(j, dev)
        suffix = range_mask64(j + 1, (st["n"][rows] - 1).clamp_min(0), dev)
        same_owner = st["act"][rows] & ((st["R"][rows] & used[:, None]) == used[:, None])
        group = torch.where(same_owner, st["R"][rows], 0).sum(1)
        rest = torch.where(dep, suffix & ~claimed, group) & ~used
        km, k0 = groupgeom91.bit_counts(st["md"], rows, rest, st["M"], GO)
        km = km + (dep & (m_dep > 0))
        k0 = k0 + (dep & (m_dep == 0))
        vd = dep & st["var_dep91"][rows]
        return km, k0, vd


class K128V2:
    """Two-word 128-bit slot-mask mixin for BOTH K91 V2 (``Sampler91``) and G3 ``pret63.PRET``.

    Exact port of Test 85's ``k128.K128`` extended cleanly to preserve K91 V2's ``Sampler91``
    fiber-aware ``_group_rest91``, ``_c59_draw_obj``, ``_c59_draw_split``, and ``_c59_init``
    state keys (``n``, ``var_dep91``).
    """

    k128 = True

    def _is_k91_v2(self) -> bool:
        return hasattr(self, "_radial_draw91") and hasattr(self, "chart91_scales")

    # ------------------------------------------------------------------------------------------- forward (pret59 / pret61)
    def _sigmean(self, sig, b, bitsN, M):
        mk = mask128_bits_to_mask(mask128_w2(bitsN, batch_ndim=1), M).to(sig.dtype)
        return torch.einsum("nm,nmw->nw", mk, sig[b, :M]) / mk.sum(1, keepdim=True).clamp_min(1)

    def _rem_logit(self, h, sig, b, rbits, flag, ns_after, Mb):
        import cmp61 as CM61

        rb2 = mask128_w2(rbits, batch_ndim=1)
        gs = self.gsig59(sig.detach())
        sm = self._sigmean(gs, b, rb2, Mb)
        f = torch.stack(
            (
                mask128_popcount(rb2, Mb).double() / CM61.KMAX,
                self._rsum_m(b, rb2, Mb),
                flag.double(),
                ns_after.double() / 3,
            ),
            -1,
        )
        return self.grem61(torch.cat((h, f.to(self.dt), sm), -1))[:, 0].double()

    def _rsum_m(self, b, rbits, Mb):
        md = self.__dict__.get("_md61")
        return (
            mask128_sum_m(md, b, mask128_w2(rbits, batch_ndim=1), Mb)
            if md is not None
            else torch.zeros(len(b), dtype=torch.float64, device=b.device)
        )

    # ------------------------------------------------------------------------------------------- sampler state
    def _c59_init(self, B, M, dev, chart, mask, n, m, var_dep, gen_ch, sig, adep):
        """Exact union of pret59 + pret61 + pret62 + Sampler91 state with two-word 128-bit masks."""
        import bld61 as BL61
        import cmp62 as CM62
        import en50
        import pret59 as P59

        assert not (getattr(self, "clusters", False) and M > 63), (
            "K128V2 (slot_cap=120): cluster channel uses int64 slot bits (M > 63)"
        )
        if not self.cmp_on:
            self._c59 = None
            return
        S = P59.NS_MAX
        lsl, lok = en50.lepton_slot(chart["classes"], mask)
        ar = torch.arange(M, device=dev)[None]
        elig = (ar < (n - 1)[:, None]) & ~((ar == lsl[:, None]) & lok[:, None])
        eb = mask128_pack(elig)
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(gen_ch.initial_seed()) * 7919 + 59)
        z64 = lambda: torch.zeros(B, S, dtype=torch.int64, device=dev)  # noqa: E731
        z2 = lambda *sh: mask128_zeros(sh, dev)  # noqa: E731
        self._c59 = dict(
            act=torch.zeros(B, S, dtype=torch.bool, device=dev),
            bits=z2(B, S),
            R=z2(B, S),
            depth=z64(),
            top=z64() - 1,
            ns=z64(),
            P=torch.zeros(B, S, 4, dtype=torch.float64, device=dev),
            Mc=torch.zeros(B, S, dtype=torch.float64, device=dev),
            eb=eb,
            ebl=mask128_to_ints(eb),
            gen=gen,
            sig=sig,
            adep=adep,
            mlist=m.double().cpu().tolist(),
            pj=torch.zeros(B, 4, dtype=torch.float64, device=dev),
            cmask=torch.zeros(B, dtype=torch.bool, device=dev),
            code=torch.zeros(B, M, dtype=torch.int64, device=dev),
            topbits=z2(B, M),
            subbits=z2(B, M),
        )
        # pret61
        if self._spc is None:
            self._spc = BL61.spc_table(dev)
        sp = self._spc.to(dev)[chart["classes"][:, :M].long()]
        st = self._c59
        st["sp"] = sp
        st["spl"] = sp.cpu().tolist()
        st["nl"] = n.cpu().tolist()
        st["rembits"] = z2(B, M)
        # pret62
        S_ = st["act"].shape[1]
        st["cls"] = torch.full((B, S_), -1, dtype=torch.int64, device=dev)
        st["pdir"] = torch.zeros(B, S_, CM62.NSP, dtype=torch.int64, device=dev)
        st["pinn"] = torch.zeros(B, S_, CM62.NIN, dtype=torch.int64, device=dev)
        st["clsj"] = torch.full((B, M), -1, dtype=torch.int64, device=dev)
        # K91 V2 Sampler91 additions (plus M / md pre-populated for direct unit-test calls)
        st["n"] = n
        st["var_dep91"] = var_dep
        st["M"] = M
        st["md"] = m.double()

    def _group_rest91(self, rows, j, xbits, dep, m_dep):
        """K91 V2 two-word 128-bit port of ``Sampler91._group_rest91``."""
        import geo59 as GO
        import groupgeom91

        st = self._c59
        dev = rows.device
        xb2 = mask128_w2(xbits, batch_ndim=1)
        R_rows = st["R"][rows]
        act_rows = st["act"][rows]
        claimed = mask128_or_reduce(torch.where(act_rows[..., None], R_rows, 0), dim=1)
        used = xb2 | mask128_bit(j, dev)
        suffix = mask128_range(j + 1, (st["n"][rows] - 1).clamp_min(0), dev)
        same_owner = act_rows & (((R_rows & used[:, None, :]) == used[:, None, :]).all(-1))
        group = mask128_or_reduce(torch.where(same_owner[..., None], R_rows, 0), dim=1)
        rest = torch.where(dep[:, None], suffix & ~claimed, group) & ~used
        km, k0 = groupgeom91.bit_counts(st["md"], rows, rest, st["M"], GO)
        km = km + (dep & (m_dep > 0))
        k0 = k0 + (dep & (m_dep == 0))
        vd = dep & st["var_dep91"][rows]
        return km, k0, vd

    # ------------------------------------------------------------------------------------------- sampler draws
    def _c59_draw_split(self, rows, g, sig, R4, m_o, lo, A, rest_kind, m_rest, kmag, W, role, *, fiber=None):
        """Dispatch to K91 V2 ``Sampler91._c59_draw_split`` or G3 ``k128._c59_draw_split``."""
        if self._is_k91_v2():
            return super()._c59_draw_split(
                rows, g, sig, R4, m_o, lo, A, rest_kind, m_rest, kmag, W, role, fiber=fiber
            )

        from pret59 import (
            GO,
            G,
            brc,
            flow30,
            mass_of,
            mol_sample,
            mol_split,
            ref_vec,
            vm_mix_sample,
        )

        dev, dd = R4.device, torch.float64
        N = len(rows)
        gen = self._c59["gen"]
        ok = torch.ones(N, dtype=torch.bool, device=dev)
        gt = self._grole(g, role)
        fg = torch.isfinite(gt).all(1)
        if not bool(fg.all()):
            gt = torch.where(fg[:, None], gt, torch.zeros_like(gt))
            ok &= fg
        wd = GO.window(R4, m_o, lo, A, rest_kind, kmag, W)
        kap = wd["kap"]
        span = (kap * (kap + 2 * lo)).clamp_min(0)
        w_ = brc.mass_window(kap.clamp_min(0), lo, A)
        zp = rest_kind != GO.REST_FIXED
        hp = rest_kind == GO.REST_VARDEP
        mp = zp & ~hp
        rxd = self.__dict__.get("_rx")
        rx = rxd["mask"][rows] & mp if rxd is not None else torch.zeros_like(mp)
        above = torch.zeros(N, dtype=dd, device=dev)
        up = torch.where(zp, torch.zeros_like(span), kap * (kap + 2 * m_rest))
        zc = torch.zeros(N, dtype=dd, device=dev)
        ih = hp.nonzero().flatten()
        if len(ih):
            xs_, _, _, okk = self.xi_head.sample_xi(
                gt[ih], lo[ih] - A[ih], lo[ih] + kap[ih].clamp_min(0) - A[ih], generator=gen
            )
            Mh = A[ih] + xs_
            ab = (Mh - lo[ih]) * (Mh + lo[ih])
            above[ih] = ab
            up[ih] = span[ih] - ab
            ok[ih] &= okk
            zz, _ = brc.above_up_to_coord(
                ab, span[ih] - ab, {k: v[ih] for k, v in w_.items()}, torch.ones_like(okk)
            )
            zc[ih] = zz
        im = (mp & ~rx).nonzero().flatten()
        if len(im):
            zsd = mol_sample(*mol_split(self.head_z(gt[im]), self.components), generator=gen).double()
            zraw = zsd * self.scale[0].double() + self.loc[0].double()
            ab, upm = brc.coord_to_above_up(zraw, {k: v[im] for k, v in w_.items()})
            above[im] = ab
            up[im] = upm
            zc[im] = zraw
            ok[im] &= w_["feasible"][im] & torch.isfinite(ab) & (ab > 0) & (upm > 0)
        ir = rx.nonzero().flatten()
        if len(ir):
            rr = rows[ir]
            Mr = mass_of(R4[ir])
            xshi, gbits, xfeat, rrole = _remx_fields_128(
                self._c59["md"], rr, Mr, kap[ir], rxd["bits"][rr], rxd["MS"][rr], rxd["sizeS"][rr], self._c59["M"]
            )
            gtr = self._grole(g[ir], rrole)
            hR = self._hX(
                gtr, sig, rr, torch.full_like(rr, self._c59["j"]), rxd["bits"][rr], gbits, xfeat, self._c59["M"]
            )
            fx = torch.isfinite(hR).all(1)
            hR = torch.where(fx[:, None], hR, torch.zeros_like(hR))
            xs, _, _, okx = self.xs_head.sample_xi(hR, torch.zeros_like(xshi), xshi, generator=gen)
            Mn = lo[ir] + xs.double()
            ab = (Mn - lo[ir]) * (Mn + lo[ir])
            upm = span[ir] - ab
            zz, _ = brc.above_up_to_coord(ab, upm, {k: v[ir] for k, v in w_.items()}, torch.ones_like(okx))
            above[ir] = ab
            up[ir] = upm
            zc[ir] = zz
            ok[ir] &= okx & fx & (xshi > 0) & torch.isfinite(ab) & (upm > 0)
        az, _ = self.absent()
        zsj = torch.where(zp, self.std_z(zc), torch.full_like(zc, az))
        Es, ps = brc.two_body(wd["M"], m_o, up.clamp_min(0))
        Y = (4 * wd["Ek"] * ps / G.LAM).clamp_min(G.TINY)
        lY = torch.log(Y)
        fc = torch.isfinite(zsj) & torch.isfinite(lY)
        if not bool(fc.all()):
            zsj = torch.where(fc, zsj, torch.zeros_like(zsj))
            lY = torch.where(fc, lY, torch.zeros_like(lY))
            ok &= fc
        csj = mol_sample(*mol_split(self.head_c(self.c_input(gt, zsj, lY)), self.components), generator=gen).double()
        ref, refw = ref_vec(wd["ref_phi"], wd["ref_rho"])
        pool = torch.zeros(N, 2, dtype=self.dt, device=dev)
        if self.phi_flow_on:
            raw_, alpha_ = self.flow_raw(gt, zsj, csj, ref, refw, pool)
            ph = flow30.sample(raw_, alpha_, self.flow_K, self.flow_L, gen)
        else:
            ph, _ = vm_mix_sample(*self.phi_params(gt, zsj, csj, ref, refw, pool), gen)
        cval = csj * self.scale[1].double() + self.loc[1].double()
        po, rec, Mn, ps2, u = GO.emit_object(wd, above, up, cval, ph, m_rest, from_c=True)
        ok = ok & (ps > 0) & torch.isfinite(po).all(1) & torch.isfinite(rec).all(1) & (kap > 0)
        gm = GO.split_geometry(R4, torch.nan_to_num(po), m_o, lo, A, rest_kind, m_rest, kmag, W)
        ok2 = ok & gm["ok"] & (gm["u"].abs() < self.U_GUARD)
        gs_ = self.__dict__.setdefault("_guard_stats", [0, 0, 0, 0])
        gs_[0] += int(len(ok))
        gs_[1] += int(ok.sum())
        gs_[2] += int((ok & ~gm["ok"]).sum())
        gs_[3] += int((ok & gm["ok"] & ~(gm["u"].abs() < self.U_GUARD)).sum())
        return po, rec, ok2

    def _c59_draw_obj(
        self, rows, g, sig, R4, sx, lo, A, rk, m_rest, kmag, W, j, xbits, code, MS_x, nrest, sizeS, restdep, is_sub
    ):
        """Dispatch to K91 V2 ``Sampler91._c59_draw_obj`` or G3 ``k128._c59_draw_obj``."""
        xb2 = mask128_w2(xbits, batch_ndim=1)
        if self._is_k91_v2():
            return super()._c59_draw_obj(
                rows, g, sig, R4, sx, lo, A, rk, m_rest, kmag, W, j, xb2, code, MS_x, nrest, sizeS, restdep, is_sub
            )

        import pret59 as P59
        from pret59 import GO, mass_of

        CM = P59.CM
        Mb = sig.shape[1]
        M = mass_of(R4)
        xshi = torch.minimum(torch.minimum(torch.full_like(sx, CM.DELTA), CM.MCAP - sx), M - lo - sx)
        f_, l_, gbits = mask128_span_gaps(xb2, Mb)
        xfeat = GO.xfeats(
            mask128_popcount(xb2, Mb),
            sx,
            xshi,
            M,
            torch.full_like(nrest, int(is_sub)),
            l_ - f_ + 1,
            mask128_popcount(gbits, Mb),
        )
        cd = torch.full_like(nrest, code)
        one = torch.ones_like(nrest, dtype=torch.bool)
        role_x = GO.role_feats(cd, M, MS_x, M - sx - lo, nrest, sizeS, restdep, one)
        jj = torch.full_like(rows, j)
        hX = self._hX(self._grole(g, role_x), sig, rows, jj, xb2, gbits, xfeat, Mb)
        fx = torch.isfinite(hX).all(1)
        if not bool(fx.all()):
            hX = torch.where(fx[:, None], hX, torch.zeros_like(hX))
        xs, _, _, okx = self.xs_head.sample_xi(hX, torch.zeros_like(xshi), xshi, generator=self._c59["gen"])
        okx = okx & fx
        m_o = sx + xs.double()
        MS = m_o if code == 1 else MS_x
        role = GO.role_feats(cd, M, MS, M - m_o - lo, nrest, sizeS, restdep, one)
        po, rec, ok = self._c59_draw_split(rows, g, sig, R4, m_o, lo, A, rk, m_rest, kmag, W, role)
        return po, rec, ok & okx & (xshi > 0), m_o

    def _c59_open_top(self, orow, Csel, j, g, sig, K, n, md, mdep, adep, var_dep, P_main, kmag, W, M):
        """Two-word 128-bit ``pret59._c59_open_top``."""
        from pret59 import GO

        st = self._c59
        dev = orow.device
        Csel2 = mask128_w2(Csel, batch_ndim=1)
        K2 = mask128_w2(K, batch_ndim=1)
        Pm = P_main()[orow]
        no = n[orow]
        suf = mask128_range(torch.full_like(no, j + 1), (no - 1).clamp_min(0), dev)
        rest = suf & ~K2[orow] & ~Csel2
        nrest = mask128_popcount(rest, M)
        srest = mask128_sum_m(md, orow, rest, M)
        lo, A = srest + mdep[orow], srest + adep[orow]
        rk = torch.where(
            nrest == 0,
            torch.where(
                var_dep[orow],
                torch.full_like(nrest, GO.REST_VARDEP),
                torch.full_like(nrest, GO.REST_FIXED),
            ),
            torch.full_like(nrest, GO.REST_FREE),
        )
        sx = mask128_sum_m(md, orow, Csel2, M)
        po, rec, ok, MX = self._c59_draw_obj(
            orow,
            g[orow],
            sig,
            Pm,
            sx,
            lo,
            A,
            rk,
            mdep[orow],
            kmag[orow],
            W[orow],
            j,
            Csel2,
            1,
            torch.zeros_like(sx),
            nrest,
            mask128_popcount(Csel2, M),
            torch.ones_like(nrest, dtype=torch.bool),
            False,
        )
        s_new = self._c59_free(orow)
        st["act"][orow, s_new] = True
        st["bits"][orow, s_new] = Csel2
        st["R"][orow, s_new] = Csel2
        st["depth"][orow, s_new] = 1
        st["top"][orow, s_new] = s_new
        st["ns"][orow, s_new] = 0
        st["P"][orow, s_new] = torch.where(ok[:, None], po, torch.full_like(po, math.nan))
        st["Mc"][orow, s_new] = MX
        st["code"][orow, j] |= 1
        st["topbits"][orow, j] = Csel2

    def _c59_open_sub(self, orow, s_, Ds, j, g, sig, md, kmag, W, M):
        """Two-word 128-bit ``pret59._c59_open_sub``."""
        from pret59 import GO, mass_of

        st = self._c59
        Ds2 = mask128_w2(Ds, batch_ndim=1)
        R_ = st["R"][orow, s_]
        PR = st["P"][orow, s_].clone()
        isrem = (Ds2 == R_).all(-1)
        s_new = self._c59_free(orow)
        Psub = PR.clone()
        Msub = mass_of(PR)
        nr = (~isrem).nonzero().flatten()
        if len(nr):
            rr, sr, D = orow[nr], s_[nr], Ds2[nr]
            rest = R_[nr] & ~D
            nrest = mask128_popcount(rest, M)
            srest = mask128_sum_m(md, rr, rest, M)
            rk = torch.where(nrest == 1, torch.full_like(nrest, GO.REST_FIXED), torch.full_like(nrest, GO.REST_FREE))
            sx = mask128_sum_m(md, rr, D, M)
            po, rec, ok, MD = self._c59_draw_obj(
                rr,
                g[rr],
                sig,
                PR[nr],
                sx,
                srest,
                srest,
                rk,
                srest,
                kmag[rr],
                W[rr],
                j,
                D,
                4,
                st["Mc"][rr, sr],
                nrest,
                mask128_popcount(st["bits"][rr, sr], M),
                torch.zeros_like(nrest, dtype=torch.bool),
                True,
            )
            Psub[nr] = torch.where(ok[:, None], po, torch.full_like(po, math.nan))
            Msub[nr] = MD
            st["P"][rr, sr] = rec
            st["R"][rr, sr] = rest
            st["ns"][rr, sr] += 1
        rm = isrem.nonzero().flatten()
        if len(rm):
            st["act"][orow[rm], s_[rm]] = False
            st["R"][orow[rm], s_[rm]] = 0
        st["act"][orow, s_new] = True
        st["bits"][orow, s_new] = Ds2
        st["R"][orow, s_new] = Ds2
        st["depth"][orow, s_new] = 2
        st["top"][orow, s_new] = s_
        st["ns"][orow, s_new] = 0
        st["P"][orow, s_new] = Psub
        st["Mc"][orow, s_new] = Msub
        st["code"][orow, j] |= 2
        st["subbits"][orow, j] = Ds2

    # ------------------------------------------------------------------------------------------- pret62 helpers
    def _rem_set62(self, rows, s_, Rr, yes):
        st = self._c59
        dev = rows.device
        B = st["act"].shape[0]
        mask = torch.zeros(B, dtype=torch.bool, device=dev)
        mask[rows[yes]] = True
        bits = mask128_zeros((B,), dev)
        bits[rows] = mask128_w2(Rr, batch_ndim=1)
        MS = torch.zeros(B, dtype=torch.float64, device=dev)
        MS[rows] = st["Mc"][rows, s_]
        sz = torch.zeros(B, dtype=torch.int64, device=dev)
        sz[rows] = mask128_popcount(st["bits"][rows, s_], st["M"])
        self.__dict__["_rx"] = dict(mask=mask, bits=bits, MS=MS, sizeS=sz)

    def _xcls_smp(self, b, xbits, M):
        import bld62 as BL62
        import cmp62 as CM62

        ctx = self.__dict__.get("_xcls62ctx")
        dbg = self.__dict__.get("_xcls_dbg")
        if ctx is not None:
            out = ctx[b]
        else:
            st = self._c59
            assert st is not None, "Test 62 xcls62: teacher forcing must pass the class (geo t_xcls / t_xcls2)"
            mk = mask128_bits_to_mask(mask128_w2(xbits, batch_ndim=1), M).long()
            cnt = (mk[..., None] * torch.nn.functional.one_hot(st["sp"][b, :M].clamp(0, CM62.NSP - 1), CM62.NSP)).sum(1)
            hit = (cnt[:, None, :] == BL62._t("inv", cnt.device)[None]).all(-1)
            assert bool(hit.any(1).all()), "Test 62 xcls62: sampled inner group is not an inner multiset"
            out = CM62.NCLS + hit.long().argmax(1)
        if dbg is not None:
            dbg.append((b.clone(), xbits.clone(), out.clone()))
        return out

    # ------------------------------------------------------------------------------------------- composite hook (pret63)
    def _c59_hook(self, g, j, act, forced, drawn, p, Rt, m, n, mask, var_dep, W, kmag, Mu, mj, loj, Aj, Ptot, stats):
        """Exact two-word 128-bit port of ``pret63._forced_hook``."""
        import bld62 as BL62
        import cmp62 as CM62
        from pret59 import GO, mass_of

        st = self._c59
        if st is None:
            return forced, drawn
        plan = self._o63plan
        dev, dd = g.device, torch.float64
        B, M = mask.shape
        jb = mask128_bit(j, dev)
        st["cmask"] = torch.zeros(B, dtype=torch.bool, device=dev)
        rows = act & ~forced
        if not bool(rows.any()):
            return forced, drawn
        sig = st["sig"]
        md = m.double()
        st["md"], st["M"], st["j"] = md, M, j
        self.__dict__["_rx"] = None
        self.__dict__["_md61"] = md
        r_all = torch.arange(B, device=dev)
        dep = (n - 1).clamp_min(0)
        mdep, adep = md[r_all, dep], st["adep"]
        spj = st["sp"][:, j]

        def claimed():
            return mask128_or_reduce(torch.where(st["act"][..., None], st["R"], torch.zeros_like(st["R"])), dim=1)

        def owner_of():
            own = st["act"] & mask128_test(st["R"], j)
            return own.any(1), own.float().argmax(1)

        def P_main():
            return Rt - torch.where(st["act"][..., None], st["P"], torch.zeros_like(st["P"])).sum(1)

        K = claimed()
        has_own, ow = owner_of()
        # --- forced top opening (chooser's class pick)
        main_rows = rows & ~has_own
        assert not bool((main_rows & mask128_any(K)).any()), "K128V2 O1 sampler: a main emission inside an open group"
        oc_all = plan["cls"][:, j]
        op = main_rows & (oc_all >= 0)
        if bool(op.any()):
            orow = op.nonzero().flatten()
            oc = oc_all[orow]
            L = plan["glen"][orow, j]
            Csel = mask128_range(torch.full_like(L, j), j + L, dev)
            s_new = self._c59_free(orow)
            cx = torch.full((B,), -1, dtype=torch.int64, device=dev)
            cx[orow] = oc
            self.__dict__["_xcls62ctx"] = cx
            try:
                self._c59_open_top(orow, Csel, j, g, sig, K, n, md, mdep, adep, var_dep, P_main, kmag, W, M)
            finally:
                self.__dict__["_xcls62ctx"] = None
            assert bool((st["bits"][orow, s_new] == Csel).all())
            st["cls"][orow, s_new] = oc
            st["pdir"][orow, s_new] = BL62._t("dir", dev)[oc]
            st["pinn"][orow, s_new] = BL62._t("cinn", dev)[oc]
            st["clsj"][orow, j] = oc
            has_own, ow = owner_of()
        # --- forced inner openings (canonical layout)
        o_R = st["R"][r_all, ow]
        trow = rows & has_own & (st["depth"][r_all, ow] == 1) & (mask128_popcount(o_R, M) >= 2)
        s_in = plan["inner"][:, j]
        irow = trow & (s_in >= 0)
        if bool(irow.any()):
            orow = irow.nonzero().flatten()
            sw, s = ow[orow], s_in[orow]
            size = BL62._t("inv", dev)[s].sum(1)
            Ds = mask128_range(torch.full_like(size, j), j + size, dev)
            assert bool(((st["R"][orow, sw] & Ds) == Ds).all()), "K128V2 O1 sampler: inner group outside its top"
            st["pinn"][orow, sw, s] -= 1
            Rb_ = st["R"][orow, sw]
            assert not bool((Ds == Rb_).all(-1).any()), "K128V2 O1 sampler: inner group equal to rest at first slot"
            rx = self._forced_rem62(orow, sw)
            self._rem_set62(orow, sw, Rb_ & ~Ds, rx)
            self._c59_open_sub(orow, sw, Ds, j, g, sig, md, kmag, W, M)
            self.__dict__["_rx"] = None
            st["pinn"][orow[rx], sw[rx]] = 0
            self._rem_open(orow, sw, rx, Rb_ & ~Ds, j)
            has_own, ow = owner_of()
        # --- emission of slot j
        o_R = st["R"][r_all, ow]
        nR = mask128_popcount(o_R, M)
        crow = rows & has_own
        pj = torch.full((B, 4), math.nan, dtype=dd, device=dev)
        cr = (crow & (nR == 1)).nonzero().flatten()
        if len(cr):
            pj[cr] = st["P"][cr, ow[cr]]
            d1c = cr[st["depth"][cr, ow[cr]] == 1]
            if len(d1c):
                st["pdir"][d1c, ow[d1c]] -= torch.nn.functional.one_hot(spj[d1c], CM62.NSP)
                assert bool((st["pdir"][d1c, ow[d1c]] == 0).all() & (st["pinn"][d1c, ow[d1c]] == 0).all())
            self._c59_close(cr, ow[cr])
        er = (crow & (nR >= 2)).nonzero().flatten()
        if len(er):
            s_ = ow[er]
            rest = st["R"][er, s_] & ~jb
            d1 = st["depth"][er, s_] == 1
            rxe = torch.zeros(len(er), dtype=torch.bool, device=dev)
            if bool(d1.any()):
                i1 = d1.nonzero().flatten()
                st["pdir"][er[i1], s_[i1]] -= torch.nn.functional.one_hot(spj[er[i1]], CM62.NSP)
                assert bool((st["pdir"][er[i1], s_[i1]] >= 0).all())
                rxe[i1] = self._forced_rem62(er[i1], s_[i1])
                self._rem_set62(er[i1], s_[i1], rest[i1], rxe[i1])
            nrest = mask128_popcount(rest, M)
            srest = mask128_sum_m(md, er, rest, M)
            rk = torch.where(nrest == 1, torch.full_like(nrest, GO.REST_FIXED), torch.full_like(nrest, GO.REST_FREE))
            Ps = st["P"][er, s_]
            Ms = mass_of(Ps)
            zb = torch.zeros_like(nrest, dtype=torch.bool)
            role = GO.role_feats(
                torch.where(st["depth"][er, s_] == 2, 3, 2),
                Ms,
                st["Mc"][er, s_],
                Ms - md[er, j] - srest,
                nrest,
                mask128_popcount(st["bits"][er, s_], M),
                zb,
                zb,
            )
            po_, rec_, ok_ = self._c59_draw_split(
                er, g[er], sig, Ps, md[er, j], srest, srest, rk, srest, kmag[er], W[er], role
            )
            self.__dict__["_rx"] = None
            pj[er] = torch.where(ok_[:, None], po_, torch.full_like(po_, math.nan))
            st["P"][er, s_] = rec_
            st["R"][er, s_] = rest
            if bool(rxe.any()):
                ir = rxe.nonzero().flatten()
                st["pinn"][er[ir], s_[ir]] = 0
                self._rem_open(er, s_, rxe, rest, j)
        em = crow
        st["code"][:, j] |= torch.where(crow, 4, 0)
        st["cmask"] = em
        st["pj"] = pj
        stats["c59_code"] = st["code"]
        stats["c59_top"] = st["topbits"]
        stats["c59_sub"] = st["subbits"]
        stats["c61_rem"] = st["rembits"]
        stats["c62_cls"] = st["clsj"]
        opened = (st["code"] & 1) > 0
        stats["switch"] = torch.where(
            opened.any(1), opened.float().argmax(1), torch.full_like(opened[:, 0], -1, dtype=torch.long)
        )
        if "hazard" not in stats:
            stats["hazard"] = torch.full(opened.shape, math.nan, dtype=torch.float64, device=opened.device)
        return forced | em, drawn & ~em

    # Fail-closed unforced hooks (O65B never calls them)
    _draw_pattern = _unused_128("_draw_pattern")
    _smp_gate_fields = _unused_128("_smp_gate_fields")
    _draw_pointer = _unused_128("_draw_pointer")
    _rem_decide = _unused_128("_rem_decide")
    _draw_members62 = _unused_128("_draw_members62")


_MIXED_CLASSES: dict[tuple[type, type], type] = {}


def install_k_model_slot_cap(model: nn.Module, slot_cap: int) -> nn.Module:
    """Install ``slot_cap`` support on a K91 V2 / PRET63 model (no-op for ``slot_cap == 33``)."""
    cap = validate_slot_cap(slot_cap)
    model.slot_cap = cap
    if cap == 33:
        return model

    if uses_mask128(cap):
        if getattr(model, "ch62_on", False):
            raise NotImplementedError("K128V2 (slot_cap=120): ch62 (SC_CH62=1) is 64-bit only")
        if getattr(model, "clusters", False):
            raise NotImplementedError("K128V2 (slot_cap=120): cluster channel is 64-bit only")
        if getattr(model, "free65", False):
            raise NotImplementedError("K128V2 (slot_cap=120): free chooser (free65) is 64-bit only")

    extend_k_capacity(model, cap)
    mixin = K128V2 if uses_mask128(cap) else K64SafeMask
    if not isinstance(model, mixin):
        base = type(model)
        key = (mixin, base)
        cls = _MIXED_CLASSES.get(key)
        if cls is None:
            cls = type(f"{mixin.__name__}_{base.__name__}", (mixin, base), {})
            _MIXED_CLASSES[key] = cls
        model.__class__ = cls
    return model


__all__ = [
    "SUPPORTED_SLOT_CAPS",
    "DEFAULT_SLOT_CAP",
    "validate_slot_cap",
    "s_max_for_slot_cap",
    "lmax_for_slot_cap",
    "lmax76_for_slot_cap",
    "uses_mask128",
    "length_edges_for_slot_cap",
    "residual_window_for_slot_cap",
    "resolve_slot_cap",
    "bit64",
    "low_mask64",
    "range_mask64",
    "popcount64",
    "span_gaps64",
    "mask128",
    "mask128_from_ints",
    "mask128_to_ints",
    "mask128_zeros",
    "mask128_w2",
    "mask128_bit",
    "mask128_low",
    "mask128_range",
    "mask128_test",
    "mask128_unpack",
    "mask128_pack",
    "mask128_any",
    "mask128_popcount",
    "mask128_lowest",
    "mask128_masked_sum",
    "mask128_shl",
    "mask128_or_reduce",
    "mask128_bits_to_mask",
    "mask128_sum_m",
    "mask128_sum_p",
    "mask128_span_gaps",
    "dense_completion_layers",
    "build_two_level_completion_dict",
    "TwoLevelCompletionTable",
    "get_two_level_completion_table",
    "MultiChannelTwoLevelFusedSupport",
    "count_cap_out_of_scope",
    "pad_event_slots_to_cap",
    "upcast_slot_cap_state_dict",
    "upcast_ema_state_dict",
    "extend_c_capacity",
    "extend_k_capacity",
    "configure_c_slot_cap",
    "patch_fastsc_stream",
    "install_k_data_slot_cap",
    "K64SafeMask",
    "K128V2",
    "install_k_model_slot_cap",
]
