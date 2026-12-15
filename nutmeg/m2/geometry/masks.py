"""Slot-capacity contracts and UB-free 64-bit / 128-bit width-polymorphic slot masks.

Eliminates mutable process-global ``MASK128`` state so models with ``slot_cap=33`` (64-bit),
``slot_cap=64`` (UB-free 64-bit), and ``slot_cap=120`` (two-word 128-bit ``[..., 2]``) coexist
simultaneously in a single Python process.
"""
from __future__ import annotations

from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

SUPPORTED_SLOT_CAPS: tuple[int, ...] = (33, 64, 120)
DEFAULT_SLOT_CAP: int = 33

_LENGTH_EDGES_BY_CAP: dict[int, tuple[int, ...]] = {
    33: (4, 6, 9, 14, 21, 33),
    64: (4, 6, 9, 14, 21, 33, 48, 64),
    120: (4, 6, 9, 14, 21, 33, 48, 64, 90, 120),
}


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
    """Return ``LMAX = S_MAX + 2`` (34, 65, or 121)."""
    return s_max_for_slot_cap(slot_cap) + 2


def lmax76_for_slot_cap(slot_cap: int) -> int:
    """Return ``LMAX76 = S_MAX + 4`` (36, 67, or 123)."""
    return s_max_for_slot_cap(slot_cap) + 4


def uses_mask128(slot_cap: int) -> bool:
    """Return True iff ``slot_cap`` requires two-word 128-bit slot masks (``slot_cap == 120``)."""
    return validate_slot_cap(slot_cap) > 64


def length_edges_for_slot_cap(slot_cap: int) -> tuple[int, ...]:
    """Return canonical ``RaggedTable`` length buckets for ``slot_cap``."""
    return _LENGTH_EDGES_BY_CAP[validate_slot_cap(slot_cap)]


def residual_window_for_slot_cap(
    slot_cap: int,
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]]:
    """Return ``(b_range, q_range, l_range, win_a, win_z)`` for ``slot_cap``."""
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


# ---------------------------------------------------------------------------
# UB-Free 64-Bit Mask Helpers (native int64 up to slot 63, zero 1 << 63 UB)
# ---------------------------------------------------------------------------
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
    """Return 64-bit mask with the lowest ``k`` bits set (UB-free up to ``k == 64``)."""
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
    """Exact branchless 64-bit SWAR popcount on ``int64`` bit patterns (incl. sign bit)."""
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
    """Zero-LUT, torch.compile-friendly UB-free unpack of one signed int64 word into bool ``[..., width]``."""
    if width <= 0:
        return torch.empty(w.shape + (0,), dtype=torch.bool, device=w.device)
    n_lo = min(width, 63)
    ar = torch.arange(n_lo, device=w.device)
    lo_bits = ((w[..., None] >> ar) & 1) != 0
    if width <= 63:
        return lo_bits
    bit63 = (w < 0)[..., None]
    return torch.cat((lo_bits, bit63), dim=-1)


def span_gaps64(bits: torch.Tensor, M: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """UB-free ``span_gaps`` handling slot 62 / ``n = 64`` without clamping."""
    dev = bits.device
    bm = _unpack64_word(bits, M)
    has = bm.any(1)
    first_ = torch.where(has, bm.long().argmax(1), torch.zeros_like(bits))
    last_ = torch.where(has, (M - 1) - bm.flip(1).long().argmax(1), torch.zeros_like(bits))
    span_bits = low_mask64(last_ + 1, dev) & ~low_mask64(first_, dev)
    gbits = torch.where(has, span_bits & ~bits, torch.zeros_like(bits))
    return first_, last_, gbits


# ---------------------------------------------------------------------------
# Two-Word 128-Bit Slot Mask Primitives (int64 [..., 2], for slot_cap = 120)
# ---------------------------------------------------------------------------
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
    """Convert ``int64 [..., 2]`` two-word masks -> Python int (if 1-D) or nested list of ints."""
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
    return torch.zeros(tuple(shape) + (2,), dtype=torch.int64, device=device)


def mask128_w2(x: torch.Tensor, *, batch_ndim: int | None = None) -> torch.Tensor:
    if batch_ndim is not None:
        if x.ndim == batch_ndim + 1 and x.shape[-1] == 2:
            return x
        if x.ndim == batch_ndim:
            return torch.stack((x, torch.zeros_like(x)), dim=-1)
        raise ValueError(f"Expected mask with ndim in {{{batch_ndim}, {batch_ndim + 1}}}, got {tuple(x.shape)}")
    if x.ndim >= 1 and x.shape[-1] == 2:
        return x
    return torch.stack((x, torch.zeros_like(x)), dim=-1)


def mask128_bit(j: torch.Tensor | int, device: torch.device | str | None = None) -> torch.Tensor:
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
    return torch.stack((bit64(jl, dev), bit64(jl - 64, dev)), dim=-1)


def mask128_low(k: torch.Tensor | int, device: torch.device | str | None = None) -> torch.Tensor:
    if not torch.is_tensor(k):
        dev = torch.device("cpu" if device is None else device)
        kk = max(0, min(int(k), 128))
        return torch.tensor([_LOW64_VALUES[min(kk, 64)], _LOW64_VALUES[max(kk - 64, 0)]], dtype=torch.int64, device=dev)
    dev = k.device if device is None else torch.device(device)
    kl = k.to(device=dev, dtype=torch.int64)
    return torch.stack((low_mask64(kl, dev), low_mask64(kl - 64, dev)), dim=-1)


def mask128_range(lo: torch.Tensor | int, hi: torch.Tensor | int, device: torch.device | str | None = None) -> torch.Tensor:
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
    return ((w0 & bit64(jl, dev)) != 0) | ((w1 & bit64(jl - 64, dev)) != 0)


def mask128_unpack(m: torch.Tensor, M: int) -> torch.Tensor:
    if M <= 64:
        return _unpack64_word(m[..., 0], M)
    return torch.cat((_unpack64_word(m[..., 0], 64), _unpack64_word(m[..., 1], M - 64)), dim=-1)


def mask128_pack(bm: torch.Tensor) -> torch.Tensor:
    dev = bm.device
    M = int(bm.shape[-1])
    if M > 128:
        raise ValueError(f"mask128_pack supports M <= 128, got M={M}")
    b_bool = bm.bool()
    lo_m = min(M, 64)
    b0 = bit64(torch.arange(lo_m, device=dev), dev)
    w0 = (
        (b_bool[..., :lo_m].to(torch.int64) * b0).sum(dim=-1)
        if lo_m > 0
        else torch.zeros(b_bool.shape[:-1], dtype=torch.int64, device=dev)
    )
    if M > 64:
        b1 = bit64(torch.arange(M - 64, device=dev), dev)
        w1 = (b_bool[..., 64:M].to(torch.int64) * b1).sum(dim=-1)
    else:
        w1 = torch.zeros_like(w0)
    return torch.stack((w0, w1), dim=-1)


def mask128_any(m: torch.Tensor) -> torch.Tensor:
    return (m[..., 0] != 0) | (m[..., 1] != 0)


def mask128_popcount(m: torch.Tensor, M: int | None = None) -> torch.Tensor:
    if m.ndim >= 1 and m.shape[-1] == 2:
        return popcount64(m[..., 0]) + popcount64(m[..., 1])
    return popcount64(m)


def mask128_lowest(m: torch.Tensor, M: int = 128) -> torch.Tensor:
    bm = mask128_unpack(m, M)
    has = bm.any(dim=-1)
    first = bm.long().argmax(dim=-1)
    return torch.where(has, first, torch.full_like(first, M))


def mask128_masked_sum(a: torch.Tensor, rows: torch.Tensor, m: torch.Tensor, M: int) -> torch.Tensor:
    bm = mask128_unpack(m, M)
    sub = a[rows, :M]
    shape = bm.shape + (1,) * (sub.dim() - 2)
    return torch.where(bm.view(shape), sub, torch.zeros_like(sub)).sum(1)


def mask128_shl(m: torch.Tensor, k: torch.Tensor | int) -> torch.Tensor:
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
            lo_masked = w0 & low_mask64(rshift, dev)
            hi_masked = w1 & low_mask64(rshift, dev)
            s_bit = bit64(rshift - 1, dev)
            lo_low = (lo_masked & ~s_bit) << kk
            lo_sign = torch.where((lo_masked & s_bit) != 0, _BIT64_VALUES[63], 0)
            hi_low = (hi_masked & ~s_bit) << kk
            hi_sign = torch.where((hi_masked & s_bit) != 0, _BIT64_VALUES[63], 0)
            return torch.stack((lo_low | lo_sign, (hi_low | hi_sign) | carry), dim=-1)
        sh = kk - 64
        rshift = 64 - sh
        lo_masked = w0 & low_mask64(rshift, dev)
        s_bit = bit64(rshift - 1, dev)
        hi_low = (lo_masked & ~s_bit) << sh
        hi_sign = torch.where((lo_masked & s_bit) != 0, _BIT64_VALUES[63], 0)
        return torch.stack((torch.zeros_like(w0), hi_low | hi_sign), dim=-1)

    kl = k.to(device=dev, dtype=torch.int64)
    if kl.numel() == 0:
        return torch.zeros_like(m)
    k_cl = kl.clamp(0, 128)
    k0 = k_cl.clamp(0, 63)

    def _shl64(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        rem = (64 - s).clamp(1, 64)
        sb = bit64((63 - s).clamp(0, 63), dev)
        low_part = (w & low_mask64(rem - 1, dev)) << s
        sign_part = torch.where((w & sb) != 0, _BIT64_VALUES[63], 0)
        return torch.where(s == 0, w, torch.where(s >= 64, torch.zeros_like(w), low_part | sign_part))

    def _lshr64(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        sc = s.clamp(0, 63)
        return torch.where(s >= 64, torch.zeros_like(w), torch.where(s <= 0, w, (w >> sc) & low_mask64(64 - sc, dev)))

    lt64 = k_cl < 64
    ge64 = (k_cl >= 64) & (k_cl < 128)
    out0 = torch.where(lt64, _shl64(w0, k0), torch.zeros_like(w0))
    carry = torch.where((k_cl > 0) & lt64, _lshr64(w0, 64 - k0), torch.zeros_like(w0))
    out1_lt = _shl64(w1, k0) | carry
    out1_ge = _shl64(w0, (k_cl - 64).clamp(0, 63))
    return torch.stack((out0, torch.where(lt64, out1_lt, torch.where(ge64, out1_ge, torch.zeros_like(w1)))), dim=-1)


def mask128_or_reduce(m: torch.Tensor, dim: int = 1) -> torch.Tensor:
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
    if bits.ndim >= 2 and bits.shape[-1] == 2:
        return mask128_unpack(bits, M)
    if M <= 64:
        return _unpack64_word(bits, M)
    return torch.cat(
        (_unpack64_word(bits, 64), torch.zeros(bits.shape + (M - 64,), dtype=torch.bool, device=bits.device)),
        dim=-1,
    )


def mask128_sum_m(m: torch.Tensor, rows: torch.Tensor, bits: torch.Tensor, M: int) -> torch.Tensor:
    return mask128_masked_sum(m, rows, mask128_w2(bits, batch_ndim=1), M)


def mask128_sum_p(p: torch.Tensor, rows: torch.Tensor, bits: torch.Tensor, M: int) -> torch.Tensor:
    return mask128_masked_sum(p, rows, mask128_w2(bits, batch_ndim=1), M)


def mask128_span_gaps(bits: torch.Tensor, M: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
    u = m2.detach().cpu().numpy() if torch.is_tensor(m2) else np.asarray(m2)
    if u.ndim < 1 or u.shape[-1] != 2:
        raise ValueError(f"mask128_first_slot_np expects [..., 2], got shape {u.shape}")
    if u.dtype != np.uint64:
        u = np.ascontiguousarray(u.astype(np.int64)).view(np.uint64)
    lo, hi = u[..., 0], u[..., 1]
    return np.where(lo != 0, _np_first_slot64(lo), np.where(hi != 0, 64 + _np_first_slot64(hi), _C128_EMPTY))


def mask128_words_np(mask) -> np.ndarray:
    a = mask.detach().cpu().numpy() if torch.is_tensor(mask) else np.asarray(mask)
    if a.ndim == 2 or (a.ndim == 1 and a.shape[0] != 2):
        a = np.stack((a, np.zeros_like(a)), axis=-1)
    return a if a.dtype == np.uint64 else np.ascontiguousarray(a.astype(np.int64)).view(np.uint64)


def mask128_to_int_np(w2: np.ndarray) -> int:
    if w2.dtype != np.uint64:
        w2 = np.ascontiguousarray(w2, dtype=np.int64).view(np.uint64)
    return int(w2[0]) | (int(w2[1]) << 64)


def mask128_sidecar_words_np(side: Mapping[str, Any]) -> np.ndarray:
    lo = np.ascontiguousarray(np.asarray(side["c_mask"]).astype(np.uint64)).view(np.int64)
    hi = (
        np.ascontiguousarray(np.asarray(side["c_mask_hi"]).astype(np.uint64)).view(np.int64)
        if "c_mask_hi" in side
        else np.zeros_like(lo)
    )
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


# ---------------------------------------------------------------------------
# Width-Polymorphic Helpers (handle both 1-word int64 [N] and 2-word [N, 2])
# ---------------------------------------------------------------------------
def is_mask128(bits: torch.Tensor, *, batch_ndim: int = 1) -> bool:
    return bits.ndim == batch_ndim + 1 and bits.shape[-1] == 2


def poly_from_ints(xs, device: torch.device | str = "cpu", *, use128: bool = False) -> torch.Tensor:
    if use128:
        return mask128_from_ints(xs, device)
    dev = torch.device(device)
    if isinstance(xs, (int, np.integer)):
        return torch.tensor(_u64_to_i64(int(xs)), dtype=torch.int64, device=dev)
    arr = np.asarray([_u64_to_i64(int(x)) for x in xs], dtype=np.int64)
    return torch.from_numpy(arr).to(dev)


def poly_zeros(shape: tuple[int, ...], device: torch.device | str = "cpu", *, use128: bool = False) -> torch.Tensor:
    return mask128_zeros(shape, device) if use128 else torch.zeros(shape, dtype=torch.int64, device=device)


def poly_bit(j: torch.Tensor | int, device: torch.device | str | None = None, *, use128: bool = False) -> torch.Tensor:
    return mask128_bit(j, device) if use128 else bit64(j, device)


def poly_range(
    lo: torch.Tensor | int,
    hi: torch.Tensor | int,
    device: torch.device | str | None = None,
    *,
    use128: bool = False,
) -> torch.Tensor:
    return mask128_range(lo, hi, device) if use128 else range_mask64(lo, hi, device)


def poly_bits_to_mask(bits: torch.Tensor, M: int, *, batch_ndim: int = 1) -> torch.Tensor:
    if is_mask128(bits, batch_ndim=batch_ndim):
        return mask128_unpack(bits, M)
    if M <= 64:
        return _unpack64_word(bits, M)
    return torch.cat(
        (_unpack64_word(bits, 64), torch.zeros(bits.shape + (M - 64,), dtype=torch.bool, device=bits.device)),
        dim=-1,
    )


def poly_popcount(bits: torch.Tensor, M: int | None = None, *, batch_ndim: int = 1) -> torch.Tensor:
    if is_mask128(bits, batch_ndim=batch_ndim):
        return popcount64(bits[..., 0]) + popcount64(bits[..., 1])
    if M is not None and M <= 63:
        return _unpack64_word(bits, M).sum(-1)
    return popcount64(bits)


def poly_sum_p(p: torch.Tensor, rows: torch.Tensor, bits: torch.Tensor, M: int) -> torch.Tensor:
    if is_mask128(bits, batch_ndim=1):
        return mask128_masked_sum(p, rows, bits, M)
    mk = poly_bits_to_mask(bits, M, batch_ndim=1).to(p.dtype)
    return torch.einsum("nm,nmx->nx", mk, p[rows, :M])


def poly_sum_m(m: torch.Tensor, rows: torch.Tensor, bits: torch.Tensor, M: int) -> torch.Tensor:
    if is_mask128(bits, batch_ndim=1):
        return mask128_masked_sum(m, rows, bits, M)
    mk = poly_bits_to_mask(bits, M, batch_ndim=1).to(m.dtype)
    return torch.einsum("nm,nm->n", mk, m[rows, :M])


def poly_span_gaps(bits: torch.Tensor, M: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if is_mask128(bits, batch_ndim=1):
        return mask128_span_gaps(bits, M)
    return span_gaps64(bits, M)


def poly_any(bits: torch.Tensor, *, batch_ndim: int = 1) -> torch.Tensor:
    if is_mask128(bits, batch_ndim=batch_ndim):
        return mask128_any(bits)
    return bits != 0


def poly_test(bits: torch.Tensor, j: torch.Tensor | int, *, batch_ndim: int = 1) -> torch.Tensor:
    if is_mask128(bits, batch_ndim=batch_ndim):
        return mask128_test(bits, j)
    return (bits & bit64(j, bits.device)) != 0
