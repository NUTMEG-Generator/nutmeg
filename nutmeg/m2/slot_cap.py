"""Slot-cap utilities, 64/128-bit mask helpers, and checkpoint capacity upcasting.

In NUTMEG v0.1, slot-cap support (33, 64, 120) is strictly per-instance on
``CompositionGeneratorC76``, ``KinematicsGeneratorK91``, ``MultiChannelTables``,
and ``RaggedChannelStream`` with zero process-global mutations. This module
re-exports the canonical mask, two-level DP, and checkpoint-upcasting APIs and
keeps backward-compatible no-ops for legacy v0.0 patching hooks.
"""
from __future__ import annotations

from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .geometry.masks import (
    DEFAULT_SLOT_CAP,
    SUPPORTED_SLOT_CAPS,
    bit64,
    is_mask128,
    length_edges_for_slot_cap,
    lmax76_for_slot_cap,
    lmax_for_slot_cap,
    low_mask64,
    mask128_any,
    mask128_bit,
    mask128_bits_to_mask,
    mask128_first_slot_np,
    mask128_from_ints,
    mask128_low,
    mask128_lowest,
    mask128_masked_sum,
    mask128_or_reduce,
    mask128_pack,
    mask128_popcount,
    mask128_range,
    mask128_shl,
    mask128_sidecar_words_np,
    mask128_span_gaps,
    mask128_sum_m,
    mask128_sum_p,
    mask128_test,
    mask128_to_int_np,
    mask128_to_ints,
    mask128_unpack,
    mask128_w2,
    mask128_words_np,
    mask128_zeros,
    popcount64,
    range_mask64,
    residual_window_for_slot_cap,
    resolve_slot_cap,
    s_max_for_slot_cap,
    span_gaps64,
    uses_mask128,
    validate_slot_cap,
)
from .models.compat_v0 import (
    extend_c_capacity,
    extend_k_capacity,
    upcast_ema_state_dict,
    upcast_slot_cap_state_dict,
)
from .models.two_level_dp import (
    MultiChannelTwoLevelFusedSupport,
    TwoLevelCompletionTable,
    _build_q_sparse_tables,
    build_two_level_completion_dict,
    dense_completion_layers,
    get_two_level_completion_table,
)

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
    """Identify rows exceeding ``slot_cap`` (or ``s_max`` ordinary final slots)."""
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
        over = sm_np.sum(axis=1) > cap
        return over.astype(bool), int(over.sum())
    raise KeyError("Expected 'final_mask' (H5 dict) or 'slot_mask' (encoded table dict) in rows")


def pad_event_slots_to_cap(
    rows: Mapping[str, Any],
    target_slots: int,
    *,
    drop_out_of_scope: bool = False,
    return_stats: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, int]]:
    """Zero-pad narrower shards to ``target_slots`` or trim wider shards with over-cap accounting."""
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
    n_rows, cur_w = int(m_np.shape[0]), int(m_np.shape[1])

    active_cnt = m_np.sum(axis=1)
    over = (active_cnt > tgt) | m_np[:, tgt:].any(axis=1) if cur_w > tgt else (active_cnt > tgt)
    n_out = int(over.sum())

    if n_out > 0 and not drop_out_of_scope and not return_stats:
        raise ValueError(
            f"Found {n_out}/{n_rows} event(s) exceeding target_slots={tgt} (source width={cur_w}); "
            "pass drop_out_of_scope=True to filter and count them explicitly."
        )

    keep_np = ~over if (drop_out_of_scope and n_out > 0) else None
    keep_t = torch.from_numpy(keep_np) if keep_np is not None else None
    slot_keys = _H5_SLOT_KEYS if is_h5 else _AR_SLOT_KEYS
    out: dict[str, Any] = {}
    for k, v in rows.items():
        v_cur = v
        if keep_np is not None:
            if torch.is_tensor(v_cur) and v_cur.ndim >= 1 and int(v_cur.shape[0]) == n_rows:
                assert keep_t is not None
                v_cur = v_cur[keep_t.to(v_cur.device)]
            elif isinstance(v_cur, np.ndarray) and v_cur.ndim >= 1 and int(v_cur.shape[0]) == n_rows:
                v_cur = v_cur[keep_np]
        is_slot_field = k in slot_keys and (
            (torch.is_tensor(v_cur) and v_cur.ndim >= 2 and int(v_cur.shape[1]) == cur_w)
            or (isinstance(v_cur, np.ndarray) and v_cur.ndim >= 2 and int(v_cur.shape[1]) == cur_w)
        )
        if is_slot_field:
            v_cur = _pad_or_trim_dim1(v_cur, tgt)
        out[k] = v_cur

    stats = dict(
        rows_in=n_rows,
        rows_out=int(n_rows - n_out) if drop_out_of_scope else n_rows,
        src_slots=cur_w,
        target_slots=tgt,
        cap_out_of_scope=n_out,
    )
    if return_stats:
        return out, stats
    return out


def _extend_embedding_zero_pad(emb: nn.Embedding, new_num_embeddings: int) -> nn.Embedding:
    """Return a zero-padded copy of ``emb`` with ``new_num_embeddings`` rows (no RNG consumed)."""
    old_n, dim = int(emb.num_embeddings), int(emb.embedding_dim)
    if new_num_embeddings < old_n:
        raise ValueError(f"Cannot shrink embedding from {old_n} to {new_num_embeddings}")
    if new_num_embeddings == old_n:
        return emb
    padded = torch.zeros((new_num_embeddings, dim), device=emb.weight.device, dtype=emb.weight.dtype)
    with torch.no_grad():
        padded[:old_n].copy_(emb.weight)
    padded.requires_grad_(bool(emb.weight.requires_grad))
    return nn.Embedding(
        new_num_embeddings,
        dim,
        padding_idx=emb.padding_idx,
        max_norm=emb.max_norm,
        norm_type=emb.norm_type,
        scale_grad_by_freq=emb.scale_grad_by_freq,
        sparse=emb.sparse,
        _weight=padded,
    )


def configure_c_slot_cap(slot_cap: int) -> int:
    """Validate ``slot_cap`` and return ``s_max`` (no-op on process globals in v0.1)."""
    return s_max_for_slot_cap(validate_slot_cap(slot_cap))


def patch_fastsc_stream(stream: Any, slot_cap: int) -> int:
    """Validate ``slot_cap`` and update ``stream.slot_cap`` / ``EDGES`` / ``RaggedTable`` if present."""
    cap = validate_slot_cap(slot_cap)
    if stream is not None:
        if hasattr(stream, "slot_cap"):
            stream.slot_cap = cap
        if hasattr(stream, "EDGES"):
            stream.EDGES = length_edges_for_slot_cap(cap)
        if hasattr(stream, "RaggedTable"):
            orig_cls = getattr(stream, "_orig_RaggedTable", stream.RaggedTable)
            stream._orig_RaggedTable = orig_cls

            def _wrapped_rt(d: Any, dev: Any, M: int | None = None, *args: Any, **kwargs: Any) -> Any:
                eff_m = cap if M is None else int(M)
                if isinstance(d, Mapping) and "n" in d and torch.is_tensor(d["n"]) and d["n"].numel() > 0:
                    max_n = int(d["n"].max().item())
                    if max_n > eff_m:
                        raise ValueError(f"RaggedTable event length {max_n} exceeds slot_cap={eff_m}")
                return orig_cls(d, dev, eff_m, *args, **kwargs)

            stream.RaggedTable = _wrapped_rt
    return cap


def install_k_data_slot_cap(slot_cap: int) -> int:
    """Validate ``slot_cap`` (no-op in v0.1; K91 geometry is width-polymorphic per call)."""
    return validate_slot_cap(slot_cap)


def install_k_model_slot_cap(model: Any, slot_cap: int) -> Any:
    """Ensure ``model`` has ``slot_cap`` capacity (no dynamic class mutation in v0.1)."""
    cap = validate_slot_cap(slot_cap)
    extend_k_capacity(model, cap)
    return model


mask128 = SimpleNamespace(
    from_ints=mask128_from_ints,
    to_ints=mask128_to_ints,
    zeros=mask128_zeros,
    w2=mask128_w2,
    bit=mask128_bit,
    low=mask128_low,
    range=mask128_range,
    range_mask=mask128_range,
    test=mask128_test,
    unpack=mask128_unpack,
    pack=mask128_pack,
    any=mask128_any,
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


__all__ = [
    "DEFAULT_SLOT_CAP",
    "SUPPORTED_SLOT_CAPS",
    "MultiChannelTwoLevelFusedSupport",
    "TwoLevelCompletionTable",
    "mask128",
    "_build_q_sparse_tables",
    "_extend_embedding_zero_pad",
    "bit64",
    "build_two_level_completion_dict",
    "configure_c_slot_cap",
    "count_cap_out_of_scope",
    "dense_completion_layers",
    "extend_c_capacity",
    "extend_k_capacity",
    "get_two_level_completion_table",
    "install_k_data_slot_cap",
    "install_k_model_slot_cap",
    "is_mask128",
    "length_edges_for_slot_cap",
    "lmax76_for_slot_cap",
    "lmax_for_slot_cap",
    "low_mask64",
    "mask128_any",
    "mask128_bit",
    "mask128_bits_to_mask",
    "mask128_first_slot_np",
    "mask128_from_ints",
    "mask128_low",
    "mask128_lowest",
    "mask128_masked_sum",
    "mask128_or_reduce",
    "mask128_pack",
    "mask128_popcount",
    "mask128_range",
    "mask128_shl",
    "mask128_sidecar_words_np",
    "mask128_span_gaps",
    "mask128_sum_m",
    "mask128_sum_p",
    "mask128_test",
    "mask128_to_int_np",
    "mask128_to_ints",
    "mask128_unpack",
    "mask128_w2",
    "mask128_words_np",
    "mask128_zeros",
    "pad_event_slots_to_cap",
    "patch_fastsc_stream",
    "popcount64",
    "range_mask64",
    "residual_window_for_slot_cap",
    "resolve_slot_cap",
    "s_max_for_slot_cap",
    "span_gaps64",
    "upcast_ema_state_dict",
    "upcast_slot_cap_state_dict",
    "uses_mask128",
    "validate_slot_cap",
]
