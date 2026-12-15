"""Multi-channel M2 shard planner, stratified builder, GiBUU replicator, and Hold-Out-GiBUU stripper.

Public facade over ``builder_rates``, ``builder_flux_rates``, ``builder_discovery``,
``builder_plan``, ``builder_encode``, and ``builder_shards`` with zero ``_runtime`` imports.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .builder_discovery import (  # noqa: F401
    _analytic_inv_e_flux_block,
    _bank_has_channel,
    _exp_flux_block,
    _find_exp_bank,
    _find_first_h5_glob,
    _find_unseen_exp_banks,
    _mono_grid_block,
    _resolve_plan_energy_bounds,
    _sample_observed_initial_pdgs,
)
from .builder_encode import (  # noqa: F401
    HIGH_E_BRC_ROUNDTRIP_ABS_TOL,
    HIGH_E_BRC_ROUNDTRIP_REL_TOL,
    HIGH_E_SHELL_REL_TOL,
    _classify_open_window_multichan,
    _filter_rows_for_channel_and_forbidden,
    _set_attr_safe,
    _unique_nuclear_supports,
    _with_effective_residual_last,
    convert_rows_pack,
    encode_h5_window_multichan,
    make_rows_pack,
    open_env_multichan,
)
from .builder_flux_rates import (  # noqa: F401
    _extract_calibrated_histogram_flux_sigma,
    audit_high_e_rate_coverage,
    stamp_world_abs_rate_metadata,
)
from .builder_plan import (  # noqa: F401
    make_multichan_plan,
    make_registry_from_plan,
)
from .builder_rates import *  # noqa: F401, F403
from .builder_rates import (  # noqa: F401
    _GEV2_TO_1E38,
    _attach_grid_abs_rate_targets,
    _extract_calibrated_flux_bank_rate,
    _extract_flat_bank_abs_rate,
    _parse_h5_rate_flux_spec,
    _read_one_h5_sf,
    _read_src_files,
)
from .builder_shards import (  # noqa: F401
    MultiChanWorldSource,
    _attach_zp_columns,
    _hash_u64,
    _save_ragged_and_parser_input,
    build_channel_shards,
    finalize_cell_weights_and_receipt,
)
from .data.packing import _OPEN_ENV_CACHE as _EXT_ENV_CACHE  # noqa: F401


def _slice_ragged_dict(d: dict, keep: torch.Tensor, new_plan_sha: str | None = None) -> dict:
    """Vectorized exact row slicing for build_ar.to_ragged dicts."""
    n_before = int(len(keep))
    n_after = int(keep.sum())
    keep_np = keep.numpy()
    off = d["off"].long()
    lens = off[1:] - off[:-1]
    row_idx = keep.nonzero().flatten()
    flat_keep = np.repeat(keep_np, lens.numpy())
    flat_idx = torch.from_numpy(np.flatnonzero(flat_keep))
    new_off = torch.zeros(n_after + 1, dtype=off.dtype)
    if n_after:
        new_off[1:] = lens[row_idx].cumsum(0)
    n_flat = int(off[-1])
    flat_keys = frozenset({"classes", "modes", "variable", "fixed_mass", "fixed_mass64", "mass_lower", "reference", "p", "p4", "slot_mask"})
    nd = {}
    for k, v in d.items():
        if k == "meta":
            m = dict(v)
            m["rows"] = n_after
            m["gibuu_stripped"] = n_before - n_after
            if new_plan_sha is not None:
                m["plan_sha256"] = new_plan_sha
            nd[k] = m
        elif k == "off":
            nd[k] = new_off
        elif torch.is_tensor(v) and v.ndim > 0:
            if k in flat_keys and v.shape[0] == n_flat:
                nd[k] = v[flat_idx]
            elif v.shape[0] == n_before:
                nd[k] = v[row_idx]
            elif v.shape[0] == n_flat:
                nd[k] = v[flat_idx]
            else:
                nd[k] = v
        else:
            nd[k] = v
    return nd


def strip_gibuu_dataset(src_dir: str | Path, dst_dir: str | Path) -> dict[str, Any]:
    """Create the matched Hold-Out-GiBUU dataset by stripping all GiBUU rows from src_dir shards & parser_inputs.

    After this completes, run `zp.prod65_mixed <dst_dir>/parser_inputs <dst_dir>/parse <workers>`
    so parse61 and s0p CSR sidecars match the stripped train shards identically!
    Val shards retain GiBUU rows so validation continuously measures zero-shot GiBUU NLL.
    """
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    plan = json.loads((src_dir / "plan.json").read_text())
    gibuu_wis = {wi for wi, w in enumerate(plan["worlds"]) if w["name"] == "GiBUU"}
    if not gibuu_wis:
        raise ValueError("Source plan contains no GiBUU worlds")

    new_plan = json.loads(json.dumps(plan))
    new_plan["holdout_gibuu"] = True
    for wi, w in enumerate(new_plan["worlds"]):
        if wi in gibuu_wis:
            w["held_out"] = True
            w["share"] = 0.0
            if "has_abs_rate" in w:
                stamp_world_abs_rate_metadata(w, inspect_h5=False)
    for ch in new_plan["channels"]:
        cw = [w for w in new_plan["worlds"] if w["channel"] == ch]
        tot = sum(w["share"] for w in cw if not w["held_out"])
        for w in cw:
            if not w["held_out"]:
                w["share"] = w["share"] / tot
        new_plan["channels"][ch]["active_worlds"] = [w["tag"] for w in cw if not w["held_out"]]
        new_plan["channels"][ch]["held_out_worlds"] = [w["tag"] for w in cw if w["held_out"]]
    new_plan["plan_sha256"] = hashlib.sha256(json.dumps(new_plan, sort_keys=True).encode()).hexdigest()

    (dst_dir / "shards").mkdir(parents=True, exist_ok=True)
    (dst_dir / "parser_inputs").mkdir(parents=True, exist_ok=True)
    (dst_dir / "parse").mkdir(parents=True, exist_ok=True)
    (dst_dir / "plan.json").write_text(json.dumps(new_plan, indent=1) + "\n")
    if (src_dir / "parse" / "proxy_class.pt").exists():
        shutil.copy2(src_dir / "parse" / "proxy_class.pt", dst_dir / "parse" / "proxy_class.pt")

    stripped_rows = 0
    kept_rows = 0
    gibuu_t = torch.tensor(sorted(gibuu_wis), dtype=torch.int64)

    # Copy all val shards & val parser_inputs unchanged (keep GiBUU val rows for zero-shot tracking!)
    for pt in sorted((src_dir / "shards").glob("ar_mix_*_val_*.pt")):
        shutil.copy2(pt, dst_dir / "shards" / pt.name)
        p_in = src_dir / "parser_inputs" / pt.name
        if p_in.exists():
            shutil.copy2(p_in, dst_dir / "parser_inputs" / pt.name)

    # Strip GiBUU rows from every train shard AND matching parser_inputs file in lockstep
    for pt in sorted((src_dir / "shards").glob("ar_mix_*_train_*.pt")):
        d = torch.load(pt, map_location="cpu", weights_only=False)
        zw = d["zp_world"]
        keep = ~torch.isin(zw, gibuu_t)
        n_before = len(zw)
        n_after = int(keep.sum())
        stripped_rows += n_before - n_after
        kept_rows += n_after

        dst_pt = dst_dir / "shards" / pt.name
        dst_pin = dst_dir / "parser_inputs" / pt.name
        src_pin = src_dir / "parser_inputs" / pt.name
        if n_after == n_before:
            shutil.copy2(pt, dst_pt)
            if src_pin.exists():
                shutil.copy2(src_pin, dst_pin)
        else:
            nd = _slice_ragged_dict(d, keep, new_plan_sha=new_plan["plan_sha256"])
            assert not bool(torch.isin(nd["zp_world"], gibuu_t).any()), "GiBUU leak detected!"
            tmp = dst_pt.with_suffix(".pt.partial")
            torch.save(nd, tmp)
            tmp.replace(dst_pt)
            if src_pin.exists():
                pd = torch.load(src_pin, map_location="cpu", weights_only=False)
                npd = _slice_ragged_dict(pd, keep)
                ptmp = dst_pin.with_suffix(".pt.partial")
                torch.save(npd, ptmp)
                ptmp.replace(dst_pin)

    receipt = finalize_cell_weights_and_receipt(dst_dir, new_plan)
    receipt["gibuu_rows_stripped"] = int(stripped_rows)
    receipt["non_gibuu_rows_kept"] = int(kept_rows)
    (dst_dir / "m2_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt
