"""H5 v2 window filtering and native multi-channel packing (zero ``_runtime``)."""
from __future__ import annotations

import math
from collections import Counter
from contextlib import ExitStack
from typing import Any
from unittest.mock import patch

import h5py
import numpy as np
import torch

from .builder_rates import HIGH_E_NEXTLEG_MAX_E_HI
from .channels import (
    DEFAULT_E_HI,
    DEFAULT_E_LO,
    FORBIDDEN_PDGS,
    TARGET_INFO,
    lepton_family_codes,
    resolve_energy_support,
)
from .data.packing import (
    HIGH_E_BRC_ROUNDTRIP_ABS_TOL,  # noqa: F401
    HIGH_E_BRC_ROUNDTRIP_REL_TOL,  # noqa: F401
    HIGH_E_SHELL_REL_TOL,  # noqa: F401
    convert_rows_pack,  # noqa: F401
    make_rows_pack,
    open_env_multichan,
)
from .slot_cap import (
    DEFAULT_SLOT_CAP,
    count_cap_out_of_scope,
    pad_event_slots_to_cap,
    validate_slot_cap,
)

_MISSING_ATTR = object()

def _classify_open_window_multichan(
    path: str,
    start: int,
    stop: int | None,
    ext,
    split: str = "train",
    *,
    e_lo: float = DEFAULT_E_LO,
    e_hi: float = DEFAULT_E_HI,
    allow_high_e_beyond_9_gev: bool = False,
) -> tuple[dict[str, int], dict[str, int], np.ndarray]:
    """Classify rows in [start, stop) over ``[e_lo, e_hi)`` needing the extended open-remnant catalog.

    Replaces ``zp.build_open.classify_window`` (which hardcodes ``e >= 0.2``) and includes both
    ``A > 1`` open-catalog remnants (``c >= open_legacy_count``) and ``A == 1`` light residuals
    (n=2112, p=2212) cleanly down to configurable ``e_lo`` (e.g., ``0.11 GeV``) and optionally
    above ``9.0 GeV`` when ``allow_high_e_beyond_9_gev=True``.
    """
    from nutmeg.data.nuclear_pdg import ion_pdg_code_from_AZ

    legacy_n = int(ext.open_legacy_count)
    with h5py.File(path, "r") as f:
        g = f[split]
        stop = len(g["initial_p4"]) if stop is None else int(stop)
        e = g["initial_p4"][start:stop, 0, 0]
        a_arr = g["remnant_A"][start:stop]
        z_arr = g["remnant_Z"][start:stop]
        p_arr = g["remnant_present"][start:stop]
    if allow_high_e_beyond_9_gev:
        inw = np.isfinite(e) & (e >= float(e_lo)) & (e < float(e_hi))
    else:
        hi_cap = min(float(e_hi), 9.0)
        inw = np.isfinite(e) & (e >= float(e_lo)) & (e <= min(hi_cap - 1e-6, 8.999999)) & (e < hi_cap)
    out: Counter = Counter()
    by: Counter = Counter()
    idx: list[int] = []
    for i in np.flatnonzero(inw).tolist():
        a, z, p = int(a_arr[i]), int(z_arr[i]), bool(p_arr[i])
        if not p:
            out["no_remnant"] += 1
            continue
        if a == 1:
            if z in (0, 1):
                pdg = 2112 if z == 0 else 2212
                out["open"] += 1
                by[str(pdg)] += 1
                idx.append(start + i)
            else:
                out["outside_open"] += 1
            continue
        c = ext.index.get((ion_pdg_code_from_AZ(a, z), 2))
        if c is None:
            out["outside_open"] += 1
        elif c < legacy_n:
            out["stock"] += 1
        else:
            out["open"] += 1
            by[str(ion_pdg_code_from_AZ(a, z))] += 1
            idx.append(start + i)
    return dict(out), dict(by.most_common()), np.asarray(idx, dtype=np.int64)


def _with_effective_residual_last(original):
    def pack(classes, catalog):
        stock_order = original(classes, catalog)
        residual = catalog.role[classes] == 2
        category = torch.where(classes == 0, 2, residual.long())
        residual_order = torch.argsort(category, dim=1, stable=True)
        return torch.where(residual.any(1, keepdim=True), residual_order, stock_order)

    return pack


def _filter_rows_for_channel_and_forbidden(
    path: str,
    split: str,
    start: int,
    stop: int,
    proj: int,
    tgt: int,
    *,
    e_lo: float = DEFAULT_E_LO,
    e_hi: float = DEFAULT_E_HI,
    slot_cap: int = DEFAULT_SLOT_CAP,
    allow_high_e_beyond_9_gev: bool = False,
    return_cap_stats: bool = False,
):
    """Return H5 row indices in [start, stop) matching (proj, tgt), E in [e_lo, e_hi), slot_cap, and ZERO forbidden PDGs."""
    cap = validate_slot_cap(slot_cap)
    if allow_high_e_beyond_9_gev:
        e_lo_f, e_hi_f = float(e_lo), float(e_hi)
        if not (math.isfinite(e_lo_f) and math.isfinite(e_hi_f) and 0.0 < e_lo_f < e_hi_f <= HIGH_E_NEXTLEG_MAX_E_HI + 1e-12):
            raise ValueError(f"Invalid high-E support bounds: ({e_lo_f}, {e_hi_f})")
    else:
        e_lo_f, e_hi_f = resolve_energy_support(None, default_e_lo=e_lo, default_e_hi=e_hi)
    with h5py.File(path, "r") as f:
        g = f[split]
        ipdg = g["initial_pdg"][start:stop]
        e = g["initial_p4"][start:stop, 0, 0]
        keep = (ipdg[:, 0] == proj) & (ipdg[:, 1] == tgt) & np.isfinite(e) & (e >= e_lo_f) & (e < e_hi_f)
        sel = np.flatnonzero(keep)
        if len(sel) == 0:
            empty = np.empty(0, dtype=np.int64)
            return (empty, 0, 0) if return_cap_stats else (empty, 0)
        lo, hi = int(sel[0]), int(sel[-1]) + 1
        rel = sel - lo
        fpdg = g["final_pdg"][start + lo : start + hi][rel]
        fmask = g["final_mask"][start + lo : start + hi][rel].astype(bool)
        r_pres = g["remnant_present"][start + lo : start + hi][rel].astype(bool) if "remnant_present" in g else None
        r_z = g["remnant_Z"][start + lo : start + hi][rel] if "remnant_Z" in g else None

    forbidden = np.zeros(len(sel), dtype=bool)
    for bad_pdg in FORBIDDEN_PDGS:
        forbidden |= ((fpdg == bad_pdg) & fmask).any(axis=1)
    # Also guard pseudo-remnant A=1, Z=-1 (999990010) in remnant_A/Z columns
    if r_pres is not None and r_z is not None:
        forbidden |= r_pres & (r_z < 0)
    n_forb = int(forbidden.sum())

    over_cap, _ = count_cap_out_of_scope({"final_mask": fmask, "remnant_present": r_pres}, cap)
    cap_oos_mask = over_cap & ~forbidden
    n_cap_oos = int(cap_oos_mask.sum())

    idx = start + sel[~forbidden & ~over_cap]
    if return_cap_stats:
        return idx.astype(np.int64), n_forb, n_cap_oos
    return idx.astype(np.int64), n_forb


_EXT_ENV_CACHE: dict[tuple[int, int], tuple[dict, dict]] = {}


def _set_attr_safe(obj: Any, attr: str, value: Any) -> None:
    try:
        setattr(obj, attr, value)
    except (AttributeError, TypeError):
        object.__setattr__(obj, attr, value)


def _unique_nuclear_supports(*envs: dict) -> list[Any]:
    """Return unique non-None ``catalog.nuclear_support`` objects across stock/ext builder envs."""
    supports: list[Any] = []
    seen: set[int] = set()
    for env in envs:
        if not isinstance(env, dict):
            continue
        for key in ("m", "tp"):
            holder = env.get(key)
            cat = getattr(holder, "catalog", None) if holder is not None else None
            sup = getattr(cat, "nuclear_support", None) if cat is not None else None
            if sup is not None and id(sup) not in seen:
                seen.add(id(sup))
                supports.append(sup)
    return supports


def encode_h5_window_multichan(
    path: str,
    world_tag: str,
    *,
    projectile: int,
    target: int,
    unified_catalog: dict,
    weight_col: str = "metadata/wght",
    start: int = 0,
    stop: int | None = None,
    harmonise: tuple[str, ...] = (),
    split: str = "train",
    e_lo: float = DEFAULT_E_LO,
    e_hi: float = DEFAULT_E_HI,
    slot_cap: int = DEFAULT_SLOT_CAP,
    allow_high_e_beyond_9_gev: bool = False,
) -> tuple[dict | None, dict]:
    """Encode an H5 [start, stop) window for any (projectile, target) with forbidden-PDG, target & slot_cap filter."""
    from nutmeg.data import full_event_cm_preparation as prep

    cap = validate_slot_cap(slot_cap)
    if allow_high_e_beyond_9_gev:
        e_lo_f, e_hi_f = float(e_lo), float(e_hi)
        if not (math.isfinite(e_lo_f) and math.isfinite(e_hi_f) and 0.0 < e_lo_f < e_hi_f <= HIGH_E_NEXTLEG_MAX_E_HI + 1e-12):
            raise ValueError(f"Invalid high-E support bounds: ({e_lo_f}, {e_hi_f})")
    else:
        e_lo_f, e_hi_f = resolve_energy_support(None, default_e_lo=e_lo, default_e_hi=e_hi)
    spec = TARGET_INFO[int(target)]
    with h5py.File(path, "r") as f:
        n_total = len(f[split]["initial_p4"])
    stop = n_total if stop is None else min(n_total, int(stop))
    if start >= stop:
        return None, dict(rows_out=0, forbidden_cut=0, cap_out_of_scope=0, slot_cap=cap)

    sel_idx, n_forb, n_cap_oos = _filter_rows_for_channel_and_forbidden(
        path,
        split,
        start,
        stop,
        projectile,
        target,
        e_lo=e_lo_f,
        e_hi=e_hi_f,
        slot_cap=cap,
        allow_high_e_beyond_9_gev=allow_high_e_beyond_9_gev,
        return_cap_stats=True,
    )
    if len(sel_idx) == 0:
        return None, dict(rows_out=0, forbidden_cut=n_forb, cap_out_of_scope=n_cap_oos, slot_cap=cap)

    stock, ext = open_env_multichan(unified_catalog, slot_cap=cap)
    supports = _unique_nuclear_supports(stock, ext)
    saved_supports = [
        (
            sup,
            (
                sup.projectile_pdg,
                sup.target_pdg,
                sup.A,
                sup.mass,
                getattr(sup, "energy_min", _MISSING_ATTR),
                getattr(sup, "energy_max", _MISSING_ATTR),
            ),
        )
        for sup in supports
    ]
    saved_eb = getattr(stock["m"], "energy_bounds", (DEFAULT_E_LO, 8.999999))
    try:
        for sup, (_, _, _, _, orig_emin, orig_emax) in saved_supports:
            _set_attr_safe(sup, "projectile_pdg", int(projectile))
            _set_attr_safe(sup, "target_pdg", int(target))
            _set_attr_safe(sup, "A", int(spec.A))
            _set_attr_safe(sup, "mass", float(spec.mass))
            if orig_emin is not _MISSING_ATTR and orig_emin is not None and float(e_lo_f) < float(orig_emin):
                _set_attr_safe(sup, "energy_min", float(e_lo_f))
            if (
                allow_high_e_beyond_9_gev
                and orig_emax is not _MISSING_ATTR
                and orig_emax is not None
                and float(e_hi_f) > float(orig_emax)
            ):
                _set_attr_safe(sup, "energy_max", float(e_hi_f))
        # Override frozen stock["m"].energy_bounds (delegated by ext["m"] ModelView) so BW.make_rows admits [e_lo_f, e_hi_f).
        hi_bound = float(e_hi_f) - 1e-6 if allow_high_e_beyond_9_gev else min(float(e_hi_f) - 1e-6, 8.999999)
        stock["m"].energy_bounds = (float(e_lo_f), hi_bound)
        with ExitStack() as es:
            es.enter_context(patch.object(prep, "pack_order", _with_effective_residual_last(prep.pack_order)))
            # Pass 1: stock catalog on sel_idx (native nutmeg.m2.data.packing)
            tab_s, st_s = make_rows_pack(
                stock,
                path,
                world_tag,
                weight_col=weight_col,
                start=start,
                stop=stop,
                rows_idx=sel_idx,
                harmonise_rules=harmonise,
                split=split,
                e_lo=e_lo_f,
                e_hi=e_hi_f,
                e0_col=True,
                high_e=allow_high_e_beyond_9_gev,
            )
            # Pass 2: extended catalog on open-remnant rows AND any row containing final-state nu_e (PDG=12)
            tab_o, st_o = None, None
            oidx_parts = []
            if not spec.free:
                _, _, oidx_all = _classify_open_window_multichan(
                    path,
                    start,
                    stop,
                    ext["tp"].catalog,
                    split=split,
                    e_lo=e_lo_f,
                    e_hi=e_hi_f,
                    allow_high_e_beyond_9_gev=allow_high_e_beyond_9_gev,
                )
                if len(oidx_all):
                    oidx_parts.append(np.intersect1d(sel_idx, oidx_all))
            # Check for final-state PDG=12 (nu_e NC events, dropped by stock pass species_cut)
            with h5py.File(path, "r") as f:
                g = f[split]
                rel = sel_idx - start
                fpdg = g["final_pdg"][start:stop][rel]
                fmask = g["final_mask"][start:stop][rel].astype(bool)
                has_12 = ((fpdg == 12) & fmask).any(axis=1)
                if has_12.any():
                    oidx_parts.append(sel_idx[has_12])
            if oidx_parts:
                oidx = np.unique(np.concatenate(oidx_parts))
                # Exclude any row already built by pass 1 (defensive dedup)
                if tab_s is not None:
                    done_s = tab_s["source_row_id"].long().numpy()
                    oidx = np.setdiff1d(oidx, done_s)
                if len(oidx):
                    tab_o, st_o = make_rows_pack(
                        ext,
                        path,
                        world_tag,
                        weight_col=weight_col,
                        start=start,
                        stop=stop,
                        rows_idx=oidx,
                        harmonise_rules=harmonise,
                        split=split,
                        e_lo=e_lo_f,
                        e_hi=e_hi_f,
                        e0_col=True,
                        high_e=allow_high_e_beyond_9_gev,
                    )
    finally:
        for sup, (orig_proj, orig_tgt, orig_a, orig_mass, orig_emin, orig_emax) in saved_supports:
            _set_attr_safe(sup, "projectile_pdg", orig_proj)
            _set_attr_safe(sup, "target_pdg", orig_tgt)
            _set_attr_safe(sup, "A", orig_a)
            _set_attr_safe(sup, "mass", orig_mass)
            if orig_emin is not _MISSING_ATTR:
                _set_attr_safe(sup, "energy_min", orig_emin)
            if orig_emax is not _MISSING_ATTR:
                _set_attr_safe(sup, "energy_max", orig_emax)
        stock["m"].energy_bounds = saved_eb

    parts = [t for t in (tab_s, tab_o) if t is not None]
    if not parts:
        return None, dict(rows_out=0, forbidden_cut=n_forb, cap_out_of_scope=n_cap_oos, slot_cap=cap, stock=st_s, open=st_o)
    if len(parts) == 1:
        tab = parts[0]
    else:
        tab = {k: torch.cat([tab_s[k], tab_o[k]]) for k in tab_s}
        order = torch.argsort(tab["source_row_id"], stable=True)
        tab = {k: v[order] for k, v in tab.items()}

    # Seamlessly auto-pad legacy 32/33-slot tables up to slot_cap (64/120) or validate width.
    if cap > DEFAULT_SLOT_CAP and int(tab["slot_mask"].shape[1]) != cap:
        tab = pad_event_slots_to_cap(tab, cap)

    # Attach exact initial_pdg, initial_masses, initial_mask, lead/lep_ok/lep_slot (needed by MultiKinematicsContext + K91!).
    rids = tab["source_row_id"].long().numpy()
    with h5py.File(path, "r") as f:
        g = f[split]
        lo_i, hi_i = int(rids.min()), int(rids.max()) + 1
        rel = rids - lo_i
        ipdg = g["initial_pdg"][lo_i:hi_i][rel]
        imask = g["initial_mask"][lo_i:hi_i][rel] if "initial_mask" in g else np.ones((len(rids), 2), dtype=bool)
    tab = dict(tab)
    tab["initial_pdg"] = torch.from_numpy(ipdg.astype(np.int64))
    tab["initial_mask"] = torch.from_numpy(imask.astype(bool))
    ip4 = tab["initial_p4"].double()
    tab["initial_masses"] = (ip4[..., 0].square() - ip4[..., 1:].square().sum(-1)).clamp_min(0).sqrt().float()

    cls = tab["classes"].long()
    lep_codes = torch.tensor(lepton_family_codes(projectile), dtype=torch.long)
    lep = torch.isin(unified_catalog["pdg"][cls].abs(), lep_codes) & tab["slot_mask"].bool() & ~unified_catalog["nuc"][cls]
    tab["lead"] = lep[:, 0]
    tab["lep_ok"] = lep.sum(1) == 1
    tab["lep_slot"] = lep.long().argmax(1)

    e0 = tab["initial_p4"][:, 0, 0]
    if allow_high_e_beyond_9_gev:
        assert float(e0.max()) < float(e_hi_f) and float(e0.min()) >= float(e_lo_f) - 1e-6, (
            f"Energy support violated: [{e0.min()}, {e0.max()}] vs [{e_lo_f}, {e_hi_f})"
        )
    else:
        assert float(e0.max()) < float(e_hi_f) and float(e0.max()) < 9.0 and float(e0.min()) >= float(e_lo_f) - 1e-6, (
            f"Energy support violated: [{e0.min()}, {e0.max()}] vs [{e_lo_f}, {e_hi_f})"
        )
    detail = dict(
        rows_out=int(len(e0)),
        forbidden_cut=n_forb,
        cap_out_of_scope=n_cap_oos,
        slot_cap=cap,
        stock=st_s,
        open=st_o,
    )
    return tab, detail


# --------------------------------------------------------------------------- Stratified source & shard writer
