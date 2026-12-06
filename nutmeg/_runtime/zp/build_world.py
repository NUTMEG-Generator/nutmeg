"""UQ front E: G4 training rows from ANY registered world's H5 v2 shard. New file; test46 build_ar.py is imported read-only.

Same cuts and conversion as build_ar.make_rows (energy window [0.2, 8.999999] and E0 < 9 GeV, flag cuts, target / closure /
ledger, round trip, BRC prefilter, decode), with three differences, all recorded in the receipt:
  1. the tune-A file-name guard is replaced by the world registry: the shard must belong to the world it is built for;
  2. the raw per-event weight is read from the column the world declares (`metadata/wght` for NUISANCE and the flat-E GENIE
     banks) and stored as `zp_raw_weight` beside the bank reader's `weight` (left as it is);
  3. events whose species fall outside the frozen catalog are SKIPPED per event (counted as species_cut) instead of failing
     the whole shard; the species list and counts of skipped events go to the receipt.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

T46 = os.environ.get('SC_T46', '${NUTMEG_WORK_DIR:-/tmp/nutmeg}/runs/test46_scaling_speed')


def _ar():
    if T46 not in sys.path:
        sys.path.insert(0, T46)
    import build_ar
    return build_ar


def catalog_pdgs(E):
    return set(int(x) for x in E['m'].catalog.pdg.tolist())


def _targets_skip(A, stats):
    """build_ar._build_targets_safe with an unknown identity DROPPED per event (bisection) instead of fatal; counted."""
    import numpy as np

    def f(E, raw):
        n = len(raw['initial_p4'])
        try:
            t = E['tp'].build_targets(raw)
            ns = t.get('nuclear_support_valid')
            if ns is not None and not bool(ns.all()):        # foreign data outside the frozen nuclear support: drop + count
                stats['support_cut'] = stats.get('support_cut', 0) + int((~ns).sum())
                keep = ns.nonzero().flatten()
                if not len(keep):
                    return None, np.arange(0), 0
                t = {k: (v[keep] if torch.is_tensor(v) and v.dim() and len(v) == n else v) for k, v in t.items()}
                return t, keep.numpy(), 0
            return t, np.arange(n), 0
        except (ValueError, KeyError) as exc:
            if n == 1:
                msg = str(exc)
                if 'unsupported full-event identity' in msg:
                    stats['identity_cut'] = stats.get('identity_cut', 0) + 1
                    code = msg.split('PDG=')[1].split(',')[0] if 'PDG=' in msg else msg[:40]
                    stats['identity_skipped'][code] = stats['identity_skipped'].get(code, 0) + 1
                    return None, np.arange(0), 0
                return None, np.arange(0), 1
            h = n // 2
            a = f(E, A.sub(raw, slice(0, h)))
            b = f(E, A.sub(raw, slice(h, n)))
            parts = [(t, k + o) for (t, k, _), o in ((a, 0), (b, h)) if t is not None and len(k)]
            if not parts:
                return None, np.arange(0), a[2] + b[2]
            t = {k: torch.cat([p[0][k] for p in parts]) if torch.is_tensor(parts[0][0][k]) else parts[0][0][k] for k in parts[0][0]}
            return t, np.concatenate([p[1] for p in parts]), a[2] + b[2]
    return f


def make_rows(path, world_tag, weight_col='metadata/wght', start=0, stop=None, chunk=16384, rows_idx=None, skip_identity=True,
              harmonise=(), seed=20261122, split='train', rsmear=None, e0_col=False, rsmear_version=2):
    """One H5 train shard window -> (padded AR table dict incl. zp_raw_weight, receipt). rows_idx: explicit row indices.
    skip_identity: events with an identity outside the builder's frozen catalog are dropped and counted (identity_cut).
    rsmear: None (default; this code path unchanged) or (sigma_GeV, variant): M2's residual-nucleus smear (zp.rsmear.smear_raw),
    applied after harmonisation, keyed by (seed, variant, salt(world, file), source_row_id); rsmear-v2 exempts intact-target
    rows (zp/rsmear.py). e0_col: also store zp_E0 = the H5 (pre-smear) beam energy per row (M2: the s term's grid cell and the
    smear receipts use it). Both default off: the M1 call is unchanged."""
    A = _ar()
    E = A.env(os.environ.get('SC_BUILD_DEV', 'cpu'))
    import h5py
    key = (path, weight_col, split)
    if key not in E['banks']:
        E['banks'][key] = E['Bank'](path, split, weight_dataset=weight_col)   # bank `weight` = the declared column
    bank = E['banks'][key]
    stop = bank.rows if stop is None else stop
    idx_all = np.arange(start, stop) if rows_idx is None else np.asarray(rows_idx)
    with h5py.File(path, 'r') as f:
        g = f[split]
        energy = g['initial_p4'][:, 0, 0][idx_all] if rows_idx is not None else g['initial_p4'][start:stop, 0, 0]
        wcol = g[weight_col][:] if weight_col else None
        wraw = (wcol[idx_all] if wcol is not None else np.ones(len(idx_all)))
    low, high = E['m'].energy_bounds
    venergy = np.isfinite(energy) & (energy >= low) & (energy <= high) & (energy < A.E_MAX)
    stats = dict(world=world_tag, source=path, weight_col=weight_col, rows_in=int(len(idx_all)), energy_kept=int(venergy.sum()),
                 species_cut=0, species_skipped={}, flag_cut=0, build_exception=0, target_cut=0, roundtrip_cut=0, brc_cut=0,
                 decode_cut=0, identity_cut=0, identity_skipped={}, support_cut=0)
    orig = A._build_targets_safe
    if skip_identity:
        A._build_targets_safe = _targets_skip(A, stats)     # in-process only; the frozen file is unchanged
    known = catalog_pdgs(E)
    tabs = []
    sel = idx_all[venergy]
    wsel = wraw[venergy]
    for s in range(0, len(sel), chunk):
        ids = sel[s:s + chunk]
        try:
            raw = bank.read(ids)
        except Exception as exc:                                      # an unknown species inside this chunk: go per event
            raw = None
            stats.setdefault('chunk_read_errors', []).append(str(exc)[:200])
        if raw is None:
            continue
        if harmonise:
            raw = _harmonise(raw, harmonise, seed, stats, E)
            if raw is None:
                continue
        if rsmear is not None and float(rsmear[0]) > 0:
            from .rsmear import smear_raw
            from .rsmear import salt_of
            raw = smear_raw(raw, float(rsmear[0]), seed, int(rsmear[1]), stats, salt=salt_of(world_tag, os.path.basename(path)),
                            version=int(rsmear_version))
        raw = _skip_unknown(raw, known, stats)
        if raw is None:
            continue
        E['m'].catalog.nuclear_support.validate_initial(raw)
        t = A.convert_rows(E, raw, stats)
        if t is not None:
            # zp_raw_weight joined by source_row_id (the H5 row index)
            pos = {int(r): i for i, r in enumerate(sel)}
            t['zp_raw_weight'] = torch.tensor([float(wsel[pos[int(r)]]) for r in t['source_row_id'].tolist()], dtype=torch.float64)
            if e0_col:
                esel = energy[venergy]
                t['zp_E0'] = torch.tensor([float(esel[pos[int(r)]]) for r in t['source_row_id'].tolist()], dtype=torch.float64)
            tabs.append(t)
    A._build_targets_safe = orig
    if not tabs:
        stats.update(rows_out=0)
        return None, stats
    tab = {k: torch.cat([x[k] for x in tabs]) for k in tabs[0]}
    e0 = tab['initial_p4'][:, 0, 0]
    stats.update(rows_out=len(e0), max_E0=float(e0.max()), min_E0=float(e0.min()), rows_9_10=int(((e0 >= 9) & (e0 < 10)).sum()))
    assert stats['rows_9_10'] == 0 and stats['max_E0'] < 9.0, 'energy exclusion violated'
    return tab, stats


def g4_masses(E):
    """{pdg: mass} of the frozen catalog's particle (role 0) entries."""
    cat = E['m'].catalog
    return {int(p): float(m) for p, r, m in zip(cat.pdg.tolist(), cat.role.tolist(), cat.reference_mass.tolist())
            if r == 0 and abs(int(p)) < 1000000000}


def _harmonise(raw, rules, seed, stats, E):
    from . import harmonise as H
    cols = ('final_pdg', 'final_p4', 'final_mask', 'initial_p4', 'source_row_id', 'remnant_A')
    ev = {k: raw[k].numpy() for k in cols}
    out, keep, rec = H.harmonise(ev, rules, seed=seed, masses={**H.MASS, **g4_masses(E)})
    h = stats.setdefault('harmonise', dict(version=H.VERSION, rules=sorted(rules), events=0, dropped=0, parts=[]))
    h['events'] += rec['events']; h['dropped'] += int((~keep).sum()); h['parts'].append({k: v for k, v in rec.items() if k not in ('version', 'rules')})
    raw = dict(raw)
    raw['final_pdg'] = torch.from_numpy(out['final_pdg']); raw['final_p4'] = torch.from_numpy(out['final_p4'])
    raw['final_mask'] = torch.from_numpy(out['final_mask'])
    if any(str(r).startswith('removal_shift_') for r in rules):
        # test rule only (existing rules unchanged): the shifted nucleon's 3-momentum change is absorbed by the remnant, so the
        # stored remnant 3-momentum and any stored final_p3 follow the new final_p4 (momentum closure as before)
        p_old = ev['final_p4'][..., 1:] * ev['final_mask'][..., None]
        p_new = out['final_p4'][..., 1:] * out['final_mask'][..., None]
        if 'remnant_p3' in raw:
            raw['remnant_p3'] = raw['remnant_p3'] + torch.from_numpy((p_old.sum(1) - p_new.sum(1))).to(raw['remnant_p3'].dtype)
        if 'final_p3' in raw:
            raw['final_p3'] = torch.from_numpy(out['final_p4'][..., 1:]).to(raw['final_p3'].dtype)
    if keep.all():
        return raw
    idx = np.flatnonzero(keep)
    if not len(idx):
        return None
    n = len(keep)
    return {k: (v[idx] if torch.is_tensor(v) and v.dim() and len(v) == n else v) for k, v in raw.items()}


def _skip_unknown(raw, known, stats):
    """Drop rows whose final-state PDGs are outside the catalog (if the bank reader exposes per-slot PDGs)."""
    key = next((k for k in ('pdg', 'final_pdg', 'particle_pdg') if k in raw), None)
    if key is None:
        return raw
    pdg = raw[key]
    mask = raw.get('slot_mask', torch.ones_like(pdg, dtype=torch.bool)).bool()
    flat = pdg[mask].tolist()
    bad_codes = sorted(set(int(x) for x in flat) - known)
    if not bad_codes:
        return raw
    bad = torch.zeros(len(pdg), dtype=torch.bool)
    for c in bad_codes:
        hit = ((pdg == c) & mask).any(1)
        stats['species_skipped'][str(c)] = stats['species_skipped'].get(str(c), 0) + int(hit.sum())
        bad |= hit
    stats['species_cut'] += int(bad.sum())
    keep = (~bad).nonzero().flatten()
    if not len(keep):
        return None
    n = len(pdg)
    return {k: (v[keep] if torch.is_tensor(v) and v.dim() and len(v) == n else v) for k, v in raw.items()}
