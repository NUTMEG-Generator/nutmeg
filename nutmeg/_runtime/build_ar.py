"""Big AR-table build (Test 47 data): H5 train shards -> compact ragged AR shards (fastsc.RaggedTable format).
  python build_ar.py WORKER NWORKERS OUTDIR [SHARD_GLOB]          worker loop: claims shards through OUTDIR/<stem>.lock (atomic
                                                                  O_EXCL create), skips finished ones; NWORKERS is informational
  python build_ar.py check H5 START STOP PART.pt                  equivalence vs an existing test29 prep part
One direct pass replaces the old chain (stream_prepare stage 1 -> t24.prep_part_rows -> prep29 assemble / decode_truth):
  * the stage-1 row cuts: projectile energy window [0.2, 8.999999] and E0 < 9 GeV (the standard 9-10 GeV exclusion,
    enforced on the actual rows), the four flag cuts, target valid / shell / closure / ledger, unsupported boundary,
    radial chart clip, decoder validity and round-trip tolerance (audit_vectorized's decisions); a nuclear-support
    counterexample stays fatal (never filtered);
  * the vectorised TargetPreparer (bitwise equal to build_targets per tests/test_full_event_cm_preparation.py);
  * t24's fail-closed BRC prefilter, the BRC targets and kmag (computed ONCE and reused, identical inputs), the stage-A
    scalar context, lepton flags, the train33 table dtypes, and decode_truth's exact BRC decode for p;
  * NOT done (unused by the AR tables): topology support, the neural-network context / identity forwards, block targets.
Held-out data: only the train split is read; source shards train_0060, train_0077 (the test21c val parts behind val.pt)
and train_0121 (Test 21 evaluation parts) are skipped entirely. The opened 131,072-row cohort comes from val_0000 (checked
by content), so it cannot overlap the train shards and needs no row exclusion here.
Output per shard: OUTDIR/ar_<stem>.pt (ragged; initial_properties replaced by a per-species table) + receipt .json."""
import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import torch

BANK = ('${NUTMEG_WORK_DIR:-/tmp/nutmeg}/data/current_gst_v2_recoilfix_003a446bd444_20261030/eos_project/numu_Ar40/'
        'G18_10a_02_11a/200to10000MeV_uniformE_uniform_0p2to10GeV_autopi0off_regen_20260615/'
        'h5_shards_1M_v2_coherent_recoil_fix_20260724/train')
E_MAX = 9.0                      # keep E0 < 9 GeV (the standard 9-10 GeV exclusion)
HELD_OUT = ('_train_0060.h5', '_train_0077.h5', '_train_0121.h5')
PKG = os.path.join(HERE, 'vendor')
_ENV = {}


def env(dev='cpu'):
    """Frozen V12 model (catalog / chart methods only; no network forward), TargetPreparer, BRC modules. Once per process."""
    if _ENV:
        return _ENV
    import importlib.util
    T33 = os.path.join(os.path.dirname(HERE), 'test33_speed')
    if T33 not in sys.path:
        sys.path.insert(0, T33)
    import t29
    from t29 import t21c
    import nutmeg.data as _gd  # noqa: F401  (the pinned test23 source tree)
    import nutmeg.data.h5_contract as _hc
    from pathlib import Path
    _hc.DEFAULT_CONTRACTS_ROOT = Path(os.environ.get('SC_CONTRACTS', '${NUTMEG_WORK_DIR:-/tmp/nutmeg}/repo/docs/h5_contracts'))
    for name, rel in (('nutmeg.data.full_event_cm_preparation', 'data/full_event_cm_preparation.py'),):
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(name, os.path.join(os.environ.get('SC_PKG', PKG), rel))
            mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod)
    from nutmeg.data.full_event_cm_preparation import TargetPreparer
    from nutmeg.data import full_event_cm_phase_space as geometry
    from nutmeg.data.full_event_cm_bank import FullEventCMBank, subset
    from nutmeg._runtime._brc import full_event_cm_brc as brc
    from nutmeg._runtime._brc import full_event_cm_peel as peel
    from nutmeg._runtime._brc.full_event_cm_brc_stage_a import brc_kmag
    from nutmeg._runtime._brc.full_event_cm_invariants_first import scalar_context
    m = t21c.build()
    assert getattr(m.generator, 'brc_node_rule', None) is None, 'pair-node rule present: brc_node_prepare would not be inert'
    _ENV.update(m=m, tp=TargetPreparer(m.catalog, m.capacity, m.topology_factorization, device=dev), geometry=geometry,
                Bank=FullEventCMBank, subset=subset, brc=brc, peel=peel, brc_kmag=brc_kmag, scalar_context=scalar_context,
                INIT_KEYS=t21c.INIT_KEYS, banks={})
    return _ENV


class Fatal(Exception):
    pass


def sub(d, idx):
    """Row selection of every row-indexed tensor (non-tensor / non-row entries kept as they are)."""
    n = None
    for v in d.values():
        if torch.is_tensor(v) and v.dim():
            n = v.shape[0]; break
    return {k: (v[idx] if torch.is_tensor(v) and v.dim() and v.shape[0] == n else v) for k, v in d.items()}


def _build_targets_safe(E, raw):
    """tp.build_targets on rows; on a ValueError / KeyError, bisect to drop only the offending rows (unknown identity and
    nuclear-support problems stay fatal). Returns (target, kept local indices, dropped count)."""
    tp, subset = E['tp'], sub
    n = len(raw['initial_p4'])
    try:
        return tp.build_targets(raw), np.arange(n), 0
    except (ValueError, KeyError) as exc:
        if 'unsupported full-event identity' in str(exc):
            raise Fatal(str(exc))
        if n == 1:
            return None, np.arange(0), 1
        h = n // 2
        a = _build_targets_safe(E, subset(raw, slice(0, h)))
        b = _build_targets_safe(E, subset(raw, slice(h, n)))
        parts = [(t, k + o) for (t, k, _), o in ((a, 0), (b, h)) if t is not None and len(k)]
        if not parts:
            return None, np.arange(0), a[2] + b[2]
        t = {k: torch.cat([p[0][k] for p in parts]) if torch.is_tensor(parts[0][0][k]) else parts[0][0][k] for k in parts[0][0]}
        return t, np.concatenate([p[1] for p in parts]), a[2] + b[2]


def convert_rows(E, raw, stats):
    """Raw bank rows (already energy-cut) -> AR table dict (train33 dtypes) for the eligible rows."""
    tp, geometry, subset, brc, peel, m = E['tp'], E['geometry'], sub, E['brc'], E['peel'], E['m']
    w = raw['event_loss_weight']
    bad = (raw['was_truncated'] | raw['remnant_mass_approximated'] | (raw['target_recoil_present'] & ~raw['target_recoil_matches_closure'])
           | ~torch.isfinite(w) | (w < 0))
    stats['flag_cut'] += int(bad.sum())
    ids = np.flatnonzero(~bad.numpy())
    if not len(ids):
        return None
    raw = subset(raw, ids)
    t, kept, ndrop = _build_targets_safe(E, raw)
    stats['build_exception'] += ndrop
    if t is None:
        return None
    raw = subset(raw, kept)
    if 'nuclear_support_valid' in t and not bool(t['nuclear_support_valid'].all()):
        raise Fatal('new nuclear support counterexample; never filter it')
    ok = t['valid'] & t['shell_valid'] & t['closure_valid'] & t['ledger_valid'] & ~t['unsupported_boundary'] & ~t['radial_clipped'].any(1)
    stats['target_cut'] += int((~ok).sum())
    t = subset(t, ok); raw = subset(raw, ok)
    if not len(raw['initial_p4']):
        return None
    d = tp.decode(t)
    tol = geometry.ABS_TOL + geometry.REL_TOL * t['p4'].abs()
    ok = d['valid'] & ((d['p4'] - t['p4']).abs() <= tol).all(-1).all(-1)
    stats['roundtrip_cut'] += int((~ok).sum())
    t = subset(t, ok); raw = subset(raw, ok)
    if not len(raw['initial_p4']):
        return None
    b = tp.prepare_initial(raw)
    # ---- t24 fail-closed BRC prefilter; the SAME projection / encoding then gives the BRC targets (brc.targets inlined)
    ref = m.catalog.reference_mass[t['classes']]
    proj = peel.project_truth(t['p4'], t['masses'], t['slot_mask'], t['P'], t['basis'])
    e = brc.encode(proj['p4_cm'], t['masses'], t['slot_mask'], proj['W'], t['fixed_mass'], t['mass_lower'], t['variable'], ref)
    ok = t['valid'] & e['valid'] & proj['converged']
    stats['brc_cut'] += int((~ok).sum())
    sel = ok.nonzero().flatten()
    t = subset(t, sel); b = subset(b, sel); ref = ref[sel]
    e = {k: (v[sel] if torch.is_tensor(v) and v.dim() and len(v) == len(ok) else v) for k, v in e.items()}
    if not len(sel):
        return None
    t = m.angular_masks(t['classes'], t)
    north = torch.zeros_like(e['direction']); north[..., 2] = 1
    dm = t['direction_mask'].to(e['direction'].device)
    radial = e['radial'].to(t['radial']).masked_fill(~t['radial_mask'], 0)
    direction = torch.where(dm[..., None], e['direction'], north).to(t['direction'])
    mass_coordinate = e['mass_coordinate'].to(t['mass_coordinate']).masked_fill(~t['mass_mask'], 0)
    r = torch.arange(len(sel))
    beam = b['initial_p4'][r, b['projectile_index']]
    kmag = E['brc_kmag'](beam, t['P'], t['W'])
    scal = E['scalar_context'](b['initial_p4'][r, b['projectile_index'], 0], t['W'])
    pdg = m.catalog.pdg[t['classes']].abs()
    role0 = m.catalog.role[t['classes']] == 0
    lep = ((pdg == 13) | (pdg == 14)) & t['slot_mask'].bool() & role0
    out = dict(**{k: b[k] for k in E['INIT_KEYS']},
               classes=t['classes'].to(torch.int16), modes=t['modes'].to(torch.int16), fixed_mass=t['fixed_mass'].float(),
               variable=t['variable'].bool(), slot_mask=t['slot_mask'].bool(), scalars=scal.float(),
               weight=b['event_loss_weight'].float(), lead=lep[:, 0], lep_ok=lep.sum(1) == 1, lep_slot=lep.long().argmax(1).to(torch.int8),
               fixed_mass64=t['fixed_mass'].double(), mass_lower=t['mass_lower'].double(), reference=ref.double(), kmag=kmag.double(),
               W=t['W'].double(), P=t['P'].double(), basis=t['basis'].double(), beam=beam.double(),
               source_row_id=b['source_row_id'].to(torch.int64))
    out['initial_species_id'] = out['initial_species_id'].to(torch.int32)
    out['projectile_index'] = out['projectile_index'].to(torch.int8)
    out['initial_masses'] = out['initial_masses'].float()
    # ---- decode_truth: exact BRC decode of the BRC truth coordinates (rows with an invalid decode dropped)
    dec = brc.decode(radial.double(), direction.double(), mass_coordinate.double(), out['fixed_mass64'], out['mass_lower'],
                     out['variable'], out['slot_mask'], out['P'], out['basis'], reference_mass=out['reference'])
    ok = dec['valid']
    stats['decode_cut'] += int((~ok).sum())
    out = {k: v[ok] for k, v in out.items()}
    out['p'] = dec['p4_cm'][ok]
    return out


def make_rows(path, start=0, stop=None, chunk=16384):
    """One H5 train shard (or a row window of it) -> (AR table dict, receipt)."""
    E = env(os.environ.get('SC_BUILD_DEV', 'cpu'))
    import h5py
    if path not in E['banks']:
        E['banks'][path] = E['Bank'](path, 'train')
    bank = E['banks'][path]
    stop = bank.rows if stop is None else stop
    with h5py.File(path, 'r') as f:
        energy = f['train/initial_p4'][start:stop, 0, 0]
        names = f['train/metadata/source_file'][start:stop]
    if any('numu_Ar40_G18_10a_02_11a_' not in str(x) for x in np.unique(names)):
        raise Fatal('training shard outside the qualified nuclear tune')
    low, high = E['m'].energy_bounds
    venergy = np.isfinite(energy) & (energy >= low) & (energy <= high) & (energy < E_MAX)
    stats = dict(rows_in=int(stop - start), energy_kept=int(venergy.sum()), flag_cut=0, build_exception=0, target_cut=0,
                 roundtrip_cut=0, brc_cut=0, decode_cut=0)
    tabs = []
    for s in range(start, stop, chunk):
        e_ = min(stop, s + chunk)
        loc = np.flatnonzero(venergy[s - start:e_ - start])
        if not len(loc):
            continue
        raw = E['subset'](bank.read(np.arange(s, e_)), loc)
        E['m'].catalog.nuclear_support.validate_initial(raw)
        t = convert_rows(E, raw, stats)
        if t is not None:
            tabs.append(t)
    tab = {k: torch.cat([x[k] for x in tabs]) for k in tabs[0]}
    e0 = tab['initial_p4'][:, 0, 0]
    stats.update(rows_out=len(e0), max_E0=float(e0.max()), min_E0=float(e0.min()), rows_9_10=int(((e0 >= 9) & (e0 < 10)).sum()),
                 low=float(low), high=float(high))
    assert stats['rows_9_10'] == 0 and stats['max_E0'] < 9.0, 'energy exclusion violated'
    return tab, stats


def to_ragged(tab):
    """Padded AR table dict -> ragged shard dict: fastsc.SLOT_KEYS flat over the event's own slots; initial_properties replaced
    by a per-species table (props_ids, props) checked for consistency."""
    import fastsc as FS
    m = tab['slot_mask'].bool()
    n = m.sum(1)
    off = torch.zeros(len(n) + 1, dtype=torch.int64)
    off[1:] = n.cumsum(0)
    out = {k: v for k, v in tab.items() if k not in FS.SLOT_KEYS and k not in ('slot_mask', 'initial_properties')}
    for k in FS.SLOT_KEYS:
        out[k] = tab[k][m]
    ids = tab['initial_species_id'].long().reshape(-1)
    pr = tab['initial_properties'].reshape(-1, tab['initial_properties'].shape[-1])
    u, inv = torch.unique(ids, return_inverse=True)
    first = torch.zeros(len(u), dtype=torch.long).scatter_(0, inv, torch.arange(len(ids)))
    table = pr[first]
    assert torch.equal(table[inv], pr), 'initial_properties is not a function of initial_species_id'
    out['props_ids'], out['props'] = u.to(torch.int32), table
    out['n'] = n.to(torch.int8); out['off'] = off
    return out


def check(h5, start, stop, part):
    """Equivalence vs an existing test29 prep part (same H5 rows): per key, max |diff| on rows matched by source_row_id."""
    tab, st = make_rows(h5, start, stop)
    old = torch.load(part, map_location='cpu', weights_only=False)
    sid_o = old['source_row_id'].long(); sid_n = tab['source_row_id'].long()
    common = np.intersect1d(sid_o.numpy(), sid_n.numpy())
    io = torch.as_tensor(np.searchsorted(sid_o.numpy(), common)); inn = torch.as_tensor(np.searchsorted(sid_n.numpy(), common))
    res = dict(stats=st, rows_old=len(sid_o), rows_new=len(sid_n), common=len(common),
               only_old=int(len(sid_o) - len(common)), only_new=int(len(sid_n) - len(common)), keys={})
    if 'p' not in old and 'radial_t' in old:
        import cfg32
        old['p'], _ = cfg32.decode_truth(old)
    for k in tab:
        if k not in old:
            res['keys'][k] = 'missing in old'; continue
        a, b = tab[k][inn], old[k][io]
        if a.shape != b.shape or a.dtype != b.dtype:
            res['keys'][k] = f'shape/dtype {tuple(a.shape)} {a.dtype} vs {tuple(b.shape)} {b.dtype}'
        if a.dtype == torch.bool or not a.is_floating_point():
            res['keys'][k] = dict(equal=bool(torch.equal(a.long(), b.long())))
        else:
            dd = (a.double() - b.double()).abs()
            res['keys'][k] = dict(max_abs=float(dd.max()) if dd.numel() else 0.0, bitwise=bool(torch.equal(a, b)))
    print(json.dumps(res, indent=1))
    json.dump(res, open(os.path.join(HERE, 'results', 'BUILD_CHECK.json'), 'w'), indent=1)


def main():
    if sys.argv[1] == 'check':
        return check(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
    w, nw, outdir = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    pattern = sys.argv[4] if len(sys.argv) > 4 else os.path.join(BANK, '*_train_*.h5')
    shards = [s_ for s_ in sorted(glob.glob(pattern)) if not s_.endswith(HELD_OUT)]
    assert all('/train/' in s_ for s_ in shards), 'only train-split shards may be read'
    os.makedirs(outdir, exist_ok=True)
    import random
    order = shards[:]
    random.Random(w).shuffle(order)               # claim-based scheduling: any number of workers / nodes, balanced
    for path in order:
        stem = os.path.basename(path)[:-3]
        out = os.path.join(outdir, f'ar_{stem}.pt')
        if os.path.exists(out):
            continue
        try:
            fd = os.open(out[:-3] + '.lock', os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f'{w} {os.uname().nodename} {os.getpid()} {time.time()}'.encode()); os.close(fd)
        except FileExistsError:
            continue
        t0 = time.time()
        tab, rec = make_rows(path)
        rag = to_ragged(tab)
        rag['meta'] = dict(rec, source=path, seconds=time.time() - t0, file_stem=stem)
        torch.save(rag, out + '.tmp'); os.replace(out + '.tmp', out)
        json.dump(rag['meta'], open(out[:-3] + '.json', 'w'), indent=1)
        print(f'worker {w} {stem} {json.dumps(rag["meta"])}', flush=True)


if __name__ == '__main__':
    main()
