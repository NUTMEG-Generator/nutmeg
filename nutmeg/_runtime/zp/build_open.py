"""UQ front E: G4 training rows whose remnant lies in the OPEN (expanded) catalog. New file; build_world.py and test46
build_ar.py are used read-only.

make_rows_open(path, world_tag, weight_col=..., start, stop, harmonise=(), open_catalog=None) returns the same padded AR row dict as build_world.make_rows, but an event
whose remnant (A, Z) is in the open catalog and not in the stock V12 catalog is BUILT instead of being dropped
(build_world's identity_cut).

Route (chosen: extended identity catalog, not the proxy-class trick)
  * An extended IdentityCatalog = deep copy of the frozen stock V12 catalog (its SpeciesTable and NuclearRemovalSupport are
    shared, not copied) with the open catalog's appended nuclei appended to every buffer IN THE OPEN CATALOG'S ORDER, so a
    builder class index IS the expanded index of ctx.catalog (legacy indices unchanged; asserted).
  * A fresh vectorised TargetPreparer on that catalog, and a plain proxy of the frozen V12 model whose `.catalog` is the
    extended one (the model object itself is never copied or mutated). build_world.make_rows then runs UNCHANGED with
    build_ar.env temporarily pointed at dict(E, tp=<extended preparer>, m=<proxy>) (try/finally, the shared env dict is not
    mutated). Same cuts, harmonisation (keyed by source_row_id) and weight join as build_world.
  * Two passes (see make_rows_open): stock-remnant rows come from build_world.make_rows itself on the window (the frozen
    builder's output was observed to depend on the batch composition at the 1-ulp level, so mixing new rows into the same
    batches can move a stock row by ~1 ulp; measured in the test JSON, records one_pass / drop_one); the window's
    open-remnant rows (selected by their H5 remnant (A, Z)) are built in a second pass with the extended catalog. A one-pass build (all rows in the same batches, extended catalog) is recorded in the test as a check
    of the extended catalog on stock classes (differences there are batch-composition effects only).
  * Why not the proxy-class trick: the proxy nucleus has a different (A, Z), so the ledger check, the nuclear-support
    endpoint, the mass-mode assignment, the mass bounds and the BRC mass coordinate would all be wrong and would have to be
    recomputed field by field after the fact. With the extended catalog every identity-dependent field is produced by the
    frozen code itself from the physical nucleus.
  * Why not IdentityCatalog.__init__: it would take reference masses from the species registry (the open catalog uses
    AME2020 or the free-nucleon breakup mass), it gives the continuum mode the removal floor only (the open code needs
    max(floor, continuum_min)), and its validate_catalog rejects A > 40 (the open catalog reaches A = 71).

Appended entry i (open class c), as open_remnant91 defines it (catalog.build_catalog, composition.OpenTables,
integration.OpenRemnant91._validate_new_mass):
  pdg = ion PDG, role = 2 (effective residual), reference_mass = ref[c] (AME2020 nuclear mass if tabulated and not
  extrapolated, else Z m_p + (A-Z) m_n), quantum = (3Z, 3A, 0, 0, 0) (stock layout, checked on every stock nucleus),
  mode 0 = fixed at ref[c], valid only if ground_allowed[c]; mode 1 = continuum with stored lower value continuum_min[c]
  (= ref[c]); the frozen IdentityCatalog.mode_values then gives the per-event lower bound max(continuum_min, removal
  floor(A, E(W))), which is exactly OpenTables.continuum_floor (bitwise; the open scorer re-checks it with torch.equal);
  properties = make_dynamic_nucleus_properties(A, Z, ref) (what the open K identity encoder uses); species_id =
  table.encode_pdg; identity_key = re-ranked over sorted (pdg, role) as the constructor does (monotone on the stock
  entries, so every stock ordering and hence every stock row is unchanged; tested bitwise).
Mode assignment for an appended remnant is the frozen rule: ground if the closure energy matches the reference mass shell
within the geometry tolerance (and ground is allowed), else continuum.

Approximations / consequences (stated):
  1. Appended nuclei have NO support below their reference mass (open_remnant91 policy; stock classes keep effective masses
     down to the removal floor). An open-remnant event whose closure mass lies below max(ref, floor) is not encodable and
     is dropped by the frozen target-validity cut; such rows are counted in the receipt (open.below_bound) per PDG, with
     the sub-count that lies below the AME ground mass. Breakup-reference nuclei (not ground_allowed) lose every bound-like
     mass. Nothing is relaxed here.
  2. Entries with A > 40 (antibaryon-heavy ledgers) are appended for index alignment and use the same formulas; the
     stock NuclearRemovalSupport.validate_catalog (A <= 40) is not applied to them. They do not occur in nu_mu-Ar40 data
     (counted in the receipt if they ever do).
  3. The receipt's species_cut uses the PDG list of the extended catalog (build_world.catalog_pdgs): a role-0 final-state
     ion whose PDG is an appended nucleus would be dropped as identity_cut (role mismatch) instead of species_cut. Same
     rows dropped; only the label differs. Final-state ions with role 0 remain unsupported.
  4. Stock-catalog residuals, the K proxy-class aliasing for K's chooser, and all particle species are untouched.
"""
from __future__ import annotations

import copy
from collections import Counter

import numpy as np
import torch

from . import build_world as BW

VERSION = 'build_open_v1'


def _field(cat, k):
    return cat[k] if isinstance(cat, dict) else getattr(cat, k)


def extend_catalog(stock, open_catalog):
    """Stock V12 IdentityCatalog + the open catalog's appended nuclei, in the open order (class index == expanded index)."""
    from nutmeg.data.nuclear_pdg import ion_pdg_code_to_AZ
    from nutmeg.data.vocab import make_dynamic_nucleus_properties
    pdg_o = _field(open_catalog, 'pdg').detach().cpu().long()
    ref_o = _field(open_catalog, 'ref').detach().cpu().double()
    q_o = _field(open_catalog, 'q').detach().cpu().long()
    nuc_o = _field(open_catalog, 'nuc').detach().cpu().bool()
    ga_o = _field(open_catalog, 'ground_allowed').detach().cpu().bool()
    cmin_o = _field(open_catalog, 'continuum_min').detach().cpu().double()
    L = len(stock.pdg)
    if not (torch.equal(pdg_o[:L], stock.pdg.long()) and torch.equal(ref_o[:L], stock.reference_mass.double())):
        raise ValueError('open catalog does not extend the stock V12 catalog (pdg / reference mass differ)')
    if not bool(nuc_o[L:].all()):
        raise ValueError('only nuclei may be appended')
    # stock nucleus quantum layout = (3Z, 3A, 0, 0, 0): checked, then reused for the appended nuclei
    snuc = (stock.role != 0).nonzero().flatten()
    az = [ion_pdg_code_to_AZ(int(p)) for p in stock.pdg[snuc].tolist()]
    lay = torch.tensor([[3 * z, 3 * a, 0, 0, 0] for a, z in az], dtype=stock.quantum.dtype)
    if not torch.equal(stock.quantum[snuc], lay):
        raise ValueError('unexpected stock nuclear quantum layout')
    if not (torch.equal(stock.mode_variable[snuc], torch.tensor([False, True]).expand(len(snuc), 2))
            and bool(stock.mode_valid[snuc].all()) and stock.mode_value.shape[1] == 2):
        raise ValueError('unexpected stock nuclear mass modes (expected [fixed ground, continuum])')
    table = stock.table
    ext = copy.deepcopy(stock, memo={id(stock.table): stock.table, id(stock.nuclear_support): stock.nuclear_support})
    new = range(L, len(pdg_o))
    pdgs = pdg_o[L:]
    roles = torch.full((len(new),), 2, dtype=stock.role.dtype)
    Z, A = q_o[L:, 0], q_o[L:, 1]
    props = torch.tensor([list(make_dynamic_nucleus_properties(int(a), int(z), float(m)).encoded(
        schema_version=table.property_schema_version)) for z, a, m in zip(Z.tolist(), A.tolist(), ref_o[L:].tolist())],
        dtype=stock.properties.dtype)
    sids = torch.tensor([table.encode_pdg(int(p)) for p in pdgs.tolist()], dtype=stock.species_id.dtype)
    quantum = torch.stack([3 * Z, 3 * A] + [torch.zeros_like(Z)] * 3, 1).to(stock.quantum.dtype)
    mv = torch.stack([ref_o[L:], cmin_o[L:]], 1).to(stock.mode_value.dtype)
    mvar = torch.tensor([False, True]).expand(len(new), 2).clone()
    mvalid = torch.stack([ga_o[L:], torch.ones_like(ga_o[L:])], 1)
    cat = lambda a, b: torch.cat([a, b.to(a.dtype)])  # noqa: E731
    bufs = dict(pdg=cat(stock.pdg, pdgs), role=cat(stock.role, roles), reference_mass=cat(stock.reference_mass, ref_o[L:]),
                properties=cat(stock.properties, props), species_id=cat(stock.species_id, sids),
                quantum=cat(stock.quantum, quantum), mode_value=cat(stock.mode_value, mv),
                mode_variable=cat(stock.mode_variable, mvar), mode_valid=cat(stock.mode_valid, mvalid))
    for i, (p, ga) in enumerate(zip(pdgs.tolist(), ga_o[L:].tolist())):
        if (p, 2) in ext.index:
            raise ValueError(f'appended nucleus {p} already in the stock catalog')
        ext.index[p, 2] = L + i
        modes = ([{'kind': 'fixed', 'provenance': 'open_remnant91 ref'}] if ga else []) + [
            {'kind': 'effective_closure', 'provenance': 'open_remnant91 max(removal floor, continuum_min)'}]
        ext.entries.append(dict(pdg=int(p), role=2, modes=modes, open_class=L + i, ground_allowed=bool(ga)))
        ext.mode_kinds.append([m['kind'] for m in modes])
    keys = {key: rank + 1 for rank, key in enumerate(sorted(ext.index))}
    pl, rl = bufs['pdg'].tolist(), bufs['role'].tolist()
    bufs['identity_key'] = torch.tensor([0] + [keys[(p, r)] for p, r in zip(pl[1:], rl[1:])], dtype=stock.identity_key.dtype)
    for k, v in bufs.items():
        setattr(ext, k, v)              # registered buffers: nn.Module.__setattr__ replaces the buffer
    assert ext.size == len(pdg_o) and all(len(getattr(ext, k)) == len(pdg_o) for k in bufs)
    ext.fingerprint = stock.fingerprint + '+' + VERSION
    ext.open_legacy_count = L
    return ext


class ModelView:
    """Plain read-only proxy of the frozen V12 model with the extended catalog (the model itself is not copied)."""

    def __init__(self, m, catalog):
        if not (getattr(m, 'generic_chart', False) or not m.angular_diagnostic_enabled):
            raise ValueError('angular_masks would read the stock catalog: fail closed')
        self._m = m
        self.catalog = catalog

    def __getattr__(self, k):
        return getattr(self._m, k)


_EXT = {}
_DEFAULT = {}


def default_open_catalog():
    """The open catalog built model-free exactly as integration.resolve_catalog does (build_catalog on the stock pdg /
    reference-mass axes + lb65.PARTICLE_Q), from the frozen V12 catalog (whose pdg and reference masses equal the C model's
    tables; extend_catalog asserts that). lb65 must be importable (it is once the open-remnant arm has been loaded, or with
    the G4 source tree on sys.path); otherwise pass open_catalog=ctx.catalog. tests/test_build_open.py checks this default
    field by field against ctx.catalog."""
    if 'cat' not in _DEFAULT:
        try:
            import lb65
        except ImportError as exc:
            raise ImportError('lb65 not importable: pass open_catalog=ctx.catalog (from open_remnant91 load_arm)') from exc
        from open_remnant91.catalog import build_catalog
        E = BW._ar().env('cpu')
        c = E['m'].catalog
        _DEFAULT['cat'] = vars(build_catalog({'pdg': c.pdg.detach().cpu(), 'reference_mass': c.reference_mass.detach().cpu()},
                                             lb65.PARTICLE_Q))
    return _DEFAULT['cat']


def open_env(open_catalog=None):
    """(stock env E, extended env E2). Cached per open catalog object. open_catalog=None: default_open_catalog()."""
    A = BW._ar()
    E = A.env('cpu')
    if open_catalog is None:
        open_catalog = default_open_catalog()
    key = id(open_catalog)
    if key not in _EXT:
        ext = extend_catalog(E['m'].catalog, open_catalog)
        tp = _TrackingPreparer(ext, E['m'].capacity, E['m'].topology_factorization, device='cpu')
        _EXT[key] = dict(E, tp=tp, m=ModelView(E['m'], ext))
    return E, _EXT[key]


def _preparer_cls():
    from nutmeg.data.full_event_cm_preparation import TargetPreparer
    return TargetPreparer


class _TrackingPreparer:
    """Wraps the frozen vectorised TargetPreparer; tallies what happens to open-remnant rows (no change to outputs)."""

    def __init__(self, catalog, capacity, factorization, device='cpu'):
        self._tp = _preparer_cls()(catalog, capacity, factorization, device=device)
        self.catalog = catalog
        self.L = catalog.open_legacy_count
        self.tally = None

    def __getattr__(self, k):
        return getattr(self._tp, k)

    def _open_rows(self, raw):
        from nutmeg.data.nuclear_pdg import ion_pdg_code_from_AZ
        pres = raw.get('remnant_present')
        if pres is None:
            return torch.zeros(len(raw['initial_p4']), dtype=torch.bool), []
        codes = [ion_pdg_code_from_AZ(int(a), int(z)) if p and a > 1 else 0
                 for a, z, p in zip(raw['remnant_A'].tolist(), raw['remnant_Z'].tolist(), pres.tolist())]
        is_open = torch.tensor([(c, 2) in self.catalog.index and self.catalog.index[c, 2] >= self.L for c in codes],
                               dtype=torch.bool)
        return is_open, codes

    def build_targets(self, raw, *a, **k):
        is_open, codes = self._open_rows(raw)
        T = self.tally
        try:
            t = self._tp.build_targets(raw, *a, **k)
        except Exception as exc:
            if T is not None and len(is_open) == 1 and bool(is_open[0]):
                T['exception'][f'{codes[0]}: {str(exc)[:80]}'] += 1
            raise
        if T is not None and bool(is_open.any()):
            self._record(t, is_open, codes)
        return t

    def _record(self, t, is_open, codes):
        T = self.tally
        cls, mask = t['classes'], t['slot_mask']
        n = mask.sum(1)
        r = torch.arange(len(n))
        rem = (n - 1).clamp_min(0)
        c = cls[r, rem]
        p4 = t['p4'][r, rem].double()
        mreal = (p4[:, 0].square() - p4[:, 1:].square().sum(1)).clamp_min(0).sqrt()
        lower = t['fixed_mass'][r, rem].double()
        ref = self.catalog.reference_mass[c].double()
        mode = t['modes'][r, rem]
        ok = t['valid'] & t['shell_valid'] & t['closure_valid'] & t['ledger_valid'] & ~t['unsupported_boundary'] \
            & ~t['radial_clipped'].any(1)
        if 'nuclear_support_valid' in t:
            ok &= t['nuclear_support_valid']
        for i in is_open.nonzero().flatten().tolist():
            p = str(codes[i])
            T['entered'][p] += 1
            T['mode_ground' if int(mode[i]) == 0 else 'mode_continuum'][p] += 1
            if int(c[i]) < self.L:
                T['not_open_class'][p] += 1
            if int(mode[i]) == 1 and float(mreal[i]) < float(lower[i]):
                T['below_bound'][p] += 1
                if float(mreal[i]) < float(ref[i]):
                    T['below_ground'][p] += 1
            if not bool(ok[i]):
                bad = [k for k in ('valid', 'shell_valid', 'closure_valid', 'ledger_valid', 'nuclear_support_valid')
                       if k in t and not bool(t[k][i])]
                if bool(t['unsupported_boundary'][i]):
                    bad.append('unsupported_boundary')
                if bool(t['radial_clipped'][i].any()):
                    bad.append('radial_clipped')
                T['target_fail'][f'{p}:' + '+'.join(bad)] += 1


def classify_window(path, start, stop, ext, split='train'):
    """Energy-window rows of the H5 slice split by remnant (A, Z) (H5 remnant_A / remnant_Z / remnant_present):
    stock / open / outside_open / no_remnant. Returns (counts, open counts by PDG, H5 row indices of the open rows)."""
    import h5py
    from nutmeg.data.nuclear_pdg import ion_pdg_code_from_AZ
    L = ext.open_legacy_count
    with h5py.File(path, 'r') as f:
        g = f[split]
        stop = len(g['initial_p4']) if stop is None else stop
        e = g['initial_p4'][start:stop, 0, 0]
        A_, Z_, P_ = g['remnant_A'][start:stop], g['remnant_Z'][start:stop], g['remnant_present'][start:stop]
    inw = np.isfinite(e) & (e >= 0.2) & (e <= 8.999999) & (e < 9.0)
    out, by, idx = Counter(), Counter(), []
    for i in np.flatnonzero(inw).tolist():
        a, z, p = int(A_[i]), int(Z_[i]), bool(P_[i])
        if not p:
            out['no_remnant'] += 1; continue
        if a == 1:
            out['stock'] += 1; continue
        c = ext.index.get((ion_pdg_code_from_AZ(a, z), 2))
        if c is None:
            out['outside_open'] += 1
        elif c < L:
            out['stock'] += 1
        else:
            out['open'] += 1; by[str(ion_pdg_code_from_AZ(a, z))] += 1; idx.append(start + i)
    return dict(out), dict(by.most_common()), np.asarray(idx, dtype=np.int64)


CUTS = ('species_cut', 'flag_cut', 'build_exception', 'identity_cut', 'support_cut', 'target_cut', 'roundtrip_cut', 'brc_cut',
        'decode_cut')


def _hdrop(st):
    return int(st.get('harmonise', {}).get('dropped', 0))


def make_rows_open(path, world_tag, weight_col='metadata/wght', start=0, stop=None, harmonise=(), open_catalog=None, **kw):
    """Rows of one H5 window with open-catalog remnants admitted. open_catalog: ctx.catalog of the loaded open-remnant arm
    (recommended; None = default_open_catalog(), the same catalog built model-free).

    Two passes, so that every stock-remnant row is produced by build_world.make_rows ITSELF with exactly its batch
    composition (its output was observed to depend on the batch composition at the 1-ulp level; see the test records):
      pass 1 = build_world.make_rows on the window (stock catalog; open-remnant rows fall into its identity_cut);
      pass 2 = build_world.make_rows with rows_idx = the window's open-remnant rows (by H5 remnant (A, Z), energy window),
               run with the extended catalog / preparer / model proxy.
    Harmonisation randomness is keyed by (seed, source_row_id), so pass 2 harmonises those rows exactly as pass 1 would.
    Output: rows of both passes merged in source_row_id order (stock order preserved). Receipt: pass-1 receipt keys
    (stock_pass), pass-2 receipt (open_pass), 'open' block (per-PDG candidates / built / fate) and 'combined' cut counts.
    """
    if kw.get('rows_idx') is not None:
        raise ValueError('make_rows_open works on a [start, stop) window')
    A = BW._ar()
    E, E2 = open_env(open_catalog)
    tp = E2['tp']
    L = tp.L
    tab_s, st_s = BW.make_rows(path, world_tag, weight_col=weight_col, start=start, stop=stop, harmonise=harmonise, **kw)
    window, cand, oidx = classify_window(path, start, stop, tp.catalog, split=kw.get('split', 'train'))
    T = dict(entered=Counter(), mode_ground=Counter(), mode_continuum=Counter(), below_bound=Counter(), below_ground=Counter(),
             target_fail=Counter(), exception=Counter(), not_open_class=Counter())
    tab_o, st_o = None, None
    if len(oidx):
        tp.tally = T
        orig_env = A.env
        A.env = lambda dev='cpu': E2
        try:
            tab_o, st_o = BW.make_rows(path, world_tag, weight_col=weight_col, start=start, stop=stop, rows_idx=oidx,
                                       harmonise=harmonise, **kw)
        finally:
            A.env = orig_env
            tp.tally = None
    built_open = Counter()
    if tab_o is not None:
        n = tab_o['slot_mask'].sum(1)
        c = tab_o['classes'].long()[torch.arange(len(n)), n - 1]
        if not bool((c >= L).all()):
            raise AssertionError('open pass built a stock-remnant row')
        for p in tp.catalog.pdg[c].tolist():
            built_open[str(p)] += 1
    parts = [t for t in (tab_s, tab_o) if t is not None]
    if not parts:
        tab = None
    elif len(parts) == 1:
        tab = parts[0]
    else:
        tab = {k: torch.cat([tab_s[k], tab_o[k]]) for k in tab_s}
        sid = tab['source_row_id']
        if bool((tab_s['source_row_id'][1:] > tab_s['source_row_id'][:-1]).all()):
            order = torch.argsort(sid, stable=True)
            tab = {k: v[order] for k, v in tab.items()}
    st = dict(world=world_tag, source=path, weight_col=weight_col, version=VERSION, rows_in=st_s['rows_in'],
              energy_kept=st_s['energy_kept'], stock_pass=st_s, open_pass=st_o)
    reached = 0
    if st_o is not None:
        reached = st_o['energy_kept'] - st_o['species_cut'] - st_o['flag_cut'] - _hdrop(st_o)
    comb = {k: st_s.get(k, 0) + (st_o.get(k, 0) if st_o and k not in ('species_cut', 'flag_cut') else 0) for k in CUTS}
    comb['identity_cut'] = st_s['identity_cut'] - reached + (st_o['identity_cut'] if st_o else 0)
    comb['harmonise_dropped'] = _hdrop(st_s)
    sk = dict(st_s.get('identity_skipped', {}))
    for p in cand:
        sk.pop(p, None)                    # recovered (or now dropped at a later, named stage)
    for p, v in (st_o or {}).get('identity_skipped', {}).items():
        sk[p] = sk.get(p, 0) + v
    comb['identity_skipped'] = sk
    rows_out = 0 if tab is None else len(tab['W'])
    comb['rows_out'] = rows_out
    comb['closes'] = bool(st_s['energy_kept'] == rows_out + sum(comb[k] for k in CUTS) + comb['harmonise_dropped'])
    st['combined'] = comb
    st['rows_out'] = rows_out
    st['open'] = dict(legacy_count=L, expanded_count=int(len(tp.catalog.pdg)), window_rows_by_remnant=window,
                      open_candidates=int(len(oidx)), open_candidates_by_pdg=cand,
                      rows_built_stock_remnant=0 if tab_s is None else len(tab_s['W']),
                      rows_built_open_remnant=int(sum(built_open.values())), rows_built_open_by_pdg=dict(built_open.most_common()),
                      open_reached_targets=int(reached), open_entered_targets=int(sum(T['entered'].values())),
                      open_ground_mode=int(sum(T['mode_ground'].values())), open_continuum_mode=int(sum(T['mode_continuum'].values())),
                      open_below_bound=int(sum(T['below_bound'].values())), open_below_bound_by_pdg=dict(T['below_bound'].most_common(20)),
                      open_below_ground=int(sum(T['below_ground'].values())),
                      open_target_fail=dict(T['target_fail'].most_common(20)), open_target_fail_rows=int(sum(T['target_fail'].values())),
                      open_exceptions=dict(T['exception'].most_common(20)),
                      open_a_gt_40_built=int(sum(v for p, v in built_open.items() if (int(p) // 10) % 1000 > 40)),
                      open_pass_cuts={k: st_o.get(k) for k in CUTS} if st_o else None)
    if tab is not None:
        e0 = tab['initial_p4'][:, 0, 0]
        assert float(e0.max()) < 9.0
    return tab, st
