"""Test 61 S0C production parse of the UNPLANTED T51-lane data with the FROZEN parser (PREREG61_S0C.json).

    python prod61.py FREEZE_JSON TABLES_DIR OUTDIR PMIN WMAX NPROC [--limit N]

Sources: the 446 training shards (ragged AR tables), val.pt, the 16 real cohort pieces, the 15 extension pieces (padded
tables; momenta in 'p' or 'p_true'). One sidecar per source, row-aligned (PARSE61_FORMAT.md), plus manifest.json and
stats.json. The planted-X bumps (and level-2 bumps with an X token as member) are switched off: X does not exist here.
"""
import glob
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import t61core as K  # noqa: E402
import t61parse as PA  # noqa: E402

RUNS = '${NUTMEG_WORK_DIR:-/tmp/nutmeg}/runs'
TABLE = '${NUTMEG_WORK_DIR:-/tmp/nutmeg}/data/ar_tables/numu_ar40_base500m_v1'
CATALOG = RUNS + '/test33_speed/catalog_cache.pt'
SEALED = os.path.join(os.path.dirname(HERE), 'sealed', 'X_sealed.json')
MP, MN, MPI = 0.93827208, 0.93956541, 0.13957018
G = {}


def sources():
    out = [('train', p) for p in sorted(glob.glob(os.path.join(TABLE, 'ar_*.pt')))]
    out.append(('val', RUNS + '/test29_pre_t_combined/data/val.pt'))
    out += [('cohort', p) for p in sorted(glob.glob(RUNS + '/test24_pair_lines/prep/cohort_[0-9]*.pt')) if '0x' not in os.path.basename(p)]
    out += [('ext', p) for p in sorted(glob.glob(RUNS + '/test47_scaling_test/lane/t24mirror/prep/ext*_*.pt'))]
    return out


def x_off(tables_dir):
    """Bump ids of the planted X (p n / pi+ pi- bumps within 0.2 MeV of the sealed masses) and of every level-2 bump with an X
    token among its members. Uses the sealed file: X is synthetic, this is bookkeeping, not physics knowledge."""
    B = json.load(open(os.path.join(tables_dir, 'bumps.json')))
    sealed = json.load(open(SEALED))
    qx = {}
    for s in sealed['states']:
        sp = tuple(sorted(s['species']))
        if sp == (2112, 2212):
            qx[(8, 10)] = s['mass'] - MP - MN
        elif sp == (-211, 211):
            qx[(3, 4)] = s['mass'] - 2 * MPI
    info = B['bump_info']
    off, xtok = [], set()
    for b, x in enumerate(info):
        if x['arity'] == 2:
            ts = tuple(sorted((x['key'] // K.T, x['key'] % K.T)))
            if ts in qx and abs(x['Q'] - qx[ts]) < 2e-4:
                off.append(b)
    for t, v in B['tokens'].items():
        if v['arity'] == 2:
            ts = tuple(sorted((v['key'] // K.T, v['key'] % K.T)))
            if ts in qx and abs(v['Q'] - qx[ts]) < 2e-4:
                xtok.add(int(t))
    for b, x in enumerate(info):
        ts = (x['key'] // K.T, x['key'] % K.T) if x['arity'] == 2 else (x['key'] // (K.T * K.T), (x['key'] // K.T) % K.T, x['key'] % K.T)
        if any(t in xtok for t in ts) and b not in off:
            off.append(b)
    return sorted(off), sorted(xtok)


def activate_masked(tab, wmax, off):
    b_on = tab['b_sig'] <= wmax
    b_on[np.asarray(off, np.int64)] = False
    nrow = max(int(tab['nrow']), 1)
    row_qhi = np.full(nrow, -1.0)
    for b in np.nonzero(b_on)[0]:
        r = tab['b_row'][b]
        row_qhi[r] = max(row_qhi[r], tab['b_qhi'][b])
    seedmax = np.full(K.T * K.T, -1.0)
    for key in np.nonzero(tab['row3'] >= 0)[0]:
        q = row_qhi[tab['row3'][key]]
        if q < 0:
            continue
        t1, t2, t3 = key // (K.T * K.T), (key // K.T) % K.T, key % K.T
        for x, y in ((t1, t2), (t1, t3), (t2, t3)):
            seedmax[x * K.T + y] = max(seedmax[x * K.T + y], q)
    return b_on, row_qhi, seedmax


def load_source(kind, path):
    import torch
    cat = G['cat']
    d = torch.load(path, map_location='cpu', weights_only=False)
    if kind == 'train':
        off = d['off'].numpy().astype(np.int64)
        p = d['p'].numpy().astype(np.float64)
        pdg = cat[d['classes'].long().numpy()]
        lep = d['lep_slot'].numpy().astype(np.int64)
        padded = None
    else:
        sm = d['slot_mask'].numpy()
        n = sm.sum(1).astype(np.int64)
        assert (sm == (np.arange(sm.shape[1])[None] < n[:, None])).all(), 'non-contiguous slots'
        pk = 'p' if 'p' in d else 'p_true'
        P = d[pk].numpy().astype(np.float64)
        off = np.r_[0, np.cumsum(n)].astype(np.int64)
        p = P[sm]
        pdg = cat[np.clip(d['classes'].long().numpy(), 0, None)][sm]
        lep = d['lep_slot'].numpy().astype(np.int64)
        padded = sm.shape
    E0 = d['initial_p4'][:, 0, 0].double().numpy()
    out = dict(p=p, pdg=pdg.astype(np.int32), off=off, lep=lep, E0=E0, W=d['W'].numpy().astype(np.float64),
               kmag=d['kmag'].numpy().astype(np.float64))
    assert (np.abs(pdg[off[1:] - 1]) >= 1000000000).all(), 'remnant is not the last slot'
    return out, padded


def _job(args):
    kind, path, outdir = args
    t0 = time.time()
    d, padded = load_source(kind, path)
    tl = time.time() - t0
    R = len(d['off']) - 1
    rec = dict(kind=kind, source=path, rows=int(R), slots=int(len(d['p'])), E0_max=float(d['E0'].max()),
               rows_9_10=int(((d['E0'] >= 9) & (d['E0'] < 10)).sum()))
    E = K.prep(d, seed=0)
    t1 = time.time()
    tab = G['tab']
    G_int, G_mask, G_f, CNT = run_masked(E, tab, 0, R)
    tp = time.time() - t1
    off = d['off']
    ng = len(G_int)
    ev = G_int[:, 0]
    # members
    bits = ((G_mask[:, None] >> np.arange(64, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(bool)
    nmem = bits.sum(1)
    first = np.argmax(bits, 1)
    last = 63 - np.argmax(bits[:, ::-1], 1)
    psum = np.zeros((ng, 4))
    for s in range(int(last.max()) + 1 if ng else 0):
        sel = bits[:, s]
        if sel.any():
            psum[sel] += d['p'][off[ev[sel]] + s]
    m2 = psum[:, 0] ** 2 - (psum[:, 1:] ** 2).sum(1)
    mass = np.sqrt(np.clip(m2, 0, None))
    b = G_int[:, 4]
    side = dict(row_ptr=np.searchsorted(ev, np.arange(R + 1)).astype(np.int64), g_row=ev.astype(np.int32),
                g_gid=G_int[:, 1].astype(np.int8), g_parent=G_int[:, 2].astype(np.int8), g_level=G_int[:, 5].astype(np.int8),
                g_inner=(G_int[:, 2] >= 0).astype(np.int8), g_mask=G_mask, g_nmem=nmem.astype(np.int8),
                g_first=first.astype(np.int8), g_last=last.astype(np.int8), g_span=(last - first + 1).astype(np.int8),
                g_bump=b.astype(np.int16), g_token=tab['b_tok'][b].astype(np.int16), g_class=tab['b_row'][b].astype(np.int16),
                g_Q=G_f[:, 0].astype(np.float32), g_mass=mass.astype(np.float32), g_P=G_f[:, 1].astype(np.float32),
                g_sN=G_f[:, 2].astype(np.float32))
    # per-slot ids (ragged flat index off[row] + slot)
    st = np.full(len(d['p']), -1, np.int8); si = np.full(len(d['p']), -1, np.int8)
    for s in range(int(last.max()) + 1 if ng else 0):
        sel = bits[:, s]
        if not sel.any():
            continue
        idx = off[ev[sel]] + s
        top = G_int[sel, 2] < 0
        st[idx[top]] = G_int[sel, 1][top]
        si[idx[~top]] = G_int[sel, 1][~top]
    if padded is not None:
        sm = np.arange(padded[1])[None] < np.diff(off)[:, None]
        st2 = np.full(padded, -1, np.int8); si2 = np.full(padded, -1, np.int8)
        st2[sm] = st; si2[sm] = si
        side['slot_top'] = st2; side['slot_inner'] = si2; side['layout'] = np.array('padded')
    else:
        side['slot_top'] = st; side['slot_inner'] = si; side['layout'] = np.array('ragged')
    side['rows'] = np.int64(R)
    name = f"{kind}__{os.path.basename(path)[:-3]}.npz"
    np.savez_compressed(os.path.join(outdir, name + '.tmp.npz'), **side)
    os.replace(os.path.join(outdir, name + '.tmp.npz'), os.path.join(outdir, name))
    # statistics
    top = G_int[:, 2] < 0
    elig = E['elig']
    grouped = np.zeros(len(d['p']), bool)
    grouped[st >= 0] = True
    rec.update(sidecar=name, groups=int(ng), top_groups=int(top.sum()), inner_groups=int((~top).sum()),
               eligible_particles=int(elig.sum()), grouped_particles=int((grouped & elig).sum()),
               rows_with_group=int(len(np.unique(ev[top]))) if ng else 0,
               by_bump_top=np.bincount(b[top], minlength=len(tab['b_sig'])).tolist(),
               by_bump_inner=np.bincount(b[~top], minlength=len(tab['b_sig'])).tolist(),
               nmem_top=np.bincount(nmem[top], minlength=16).tolist(), nmem_inner=np.bincount(nmem[~top], minlength=16).tolist(),
               span_top=np.bincount((last - first + 1)[top], minlength=36).tolist(),
               span_inner=np.bincount((last - first + 1)[~top], minlength=36).tolist(),
               level_top=np.bincount(G_int[top, 5], minlength=3).tolist(),
               groups_per_row=np.bincount(np.bincount(ev[top], minlength=R), minlength=12).tolist(),
               max_nmem=int(nmem.max()) if ng else 0, max_span=int((last - first + 1).max()) if ng else 0,
               greedy_suboptimal=int(CNT[:, 12].sum()), bb_capped=int(CNT[:, 14].sum()),
               t_load=tl, t_parse=tp, t_total=time.time() - t0)
    return rec


def run_masked(E, tab, r0, r1):
    b_on, row_qhi, seedmax = G['act']
    n = r1 - r0
    gcap = max(4 * n, 1024)
    while True:
        CNT = np.zeros((n, PA.NCNT), np.int64)
        G_int = np.zeros((gcap, 6), np.int64); G_mask = np.zeros(gcap, np.uint64); G_f = np.zeros((gcap, 3))
        ng, _ = PA.parse_range(r0, r1, E['p'], E['code'], E['msl'], E['off'], E['elig'], tab['row2'], tab['row3'],
                               tab['bump_of'], tab['ptab'], b_on, tab['b_tok'], tab['b_row'], row_qhi, seedmax, tab['tok_kind'],
                               G['pmin'], 4, CNT, G_int, G_mask, G_f)
        if ng >= 0:
            return G_int[:ng], G_mask[:ng], G_f[:ng], CNT
        gcap *= 2


def main():
    import multiprocessing as mp
    import torch
    fz, tdir, outdir, pmin, wmax, nproc = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6])
    limit = int(sys.argv[sys.argv.index('--limit') + 1]) if '--limit' in sys.argv else None
    os.makedirs(outdir, exist_ok=True)
    F = json.load(open(fz))
    got = hashlib.sha256(open(os.path.join(tdir, 'tables.npz'), 'rb').read()).hexdigest()
    assert got == F['files']['tables.npz'], 'tables hash mismatch with the freeze'
    code_now = {os.path.basename(p): hashlib.sha256(open(p, 'rb').read()).hexdigest() for p in sorted(glob.glob(os.path.join(HERE, '*.py')))}
    for k, v in F['code'].items():
        assert code_now.get(k) == v, f'frozen parser code changed: {k}'
    G['tab'] = PA.load_tables(os.path.join(tdir, 'tables.npz'))
    G['pmin'] = pmin
    off, xtok = x_off(tdir)
    G['act'] = activate_masked(G['tab'], wmax, off)
    G['cat'] = torch.load(CATALOG, weights_only=False)['pdg'].long().numpy()
    srcs = sources()
    if limit:
        srcs = srcs[:limit] + [s for s in srcs if s[0] != 'train'][:2]
    # compile once before forking
    d0, _ = load_source(*srcs[-1])
    E0 = K.prep(d0, seed=0)
    run_masked(E0, G['tab'], 0, 50)
    t0 = time.time()
    recs = []
    with mp.get_context('fork').Pool(nproc) as pool:
        for i, r in enumerate(pool.imap_unordered(_job, [(k, p, outdir) for k, p in srcs], chunksize=1)):
            recs.append(r)
            if i % 25 == 0:
                print(f'{i + 1}/{len(srcs)} {time.time() - t0:.0f} s', flush=True)
    wall = time.time() - t0
    recs.sort(key=lambda r: (r['kind'], r['source']))
    B = json.load(open(os.path.join(tdir, 'bumps.json')))
    man = dict(prereg='PREREG61_S0C.json', freeze=F, cell=dict(P_min=pmin, w_max_GeV=wmax), tables_sha256=got,
               deactivated_bumps_planted_X=off, planted_X_tokens=xtok, wall_s=wall, nproc=nproc,
               rows_total=int(sum(r['rows'] for r in recs)),
               files=[dict(kind=r['kind'], source=r['source'], sidecar=r['sidecar'], rows=r['rows'], slots=r['slots'],
                           E0_max=r['E0_max'], rows_9_10=r['rows_9_10']) for r in recs])
    json.dump(man, open(os.path.join(outdir, 'manifest.json'), 'w'), indent=1)
    json.dump(dict(records=recs, bump_info=B['bump_info'], tokens=B['tokens'], class_names=_class_names(B)),
              open(os.path.join(outdir, 'stats_raw.json'), 'w'), default=float)
    print('DONE', round(wall), 's', man['rows_total'], 'rows', flush=True)


def _class_names(B):
    names = {}
    for x in B['bumps']:
        names[f"{x['arity']}_{x['key']}"] = x['cls']
    return names


if __name__ == '__main__':
    main()
