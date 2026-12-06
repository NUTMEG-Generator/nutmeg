"""Test 65 S0P production parse: per-row CANDIDATE lists with pi_line, exact parse marginals and entropy, for the same
sources as the S0C production parse (prod61.py): 446 training shards, val.pt, 16 cohort pieces, 15 ext pieces.

    python prod65.py TABLES_DIR OUTDIR NPROC [--limit N] [--only KIND[,KIND]] [--s0c-mode]

Sidecar format: s0p/PARSE65_FORMAT.md. Planted-X bumps (and level-2 bumps with an X token member) are off, as in S0C.
--s0c-mode: the S0C tables and rule instead (TABLES_DIR = the frozen S0C tables; candidates = P >= 0.8 on bumps with
sigma <= 0.5 MeV, pi := 1): the equivalence check of the candidate generator + resolution against the S0C sidecars.
"""
import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import t61core as K  # noqa: E402
import t65cand as TC  # noqa: E402

RUNS = '${NUTMEG_WORK_DIR:-/tmp/nutmeg}/runs'
TABLE = '${NUTMEG_WORK_DIR:-/tmp/nutmeg}/data/ar_tables/numu_ar40_base500m_v1'
CATALOG = RUNS + '/test33_speed/catalog_cache.pt'
SEALED = RUNS + '/test61_parsed_composites/sealed/X_sealed.json'
S0C_PARSE = RUNS + '/test61_parsed_composites/parse'
MP, MN, MPI = 0.93827208, 0.93956541, 0.13957018
P_OBJ = 0.5
G = {}
M64 = np.uint64(0xFFFFFFFFFFFFFFFF)


def sources():
    out = [('ext', p) for p in sorted(glob.glob(RUNS + '/test47_scaling_test/lane/t24mirror/prep/ext*_*.pt'))]
    out += [('cohort', p) for p in sorted(glob.glob(RUNS + '/test24_pair_lines/prep/cohort_[0-9]*.pt')) if '0x' not in os.path.basename(p)]
    out.append(('val', RUNS + '/test29_pre_t_combined/data/val.pt'))
    out += [('train', p) for p in sorted(glob.glob(os.path.join(TABLE, 'ar_*.pt')))]
    return out


def x_off(B):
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


def activation(tab, on):
    nrow = max(int(tab['nrow']), 1)
    row_qhi = np.full(nrow, -1.0)
    for b in np.nonzero(on)[0]:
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
    return row_qhi, seedmax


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


def _mix(x):
    x = np.asarray(x, np.uint64)
    with np.errstate(over='ignore'):
        z = x + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def _ms_code(cnt):
    """Multiset (species counts [C, 25], each < 16) -> two uint64 codes (lo: species 0..15, hi: 16..24)."""
    c = cnt.astype(np.uint64)
    lo = np.zeros(len(c), np.uint64); hi = np.zeros(len(c), np.uint64)
    for s in range(16):
        lo |= c[:, s] << np.uint64(4 * s)
    for s in range(16, 25):
        hi |= c[:, s] << np.uint64(4 * (s - 16))
    return lo, hi


def signatures(c_row, c_mask, c_inner, c_ptr, code, off):
    """Nested-class signature per candidate: top species multiset and the sorted inner multisets. Returns (sig uint64 hash
    [C], dict hash -> (top species list, [inner lists]))."""
    C = len(c_row)
    cnt = np.zeros((C, 25), np.int64)
    if C == 0:
        return np.zeros(0, np.uint64), {}
    bits = ((c_mask[:, None] >> np.arange(64, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(bool)
    ci, si = np.nonzero(bits)
    sp = code[off[c_row[ci]] + si].astype(np.int64)
    np.add.at(cnt, (ci, sp), 1)
    lo, hi = _ms_code(cnt)
    gidx = np.where(c_inner >= 0, c_ptr[c_row][:, None] + c_inner, -1)
    ilo = np.where(gidx >= 0, lo[np.clip(gidx, 0, None)], M64)
    ihi = np.where(gidx >= 0, hi[np.clip(gidx, 0, None)], M64)
    # sort the (up to 3) inner multisets canonically by (hi, lo): a 3-element sorting network
    H_, L_ = ihi.copy(), ilo.copy()
    for a, b in ((0, 1), (1, 2), (0, 1)):
        sw = (H_[:, a] > H_[:, b]) | ((H_[:, a] == H_[:, b]) & (L_[:, a] > L_[:, b]))
        ha, la = H_[sw, a].copy(), L_[sw, a].copy()
        H_[sw, a], L_[sw, a] = H_[sw, b], L_[sw, b]
        H_[sw, b], L_[sw, b] = ha, la
    with np.errstate(over='ignore'):
        sig = _mix(lo) ^ (_mix(hi + np.uint64(1)) * np.uint64(3))
        for j in range(3):
            sig = _mix(sig ^ _mix(L_[:, j] + np.uint64(7 + j)) ^ (_mix(H_[:, j] + np.uint64(11 + j)) * np.uint64(5)))
    table = {}
    us, ui = np.unique(sig, return_index=True)
    for h, i in zip(us.tolist(), ui.tolist()):
        top = [s for s in range(25) for _ in range(int(cnt[i, s]))]
        inn = []
        for j in range(3):
            if L_[i, j] == M64:
                continue
            l_, h_ = int(L_[i, j]), int(H_[i, j])
            ms = [s for s in range(16) for _ in range((l_ >> (4 * s)) & 15)] + [s for s in range(16, 25) for _ in range((h_ >> (4 * (s - 16))) & 15)]
            inn.append(ms)
        table[int(h)] = (top, inn)
    return sig, table


def s0c_flags(kind, path, R, c_row, c_mask, c_level, c_inner, c_ptr):
    """c_s0c: 1 on candidates that are exactly an S0C chosen group (top-level, or inner of an S0C level-2 group)."""
    sp = os.path.join(S0C_PARSE, f"{kind}__{os.path.basename(path)[:-3]}.npz")
    z = np.load(sp)
    assert int(len(z['row_ptr']) - 1) == R
    g_row = z['g_row'].astype(np.int64); par = z['g_parent'].astype(np.int64); gid = z['g_gid'].astype(np.int64)
    msk = z['g_mask'].astype(np.uint64); lev = z['g_level'].astype(np.int64)
    top = par < 0
    # inner-mask signature per S0C top: sum of mix(inner masks)
    isig = np.zeros(len(g_row), np.uint64)
    tk = g_row * 256 + gid
    ii = np.nonzero(~top)[0]
    with np.errstate(over='ignore'):
        if len(ii):
            pk = g_row[ii] * 256 + par[ii]
            ti = np.nonzero(top)[0]
            o = np.argsort(tk[ti]); tsorted = tk[ti][o]
            pos = np.searchsorted(tsorted, pk)
            tgt = ti[o][pos]
            assert (tk[tgt] == pk).all()
            np.add.at(isig, tgt, _mix(msk[ii]))
        k_s0c = _mix(_mix(g_row.astype(np.uint64)) ^ msk) ^ _mix(lev.astype(np.uint64) * np.uint64(77)) ^ isig
        k_s0c = k_s0c[top]
        C = len(c_row)
        gidx = np.where(c_inner >= 0, c_ptr[c_row][:, None] + c_inner, -1)
        csig = np.zeros(C, np.uint64)
        for j in range(3):
            v = gidx[:, j] >= 0
            csig[v] += _mix(c_mask[gidx[v, j]])
        k_c = _mix(_mix(c_row.astype(np.uint64)) ^ c_mask) ^ _mix(c_level.astype(np.uint64) * np.uint64(77)) ^ csig
    hit = np.isin(k_c, k_s0c)
    flag = hit.copy()
    for j in range(3):
        v = hit & (gidx[:, j] >= 0)
        flag[gidx[v, j]] = True
    n_top_s0c = int(top.sum())
    found = np.isin(k_s0c, k_c[hit])
    n_hit = int(found.sum())
    # S0C chosen groups with no S0P candidate twin (an S0C bump that S0P does not accept): returned so that the caller
    # appends them as pi = 0 candidates (never drawn in S0P; c_s0c = 1 so that the B == A check stays exact)
    ti = np.nonzero(top)[0][~found]
    miss = []
    for t in ti.tolist():
        inn = np.nonzero((par == gid[t]) & (g_row == g_row[t]))[0].tolist()
        miss.append(dict(row=int(g_row[t]), mask=int(msk[t]), level=int(lev[t]), bump=int(z['g_bump'][t]), Q=float(z['g_Q'][t]),
                         P=float(z['g_P'][t]), s=float(z['g_sN'][t]), mass=float(z['g_mass'][t]),
                         inner=[dict(mask=int(msk[i]), bump=int(z['g_bump'][i]), Q=float(z['g_Q'][i]), P=float(z['g_P'][i]),
                                     s=float(z['g_sN'][i]), mass=float(z['g_mass'][i])) for i in inn]))
    return flag.astype(np.int8), dict(s0c_tops=n_top_s0c, s0c_tops_matched=n_hit, s0c_tops_missing=n_top_s0c - n_hit,
                                      s0c_groups=int(len(g_row)), flagged=int(flag.sum())), miss


def append_missing(miss, c_row, C_int, C_mask, C_f, C_inn, qtop, qin, c_s0c):
    """Append S0C-only groups as pi = 0 candidates at the end of their rows (row-local indices of existing candidates
    unchanged). Their S0C bump ids are not S0P bump ids: c_bump = -1 - (S0C bump id)."""
    if not miss:
        return c_row, C_int, C_mask, C_f, C_inn, qtop, qin, c_s0c, np.zeros(len(c_row), np.int8)
    rows_new, I, Mk, F, IN, S0 = [], [], [], [], [], []
    ptr = np.searchsorted(c_row, np.arange(int(c_row.max() if len(c_row) else 0) + 2))
    extra_per_row = {}
    for g in miss:
        r = g['row']
        base = (ptr[r + 1] - ptr[r]) if r + 1 < len(ptr) else 0
        k0 = base + extra_per_row.get(r, 0)
        inner_idx = []
        for d in g['inner']:
            lo, hi = (ptr[r], ptr[r + 1]) if r + 1 < len(ptr) else (0, 0)
            ex = np.nonzero((C_mask[lo:hi] == np.uint64(d['mask'])) & (C_int[lo:hi, 1] == 1))[0]
            if len(ex):
                inner_idx.append(int(ex[0]))
                c_s0c[lo + int(ex[0])] = 1
            else:
                rows_new.append(r); I.append((r, 1, -1 - d['bump'])); Mk.append(d['mask']); F.append((d['Q'], d['P'], d['s'], 0.0, d['mass']))
                IN.append((-1, -1, -1)); S0.append(1)
                inner_idx.append(k0); k0 += 1
        rows_new.append(r); I.append((r, g['level'], -1 - g['bump'])); Mk.append(g['mask']); F.append((g['Q'], g['P'], g['s'], 0.0, g['mass']))
        IN.append(tuple(inner_idx + [-1] * (3 - len(inner_idx)))); S0.append(1)
        k0 += 1
        extra_per_row[r] = k0 - base
    n_old = len(c_row)
    c_row2 = np.r_[c_row, np.asarray(rows_new, np.int64)]
    o = np.argsort(c_row2, kind='stable')
    cat = lambda a, b: np.concatenate((a, np.asarray(b, a.dtype).reshape((-1,) + a.shape[1:])))  # noqa: E731
    extra = np.r_[np.zeros(n_old, np.int8), np.ones(len(rows_new), np.int8)]
    return (c_row2[o], cat(C_int, I)[o], cat(C_mask, Mk)[o], cat(C_f, F)[o], cat(C_inn, IN)[o], cat(qtop, [0.0] * len(I))[o],
            cat(qin, [0.0] * len(I))[o], cat(c_s0c, S0)[o], extra[o])


def _job(args):
    kind, path, outdir = args
    t0 = time.time()
    d, padded = load_source(kind, path)
    tl = time.time() - t0
    R = len(d['off']) - 1
    rec = dict(kind=kind, source=path, rows=int(R), slots=int(len(d['p'])), E0_max=float(d['E0'].max()),
               rows_9_10=int(((d['E0'] >= 9) & (d['E0'] < 10)).sum()))
    E = K.prep(d, seed=0)
    tab = G['tab']
    t1 = time.time()
    cap = max(2 * R, 4096) + TC.MAXITEM
    while True:
        CC = np.zeros((R, TC.NCC), np.int64)
        C_int = np.zeros((cap, 3), np.int64); C_mask = np.zeros(cap, np.uint64); C_f = np.zeros((cap, 5)); C_inn = np.zeros((cap, 3), np.int64)
        nc = TC.cand_range(0, R, E['p'], E['code'], E['msl'], E['off'], E['elig'], tab['row2'], tab['row3'], tab['bump_of'],
                           tab['ptab'], G['pline'], G['on'], tab['b_tok'], G['row_qhi'], G['seedmax'], G['pmin'], G['pobj'],
                           G['use_pi'], CC, C_int, C_mask, C_f, C_inn)
        if nc >= 0:
            break
        cap *= 2
    tc = time.time() - t1
    C_int, C_mask, C_f, C_inn = C_int[:nc], C_mask[:nc], C_f[:nc], C_inn[:nc]
    c_row = C_int[:, 0]
    c_ptr = np.searchsorted(c_row, np.arange(R + 1)).astype(np.int64)
    t2 = time.time()
    qtop = np.zeros(nc); qin = np.zeros(nc); H = np.zeros(R); Hex = np.zeros(R, np.int8)
    cnt = np.zeros(TC.NCC, np.int64)
    TC.enum_rows(R, c_ptr, C_mask, C_int[:, 1].copy(), C_inn, C_f[:, 2].copy(), C_f[:, 3].copy(), qtop, qin, H, Hex, cnt)
    te = time.time() - t2
    t3 = time.time()
    sig, sigtab = signatures(c_row, C_mask, C_inn, c_ptr, E['code'], d['off'])
    c_s0c, s0c_rec, miss = (s0c_flags(kind, path, R, c_row, C_mask, C_int[:, 1], C_inn, c_ptr) if G['s0c_flags']
                            else (np.zeros(nc, np.int8), {}, []))
    c_row, C_int, C_mask, C_f, C_inn, qtop, qin, c_s0c, c_s0conly = append_missing(miss, c_row, C_int, C_mask, C_f, C_inn,
                                                                                  qtop, qin, c_s0c)
    if miss:
        sig = np.r_[sig, np.zeros(len(c_row) - nc, np.uint64)]
        sig2, tab2 = signatures(c_row, C_mask, C_inn, np.searchsorted(c_row, np.arange(R + 1)).astype(np.int64), E['code'], d['off'])
        sig, sigtab = sig2, {**sigtab, **tab2}
        nc = len(c_row)
        c_ptr = np.searchsorted(c_row, np.arange(R + 1)).astype(np.int64)
    s0c_rec['s0c_only_appended'] = int(c_s0conly.sum())
    vclass = np.full(nc, -1, np.int16)
    if G.get('voc') is not None and nc:
        u, inv = np.unique(sig, return_inverse=True)
        lut = np.array([G['voc'].get((tuple(sorted(sigtab[int(h)][0])), tuple(sorted(tuple(sorted(x)) for x in sigtab[int(h)][1]))), -1)
                        for h in u.tolist()], np.int16)
        vclass = lut[inv]
    ts = time.time() - t3
    ncand = np.diff(c_ptr)
    side = dict(rows=np.int64(R), layout=np.array('padded' if padded is not None else 'ragged'), c_ptr=c_ptr,
                c_row=c_row.astype(np.int32), c_mask=C_mask, c_level=C_int[:, 1].astype(np.int8),
                c_inner=C_inn.astype(np.int16), c_bump=C_int[:, 2].astype(np.int16), c_sig=sig,
                c_pi=C_f[:, 3].astype(np.float32), c_s=C_f[:, 2].astype(np.float64), c_P=C_f[:, 1].astype(np.float32),
                c_Q=C_f[:, 0].astype(np.float32), c_mass=C_f[:, 4].astype(np.float32), c_qtop=qtop.astype(np.float32),
                c_qin=qin.astype(np.float32), c_s0c=c_s0c, c_s0conly=c_s0conly, c_vclass=vclass, row_H=H.astype(np.float32), row_Hexact=Hex,
                row_ncand=ncand.astype(np.int16))
    name = f"{kind}__{os.path.basename(path)[:-3]}.npz"
    np.savez_compressed(os.path.join(outdir, name + '.tmp.npz'), **side)
    os.replace(os.path.join(outdir, name + '.tmp.npz'), os.path.join(outdir, name))
    rec.update(sidecar=name, cand=int(nc), cand_max=int(ncand.max()) if R else 0, rows_with_cand=int((ncand > 0).sum()),
               ncand_hist=np.bincount(np.minimum(ncand, 63), minlength=64).tolist(),
               cand_by_bump=np.bincount(C_int[:, 2][C_int[:, 2] >= 0], minlength=len(tab['b_sig'])).tolist(),
               qtop_by_bump=np.bincount(C_int[:, 2][C_int[:, 2] >= 0], weights=qtop[C_int[:, 2] >= 0], minlength=len(tab['b_sig'])).tolist(),
               pi_by_bump=np.bincount(C_int[:, 2][C_int[:, 2] >= 0], weights=C_f[C_int[:, 2] >= 0, 3], minlength=len(tab['b_sig'])).tolist(),
               qtop_by_sig={str(k): float(v) for k, v in zip(*_sum_by(sig, qtop))},
               pi_by_sig={str(k): float(v) for k, v in zip(*_sum_by(sig, C_f[:, 3]))},
               n_by_sig={str(k): int(v) for k, v in zip(*_sum_by(sig, np.ones(nc)))},
               H_sum=float(H.sum()), H_max=float(H.max()) if R else 0.0, rows_H_approx=int((Hex == 0).sum()),
               item_overflow=int(CC[:, 7].sum()), comp_max=int(cnt[8]), rand_max=int(cnt[9]), mc_comps=int(cnt[10]),
               enum_packs=int(cnt[11]), t_load=tl, t_cand=tc, t_enum=te, t_sig=ts, t_total=time.time() - t0, **s0c_rec)
    rec['sigtab'] = {str(k): v for k, v in sigtab.items()}
    return rec


def _sum_by(k, w):
    if len(k) == 0:
        return [], []
    u, inv = np.unique(k, return_inverse=True)
    return u.tolist(), np.bincount(inv, weights=w).tolist()


def main():
    import multiprocessing as mp
    import torch
    tdir, outdir, nproc = sys.argv[1], sys.argv[2], int(sys.argv[3])
    limit = int(sys.argv[sys.argv.index('--limit') + 1]) if '--limit' in sys.argv else None
    only = sys.argv[sys.argv.index('--only') + 1].split(',') if '--only' in sys.argv else None
    s0c_mode = '--s0c-mode' in sys.argv
    os.makedirs(outdir, exist_ok=True)
    tab = {k: v for k, v in np.load(os.path.join(tdir, 'tables.npz')).items()}
    B = json.load(open(os.path.join(tdir, 'bumps.json')))
    off, xtok = x_off(B)
    rep_off = []
    if not s0c_mode and os.path.exists(os.path.join(tdir, 'replication.json')):
        rep_off = [x['bump'] for x in json.load(open(os.path.join(tdir, 'replication.json')))['removed']]
        off = sorted(set(off) | set(rep_off))
    peak_off = []
    if '--off-json' in sys.argv:                      # v2: bumps failing the peak-shape test (peak65.py)
        peak_off = [int(b) for b in json.load(open(sys.argv[sys.argv.index('--off-json') + 1]))['removed']]
        off = sorted(set(off) | set(peak_off))
    G['voc'] = None
    if '--voc' in sys.argv:
        V = json.load(open(sys.argv[sys.argv.index('--voc') + 1]))
        G['voc'] = {(tuple(sorted(c['top'])), tuple(sorted(tuple(sorted(x)) for x in c['inner']))): i for i, c in enumerate(V['classes'])}
    if s0c_mode:
        on = tab['b_sig'] <= 0.0005
        on[np.asarray(off, np.int64)] = False
        G.update(pline=np.zeros((1, 1), np.float32), pmin=0.8, pobj=0.8, use_pi=False, s0c_flags=False)
    else:
        pl = np.load(os.path.join(tdir, 'pline.npz'))
        on = pl['b_acc'].copy()
        on[np.asarray(off, np.int64)] = False
        G.update(pline=pl['pline'], pmin=0.0, pobj=P_OBJ, use_pi=True, s0c_flags=True)
    G['tab'] = tab
    G['on'] = on
    G['row_qhi'], G['seedmax'] = activation(tab, on)
    G['cat'] = torch.load(CATALOG, weights_only=False)['pdg'].long().numpy()
    srcs = sources()
    if only:
        srcs = [s for s in srcs if s[0] in only]
    if limit:
        srcs = srcs[:limit]
    d0, _ = load_source(*srcs[0])
    E0 = K.prep(d0, seed=0)
    R0 = min(200, len(d0['off']) - 1)
    CC = np.zeros((R0, TC.NCC), np.int64)
    TC.cand_range(0, R0, E0['p'], E0['code'], E0['msl'], E0['off'], E0['elig'], tab['row2'], tab['row3'], tab['bump_of'],
                  tab['ptab'], G['pline'], G['on'], tab['b_tok'], G['row_qhi'], G['seedmax'], G['pmin'], G['pobj'], G['use_pi'],
                  CC, np.zeros((R0 * 4 + TC.MAXITEM, 3), np.int64), np.zeros(R0 * 4 + TC.MAXITEM, np.uint64),
                  np.zeros((R0 * 4 + TC.MAXITEM, 5)), np.zeros((R0 * 4 + TC.MAXITEM, 3), np.int64))
    TC.enum_rows(1, np.array([0, 0]), np.zeros(1, np.uint64), np.zeros(1, np.int64), np.zeros((1, 3), np.int64), np.zeros(1),
                 np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1, np.int8), np.zeros(TC.NCC, np.int64))
    t0 = time.time()
    recs = []
    sigtab = {}
    with mp.get_context('fork').Pool(nproc) as pool:
        for i, r in enumerate(pool.imap_unordered(_job, [(k, p, outdir) for k, p in srcs], chunksize=1)):
            sigtab.update(r.pop('sigtab'))
            recs.append(r)
            if i % 25 == 0 or i == len(srcs) - 1:
                print(f'{i + 1}/{len(srcs)} {time.time() - t0:.0f} s {r["kind"]} {os.path.basename(r["source"])} cand {r["cand"]} '
                      f'max {r["cand_max"]} t {r["t_total"]:.1f} s', flush=True)
    wall = time.time() - t0
    recs.sort(key=lambda r: (r['kind'], r['source']))
    man = dict(mode='s0c' if s0c_mode else 's0p', tables=tdir, cell=dict(P_OBJ=G['pobj'], pmin=G['pmin'], use_pi=G['use_pi']),
               active_bumps=int(on.sum()), deactivated_bumps=off, deactivated_replication=rep_off, deactivated_peakshape=peak_off,
               version=sys.argv[sys.argv.index('--version') + 1] if '--version' in sys.argv else 'v1', planted_X_tokens=xtok,
               voc=sys.argv[sys.argv.index('--voc') + 1] if '--voc' in sys.argv else None, wall_s=wall, nproc=nproc,
               rows_total=int(sum(r['rows'] for r in recs)), cand_total=int(sum(r['cand'] for r in recs)),
               cand_max=int(max(r['cand_max'] for r in recs)),
               files=[dict(kind=r['kind'], source=r['source'], sidecar=r['sidecar'], rows=r['rows'], slots=r['slots'],
                           E0_max=r['E0_max'], rows_9_10=r['rows_9_10'], cand=r['cand'], cand_max=r['cand_max'],
                           s0c_tops=r.get('s0c_tops'), s0c_tops_missing=r.get('s0c_tops_missing')) for r in recs])
    tag = '' if not only else '_' + '_'.join(only)
    json.dump(man, open(os.path.join(outdir, f'manifest{tag}.json'), 'w'), indent=1)
    json.dump(dict(records=recs, signatures=sigtab), open(os.path.join(outdir, f'stats_raw{tag}.json'), 'w'), default=float)
    print('DONE', round(wall), 's', man['rows_total'], 'rows', man['cand_total'], 'candidates, max/row', man['cand_max'], flush=True)


if __name__ == '__main__':
    main()
