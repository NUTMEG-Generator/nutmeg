"""Test 61 Stage 1: batch builder side -- the parsed structure of every row (sidecar groups carried as row fields g61_top
[B, NT] / g61_sub [B, NT, 3], member bit masks), its validity in the structure family (cmp61.validate_groups), the
single path's program (cmp61.path_program) and the flat tensors the model evaluates. Geometry of every split term, gate
context and pattern: Test 59's (bld59.term_fields / gate_fields / pattern_fields, with cmp59's constants set by
cmp61.configure).

geo['c61'] keys: the Test 59 term / gate / pattern / decision tensors (t_*, g_*, pt_*, d_g, d_pat) plus
  path_row, path_ref   the references summing to log p(x, z) per row, into the vector
                       [0 | lp (B*Mb) | lp_pre_tail (B*Mb) | split terms (NT) | decisions (ND)]
  has_grp [B]          the row carries at least one (valid) group (rows without: only gate-close decisions are referenced,
                       their kinematics are T51's own total, bitwise)
  n_grp, n_drop, drop_why   parsed groups kept / dropped (and why) in this batch
Empty-row gates (K = 0 everywhere) are found by a vectorised count test, equal to cmp61.exists_top (checked).
"""
from __future__ import annotations

import os

import numpy as np
import torch

import cmp61 as CM
import bld59 as B59
from bld59 import row_consts, term_fields, gate_fields, pattern_fields, _elig_bits, _i64, N_ROLE, N_X, N_GF, N_PF  # noqa: F401

NT_ROW = 6
NSUB = 3
_installed = {}
# species codes (copied from the S0C parser's t61core.SP, species only, no masses)
SP = {22: 1, 111: 2, 211: 3, -211: 4, 321: 5, -321: 6, 311: 7, -311: 7, 130: 7, 310: 7, 2212: 8, -2212: 9, 2112: 10,
      -2112: 11, 3122: 12, -3122: 13, 3222: 14, 3112: 15, 3212: 16, 11: 19, -11: 20, 13: 21, -13: 22, 12: 23, -12: 23,
      14: 23, -14: 23, 16: 23, -16: 23, 15: 24, -15: 24}
OTHER_BARYON, OTHER_MESON, OTHER = 17, 18, 24
CATALOG = '${NUTMEG_WORK_DIR:-/tmp/nutmeg}/runs/test59_recursive_subsystems/data/catalog_cache.pt'
_SPC = {}


def species_code(pdg):
    pdg = np.asarray(pdg, np.int64)
    out = np.full(pdg.shape, OTHER, np.int64)
    a = np.abs(pdg)
    out[(a >= 1000) & (a < 10000)] = OTHER_BARYON
    out[(a >= 100) & (a < 1000)] = OTHER_MESON
    for c, v in SP.items():
        out[pdg == c] = v
    return out


def spc_table(dev):
    """class index -> species code (tensor on dev)."""
    k = str(dev)
    if k not in _SPC:
        pdg = torch.load(os.environ.get('SC_CATALOG61', CATALOG), weights_only=False)['pdg'].long().numpy()
        _SPC[k] = torch.tensor(species_code(pdg), dtype=torch.int64, device=dev)
    return _SPC[k]


# ================================================================================================ sidecars -> row fields
def side_groups(path, nrows=None):
    """Production sidecar (PARSE61_FORMAT.md) -> (tops [R, NT_ROW] int64, subs [R, NT_ROW, NSUB] int64, overflow dict)."""
    z = np.load(path)
    R = int(len(z['row_ptr']) - 1)
    if nrows is not None:
        assert R == nrows, (path, R, nrows)
    tops = np.zeros((R, NT_ROW), np.int64)
    subs = np.zeros((R, NT_ROW, NSUB), np.int64)
    g_row = z['g_row'].astype(np.int64); par = z['g_parent'].astype(np.int64); gid = z['g_gid'].astype(np.int64)
    msk = z['g_mask'].astype(np.uint64).astype(np.int64); fst = z['g_first'].astype(np.int64)
    ov = dict(tops=0, subs=0)
    ti = np.nonzero(par < 0)[0]
    if len(ti):
        o = np.lexsort((fst[ti], g_row[ti])); ti = ti[o]
        rt = g_row[ti]
        start = np.r_[0, np.nonzero(np.diff(rt))[0] + 1]
        rank = np.arange(len(ti)) - np.repeat(start, np.diff(np.r_[start, len(ti)]))
        keep = rank < NT_ROW
        ov['tops'] = int((~keep).sum())
        tops[rt[keep], rank[keep]] = msk[ti[keep]]
        key_t = rt * 256 + gid[ti]
        ks = np.argsort(key_t); key_sorted = key_t[ks]; rank_sorted = rank[ks]
        ii = np.nonzero(par >= 0)[0]
        if len(ii):
            o = np.lexsort((fst[ii], par[ii], g_row[ii])); ii = ii[o]
            kp = g_row[ii] * 256 + par[ii]
            pos = np.searchsorted(key_sorted, kp)
            assert (key_sorted[pos] == kp).all()
            prank = rank_sorted[pos]
            grp = g_row[ii] * 256 + par[ii]
            st2 = np.r_[0, np.nonzero(np.diff(grp))[0] + 1]
            irank = np.arange(len(ii)) - np.repeat(st2, np.diff(np.r_[st2, len(ii)]))
            keep = (irank < NSUB) & (prank < NT_ROW)
            ov['subs'] = int((~keep).sum())
            subs[g_row[ii][keep], prank[keep], irank[keep]] = msk[ii][keep]
    return tops, subs, ov


def attach(d, path):
    """Add the sidecar groups of `path` to a source dict d (ragged shard or padded table) as row fields."""
    R = int(len(d['n'])) if 'n' in d else int(d['slot_mask'].shape[0])
    tops, subs, ov = side_groups(path, R)
    d['g61_top'] = torch.from_numpy(tops)
    d['g61_sub'] = torch.from_numpy(subs)
    return ov


def side_path(src, kind):
    root = os.environ.get('SC_PARSE61', '${NUTMEG_WORK_DIR:-/tmp/nutmeg}/runs/test61_parsed_composites/parse')
    stem = os.path.splitext(os.path.basename(src))[0]
    return os.path.join(root, f'{kind}__{stem}.npz')


# ================================================================================================ empty-structure gates (vectorised)
def sig_tensor(dev):
    k = ('sig', str(dev), len(CM._SIGV))
    if k not in _SPC:
        _SPC[k] = torch.tensor(CM._SIGV, dtype=torch.int64, device=dev)
    return _SPC[k]


def exists_top_t(sp, eb, K, j, n):
    """Vectorised cmp61.exists_top for rows (sp [N, Mb] species, eb [N] eligible bits, K [N] claimed bits, j [N] slot,
    n [N] slot counts). Count test over the window (j, j + LWIN - 1] of eligible unclaimed independent slots."""
    dev = sp.device
    N, Mb = sp.shape
    V = sig_tensor(dev)
    if not len(V) or N == 0:
        return torch.zeros(N, dtype=torch.bool, device=dev)
    ar = torch.arange(Mb, device=dev)[None]
    inw = (ar > j[:, None]) & (ar < (j + CM.LWIN)[:, None]) & (ar < (n - 1)[:, None])
    ok = inw & ((eb[:, None] >> ar) & 1).bool() & ~((K[:, None] >> ar) & 1).bool()
    oh = torch.nn.functional.one_hot(sp.clamp(0, CM.NSP - 1), CM.NSP)
    cnt = (oh * ok[..., None]).sum(1)
    spj = sp.gather(1, j.clamp_max(Mb - 1)[:, None])[:, 0]
    cnt = cnt + torch.nn.functional.one_hot(spj, CM.NSP)
    has_j = V[:, spj].T >= 1
    fit = (cnt[:, None, :] >= V[None]).all(2)
    win_any = ok.any(1)
    eligj = ((eb >> j) & 1).bool()
    return (has_j & fit).any(1) & win_any & eligj & (j < n - 1)


def empty_gates_t(sp, eb, n, Mb):
    """(row, slot) of every main-context gate of the empty structure, row-major order."""
    dev = sp.device
    B = sp.shape[0]
    bb = torch.arange(B, device=dev).repeat_interleave(Mb)
    jj = torch.arange(Mb, device=dev).repeat(B)
    ex = exists_top_t(sp[bb], eb[bb], torch.zeros_like(bb), jj, n[bb])
    return bb[ex], jj[ex]


# ================================================================================================ programs
def row_groups(bt, b):
    out = []
    for k in range(NT_ROW):
        C = int(bt['g61_top'][b, k])
        if C:
            ss = tuple(int(x) for x in bt['g61_sub'][b, k] if int(x))
            out.append((C, ss))
    return out


def programs(bt, Mb, geo, drop_all=False):
    """Validated groups and path programs of the rows with groups (CPU). drop_all: the empty structure for every row."""
    dev = bt['p'].device
    p = bt['p'][:, :Mb].double().cpu().numpy()
    m = geo['cst']['m'][:, :Mb].double().cpu().numpy()
    n = geo['n'].cpu().numpy()
    ls = geo['wl50_slot'].cpu().numpy(); lok = geo['wl50_ok'].cpu().numpy()
    trow = set(geo['trow'].cpu().tolist())
    eb = _elig_bits(n, ls, lok)
    sp = spc_table(dev)[bt['classes'][:, :Mb].long()].cpu().numpy()
    has = np.zeros(len(n), bool)
    if not drop_all and 'g61_top' in bt:
        has = (bt['g61_top'] != 0).any(1).cpu().numpy()
        tops = bt['g61_top'].cpu().numpy(); subs = bt['g61_sub'].cpu().numpy()
    progs, why, nkeep, ngrp = {}, {}, 0, 0
    for b in np.nonzero(has)[0].tolist():
        nb = int(n[b])
        gs = []
        for k in range(NT_ROW):
            C = int(tops[b, k])
            if C:
                gs.append((C, tuple(int(x) for x in subs[b, k] if int(x))))
        ngrp += len(gs)
        kept, w = CM.validate_groups(gs, p[b, :nb], m[b, :nb], sp[b, :nb], nb, int(eb[b]))
        for r, c in w.items():
            why[r] = why.get(r, 0) + c
        if not kept:
            has[b] = False
            continue
        nkeep += len(kept)
        progs[b] = CM.path_program(p[b, :nb], m[b, :nb], sp[b, :nb], nb, int(eb[b]), b in trow, kept)
    return progs, has, eb, sp, dict(n_grp=ngrp, n_keep=nkeep, why=why)


def assemble(bt, Mb, geo, progs, has, eb, sp_np, info):
    dev = bt['p'].device
    B = len(has)
    BM = B * Mb
    T, Gt, Pt, Dt = [], [], [], []
    GRC, GRF = [], []                                     # 61': remainder-gate candidate bits and flag per program gate
    St, Op = [], []                                       # pointer steps (g, kind, P, last, stop_ok, chosen option row)
    t_off, d_off, s_off = {}, {}, {}
    prow, pref_kind, pref_val = [], [], []               # path refs before the global offsets are known
    for b in sorted(progs):
        pr, refs = progs[b]
        t_off[b] = len(T); d_off[b] = len(Dt); s_off[b] = len(St)
        g0 = len(Gt)
        for s in pr.terms:
            T.append((b,) + s)
        for gi_, g in enumerate(pr.gates):
            Gt.append((b, g[0], g[1], g[2], g[3], g[4]))
            rc_ = getattr(pr, 'remc', {}).get(gi_, (0, 0))
            GRC.append(rc_[0]); GRF.append(rc_[1])
        for gi, ch in pr.decs:
            Dt.append((g0 + gi, -1 if ch < 0 else 0))
        for gi, kind_, P, last, opts, stop_ok, ch in pr.steps:
            si = len(St)
            row0 = len(Op)
            for k in opts:
                Op.append((si, k))
            if stop_ok:
                Op.append((si, -1))
            chosen = row0 + ch if ch >= 0 else len(Op) - 1
            assert ch >= 0 or stop_ok
            St.append((g0 + gi, kind_, P, last, int(stop_ok), chosen, len(opts) + int(stop_ok)))
        for kind, v in refs:
            prow.append(b)
            if kind == 'lp':
                pref_kind.append(1); pref_val.append(b * Mb + v)
            elif kind == 'lpt':
                pref_kind.append(2); pref_val.append(b * Mb + v)
            elif kind == 't':
                pref_kind.append(3); pref_val.append(t_off[b] + v)
            elif kind == 'd':
                pref_kind.append(4); pref_val.append(d_off[b] + v)
            else:
                pref_kind.append(5); pref_val.append(s_off[b] + v)
    # empty rows: close decisions at every gate of the empty structure (vectorised)
    n = geo['n']
    sp_t = torch.tensor(sp_np, dtype=torch.int64, device=dev)
    eb_t = _i64([int(x) for x in eb], dev)
    has_t = torch.tensor(has, dtype=torch.bool, device=dev)
    eg_b, eg_j = empty_gates_t(sp_t, eb_t, n, Mb)
    keep = ~has_t[eg_b]
    eg_b, eg_j = eg_b[keep], eg_j[keep]
    NG0, ND0 = len(Gt), len(Dt)
    NE = len(eg_b)
    NT_, NG, NP, ND = len(T), NG0 + NE, len(Pt), ND0 + NE
    o_t = 1 + 2 * BM
    o_d = o_t + NT_
    o_s = o_d + ND
    kind = np.asarray(pref_kind, np.int64); val = np.asarray(pref_val, np.int64)
    base = np.where(kind == 1, 1, np.where(kind == 2, 1 + BM, np.where(kind == 3, o_t, np.where(kind == 4, o_d, o_s))))
    path_row = torch.tensor(np.asarray(prow, np.int64), dtype=torch.int64, device=dev)
    path_ref = torch.tensor(base + val, dtype=torch.int64, device=dev)
    path_row = torch.cat((path_row, eg_b))
    path_ref = torch.cat((path_ref, o_d + ND0 + torch.arange(NE, device=dev)))
    c61 = dict(B=B, Mb=Mb, NT=NT_, NG=NG, NP=NP, ND=ND, path_row=path_row, path_ref=path_ref, has_grp=has_t,
               n_grp=info['n_grp'], n_keep=info['n_keep'], drop_why=info['why'])
    c61.update(B59.term_geometry(bt, Mb, geo, T, dev))
    # gates: program gates first, then the empty-row gates (main context, K = 0)
    GA = np.array([g for g in Gt], dtype=np.int64).reshape(-1, 6)
    GA_t = torch.tensor(GA, dtype=torch.int64, device=dev)
    z_ = torch.zeros_like(eg_b)
    GE = torch.stack((eg_b, z_, eg_j, z_, z_, z_), 1)
    GA_all = torch.cat((GA_t, GE), 0)
    c61.update(_gate_geometry(bt, Mb, geo, GA_all, Pt, eb_t, dev))
    c61['g_rc'] = torch.cat((_i64(GRC, dev) if GRC else torch.zeros(0, dtype=torch.int64, device=dev), torch.zeros(NE, dtype=torch.int64, device=dev)))
    c61['g_rf'] = torch.cat((torch.tensor(GRF, dtype=torch.int64, device=dev), torch.zeros(NE, dtype=torch.int64, device=dev)))
    c61.update(_remx_geometry(bt, Mb, geo, T, c61, dev))
    d_g = torch.tensor([d[0] for d in Dt], dtype=torch.int64, device=dev)
    d_pat = torch.tensor([d[1] for d in Dt], dtype=torch.int64, device=dev)
    c61['d_g'] = torch.cat((d_g, NG0 + torch.arange(NE, device=dev)))
    c61['d_pat'] = torch.cat((d_pat, torch.full((NE,), -1, dtype=torch.int64, device=dev)))
    c61.update(_step_geometry(bt, Mb, geo, St, Op, c61, dev))
    return c61


def _step_geometry(bt, Mb, geo, St, Op, c61, dev):
    """Pointer steps and their options: prefix-only features (the model adds the slot embeddings)."""
    NS, NO = len(St), len(Op)
    if NS == 0:
        z = torch.zeros(0, dtype=torch.int64, device=dev)
        return dict(st_n=0, op_n=0, st_g=z, op_s=z)
    S_ = torch.tensor([(x[0], x[1], x[3], x[4], x[5], x[6]) for x in St], dtype=torch.int64, device=dev)
    st_g, st_kind, st_last, st_stop, st_ch, st_nopt = (S_[:, k] for k in range(6))
    st_P = _i64([x[2] for x in St], dev)
    O_ = torch.tensor(Op, dtype=torch.int64, device=dev)
    op_s, op_slot = O_[:, 0], O_[:, 1]
    gb = c61['g_b'][st_g]
    win0 = c61['g_win0'][st_g]
    m = geo['cst']['m'][:, :Mb].double()
    sumP = B59.GO.sum_m(m, gb, st_P, Mb)
    sizeP = B59.GO.popcount(st_P, Mb).double()
    L = float(CM.LWIN)
    st_feat = torch.stack((sizeP / CM.KMAX, sumP, st_kind.double(), (st_last - win0).double() / L, st_nopt.double() / L,
                           st_stop.double()), -1)
    is_stop = op_slot < 0
    k = op_slot.clamp_min(0)
    ob = gb[op_s]
    mk = m[ob, k.clamp_max(Mb - 1)]
    op_feat = torch.stack((is_stop.double(), torch.where(is_stop, torch.zeros_like(mk), (k - win0[op_s]).double() / L),
                           torch.where(is_stop, torch.zeros_like(mk), (k - st_last[op_s]).double() / L),
                           torch.where(is_stop, torch.zeros_like(mk), mk)), -1)
    return dict(st_n=NS, op_n=NO, st_g=st_g, st_kind=st_kind, st_P=st_P, st_last=st_last, st_ch=st_ch, st_feat=st_feat,
                op_s=op_s, op_slot=op_slot, op_feat=op_feat, op_b=ob)


def _gate_geometry(bt, Mb, geo, G_, Pt, eb_t, dev):
    if not len(G_):
        z = torch.zeros(0, dtype=torch.int64, device=dev)
        return dict(g_b=z, g_n=0, pt_n=0, pt_g=z)
    import en50
    rc = row_consts(bt, Mb, geo)
    gb, gkind, gj, gKC, gR, gns = (G_[:, k] for k in range(6))
    budget = en50.b_scalar(en50.tf_budget(geo)[:, :Mb].double())
    feat, win0, wflags = gate_fields(rc, eb_t, gb, gkind, gj, gKC, gR, gns, Mb, budget, geo['wl50'][:, :Mb])
    ptg = torch.tensor([x[0] for x in Pt], dtype=torch.int64, device=dev)
    ptbits = _i64([x[1] for x in Pt], dev)
    pf = pattern_fields(rc, gb, gkind, gj, win0, ptg, ptbits, Mb) if len(Pt) else torch.zeros(0, N_PF + CM.LWIN, dtype=torch.float64, device=dev)
    return dict(g_b=gb, g_kind=gkind, g_j=gj, g_KC=gKC, g_R=gR, g_feat=feat, g_win0=win0, g_wflags=wflags, g_n=len(G_),
                pt_g=ptg, pt_bits=ptbits, pt_feat=pf, pt_n=len(Pt), eb_t=eb_t)


def c61_geometry(bt, Mb, geo, drop_all=False):
    progs, has, eb, sp, info = programs(bt, Mb, geo, drop_all=drop_all)
    return assemble(bt, Mb, geo, progs, has, eb, sp, info)


def install_geometry(GF):
    if _installed.get(id(GF)):
        return
    base = GF.geometry

    def geometry(bt, Mb, rule=None, switch=False):
        geo = base(bt, Mb, rule, switch)
        if 'g61_top' in bt:
            geo['c61'] = c61_geometry(bt, Mb, geo)
        return geo
    GF.geometry = geometry
    _installed[id(GF)] = True


def remx_fields(m, tb, M, kap, restb, MS, sizeS, Mb):
    """61': inputs of the excess head for a split's REST that is a remainder inner group (prefix-only given the split's
    system and object): excess window [0, min(DELTA, kap)], member / gap bits, excess features, role (code 4; MS = the
    parent top's committed mass, sizeS its size). Shared formulas with the sampler (pret61)."""
    xshi = torch.minimum(torch.full_like(kap, CM.DELTA), kap.clamp_min(0))
    f_, l_, gbits = B59.GO.span_gaps(restb, Mb)
    nrest = B59.GO.popcount(restb, Mb)
    sx = B59.GO.sum_m(m, tb, restb, Mb)
    xfeat = B59.GO.xfeats(nrest, sx, xshi, M, torch.ones_like(nrest, dtype=torch.bool), l_ - f_ + 1, B59.GO.popcount(gbits, Mb))
    one = torch.ones_like(nrest, dtype=torch.bool)
    role = B59.GO.role_feats(torch.full_like(nrest, 4), M, MS, kap, nrest, sizeS, ~one, one)
    return xshi, gbits, xfeat, role


def _remx_geometry(bt, Mb, geo, T, c61, dev):
    NT = len(T)
    if NT == 0:
        return dict(t_remx=torch.zeros(0, dtype=torch.bool, device=dev))
    remx = torch.tensor([t[10] if len(t) > 10 else 0 for t in T], dtype=torch.bool, device=dev)
    if not bool(remx.any()):
        return dict(t_remx=remx)
    rc = row_consts(bt, Mb, geo)
    tb, tj = c61['t_b'], c61['t_j']
    restb = _i64([t[6] for t in T], dev); Sb = _i64([t[9] for t in T], dev)
    M = c61['t_kap'] + c61['t_Mo'] + c61['t_lo']
    MS = torch.where(Sb != 0, B59.mass_of(B59.GO.sum_p(rc['p'], tb, Sb, Mb)), torch.zeros_like(M))
    xshi, gbits, xfeat, role = remx_fields(rc['m'], tb, M, c61['t_kap'], restb, MS, B59.GO.popcount(Sb, Mb), Mb)
    return dict(t_remx=remx, t_xs2=c61['t_xi'], t_xshi2=xshi, t_xbits2=restb, t_gbits2=gbits, t_xfeat2=xfeat, t_rolex2=role)
