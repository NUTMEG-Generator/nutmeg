"""Test 62 Stage 1a: batch builder side of the class-first structure (cmp62). Row fields, sidecars, term / gate / remainder
geometry are Test 61's (bld61, unchanged); this file builds the class-first path programs and the flat tensors:

geo['c62'] keys: Test 61's term / gate / remainder tensors (t_*, g_*, t_remx ...) plus
  d_g, d_cls, d_adm      main-gate class decisions: gate index, class (-1 = none), admissible classes [ND, NCLS]
  id_g, id_cls, io_s, io_code, id_ch   inner decisions (>= 2 options): gate, top class, flat options (decision, code),
                         chosen option row
  st_* / op_*            pointer steps (>= 2 options): gate, kind, class, P bits, last, features; options (step, slot)
  path_row, path_ref     references summing to log p(x, z) into [0 | lp (B*Mb) | lpt (B*Mb) | terms (NT) | class decisions
                         (ND) | inner decisions (NI) | pointer steps (NS)]
  s_row, s_ref           the structure references only, into [class decisions | inner decisions | pointer steps]
  has_grp, n_grp, n_keep, drop_why
struct_only=True (Stage 2a head training) skips the term and remainder geometry (the structure terms do not use it)."""
from __future__ import annotations

import numpy as np
import torch

import cmp61 as CM61
import cmp62 as CM
import bld61 as BL61
import bld59 as B59
from bld59 import _elig_bits, _i64

_installed = {}
_CACHE = {}
STRUCT_ONLY = False


def _t(name, dev):
    k = (name, str(dev), CM.NCLS)
    if k not in _CACHE:
        _CACHE[k] = torch.tensor({'top': CM._TOPV, 'dir': CM._DIRV, 'inv': CM._INV, 'cinn': CM._CINN}[name], dtype=torch.int64, device=dev)
    return _CACHE[k]


# ================================================================================================ vectorised choice sets
def class_adm_t(sp, eb, K, j, n):
    """Vectorised cmp62.class_admissible: rows (sp [N, Mb] species, eb [N] eligible bits, K [N] claimed bits, j [N] slot,
    n [N] slot counts) -> bool [N, NCLS]."""
    dev = sp.device
    N, Mb = sp.shape
    V = _t('top', dev)
    if N == 0:
        return torch.zeros(0, CM.NCLS, dtype=torch.bool, device=dev)
    ar = torch.arange(Mb, device=dev)[None]
    inw = (ar > j[:, None]) & (ar < (j + CM61.LWIN)[:, None]) & (ar < (n - 1)[:, None])
    ok = inw & ((eb[:, None] >> ar) & 1).bool() & ~((K[:, None] >> ar) & 1).bool()
    oh = torch.nn.functional.one_hot(sp.clamp(0, CM.NSP - 1), CM.NSP)
    cnt = (oh * ok[..., None]).sum(1)
    spj = sp.gather(1, j.clamp_max(Mb - 1)[:, None])[:, 0]
    cnt = cnt + torch.nn.functional.one_hot(spj, CM.NSP)
    has_j = V[:, spj].T >= 1
    fit = (cnt[:, None, :] >= V[None]).all(2)
    eligj = ((eb >> j) & 1).bool() & (j < n - 1) & ok.any(1)
    return has_j & fit & eligj[:, None]


def need_options_t(cand, need, last, sp):
    """Vectorised cmp62.need_options: cand [N] candidate slot bits, need [N, NSP], last [N], sp [N, M] -> bool [N, M]."""
    dev = sp.device
    N, M = sp.shape
    ar = torch.arange(M, device=dev)[None]
    cm = ((cand[:, None] >> ar) & 1).bool() & (ar > last[:, None])
    oh = torch.nn.functional.one_hot(sp.clamp(0, CM.NSP - 1), CM.NSP) * cm[..., None]
    suf = oh.flip(1).cumsum(1).flip(1) - oh                  # counts strictly after each slot
    nk = need.gather(1, sp.clamp(0, CM.NSP - 1))             # need of each slot's species
    need2 = need[:, None, :] - torch.nn.functional.one_hot(sp.clamp(0, CM.NSP - 1), CM.NSP)
    return cm & (nk > 0) & (suf >= need2).all(-1)


def empty_gates_t(sp, eb, n, Mb):
    """(row, slot, admissible classes) of every main-context gate of the empty structure, row-major order."""
    dev = sp.device
    B = sp.shape[0]
    bb = torch.arange(B, device=dev).repeat_interleave(Mb)
    jj = torch.arange(Mb, device=dev).repeat(B)
    adm = class_adm_t(sp[bb], eb[bb], torch.zeros_like(bb), jj, n[bb])
    ex = adm.any(1)
    return bb[ex], jj[ex], adm[ex]


# ================================================================================================ programs
def programs(bt, Mb, geo, drop_all=False):
    """Validated groups (with classes) and path programs of the rows with groups (CPU)."""
    dev = bt['p'].device
    p = bt['p'][:, :Mb].double().cpu().numpy()
    m = geo['cst']['m'][:, :Mb].double().cpu().numpy()
    n = geo['n'].cpu().numpy()
    ls = geo['wl50_slot'].cpu().numpy(); lok = geo['wl50_ok'].cpu().numpy()
    trow = set(geo['trow'].cpu().tolist())
    eb = _elig_bits(n, ls, lok)
    sp = BL61.spc_table(dev)[bt['classes'][:, :Mb].long()].cpu().numpy()
    has = np.zeros(len(n), bool)
    if not drop_all and 'g61_top' in bt:
        has = (bt['g61_top'] != 0).any(1).cpu().numpy()
        tops = bt['g61_top'].cpu().numpy(); subs = bt['g61_sub'].cpu().numpy()
    progs, why, nkeep, ngrp = {}, {}, 0, 0
    for b in np.nonzero(has)[0].tolist():
        nb = int(n[b])
        gs = []
        for k in range(BL61.NT_ROW):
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
        progs[b][0].z62 = {int(C_): int(cls_) for C_, ss_, cls_ in kept}      # Test 62 2b: top class per group (xcls62)
    return progs, has, eb, sp, dict(n_grp=ngrp, n_keep=nkeep, why=why)


def assemble(bt, Mb, geo, progs, has, eb, sp_np, info, struct_only=None):
    struct_only = STRUCT_ONLY if struct_only is None else struct_only
    dev = bt['p'].device
    B = len(has)
    BM = B * Mb
    T, Gt, Dt, Id, Io, St, Op = [], [], [], [], [], [], []
    t_off, d_off, i_off, s_off = {}, {}, {}, {}
    prow, pref_kind, pref_val = [], [], []
    for b in sorted(progs):
        pr, refs = progs[b]
        t_off[b] = len(T); d_off[b] = len(Dt); i_off[b] = len(Id); s_off[b] = len(St)
        g0 = len(Gt)
        for s in pr.terms:
            T.append((b,) + s)
        for g in pr.gates:
            Gt.append((b, g[0], g[1], g[2], g[3], g[4]))
        for gi, ch in pr.decs:
            Dt.append((g0 + gi, ch))
        for gi, opts, ch, cls in pr.idecs:
            di = len(Id)
            r0 = len(Io)
            for code in opts:
                Io.append((di, code))
            Id.append((g0 + gi, cls, r0 + ch))
        for gi, kind_, cls, tgt, P, last, opts, ch, left in pr.steps:
            si = len(St)
            r0 = len(Op)
            for k in opts:
                Op.append((si, k))
            St.append((g0 + gi, kind_, cls, tgt, P, last, len(opts), left, r0 + ch))
        for kind, v in refs:
            prow.append(b)
            k_ = {'lp': 1, 'lpt': 2, 't': 3, 'd': 4, 'i': 5, 's': 6}[kind]
            pref_kind.append(k_)
            pref_val.append(b * Mb + v if k_ <= 2 else {3: t_off, 4: d_off, 5: i_off, 6: s_off}[k_][b] + v)
    n = geo['n']
    sp_t = torch.tensor(sp_np, dtype=torch.int64, device=dev)
    eb_t = _i64([int(x) for x in eb], dev)
    has_t = torch.tensor(has, dtype=torch.bool, device=dev)
    eg_b, eg_j, eg_adm = empty_gates_t(sp_t, eb_t, n, Mb)
    keep = ~has_t[eg_b]
    eg_b, eg_j, eg_adm = eg_b[keep], eg_j[keep], eg_adm[keep]
    NG0, ND0 = len(Gt), len(Dt)
    NE = len(eg_b)
    NT_, NG, ND, NI, NS = len(T), NG0 + NE, ND0 + NE, len(Id), len(St)
    o_t = 1 + 2 * BM
    o_d = o_t + NT_
    o_i = o_d + ND
    o_s = o_i + NI
    kind = np.asarray(pref_kind, np.int64); val = np.asarray(pref_val, np.int64)
    base = np.select([kind == 1, kind == 2, kind == 3, kind == 4, kind == 5], [1, 1 + BM, o_t, o_d, o_i], o_s)
    path_row = torch.tensor(np.asarray(prow, np.int64), dtype=torch.int64, device=dev)
    path_ref = torch.tensor(base + val, dtype=torch.int64, device=dev)
    sk = kind >= 4                                              # structure refs only
    s_row = torch.tensor(np.asarray(prow, np.int64)[sk], dtype=torch.int64, device=dev)
    s_ref = torch.tensor((base + val)[sk] - o_d, dtype=torch.int64, device=dev)
    path_row = torch.cat((path_row, eg_b))
    path_ref = torch.cat((path_ref, o_d + ND0 + torch.arange(NE, device=dev)))
    s_row = torch.cat((s_row, eg_b))
    s_ref = torch.cat((s_ref, ND0 + torch.arange(NE, device=dev)))
    c62 = dict(B=B, Mb=Mb, NT=NT_, NG=NG, ND=ND, NI=NI, NS=NS, path_row=path_row, path_ref=path_ref, s_row=s_row, s_ref=s_ref,
               has_grp=has_t, n_grp=info['n_grp'], n_keep=info['n_keep'], drop_why=info['why'], struct_only=bool(struct_only))
    if not struct_only:
        c62.update(B59.term_geometry(bt, Mb, geo, T, dev))
        import ch62
        if ch62.enabled():                                # Test 62 Change 2: channel entries of the K != 0 main terms
            c62.update(ch62.tf_fields(bt, Mb, geo, T, dev))
        import pret62
        if pret62.xscls_enabled():                        # Test 62 2b: class index of every composite object / remainder group
            c62.update(xcls_fields(T, progs, sp_np, dev))
    GA = np.array(Gt, dtype=np.int64).reshape(-1, 6)
    GA_t = torch.tensor(GA, dtype=torch.int64, device=dev)
    z_ = torch.zeros_like(eg_b)
    GE = torch.stack((eg_b, z_, eg_j, z_, z_, z_), 1)
    GA_all = torch.cat((GA_t, GE), 0)
    c62.update(BL61._gate_geometry(bt, Mb, geo, GA_all, [], eb_t, dev))
    if not struct_only:
        c62.update(BL61._remx_geometry(bt, Mb, geo, T, c62, dev))
    # class decisions: program gates' decisions first, then the empty-row gates (none)
    d_g = torch.tensor([d[0] for d in Dt], dtype=torch.int64, device=dev)
    d_cls = torch.tensor([d[1] for d in Dt], dtype=torch.int64, device=dev)
    c62['d_g'] = torch.cat((d_g, NG0 + torch.arange(NE, device=dev)))
    c62['d_cls'] = torch.cat((d_cls, torch.full((NE,), -1, dtype=torch.int64, device=dev)))
    if ND0:
        gb, gj, gK = c62['g_b'][d_g], c62['g_j'][d_g], c62['g_KC'][d_g]
        assert bool((c62['g_kind'][d_g] == 0).all())
        adm0 = class_adm_t(sp_t[gb], eb_t[gb], gK, gj, n[gb])
        dc = d_cls.clamp_min(0)
        assert bool(torch.where(d_cls >= 0, adm0.gather(1, dc[:, None])[:, 0], torch.ones_like(d_cls, dtype=torch.bool)).all())
        assert bool(adm0.any(1).all())
    else:
        adm0 = torch.zeros(0, CM.NCLS, dtype=torch.bool, device=dev)
    c62['d_adm'] = torch.cat((adm0, eg_adm), 0)
    # inner decisions
    if NI:
        c62['id_g'] = torch.tensor([x[0] for x in Id], dtype=torch.int64, device=dev)
        c62['id_cls'] = torch.tensor([x[1] for x in Id], dtype=torch.int64, device=dev)
        c62['id_ch'] = torch.tensor([x[2] for x in Id], dtype=torch.int64, device=dev)
        IO = torch.tensor(Io, dtype=torch.int64, device=dev)
        c62['io_s'], c62['io_code'] = IO[:, 0], IO[:, 1]
    c62.update(_step_geometry(bt, Mb, geo, St, Op, c62, dev))
    return c62


def xcls_fields(T, progs, sp_np, dev):
    """Test 62 2b: the excess head's class input per term: t_xcls for composite objects (top opening K_OT: the group's class;
    inner opening K_SOT: NCLS + its inner multiset), t_xcls2 for forced-remainder rests (NCLS + the rest's inner multiset);
    -1 elsewhere. Term tuples: (b, kind, j, sysb, sysdep, objb, restb, restdep, depth, Sb, rem)."""
    inner = lambda b, X: CM.NCLS + CM._INNER_IDX[CM.sig_of(CM.bits(X), sp_np[b])]  # noqa: E731
    xc, xc2 = [], []
    for t in T:
        b, kind = t[0], t[1]
        xc.append(progs[b][0].z62[t[5]] if kind == CM.K_OT else (inner(b, t[5]) if kind == CM.K_SOT else -1))
        xc2.append(inner(b, t[6]) if len(t) > 10 and t[10] else -1)
    return dict(t_xcls=torch.tensor(xc, dtype=torch.int64, device=dev), t_xcls2=torch.tensor(xc2, dtype=torch.int64, device=dev))


def _step_geometry(bt, Mb, geo, St, Op, c62, dev):
    """Pointer steps and their options: prefix-only features (the model adds slot embeddings and the class embedding).
    Step features: |P| / KMAX, sum m(P), kind, (last - win0) / L, n_options / L, members still to choose / KMAX.
    Option features: 0 (no STOP option), (k - win0) / L, (k - last) / L, m_k."""
    NS, NO = len(St), len(Op)
    if NS == 0:
        z = torch.zeros(0, dtype=torch.int64, device=dev)
        return dict(st_n=0, op_n=0, st_g=z, op_s=z)
    S_ = torch.tensor([(x[0], x[1], x[2], x[3], x[5], x[6], x[7], x[8]) for x in St], dtype=torch.int64, device=dev)
    st_g, st_kind, st_cls, st_tgt, st_last, st_nopt, st_left, st_ch = (S_[:, k] for k in range(8))
    st_P = _i64([x[4] for x in St], dev)
    O_ = torch.tensor(Op, dtype=torch.int64, device=dev)
    op_s, op_slot = O_[:, 0], O_[:, 1]
    gb = c62['g_b'][st_g]
    win0 = c62['g_win0'][st_g]
    m = geo['cst']['m'][:, :Mb].double()
    sumP = B59.GO.sum_m(m, gb, st_P, Mb)
    sizeP = B59.GO.popcount(st_P, Mb).double()
    L = float(CM61.LWIN)
    st_feat = torch.stack((sizeP / CM61.KMAX, sumP, st_kind.double(), (st_last - win0).double() / L, st_nopt.double() / L,
                           st_left.double() / CM61.KMAX), -1)
    ob = gb[op_s]
    mk = m[ob, op_slot.clamp(0, Mb - 1)]
    op_feat = torch.stack((torch.zeros_like(mk), (op_slot - win0[op_s]).double() / L, (op_slot - st_last[op_s]).double() / L, mk), -1)
    return dict(st_n=NS, op_n=NO, st_g=st_g, st_kind=st_kind, st_cls=st_cls, st_tgt=st_tgt, st_P=st_P, st_last=st_last, st_ch=st_ch,
                st_feat=st_feat, op_s=op_s, op_slot=op_slot, op_feat=op_feat, op_b=ob)


def c62_geometry(bt, Mb, geo, drop_all=False, struct_only=None):
    progs, has, eb, sp, info = programs(bt, Mb, geo, drop_all=drop_all)
    return assemble(bt, Mb, geo, progs, has, eb, sp, info, struct_only=struct_only)


def install_geometry(GF):
    if _installed.get(id(GF)):
        return
    base = GF.geometry

    def geometry(bt, Mb, rule=None, switch=False):
        geo = base(bt, Mb, rule, switch)
        if 'g61_top' in bt:
            geo['c62'] = c62_geometry(bt, Mb, geo)
        return geo
    GF.geometry = geometry
    _installed[id(GF)] = True
