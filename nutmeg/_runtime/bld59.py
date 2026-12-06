"""Test 59 (5 Nov 2026): batch builder side -- per-event DP programs (cmp59) assembled into flat tensors, and the float64
geometry of every new density term (geo59), the gate contexts and their pattern lists. install_geometry(GF) wraps
geofast33.geometry so every batch also carries geo['c59'] (install it after the T51 wrappers; it reads 'wl50_slot').

geo['c59'] keys (N_* sizes; all tensors on the batch device unless noted):
  terms   t_b, t_j, t_kind, t_depth, t_ok, geometry (t_z, t_xi, t_xlo, t_xhi, t_c, t_phi, t_logY, t_refp, t_refr, t_logrho,
          t_kap, t_lo, t_A, t_zpres, t_hp), role features t_role [NT, N_ROLE], composite objects: t_comp, t_xs, t_xshi,
          t_xfeat [NT, N_X], t_xbits (members), t_gbits (gaps)
  gates   g_b, g_j, g_kind (0 main / 1 inner), g_feat [NG, N_GF], g_win (slot index of window offset 0), g_wflags [NG, LWIN, 4]
  patterns pt_g, pt_bits, pt_feat [NP, N_PF]
  decisions d_g, d_pat (-1 = particle, else global pattern row)
  DAGs    in_*: src, dst, refs [E, 3], level offsets (CPU list), init nodes, n nodes; top_end [NZ]
          out_*: same; out_init [B], out_end [B]
  refs index the term vector [0 | lp (B*Mb) | lp_pre_tail (B*Mb) | split terms (NT) | decisions (ND) | Z (NZ)]
"""
from __future__ import annotations

import math

import numpy as np
import torch

import cmp59 as CM
import geo59 as GO
import geom29 as G
from pdc29 import mass_of

N_ROLE = 12
N_X = 8
N_GF = 6
N_PF = 6
WREF = 3
_installed = {}


def _elig_bits(n, ls, lok):
    out = np.zeros(len(n), dtype=object)
    for b in range(len(n)):
        e = (1 << (int(n[b]) - 1)) - 1
        if lok[b] and ls[b] < n[b] - 1:
            e &= ~(1 << int(ls[b]))
        out[b] = e
    return out


def programs(bt, Mb, geo):
    """Per-row cmp59 programs (CPU)."""
    p = bt['p'][:, :Mb].double().cpu().numpy()
    m = geo['cst']['m'][:, :Mb].double().cpu().numpy()
    n = geo['n'].cpu().numpy()
    ls = geo['wl50_slot'].cpu().numpy(); lok = geo['wl50_ok'].cpu().numpy()
    trow = set(geo['trow'].cpu().tolist())
    eb = _elig_bits(n, ls, lok)
    out = []
    for b in range(len(n)):
        nb = int(n[b])
        if nb < 4:
            out.append(CM.event_program(p[b, :nb], m[b, :nb], nb, 0, b in trow, cand={}))
            continue
        out.append(CM.event_program(p[b, :nb], m[b, :nb], nb, int(eb[b]), b in trow))
    return out, eb


def _i64(x, dev):
    """Python ints (possibly > 2^62 as negative-free masks < 2^33 here) -> int64 tensor."""
    return torch.tensor(np.asarray(x, dtype=np.int64), dtype=torch.int64, device=dev)


def make_ref(B, Mb, NT, ND, t_off, d_off, tops):
    """(row, ref) -> index into the term vector [0 | lp | lp_pre_tail | split terms | decisions | Z]."""
    zi = {bc: k for k, bc in enumerate(tops)}
    BM = B * Mb
    o_lp, o_lpt, o_t = 1, 1 + BM, 1 + 2 * BM
    o_d = o_t + NT
    o_z = o_d + ND

    def ref(b, r):
        k, v = r
        if k == 'lp':
            return o_lp + b * Mb + v
        if k == 'lpt':
            return o_lpt + b * Mb + v
        if k == 't':
            return o_t + t_off[b] + v
        if k == 'd':
            return o_d + d_off[b] + v
        return o_z + zi[(b, v)]
    return ref


def ref_of(progs, Mb):
    """make_ref for a list of programs (same offsets as assemble)."""
    t_off, d_off, tops, NT, ND = [], [], [], 0, 0
    for b, pr in enumerate(progs):
        t_off.append(NT); d_off.append(ND)
        NT += len(pr.terms); ND += len(pr.decs)
        tops += [(b, C) for C in pr.inner]
    return make_ref(len(progs), Mb, NT, ND, t_off, d_off, tops)


def assemble(bt, Mb, geo, progs, eb):
    dev = bt['p'].device
    B = len(progs)
    # ------------------------------------------------------------------ flatten terms, gates, patterns, decisions
    T, Gt, Pt, Dt = [], [], [], []
    t_off, g_off, p_off, d_off, z_off = [], [], [], [], []
    tops = []                                          # (b, C) in Z order
    for b, pr in enumerate(progs):
        t_off.append(len(T)); g_off.append(len(Gt)); d_off.append(len(Dt)); z_off.append(len(tops))
        for s in pr.terms:
            T.append((b,) + s)
        pat_base = []
        for g in pr.gates:
            pat_base.append(len(Pt))
            Gt.append((b, g[0], g[1], g[2], g[3], g[4]))
            if g[5] is not None:
                for x in g[5]:
                    Pt.append((len(Gt) - 1, x))
        for gi, ch in pr.decs:
            gg = g_off[-1] + gi
            Dt.append((gg, -1 if ch < 0 else pat_base[gi] + ch))
        for C in pr.inner:
            tops.append((b, C))
    NT, NG, NP, ND, NZ = len(T), len(Gt), len(Pt), len(Dt), len(tops)
    ref = make_ref(B, Mb, NT, ND, t_off, d_off, tops)

    # ------------------------------------------------------------------ DAGs
    in_e, in_n, in_init, top_end = [], 0, [], []
    for (b, C) in tops:
        nodes, edges, end = progs[b].inner[C]
        base = in_n
        in_init.append(base)
        for s, d, rr in edges:
            r3 = [ref(b, r) for r in rr] + [0] * (WREF - len(rr))
            in_e.append((nodes[d][0], base + s, base + d, r3))
        top_end.append(base + end)
        in_n += len(nodes)
    out_e, out_n, out_init, out_end = [], 0, [], []
    for b, pr in enumerate(progs):
        base = out_n
        out_init.append(base)
        for s, d, rr in pr.outer_edges:
            r3 = [ref(b, r) for r in rr] + [0] * (WREF - len(rr))
            out_e.append((pr.outer_nodes[d][0], base + s, base + d, r3))
        out_end.append(base + pr.outer_end)
        out_n += len(pr.outer_nodes)

    def dag(edges):
        edges.sort(key=lambda e: e[0])
        lv = np.array([e[0] for e in edges], dtype=np.int64) if edges else np.zeros(0, np.int64)
        offs = [0]
        if len(lv):
            for L in range(1, int(lv.max()) + 1):
                offs.append(int(np.searchsorted(lv, L, side='right')))
        src = torch.tensor([e[1] for e in edges], dtype=torch.int64, device=dev)
        dst = torch.tensor([e[2] for e in edges], dtype=torch.int64, device=dev)
        refs = torch.tensor([e[3] for e in edges], dtype=torch.int64, device=dev).reshape(-1, WREF)
        return src, dst, refs, offs
    i_src, i_dst, i_refs, i_offs = dag(in_e)
    o_src, o_dst, o_refs, o_offs = dag(out_e)
    c59 = dict(B=B, Mb=Mb, NT=NT, NG=NG, NP=NP, ND=ND, NZ=NZ,
               in_src=i_src, in_dst=i_dst, in_refs=i_refs, in_offs=i_offs, in_n=in_n,
               in_init=torch.tensor(in_init, dtype=torch.int64, device=dev), top_end=torch.tensor(top_end, dtype=torch.int64, device=dev),
               out_src=o_src, out_dst=o_dst, out_refs=o_refs, out_offs=o_offs, out_n=out_n,
               out_init=torch.tensor(out_init, dtype=torch.int64, device=dev), out_end=torch.tensor(out_end, dtype=torch.int64, device=dev))
    c59.update(term_geometry(bt, Mb, geo, T, dev))
    c59.update(gate_geometry(bt, Mb, geo, Gt, Pt, eb, dev))
    c59['d_g'] = torch.tensor([d[0] for d in Dt], dtype=torch.int64, device=dev)
    c59['d_pat'] = torch.tensor([d[1] for d in Dt], dtype=torch.int64, device=dev)
    c59['top_b'] = torch.tensor([t[0] for t in tops], dtype=torch.int64, device=dev)
    c59['top_bits'] = _i64([t[1] for t in tops], dev)
    return c59


# ================================================================================================ term geometry
def row_consts(bt, Mb, geo):
    st = geo['cst']
    n = geo['n']
    B = len(n)
    r = torch.arange(B, device=n.device)
    dep = (n - 1).clamp_min(0)
    p = bt['p'][:, :Mb].double()
    m = st['m'][:, :Mb].double()
    return dict(p=p, m=m, n=n, dep=dep, pdep=p[r, dep], mdep=st['m_min'][:, :Mb].double()[r, dep],
                adep=st['m_anchor'][:, :Mb].double()[r, dep], var_dep=geo['var_dep'], kmag=bt['kmag'].double(), W=bt['W'].double())


def term_fields(rc, tb, tj, kind, sysb, sysdep, objb, restb, restdep, depth, Sb, Mb):
    """Geometry of split terms from integer specs (shared by the builder and the checks)."""
    p, m = rc['p'], rc['m']
    R = GO.sum_p(p, tb, sysb, Mb) + sysdep.to(p.dtype)[:, None] * rc['pdep'][tb]
    q = GO.sum_p(p, tb, objb, Mb)
    comp = (kind == CM.K_OT) | (kind == CM.K_SOT)
    m_o = torch.where(comp, mass_of(q), m[tb, tj])
    nrest = GO.popcount(restb, Mb)
    srest = GO.sum_m(m, tb, restb, Mb)
    lo = srest + restdep.to(p.dtype) * rc['mdep'][tb]
    A = srest + restdep.to(p.dtype) * rc['adep'][tb]
    vd = rc['var_dep'][tb]
    single = (nrest == 1) & ~restdep
    deponly = (nrest == 0) & restdep
    rk = torch.where(deponly, torch.where(vd, torch.full_like(nrest, GO.REST_VARDEP), torch.full_like(nrest, GO.REST_FIXED)),
                     torch.where(single, torch.full_like(nrest, GO.REST_FIXED), torch.full_like(nrest, GO.REST_FREE)))
    m_rest = torch.where(deponly, rc['mdep'][tb], srest)
    gm = GO.split_geometry(R, q, m_o, lo, A, rk, m_rest, rc['kmag'][tb], rc['W'][tb])
    sx = GO.sum_m(m, tb, objb, Mb)
    MS = torch.where(Sb != 0, mass_of(GO.sum_p(p, tb, Sb, Mb)), torch.zeros_like(sx))
    xs = m_o - sx
    xshi = torch.minimum(torch.minimum(torch.full_like(sx, CM.DELTA), CM.MCAP - sx), gm['M'] - lo - sx)
    code = torch.where(kind == CM.K_MT, 0, torch.where(kind == CM.K_OT, 1, torch.where(kind == CM.K_SOT, 4,
                       torch.where(depth == 2, 3, 2))))
    sizeS = GO.popcount(Sb, Mb)
    role = GO.role_feats(code, gm['M'], MS, gm['kap'], nrest, sizeS, restdep, comp)
    # prefix-only role for the excess head (its conditioning may not depend on the excess): kappa at excess 0, and an
    # opening's own committed mass (S = C) not yet known -> 0
    role_x = GO.role_feats(code, gm['M'], torch.where(kind == CM.K_OT, torch.zeros_like(MS), MS), gm['M'] - sx - lo, nrest,
                           sizeS, restdep, comp)
    first_, last_, gbits = GO.span_gaps(objb, Mb)
    gbits = torch.where(comp, gbits, torch.zeros_like(gbits))
    xfeat = GO.xfeats(GO.popcount(objb, Mb), sx, xshi, gm['M'], kind == CM.K_SOT, last_ - first_ + 1, GO.popcount(gbits, Mb))
    ok = gm['ok'] & (~comp | ((xs >= 0) & (xs <= xshi)))
    return dict(gm=gm, comp=comp, m_o=m_o, xs=xs, xshi=xshi, role=role, role_x=role_x, xfeat=xfeat, gbits=gbits, ok=ok, R=R, q=q, rk=rk,
                m_rest=m_rest, lo=lo, A=A)


def term_geometry(bt, Mb, geo, T, dev):
    if not T:
        z = torch.zeros(0, dtype=torch.int64, device=dev)
        return dict(t_b=z, t_n=0)
    rc = row_consts(bt, Mb, geo)
    A = np.array([(t[0], t[1], t[2]) for t in T], dtype=np.int64)
    tb = torch.tensor(A[:, 0], device=dev); kind = torch.tensor(A[:, 1], device=dev); tj = torch.tensor(A[:, 2], device=dev)
    sysb = _i64([t[3] for t in T], dev); sysdep = torch.tensor([t[4] for t in T], dtype=torch.bool, device=dev)
    objb = _i64([t[5] for t in T], dev); restb = _i64([t[6] for t in T], dev)
    restdep = torch.tensor([t[7] for t in T], dtype=torch.bool, device=dev)
    depth = torch.tensor([t[8] for t in T], dtype=torch.int64, device=dev); Sb = _i64([t[9] for t in T], dev)
    f = term_fields(rc, tb, tj, kind, sysb, sysdep, objb, restb, restdep, depth, Sb, Mb)
    gm = f['gm']
    return dict(t_b=tb, t_j=tj, t_kind=kind, t_depth=depth, t_ok=f['ok'], t_z=gm['z'], t_xi=gm['xi'], t_xlo=gm['xlo'],
                t_xhi=gm['xhi'], t_c=gm['c'], t_phi=gm['phi'], t_logY=gm['logY'], t_refp=gm['ref_phi'], t_refr=gm['ref_rho'],
                t_logrho=gm['logrho'], t_kap=gm['kap'], t_lo=gm['lo'], t_A=gm['A'], t_zpres=gm['zpres'], t_hp=gm['hp'],
                t_role=f['role'], t_rolex=f['role_x'], t_comp=f['comp'], t_xs=f['xs'], t_xshi=f['xshi'], t_xfeat=f['xfeat'], t_xbits=objb,
                t_gbits=f['gbits'], t_Mo=f['m_o'], t_n=len(T))


# ================================================================================================ gates
def gate_fields(rc, eb_t, gb, gkind, gj, gKC, gR, gns, Mb, budget, wl):
    """Gate-context features (prefix-only; shared with the sampler through the same formulas). Returns (feat [NG, N_GF],
    win0 [NG] slot of window offset 0, wflags [NG, LWIN, 4] (present, eligible/inC, claimed/inR, emitted))."""
    p, m, n = rc['p'], rc['m'], rc['n']
    dev = gb.device
    ar = torch.arange(Mb, device=dev)[None]
    nb = n[gb]
    main = gkind == 0
    C = torch.where(main, torch.zeros_like(gKC), gKC)
    firstC = torch.where(GO.bits_to_mask(C, Mb), ar, Mb).amin(1)
    win0 = torch.where(main, gj, firstC)
    offs = win0[:, None] + torch.arange(CM.LWIN, device=dev)[None]
    inb = (offs <= (nb - 2)[:, None]) & (offs < Mb)
    oc = offs.clamp_max(Mb - 1)
    bit = lambda X: ((X[:, None] >> oc) & 1).bool() & inb
    elig = bit(eb_t[gb])
    K = torch.where(main, gKC, torch.zeros_like(gKC))
    inC = bit(C)
    inR = bit(gR)
    emitted = inC & (oc < gj[:, None])
    wflags = torch.stack((inb, torch.where(main[:, None], elig, inC), torch.where(main[:, None], bit(K), inR),
                          torch.where(main[:, None], (oc == gj[:, None]) & inb, emitted)), -1).double()
    # system masses: main = unclaimed slots >= j + remnant; inner = R (remaining) and C
    suf = ((torch.ones_like(gj) << (nb - 1).clamp_min(0)) - 1) & ~((torch.ones_like(gj) << gj) - 1)
    sysb = torch.where(main, suf & ~K, gR)
    Ps = GO.sum_p(p, gb, sysb, Mb) + main.to(p.dtype)[:, None] * rc['pdep'][gb]
    Ms = mass_of(Ps)
    ms = GO.sum_m(m, gb, sysb, Mb) + main.to(p.dtype) * rc['mdep'][gb]
    MC = torch.where(main, torch.zeros_like(Ms), mass_of(GO.sum_p(p, gb, C, Mb)))
    feat = torch.stack((torch.log(Ms.clamp_min(1e-9)) / 5, torch.log((Ms - ms).clamp_min(1e-9)) / 5,
                        torch.where(main, budget[gb, gj], torch.log(MC.clamp_min(1e-9)) / 5), gns.double() / 3,
                        GO.popcount(sysb, Mb).double() / 10, main.double()), -1)
    return torch.cat((feat, wl[gb, gj].double()), -1), win0, wflags


def pattern_fields(rc, gb, gkind, gj, win0, ptg, ptbits, Mb):
    m = rc['m']
    dev = ptg.device
    offs = win0[ptg][:, None] + torch.arange(CM.LWIN, device=dev)[None]
    oc = offs.clamp_max(Mb - 1)
    inc = ((ptbits[:, None] >> oc) & 1).bool() & (offs < Mb)
    size = GO.popcount(ptbits, Mb)
    sm = GO.sum_m(m, gb[ptg], ptbits, Mb)
    f = torch.stack((size.double() / 6, sm, (gkind[ptg] == 1).double(), torch.zeros_like(sm), torch.zeros_like(sm),
                     torch.zeros_like(sm)), -1)
    return torch.cat((f, inc.double()), -1)


def gate_geometry(bt, Mb, geo, Gt, Pt, eb, dev):
    if not Gt:
        z = torch.zeros(0, dtype=torch.int64, device=dev)
        return dict(g_b=z, g_n=0, pt_n=0, pt_g=z)
    import en50
    rc = row_consts(bt, Mb, geo)
    gb = torch.tensor([g[0] for g in Gt], dtype=torch.int64, device=dev)
    gkind = torch.tensor([g[1] for g in Gt], dtype=torch.int64, device=dev)
    gj = torch.tensor([g[2] for g in Gt], dtype=torch.int64, device=dev)
    gKC = _i64([g[3] for g in Gt], dev); gR = _i64([g[4] for g in Gt], dev)
    gns = torch.tensor([g[5] for g in Gt], dtype=torch.int64, device=dev)
    eb_t = _i64([int(x) for x in eb], dev)
    budget = en50.b_scalar(en50.tf_budget(geo)[:, :Mb].double())
    feat, win0, wflags = gate_fields(rc, eb_t, gb, gkind, gj, gKC, gR, gns, Mb, budget, geo['wl50'][:, :Mb])
    ptg = torch.tensor([x[0] for x in Pt], dtype=torch.int64, device=dev)
    ptbits = _i64([x[1] for x in Pt], dev)
    pf = pattern_fields(rc, gb, gkind, gj, win0, ptg, ptbits, Mb) if len(Pt) else torch.zeros(0, N_PF + CM.LWIN, dtype=torch.float64, device=dev)
    return dict(g_b=gb, g_kind=gkind, g_j=gj, g_KC=gKC, g_R=gR, g_feat=feat, g_win0=win0, g_wflags=wflags, g_n=len(Gt),
                pt_g=ptg, pt_bits=ptbits, pt_feat=pf, pt_n=len(Pt), eb_t=eb_t)


# ================================================================================================ install
def c59_geometry(bt, Mb, geo):
    encs, eb = programs_enc(bt, Mb, geo)
    return assemble_enc(bt, Mb, geo, encs, eb)


def c59_geometry_ref(bt, Mb, geo):
    """The original (serial, list-based) builder; the checks compare it with c59_geometry."""
    progs, eb = programs(bt, Mb, geo)
    return assemble(bt, Mb, geo, progs, eb)


def install_geometry(GF):
    if _installed.get(id(GF)):
        return
    base = GF.geometry

    def geometry(bt, Mb, rule=None, switch=False):
        geo = base(bt, Mb, rule, switch)
        geo['c59'] = c59_geometry(bt, Mb, geo)
        return geo
    GF.geometry = geometry
    _installed[id(GF)] = True


# ================================================================================================ fast path (workers + numpy)
_POOL = {}


def _pool():
    import os
    nw = int(os.environ.get('SC_C59_WORKERS', '0'))
    if nw <= 0:
        return None
    if 'p' not in _POOL:
        import multiprocessing as mp
        _POOL['p'] = mp.get_context('spawn').Pool(nw)
        _POOL['n'] = nw
    return _POOL['p']


def programs_enc(bt, Mb, geo):
    """Encoded per-row programs (cmp59.encode_program), computed by the worker pool when SC_C59_WORKERS > 0."""
    p = bt['p'][:, :Mb].double().cpu().numpy()
    m = geo['cst']['m'][:, :Mb].double().cpu().numpy()
    n = geo['n'].cpu().numpy()
    ls = geo['wl50_slot'].cpu().numpy(); lok = geo['wl50_ok'].cpu().numpy()
    tail = np.zeros(len(n), bool); tail[geo['trow'].cpu().numpy()] = True
    eb = _elig_bits(n, ls, lok)
    pool = _pool()
    if pool is None:
        return CM.encode_chunk((p, m, n, eb, tail)), eb
    k = _POOL['n'] * 2
    cuts = np.linspace(0, len(n), k + 1).astype(int)
    args = [(p[a:b], m[a:b], n[a:b], eb[a:b], tail[a:b]) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]
    out = []
    for r in pool.map(CM.encode_chunk, args):
        out += r
    return out, eb


def assemble_enc(bt, Mb, geo, encs, eb):
    """assemble() on encoded programs, vectorised; identical tensors (same order of every entry)."""
    dev = bt['p'].device
    B = len(encs)
    cnt = lambda key: np.array([len(e[key]) for e in encs], np.int64)
    nt, ng, npat, nd, nz = cnt('terms'), cnt('gates'), cnt('pat_bits'), cnt('decs'), cnt('tops')
    off = lambda c: np.concatenate(([0], np.cumsum(c)[:-1]))
    t_off, g_off, p_off, d_off, z_off = off(nt), off(ng), off(npat), off(nd), off(nz)
    NT, NG, NP, ND, NZ = int(nt.sum()), int(ng.sum()), int(npat.sum()), int(nd.sum()), int(nz.sum())
    rows = lambda c: np.repeat(np.arange(B), c)
    BM = B * Mb
    o_t = 1 + 2 * BM
    o_d = o_t + NT
    o_z = o_d + ND
    base_of = {1: lambda b: 1 + b * Mb, 2: lambda b: 1 + BM + b * Mb, 3: lambda b: o_t + t_off[b], 4: lambda b: o_d + d_off[b],
               5: lambda b: o_z + z_off[b]}

    def refs(rt, rv, eb_):
        out = np.zeros(rt.shape, np.int64)
        for c, f in base_of.items():
            mk = rt == c
            if mk.any():
                out[mk] = f(np.broadcast_to(eb_[:, None], rt.shape)[mk]) + rv[mk]
        return out

    def dag(key, nkey):
        ne = np.array([len(e[key]['src']) for e in encs], np.int64)
        nn = np.array([e[key][nkey] for e in encs], np.int64)
        noff = off(nn)
        eb_ = rows(ne)
        src = np.concatenate([e[key]['src'] for e in encs]) + noff[eb_]
        dst = np.concatenate([e[key]['dst'] for e in encs]) + noff[eb_]
        lvl = np.concatenate([e[key]['lvl'] for e in encs])
        rt = np.concatenate([e[key]['rt'] for e in encs]).reshape(-1, WREF)
        rv = np.concatenate([e[key]['rv'] for e in encs]).reshape(-1, WREF)
        R_ = refs(rt, rv, eb_)
        o = np.argsort(lvl, kind='stable')
        lv = lvl[o]
        offs = [0] + ([int(np.searchsorted(lv, L, side='right')) for L in range(1, int(lv.max()) + 1)] if len(lv) else [])
        t = lambda x: torch.tensor(x, dtype=torch.int64, device=dev)
        return t(src[o]), t(dst[o]), t(R_[o]), offs, noff, int(nn.sum())
    i_src, i_dst, i_refs, i_offs, i_noff, in_n = dag('inner', 'n')
    o_src, o_dst, o_refs, o_offs, o_noff, out_n = dag('outer', 'n')
    zb = rows(nz)
    in_init = np.concatenate([e['inner']['starts'] for e in encs]) + i_noff[zb] if NZ else np.zeros(0, np.int64)
    top_end = np.concatenate([e['inner']['ends'] for e in encs]) + i_noff[zb] if NZ else np.zeros(0, np.int64)
    out_end = np.array([e['outer']['end'] for e in encs], np.int64) + o_noff
    t = lambda x: torch.tensor(np.asarray(x, np.int64), dtype=torch.int64, device=dev)
    c59 = dict(B=B, Mb=Mb, NT=NT, NG=NG, NP=NP, ND=ND, NZ=NZ, in_src=i_src, in_dst=i_dst, in_refs=i_refs, in_offs=i_offs, in_n=in_n,
               in_init=t(in_init), top_end=t(top_end), out_src=o_src, out_dst=o_dst, out_refs=o_refs, out_offs=o_offs, out_n=out_n,
               out_init=t(o_noff), out_end=t(out_end))
    TA = np.concatenate([np.concatenate((np.full((len(e['terms']), 1), b, np.int64), e['terms']), 1) for b, e in enumerate(encs)]) \
        if NT else np.zeros((0, 10), np.int64)
    c59.update(term_geometry_arr(bt, Mb, geo, TA, dev))
    GA = np.concatenate([np.concatenate((np.full((len(e['gates']), 1), b, np.int64), e['gates']), 1) for b, e in enumerate(encs)]) \
        if NG else np.zeros((0, 6), np.int64)
    pg = np.concatenate([e['pat_g'] for e in encs]) + g_off[rows(npat)] if NP else np.zeros(0, np.int64)
    pb = np.concatenate([e['pat_bits'] for e in encs]) if NP else np.zeros(0, np.int64)
    c59.update(gate_geometry_arr(bt, Mb, geo, GA, pg, pb, eb, dev))
    DA = np.concatenate([e['decs'] for e in encs]) if ND else np.zeros((0, 2), np.int64)
    db = rows(nd)
    c59['d_g'] = t(DA[:, 0] + g_off[db])
    c59['d_pat'] = t(np.where(DA[:, 1] < 0, -1, DA[:, 1] + p_off[db]))
    c59['top_b'] = t(zb)
    c59['top_bits'] = t(np.concatenate([e['tops'] for e in encs]) if NZ else np.zeros(0, np.int64))
    return c59


def term_geometry_arr(bt, Mb, geo, TA, dev):
    if not len(TA):
        z = torch.zeros(0, dtype=torch.int64, device=dev)
        return dict(t_b=z, t_n=0)
    T_ = torch.tensor(TA, dtype=torch.int64, device=dev)
    rc = row_consts(bt, Mb, geo)
    tb, kind, tj = T_[:, 0], T_[:, 1], T_[:, 2]
    f = term_fields(rc, tb, tj, kind, T_[:, 3], T_[:, 4].bool(), T_[:, 5], T_[:, 6], T_[:, 7].bool(), T_[:, 8], T_[:, 9], Mb)
    gm = f['gm']
    return dict(t_b=tb, t_j=tj, t_kind=kind, t_depth=T_[:, 8], t_ok=f['ok'], t_z=gm['z'], t_xi=gm['xi'], t_xlo=gm['xlo'],
                t_xhi=gm['xhi'], t_c=gm['c'], t_phi=gm['phi'], t_logY=gm['logY'], t_refp=gm['ref_phi'], t_refr=gm['ref_rho'],
                t_logrho=gm['logrho'], t_kap=gm['kap'], t_lo=gm['lo'], t_A=gm['A'], t_zpres=gm['zpres'], t_hp=gm['hp'],
                t_role=f['role'], t_rolex=f['role_x'], t_comp=f['comp'], t_xs=f['xs'], t_xshi=f['xshi'], t_xfeat=f['xfeat'],
                t_xbits=T_[:, 5], t_gbits=f['gbits'], t_Mo=f['m_o'], t_n=len(TA))


def gate_geometry_arr(bt, Mb, geo, GA, pg, pb, eb, dev):
    if not len(GA):
        z = torch.zeros(0, dtype=torch.int64, device=dev)
        return dict(g_b=z, g_n=0, pt_n=0, pt_g=z)
    import en50
    rc = row_consts(bt, Mb, geo)
    G_ = torch.tensor(GA, dtype=torch.int64, device=dev)
    gb, gkind, gj, gKC, gR, gns = (G_[:, k] for k in range(6))
    eb_t = _i64([int(x) for x in eb], dev)
    budget = en50.b_scalar(en50.tf_budget(geo)[:, :Mb].double())
    feat, win0, wflags = gate_fields(rc, eb_t, gb, gkind, gj, gKC, gR, gns, Mb, budget, geo['wl50'][:, :Mb])
    ptg = torch.tensor(pg, dtype=torch.int64, device=dev)
    ptbits = torch.tensor(pb, dtype=torch.int64, device=dev)
    pf = pattern_fields(rc, gb, gkind, gj, win0, ptg, ptbits, Mb) if len(pb) else torch.zeros(0, N_PF + CM.LWIN, dtype=torch.float64, device=dev)
    return dict(g_b=gb, g_kind=gkind, g_j=gj, g_KC=gKC, g_R=gR, g_feat=feat, g_win0=win0, g_wflags=wflags, g_n=len(GA),
                pt_g=ptg, pt_bits=ptbits, pt_feat=pf, pt_n=len(pb), eb_t=eb_t)
