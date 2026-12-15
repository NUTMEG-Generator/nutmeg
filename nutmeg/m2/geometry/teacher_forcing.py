"""Stateless K91 teacher-forcing geometry builder (O65B object-order composites + SPEED52 indices).

Accepts explicit ``qmax``, ``scales``, ``broad_clip``, and per-channel ``lepton_mask`` with zero
process-global ``QMAX``, ``MASK128``, or ``en50._LEP`` state.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor

from ..brc_peel import mass_of
from ..charts.chart91 import DEFAULT_SCALES, emission_exponent, fiber_exponent
from ..charts.geom91 import group_xs_distances, tf_geometry91
from ..charts.geom_base import b_scalar, tf_budget, tf_inv, tf_rec, tf_wl
from .composite_vocab import (
    DELTA,
    K_OT,
    K_SOT,
    KMAX,
    LWIN,
    N_PF,
    NCLS,
    NSP,
    NSUB,
    NT_ROW,
    bit_counts,
    class_of,
    elig_bits,
    inner_index_of,
    minv_np,
    path_program,
    remx_fields,
    row_objects,
    spc_table,
    term_fields91,
    validate_groups,
    vocab_tensor,
)
from .masks import (
    is_mask128,
    poly_any,
    poly_bits_to_mask,
    poly_from_ints,
    poly_popcount,
    poly_range,
    poly_sum_m,
    poly_sum_p,
    poly_test,
    poly_zeros,
)

SLOT_KEYS: tuple[str, ...] = (
    "classes",
    "modes",
    "fixed_mass",
    "variable",
    "slot_mask",
    "fixed_mass64",
    "mass_lower",
    "reference",
    "p",
)


def chart_from_batch(bt: dict[str, Tensor], Mb: int) -> dict[str, Tensor]:
    c = dict(
        fixed=bt["fixed_mass64"][:, :Mb],
        lower=bt["mass_lower"][:, :Mb],
        variable=bt["variable"][:, :Mb],
        reference=bt["reference"][:, :Mb],
        slot_mask=bt["slot_mask"][:, :Mb],
        W=bt["W"],
        kmag=bt["kmag"],
    )
    if "classes" in bt:
        c["classes"] = bt["classes"][:, :Mb]
    return c


def index_geometry52(geo: dict[str, Any]) -> dict[str, Any]:
    """Precompute SPEED52 channel-selection indices on CPU/device without graph breaks."""
    ok = geo["split_ok"]
    zp = geo["zpres"] & ok
    hp = zp & geo["last"] & geo["var_dep"][:, None]
    mp = zp & ~hp
    out: dict[str, Any] = {
        "_i_hp": hp.nonzero(as_tuple=True),
        "_i_mp": mp.nonzero(as_tuple=True),
        "_i_wv": (geo["pwin_ok"] & ok[geo["pb"], geo["pj"]]).nonzero().flatten(),
    }
    if "kb" in geo:
        out["_i_kv"] = (geo["kwin_ok"] & ok[geo["kb"], geo["kj"]]).nonzero().flatten()
    tr, ta = geo["trow"], geo["ta"]
    if len(tr):
        out["_i_sv"] = (geo["swin_ok"] & ok[tr[geo["st"]], ta[geo["st"]]]).nonzero().flatten()
        out["_i_cv"] = (geo["cwin"] & ok[tr, ta]).nonzero().flatten()
    return out


def _mask_tensor_to_int_array(t: Tensor) -> np.ndarray:
    arr = t.detach().cpu().numpy()
    if arr.ndim >= 2 and arr.shape[-1] == 2:
        u = np.ascontiguousarray(arr, dtype=np.int64).view(np.uint64)
        flat = u.reshape(-1, 2)
        out = np.empty(len(flat), dtype=object)
        for i, (lo, hi) in enumerate(flat.tolist()):
            out[i] = int(lo) | (int(hi) << 64)
        return out.reshape(arr.shape[:-1])
    flat = arr.reshape(-1)
    out = np.empty(len(flat), dtype=object)
    for i, x in enumerate(flat.tolist()):
        out[i] = int(x)
    return out.reshape(arr.shape)


def _has_groups_tensor(gt: Tensor) -> Tensor:
    return poly_any(gt, batch_ndim=2).any(1)


def row_perms(rows: dict[str, Any]) -> tuple[Tensor, Tensor, Tensor, dict[str, int]]:
    """Compute object-order slot permutation and re-indexed group masks (width-polymorphic 64/128-bit)."""
    sm = rows["slot_mask"]
    N, M = sm.shape
    use128 = M > 64 or ("g61_top" in rows and rows["g61_top"].ndim == 3 and rows["g61_top"].shape[-1] == 2)
    perm = torch.arange(M).repeat(N, 1)
    tops_i = np.zeros((N, NT_ROW), dtype=object)
    subs_i = np.zeros((N, NT_ROW, NSUB), dtype=object)
    tops_i[...] = 0
    subs_i[...] = 0
    st = dict(rows=N, rows_grp=0, groups=0, kept=0, changed=0)

    def _pack_out() -> tuple[Tensor, Tensor, Tensor, dict[str, int]]:
        if use128:
            t_out = poly_from_ints(tops_i.reshape(-1).tolist(), "cpu", use128=True).reshape(N, NT_ROW, 2)
            s_out = poly_from_ints(subs_i.reshape(-1).tolist(), "cpu", use128=True).reshape(N, NT_ROW, NSUB, 2)
        else:
            t_out = poly_from_ints(tops_i.reshape(-1).tolist(), "cpu", use128=False).reshape(N, NT_ROW)
            s_out = poly_from_ints(subs_i.reshape(-1).tolist(), "cpu", use128=False).reshape(N, NT_ROW, NSUB)
        return perm, t_out, s_out, st

    if "g61_top" not in rows:
        return _pack_out()
    gt = rows["g61_top"].detach().cpu()
    has = _has_groups_tensor(gt)
    idx = has.nonzero().flatten().tolist()
    if not idx:
        return _pack_out()
    sel = torch.tensor(idx)
    p = rows["p"][sel.to(rows["p"].device)].double().detach().cpu().numpy()
    cls_sel = rows["classes"][sel.to(rows["classes"].device)].long().clamp_min(0)
    sp = spc_table(cls_sel.device)[cls_sel].detach().cpu().numpy()
    n = sm[sel.to(sm.device)].sum(1).detach().cpu().numpy().astype(np.int64)
    ls = rows["lep_slot"][sel.to(rows["lep_slot"].device)].detach().cpu().numpy()
    lok = rows["lep_ok"][sel.to(rows["lep_ok"].device)].detach().cpu().numpy()
    eb = elig_bits(n, ls, lok)
    gt_i = _mask_tensor_to_int_array(gt[sel])
    gs_i = _mask_tensor_to_int_array(rows["g61_sub"].detach().cpu()[sel])
    for i, b in enumerate(idx):
        nb = int(n[i])
        gs = [
            (int(gt_i[i, k]), tuple(int(x) for x in gs_i[i, k] if int(x)))
            for k in range(gt_i.shape[1])
            if int(gt_i[i, k])
        ]
        res = row_objects(p[i, :nb], minv_np(p[i, :nb]), sp[i, :nb], nb, int(eb[i]), gs)
        st["rows_grp"] += 1
        st["groups"] += len(gs)
        st["kept"] += len(res["kept"])
        if res["perm"] != list(range(nb)):
            st["changed"] += 1
            perm[b, :nb] = torch.tensor(res["perm"])
        for k, (C, ss, _) in enumerate(res["kept"][:NT_ROW]):
            tops_i[b, k] = int(C)
            for t_, D in enumerate(ss[:NSUB]):
                subs_i[b, k, t_] = int(D)
    return _pack_out()


def reorder_rows(rows: dict[str, Any]) -> tuple[dict[str, Any], dict[str, int]]:
    """Permute ``rows`` into flattened O63 object order (width-polymorphic 64/128-bit)."""
    perm, tops, subs, st = row_perms(rows)
    dev = rows["slot_mask"].device
    pg = perm.to(dev)
    out = dict(rows)
    for k in SLOT_KEYS:
        if k in rows:
            v = rows[k]
            ix = pg.view(pg.shape + (1,) * (v.dim() - 2)).expand_as(v)
            out[k] = v.gather(1, ix)
    if "lep_slot" in rows:
        inv = torch.argsort(pg, 1)
        ls = rows["lep_slot"].long().clamp(0, pg.shape[1] - 1)
        out["lep_slot"] = inv.gather(1, ls[:, None])[:, 0].to(rows["lep_slot"].dtype)
    if "g61_top" in rows:
        out["g61_top"] = tops.to(rows["g61_top"].device, rows["g61_top"].dtype)
        out["g61_sub"] = subs.to(rows["g61_sub"].device, rows["g61_sub"].dtype)
    out["o63_perm"] = pg
    return out, st


def row_consts(bt: dict[str, Tensor], Mb: int, geo: dict[str, Any]) -> dict[str, Tensor]:
    st = geo["cst"]
    n = geo["n"]
    B = len(n)
    r = torch.arange(B, device=n.device)
    dep = (n - 1).clamp_min(0)
    p = bt["p"][:, :Mb].double()
    m = st["m"][:, :Mb].double()
    return dict(
        p=p,
        m=m,
        n=n,
        dep=dep,
        pdep=p[r, dep],
        mdep=st["m_min"][:, :Mb].double()[r, dep],
        adep=st["m_anchor"][:, :Mb].double()[r, dep],
        var_dep=geo["var_dep"],
        kmag=bt["kmag"].double(),
        W=bt["W"].double(),
    )


def _class_adm_t(sp: Tensor, eb: Tensor, K: Tensor, j: Tensor, n: Tensor) -> Tensor:
    dev = sp.device
    N, Mb = sp.shape
    V = vocab_tensor("top", dev)
    if N == 0:
        return torch.zeros(0, NCLS, dtype=torch.bool, device=dev)
    ar = torch.arange(Mb, device=dev)[None]
    inw = (ar > j[:, None]) & (ar < (j + LWIN)[:, None]) & (ar < (n - 1)[:, None])
    use128 = is_mask128(eb, batch_ndim=1)
    eb_t = poly_test(eb[:, None, :] if use128 else eb[:, None], ar, batch_ndim=2)
    K_t = poly_test(K[:, None, :] if use128 else K[:, None], ar, batch_ndim=2)
    ok = inw & eb_t & ~K_t
    oh = torch.nn.functional.one_hot(sp.clamp(0, NSP - 1), NSP)
    cnt = (oh * ok[..., None]).sum(1)
    spj = sp.gather(1, j.clamp_max(Mb - 1)[:, None])[:, 0]
    cnt = cnt + torch.nn.functional.one_hot(spj, NSP)
    has_j = V[:, spj].T >= 1
    fit = (cnt[:, None, :] >= V[None]).all(2)
    eligj = poly_test(eb, j, batch_ndim=1) & (j < n - 1) & ok.any(1)
    return has_j & fit & eligj[:, None]


def _gate_fields(rc, eb_t, gb, gkind, gj, gKC, gR, gns, Mb: int, budget: Tensor, wl: Tensor):
    p, m, n = rc["p"], rc["m"], rc["n"]
    dev = gb.device
    use128 = is_mask128(eb_t, batch_ndim=1)
    ar = torch.arange(Mb, device=dev)[None]
    nb = n[gb]
    main = gkind == 0
    m_col = main[:, None] if use128 else main
    C = torch.where(m_col, torch.zeros_like(gKC), gKC)
    firstC = torch.where(poly_bits_to_mask(C, Mb, batch_ndim=1), ar, Mb).amin(1)
    win0 = torch.where(main, gj, firstC)
    offs = win0[:, None] + torch.arange(LWIN, device=dev)[None]
    inb = (offs <= (nb - 2)[:, None]) & (offs < Mb)
    oc = offs.clamp_max(Mb - 1)

    def _bit(X: Tensor) -> Tensor:
        return poly_test(X[:, None, :] if use128 else X[:, None], oc, batch_ndim=2) & inb

    elig = _bit(eb_t[gb])
    K = torch.where(m_col, gKC, torch.zeros_like(gKC))
    inC = _bit(C)
    inR = _bit(gR)
    emitted = inC & (oc < gj[:, None])
    wflags = torch.stack(
        (
            inb,
            torch.where(main[:, None], elig, inC),
            torch.where(main[:, None], _bit(K), inR),
            torch.where(main[:, None], (oc == gj[:, None]) & inb, emitted),
        ),
        -1,
    ).double()
    suf = poly_range(gj, (nb - 1).clamp_min(0), dev, use128=use128)
    sysb = torch.where(m_col, suf & ~K, gR)
    Ps = poly_sum_p(p, gb, sysb, Mb) + main.to(p.dtype)[:, None] * rc["pdep"][gb]
    Ms = mass_of(Ps)
    ms = poly_sum_m(m, gb, sysb, Mb) + main.to(p.dtype) * rc["mdep"][gb]
    MC = torch.where(main, torch.zeros_like(Ms), mass_of(poly_sum_p(p, gb, C, Mb)))
    feat = torch.stack(
        (
            torch.log(Ms.clamp_min(1e-9)) / 5,
            torch.log((Ms - ms).clamp_min(1e-9)) / 5,
            torch.where(main, budget[gb, gj], torch.log(MC.clamp_min(1e-9)) / 5),
            gns.double() / 3,
            poly_popcount(sysb, Mb, batch_ndim=1).double() / 10,
            main.double(),
        ),
        -1,
    )
    return torch.cat((feat, wl[gb, gj].double()), -1), win0, wflags


def _term_geometry(bt, Mb: int, geo, T: list, dev: torch.device, *, scales: dict[str, float], qmax: float, use128: bool):
    if not T:
        z = torch.zeros(0, dtype=torch.int64, device=dev)
        return dict(t_b=z, t_n=0)
    rc = row_consts(bt, Mb, geo)
    A_arr = np.array([(t[0], t[1], t[2]) for t in T], dtype=np.int64)
    tb = torch.tensor(A_arr[:, 0], device=dev)
    kind = torch.tensor(A_arr[:, 1], device=dev)
    tj = torch.tensor(A_arr[:, 2], device=dev)
    sysb = poly_from_ints([t[3] for t in T], dev, use128=use128)
    sysdep = torch.tensor([t[4] for t in T], dtype=torch.bool, device=dev)
    objb = poly_from_ints([t[5] for t in T], dev, use128=use128)
    restb = poly_from_ints([t[6] for t in T], dev, use128=use128)
    restdep = torch.tensor([t[7] for t in T], dtype=torch.bool, device=dev)
    depth = torch.tensor([t[8] for t in T], dtype=torch.int64, device=dev)
    Sb = poly_from_ints([t[9] for t in T], dev, use128=use128)
    f = term_fields91(rc, tb, tj, kind, sysb, sysdep, objb, restb, restdep, depth, Sb, Mb, scales=scales, qmax=qmax)
    gm = f["gm"]
    return dict(
        t_b=tb, t_j=tj, t_kind=kind, t_depth=depth, t_ok=f["ok"], t_z=gm["z"], t_xi=gm["xi"],
        t_xlo=gm["xlo"], t_xhi=gm["xhi"], t_c=gm["c"], t_phi=gm["phi"], t_logY=gm["logY"],
        t_refp=gm["ref_phi"], t_refr=gm["ref_rho"], t_logrho=gm["logrho"], t_kap=gm["kap"],
        t_lo=gm["lo"], t_A=gm["A"], t_zpres=gm["zpres"], t_hp=gm["hp"], t_role=f["role"],
        t_rolex=f["role_x"], t_comp=f["comp"], t_xs=f["xs"], t_xshi=f["xshi"], t_xfeat=f["xfeat"],
        t_xbits=objb, t_gbits=f["gbits"], t_Mo=f["m_o"], t_n=len(T),
        t_clo=gm["clo"], t_chi=gm["chi"], t_zlo=gm["zlo"], t_zhi=gm["zhi"], t_z91=gm["z91"],
        t_zorigin=gm["zorigin"], t_xleft=gm["xleft"], t_xright=gm["xright"], t_xwidth=gm["xwidth"],
        t_xiphys=gm["xi_phys"], t_rem_ok=gm["rem_ok"] & f["obj_ok"], t_logrho_base=gm["logrho_base"],
        t_xlogjac=f["xlogjac"], t_xsleft=f["xsleft"], t_xsright=f["xsright"], t_xswidth=f["xshi"],
    )


def _remx_geometry91(bt, Mb: int, geo, T: list, c62: dict, dev: torch.device, *, scales: dict[str, float], qmax: float, use128: bool):
    if not T:
        return dict(t_remx=torch.zeros(0, dtype=torch.bool, device=dev))
    remx = torch.tensor([t[10] if len(t) > 10 else 0 for t in T], dtype=torch.bool, device=dev)
    if not bool(remx.any()):
        return dict(t_remx=remx)
    rc = row_consts(bt, Mb, geo)
    tb = c62["t_b"]
    restb = poly_from_ints([t[6] for t in T], dev, use128=use128)
    Sb = poly_from_ints([t[9] for t in T], dev, use128=use128)
    M = c62["t_kap"] + c62["t_Mo"] + c62["t_lo"]
    MS = torch.where(poly_any(Sb, batch_ndim=1), mass_of(poly_sum_p(rc["p"], tb, Sb, Mb)), torch.zeros_like(M))
    rawhi, gbits, xf, role = remx_fields(
        rc["m"], tb, M, c62["t_kap"], restb, MS, poly_popcount(Sb, Mb, batch_ndim=1), Mb, qmax=qmax
    )
    km, k0 = bit_counts(rc["m"], tb, restb, Mb)
    al = fiber_exponent(km, k0).to(c62["t_Mo"])
    au = emission_exponent(c62["t_Mo"])
    ah = torch.where(c62["t_kap"] <= DELTA, au, 0.0)
    raw = c62["t_xiphys"]
    left, right, hi, jac = group_xs_distances(raw, torch.zeros_like(raw), rawhi, scales["xs0"], scales["xs0"], al, ah)
    xs = torch.where(left <= right, left, hi - right)
    c62["t_logrho"] = torch.where(remx, c62["t_logrho_base"], c62["t_logrho"])
    valid = c62["t_rem_ok"] & (raw > 0) & (raw <= rawhi) & (hi > 0) & torch.isfinite(jac)
    c62["t_ok"] = torch.where(remx, valid, c62["t_ok"])
    return dict(
        t_remx=remx, t_xs2=xs, t_xshi2=hi, t_xbits2=restb, t_gbits2=gbits, t_xfeat2=xf, t_rolex2=role,
        t_xs2left=left, t_xs2right=right, t_xs2width=hi, t_xlogjac2=jac,
    )


def c62_geometry(
    bt: dict[str, Any],
    Mb: int,
    geo: dict[str, Any],
    *,
    scales: dict[str, float] = DEFAULT_SCALES,
    qmax: float = 10.0,
    drop_all: bool = False,
    struct_only: bool = False,
) -> dict[str, Any]:
    """Build class-first ``geo['c62']`` composite split geometry (width-polymorphic 64/128-bit)."""
    dev = bt["p"].device
    use128 = Mb > 64 or ("g61_top" in bt and bt["g61_top"].ndim == 3 and bt["g61_top"].shape[-1] == 2)
    p = bt["p"][:, :Mb].double().detach().cpu().numpy()
    m = geo["cst"]["m"][:, :Mb].double().detach().cpu().numpy()
    n_np = geo["n"].detach().cpu().numpy()
    ls = geo["wl50_slot"].detach().cpu().numpy()
    lok = geo["wl50_ok"].detach().cpu().numpy()
    trow = set(geo["trow"].detach().cpu().tolist())
    eb = elig_bits(n_np, ls, lok)
    sp_np = spc_table(dev)[bt["classes"][:, :Mb].long()].detach().cpu().numpy()
    has = np.zeros(len(n_np), bool)
    if not drop_all and "g61_top" in bt:
        has = _has_groups_tensor(bt["g61_top"]).detach().cpu().numpy()
        tops = _mask_tensor_to_int_array(bt["g61_top"])
        subs = _mask_tensor_to_int_array(bt["g61_sub"])
    progs: dict[int, tuple] = {}
    why: dict[str, int] = {}
    nkeep = ngrp = 0
    for b in np.nonzero(has)[0].tolist():
        nb = int(n_np[b])
        gs = []
        for k in range(NT_ROW):
            C = int(tops[b, k])
            if C:
                gs.append((C, tuple(int(x) for x in subs[b, k] if int(x))))
        ngrp += len(gs)
        kept, w = validate_groups(gs, p[b, :nb], m[b, :nb], sp_np[b, :nb], nb, int(eb[b]))
        for r, c_w in w.items():
            why[r] = why.get(r, 0) + c_w
        if not kept:
            has[b] = False
            continue
        nkeep += len(kept)
        progs[b] = path_program(p[b, :nb], m[b, :nb], sp_np[b, :nb], nb, int(eb[b]), b in trow, kept)
        progs[b][0].z62 = {int(C_): int(cls_) for C_, _, cls_ in kept}

    B = len(has)
    BM = B * Mb
    T, Gt, Dt, Id, Io, St, Op = [], [], [], [], [], [], []
    t_off, d_off, i_off, s_off = {}, {}, {}, {}
    prow, pref_kind, pref_val = [], [], []
    for b in sorted(progs):
        pr, refs = progs[b]
        t_off[b], d_off[b], i_off[b], s_off[b] = len(T), len(Dt), len(Id), len(St)
        g0 = len(Gt)
        for s_item in pr.terms:
            T.append((b,) + s_item)
        for g_item in pr.gates:
            Gt.append((b, g_item[0], g_item[1], g_item[2], g_item[3], g_item[4]))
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
            for k_opt in opts:
                Op.append((si, k_opt))
            St.append((g0 + gi, kind_, cls, tgt, P, last, len(opts), left, r0 + ch))
        for kind_r, v_r in refs:
            prow.append(b)
            k_ = {"lp": 1, "lpt": 2, "t": 3, "d": 4, "i": 5, "s": 6}[kind_r]
            pref_kind.append(k_)
            pref_val.append(b * Mb + v_r if k_ <= 2 else {3: t_off, 4: d_off, 5: i_off, 6: s_off}[k_][b] + v_r)

    n_t = geo["n"]
    sp_t = torch.tensor(sp_np, dtype=torch.int64, device=dev)
    eb_t = poly_from_ints([int(x) for x in eb], dev, use128=use128)
    has_t = torch.tensor(has, dtype=torch.bool, device=dev)

    bb_all = torch.arange(B, device=dev).repeat_interleave(Mb)
    jj_all = torch.arange(Mb, device=dev).repeat(B)
    adm_all = _class_adm_t(sp_t[bb_all], eb_t[bb_all], poly_zeros((len(bb_all),), dev, use128=use128), jj_all, n_t[bb_all])
    ex = adm_all.any(1)
    eg_b, eg_j, eg_adm = bb_all[ex], jj_all[ex], adm_all[ex]
    keep = ~has_t[eg_b]
    eg_b, eg_j, eg_adm = eg_b[keep], eg_j[keep], eg_adm[keep]

    NG0, ND0 = len(Gt), len(Dt)
    NE = len(eg_b)
    NT_, NG, ND, NI, NS = len(T), NG0 + NE, ND0 + NE, len(Id), len(St)
    o_t = 1 + 2 * BM
    o_d = o_t + NT_
    o_i = o_d + ND
    o_s = o_i + NI
    kind_a = np.asarray(pref_kind, np.int64)
    val_a = np.asarray(pref_val, np.int64)
    base_a = np.select([kind_a == 1, kind_a == 2, kind_a == 3, kind_a == 4, kind_a == 5], [1, 1 + BM, o_t, o_d, o_i], o_s)
    path_row = torch.cat((torch.tensor(np.asarray(prow, np.int64), dtype=torch.int64, device=dev), eg_b))
    path_ref = torch.cat((torch.tensor(base_a + val_a, dtype=torch.int64, device=dev), o_d + ND0 + torch.arange(NE, device=dev)))
    sk = kind_a >= 4
    s_row = torch.cat((torch.tensor(np.asarray(prow, np.int64)[sk], dtype=torch.int64, device=dev), eg_b))
    s_ref = torch.cat((torch.tensor((base_a + val_a)[sk] - o_d, dtype=torch.int64, device=dev), ND0 + torch.arange(NE, device=dev)))

    c62: dict[str, Any] = dict(
        B=B, Mb=Mb, NT=NT_, NG=NG, ND=ND, NI=NI, NS=NS,
        path_row=path_row, path_ref=path_ref, s_row=s_row, s_ref=s_ref,
        has_grp=has_t, n_grp=ngrp, n_keep=nkeep, drop_why=why, struct_only=bool(struct_only),
    )
    if not struct_only:
        c62.update(_term_geometry(bt, Mb, geo, T, dev, scales=scales, qmax=qmax, use128=use128))
        xc = [
            progs[t[0]][0].z62[t[5]] if t[1] == K_OT else (NCLS + inner_index_of(t[5], sp_np[t[0]]) if t[1] == K_SOT else -1)
            for t in T
        ]
        xc2 = [NCLS + inner_index_of(t[6], sp_np[t[0]]) if len(t) > 10 and t[10] else -1 for t in T]
        c62["t_xcls"] = torch.tensor(xc, dtype=torch.int64, device=dev)
        c62["t_xcls2"] = torch.tensor(xc2, dtype=torch.int64, device=dev)

    # Gate geometry
    GA = torch.tensor([(g[0], g[1], g[2], g[5]) for g in Gt], dtype=torch.int64, device=dev).reshape(-1, 4)
    z_ = torch.zeros_like(eg_b)
    GA_all = torch.cat((GA, torch.stack((eg_b, z_, eg_j, z_), 1)), 0)
    zm = poly_zeros((len(eg_b),), dev, use128=use128)
    gKC = torch.cat((poly_from_ints([g[3] for g in Gt], dev, use128=use128), zm), 0)
    gR = torch.cat((poly_from_ints([g[4] for g in Gt], dev, use128=use128), zm), 0)
    gb, gkind, gj, gns = GA_all[:, 0], GA_all[:, 1], GA_all[:, 2], GA_all[:, 3]
    if len(gb):
        rc = row_consts(bt, Mb, geo)
        budget = b_scalar(tf_budget(geo)[:, :Mb].double())
        feat, win0, wflags = _gate_fields(rc, eb_t, gb, gkind, gj, gKC, gR, gns, Mb, budget, geo["wl50"][:, :Mb])
        c62.update(
            g_b=gb, g_kind=gkind, g_j=gj, g_KC=gKC, g_R=gR, g_feat=feat, g_win0=win0, g_wflags=wflags, g_n=len(gb),
            pt_g=torch.zeros(0, dtype=torch.int64, device=dev),
            pt_bits=poly_zeros((0,), dev, use128=use128),
            pt_feat=torch.zeros(0, N_PF + LWIN, dtype=torch.float64, device=dev),
            pt_n=0, eb_t=eb_t,
        )
    else:
        z0 = torch.zeros(0, dtype=torch.int64, device=dev)
        c62.update(g_b=z0, g_n=0, pt_n=0, pt_g=z0)

    if not struct_only:
        c62.update(_remx_geometry91(bt, Mb, geo, T, c62, dev, scales=scales, qmax=qmax, use128=use128))

    d_g = torch.tensor([d[0] for d in Dt], dtype=torch.int64, device=dev)
    d_cls = torch.tensor([d[1] for d in Dt], dtype=torch.int64, device=dev)
    c62["d_g"] = torch.cat((d_g, NG0 + torch.arange(NE, device=dev)))
    c62["d_cls"] = torch.cat((d_cls, torch.full((NE,), -1, dtype=torch.int64, device=dev)))
    adm0 = _class_adm_t(sp_t[c62["g_b"][d_g]], eb_t[c62["g_b"][d_g]], c62["g_KC"][d_g], c62["g_j"][d_g], n_t[c62["g_b"][d_g]]) if ND0 else torch.zeros(0, NCLS, dtype=torch.bool, device=dev)
    c62["d_adm"] = torch.cat((adm0, eg_adm), 0)
    if NI:
        c62["id_g"] = torch.tensor([x[0] for x in Id], dtype=torch.int64, device=dev)
        c62["id_cls"] = torch.tensor([x[1] for x in Id], dtype=torch.int64, device=dev)
        c62["id_ch"] = torch.tensor([x[2] for x in Id], dtype=torch.int64, device=dev)
        IO_t = torch.tensor(Io, dtype=torch.int64, device=dev)
        c62["io_s"], c62["io_code"] = IO_t[:, 0], IO_t[:, 1]
    if NS:
        S_ = torch.tensor([(x[0], x[1], x[2], x[3], x[5], x[6], x[7], x[8]) for x in St], dtype=torch.int64, device=dev)
        st_g, st_kind, st_cls, st_tgt, st_last, st_nopt, st_left, st_ch = (S_[:, k] for k in range(8))
        st_P = poly_from_ints([x[4] for x in St], dev, use128=use128)
        O_ = torch.tensor(Op, dtype=torch.int64, device=dev)
        op_s, op_slot = O_[:, 0], O_[:, 1]
        gb_s = c62["g_b"][st_g]
        win0_s = c62["g_win0"][st_g]
        m_d = geo["cst"]["m"][:, :Mb].double()
        sumP = poly_sum_m(m_d, gb_s, st_P, Mb)
        sizeP = poly_popcount(st_P, Mb, batch_ndim=1).double()
        Lf = float(LWIN)
        st_feat = torch.stack(
            (sizeP / KMAX, sumP, st_kind.double(), (st_last - win0_s).double() / Lf, st_nopt.double() / Lf, st_left.double() / KMAX),
            -1,
        )
        ob = gb_s[op_s]
        mk = m_d[ob, op_slot.clamp(0, Mb - 1)]
        op_feat = torch.stack((torch.zeros_like(mk), (op_slot - win0_s[op_s]).double() / Lf, (op_slot - st_last[op_s]).double() / Lf, mk), -1)
        c62.update(
            st_n=NS, op_n=len(Op), st_g=st_g, st_kind=st_kind, st_cls=st_cls, st_tgt=st_tgt, st_P=st_P,
            st_last=st_last, st_ch=st_ch, st_feat=st_feat, op_s=op_s, op_slot=op_slot, op_feat=op_feat, op_b=ob,
        )
    else:
        z0 = torch.zeros(0, dtype=torch.int64, device=dev)
        c62.update(st_n=0, op_n=0, st_g=z0, op_s=z0)
    return c62


def c63_geometry(bt: dict[str, Any], Mb: int) -> dict[str, Any]:
    """Build object-chooser ``geo['c63o']`` steps on reordered rows (width-polymorphic 64/128-bit)."""
    dev = bt["p"].device
    sm = bt["slot_mask"][:, :Mb].bool()
    B = sm.shape[0]
    n = sm.sum(1)
    ar = torch.arange(Mb, device=dev)[None]
    ind = sm & (ar < (n - 1)[:, None])
    spc_tbl = spc_table(dev)
    sp = spc_tbl[bt["classes"][:, :Mb].long().clamp_min(0)].clamp(0, NSP - 1)
    oh = torch.nn.functional.one_hot(sp, NSP) * ind[..., None]
    cnt = oh.flip(1).cumsum(1).flip(1)
    step = ind.clone()
    ncat = int(spc_tbl.shape[0])
    tgt = bt["classes"][:, :Mb].long().clamp_min(0)
    ln = torch.ones(B, Mb, dtype=torch.int64, device=dev)
    has = torch.zeros(B, dtype=torch.bool, device=dev)
    if "g61_top" in bt:
        tops = _mask_tensor_to_int_array(bt["g61_top"])
        subs = _mask_tensor_to_int_array(bt["g61_sub"])
        spn = sp.detach().cpu().numpy()
        rows_g = np.nonzero(_has_groups_tensor(bt["g61_top"]).detach().cpu().numpy())[0].tolist()
        if rows_g:
            st_np = step.detach().cpu().numpy()
            tg_np = tgt.detach().cpu().numpy()
            ln_np = ln.detach().cpu().numpy()
            for b in rows_g:
                for k in range(tops.shape[1]):
                    C = int(tops[b, k])
                    if not C:
                        continue
                    mem = [i for i in range(Mb) if (C >> i) & 1]
                    assert mem == list(range(mem[0], mem[-1] + 1)), ("group not contiguous", b, C)
                    assert (C >> Mb) == 0, ("group member beyond batch slots", b, C, Mb)
                    ss = tuple(int(x) for x in subs[b, k] if int(x))
                    cls = class_of(C, ss, spn[b])
                    assert cls >= 0, ("kept group without class", b, C)
                    st_np[b, mem[1:]] = False
                    tg_np[b, mem[0]] = ncat + cls
                    ln_np[b, mem[0]] = len(mem)
            step = torch.from_numpy(st_np).to(dev)
            tgt = torch.from_numpy(tg_np).to(dev)
            ln = torch.from_numpy(ln_np).to(dev)
            hb = torch.zeros(B, dtype=torch.bool)
            hb[rows_g] = True
            has = hb.to(dev)
    ob, oj = step.nonzero(as_tuple=True)
    return dict(o_n=int(len(ob)), o_b=ob, o_j=oj, o_tgt=tgt[ob, oj], o_len=ln[ob, oj], o_cnt=cnt[ob, oj], has_grp=has, ncat=ncat)


@torch.no_grad()
def build_k91_teacher_geometry(
    bt: dict[str, Any],
    Mb: int,
    *,
    scales: dict[str, float] = DEFAULT_SCALES,
    qmax: float = 10.0,
    broad_clip: bool = True,
    lepton_mask: Tensor | None = None,
) -> dict[str, Any]:
    """Stateless K91 V2 teacher-forcing geometry matching the complete ``gfchain`` O65B wrapper chain."""
    c = chart_from_batch(bt, Mb)
    p = bt["p"][:, :Mb]
    geo = tf_geometry91(
        p, c["slot_mask"], c["fixed"], c["lower"], c["variable"], c["reference"], c["kmag"],
        W=c["W"], scales=scales, qmax=qmax, broad_clip=broad_clip,
    )
    geo.update(
        tf_inv(
            p, c["slot_mask"].bool(), bt["W"], bt["kmag"],
            bt["fixed_mass64"][:, :Mb], bt["variable"][:, :Mb], qmax=qmax,
        )
    )
    geo.update(tf_rec(p, c["slot_mask"], bt["W"], bt["kmag"]))
    geo.update(tf_wl(p, c["slot_mask"], bt["W"], bt["kmag"], bt["classes"][:, :Mb], lepton_mask=lepton_mask))
    geo.update(index_geometry52(geo))
    if "g61_top" in bt:
        geo["c62"] = c62_geometry(bt, Mb, geo, scales=scales, qmax=qmax)
    geo["c63cls"] = bt["classes"][:, :Mb].long()
    geo["c63o"] = c63_geometry(bt, Mb)
    return geo
