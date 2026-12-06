"""Test 62 Stage 1b (6 Nov 2026), Change 2 (PREREG62 change2_channels_at_K_ne_0): T51's channel mixture for the MAIN
emissions while a group is open (K != 0).

Test 59 / 61' emit a main particle at K != 0 with the plain channel only, on the main system
    S' = running recoil - the open groups' unemitted 4-momentum = sum of the unclaimed slots >= j + the remnant
(bld59.term_fields with sysb = ~K & suffix(j), geo59.split_geometry). Here the same split uses T51's per-split mixture on S':
    log g(p_j) = logsumexp_c [L_c + log g_c(p_j)] - logsumexp_c L_c,   c in {plain} u {partner i < j} u {cluster C} u {TR (a, C)}
  * plain   : the Test 59 K != 0 plain term, unchanged (heads on g + role59(g, role), pool 0, S' chart);
  * partner : T51's partner channel (pdc29 partner chart, geom29 pair features) with the system R_j -> S' (frame, mass, kappa,
              floor lo of the rest, fixed-energy flag of the rest); partner candidates = every earlier particle (as T51);
  * cluster : T51's cluster channel (geom31, rule nn2X) on S', candidates = T51's prefix nodes at split j;
  * TR      : T51's two-reference channel (tr51, nn3X pairs x 3 nearest singletons, cap 16) on S'; its recoil-mass factor is
              the K != 0 plain term's own M' density (the TR channel adds no second M' model, as in T51);
  * tails   : off at K != 0 (see NOTES62_1b.md: T51's tail draws the main system's last two bodies and the remnant jointly at
              a = n - 3 and closes the event; at K != 0 the main system's second-to-last body is not the next split -- group
              members are emitted in between -- so the tail's (lp_b at b = a + 1, event-closing draw) structure has no
              counterpart without a deferred-emission sampler state).
Candidate sets are T51's prefix functions (unchanged). Channel heads are T51's own (on the GRU state g); router logits are
T51's (ptr0 / ptr / ptr_tr on g) + a zero-initialised role offset rtr62(g, role) [plain, partner, cluster, TR] (role = the
Test 59 role features of the term). Every channel is a normalised density of p_j in its own chart converted to the split's
common measure (d^3p/E free, (p*/2M) dOmega when the rest is the fixed-mass remnant alone) with T51's Jacobians evaluated
in S's rest frame, so the per-split mixture is exact. K = 0 splits are untouched (T51 bitwise).

Switch: SC_CH62=1 at model construction creates rtr62 and sets mdl.ch62_on (runtime toggle); the builder adds the k62
entries to geo['c61'] when SC_CH62=1 (bld61.assemble). With SC_CH62 unset the code path is 61' bitwise.
"""
from __future__ import annotations

import math
import os

import torch
import torch.nn as nn

import geom29 as G
import geom31 as G31
import tr51
import pdc29 as pdc
from pdc29 import brc, mass_of
import geo59 as GO
from pret31 import qfeat, mol_sample, mol_split

K_MT = 0                       # cmp59 term kind: main particle at K != 0
CL_RULE = 'nn2X'               # T51 cluster rule (cfg32 _FIX)
N_KIND = 4                     # router offsets: plain, partner, cluster, TR
KINDS = ('plain', 'partner', 'cluster', 'tr')
TINY = 1e-300


def enabled():
    return os.environ.get('SC_CH62', '0') == '1'


def attach(mdl, n_role):
    """Called at the end of pret61.PRET.__init__ (after every 61' module, so their initialisation is unchanged)."""
    mdl.ch62_on = enabled()
    if mdl.ch62_on:
        gru = mdl.gru.hidden_size
        mdl.rtr62 = nn.Sequential(nn.Linear(gru + n_role, 64), nn.SiLU(), nn.Linear(64, N_KIND))
        with torch.no_grad():
            mdl.rtr62[-1].weight.zero_(); mdl.rtr62[-1].bias.zero_()


def _seg_lse(x, seg, n):
    m = torch.full((n,), -math.inf, dtype=x.dtype, device=x.device).scatter_reduce(0, seg, x.detach(), 'amax')
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    s = torch.zeros(n, dtype=x.dtype, device=x.device).index_add(0, seg, torch.exp(x - m[seg]))
    pos = s > 0
    return torch.where(pos, m + torch.log(torch.where(pos, s, torch.ones_like(s))), torch.full_like(s, -math.inf))


def _rowpad(x):
    return (x * 0).sum(1)


# ================================================================================================ teacher forcing (builder)
@torch.no_grad()
def tf_fields(bt, Mb, geo, T, dev=None):
    """k62 entries for the K_MT terms of the term list T (bld61.assemble's tuples (b, kind, j, sysb, sysdep, objb, restb,
    restdep, depth, Sb, rem), global term index = position). Keys:
      k62_n, k62_t [NK] (term index), k62_b, k62_j
      kp_*  partners  (k, i, Q, Qlo, Qhi, yE, psi, fixed, logrho, win, data, G)
      kc_*  clusters  (k, bits, Q (= xi), Qlo, Qhi, yE, psi, fixed, logrho, win, data, G, xiC)
      kr_*  TR        (k, a, C, G, pok, E, p, Xi, XiLo, XiHi, Xo, XoLo, XoHi, bit, logrho, data)"""
    import bld59 as B59
    dev = bt['p'].device if dev is None else dev
    kt = [i for i, t in enumerate(T) if t[1] == K_MT]
    zl = lambda: torch.zeros(0, dtype=torch.int64, device=dev)  # noqa: E731
    if not kt:
        return dict(k62_n=0, k62_t=zl(), kp_k=zl(), kc_k=zl(), kr_k=zl())
    rc = B59.row_consts(bt, Mb, geo)
    p, m = rc['p'], rc['m']
    mask = bt['slot_mask'][:, :Mb].bool()
    i64 = lambda xs: torch.tensor(xs, dtype=torch.int64, device=dev)  # noqa: E731
    tb = i64([T[i][0] for i in kt]); tj = i64([T[i][2] for i in kt])
    f = B59.term_fields(rc, tb, tj, i64([T[i][1] for i in kt]), i64([T[i][3] for i in kt]),
                        torch.tensor([T[i][4] for i in kt], dtype=torch.bool, device=dev), i64([T[i][5] for i in kt]),
                        i64([T[i][6] for i in kt]), torch.tensor([T[i][7] for i in kt], dtype=torch.bool, device=dev),
                        i64([T[i][8] for i in kt]), i64([T[i][9] for i in kt]), Mb)
    out = dict(k62_n=len(kt), k62_t=i64(kt), k62_b=tb, k62_j=tj)
    out.update(_channels(p, m, mask, Mb, tb, tj, f, geo))
    return out


def _channels(p, m, mask, Mb, tb, tj, f, geo=None):
    """Channel entries of main splits (rows tb, slots tj) whose system / rest are given by term_fields output f."""
    dev = p.device
    dd = torch.float64
    gm = f['gm']
    R4, M_, lo, kap, Mnext = f['R'], gm['M'], f['lo'], gm['kap'], gm['Mnext']
    fE = f['rk'] == GO.REST_FIXED
    L = brc.inverse_boost_matrix(R4, M_)
    Bas = brc.frame(R4, M_)
    NK = len(tb)
    out = {}
    # ------------------------------------------------------------------ rows subset (for prefix-only tables)
    rows_u, inv = torch.unique(tb, return_inverse=True)
    # ------------------------------------------------------------------ partners: every earlier particle i < j (geom29.pair_index)
    ar = torch.arange(Mb, device=dev)
    sel = (ar[None] < tj[:, None]) & mask[tb]
    pk, pi = sel.nonzero(as_tuple=True)
    b_, j_ = tb[pk], tj[pk]
    e = pdc.partner_encode(R4[pk], M_[pk], p[b_, pi], p[b_, j_], m[b_, pi], m[b_, j_], lo[pk], fE[pk])
    thr = m[b_, pi] + m[b_, j_]
    Q = e['m'] - thr
    Qlo = (e['m_lo'] - thr).clamp_min(0)
    Qhi = (e['m_hi'] - thr).clamp_min(0)
    vi = torch.einsum('nyx,ny->nx', Bas[pk], torch.einsum('nxy,ny->nx', L[pk], p[b_, pi])[:, 1:])
    w = e['w']
    vz = vi[:, 2] / w.clamp_min(TINY)
    fEp = fE[pk]
    logrho = torch.where(fEp, torch.log(e['m'].clamp_min(TINY)) - torch.log(2 * M_[pk]) - torch.log(w.clamp_min(TINY)),
                         torch.log(e['m'].clamp_min(TINY)) + torch.log((e['Ehi'] - e['Elo']).clamp_min(TINY)) - torch.log(w.clamp_min(TINY)))
    win_ok = (w > 1e-12) & (Qhi > Qlo) & (Qlo < G.QMAX)
    QN = G.nearest_pair_Q(p[rows_u], mask[rows_u], m[rows_u])
    Qmin = QN[inv[pk], pi, j_]
    Gf = G.pair_features(w, e['Ep'], vz, Qlo, Qhi, e['Emax'], m[b_, j_], M_[pk], kap[pk], fEp, 0.0, 0.0, (j_ - pi).to(w), Qmin,
                         m[b_, pi] > 0, m[b_, j_] > 0)
    data_ok = e['ok'] & torch.isfinite(logrho) & (Q >= Qlo - 1e-9) & (Q <= Qhi + 1e-9) & (fEp | (e['Ehi'] > e['Elo']))
    out.update(kp_k=pk, kp_i=pi, kp_Q=Q, kp_Qlo=Qlo, kp_Qhi=Qhi, kp_yE=e['yE'], kp_psi=e['psi'], kp_fixed=fEp, kp_logrho=logrho,
               kp_win=win_ok, kp_data=data_ok, kp_G=Gf)
    # ------------------------------------------------------------------ clusters (geom31.tf_clusters, T51's nodes at split j)
    keyT = tb * Mb + tj
    order = torch.argsort(keyT)
    ks = keyT[order]

    def lookup(b, j):
        key = b * Mb + j
        pos = torch.searchsorted(ks, key).clamp_max(len(ks) - 1)
        return order[pos], ks[pos] == key
    if geo is not None and 'kb' in geo:
        ck, hit = lookup(geo['kb'], geo['kj'])
        hi = hit.nonzero().flatten()
        ck, bits, ccol = ck[hi], geo['kbits'][hi], geo['kc'][hi]
    else:
        import geofast33 as GFm
        nodes = GFm.rule_nodes(p[rows_u], m[rows_u], mask[rows_u], CL_RULE)          # [U, M, K]
        nk = nodes[inv, tj]                                                            # [NK, K]
        ck, ccol = (nk != 0).nonzero(as_tuple=True)                                   # rule_nodes: zeros at j < 2
        bits = nk[ck, ccol]
    cb, cj = tb[ck], tj[ck]
    PC, MC, xiC = G31.cluster_state(p[cb], m[cb], bits[:, None])
    PC, MC, xiC = PC[:, 0], MC[:, 0], xiC[:, 0]
    fEc = fE[ck]
    e = G31.cluster_encode(R4[ck], M_[ck], PC, MC, xiC, p[cb, cj], m[cb, cj], lo[ck], fEc)
    vi = torch.einsum('nyx,ny->nx', Bas[ck], torch.einsum('nxy,ny->nx', L[ck], PC)[:, 1:])
    w = e['w']
    logrho = torch.where(fEc, torch.log(e['m'].clamp_min(TINY)) - torch.log(2 * M_[ck]) - torch.log(w.clamp_min(TINY)),
                         torch.log(e['m'].clamp_min(TINY)) + torch.log((e['Ehi'] - e['Elo']).clamp_min(TINY)) - torch.log(w.clamp_min(TINY)))
    size = G31.popcount(bits, Mb)
    top = torch.where(G31.bits_to_mask(bits, Mb), ar[None], torch.full((len(bits), Mb), -1, device=dev)).amax(1)
    Gf = G31.cluster_features(w, e['Ep'], vi[:, 2] / w.clamp_min(TINY), e['xi_lo'], e['xi_hi'], e['Emax'], m[cb, cj], M_[ck],
                              kap[ck], fEc, (cj - top).to(w), size, xiC, MC)
    win_ok = G31.window_valid(w, e['xi_lo'], e['xi_hi'])
    data_ok = e['ok'] & torch.isfinite(logrho) & (e['xi'] >= e['xi_lo'] - 1e-9) & (e['xi'] <= e['xi_hi'] + 1e-9) & (fEc | (e['Ehi'] > e['Elo']))
    out.update(kc_k=ck, kc_col=ccol, kc_bits=bits, kc_Q=e['xi'], kc_Qlo=e['xi_lo'], kc_Qhi=e['xi_hi'], kc_yE=e['yE'], kc_psi=e['psi'],
               kc_fixed=fEc, kc_logrho=logrho, kc_win=win_ok, kc_data=data_ok, kc_G=Gf, kc_xiC=xiC)
    # ------------------------------------------------------------------ TR (tr52.ranked_all = T51's candidates at (b, j); frame on S')
    import geofast33 as GFm
    import tr52
    nodes3 = GFm.rule_nodes(p[rows_u], m[rows_u], mask[rows_u], tr51.TR_RULE)
    actK = torch.zeros(len(rows_u), Mb, dtype=torch.bool, device=dev)
    actK[inv, tj] = True
    pu, mu_, masku = p[rows_u], m[rows_u], mask[rows_u]
    rb, rj, ra, rC, rcol, ru, rv = tr52.ranked_all(pu, mu_, masku, nodes3, actK)
    tk, hit = lookup(rows_u[rb], rj)
    assert bool(hit.all()), 'Test 62 ch62: TR candidate outside the K != 0 main splits'
    pa = pu[rb, ra]
    PCt = (pu[rb, ru] + pu[rb, rv]) + _rowpad(pu)[rb]
    PB = PCt + pa
    ma = mu_[rb, ra]
    SB = ((mu_[rb, ru] + mu_[rb, rv]) + _rowpad(mu_[..., None])[rb, 0]) + ma
    MB = mass_of(PB)
    xiB = (MB - SB).clamp_min(0)
    mj = mu_[rb, rj]
    ft = tr51.frame(R4[tk], M_[tk], pa, PB)
    qj = torch.einsum('nxy,ny->nx', ft['L'], pu[rb, rj])
    et = tr51.encode(ft, M_[tk], Mnext[tk], fE[tk], qj, mj, ma, MB, xiB)
    gap = (rj - torch.maximum(ra, rv)).to(dd)
    Ft = tr51.features(ft, M_[tk], mj, ma, MB, xiB, gap)
    out.update(kr_k=tk, kr_col=rcol, kr_a=ra, kr_C=rC, kr_G=Ft, kr_pok=tr51.prefix_ok(ft), kr_E=et['E'], kr_p=et['p'], kr_Xi=et['xi_in'],
               kr_XiLo=et['ilo'], kr_XiHi=et['ihi'], kr_Xo=et['xi_out'], kr_XoLo=et['olo'], kr_XoHi=et['ohi'], kr_bit=et['b'],
               kr_logrho=et['logrho'], kr_data=et['ok'], kr_MB=MB, kr_xiB=xiB, kr_ma=ma)
    return out


# ================================================================================================ likelihood
def mix(mdl, c, g, sig, ls, vi, lxi, diag=False):
    """Replace the K_MT terms' plain log densities in ls [NT] by T51's per-split mixture on S'. vi: the valid term indices of
    _cmp61, lxi [len(vi)]: their M' log densities (the plain channel's own; reused by the TR channel). Returns (ls, info)."""
    if not getattr(mdl, 'ch62_on', False):
        return ls, {}
    if 'k62_n' not in c and c['NT'] and bool((c['t_kind'] == K_MT).any()):
        raise KeyError('Test 62 ch62: K != 0 main terms but no k62 entries (build the geometry with SC_CH62=1)')
    NK = int(c.get('k62_n', 0))
    if NK == 0:
        return ls, {}
    dev, dd = g.device, torch.float64
    kt = c['k62_t']
    tb, tj = c['t_b'][kt], c['t_j'][kt]
    okk = c['t_ok'][kt]
    lxi_full = torch.full((len(ls),), -math.inf, dtype=dd, device=dev).index_put((vi,), lxi.to(dd))
    gk = g[tb, tj]
    off = mdl.rtr62(torch.cat((gk, c['t_role'][kt].to(mdl.dt)), -1)).double()          # [NK, 4], zero at initialisation
    segs = [torch.arange(NK, device=dev)]
    Ls = [mdl.ptr0(gk)[:, 0].double() + off[:, 0]]
    Gs = [ls[kt]]
    kinds = [torch.zeros(NK, dtype=torch.int64, device=dev)]
    # ---------------------------------------------------------------- partners
    iv = (c['kp_win'] & okk[c['kp_k']]).nonzero().flatten()
    if len(iv):
        k_ = c['kp_k'][iv]
        b_, j_, i_ = tb[k_], tj[k_], c['kp_i'][iv]
        h = mdl.pair_h(g[b_, j_], sig[b_, i_], sig[b_, j_], c['kp_G'][iv])
        lgf, _ = mdl._pair_logf(h, c['kp_Q'][iv], c['kp_Qlo'][iv], c['kp_Qhi'][iv], c['kp_yE'][iv], c['kp_psi'][iv], c['kp_fixed'][iv])
        segs.append(k_); Ls.append(mdl.ptr(h)[:, 0].double() + off[k_, 1])
        Gs.append(torch.where(c['kp_data'][iv], lgf - c['kp_logrho'][iv], torch.full_like(lgf, -math.inf)))
        kinds.append(torch.ones_like(k_))
    # ---------------------------------------------------------------- clusters
    ic = (c['kc_win'] & okk[c['kc_k']]).nonzero().flatten()
    if len(ic):
        k_ = c['kc_k'][ic]
        b_, j_ = tb[k_], tj[k_]
        h = mdl.pair_h_cl(g[b_, j_], mdl.sig_cluster(sig[b_], c['kc_bits'][ic]), sig[b_, j_], c['kc_G'][ic])
        lgf, _ = mdl._pair_logf(h, c['kc_Q'][ic], c['kc_Qlo'][ic], c['kc_Qhi'][ic], c['kc_yE'][ic], c['kc_psi'][ic], c['kc_fixed'][ic])
        segs.append(k_); Ls.append(mdl.ptr(h)[:, 0].double() + off[k_, 2])
        Gs.append(torch.where(c['kc_data'][ic], lgf - c['kc_logrho'][ic], torch.full_like(lgf, -math.inf)))
        kinds.append(torch.full_like(k_, 2))
    # ---------------------------------------------------------------- two-reference
    it = (c['kr_pok'] & okk[c['kr_k']]).nonzero().flatten()
    if len(it):
        k_ = c['kr_k'][it]
        b_, j_ = tb[k_], tj[k_]
        h = mdl._tr_h(g[b_, j_], sig, b_, c['kr_a'][it], c['kr_C'][it], j_, c['kr_G'][it])
        lt, _ = mdl._tr_logf(h, c['kr_E'][it], c['kr_p'][it], c['kr_Xi'][it], c['kr_XiLo'][it], c['kr_XiHi'][it], c['kr_Xo'][it],
                             c['kr_XoLo'][it], c['kr_XoHi'][it], c['kr_bit'][it])
        zp = c['t_zpres'][kt][k_]
        lM = torch.where(zp, lxi_full[kt][k_], torch.zeros_like(lt))
        gt_ = torch.where(c['kr_data'][it], lM + lt - c['kr_logrho'][it], torch.full_like(lt, -math.inf))
        gt_ = torch.where(torch.isnan(gt_), torch.full_like(gt_, -math.inf), gt_)
        segs.append(k_); Ls.append(mdl.ptr_tr(h)[:, 0].double() + off[k_, 3])
        Gs.append(gt_)
        kinds.append(torch.full_like(k_, 3))
    seg, Lv, Gv, kd = torch.cat(segs), torch.cat(Ls), torch.cat(Gs), torch.cat(kinds)
    num = _seg_lse(Lv + Gv, seg, NK)
    den = _seg_lse(Lv, seg, NK)
    val = num - den
    ls = ls.index_put((kt,), torch.where(okk, val, ls[kt]))
    info = dict(c62_n=NK, c62_val=val.detach(), c62_plain=Gs[0].detach())
    if diag or getattr(mdl, '_k62_diag', False):
        r = torch.exp((Lv + Gv - num[seg]).detach())
        resp = torch.zeros(NK, N_KIND, dtype=dd, device=dev).index_put((seg, kd), r, accumulate=True)
        pri = torch.zeros(NK, N_KIND, dtype=dd, device=dev).index_put((seg, kd), torch.exp((Lv - den[seg]).detach()), accumulate=True)
        info.update(c62_resp=resp, c62_prior=pri, c62_seg=seg, c62_kind=kd, c62_L=Lv.detach(), c62_G=Gv.detach())
    return ls, info


# ================================================================================================ sampler
def _draw_Mprime_k(mdl, g, role, R4, m_o, lo, A, rk, m_rest, gen):
    """The K != 0 plain term's recoil-mass draw (pret61._c59_draw_split's M' part; heads on g + role59(g, role))."""
    dev, dd = R4.device, torch.float64
    N = len(g)
    ok = torch.ones(N, dtype=torch.bool, device=dev)
    gt = mdl._grole(g, role)
    fg = torch.isfinite(gt).all(1)
    if not bool(fg.all()):
        gt = torch.where(fg[:, None], gt, torch.zeros_like(gt)); ok &= fg
    M_ = mass_of(R4)
    kap = M_ - m_o - lo
    span = (kap * (kap + 2 * lo)).clamp_min(0)
    w_ = brc.mass_window(kap.clamp_min(0), lo, A)
    zp = rk != GO.REST_FIXED
    hp = rk == GO.REST_VARDEP
    mp = zp & ~hp
    above = torch.zeros(N, dtype=dd, device=dev)
    up = torch.where(zp, torch.zeros_like(span), kap * (kap + 2 * m_rest))
    ih = hp.nonzero().flatten()
    if len(ih):
        xs_, _, _, okk = mdl.xi_head.sample_xi(gt[ih], lo[ih] - A[ih], lo[ih] + kap[ih].clamp_min(0) - A[ih], generator=gen)
        Mh = A[ih] + xs_
        ab = (Mh - lo[ih]) * (Mh + lo[ih])
        above[ih] = ab; up[ih] = span[ih] - ab; ok[ih] &= okk
    im = mp.nonzero().flatten()
    if len(im):
        zsd = mol_sample(*mol_split(mdl.head_z(gt[im]), mdl.components), generator=gen).double()
        zraw = zsd * mdl.scale[0].double() + mdl.loc[0].double()
        ab, upm = brc.coord_to_above_up(zraw, {k: v[im] for k, v in w_.items()})
        above[im] = ab; up[im] = upm
        ok[im] &= w_['feasible'][im] & torch.isfinite(ab) & (ab > 0) & (upm > 0)
    Mn = torch.where(zp, (lo.square() + above.clamp_min(0)).sqrt(), m_rest)
    return Mn, up, ok & (kap > 0)


@torch.no_grad()
def draw(mdl, rows, g, sig, R4, m_o, lo, A, rk, m_rest, kmag, W, role, p, m, mask, j, stats):
    """Main emission at K != 0 for rows (global row indices): channel from T51's router on S' (+ rtr62 role offset), then
    the channel's draw on S'. Returns (p_object, p_rest, ok) as pret61._c59_draw_split (which it calls for plain rows)."""
    if not getattr(mdl, 'ch62_on', False):
        return mdl._c59_draw_split(rows, g, sig, R4, m_o, lo, A, rk, m_rest, kmag, W, role)
    st = mdl._c59
    gen = st['gen']
    dev, dd = R4.device, torch.float64
    N = len(rows)
    B, Mx = mask.shape
    M_ = mass_of(R4)
    Lb, Li, Bas = brc.boost_matrix(R4, M_), brc.inverse_boost_matrix(R4, M_), brc.frame(R4, M_)
    fE = rk == GO.REST_FIXED
    kap = M_ - m_o - lo
    off = mdl.rtr62(torch.cat((g, role.to(mdl.dt)), -1)).double()
    pr, mr_, mk = p[rows].double(), m[rows].double(), mask[rows].bool()
    L0 = mdl.ptr0(g)[:, 0].double() + off[:, 0]
    dbg = mdl.__dict__.get('_k62_dbg')
    rec_ = dict(j=j, rows=rows.clone()) if dbg is not None else None
    # ---------------------------------------------------------------- partners i < j
    I = j
    Lp = torch.full((N, I), -math.inf, dtype=dd, device=dev)
    part = None
    if I > 0:
        pn, pi = (mk[:, :I]).nonzero(as_tuple=True)
        if len(pn):
            gm = pdc.partner_geometry(R4[pn], M_[pn], pr[pn, pi], mr_[pn, pi], m_o[pn], lo[pn], fE[pn])
            thr = mr_[pn, pi] + m_o[pn]
            Qlo = (gm['m_lo'] - thr).clamp_min(0); Qhi = (gm['m_hi'] - thr).clamp_min(0)
            Qp, _ = G.pair_excess(pr[:, :I, None], pr[:, None, :I], mr_[:, :I, None], mr_[:, None, :I])
            bad = torch.eye(I, dtype=torch.bool, device=dev)[None] | ~mk[:, :I, None] | ~mk[:, None, :I]
            Qmin = Qp.masked_fill(bad, math.inf).amin(2)[pn, pi]
            Gf = G.pair_features(gm['w'], gm['Ep'], gm['v'][:, 2] / gm['w'].clamp_min(G.TINY), Qlo, Qhi, gm['Emax'], m_o[pn], M_[pn],
                                 kap[pn], fE[pn], 0.0, 0.0, (j - pi).to(dd), Qmin, mr_[pn, pi] > 0, m_o[pn] > 0)
            win = (gm['w'] > 1e-12) & (Qhi > Qlo) & (Qlo < G.QMAX)
            h = mdl.pair_h(g[pn], sig[rows[pn], pi], sig[rows[pn], j], Gf)
            Lp[pn, pi] = torch.where(win, mdl.ptr(h)[:, 0].double() + off[pn, 1], torch.full_like(Qlo, -math.inf))
            part = dict(n=pn, i=pi, Qlo=Qlo, Qhi=Qhi, h=h)
            if rec_ is not None:
                rec_['part'] = (rows[pn], pi, win, Lp[pn, pi].clone())
    # ---------------------------------------------------------------- clusters
    Lc = torch.zeros(N, 0, dtype=dd, device=dev)
    clus = None
    if j >= 2:
        cbits = G31.candidates_at(pr, mr_, mk, j, CL_RULE)
        Lc = torch.full((N, cbits.shape[1]), -math.inf, dtype=dd, device=dev)
        cn, ci = (cbits != 0).nonzero(as_tuple=True)
        if len(cn):
            bb = cbits[cn, ci]
            PC, MC, xiC = G31.cluster_state(pr[cn], mr_[cn], bb[:, None])
            PC, MC, xiC = PC[:, 0], MC[:, 0], xiC[:, 0]
            wnd = G31.cluster_window(R4[cn], M_[cn], PC, MC, xiC, m_o[cn], lo[cn], fE[cn])
            gmc = wnd['g']
            size = G31.popcount(bb, Mx)
            jj = torch.arange(Mx, device=dev)
            top = torch.where(G31.bits_to_mask(bb, Mx), jj[None], torch.full((len(bb), Mx), -1, device=dev)).amax(1)
            Gf = G31.cluster_features(gmc['w'], gmc['Ep'], gmc['v'][:, 2] / gmc['w'].clamp_min(G.TINY), wnd['xi_lo'], wnd['xi_hi'],
                                      gmc['Emax'], m_o[cn], M_[cn], kap[cn], fE[cn], (j - top).to(dd), size, xiC, MC)
            win = G31.window_valid(gmc['w'], wnd['xi_lo'], wnd['xi_hi'])
            h = mdl.pair_h_cl(g[cn], mdl.sig_cluster(sig[rows[cn]], bb), sig[rows[cn], j], Gf)
            Lc[cn, ci] = torch.where(win, mdl.ptr(h)[:, 0].double() + off[cn, 2], torch.full_like(MC, -math.inf))
            clus = dict(n=cn, c=ci, bits=bb, PC=PC, MC=MC, xiC=xiC, Qlo=wnd['xi_lo'], Qhi=wnd['xi_hi'], h=h)
            if rec_ is not None:
                rec_['clus'] = (rows[cn], bb, win, Lc[cn, ci].clone())
    # ---------------------------------------------------------------- two-reference
    Lt = torch.zeros(N, 0, dtype=dd, device=dev)
    trs = None
    if j >= 2:
        a, C = tr51.candidates_at(pr, mr_, mk, j)
        Lt = torch.full((N, a.shape[1]), -math.inf, dtype=dd, device=dev)
        tn, tci = (a >= 0).nonzero(as_tuple=True)
        if len(tn):
            aa, CC = a[tn, tci], C[tn, tci]
            pa = pr[tn, aa]
            PB = G31.cluster_p4(pr[tn], CC[:, None])[:, 0] + pa
            ma = mr_[tn, aa]
            SB = torch.einsum('nm,nm->n', G31.bits_to_mask(CC, Mx).to(dd), mr_[tn]) + ma
            MB = mass_of(PB)
            xiB = (MB - SB).clamp_min(0)
            f = tr51.frame(R4[tn], M_[tn], pa, PB)
            top = torch.maximum(aa, G31.bits_to_mask(CC, Mx).to(torch.long).mul(torch.arange(Mx, device=dev)).amax(1))
            Fe = tr51.features(f, M_[tn], m_o[tn], ma, MB, xiB, (j - top).to(dd))
            h = mdl._tr_h(g[tn], sig, rows[tn], aa, CC, torch.full_like(tn, j), Fe)
            pok = tr51.prefix_ok(f)
            Lt[tn, tci] = torch.where(pok, mdl.ptr_tr(h)[:, 0].double() + off[tn, 3], torch.full_like(MB, -math.inf))
            trs = dict(n=tn, c=tci, a=aa, C=CC, f=f, h=h, ma=ma, MB=MB, xiB=xiB)
            if rec_ is not None:
                rec_['tr'] = (rows[tn], aa, CC, pok, Lt[tn, tci].clone())
    if rec_ is not None:
        rec_['plain'] = L0.clone()
        dbg.append(rec_)
    Lall = torch.cat((L0[:, None], Lp, Lc, Lt), 1)
    ch = torch.multinomial(torch.softmax(Lall, -1), 1, generator=gen)[:, 0]
    o_c, o_t = 1 + I, 1 + I + Lc.shape[1]
    kind = torch.where(ch == 0, 0, torch.where(ch < o_c, 1, torch.where(ch < o_t, 2, 3)))
    po = torch.full((N, 4), math.nan, dtype=dd, device=dev)
    rec = torch.full((N, 4), math.nan, dtype=dd, device=dev)
    ok = torch.zeros(N, dtype=torch.bool, device=dev)
    # ---------------------------------------------------------------- plain (the Test 59 / 61' draw)
    ip = (kind == 0).nonzero().flatten()
    if len(ip):
        po_, rec_p, ok_ = mdl._c59_draw_split(rows[ip], g[ip], sig, R4[ip], m_o[ip], lo[ip], A[ip], rk[ip], m_rest[ip], kmag[ip], W[ip], role[ip])
        po[ip] = po_; rec[ip] = rec_p; ok[ip] = ok_

    def emit(n, E, ps, v, Mn):
        nb = v / v.norm(dim=-1).clamp_min(G.TINY)[:, None]
        return G.emit(Lb[n], Bas[n], M_[n], m_o[n], Mn, E, ps, nb)
    # ---------------------------------------------------------------- partner / cluster draws
    for kd, cand in ((1, part), (2, clus)):
        sel = (kind == kd).nonzero().flatten()
        if not len(sel):
            continue
        col = ch[sel] - (1 if kd == 1 else o_c)
        lut = torch.full((N, I if kd == 1 else Lc.shape[1]), -1, dtype=torch.int64, device=dev)
        lut[cand['n'], cand['i'] if kd == 1 else cand['c']] = torch.arange(len(cand['n']), device=dev)
        e = lut[sel, col]
        n = sel
        Q, yE, psi, exh, okq = mdl._draw_pair(cand['h'][e], cand['Qlo'][e], cand['Qhi'][e], fE[n], gen)
        if kd == 1:
            i_ = cand['i'][e]
            dec = pdc.partner_decode(R4[n], M_[n], pr[n, i_], mr_[n, i_], m_o[n], lo[n], fE[n], Q + mr_[n, i_] + m_o[n], yE, psi)
        else:
            dec = G31.cluster_decode(R4[n], M_[n], cand['PC'][e], cand['MC'][e], cand['xiC'][e], m_o[n], lo[n], fE[n], Q, yE, psi)
        q = torch.einsum('nxy,ny->nx', Li[n], dec['pj'])
        v = torch.einsum('nyx,ny->nx', Bas[n], q[:, 1:])
        Mn = torch.where(fE[n], m_rest[n], (lo[n].square() + dec['above'].clamp_min(0)).sqrt())
        pj, rc_ = emit(n, dec['E'], dec['p'], v, Mn)
        po[n] = pj; rec[n] = rc_; ok[n] = dec['ok'] & okq
    # ---------------------------------------------------------------- TR draws
    sel = (kind == 3).nonzero().flatten()
    if len(sel):
        lut = torch.full((N, Lt.shape[1]), -1, dtype=torch.int64, device=dev)
        lut[trs['n'], trs['c']] = torch.arange(len(trs['n']), device=dev)
        e = lut[sel, ch[sel] - o_t]
        n = sel
        Mn, up, okx = _draw_Mprime_k(mdl, g[n], role[n], R4[n], m_o[n], lo[n], A[n], rk[n], m_rest[n], gen)
        Es, pss = brc.two_body(M_[n], m_o[n], up.clamp_min(0))
        f = {k_: v_[e] for k_, v_ in trs['f'].items()}
        ma, MB, xiB = trs['ma'][e], trs['MB'][e], trs['xiB'][e]
        mj = m_o[n]
        ilo, ihi = tr51.windows_in(f, Es, pss, mj, ma)
        h1 = trs['h'][e] + mdl.tr_e(mdl._tr_fE(Es, pss, ilo, ihi).to(mdl.dt))
        xi, _, _, ok1 = mdl.q_head.sample_xi(h1, ilo, ihi.clamp_max(G.QMAX), generator=gen)
        xi = xi.double()
        x, _ = tr51.x_of_xi_in(f, Es, pss, mj, ma, xi)
        olo, ohi = tr51.window_out(f, Es, pss, x, mj, MB, xiB)
        h2 = h1 + mdl.tr_o(qfeat(xi, ilo, ihi).to(mdl.dt))
        xo, _, _, ok2 = mdl.qout_head.sample_xi(h2, olo, ohi.clamp_max(G.QMAX), generator=gen)
        xo = xo.double()
        zb = mdl.tr_bit(h2)[:, 0].double()
        u = torch.rand(len(n), generator=gen, device=dev, dtype=dd)
        bit = (u < torch.sigmoid(zb)).long()
        q, dq = tr51.decode(f, Es, pss, mj, ma, MB, xiB, xi, xo, bit)
        v = torch.einsum('nyx,ny->nx', Bas[n], q[:, 1:])
        pj, rc_ = emit(n, Es, pss, v, Mn)
        po[n] = pj; rec[n] = rc_; ok[n] = okx & ok1 & ok2 & dq['ok'] & (pss > 0)
    # ---------------------------------------------------------------- the teacher-forced term needs the plain chart of S' (t_ok)
    nonp = (kind != 0).nonzero().flatten()
    if len(nonp):
        n = nonp
        gmv = GO.split_geometry(R4[n], torch.nan_to_num(po[n]), m_o[n], lo[n], A[n], rk[n], m_rest[n], kmag[n], W[n])
        okb = ok[n] & torch.isfinite(po[n]).all(1) & torch.isfinite(rec[n]).all(1) & (kap[n] > 0)
        ok[n] = okb & gmv['ok']
        gs_ = mdl.__dict__.setdefault('_k62_guard', [0, 0, 0])            # non-plain draws, ok before the chart check, rejected by it
        gs_[0] += int(len(n)); gs_[1] += int(okb.sum()); gs_[2] += int((okb & ~gmv['ok']).sum())
    if 'c62_kind' not in stats:
        stats['c62_kind'] = torch.full((B, Mx), -1, dtype=torch.int64, device=dev)
    stats['c62_kind'][rows, j] = kind
    return po, rec, ok
