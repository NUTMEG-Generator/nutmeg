"""Test 32 (2026-10-28): S1-T "tail switch" geometry, float64 (teacher forcing, decoders, energy-order repack helpers).

Order: slots 0..n-2 independent (emission order), dependent n-1. Split j emits slot j from R_j = P - sum_{l<j} p_l.
TAIL SWITCH at split s (1 <= s <= n-3, so the tail T = {s..n-2} has >= 2 members; every member fixed-mass):
  switch coordinates (prefix-only window):  xi_T = M_T - S_T in [0, kappa_s]   (S_T = sum of T's member masses,
      kappa_s = M_s - sum_{l>=s} m_min = the plain kinetic room of split s); for a VARIABLE dependent its mass
      xi_d = m_d - A_d in [m_dmin - A_d, m_dmin + kappa_s - xi_T - A_d]; then T's direction in R_s's BRC frame (t-code
      polar with Y_T = 4 E_k*(R_s) p*_s / Lambda and the BRC azimuth). R_s -> T + dep is an exact two-body split.
  T splits j = s..n-3 (inside T_j = sum_{l=j}^{n-2} p_l, rest frame and BRC basis of T_j, e_z = beam seen from T_j):
      free (j <= n-4): plain-T (X_{j+1} in [0, X_j], t-code polar, azimuth), partner i < j, cluster C (prefix rule);
      last (j = n-3, T_j -> a + b, fixed energies): plain-T angles of a, partner/cluster of a (fixed-E), and partner/
      cluster of b (fixed-E; a is the recoil) -- b is a real particle that can complete a line, unlike the dependent.
  X_j = M_Tj - S_j is the excess of T_j over its member masses (cancellation-free: X = 2 sum_{l<l'} k_ll' / (M + S),
  k = p.p' - m m' >= 0 written without cancellation).
Common measure (Byckling-Kajantie; derivation in PHASE0_32.md). The plain measure of splits s..n-2 is
  prod_{j=s}^{n-3} d^3p_j/E_j x [fixed dep: (p*/(2M)) dOmega | variable dep: d^3p_{n-2}/E_{n-2}]
  = sigma_s x prod_{j=s}^{n-4} d^3p_j/E_j x (p*_{ab}/(2 M_Ta)) dOmega_a,
  sigma_s = (p*_s M_T / M_s) dOmega_T dM_T  [x 2 m_d dm_d for a variable dependent],
so every T split uses EXACTLY the plain split's measure (d^3p/E is invariant; the last T split is the pret29 fixed-E form)
and the switch density converts with log rho_sw = log p*_s + log M_T - log M_s [+ log 2 m_d] - log|dc/dcos|.
Every quantity of a T split j is a function of (p_<j, p_dep): T_j = R_j - p_dep; the T-split densities are therefore
shared by every switch point s <= j (the O(n) forward recursion of pret32).
PDG masses never appear here.
"""
from __future__ import annotations

import math

import torch

import pdc29 as pdc
from pdc29 import brc, mass_of, mercator_from_direction
import geom29 as G
import geom31 as G31

TINY = 1e-300
MREL = 1e-9          # chart-infeasible floor: a system mass below MREL x (|E| + |p|) (massless pair at M -> 0) is counted


RES = 1e-12          # a subsystem whose |E| + |p| is below RES x the parent scale is below float resolution (rounding noise)


def collapsed(M, P, scale=0.0):
    """Chart-infeasible (sub)system, fail-closed and counted, never used: (i) its mass fell below MREL x (|E| + |p|) -- the
    boost to its rest frame overflows (a massless pair driven to M -> 0); or (ii) its whole 4-vector |E| + |p| fell below
    RES x scale (the switch system's mass M_s): it is then below the float resolution of the frame it was boosted from
    (only a massless subsystem at ~meV energies can get there; a subsystem with a massive member never triggers)."""
    a = P[..., 0].abs() + P[..., 1:].norm(dim=-1)
    return ~(M > MREL * a) | ~(a > RES * scale)
N_TX = 6             # T extras appended to pair / cluster features of T channels
N_TP = 9             # plain-T trunk features
N_SW = 8             # switch trunk features


# ============================================================================================ invariant helpers
def kdiff(pa, pb, ma, mb):
    """p_a.p_b - m_a m_b >= 0 without cancellation: (E_a m_b - E_b m_a)^2 / (E_a E_b - m_a m_b + |p_a||p_b|)
    + |p_a||p_b| |n_a - n_b|^2 / 2."""
    Ea, Eb = pa[..., 0], pb[..., 0]
    va, vb = pa[..., 1:], pb[..., 1:]
    ra, rb = va.norm(dim=-1), vb.norm(dim=-1)
    na = va / ra.clamp_min(TINY)[..., None]
    nb = vb / rb.clamp_min(TINY)[..., None]
    t1 = (Ea * mb - Eb * ma).square() / (Ea * Eb - ma * mb + ra * rb).clamp_min(TINY)
    return t1 + ra * rb * (na - nb).square().sum(-1) / 2


def suffix_systems(p, mask, m, n):
    """T_j = sum_{l=j}^{n-2} p_l, S_j = sum of its member masses, M_Tj and X_j = M_Tj - S_j (cancellation-free), [B, M]."""
    B, M = mask.shape
    jj = torch.arange(M, device=p.device)
    ind = mask & (jj[None] <= (n - 2)[:, None])
    pi = p.masked_fill(~ind[..., None], 0)
    T = pi.flip(1).cumsum(1).flip(1)
    mi = m.masked_fill(~ind, 0)
    S = mi.flip(1).cumsum(1).flip(1)
    K = kdiff(p[:, :, None], p[:, None, :], m[:, :, None], m[:, None, :])
    both = ind[:, :, None] & ind[:, None, :] & ~torch.eye(M, dtype=torch.bool, device=p.device)[None]
    K = torch.where(both, K, torch.zeros_like(K))
    Rs = K.flip(2).cumsum(2).flip(2)                                   # Rs[b, l, j] = sum_{l' >= j} K[l, l']
    num = (Rs * (jj[None, :, None] >= jj[None, None, :])).sum(1)       # sum_{l >= j} sum_{l' >= j} K
    MT = (S.square() + num).sqrt()
    X = num / (MT + S).clamp_min(TINY)
    return T, S, MT, X, ind


def system_excess(P, S):
    """Excess of a system 4-vector P over a member-mass sum S (for sampler bookkeeping when members are not stored)."""
    M = mass_of(P)
    return M - S, M


def pstar_room(M, m1, m2, room):
    """Two-body momentum of M -> m1 + m2 from room = M - m1 - m2 >= 0 (no cancellation)."""
    room = room.clamp_min(0)
    return (room * (room + 2 * m1 + 2 * m2) * (room + 2 * m2) * (room + 2 * m1)).clamp_min(0).sqrt() / (2 * M)


def rest_dir(R, M, q):
    """q in R's rest frame and BRC basis: (E, 3-vector, L, Bas)."""
    L = brc.inverse_boost_matrix(R, M)
    Bas = brc.frame(R, M)
    own = torch.einsum('...xy,...y->...x', L, q)
    v = torch.einsum('...yx,...y->...x', Bas, own[..., 1:])
    return own[..., 0], v, L, Bas


# ============================================================================================ features (TF = sampler)
def sw_features(kap, Ms, Ek, ell, var_dep, frac0, ST):
    """[N, N_SW] prefix-only switch-trunk features."""
    return torch.stack((torch.log(kap.clamp_min(1e-9)) / 5, torch.asinh(kap.clamp_min(0) / G.S_GRID) / G.U_Q,
                        torch.log(Ms.clamp_min(1e-9)) / 5, torch.log(Ek.clamp_min(1e-9)) / 5, ell.to(kap) / 10,
                        var_dep.to(kap), frac0.to(kap), torch.log(ST + 1e-3) / 5), -1)


def tp_features(X, MT, EkT, cnt, last, Mj, refw, refr):
    """[N, N_TP] plain-T trunk features of a T split (functions of the prefix and the realised dependent)."""
    return torch.stack((torch.log(X.clamp_min(1e-9)) / 5, torch.asinh(X.clamp_min(0) / G.S_GRID) / G.U_Q,
                        torch.log(MT.clamp_min(1e-9)) / 5, torch.log(EkT.clamp_min(1e-9)) / 5, cnt.to(X) / 10,
                        last.to(X), torch.log(Mj.clamp_min(1e-9)) / 5, refw.to(X), torch.log(refr + 1e-6) / 5), -1)


def tx_features(last, bside, cnt, X, MT, Mj):
    """[N, N_TX] T extras for partner / cluster channels inside T."""
    return torch.stack((last.to(X), bside.to(X), cnt.to(X) / 10, torch.asinh(X.clamp_min(0) / G.S_GRID) / G.U_Q,
                        torch.log(MT.clamp_min(1e-9)) / 5, torch.log(Mj.clamp_min(1e-9)) / 5), -1)


# ============================================================================================ teacher forcing
@torch.no_grad()
def tf_switch(p, mask, geo, W, kmag, rule=None, b_side=True):
    """S1-T teacher-forcing coordinates of every switch point and every T split of a CM configuration (chart order).
    geo = geom29.tf_geometry (+ geom31.tf_clusters). Returns a dict (keys 'sw_*', 'T_*', 'tp*', 'tk*')."""
    dev = p.device
    p = p.double()
    B, M = mask.shape
    mask = mask.bool()
    n = geo['n']
    r = torch.arange(B, device=dev)
    dep = (n - 1).clamp_min(0)
    st = geo['cst']
    m, lo, m_min, m_anchor, var = st['m'], st['lo'], st['m_min'], st['m_anchor'], st['variable']
    jj = torch.arange(M, device=dev)
    var_dep = geo['var_dep']
    indep_var = (var & mask & (jj[None] <= (n - 2)[:, None]))
    # T members fixed-mass from j on (never violated in these data; a guard)
    var_suffix = indep_var.flip(1).cumsum(1).flip(1) > 0
    Tact = (jj[None] >= 1) & (jj[None] <= (n - 3)[:, None]) & (n >= 4)[:, None] & ~var_suffix
    Tlast = Tact & (jj[None] == (n - 3)[:, None])
    T4, S, MT, X, ind = suffix_systems(p, mask, m, n)
    out = dict(T_act=Tact, T_last=Tlast, T_X=X, T_M=MT, T_S=S)
    Ptot = torch.zeros(B, 4, dtype=p.dtype, device=dev); Ptot[:, 0] = W.double()
    pm = p.masked_fill(~mask[..., None], 0)
    R = Ptot[:, None] - (torch.cumsum(pm, 1) - pm)
    pdep = p[r, dep]
    m_d = torch.where(var_dep, mass_of(pdep), m[r, dep])
    # ------------------------------------------------------------------ switch at s
    kap = geo['kap']
    Ms = geo['Mj']
    # prefix-only (the sampler's rule). No upper cap: for kappa_s > 10 GeV the xi_T head's window is clipped to its grid
    # [0, 10] GeV, a proper density on a sub-support (the mixture stays exact)
    sw_win = Tact & (kap > 1e-9 * (1 + kap.abs()))
    bs, ss = sw_win.nonzero(as_tuple=True)
    Ts, MTs, XTs = T4[bs, ss], MT[bs, ss], X[bs, ss]
    E_, v_, _, _ = rest_dir(R[bs, ss], Ms[bs, ss], Ts)
    psT = v_.norm(dim=-1)
    uT, phT = mercator_from_direction(v_ / psT.clamp_min(TINY)[:, None])
    Y = (4 * geo['Ek'][bs, ss] * psT / G.LAM).clamp_min(TINY)
    vd = var_dep[bs]
    md = m_d[bs]
    Ad = m_anchor[bs, dep[bs]]
    mdmin = m_min[bs, dep[bs]]
    kk = kap[bs, ss]
    xd = md - Ad
    xd_lo = mdmin - Ad
    xd_hi = mdmin + (kk - XTs) - Ad
    logrho = (torch.log(psT.clamp_min(TINY)) + torch.log(MTs.clamp_min(TINY)) - torch.log(Ms[bs, ss])
              + torch.where(vd, math.log(2.0) + torch.log(md.clamp_min(TINY)), torch.zeros_like(md)) - G.log_dc_dcos(uT, Y))
    ell = (n[bs] - 1 - ss)
    zero_cnt = ((m[bs] <= 0) & ind[bs] & (jj[None] >= ss[:, None])).sum(1)
    frac0 = zero_cnt.to(p.dtype) / ell.clamp_min(1).to(p.dtype)
    data = (sw_win[bs, ss] & (XTs >= -1e-12) & (XTs <= kk + 1e-9 * (1 + kk)) & (psT > 0) & torch.isfinite(logrho)
            & ~collapsed(MTs, Ts, Ms[bs, ss]) & (~vd | ((xd >= xd_lo - 1e-9 * (1 + md)) & (xd <= xd_hi + 1e-9 * (1 + md)))))
    out.update(sw_win=sw_win, sw_b=bs, sw_s=ss, sw_xi=XTs, sw_kap=kk, sw_xd=xd, sw_xdlo=xd_lo, sw_xdhi=xd_hi, sw_vd=vd,
               sw_u=uT, sw_phi=phT, sw_c=G.tcode(uT, Y), sw_logY=torch.log(Y), sw_logrho=logrho, sw_data=data,
               sw_F=sw_features(kk, Ms[bs, ss], geo['Ek'][bs, ss], ell, vd, frac0, S[bs, ss]),
               sw_drel=torch.where(vd, ((md - mdmin) / (kk - XTs).clamp_min(1e-12)).clamp(0, 1), torch.zeros_like(md)))
    # ------------------------------------------------------------------ plain-T split j (T_act)
    tb, tj = Tact.nonzero(as_tuple=True)
    TJ, MJ, XJ = T4[tb, tj], MT[tb, tj], X[tb, tj]
    last = Tlast[tb, tj]
    E_, v_, LT, BT = rest_dir(TJ, MJ, p[tb, tj])
    ps = v_.norm(dim=-1)
    u, ph = mercator_from_direction(v_ / ps.clamp_min(TINY)[:, None])
    EkT = G.kdot(kmag[tb], TJ) / MJ
    Yj = (4 * EkT * ps / G.LAM).clamp_min(TINY)
    Xn = X[tb, (tj + 1).clamp_max(M - 1)]
    Mn = MT[tb, (tj + 1).clamp_max(M - 1)]
    logrho_t = torch.where(last, torch.log(ps.clamp_min(TINY)) - torch.log(2 * MJ),
                           torch.log(ps.clamp_min(TINY)) + torch.log(Mn.clamp_min(TINY)) - torch.log(MJ)) - G.log_dc_dcos(u, Yj)
    refp, refr = G.ref_dir(LT, BT, Ptot[tb])
    cnt = n[tb] - 1 - tj
    tdata = (ps > 0) & torch.isfinite(logrho_t) & ~collapsed(MJ, TJ, Ms[tb, tj]) & torch.isfinite(u) & \
        (last | ((Xn >= -1e-12) & (Xn <= XJ + 1e-9 * (1 + XJ)) & ~collapsed(Mn, T4[tb, (tj + 1).clamp_max(M - 1)], Ms[tb, tj])))
    out.update(T_b=tb, T_j=tj, T_xi=torch.where(last, torch.zeros_like(Xn), Xn), T_xhi=XJ, T_lastf=last, T_u=u, T_phi=ph,
               T_c=G.tcode(u, Yj), T_logY=torch.log(Yj), T_logrho=logrho_t, T_refp=refp, T_refr=refr, T_data=tdata,
               T_F=tp_features(XJ, MJ, EkT, cnt, last, Ms[tb, tj], ref_w(refr), refr), T_win=XJ > 0)
    # index of each (b, j) T split in the flat list
    tpos = torch.full((B, M), -1, dtype=torch.long, device=dev)
    tpos[tb, tj] = torch.arange(len(tb), device=dev)
    out['T_pos'] = tpos
    # ------------------------------------------------------------------ T partners (a-side every T split, b-side at the last)
    QN = nearest_Q(p, mask, m)
    pmA = (jj[None, :, None] > jj[None, None, :]) & Tact[..., None] & mask[:, None, :]
    ab, aj, ai = pmA.nonzero(as_tuple=True)
    pmB = Tlast[..., None] & (jj[None, None, :] < jj[None, :, None]) & mask[:, None, :]
    bb, bj, bi = pmB.nonzero(as_tuple=True)
    pb_ = torch.cat((ab, bb)); pj_ = torch.cat((aj, bj)); pi_ = torch.cat((ai, bi))
    side = torch.cat((torch.zeros_like(ab, dtype=torch.bool), torch.ones_like(bb, dtype=torch.bool)))
    out.update(_partner_block(p, m, pb_, pj_, pi_, side, T4, MT, X, S, Tlast, Ms, n, QN, prefix='tp'))
    out['tp_A'] = ~side
    # ------------------------------------------------------------------ T clusters (prefix rule nodes of split j)
    if rule:
        nodes = G31.rule_nodes(p, m, mask, rule)
        selA = Tact[..., None] & (jj[None, :, None] >= 2) & (nodes != 0)
        kb, kj, kc = selA.nonzero(as_tuple=True)
        selB = Tlast[..., None] & (jj[None, :, None] >= 2) & (nodes != 0)
        kb2, kj2, kc2 = selB.nonzero(as_tuple=True)
        cb_ = torch.cat((kb, kb2)); cj_ = torch.cat((kj, kj2)); cc_ = torch.cat((kc, kc2))
        cside = torch.cat((torch.zeros_like(kb, dtype=torch.bool), torch.ones_like(kb2, dtype=torch.bool)))
        out.update(_cluster_block(p, m, cb_, cj_, cc_, cside, nodes, T4, MT, X, S, Tlast, Ms, n, M))
        out['tkK'] = nodes.shape[2]
    return out


def ref_w(rho):
    return torch.tanh(rho / 0.05)


def nearest_Q(p, mask, m):
    return G.nearest_pair_Q(p, mask, m)


def _emit_index(pj_, side, n):
    """Emitted slot of a T channel: the split's own slot (a-side) or the last independent n-2 (b-side)."""
    return torch.where(side, n - 2, pj_)


def _partner_block(p, m, pb_, pj_, pi_, side, T4, MT, X, S, Tlast, Ms, n, QN, prefix='tp'):
    dev = p.device
    M = p.shape[1]
    e_ = _emit_index(pj_, side, n[pb_])
    last = Tlast[pb_, pj_]
    TJ, MJ = T4[pb_, pj_], MT[pb_, pj_]
    lo_ = torch.where(side, m[pb_, pj_], S[pb_, (pj_ + 1).clamp_max(M - 1)])     # b-side: the recoil is a = slot j
    fE = last | side
    e = pdc.partner_encode(TJ, MJ, p[pb_, pi_], p[pb_, e_], m[pb_, pi_], m[pb_, e_], lo_, fE)
    thr = m[pb_, pi_] + m[pb_, e_]
    Q = e['m'] - thr
    Qlo = (e['m_lo'] - thr).clamp_min(0); Qhi = (e['m_hi'] - thr).clamp_min(0)
    _, vi, _, _ = rest_dir(TJ, MJ, p[pb_, pi_])
    w = e['w']
    logrho = torch.where(fE, torch.log(e['m'].clamp_min(TINY)) - torch.log(2 * MJ) - torch.log(w.clamp_min(TINY)),
                         torch.log(e['m'].clamp_min(TINY)) + torch.log((e['Ehi'] - e['Elo']).clamp_min(TINY)) - torch.log(w.clamp_min(TINY)))
    win_ok = (w > 1e-12) & (Qhi > Qlo) & (Qlo < G.QMAX)
    Qmin = QN[pb_, pi_, pj_]
    Gf = G.pair_features(w, e['Ep'], vi[:, 2] / w.clamp_min(TINY), Qlo, Qhi, e['Emax'], m[pb_, e_], MJ, X[pb_, pj_], fE,
                         side.to(w), 0.0, (e_ - pi_).to(w), Qmin, m[pb_, pi_] > 0, m[pb_, e_] > 0)
    Gf = torch.cat((Gf, tx_features(last, side, n[pb_] - 1 - pj_, X[pb_, pj_], MJ, Ms[pb_, pj_])), -1)
    data_ok = e['ok'] & torch.isfinite(logrho) & (Q >= Qlo - 1e-9) & (Q <= Qhi + 1e-9) & (fE | (e['Ehi'] > e['Elo']))
    return {f'{prefix}b': pb_, f'{prefix}j': pj_, f'{prefix}i': pi_, f'{prefix}side': side, f'{prefix}Q': Q, f'{prefix}Qlo': Qlo,
            f'{prefix}Qhi': Qhi, f'{prefix}yE': e['yE'], f'{prefix}psi': e['psi'], f'{prefix}fixed': fE, f'{prefix}logrho': logrho,
            f'{prefix}win_ok': win_ok, f'{prefix}data_ok': data_ok, f'{prefix}G': Gf,
            f'{prefix}tphi': torch.atan2(vi[:, 1], vi[:, 0]), f'{prefix}trho': vi[:, :2].norm(dim=-1)}


def _cluster_block(p, m, cb_, cj_, cc_, cside, nodes, T4, MT, X, S, Tlast, Ms, n, M):
    bits = nodes[cb_, cj_, cc_]
    e_ = _emit_index(cj_, cside, n[cb_])
    last = Tlast[cb_, cj_]
    TJ, MJ = T4[cb_, cj_], MT[cb_, cj_]
    lo_ = torch.where(cside, m[cb_, cj_], S[cb_, (cj_ + 1).clamp_max(M - 1)])
    fE = last | cside
    PC, MC, xiC = (x[:, 0] for x in G31.cluster_state(p[cb_], m[cb_], bits[:, None]))
    e = G31.cluster_encode(TJ, MJ, PC, MC, xiC, p[cb_, e_], m[cb_, e_], lo_, fE)
    _, vi, _, _ = rest_dir(TJ, MJ, PC)
    w = e['w']
    logrho = torch.where(fE, torch.log(e['m'].clamp_min(TINY)) - torch.log(2 * MJ) - torch.log(w.clamp_min(TINY)),
                         torch.log(e['m'].clamp_min(TINY)) + torch.log((e['Ehi'] - e['Elo']).clamp_min(TINY)) - torch.log(w.clamp_min(TINY)))
    size = G31.popcount(bits, M)
    top = torch.where(G31.bits_to_mask(bits, M), torch.arange(M, device=p.device)[None],
                      torch.full((len(bits), M), -1, device=p.device)).amax(1)
    Gf = G31.cluster_features(w, e['Ep'], vi[:, 2] / w.clamp_min(TINY), e['xi_lo'], e['xi_hi'], e['Emax'], m[cb_, e_], MJ,
                              X[cb_, cj_], fE, (e_ - top).to(w), size, xiC, MC)
    Gf = torch.cat((Gf, tx_features(last, cside, n[cb_] - 1 - cj_, X[cb_, cj_], MJ, Ms[cb_, cj_])), -1)
    win_ok = G31.window_valid(w, e['xi_lo'], e['xi_hi'])
    data_ok = e['ok'] & torch.isfinite(logrho) & (e['xi'] >= e['xi_lo'] - 1e-9) & (e['xi'] <= e['xi_hi'] + 1e-9) & \
        (fE | (e['Ehi'] > e['Elo']))
    return dict(tkb=cb_, tkj=cj_, tkc=cc_, tkside=cside, tkbits=bits, tkQ=e['xi'], tkQlo=e['xi_lo'], tkQhi=e['xi_hi'],
                tkyE=e['yE'], tkpsi=e['psi'], tkfixed=fE, tklogrho=logrho, tkwin_ok=win_ok, tkdata_ok=data_ok, tkG=Gf)


# ============================================================================================ decoders (sampler)
def switch_decode(Rs, Ms, ST, xiT, mdmin, md, var_dep, kap, u, phi, dm=None):
    """R_s -> T + dep from (xi_T, m_d, u_T, phi_T): returns P_T, p_dep (CM chart frame), M_T, p*_s and ok (fail-closed:
    no kinetic room, nonfinite, or a T mass below MREL x its energy -- counted by the caller, never clamped).
    dm = m_d - m_dmin supplied cancellation-free by the caller (the sampler: x_d - x_d,lo, both anchor-relative); else it
    is formed from the absolute masses (fine for data, ~1e-14 GeV rounding for a ~37 GeV remnant)."""
    MTv = ST + xiT
    mdv = torch.where(var_dep, md, mdmin)
    dmv = torch.where(var_dep, (mdv - mdmin) if dm is None else dm, torch.zeros_like(mdv))
    room = (kap - xiT) - dmv                                # M_s - M_T - m_d without cancellation
    ps = pstar_room(Ms, MTv, mdv, room)
    PT, pdep, _ = _two_body_ps(Rs, Ms, MTv, mdv, u, phi, ps)
    ok = (room > 0) & (ps > 0) & torch.isfinite(PT).all(-1) & torch.isfinite(pdep).all(-1) & ~collapsed(MTv, PT, Ms)
    return PT, pdep, MTv, ps, ok


def _two_body_ps(R, M, m1, m2, u, phi, ps):
    """G.decode_two_body with a supplied (cancellation-free) p*."""
    from pdc29 import direction_from_mercator
    Lb, Bs = brc.boost_matrix(R, M), brc.frame(R, M)
    nl = torch.einsum('nij,nj->ni', Bs, direction_from_mercator(u, phi))
    E1 = ((M - m2) * (M + m2) + m1.square()) / (2 * M)
    E2 = ((M - m1) * (M + m1) + m2.square()) / (2 * M)
    p1 = torch.einsum('nij,nj->ni', Lb, torch.cat((E1[:, None], ps[:, None] * nl), -1))
    p2 = torch.einsum('nij,nj->ni', Lb, torch.cat((E2[:, None], -ps[:, None] * nl), -1))
    return p1, p2, ps


def emit_T(TJ, MJ, mj, Mnext, E, ps, nb):
    """Emission p_j and the remaining T_{j+1} (CM chart frame) from T_j's rest frame (E, ps, unit nb in T_j's BRC basis)."""
    Lb, Bj = brc.boost_matrix(TJ, MJ), brc.frame(TJ, MJ)
    return G.emit(Lb, Bj, MJ, mj, Mnext, E, ps, nb)


# ============================================================================================ energy-order repack
SLOT_KEYS = ('classes', 'modes', 'fixed_mass', 'variable', 'slot_mask', 'fixed_mass64', 'mass_lower', 'reference', 'p',
             'p_true', 'p_v12_s11', 'p_v12_s22', 'sampler_fixed', 'sampler_variable')


@torch.no_grad()
def energy_perm(p, mask):
    """perm [B, M]: energy-order slot k holds momentum-order slot perm[b, k]. Independents 0..n-2 in descending CM energy
    (stable: ties keep the momentum order), the dependent stays last, padding stays in place."""
    B, M = mask.shape
    n = mask.sum(1)
    jj = torch.arange(M, device=p.device)
    ind = mask & (jj[None] <= (n - 2)[:, None])
    key = torch.where(ind, -p[..., 0].double(), torch.full((B, M), math.inf, dtype=torch.float64, device=p.device))
    perm = torch.sort(key, dim=1, stable=True).indices          # independents by descending E; dependent + padding after,
    return perm


def apply_perm(tab, perm, keys=SLOT_KEYS):
    """Permute every per-slot field of a table by perm (gather along dim 1); returns a new dict (other fields shared)."""
    out = dict(tab)
    for k in keys:
        if k in tab and torch.is_tensor(tab[k]) and tab[k].dim() >= 2 and tab[k].shape[:2] == perm.shape:
            v = tab[k]
            idx = perm.view(*perm.shape, *([1] * (v.dim() - 2))).expand(*perm.shape, *v.shape[2:])
            out[k] = torch.gather(v, 1, idx.to(v.device))
    return out


# ============================================================================================ whole switch path (checks)
def decode_switch_path(Rs, Ms, mT, mdmin, md, var_dep, kap, xiT, uT, phT, xi, u, ph, dm=None, why=False):
    """Plain-T switch path of N items with the same tail size l (checks; differentiable). Rs [N, 4], Ms, kap, xiT, uT, phT,
    mdmin, md [N]; mT [N, l] member masses (emission order); xi [N, l-2] internal recoil excesses X_{j+1}; u, ph [N, l-1]
    (Mercator polar / azimuth of members 0..l-2 in their T_j frames). Returns members [N, l, 4], p_dep [N, 4], ok [N]."""
    from pdc29 import direction_from_mercator
    N, l = mT.shape
    ST = mT.sum(1)
    PT, pdep, MTv, psS, ok = switch_decode(Rs, Ms, ST, xiT, mdmin, md, var_dep, kap, uT, phT, dm=dm)
    code = torch.zeros(N, dtype=torch.long, device=Rs.device)          # first failing condition (checks)
    code = torch.where((code == 0) & ~ok & collapsed(MTv, PT, Ms) & (ST == 0), torch.full_like(code, 4), code)
    code = torch.where((code == 0) & ~ok & ~(psS > 0), torch.full_like(code, 2), code)
    code = torch.where((code == 0) & ~ok, torch.full_like(code, 1), code)
    T, MJ, X = PT, MTv, xiT
    out = []
    for k in range(l - 1):
        mj = mT[:, k]
        nb = direction_from_mercator(u[:, k], ph[:, k])
        if k < l - 2:
            S1 = mT[:, k + 1:].sum(1)
            Mn = S1 + xi[:, k]
            up = (X - xi[:, k]) * (MJ - mj + Mn)
            E, ps = brc.two_body(MJ, mj, up)
            pj, Tn = emit_T(T, MJ, mj, Mn, E, ps, nb)
            okk = (xi[:, k] >= 0) & (xi[:, k] <= X) & (ps > 0) & ~collapsed(Mn, Tn, Ms)
            coll = collapsed(Mn, Tn, Ms) & (S1 == 0)
            under = ~(ps > 0) & (X <= 1e-30 * kap)                 # p* underflow after a chain of edge excesses (measure zero)
            code = torch.where((code == 0) & ~okk, torch.where(coll, 7, torch.where(under, 10, torch.where(~(ps > 0), 6, 5))), code)
            ok = ok & okk
            out.append(pj)
            T, MJ, X = Tn, Mn, xi[:, k]
        else:
            mb = mT[:, k + 1]
            ps = pstar_room(MJ, mj, mb, X)
            E = ((MJ - mb) * (MJ + mb) + mj.square()) / (2 * MJ)
            pa, pb = emit_T(T, MJ, mj, mb, E, ps, nb)
            coll = ((mj == 0) & (mb == 0) & (~(ps > 0) | collapsed(MJ, T, Ms)))     # massless last pair driven to M -> 0
            code = torch.where((code == 0) & coll, torch.full_like(code, 7), code)
            code = torch.where((code == 0) & ~(ps > 0) & (X <= 1e-30 * kap), torch.full_like(code, 10), code)
            code = torch.where((code == 0) & ~(ps > 0), torch.full_like(code, 8), code)
            ok = ok & (ps > 0) & ~collapsed(MJ, T, Ms)
            out += [pa, pb]
    P = torch.stack(out, 1)
    fin = torch.isfinite(P).all((1, 2)) & torch.isfinite(pdep).all(-1)
    code = torch.where((code == 0) & ~fin, torch.full_like(code, 9), code)
    ok = ok & fin
    return (P, pdep, ok, code) if why else (P, pdep, ok)


def path_coords(geo, b, s):
    """Teacher-forcing switch-path coordinates (plain-T channels) of items (b, s) with the same tail size: dict of tensors
    in decode_switch_path's layout (u_T is recovered from the stored Mercator polar)."""
    n = geo['n'][b]
    l = int(n[0]) - 1 - int(s[0])
    swpos = torch.full(geo['sw_win'].shape, -1, dtype=torch.long, device=b.device)
    swpos[geo['sw_b'], geo['sw_s']] = torch.arange(len(geo['sw_b']), device=b.device)
    k = swpos[b, s]
    js = s[:, None] + torch.arange(l - 1, device=b.device)[None]
    tp = geo['T_pos'][b[:, None], js]
    return dict(xiT=geo['sw_xi'][k], xd=geo['sw_xd'][k], uT=geo['sw_u'][k], phT=geo['sw_phi'][k], kap=geo['sw_kap'][k],
                xi=geo['T_xi'][tp[:, :l - 2]] if l > 2 else torch.zeros(len(b), 0, dtype=torch.float64, device=b.device),
                u=geo['T_u'][tp], ph=geo['T_phi'][tp], l=l, k=k, tp=tp)
