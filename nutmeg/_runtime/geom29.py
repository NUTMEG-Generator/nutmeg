"""Test 29 (2026-10-27): PRE-T geometry in float64 -- teacher-forcing coordinates of every channel of a full CM
configuration, plus the shared per-split helpers used by the autoregressive sampler.

Cascade (BRC, test23/V12): packed order, split j takes R_j = sum_{l >= j} p_l to slot j + R_{j+1}; j <= n-2; the
dependent (slot n-1) is the final recoil. All quantities of split j are functions of the PREFIX (p_0 .. p_{j-1}) and
of the slot classes only, except the coordinates of the emission itself.

Common measure (the same for every channel of a split, so the per-split mixture is exact):
  free-E split (j <= n-3, or j = n-2 with a variable-mass dependent):  d^3 p_j / E_j  =  p dE dcos(th) dphi
  fixed-E split (j = n-2, fixed-mass dependent):                       (p*/(2 M_j)) dOmega
  tail (fixed dependent, n >= 3, slots a = n-3, b = n-2): (d^3p_a/E_a)(p_b*/(2M_b)) dOmega_b = 4 dPhi_3 (invariant);
  the swap and composite charts are written in the same 4 dPhi_3 (derivation in RESULTS.md).
Each channel c contributes log g_c = log f_c(q_c) - log rho_c(q_c), rho_c = d(measure)/d(q_c):
  plain free-E   q = (xi, c, phi):      rho = p * (M_{j+1}/M_j) / |dc/dcos th|
  plain fixed-E  q = (c, phi):          rho = (p*/(2 M_j)) / |dc/dcos th|
  partner free-E q = (m_ij, y_E, psi):  rho = m (E_hi - E_lo) / w                  (test28 DESIGN 2.2)
  partner fixed-E q = (m_ij, psi):      rho = m / (2 M_j w)
  swap(i)        q = (m_ib, y_E, psi | c', phi'):  rho = [m (E_hi - E_lo)/w]_b * (p'*/(2 M')) / |dc'/dcos th'|
  composite      q = (M_C, c_C, phi_C, c_D, phi_D):  rho = p*_C p*_D / (2 M_a) / (|dc_C/dcos| |dc_D/dcos|)
with c = log Y + 2u + Y sigmoid(2u) the v3 t-code (lambda = 1 GeV^2: Y = 4 E_k* p* / 1), cos th = -tanh(u).
"""
from __future__ import annotations

import math

import torch

import pdc29 as pdc
from pdc29 import brc, mass_of, recoils, rest_view, mercator_from_direction, direction_from_mercator
from c2f29 import eps_to_z

LAM = 1.0                                   # v3 polar code lambda (GeV^2)
LOG_Y_SCALE = math.log(brc.LAMBDA_T / LAM)  # v3: logY' = test23 log Y + LOG_Y_SCALE
QMAX = 10.0                                 # pair / composite excess grid (GeV)
S_GRID = 1e-3
U_Q = math.asinh(QMAX / S_GRID)
N_FREQ_Q = 11
TINY = 1e-300
N_G = 17 + 2 * N_FREQ_Q                     # pair geometry features


def logcosh(u):
    a = u.abs()
    return a + torch.log1p(torch.exp(-2 * a)) - math.log(2.0)


def tcode(u, Y):
    return torch.log(Y) + 2 * u + Y * torch.sigmoid(2 * u)


def log_dc_dcos(u, Y):
    """log |dc/dcos th| at fixed Y (c = t-code, cos th = -tanh u)."""
    return torch.log(2 + 2 * Y * torch.sigmoid(2 * u) * torch.sigmoid(-2 * u)) + 2 * logcosh(u)


def kdot(kmag, R):
    """k.R for the massless beam k = |k| (1, 0, 0, 1) of the CM chart frame."""
    return kmag * (R[..., 0] - R[..., 3])


def pstar2(M, m1, m2):
    return pdc.two_body_pstar(M, m1, m2)


def pair_excess(pa, pb, ma, mb):
    """Q = m_ab - m_a - m_b, cancellation-aware: 2 (pa.pb - ma mb) / (m_ab + ma + mb)."""
    K = pa[..., 0] * pb[..., 0] - (pa[..., 1:] * pb[..., 1:]).sum(-1)
    num = 2 * (K - ma * mb)
    mab = ((ma + mb).square() + num).clamp_min(0).sqrt()
    return (num / (mab + ma + mb).clamp_min(TINY)).clamp_min(0), mab


def q_feature(Q):
    """Grid coordinate asinh(Q / 1 MeV) / U in [0, 1] (Q = inf -> sentinel 1.5) and its Fourier features."""
    fin = torch.isfinite(Q)
    x = torch.where(fin, torch.asinh(Q.clamp_min(0).nan_to_num(0, 0, 0) / S_GRID) / U_Q, torch.full_like(Q, 1.5))
    f = math.pi * 2.0 ** torch.arange(N_FREQ_Q, device=Q.device, dtype=Q.dtype)
    a = x[..., None] * f
    return x, fin, torch.cat((torch.sin(a), torch.cos(a)), -1)


def pair_features(w, Ep, vz, Qlo, Qhi, Emax, mj, Mj, kap, fixedE, flag_swap, flag_comp, gap, Qmin, mi_pos, mj_pos):
    """[N, N_G] float64 features of a candidate channel (prefix-only quantities)."""
    x, fin, fo = q_feature(Qmin)
    one = torch.ones_like(w)
    free_room = torch.where(fixedE, torch.zeros_like(w), torch.log((Emax - mj).clamp_min(1e-9)) / 5)
    cols = [torch.log(w.clamp_min(1e-9)), torch.log(Ep.clamp_min(1e-9)), vz,
            torch.asinh(Qlo.clamp_min(0) / S_GRID) / U_Q, torch.asinh(Qhi.clamp_min(0).clamp_max(1e3) / S_GRID) / U_Q,
            torch.log((Qhi - Qlo).clamp_min(1e-9)) / 5, free_room, torch.log(Mj.clamp_min(1e-9)) / 5,
            torch.log(kap.clamp_min(1e-9)) / 5, fixedE.to(w), flag_swap * one, flag_comp * one, gap / 10, x,
            fin.to(w), mi_pos.to(w), mj_pos.to(w)]
    return torch.cat((torch.stack(cols, -1), fo), -1)


def comp_features(Ma, kapa, ma, mb):
    """Composite-channel features: prefix-only (the members are not yet emitted); partner-momentum slots neutral."""
    z = torch.zeros_like(Ma)
    Gf = pair_features(torch.ones_like(Ma), torch.ones_like(Ma), z, z, kapa, z, mb, Ma, kapa, torch.zeros_like(Ma, dtype=torch.bool),
                       0.0, 1.0, torch.ones_like(Ma), torch.full_like(Ma, math.inf), ma > 0, mb > 0)
    Gf[:, 0] = 0.0; Gf[:, 1] = 0.0; Gf[:, 2] = 0.0; Gf[:, 6] = 0.0
    return Gf


def ref_dir(L, Bas, Ptot):
    """Transverse direction of the total momentum seen from a system (rest frame L, BRC basis Bas): (phi, rho)."""
    Pr = torch.einsum('...xy,...y->...x', L, Ptot)
    v = torch.einsum('...yx,...y->...x', Bas, Pr[..., 1:])
    return torch.atan2(v[..., 1], v[..., 0]), v[..., :2].norm(dim=-1)


# ============================================================================================ teacher forcing
@torch.no_grad()
def tf_geometry(p, mask, fixed, lower, variable, reference, kmag, W=None):
    """All channel coordinates of a CM configuration p [B, M, 4] (chart order, float64). Returns a dict of tensors:
    per split [B, M], pairs as flat lists (index tensors pb, pj, pi), tail rows as flat lists."""
    dev = p.device
    p = p.double()
    B, M = mask.shape
    mask = mask.bool()
    n = mask.sum(1)
    r = torch.arange(B, device=dev)
    dep = (n - 1).clamp_min(0)
    st = pdc.setup(fixed.double(), lower.double(), variable.bool(), reference.double(), mask)
    m, lo, an, m_anchor = st['m'], st['lo'], st['an'], st['m_anchor']
    var_dep = st['variable'][r, dep] & (n > 1)
    jj = torch.arange(M, device=dev)
    act = jj[None] <= (n - 2)[:, None]
    last = jj[None] == (n - 2)[:, None]
    fixedE = last & ~var_dep[:, None]
    zpres = act & ~fixedE
    pm_ = p.masked_fill(~mask[..., None], 0)
    if W is None:
        Ptot = pm_.sum(1)
    else:
        Ptot = torch.zeros(B, 4, dtype=p.dtype, device=dev); Ptot[:, 0] = W.double()
    R = Ptot[:, None] - (torch.cumsum(pm_, 1) - pm_)          # R_j = P - sum_{l<j} p_l (prefix only)
    unit = torch.zeros_like(R); unit[..., 0] = 1
    Ru = torch.where(act[..., None], R, unit)
    Mj = torch.where(act, mass_of(Ru), torch.ones_like(R[..., 0]))
    Rf, Mf = Ru.reshape(-1, 4), Mj.reshape(-1)
    L = brc.inverse_boost_matrix(Rf, Mf).reshape(B, M, 4, 4)
    Bas = brc.frame(Rf, Mf).reshape(B, M, 3, 3)
    own = torch.einsum('bjxy,bjy->bjx', L, p)
    v = torch.einsum('bjyx,bjy->bjx', Bas, own[..., 1:])
    ps = v.norm(dim=-1)
    nrm = v / ps.clamp_min(TINY)[..., None]
    E = own[..., 0]
    kap = (Mj - m - lo)
    Mn_ = mass_of(R - p)
    span = (kap * (kap + 2 * lo)).clamp_min(0)
    up = 2 * Mj * ps.square() / (E + m).clamp_min(TINY)
    above = span - up
    Mnext = torch.where(zpres, (lo.square() + above.clamp_min(0)).sqrt(), Mn_)
    A = an
    xi = Mnext - A
    w = brc.mass_window(kap.clamp_min(0), lo, A)
    z, zok = brc.above_up_to_coord(above, up, w, zpres)
    u, phi = mercator_from_direction(torch.where(act[..., None], nrm, torch.tensor([0.0, 0, 1], dtype=p.dtype, device=dev)))
    Ek = kdot(kmag[:, None], Ru) / Mj
    Y = (4 * Ek * ps / LAM).clamp_min(TINY)
    c = tcode(u, Y)
    logrho_plain = torch.where(fixedE, torch.log(ps.clamp_min(TINY)) - torch.log(2 * Mj),
                               torch.log(ps.clamp_min(TINY)) + torch.log(Mnext.clamp_min(TINY)) - torch.log(Mj)) - log_dc_dcos(u, Y)
    refp, refr = ref_dir(L, Bas, Ptot[:, None].expand(B, M, 4))
    split_ok = act & (ps > 1e-12) & torch.isfinite(c) & torch.isfinite(logrho_plain) & (~zpres | (zok & (kap > 0)))
    out = dict(n=n, act=act, fixedE=fixedE, zpres=zpres, last=last, var_dep=var_dep, m=m, lo=lo, A=A, kap=kap,
               Mj=Mj, Mnext=Mnext, xi=xi, z=torch.where(zpres, z, torch.zeros_like(z)), u=torch.where(act, u, 0 * u),
               phi=torch.where(act, phi, 0 * phi), c=torch.where(act, c, 0 * c), logY=torch.log(Y), Ek=Ek, ps=ps,
               logrho_plain=torch.where(act, logrho_plain, 0 * u), ref_phi=refp, ref_rho=refr, split_ok=split_ok,
               xlo=lo - A, xhi=lo + kap.clamp_min(0) - A, cst=st)
    # frame features exactly as v3 (log kappa, log E_k*, log M) and the row's event validity
    out['frame'] = torch.stack((torch.log(kap.clamp_min(1e-9)), torch.log(Ek.clamp_min(1e-9)), torch.log(Mj.clamp_min(1e-9))), -1)
    out['row_ok'] = (split_ok | ~act).all(1) & (n >= 1)
    # ------------------------------------------------------------------ pairs (j, i), i < j <= n-2, every split
    pm = (jj[None, :, None] > jj[None, None, :]) & act[..., None] & mask[:, None, :]
    pb, pj, pi_ = pm.nonzero(as_tuple=True)
    QN = nearest_pair_Q(p, mask, m)
    out.update(pair_index(p, mask, pb, pj, pi_, R, Mj, L, Bas, m, lo, fixedE, kap, Ru, kmag, QN))
    # ------------------------------------------------------------------ tail rows (fixed dependent, n >= 3)
    out.update(tail_geometry(p, mask, n, dep, var_dep, m, lo, R, Mj, L, Bas, Ptot, kmag, QN))
    return out


def nearest_pair_Q(p, mask, m):
    """Qmin[b, i, j] = min over l < j, l != i of Q_il (pair excess), inf if none. [B, M, M] (i, j)."""
    B, M = mask.shape
    Q, _ = pair_excess(p[:, :, None], p[:, None, :], m[:, :, None], m[:, None, :])
    eye = torch.eye(M, dtype=torch.bool, device=p.device)[None]
    bad = eye | ~mask[:, :, None] | ~mask[:, None, :]
    Q = Q.masked_fill(bad, math.inf)
    cm = torch.cummin(Q, 2).values                       # cm[b, i, l] = min_{l' <= l} Q_il'
    return torch.cat((torch.full_like(cm[..., :1], math.inf), cm[..., :-1]), 2)   # [b, i, j]: l < j


def pair_index(p, mask, pb, pj, pi_, R, Mj, L, Bas, m, lo, fixedE, kap, Ru, kmag, QN):
    """Partner-channel coordinates for flat (row, split, partner) triples."""
    fE = fixedE[pb, pj]
    e = pdc.partner_encode(Ru[pb, pj], Mj[pb, pj], p[pb, pi_], p[pb, pj], m[pb, pi_], m[pb, pj], lo[pb, pj], fE)
    thr = m[pb, pi_] + m[pb, pj]
    Q = e['m'] - thr
    Qlo = (e['m_lo'] - thr).clamp_min(0)
    Qhi = (e['m_hi'] - thr).clamp_min(0)
    vi = torch.einsum('nyx,ny->nx', Bas[pb, pj], torch.einsum('nxy,ny->nx', L[pb, pj], p[pb, pi_])[:, 1:])
    w = e['w']
    vz = vi[:, 2] / w.clamp_min(TINY)
    tphi = torch.atan2(vi[:, 1], vi[:, 0])
    trho = vi[:, :2].norm(dim=-1)
    logrho = torch.where(fE, torch.log(e['m'].clamp_min(TINY)) - torch.log(2 * Mj[pb, pj]) - torch.log(w.clamp_min(TINY)),
                         torch.log(e['m'].clamp_min(TINY)) + torch.log((e['Ehi'] - e['Elo']).clamp_min(TINY)) - torch.log(w.clamp_min(TINY)))
    win_ok = (w > 1e-12) & (Qhi > Qlo) & (Qlo < QMAX)                       # prefix-only
    Qmin = QN[pb, pi_, pj]
    G = pair_features(w, e['Ep'], vz, Qlo, Qhi, e['Emax'], m[pb, pj], Mj[pb, pj], kap[pb, pj], fE, 0.0, 0.0,
                      (pj - pi_).to(w), Qmin, m[pb, pi_] > 0, m[pb, pj] > 0)
    data_ok = e['ok'] & torch.isfinite(logrho) & (Q >= Qlo - 1e-9) & (Q <= Qhi + 1e-9) & (fE | (e['Ehi'] > e['Elo']))
    return dict(pb=pb, pj=pj, pi=pi_, pQ=Q, pQlo=Qlo, pQhi=Qhi, pyE=e['yE'], ppsi=e['psi'], pfixed=fE,
                plogrho=logrho, pwin_ok=win_ok, pdata_ok=data_ok, pG=G, ptphi=tphi, ptrho=trho)


def tail_geometry(p, mask, n, dep, var_dep, m, lo, R, Mj, L, Bas, Ptot, kmag, QN):
    """Swap(i) and composite coordinates of the 3-body tail R_a -> a + b + dep (fixed dependent, n >= 3)."""
    dev = p.device
    tr = ((~var_dep) & (n >= 3)).nonzero().flatten()
    a, b, d = n[tr] - 3, n[tr] - 2, n[tr] - 1
    Ra, Ma = R[tr, a], Mj[tr, a]
    ma, mb, md = m[tr, a], m[tr, b], m[tr, d]
    pa, pbb = p[tr, a], p[tr, b]
    kapa = Ma - ma - mb - md
    out = dict(trow=tr, ta=a)
    # ---- composite C = a + b
    C = pa + pbb
    QC, MC = pair_excess(pa, pbb, ma, mb)
    MC = ma + mb + QC
    psC = pstar2(Ma, MC, md)
    EC, vC, _, _ = rest_view(Ra, Ma, C)
    nC = vC / vC.norm(dim=-1, keepdim=True).clamp_min(TINY)
    uC, phC = mercator_from_direction(nC)
    EkA = kdot(kmag[tr], Ra) / Ma
    YC = (4 * EkA * psC / LAM).clamp_min(TINY)
    psD = pstar2(MC, ma, mb)
    _, vD, LC, BC = rest_view(C, MC, pa)
    nD = vD / vD.norm(dim=-1, keepdim=True).clamp_min(TINY)
    uD, phD = mercator_from_direction(nD)
    EkC = kdot(kmag[tr], C) / MC
    YD = (4 * EkC * psD / LAM).clamp_min(TINY)
    rC = ref_dir(L[tr, a], Bas[tr, a], Ptot[tr])
    rD = ref_dir(LC, BC, Ptot[tr])
    logrho_c = torch.log(psC.clamp_min(TINY)) + torch.log(psD.clamp_min(TINY)) - torch.log(2 * Ma) - log_dc_dcos(uC, YC) - log_dc_dcos(uD, YD)
    GC = comp_features(Ma, kapa, ma, mb)
    out.update(cQ=QC, cQhi=kapa, cu=uC, cphi=phC, cc=tcode(uC, YC), clogY=torch.log(YC), cuD=uD, cphiD=phD,
               ccD=tcode(uD, YD), clogYD=torch.log(YD), crefC=rC, crefD=rD, clogrho=logrho_c, cG=GC,
               cwin=(kapa > 0) & (kapa < QMAX),
               cok=torch.isfinite(logrho_c) & (psC > 0) & (psD > 0) & (QC <= kapa + 1e-9))
    # ---- swap(i), i < a: b emitted first relative to i (floor m_a + m_d), then a from R' -> a + dep
    sm = (torch.arange(mask.shape[1], device=dev)[None] < a[:, None]) & mask[tr]
    st_, si = sm.nonzero(as_tuple=True)
    tt = tr[st_]
    lop = (ma + md)[st_]
    e = pdc.partner_encode(Ra[st_], Ma[st_], p[tt, si], pbb[st_], m[tt, si], mb[st_], lop, torch.zeros_like(lop, dtype=torch.bool))
    thr = m[tt, si] + mb[st_]
    Q = e['m'] - thr
    Qlo = (e['m_lo'] - thr).clamp_min(0); Qhi = (e['m_hi'] - thr).clamp_min(0)
    Rp = (Ra - pbb)[st_]
    Mp = mass_of(Rp)
    _, va, Lp, Bp = rest_view(Rp, Mp, pa[st_])
    psa = pstar2(Mp, ma[st_], md[st_])
    na = va / va.norm(dim=-1, keepdim=True).clamp_min(TINY)
    ua, pha = mercator_from_direction(na)
    Ekp = kdot(kmag[tt], Rp) / Mp
    Ya = (4 * Ekp * psa / LAM).clamp_min(TINY)
    rS = ref_dir(Lp, Bp, Ptot[tt])
    logrho_s = (torch.log(e['m'].clamp_min(TINY)) + torch.log((e['Ehi'] - e['Elo']).clamp_min(TINY)) - torch.log(e['w'].clamp_min(TINY))
                + torch.log(psa.clamp_min(TINY)) - torch.log(2 * Mp) - log_dc_dcos(ua, Ya))
    vi = torch.einsum('nyx,ny->nx', Bas[tt, a[st_]], torch.einsum('nxy,ny->nx', L[tt, a[st_]], p[tt, si])[:, 1:])
    Qmin = QN[tt, si, a[st_]]
    GS = pair_features(e['w'], e['Ep'], vi[:, 2] / e['w'].clamp_min(TINY), Qlo, Qhi, e['Emax'], mb[st_], Ma[st_], kapa[st_],
                       torch.zeros_like(Q, dtype=torch.bool), 1.0, 0.0, (b[st_] - si).to(Q), Qmin, m[tt, si] > 0, mb[st_] > 0)
    win_ok = (e['w'] > 1e-12) & (Qhi > Qlo) & (Qlo < QMAX)
    out.update(st=st_, si=si, sQ=Q, sQlo=Qlo, sQhi=Qhi, syE=e['yE'], spsi=e['psi'], su=ua, sphi=pha, sc=tcode(ua, Ya),
               slogY=torch.log(Ya), sref=rS, slogrho=logrho_s, sG=GS, swin_ok=win_ok,
               sdata_ok=e['ok'] & torch.isfinite(logrho_s) & (psa > 0) & (Q >= Qlo - 1e-9) & (Q <= Qhi + 1e-9) & (e['Ehi'] > e['Elo']))
    return out


# ============================================================================================ decoders (sampler)
def emit(Lb, Bj, Mu, mj, Mnext, E, ps, nb):
    """Emission p_j and recoil R_{j+1} (CM chart frame) from rest-frame (E, ps, unit nb in the BRC basis)."""
    Erec = ((Mu - mj) * (Mu + mj) + Mnext.square()) / (2 * Mu)
    nl = torch.einsum('bij,bj->bi', Bj, nb)
    pj = torch.einsum('bij,bj->bi', Lb, torch.cat((E[:, None], ps[:, None] * nl), -1))
    rec = torch.einsum('bij,bj->bi', Lb, torch.cat((Erec[:, None], -ps[:, None] * nl), -1))
    return pj, rec


def decode_two_body(R, M, m1, m2, u, phi):
    """R -> body1 + body2 with body1's direction (u, phi) in R's BRC basis. Returns (p1, p2, pstar)."""
    ps = pstar2(M, m1, m2)
    Lb, Bs = brc.boost_matrix(R, M), brc.frame(R, M)
    nl = torch.einsum('nij,nj->ni', Bs, direction_from_mercator(u, phi))
    E1 = ((M - m2) * (M + m2) + m1.square()) / (2 * M)
    p1 = torch.einsum('nij,nj->ni', Lb, torch.cat((E1[:, None], ps[:, None] * nl), -1))
    p2 = torch.einsum('nij,nj->ni', Lb, torch.cat(((M - E1)[:, None], -ps[:, None] * nl), -1))
    return p1, p2, ps


def swap_first(Ra, Ma, p_i, m_i, ma, mb, md, Q, yE, psi):
    """Swap channel, first emission: b relative to partner i from R_a (floor m_a + m_d). Returns dict with p_b, R', M'."""
    dec = pdc.partner_decode(Ra, Ma, p_i, m_i, mb, ma + md, torch.zeros_like(ma, dtype=torch.bool), Q + m_i + mb, yE, psi)
    L = brc.inverse_boost_matrix(Ra, Ma)
    q = torch.einsum('nxy,ny->nx', L, dec['pj'])
    Mp = ((ma + md).square() + dec['above'].clamp_min(0)).sqrt()
    Erec = ((Ma - mb) * (Ma + mb) + Mp.square()) / (2 * Ma)
    Rp = torch.einsum('nij,nj->ni', brc.boost_matrix(Ra, Ma), torch.cat((Erec[:, None], -q[:, 1:]), -1))
    return dict(pb=dec['pj'], Rp=Rp, Mp=Mp, ok=dec['ok'], m_lo=dec['m_lo'], m_hi=dec['m_hi'])


def swap_decode(Ra, Ma, p_i, m_i, ma, mb, md, Q, yE, psi, u, phi):
    f = swap_first(Ra, Ma, p_i, m_i, ma, mb, md, Q, yE, psi)
    pa, pd, ps = decode_two_body(f['Rp'], f['Mp'], ma, md, u, phi)
    return pa, f['pb'], pd, f['ok'] & (ps > 0) & torch.isfinite(pa).all(-1) & torch.isfinite(pd).all(-1)


def comp_decode(Ra, Ma, ma, mb, md, QC, uC, phC, uD, phD):
    MC = ma + mb + QC
    C, pd, psC = decode_two_body(Ra, Ma, MC, md, uC, phC)
    pa, pb, psD = decode_two_body(C, MC, ma, mb, uD, phD)
    ok = (psC > 0) & (psD > 0) & torch.isfinite(pa).all(-1) & torch.isfinite(pb).all(-1) & torch.isfinite(pd).all(-1)
    return pa, pb, pd, C, MC, ok
