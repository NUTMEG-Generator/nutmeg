"""Test 31 (2026-10-27): cluster-partner emission (CPE) geometry, float64.

A CLUSTER is a set C of >= 2 earlier slots (prefix only). Emitting slot j "as partner of C" is Test 28's partner-relative
emission (pdc29.partner_*) with the partner four-momentum P_C = sum_{l in C} p_l and partner mass M_C = |P_C| (both
prefix-determined), so windows, energy window and Jacobian carry over unchanged:
    K = P_C . p_j,  m_{Cj}^2 = (M_C + m_j)^2 + 2 (K - M_C m_j)
    |d(E, cos th, phi) / d(m_{Cj}, y_E, psi)| = m_{Cj} (E_hi - E_lo) / (w p)      (w = |P_C| seen from R_j)
Head variable (location-free C2F head, as PRE-T's Q): the excess over ALL constituent masses
    xi = m(C u j) - sum_{l in C u j} m_l = Q_{Cj} + xi_C,   Q_{Cj} = m_{Cj} - M_C - m_j,   xi_C = M_C - sum_{l in C} m_l
so a line sits at a fixed xi whatever the emission order; d xi = d m_{Cj}. For a singleton partner xi_C = 0 and
xi = Q (PRE-T exactly).

Cluster bookkeeping is a deterministic function of the realised prefix (never of the latent channel), so the per-split
log-sum-exp stays exact. Rules (all generic invariants; no species, no line locations):
  'dendro'  : agglomerative dendrogram of the prefix {0..j-1} by the merge excess d(A, B) = m(A u B) - m(A) - m(B);
              its j - 1 internal nodes (minus nothing) are the cluster candidates at split j
  'dendroX' : same, distance = total excess of the merged cluster m(A u B) - sum of its leaf masses
  'online'  : incremental: when slot l is emitted it joins its nearest earlier candidate (singleton or cluster, merge
              excess), creating cluster N(l) u {l}; candidates at split j are the clusters created at emissions 1..j-1
Candidate count per split: j singletons + at most j - 1 clusters.
"""
from __future__ import annotations

import math

import torch

import pdc29 as pdc
from pdc29 import mass_of

TINY = 1e-300


def bits_to_mask(bits, M):
    """int64 bitmasks [...] -> bool [..., M]."""
    sh = torch.arange(M, device=bits.device, dtype=torch.int64)
    return ((bits[..., None] >> sh) & 1).bool()


def popcount(bits, M=62):
    return bits_to_mask(bits, M).sum(-1)


def cluster_p4(p, bits):
    """p [B, M, 4], bits [B, K] -> P_C [B, K, 4] = sum of member momenta."""
    msk = bits_to_mask(bits, p.shape[1]).to(p.dtype)
    return torch.einsum('bkm,bmx->bkx', msk, p)


def merge_distance(PA, MA, SA, PB, MB, SB, kind):
    m = mass_of(PA + PB)
    return m - MA - MB if kind == 'merge' else m - SA - SB


@torch.no_grad()
def dendro_nodes(p, mslot, valid, kind='merge'):
    """Agglomerative dendrogram of the items p [B, J, 4] (valid [B, J]) -> internal-node bitmasks [B, J-1] in merge order
    (0 where fewer merges exist). Deterministic; ties broken by the lowest flat index."""
    B, J, _ = p.shape
    dev = p.device
    nodes = torch.zeros(B, max(J - 1, 0), dtype=torch.int64, device=dev)
    if J < 2:
        return nodes
    bits = torch.where(valid, torch.ones(B, J, dtype=torch.int64, device=dev) << torch.arange(J, device=dev), 0)
    P = p.masked_fill(~valid[..., None], 0).clone()
    Mm = torch.where(valid, mass_of(P), torch.zeros_like(P[..., 0]))
    S = torch.where(valid, mslot, torch.zeros_like(mslot)).clone()
    act = valid.clone()
    upper = torch.triu(torch.ones(J, J, dtype=torch.bool, device=dev), 1)
    r = torch.arange(B, device=dev)
    for t in range(J - 1):
        d = merge_distance(P[:, :, None], Mm[:, :, None], S[:, :, None], P[:, None, :], Mm[:, None, :], S[:, None, :], kind)
        ok = act[:, :, None] & act[:, None, :] & upper[None]
        d = torch.where(ok, d, torch.full_like(d, math.inf))
        flat = d.reshape(B, -1)
        best = flat.argmin(1)
        has = torch.isfinite(flat[r, best])
        if not bool(has.any()):
            break
        a, b = best // J, best % J
        Pn = P[r, a] + P[r, b]
        P[r, a] = torch.where(has[:, None], Pn, P[r, a])
        Mm[r, a] = torch.where(has, mass_of(Pn), Mm[r, a])
        S[r, a] = torch.where(has, S[r, a] + S[r, b], S[r, a])
        bits[r, a] = torch.where(has, bits[r, a] | bits[r, b], bits[r, a])
        act[r, b] = act[r, b] & ~has
        nodes[:, t] = torch.where(has, bits[r, a], torch.zeros_like(bits[r, a]))
    return nodes


@torch.no_grad()
def online_nodes(p, mslot, valid, kind='merge'):
    """Incremental clusters: node[:, l] = bitmask of N(l) u {l} for emission l >= 1 (0 for l = 0 or invalid), N(l) = the
    earlier candidate (singleton or earlier node) with the smallest distance to l."""
    B, J, _ = p.shape
    dev = p.device
    nodes = torch.zeros(B, J, dtype=torch.int64, device=dev)
    for l in range(1, J):
        # candidates: singletons 0..l-1 and nodes 1..l-1
        cb = torch.cat((torch.ones(B, l, dtype=torch.int64, device=dev) << torch.arange(l, device=dev), nodes[:, 1:l]), 1)
        cv = torch.cat((valid[:, :l], nodes[:, 1:l] != 0), 1)
        PC = cluster_p4(p, cb)
        MC = mass_of(PC)
        SC = torch.einsum('bkm,bm->bk', bits_to_mask(cb, J).to(p.dtype), mslot)
        d = merge_distance(PC, MC, SC, p[:, l:l + 1], mslot[:, l:l + 1], mslot[:, l:l + 1], kind)
        d = torch.where(cv, d, torch.full_like(d, math.inf))
        k = d.argmin(1)
        ok = valid[:, l] & torch.isfinite(d.min(1).values)
        nb = cb[torch.arange(B, device=dev), k] | (torch.ones(B, dtype=torch.int64, device=dev) << l)
        nodes[:, l] = torch.where(ok, nb, torch.zeros_like(nb))
    return nodes


@torch.no_grad()
def online_nodes_k(p, mslot, valid, kind='excess', K=2):
    """Incremental clusters with K links per emission: nodes [B, J, K] = N_t(l) u {l} for the K nearest earlier candidates
    (singletons and every earlier node) of emission l >= 1."""
    B, J, _ = p.shape
    dev = p.device
    nodes = torch.zeros(B, J, K, dtype=torch.int64, device=dev)
    for l in range(1, J):
        cb = torch.cat((torch.ones(B, l, dtype=torch.int64, device=dev) << torch.arange(l, device=dev), nodes[:, 1:l].reshape(B, -1)), 1)
        cv = torch.cat((valid[:, :l], nodes[:, 1:l].reshape(B, -1) != 0), 1)
        PC = cluster_p4(p, cb)
        SC = torch.einsum('bkm,bm->bk', bits_to_mask(cb, J).to(p.dtype), mslot)
        d = merge_distance(PC, mass_of(PC), SC, p[:, l:l + 1], mslot[:, l:l + 1], mslot[:, l:l + 1], kind)
        d = torch.where(cv, d, torch.full_like(d, math.inf))
        kk = min(K, d.shape[1])
        dv, ki = d.topk(kk, 1, largest=False)
        nb = cb.gather(1, ki) | (torch.ones(B, 1, dtype=torch.int64, device=dev) << l)
        nodes[:, l, :kk] = torch.where(torch.isfinite(dv) & valid[:, l:l + 1], nb, torch.zeros_like(nb))
    return nodes


@torch.no_grad()
def nn_pairs(p, mslot, valid, kind='excess', K=1):
    """Each prefix item i with its K nearest other prefix items (pair excess); deduplicated pair bitmasks [B, K*J]."""
    B, J, _ = p.shape
    dev = p.device
    d = merge_distance(p[:, :, None], mass_of(p)[:, :, None], mslot[:, :, None], p[:, None, :], mass_of(p)[:, None, :],
                       mslot[:, None, :], kind)
    ok = valid[:, :, None] & valid[:, None, :] & ~torch.eye(J, dtype=torch.bool, device=dev)[None]
    d = torch.where(ok, d, torch.full_like(d, math.inf))
    kk = min(K, max(J - 1, 1))
    dv, nn = d.topk(kk, 2, largest=False)                       # [B, J, kk]
    one = torch.ones(B, J, kk, dtype=torch.int64, device=dev)
    bits = torch.where(torch.isfinite(dv), (one << torch.arange(J, device=dev)[None, :, None]) | (one << nn), torch.zeros_like(one))
    return dedupe(bits.reshape(B, -1))


def dedupe(bits):
    """Zero repeated bitmasks within each row (keeps the first occurrence after sorting)."""
    s, _ = bits.sort(1)
    rep = torch.zeros_like(s, dtype=torch.bool)
    rep[:, 1:] = s[:, 1:] == s[:, :-1]
    return torch.where(rep, torch.zeros_like(s), s)


def candidates_at(p, mslot, valid, j, rule):
    """Cluster candidates (bitmasks [B, K], 0 = empty) available at split j, from the prefix slots 0..j-1 only.
    rule: one of dendro, dendroX, online, onlineX, online2X, nnX, or a '+'-joined union (deduplicated)."""
    if j < 2:
        return torch.zeros(p.shape[0], 0, dtype=torch.int64, device=p.device)
    if '+' in rule:
        return dedupe(torch.cat([candidates_at(p, mslot, valid, j, r) for r in rule.split('+')], 1))
    if rule == 'online2X':
        return online_nodes_k(p[:, :j], mslot[:, :j], valid[:, :j], 'excess', 2)[:, 1:j].reshape(p.shape[0], -1)
    if rule in ('nnX', 'nn2X', 'nn3X'):
        return nn_pairs(p[:, :j], mslot[:, :j], valid[:, :j], 'excess', {'nnX': 1, 'nn2X': 2, 'nn3X': 3}[rule])
    if rule in ('dendro', 'dendroX'):
        return dendro_nodes(p[:, :j], mslot[:, :j], valid[:, :j], 'merge' if rule == 'dendro' else 'excess')
    if rule in ('online', 'onlineX'):
        return online_nodes(p[:, :j], mslot[:, :j], valid[:, :j], 'merge' if rule == 'online' else 'excess')[:, 1:j]
    raise ValueError(rule)


def cluster_state(p, mslot, bits):
    """P_C, M_C and xi_C = M_C - sum of member masses for cluster bitmasks [B, K]."""
    PC = cluster_p4(p, bits)
    MC = mass_of(PC)
    SC = torch.einsum('bkm,bm->bk', bits_to_mask(bits, p.shape[1]).to(p.dtype), mslot)
    return PC, MC, (MC - SC).clamp_min(0)


def cluster_window(Rj, Mj, PC, MC, xiC, mj, lo_next, fixedE):
    """Exact xi window [xi_lo, xi_hi] of emitting slot j as partner of a cluster (flat rows)."""
    g = pdc.partner_geometry(Rj, Mj, PC, MC, mj, lo_next, fixedE)
    thr = MC + mj
    return dict(xi_lo=(g['m_lo'] - thr).clamp_min(0) + xiC, xi_hi=(g['m_hi'] - thr).clamp_min(0) + xiC, g=g)


def cluster_encode(Rj, Mj, PC, MC, xiC, pj, mj, lo_next, fixedE):
    e = pdc.partner_encode(Rj, Mj, PC, pj, MC, mj, lo_next, fixedE)
    K = e['K']
    num = 2 * (K - MC * mj)
    Q = (num / (e['m'] + MC + mj).clamp_min(TINY)).clamp_min(0)       # cancellation-aware m - M_C - m_j
    thr = MC + mj
    e.update(Q=Q, xi=Q + xiC, xi_lo=(e['m_lo'] - thr).clamp_min(0) + xiC, xi_hi=(e['m_hi'] - thr).clamp_min(0) + xiC)
    return e


def cluster_decode(Rj, Mj, PC, MC, xiC, mj, lo_next, fixedE, xi, yE, psi):
    """pdc.partner_decode with P_C, M_C; 'ok' re-evaluated with a SCALE-AWARE tolerance on 1 -/+ cos(alpha): pdc's absolute
    1e-9 is exceeded by float noise of K - f(E) (~1e-16 K) / (w p) when the emission is nearly at rest in R_j (p -> 0); such
    draws are consistent to float precision (closure is exact by construction), so they are accepted, not failed."""
    d = pdc.partner_decode(Rj, Mj, PC, MC, mj, lo_next, fixedE, (xi - xiC) + MC + mj, yE, psi)
    g = pdc.partner_geometry(Rj, Mj, PC, MC, mj, lo_next, fixedE)
    E, p, K = d['E'], d['p'], d['K']
    wp = (g['w'] * p).clamp_min(TINY)
    om = (K - pdc.f_lo(E, g['Ep'], g['w'], MC, mj)) / wp
    op = (pdc.g_hi(E, g['Ep'], g['w'], MC, mj) - K) / wp
    tol = 1e-9 + 1e-12 * (K.abs() + g['Ep'] * E + g['w'] * p) / wp
    m = (xi - xiC) + MC + mj
    inside = (m >= g['m_lo'] - 1e-12 * (1 + m)) & (m <= g['m_hi'] + 1e-12 * (1 + m)) & (d['Ehi'] >= d['Elo'] - 1e-12 * (1 + E)) & \
        (om >= -tol) & (op >= -tol)
    d['ok'] = inside & (g['w'] > 1e-12) & (p > 0) & torch.isfinite(d['pj']).all(-1)
    return d


# ============================================================================================ model-facing helpers
N_CL = 3                                     # extra cluster features appended to geom29.pair_features
MIN_REL_WIDTH = 1e-9                         # prefix-only channel validity: windows narrower than this (relative) are degenerate


def window_valid(w, xlo, xhi):
    """Prefix-only validity of a cluster channel: a partner momentum, a non-degenerate xi window (relative width > 1e-9; a
    window of zero kinetic room is measure zero and decodes to p = 0) and a lower edge on the head grid."""
    import geom29 as G
    return (w > 1e-12) & (xhi - xlo > MIN_REL_WIDTH * (1 + xhi.abs())) & (xlo < G.QMAX)


def cluster_features(w, Ep, vz, xlo, xhi, Emax, mj, Mj, kap, fixedE, gap, size, xiC, MC):
    """[N, N_G + N_CL] prefix-only features of a cluster channel (geom29 pair features with the window in xi units, no
    nearest-pair feature (sentinel), plus log|C|, the cluster's own excess on the head grid, log M_C)."""
    import geom29 as G
    Gf = G.pair_features(w, Ep, vz, xlo, xhi, Emax, mj, Mj, kap, fixedE, 0.0, 0.0, gap, torch.full_like(w, math.inf),
                         MC > 0, mj > 0)
    ex = torch.stack((torch.log(size.to(w)) / 2, torch.asinh(xiC.clamp_min(0) / G.S_GRID) / G.U_Q,
                      torch.log(MC.clamp_min(1e-9)) / 5), -1)
    return torch.cat((Gf, ex), -1)


def rule_nodes(p, mslot, valid, rule):
    """Per-split candidate bitmasks [B, M, K] (zeros = none): candidates at split j from the prefix 0..j-1 only; column
    order identical to candidates_at (the sampler's order), K = the widest split."""
    B, M, _ = p.shape
    if rule in ('online', 'onlineX'):
        out = torch.zeros(B, M, max(M - 1, 1), dtype=torch.int64, device=p.device)
        nodes = online_nodes(p, mslot, valid, 'merge' if rule == 'online' else 'excess')
        for j in range(2, M):
            out[:, j, :j - 1] = nodes[:, 1:j]
        return out
    per = {j: candidates_at(p, mslot, valid, j, rule) for j in range(2, M)}
    K = max([v.shape[1] for v in per.values()] + [1])
    out = torch.zeros(B, M, K, dtype=torch.int64, device=p.device)
    for j, v in per.items():
        out[:, j, :v.shape[1]] = v
    return out


@torch.no_grad()
def tf_clusters(p, mask, geo, W, rule):
    """Teacher-forcing coordinates of every cluster channel (flat lists, keys prefixed 'k'). geo = geom29.tf_geometry."""
    import geom29 as G
    p = p.double()
    B, M = mask.shape
    mask = mask.bool()
    st = geo['cst']
    m = st['m']
    act = geo['act'] & (torch.arange(M, device=p.device)[None] >= 2)
    nodes = rule_nodes(p, m, mask, rule)                                    # [B, M, K]
    sel = act[..., None] & (nodes != 0)
    kb, kj, kc = sel.nonzero(as_tuple=True)
    bits = nodes[kb, kj, kc]
    pm = p.masked_fill(~mask[..., None], 0)
    Ptot = torch.zeros(B, 4, dtype=p.dtype, device=p.device); Ptot[:, 0] = W.double()
    R = Ptot[:, None] - (torch.cumsum(pm, 1) - pm)
    Rj, Mj = R[kb, kj], geo['Mj'][kb, kj]
    PC, MC, xiC = cluster_state(p[kb], m[kb], bits[:, None])
    PC, MC, xiC = PC[:, 0], MC[:, 0], xiC[:, 0]
    fE = geo['fixedE'][kb, kj]
    e = cluster_encode(Rj, Mj, PC, MC, xiC, p[kb, kj], m[kb, kj], geo['lo'][kb, kj], fE)
    L = pdc.brc.inverse_boost_matrix(Rj, Mj); Bas = pdc.brc.frame(Rj, Mj)
    vi = torch.einsum('nyx,ny->nx', Bas, torch.einsum('nxy,ny->nx', L, PC)[:, 1:])
    w = e['w']
    logrho = torch.where(fE, torch.log(e['m'].clamp_min(TINY)) - torch.log(2 * Mj) - torch.log(w.clamp_min(TINY)),
                         torch.log(e['m'].clamp_min(TINY)) + torch.log((e['Ehi'] - e['Elo']).clamp_min(TINY)) - torch.log(w.clamp_min(TINY)))
    size = popcount(bits, M)
    top = torch.where(bits_to_mask(bits, M), torch.arange(M, device=p.device)[None], torch.full((len(bits), M), -1, device=p.device)).amax(1)
    Gf = cluster_features(w, e['Ep'], vi[:, 2] / w.clamp_min(TINY), e['xi_lo'], e['xi_hi'], e['Emax'], m[kb, kj], Mj,
                          geo['kap'][kb, kj], fE, (kj - top).to(w), size, xiC, MC)
    win_ok = window_valid(w, e['xi_lo'], e['xi_hi'])
    data_ok = e['ok'] & torch.isfinite(logrho) & (e['xi'] >= e['xi_lo'] - 1e-9) & (e['xi'] <= e['xi_hi'] + 1e-9) & (fE | (e['Ehi'] > e['Elo']))
    return dict(kb=kb, kj=kj, kc=kc, kbits=bits, kQ=e['xi'], kQlo=e['xi_lo'], kQhi=e['xi_hi'], kyE=e['yE'], kpsi=e['psi'],
                kfixed=fE, klogrho=logrho, kwin_ok=win_ok, kdata_ok=data_ok, kG=Gf, kK=nodes.shape[2], kxiC=xiC)
