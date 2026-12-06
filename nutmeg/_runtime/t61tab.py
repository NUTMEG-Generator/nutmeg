"""Test 61 Stage 0: from true / mixed histograms to the scorer tables and the blind bump list. No PDG masses here.

Per class (species-token combination):
  t_f[k]   true groups per fine bin k (exact counts);  m_c[j]  mixed groups per coarse bin j (event mixing, normalised to
           the true total);  s(Q) = log p_true / p_mixed.
  Broad part:  B_c = local-linear Gaussian smooth of the true coarse histogram (sigma = SIG_C coarse bins, i.e. 5 MeV below
           0.1 GeV and 5 % of Q above; bins with a narrow excess are masked iteratively); s_B = log(B_c / smooth(m_c)).
  Narrow part: on the fine grid, B_f = B_c interpolated / CW. For box scales w in SCALES (fine bins), the likelihood-ratio
           significance Z_w(k) of the box sum of t_f over B_f. Bumps: local maxima with Z >= Z_SEED and excess >= N_MIN,
           non-maximum suppression across scales; region = [k - w, k + w] at the best scale w.
           Bump width sigma_w = RMS of the positive excess over the region, with the bin width / sqrt(12) in quadrature.
  Purity in a bump region: P(k) = 1 - (S_B + ALPHA) / (S_t + ALPHA) at the bump's own scale (box sums centred at k;
           ALPHA = pseudo-count shrinkage), 0 outside bump regions; s_N = -log(1 - P) (the narrow log-ratio s - s_B).
"""
from __future__ import annotations

import math

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

import t61core as K

SIG_C = 10.0
ITERS = 4
SCALES = (1, 3, 9, 27, 81, 243, 729)   # R1: one more scale so the largest box covers ~2 % of Q again
Z_SEED = 7.0
N_MIN = 15.0
ALPHA = 3.0
P_LIST = 0.2


def sig_profile(n=None):
    """Continuum smoothing scale per coarse bin (coarse-bin units): 5 % of Q, at least 1 bin (0.5 MeV)."""
    n = K.KC if n is None else n
    j = np.arange(n)
    q = K.fcenter(j * K.CW + K.CW // 2)
    return np.where(j < K.K1 // K.CW, np.clip(0.05 * q / (K.CW * K.H0), 1.0, SIG_C), SIG_C)


def ll_smooth(y, w, sig):
    """Local-linear Gaussian smoother of y with weights w (index space); sig scalar or per-bin array."""
    n = len(y)
    sig = np.broadcast_to(np.asarray(sig, np.float64), (n,))
    L = int(4 * sig.max())
    u = np.arange(-L, L + 1, dtype=np.float64)
    Kk = np.exp(-0.5 * (u[None, :] / sig[:, None]) ** 2)
    yp = np.pad(y * w, L); wp = np.pad(w, L)
    Y = sliding_window_view(yp, 2 * L + 1)[:n]
    Wv = sliding_window_view(wp, 2 * L + 1)[:n]
    S0 = (Wv * Kk).sum(1); S1 = (Wv * Kk * u).sum(1); S2 = (Wv * Kk * u * u).sum(1)
    T0 = (Y * Kk).sum(1); T1 = (Y * Kk * u).sum(1)
    den = S0 * S2 - S1 * S1
    ok = den > 1e-9 * np.maximum(S0, 1e-300) ** 2
    est = np.where(ok, (S2 * T0 - S1 * T1) / np.where(ok, den, 1), T0 / np.maximum(S0, 1e-300))
    return np.maximum(est, 0.0)


def continuum(tc, valid):
    sig = sig_profile(len(tc))
    w = valid.astype(np.float64)
    B = ll_smooth(tc, w, sig)
    for _ in range(ITERS):
        w = ((tc <= B + 4 * np.sqrt(B) + 3) & valid).astype(np.float64)
        B = ll_smooth(tc, w, sig)
    return B * valid


def zlr(n, b):
    b = np.maximum(b, 1e-9)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = 2 * (n * np.log(np.where(n > 0, n / b, 1.0)) - (n - b))
    return np.where(n > b, np.sqrt(np.maximum(t, 0)), 0.0)


def boxsum(x, w):
    c = np.concatenate(([0.0], np.cumsum(x, dtype=np.float64)))
    h = w // 2
    n = len(x)
    i = np.arange(n)
    lo = np.clip(i - h, 0, n); hi = np.clip(i + h + 1, 0, n)
    return c[hi] - c[lo]


def analyse(tf, mc, qmax):
    """One class. tf [KF] counts, mc [KC] mixed weights; qmax: scanned excess range (groups above it were not counted). Returns dict(bumps, B_c, sB, ptab_sparse, ntrue, nmix)."""
    tf = tf.astype(np.float64)
    nt = tf.sum()
    tc = np.add.reduceat(np.pad(tf, (0, K.KC * K.CW - K.KF)), np.arange(0, K.KC * K.CW, K.CW))
    nm = mc.sum()
    mcn = mc * (nt / nm) if nm > 0 else mc * 0
    jmax = K.fbin_np(qmax) // K.CW                       # last coarse bin fully inside the scanned range
    valid = np.arange(K.KC) < jmax
    B_c = continuum(tc, valid)
    M_c = ll_smooth(mcn, valid.astype(np.float64), sig_profile()) * valid
    kedge = int((jmax - 2 * SIG_C) * K.CW)               # bumps must end 2 continuum scales below the range edge
    with np.errstate(divide='ignore', invalid='ignore'):
        sB = np.where((B_c > 0.5) & (M_c > 0.5), np.log(B_c / np.maximum(M_c, 1e-300)), 0.0)
    xc = np.arange(K.KC) * K.CW + (K.CW - 1) / 2.0
    Bf = np.interp(np.arange(K.KF), xc, B_c) / K.CW
    seeds = []
    for w in SCALES:
        St = boxsum(tf, w); Sb = boxsum(Bf, w)
        Z = zlr(St, Sb)
        ex = St - Sb
        ok = (Z >= Z_SEED) & (ex >= N_MIN)
        if not ok.any():
            continue
        # local maxima of Z within +-w
        Zm = np.where(ok, Z, 0.0)
        Lw = max(w, 1)
        from scipy.ndimage import maximum_filter1d
        mx = maximum_filter1d(Zm, 2 * Lw + 1, mode='constant')
        idx = np.nonzero(ok & (Zm >= mx))[0]
        for k in idx:
            seeds.append((float(Z[k]), int(k), int(w)))
    seeds.sort(key=lambda s: -s[0])
    acc = []
    for z, k, w in seeds:
        lo, hi = max(k - w, 0), min(k + w, K.KF - 1)
        if hi >= kedge:
            continue
        if any(not (hi < a or lo > b) for _, _, _, a, b in acc):
            continue
        acc.append((z, k, w, lo, hi))
    bumps = []
    psp = []
    for z, k, w, lo, hi in sorted(acc, key=lambda a: a[1]):
        sl = slice(lo, hi + 1)
        kk = np.arange(lo, hi + 1)
        q = K.fcenter(kk)
        e = tf[sl] - Bf[sl]
        ep = np.clip(e, 0, None)
        if ep.sum() <= 0:
            continue
        mu = float((ep * q).sum() / ep.sum())
        hw = K.fwidth(kk)
        sig = float(math.sqrt((ep * (q - mu) ** 2).sum() / ep.sum() + float((ep * hw ** 2).sum() / ep.sum()) / 12.0))
        St = boxsum(tf, w)[sl]; Sb = boxsum(Bf, w)[sl]
        P = np.clip(1.0 - (Sb + ALPHA) / (St + ALPHA), 0.0, 0.999999)
        Zr = float(zlr(np.array([tf[sl].sum()]), np.array([Bf[sl].sum()]))[0])
        bumps.append(dict(k=int(k), lo=int(lo), hi=int(hi), scale=int(w), Z=float(z), Z_region=Zr, Q=mu, sigma=sig,
                          N_sig=float(e.sum()), N_true=float(tf[sl].sum()), N_cont=float(Bf[sl].sum()),
                          P_peak=float(P.max()), Q_lo=float(K.fedge(lo)), Q_hi=float(K.fedge(hi + 1)),
                          sB_peak=float(sB[min(k // K.CW, K.KC - 1)])))
        psp.append(P.astype(np.float32))
        wlo, whi = max(lo - 400, 0), min(hi + 400, K.KF - 1)
        bumps[-1]['fine'] = dict(k0=int(wlo), t=tf[wlo:whi + 1].astype(np.float32).tolist(), B=Bf[wlo:whi + 1].astype(np.float32).tolist())
    return dict(bumps=bumps, P=psp, B_c=B_c, M_c=M_c, sB=sB, tc=tc, ntrue=float(nt), nmix=float(nm))


def tables(results, tok_kind_in, token_of=None, wcut=None, pmin_list=P_LIST):
    """Pack per-class results into the numba lookup arrays.
    results: list of (arity, key, analyse-dict). Rows are made for classes with >= 1 listed bump (P_peak >= pmin_list).
    token_of: dict (arity, key, bump index) -> composite token (optional).
    Returns dict of arrays: row2, row3, bump_of [nrow, KF] int16, ptab [nrow, KF] float32, b_sig, b_tok, b_qlo, b_qhi,
    b_row, b_info (list), sB [nrow, KC]."""
    row2 = np.full(K.T * K.T, -1, np.int32); row3 = np.full(K.T ** 3, -1, np.int32)
    rows = [(a, key, res) for a, key, res in results if any(b['P_peak'] >= pmin_list for b in res['bumps'])]
    nrow = len(rows)
    bump_of = np.full((max(nrow, 1), K.KF), -1, np.int16)
    ptab = np.zeros((max(nrow, 1), K.KF), np.float32)
    sB = np.zeros((max(nrow, 1), K.KC), np.float32)
    b_sig, b_tok, b_qlo, b_qhi, b_row, info = [], [], [], [], [], []
    for r, (a, key, res) in enumerate(rows):
        (row2 if a == 2 else row3)[key] = r
        sB[r] = res['sB']
        for i, (b, P) in enumerate(zip(res['bumps'], res['P'])):
            if b['P_peak'] < pmin_list:
                continue
            bid = len(b_sig)
            bump_of[r, b['lo']:b['hi'] + 1] = bid
            ptab[r, b['lo']:b['hi'] + 1] = P
            b_sig.append(b['sigma']); b_qlo.append(b['Q_lo']); b_qhi.append(b['Q_hi']); b_row.append(r)
            b_tok.append(-1 if token_of is None else token_of.get((a, key, i), -1))
            info.append(dict(arity=a, key=int(key), index=i, **b))
    return dict(row2=row2, row3=row3, bump_of=bump_of, ptab=ptab, sB=sB, b_sig=np.array(b_sig, np.float64),
                b_tok=np.array(b_tok, np.int64), b_qlo=np.array(b_qlo), b_qhi=np.array(b_qhi), b_row=np.array(b_row, np.int64),
                info=info, nrow=nrow, tok_kind=np.asarray(tok_kind_in, np.int64))


def activate(tab, wmax, require_token=False):
    """Per-cell activation: bumps with sigma <= wmax are on. Returns (b_on, row_qhi, seedmax)."""
    b_on = tab['b_sig'] <= wmax
    if require_token:
        b_on &= tab['b_tok'] >= 0
    nrow = max(tab['nrow'], 1)
    row_qhi = np.full(nrow, -1.0)
    for b in np.nonzero(b_on)[0]:
        r = tab['b_row'][b]
        row_qhi[r] = max(row_qhi[r], tab['b_qhi'][b])
    seedmax = np.full(K.T * K.T, -1.0)
    keys3 = np.nonzero(tab['row3'] >= 0)[0]
    for key in keys3:
        q = row_qhi[tab['row3'][key]]
        if q < 0:
            continue
        t1, t2, t3 = key // (K.T * K.T), (key // K.T) % K.T, key % K.T
        for x, y in ((t1, t2), (t1, t3), (t2, t3)):
            kk = x * K.T + y
            seedmax[kk] = max(seedmax[kk], q)
    return b_on, row_qhi, seedmax


def key_name(arity, key, tokname):
    if arity == 2:
        ts = (key // K.T, key % K.T)
    else:
        ts = (key // (K.T * K.T), (key // K.T) % K.T, key % K.T)
    return ' '.join(tokname(t) for t in ts)
