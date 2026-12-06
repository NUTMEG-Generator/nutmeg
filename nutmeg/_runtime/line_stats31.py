"""Test 31 narrow-line statistics: Test 27's 2-body lines (unchanged, imported from the local copy line_stats27.py) plus
multi-body lines, all defined with PDG masses in EVALUATION WINDOWS ONLY (nothing here is a model input).

Objects of an event (final-state, non-ion slots; any frame -- every mass below is a Lorentz invariant):
  fs particles (code = pdg); and composites built from photons:
    PI0GG (code 1111): a gamma-gamma pair with m in Test 27's pi0 peak [133.5, 136.5) MeV
    ETAGG (code 2211): a gamma-gamma pair with m in Test 27's eta peak [546, 549) MeV
    ETA3  (code 2213): a level-2 eta candidate = a 3-object combination of an eta pattern (pi+ pi- X, X X X, pi+ pi- gamma)
                       with m in the eta peak (used only by eta' / phi patterns)
  X = pi0 candidate = fs pi0 (111) or PI0GG; Y = eta candidate = ETAGG or ETA3.
Combinations use disjoint slot sets. A combination's 'n_comp' = number of composite objects it uses (0 = all final-state
particles; >= 1 = NESTED: the line needs the inner composite mass sharp too).

Lines (MULTI): pattern of object codes, peak window and two sidebands (GeV). Region semantics as Test 27:
  peak, side (= side_lo + side_hi), side_lo, side_hi, gap_lo, gap_hi.
Metrics/statistics: identical to Test 27 (line_stats27.line_metrics / paired_metrics / leak_verdict) applied to the
per-row counts returned here.

API
  multi_counts(p4, slot_mask, pdg, lines=MULTI)       -> {line: int64 [B, len(REGIONS31)]} (GATE_LINES: model evaluations)
  multi_records(p4, slot_mask, pdg, lines)          -> numpy structured records of every combination inside a line's
                                                       side envelope: row, line id, mass, region, n_comp, member bitmask
  all_counts(p4, slot_mask, pdg)                    -> Test 27 2-body counts + multi counts (one dict)
"""
from __future__ import annotations

import itertools
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# PDG masses (GeV), evaluation only
M_PI0, M_ETA, M_OMEGA, M_ETAP, M_PHI, M_KS = 0.1349768, 0.547862, 0.78266, 0.95778, 1.019461, 0.497611
M_LAM, M_XIM, M_XI0, M_SIGP, M_SIG0 = 1.115683, 1.32171, 1.31486, 1.18937, 1.192642
PI0_WIN = (0.1335, 0.1365)
ETA_WIN = (0.546, 0.549)
PI0GG, ETAGG, ETA3 = 1111, 2211, 2213
COMPOSITE = (PI0GG, ETAGG, ETA3)
X = ('X',)      # wildcard: fs pi0 or PI0GG
Y = ('Y',)      # wildcard: ETAGG or ETA3
WILD = {'X': (111, PI0GG), 'Y': (ETAGG, ETA3)}

ETA_R = dict(peak=ETA_WIN, sides=((0.500, 0.540), (0.555, 0.600)))
OMEGA_R = dict(peak=(0.770, 0.796), sides=((0.700, 0.760), (0.810, 0.870)))      # test24 summarize24.CON omega_3pi
ETAP_R = dict(peak=(0.9563, 0.9593), sides=((0.910, 0.950), (0.965, 1.005)))
PHI_R = dict(peak=(1.0095, 1.0295), sides=((0.960, 1.000), (1.040, 1.080)))
KS_R = dict(peak=(0.4961, 0.4991), sides=((0.450, 0.490), (0.505, 0.545)))
LAM_R = dict(peak=(1.1142, 1.1172), sides=((1.085, 1.110), (1.121, 1.146)))
XIM_R = dict(peak=(1.3202, 1.3232), sides=((1.280, 1.315), (1.328, 1.363)))
XI0_R = dict(peak=(1.3134, 1.3164), sides=((1.275, 1.308), (1.322, 1.355)))
SIGP_R = dict(peak=(1.1879, 1.1909), sides=((1.150, 1.183), (1.195, 1.230)))
PI0_R = dict(peak=PI0_WIN, sides=((0.115, 0.130), (0.140, 0.155)))                # Test 27 pi0 windows

# name: (patterns (tuples of codes / wildcards), region dict, pdg mass). Order = line id.
MULTI = {
    'eta_pipipi0': (((211, -211, 'X'),), ETA_R, M_ETA),
    'eta_3pi0': ((('X', 'X', 'X'),), ETA_R, M_ETA),
    'eta_pipig': (((211, -211, 22),), ETA_R, M_ETA),
    'omega_pipipi0': (((211, -211, 'X'),), OMEGA_R, M_OMEGA),
    'omega_pi0g': ((('X', 22),), OMEGA_R, M_OMEGA),
    'omega_pipi': (((211, -211),), OMEGA_R, M_OMEGA),
    'etap_pipieta': (((211, -211, 'Y'),), ETAP_R, M_ETAP),
    'etap_pi0pi0eta': ((('X', 'X', 'Y'),), ETAP_R, M_ETAP),
    'etap_pipig': (((211, -211, 22),), ETAP_R, M_ETAP),
    'etap_gg': (((22, 22),), ETAP_R, M_ETAP),
    'phi_KK': (((321, -321),), PHI_R, M_PHI),
    'phi_pipipi0': (((211, -211, 'X'),), PHI_R, M_PHI),
    'phi_etag': ((('Y', 22),), PHI_R, M_PHI),
    'phi_KLpipi': (((130, 211, -211),), PHI_R, M_PHI),
    'KS_pipi': (((211, -211),), KS_R, M_KS),
    'KS_pi0pi0': ((('X', 'X'),), KS_R, M_KS),
    'Lam_ppi': (((2212, -211), (-2212, 211)), LAM_R, M_LAM),
    'Lam_npi0': (((2112, 'X'), (-2112, 'X')), LAM_R, M_LAM),
    'Xim_Lpi': (((3122, -211), (-3122, 211)), XIM_R, M_XIM),
    'Xi0_Lpi0': (((3122, 'X'), (-3122, 'X')), XI0_R, M_XI0),
    'Sigp_ppi0': (((2212, 'X'), (-2212, 'X')), SIGP_R, M_SIGP),
    'Sigp_npip': (((2112, 211), (-2112, -211)), SIGP_R, M_SIGP),
    # composition-specific variants (appended 2026-10-27 after the first inventory; ids above unchanged)
    'eta_pipipi0_fs': (((211, -211, 111),), ETA_R, M_ETA),
    'eta_pipipi0_gg': (((211, -211, PI0GG),), ETA_R, M_ETA),
    'eta_3pi0_fs': (((111, 111, 111),), ETA_R, M_ETA),
    'eta_3pi0_gg': (((PI0GG, PI0GG, PI0GG),), ETA_R, M_ETA),
    'pi0_dalitz': (((22, 11, -11),), PI0_R, M_PI0),
    'eta_dalitz': (((22, 11, -11),), ETA_R, M_ETA),
    'omega_pipipi0_fs': (((211, -211, 111),), OMEGA_R, M_OMEGA),
}
LINE_IDS = {k: i for i, k in enumerate(MULTI)}
# multi-body lines evaluated on model draws (Test 31); the gated subset is fixed in results/PREREG31*.json
GATE_LINES = ('eta_pipipi0', 'eta_pipipi0_fs', 'eta_pipipi0_gg', 'eta_3pi0', 'eta_3pi0_fs', 'eta_3pi0_gg', 'eta_pipig',
              'omega_pipipi0', 'omega_pipipi0_fs', 'omega_pi0g', 'etap_pipig', 'etap_pipieta', 'pi0_dalitz', 'eta_dalitz')
REGIONS31 = ('peak', 'side', 'side_lo', 'side_hi', 'gap_lo', 'gap_hi')
NUCLEONS = (2212, 2112, -2212, -2112)

# code ids (0 = empty slot); fs codes are the catalog's non-ion pdg codes
_CODES = (22, 111, 130, 211, -211, 311, -311, 321, -321, 411, -411, 421, -421, 431, -431, 2112, -2112, 2212, -2212, 3112,
          -3112, 3122, -3122, 3212, -3212, 3222, -3222, 4122, -4122, 4212, -4212, 4222, -4222, 11, -11, 13, -13, 12, -12, 14,
          -14, 16, -16, 15, -15, PI0GG, ETAGG, ETA3)
CODE_ID = {c: i + 1 for i, c in enumerate(_CODES)}
ID_CODE = np.array([0] + list(_CODES), np.int64)
_LUT_OFF = 6000
_LUT = np.zeros(2 * _LUT_OFF + 1, np.int64)
for _c, _i in CODE_ID.items():
    _LUT[_c + _LUT_OFF] = _i
NB, BIN = 6000, 0.0005            # generic-scan histogram: 0.5 MeV bins on [0, 3) GeV


def code_ids(codes):
    c = np.asarray(codes, np.int64)
    ok = np.abs(c) <= _LUT_OFF
    out = np.zeros(c.shape, np.int64)
    out[ok] = _LUT[c[ok] + _LUT_OFF]
    return out


def key_of(ids):
    """ids [..., k] (k <= 3, unsorted) -> sorted key a*4096 + b*64 + c (leading zeros for k < 3)."""
    s = np.sort(ids, -1)
    k = s.shape[-1]
    key = np.zeros(s.shape[:-1], np.int64)
    for j in range(k):
        key = key * 64 + s[..., j]
    return key


def pattern_keys(patterns):
    keys = set()
    for pat in patterns:
        opts = [WILD.get(c, (c,)) if isinstance(c, str) else (c,) for c in pat]
        for combo in itertools.product(*opts):
            keys.add(int(key_of(code_ids(np.array(combo))[None])[0]))
    return keys


LINE_KEYS = {k: pattern_keys(v[0]) for k, v in MULTI.items()}
LINE_K = {k: len(v[0][0]) for k, v in MULTI.items()}
LINE_LEVEL2 = {k: any('Y' in p for p in v[0][0:1]) for k, v in MULTI.items()}
ETA_PATTERN_KEYS = LINE_KEYS['eta_pipipi0'] | LINE_KEYS['eta_3pi0'] | LINE_KEYS['eta_pipig']


def _region_ranges(R):
    (a, b), ((s1, s2), (s3, s4)) = R['peak'], R['sides']
    return {'peak': [(a, b)], 'side': [(s1, s2), (s3, s4)], 'side_lo': [(s1, s2)], 'side_hi': [(s3, s4)],
            'gap_lo': [(s2, a)], 'gap_hi': [(b, s3)]}


REGION_RANGES31 = {k: _region_ranges(v[1]) for k, v in MULTI.items()}
ENVELOPE = {k: (v[1]['sides'][0][0], v[1]['sides'][1][1]) for k, v in MULTI.items()}
_COMB = {}


def _comb(K, k):
    if (K, k) not in _COMB:
        _COMB[(K, k)] = np.array(list(itertools.combinations(range(K), k)), np.int64).reshape(-1, k)
    return _COMB[(K, k)]


def _np(x):
    try:
        import torch
        if torch.is_tensor(x):
            return x.detach().cpu().numpy()
    except ImportError:
        pass
    return np.asarray(x)


def _minv(q):
    m2 = q[..., 0] ** 2 - (q[..., 1:] ** 2).sum(-1)
    return np.sign(m2) * np.sqrt(np.abs(m2))


def _pack(rows, codes, bits, p4, B, K):
    """Flat object entries (sorted by row, stable) -> padded [B, K] arrays; returns overflow-row mask."""
    o = np.argsort(rows, kind='stable')
    rows, codes, bits, p4 = rows[o], codes[o], bits[o], p4[o]
    first = np.searchsorted(rows, np.arange(B))
    pos = np.arange(len(rows)) - first[rows]
    over = np.zeros(B, bool)
    over[rows[pos >= K]] = True
    k = pos < K
    O4 = np.zeros((B, K, 4)); Oc = np.zeros((B, K), np.int64); Ob = np.zeros((B, K), np.int64)
    O4[rows[k], pos[k]] = p4[k]; Oc[rows[k], pos[k]] = codes[k]; Ob[rows[k], pos[k]] = bits[k]
    return O4, Oc, Ob, over


def photon_composites(p4, fin, pdg):
    """gamma-gamma composites in the pi0 and eta peak windows: (rows, codes, bits, p4)."""
    B, M = fin.shape
    g = fin & (pdg == 22)
    iu = np.triu_indices(M, 1)
    gg = (g[:, :, None] & g[:, None, :])[:, iu[0], iu[1]]
    r, c = np.nonzero(gg)
    if len(r) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, 4))
    a, b = iu[0][c], iu[1][c]
    q = p4[r, a] + p4[r, b]
    m = _minv(q)
    in_pi0 = (m >= PI0_WIN[0]) & (m < PI0_WIN[1])
    in_eta = (m >= ETA_WIN[0]) & (m < ETA_WIN[1])
    k = in_pi0 | in_eta
    codes = np.where(in_pi0, PI0GG, ETAGG)[k]
    bits = (np.left_shift(np.int64(1), a.astype(np.int64)) | np.left_shift(np.int64(1), b.astype(np.int64)))[k]
    return r[k], codes, bits, q[k]


def build_objects(p4, slot_mask, pdg, nucleons, K):
    """Padded objects [B, K] (fs particles in slot order, then photon composites)."""
    p4 = _np(p4).astype(np.float64); msk = _np(slot_mask).astype(bool); pdg = _np(pdg).astype(np.int64)
    B, M = msk.shape
    assert M <= 62, 'slot bitmask needs M <= 62'
    fin = msk & (np.abs(pdg) < 1000000000)
    base = fin if nucleons else fin & ~np.isin(pdg, NUCLEONS)
    r, s = np.nonzero(base)
    rows = [r]; codes = [pdg[r, s]]; bits = [np.left_shift(np.int64(1), s.astype(np.int64))]; q4 = [p4[r, s]]
    cr, cc, cb, cq = photon_composites(p4, fin, pdg)
    rows.append(cr); codes.append(cc); bits.append(cb); q4.append(cq)
    return _pack(np.concatenate(rows), np.concatenate(codes), np.concatenate(bits), np.concatenate(q4), B, K)


def combos(O4, Oc, Ob, k, require_code=None):
    """All k-combinations of valid, slot-disjoint objects: (row, mass, key, ncomp, bits, member object idx [N, k])."""
    B, K = Oc.shape
    C = _comb(K, k)
    if len(C) == 0:
        return (np.zeros(0, np.int64),) * 5 + (np.zeros((0, k), np.int64),)
    cc = Oc[:, C]                              # [B, NC, k]
    bb = Ob[:, C]
    ok = (cc != 0).all(-1)
    for i in range(k):
        for j in range(i + 1, k):
            ok &= (bb[..., i] & bb[..., j]) == 0
    if require_code is not None:
        ok &= (cc == require_code).any(-1)
    r, c = np.nonzero(ok)
    q = O4[r[:, None], C[c]].sum(1)
    m = _minv(q)
    ids = code_ids(cc[r, c])
    key = key_of(ids)
    ncomp = np.isin(cc[r, c], COMPOSITE).sum(-1)
    allbits = np.bitwise_or.reduce(bb[r, c], axis=-1)
    return r, m, key, ncomp, allbits, C[c]


def _regions_of(line, m):
    reg = np.full(len(m), -1, np.int64)       # 0 peak, 1 side_lo, 2 side_hi, 3 gap_lo, 4 gap_hi
    R = REGION_RANGES31[line]
    for code, name in ((0, 'peak'), (1, 'side_lo'), (2, 'side_hi'), (3, 'gap_lo'), (4, 'gap_hi')):
        a, b = R[name][0]
        reg[(m >= a) & (m < b)] = code
    return reg


def _eta3_objects(O4, Oc, Ob, K3):
    """Level-2 eta candidates from 3-object eta patterns in the eta peak window."""
    r, m, key, nc, bits, mem = combos(O4, Oc, Ob, 3)
    sel = np.isin(key, list(ETA_PATTERN_KEYS)) & (m >= ETA_WIN[0]) & (m < ETA_WIN[1])
    r, bits = r[sel], bits[sel]
    q = O4[r[:, None], mem[sel]].sum(1)
    return r, np.full(len(r), ETA3, np.int64), bits, q


class Scan:
    """Per-chunk scan: all named-line combinations (records), per-row region counts, optional generic histograms."""

    def __init__(self, lines=tuple(MULTI), K_pair=32, K_tri=16, generic=False):
        self.lines, self.K_pair, self.K_tri, self.generic = tuple(lines), K_pair, K_tri, generic

    def run(self, p4, slot_mask, pdg):
        p4 = _np(p4).astype(np.float64); msk = _np(slot_mask).astype(bool); pdg = _np(pdg).astype(np.int64)
        B = msk.shape[0]
        out = dict(counts={ln: np.zeros((B, len(REGIONS31)), np.int64) for ln in self.lines}, records=[], overflow={})
        hist = {}
        # level 1: pairs (with nucleons) and triplets (without)
        Op = build_objects(p4, msk, pdg, True, self.K_pair)
        Ot = build_objects(p4, msk, pdg, False, self.K_tri)
        out['overflow'] = dict(pair=int(Op[3].sum()), tri=int(Ot[3].sum()))
        sets = [(2, Op, combos(*Op[:3], 2), 1), (3, Ot, combos(*Ot[:3], 3), 1)]
        # level 2: eta' / phi patterns with ETA3 objects (combinations containing >= 1 ETA3)
        need2 = [ln for ln in self.lines if any(c == 'Y' for p in MULTI[ln][0] for c in p)]
        if need2:
            er, ec, eb, eq = _eta3_objects(*Ot[:3], self.K_tri)
            if len(er):
                O4, Oc, Ob, _ = Ot
                rr, ss = np.nonzero(Oc != 0)
                rows = np.concatenate((rr, er)); codes = np.concatenate((Oc[rr, ss], ec))
                bits = np.concatenate((Ob[rr, ss], eb)); q4 = np.concatenate((O4[rr, ss], eq))
                O2 = _pack(rows, codes, bits, q4, B, self.K_tri + 4)
                out['overflow']['level2'] = int(O2[3].sum())
                sets.append((2, O2, combos(*O2[:3], 2, require_code=ETA3), 2))
                sets.append((3, O2, combos(*O2[:3], 3, require_code=ETA3), 2))
        for k, Obj, (r, m, key, nc, bits, mem), level in sets:
            if self.generic and level == 1:
                okm = (m >= 0) & (m < NB * BIN)
                flat = key[okm] * NB + np.floor(m[okm] / BIN).astype(np.int64)
                u, c = np.unique(flat, return_counts=True)
                hist[k] = (u, c)
            for ln in self.lines:
                if LINE_K[ln] != k:
                    continue
                sel = np.isin(key, list(LINE_KEYS[ln]))
                lo, hi = ENVELOPE[ln]
                sel &= (m >= lo) & (m < hi)
                if not sel.any():
                    continue
                reg = _regions_of(ln, m[sel])
                rs = r[sel]
                cnt = out['counts'][ln]
                for code, cols in ((0, (0,)), (1, (1, 2)), (2, (1, 3)), (3, (4,)), (4, (5,))):
                    w = reg == code
                    for col in cols:
                        np.add.at(cnt[:, col], rs[w], 1)
                oc, ob = Obj[1][rs[:, None], mem[sel]], Obj[2][rs[:, None], mem[sel]]
                cb = -np.sort(-np.where(np.isin(oc, COMPOSITE), ob, 0), -1)
                cb = np.concatenate((cb, np.zeros((len(rs), 3 - cb.shape[1]), np.int64)), 1)
                out['records'].append(np.concatenate((np.stack((rs, np.full(len(rs), LINE_IDS[ln]), np.round(m[sel] * 1e9).astype(np.int64),
                                                reg, nc[sel], bits[sel], key[sel], np.full(len(rs), level)), -1), cb), 1))
        out['records'] = np.concatenate(out['records']) if out['records'] else np.zeros((0, len(REC_COLS)), np.int64)
        out['hist'] = hist
        return out


REC_COLS = ('row', 'line', 'mass_eV', 'region', 'n_comp', 'bits', 'key', 'level', 'comp_bits0', 'comp_bits1', 'comp_bits2')


def multi_counts(p4, slot_mask, pdg, lines=tuple(MULTI), chunk=2048):
    msk = _np(slot_mask)
    B = len(msk)
    out = {ln: np.zeros((B, len(REGIONS31)), np.int64) for ln in lines}
    sc = Scan(lines)
    for s in range(0, B, chunk):
        o = sc.run(_np(p4)[s:s + chunk], msk[s:s + chunk], _np(pdg)[s:s + chunk])
        for ln in lines:
            out[ln][s:s + chunk] = o['counts'][ln]
    return out


def multi_records(p4, slot_mask, pdg, lines=tuple(MULTI), chunk=2048):
    msk = _np(slot_mask)
    recs = []
    sc = Scan(lines)
    for s in range(0, len(msk), chunk):
        o = sc.run(_np(p4)[s:s + chunk], msk[s:s + chunk], _np(pdg)[s:s + chunk])
        r = o['records']
        r[:, 0] += s
        recs.append(r)
    return np.concatenate(recs) if recs else np.zeros((0, len(REC_COLS)), np.int64)


def members(bits):
    """Slot indices of a bitmask (python int)."""
    b = int(bits)
    return [i for i in range(62) if (b >> i) & 1]


def all_counts(p4, slot_mask, pdg, lines=tuple(MULTI)):
    import line_stats27 as LS27
    out = LS27.row_counts(p4, slot_mask, pdg)
    mc = multi_counts(p4, slot_mask, pdg, lines)
    # pad Test 27 regions (7 columns) -> REGIONS31 order (first six identical)
    for ln, c in out.items():
        out[ln] = c[:, :len(REGIONS31)]
    out.update(mc)
    return out
