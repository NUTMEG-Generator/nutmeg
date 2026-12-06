"""Fine-structure validation: narrow decay lines, lepton-side sharp structure and a line-free excess-mass misfit.

The physics validation adds the per-event columns below to its observable tables (``observables_from_arrays(...,
fine_structure=True)``)
``write_fine_structure_plots`` renders them for any list of samples whose first entry is the
reference (truth). Two-way, three-way and multi-sample validations all call it.

Line definitions are the Test 27 / Test 31 ones (``outputs/full_event_cm_lowq2_experiment_20261021/chart_tests_20261023/
test33_speed/line_stats27.py`` and ``line_stats31.py``), so yields agree with the AR-lane evaluations. PDG masses define
EVALUATION WINDOWS only. Nothing here is a model input, and the line list is a reading aid, not a training target.

Objects of an event: final-state particles with ``|pdg| < 10000`` (ions, nuclear fragments and the remnant are excluded;
an outgoing neutrino is kept, since this is a generator-level check), at most the first ``MAX_VISIBLE`` per event (stated
approximation
more is very rare), plus photon-pair
composites built for the multi-body lines:
  PI0GG  a gamma-gamma pair with m in the pi0 peak [133.5, 136.5) MeV
  ETAGG  a gamma-gamma pair with m in the eta peak [546, 549) MeV
  ETA3   an eta candidate from a three-object eta pattern in the eta peak (used by eta' -> pi+ pi- eta only)
X = a pi0 candidate (final-state pi0 or PI0GG), Y = an eta candidate (ETAGG or ETA3). Combinations use disjoint particles.
"_fs" lines use final-state pi0 only and "_gg" lines only pi0 rebuilt from two photons ("nested": the inner pi0 line must
be sharp too).

Per-event columns, aligned with the event rows:
  fsl_<line>   int16 [N, 5]  combinations in the line's regions (REGIONS: peak, side_lo, side_hi, gap_lo, gap_hi)
  fsm_<line>   float32 [N, K] masses (GeV) of the combinations inside the line's side envelope, NaN padded (K =
               ENVELOPE_SLOTS). Extra combinations are counted in fs_overflow
               they affect only the zoom histograms,
               never the counts.
  fs_overflow  int16 [N]      dropped envelope masses, plus one per truncated object list
Ragged groups: a per-event count column ``<group>__n`` and flat columns in row order. Subset them with ``subset_ragged``.
  fsx_pair     every unordered pair of those particles: family code (sorted signed-species pair) and excess mass
               Q = m_ab - m_a - m_b, kept for Q in [0, 2.048) GeV
  fsx_trip     every triple of the first MAX_LIGHT light particles (rest mass < 0.6 GeV): code and excess mass
               Q = m_abc - m_a - m_b - m_c in [0, 2.048) GeV (stated approximation: more light particles per event is rare)

Statistics:
- Line yield, contrast and leak follow Test 27:
  - yield = r_peak(sample) / r_peak(ref)
  - contrast = [r_peak / r_side](sample) / [r_peak / r_side](ref)
  - leak = [r_side(sample) - r_side(ref)] / r_peak(ref)

  Rates are weighted combinations per event. The 95 % intervals come from an independent Poisson(1) row bootstrap of
  each sample: a row keeps all its combinations together, which handles within-event clustering. Contrast is quoted
  only when the reference has at least MIN_SIDE_COMBINATIONS sideband combinations.
- Lepton windows use the Test 30/32 definitions: W windows QE [0.90, 1.00), dip [1.07, 1.15), Delta [1.18, 1.30),
  side2 [1.36, 1.44) ("2nd dip" on the plots), 2nd [1.48, 1.66) GeV, normalised per GeV
  contrast ratios sample/ref
  and P(Q2 < 0.02 / 0.05).
- The general misfit follows Test 46 evalsc, with event-clustered variances:
  - Weighted densities per event are compared at 2, 8, 32 and 128 MeV.
  - chi2 sums (a - b)^2 / (var a + var b) over bins with at least 20 raw entries
  ndf is the number of such bins.
  - The variance sums (n_e w_e)^2 over events, where n_e is the event's entries in the bin. Combinations that share an
    event are therefore not counted as independent, and chi2 averages about ndf under the null with no per-family
    calibration.
  - z = (chi2 - ndf) / sqrt(2 ndf). Each kind and resolution reports sum z_+^2 over families with ndf >= 5.
  - The same statistic between the reference's even and odd rows is shown as the noise floor.
"""

from __future__ import annotations

import csv
import itertools
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

# ------------------------------------------------------------------------------------------------ definitions
M_PI0, M_ETA, M_OMEGA, M_ETAP, M_SIG0 = 0.1349768, 0.547862, 0.78266, 0.95778, 1.192642
PI0_WIN = (0.1335, 0.1365)
ETA_WIN = (0.546, 0.549)
PI0GG, ETAGG, ETA3 = 1111, 2211, 2213
COMPOSITE = (PI0GG, ETAGG, ETA3)
WILD = {"X": (111, PI0GG), "Y": (ETAGG, ETA3)}
NUCLEONS = (2212, 2112, -2212, -2112)

ETA_R = dict(peak=ETA_WIN, sides=((0.500, 0.540), (0.555, 0.600)))
OMEGA_R = dict(peak=(0.770, 0.796), sides=((0.700, 0.760), (0.810, 0.870)))
ETAP_R = dict(peak=(0.9563, 0.9593), sides=((0.910, 0.950), (0.965, 1.005)))
PI0_R = dict(peak=PI0_WIN, sides=((0.115, 0.130), (0.140, 0.155)))

TWO_BODY: dict[str, dict[str, Any]] = {
    "pi0_gg": dict(group="gg", peak=(0.1335, 0.1365), sides=((0.115, 0.130), (0.140, 0.155)), mass=M_PI0),
    "eta_gg": dict(group="gg", peak=(0.546, 0.549), sides=((0.50, 0.54), (0.555, 0.60)), mass=M_ETA),
    "sig0_Lg": dict(group="Lg", peak=(1.190, 1.196), sides=((1.15, 1.185), (1.20, 1.25)), mass=M_SIG0),
}
# name: (patterns of object codes / wildcards, regions, PDG mass)
MULTI: dict[str, tuple[tuple[tuple[Any, ...], ...], dict[str, Any], float]] = {
    "eta_pipipi0": (((211, -211, "X"),), ETA_R, M_ETA),
    "eta_pipipi0_fs": (((211, -211, 111),), ETA_R, M_ETA),
    "eta_pipipi0_gg": (((211, -211, PI0GG),), ETA_R, M_ETA),
    "eta_3pi0": ((("X", "X", "X"),), ETA_R, M_ETA),
    "eta_3pi0_fs": (((111, 111, 111),), ETA_R, M_ETA),
    "eta_3pi0_gg": (((PI0GG, PI0GG, PI0GG),), ETA_R, M_ETA),
    "eta_pipig": (((211, -211, 22),), ETA_R, M_ETA),
    "omega_pipipi0": (((211, -211, "X"),), OMEGA_R, M_OMEGA),
    "omega_pipipi0_fs": (((211, -211, 111),), OMEGA_R, M_OMEGA),
    "omega_pi0g": ((("X", 22),), OMEGA_R, M_OMEGA),
    "etap_pipieta": (((211, -211, "Y"),), ETAP_R, M_ETAP),
    "etap_pipig": (((211, -211, 22),), ETAP_R, M_ETAP),
    "pi0_dalitz": (((22, 11, -11),), PI0_R, M_PI0),
    "eta_dalitz": (((22, 11, -11),), ETA_R, M_ETA),
}
FINE_LINES: tuple[str, ...] = tuple(TWO_BODY) + tuple(MULTI)
REGIONS = ("peak", "side_lo", "side_hi", "gap_lo", "gap_hi")
LINE_LABELS = {
    "pi0_gg": r"$\pi^0\to\gamma\gamma$",
    "eta_gg": r"$\eta\to\gamma\gamma$",
    "sig0_Lg": r"$\Sigma^0\to\Lambda\gamma$",
    "eta_pipipi0": r"$\eta\to\pi^+\pi^-\pi^0$",
    "eta_pipipi0_fs": r"$\eta\to\pi^+\pi^-\pi^0$ (final-state $\pi^0$)",
    "eta_pipipi0_gg": r"$\eta\to\pi^+\pi^-(\gamma\gamma)$ nested",
    "eta_3pi0": r"$\eta\to3\pi^0$",
    "eta_3pi0_fs": r"$\eta\to3\pi^0$ (final-state $\pi^0$)",
    "eta_3pi0_gg": r"$\eta\to3(\gamma\gamma)$ nested",
    "eta_pipig": r"$\eta\to\pi^+\pi^-\gamma$",
    "omega_pipipi0": r"$\omega\to\pi^+\pi^-\pi^0$",
    "omega_pipipi0_fs": r"$\omega\to\pi^+\pi^-\pi^0$ (final-state $\pi^0$)",
    "omega_pi0g": r"$\omega\to\pi^0\gamma$",
    "etap_pipieta": r"$\eta'\to\pi^+\pi^-\eta$",
    "etap_pipig": r"$\eta'\to\pi^+\pi^-\gamma$",
    "pi0_dalitz": r"$\pi^0\to e^+e^-\gamma$",
    "eta_dalitz": r"$\eta\to e^+e^-\gamma$",
}
LINE_GROUPS = {
    "two_body": ("pi0_gg", "eta_gg", "sig0_Lg"),
    "multi_body": ("eta_pipipi0", "eta_3pi0", "eta_pipig", "omega_pipipi0", "omega_pi0g", "etap_pipieta", "etap_pipig",
                   "pi0_dalitz", "eta_dalitz"),
    "nested": ("eta_pipipi0_fs", "eta_pipipi0_gg", "eta_3pi0_fs", "eta_3pi0_gg"),
}

MAX_VISIBLE = 48          # visible particles kept per event (overflow flagged)
K_PAIR, K_TRI = 32, 16    # object slots for 2- and 3-object line combinations (Test 31)
MAX_LIGHT = 14            # light particles per event for the triple misfit (Test 46 evalsc)
LIGHT_MASS = 0.6          # GeV
ENVELOPE_SLOTS = 6
Q_BIN, N_QBINS = 0.002, 1024   # 2 MeV base bins on [0, 2.048) GeV (divisible by every merge factor)
Q_MAX = Q_BIN * N_QBINS
MERGE = (1, 4, 16, 64)    # 2, 8, 32, 128 MeV
RESOLUTIONS = tuple(f"{int(round(m * Q_BIN * 1000))}MeV" for m in MERGE)
MIN_BIN_ENTRIES = 20
MIN_SIDE_COMBINATIONS = 10   # reference sideband combinations needed to quote a contrast
LEP_WINDOWS = {"qe": (0.90, 1.00), "dip": (1.07, 1.15), "delta": (1.18, 1.30), "side2": (1.36, 1.44), "second": (1.48, 1.66)}
LEP_CONTRASTS = (("W_QE", "qe", "dip"), ("W_Delta", "delta", "dip"), ("W_2nd", "second", "side2"))
Q2_THRESHOLDS = (0.02, 0.05)
RAGGED_GROUPS = ("fsx_pair", "fsx_trip")
RAGGED_FIELDS = ("code", "q")

# species catalog (index 0 = empty, last = other); 6 bits per index
_CODES = (22, 111, 130, 310, 211, -211, 311, -311, 321, -321, 2112, -2112, 2212, -2212, 3112, -3112, 3122, -3122, 3212,
          -3212, 3222, -3222, 3312, -3312, 3322, -3322, 411, -411, 421, -421, 431, -431, 4122, -4122, 4212, -4212, 4222,
          -4222, 11, -11, 13, -13, 12, -12, 14, -14, 16, -16, 15, -15, 221, 223, 331, PI0GG, ETAGG, ETA3)
CODE_ID = {c: i + 1 for i, c in enumerate(_CODES)}
OTHER_ID = len(_CODES) + 1
ID_CODE = np.array([0, *_CODES, 0], dtype=np.int64)
_LUT_OFF = 6000
_LUT = np.full(2 * _LUT_OFF + 1, OTHER_ID, dtype=np.int64)
for _c, _i in CODE_ID.items():
    _LUT[_c + _LUT_OFF] = _i
SPECIES_NAMES = {22: "gamma", 111: "pi0", 130: "KL", 310: "KS", 211: "pi+", -211: "pi-", 311: "K0", -311: "K0bar",
                 321: "K+", -321: "K-", 2112: "n", -2112: "nbar", 2212: "p", -2212: "pbar", 3112: "Sigma-",
                 -3112: "Sigma-bar", 3122: "Lambda", -3122: "Lambdabar", 3212: "Sigma0", -3212: "Sigma0bar",
                 3222: "Sigma+", -3222: "Sigma+bar", 3312: "Xi-", -3312: "Xi-bar", 3322: "Xi0", -3322: "Xi0bar",
                 11: "e-", -11: "e+", 13: "mu-", -13: "mu+", 12: "nu_e", -12: "nubar_e", 14: "nu_mu", -14: "nubar_mu",
                 16: "nu_tau", -16: "nubar_tau", 15: "tau-", -15: "tau+", 221: "eta", 223: "omega", 331: "eta'"}


def code_ids(codes: np.ndarray) -> np.ndarray:
    c = np.asarray(codes, dtype=np.int64)
    out = np.zeros(c.shape, dtype=np.int64)
    ok = np.abs(c) <= _LUT_OFF
    out[ok] = _LUT[c[ok] + _LUT_OFF]
    out[~ok & (c != 0)] = OTHER_ID
    return out


def key_of(ids: np.ndarray) -> np.ndarray:
    """ids [..., k] (unsorted, k <= 3) -> sorted key a*4096 + b*64 + c."""
    s = np.sort(ids, -1)
    key = np.zeros(s.shape[:-1], dtype=np.int64)
    for j in range(s.shape[-1]):
        key = key * 64 + s[..., j]
    return key


def family_name(code: int, k: int) -> str:
    ids = [(int(code) >> (6 * (k - 1 - j))) & 63 for j in range(k)]
    names = []
    for i in ids:
        if i == OTHER_ID:
            names.append("other")
        else:
            c = int(ID_CODE[i])
            names.append(SPECIES_NAMES.get(c, str(c)))
    return ",".join(names)


def _pattern_keys(patterns: Sequence[Sequence[Any]]) -> set[int]:
    keys: set[int] = set()
    for pat in patterns:
        opts = [WILD.get(c, (c,)) if isinstance(c, str) else (c,) for c in pat]
        for combo in itertools.product(*opts):
            keys.add(int(key_of(code_ids(np.asarray(combo))[None])[0]))
    return keys


LINE_KEYS = {k: _pattern_keys(v[0]) for k, v in MULTI.items()}
LINE_K = {k: len(v[0][0]) for k, v in MULTI.items()}
ETA_PATTERN_KEYS = LINE_KEYS["eta_pipipi0"] | LINE_KEYS["eta_3pi0"] | LINE_KEYS["eta_pipig"]


def _line_regions(line: str) -> dict[str, tuple[float, float]]:
    if line in TWO_BODY:
        d = TWO_BODY[line]
        (a, b), ((s1, s2), (s3, s4)) = d["peak"], d["sides"]
    else:
        R = MULTI[line][1]
        (a, b), ((s1, s2), (s3, s4)) = R["peak"], R["sides"]
    return {"peak": (a, b), "side_lo": (s1, s2), "side_hi": (s3, s4), "gap_lo": (s2, a), "gap_hi": (b, s3)}


LINE_REGIONS = {ln: _line_regions(ln) for ln in FINE_LINES}
LINE_ENVELOPE = {ln: (LINE_REGIONS[ln]["side_lo"][0], LINE_REGIONS[ln]["side_hi"][1]) for ln in FINE_LINES}
LINE_MASS = {**{k: v["mass"] for k, v in TWO_BODY.items()}, **{k: v[2] for k, v in MULTI.items()}}


def line_bins(line: str) -> np.ndarray:
    """Variable zoom-histogram edges: fine inside the peak, coarser in the gaps and sidebands."""
    R = LINE_REGIONS[line]
    (a, b), (s1, s2), (s3, s4) = R["peak"], R["side_lo"], R["side_hi"]
    segs = ((s1, s2, (s2 - s1) / 8), (s2, a, (a - s2) / 2), (a, b, (b - a) / 12), (b, s3, (s3 - b) / 2), (s3, s4, (s4 - s3) / 8))
    edges: list[float] = []
    for lo, hi, w in segs:
        n = max(1, int(round((hi - lo) / max(w, 1e-12))))
        x = np.linspace(lo, hi, n + 1)
        edges.extend(x if not edges else x[1:])
    return np.asarray(edges, dtype=np.float64)


# ------------------------------------------------------------------------------------------- event columns
def _minv(q: np.ndarray) -> np.ndarray:
    m2 = q[..., 0] ** 2 - (q[..., 1:] ** 2).sum(-1)
    return np.sign(m2) * np.sqrt(np.abs(m2))


def _rest_mass(p4: np.ndarray) -> np.ndarray:
    m2 = p4[..., 0] ** 2 - (p4[..., 1:] ** 2).sum(-1)
    return np.sqrt(np.clip(m2, 0.0, None))


def _compact(final_pdg: np.ndarray, final_p4: np.ndarray, final_mask: np.ndarray, K: int):
    """Visible particles (|pdg| < 10000) moved to the first K slots, order kept. Returns pdg, p4, valid, overflow."""
    vis = final_mask & (np.abs(final_pdg) < 10000) & (final_pdg != 0)
    pos = np.cumsum(vis, axis=1) - 1
    keep = vis & (pos < K)
    B = final_pdg.shape[0]
    r, s = np.nonzero(keep)
    pdg = np.zeros((B, K), dtype=np.int64)
    p4 = np.zeros((B, K, 4), dtype=np.float64)
    valid = np.zeros((B, K), dtype=bool)
    pdg[r, pos[r, s]] = final_pdg[r, s]
    p4[r, pos[r, s]] = final_p4[r, s]
    valid[r, pos[r, s]] = True
    overflow = (vis.sum(1) > K).astype(np.int64)
    return pdg, p4, valid, overflow


def _pack(rows, codes, bits, p4, B, K):
    o = np.argsort(rows, kind="stable")
    rows, codes, bits, p4 = rows[o], codes[o], bits[o], p4[o]
    first = np.searchsorted(rows, np.arange(B))
    pos = np.arange(len(rows)) - first[rows]
    over = np.zeros(B, dtype=bool)
    over[rows[pos >= K]] = True
    k = pos < K
    O4 = np.zeros((B, K, 4))
    Oc = np.zeros((B, K), dtype=np.int64)
    Ob = np.zeros((B, K), dtype=np.int64)
    O4[rows[k], pos[k]] = p4[k]
    Oc[rows[k], pos[k]] = codes[k]
    Ob[rows[k], pos[k]] = bits[k]
    return O4, Oc, Ob, over


def _photon_composites(p4, valid, pdg):
    B, M = valid.shape
    g = valid & (pdg == 22)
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


def _build_objects(p4, valid, pdg, nucleons: bool, K: int):
    B, M = valid.shape
    base = valid if nucleons else valid & ~np.isin(pdg, NUCLEONS)
    r, s = np.nonzero(base)
    rows = [r]
    codes = [pdg[r, s]]
    bits = [np.left_shift(np.int64(1), s.astype(np.int64))]
    q4 = [p4[r, s]]
    cr, cc, cb, cq = _photon_composites(p4, valid, pdg)
    rows.append(cr)
    codes.append(cc)
    bits.append(cb)
    q4.append(cq)
    return _pack(np.concatenate(rows), np.concatenate(codes), np.concatenate(bits), np.concatenate(q4), B, K)


_COMB: dict[tuple[int, int], np.ndarray] = {}


def _comb(K: int, k: int) -> np.ndarray:
    if (K, k) not in _COMB:
        _COMB[(K, k)] = np.asarray(list(itertools.combinations(range(K), k)), dtype=np.int64).reshape(-1, k)
    return _COMB[(K, k)]


def _combos(O4, Oc, Ob, k, require_code=None):
    C = _comb(Oc.shape[1], k)
    cc = Oc[:, C]
    bb = Ob[:, C]
    ok = (cc != 0).all(-1)
    for i in range(k):
        for j in range(i + 1, k):
            ok &= (bb[..., i] & bb[..., j]) == 0
    if require_code is not None:
        ok &= (cc == require_code).any(-1)
    r, c = np.nonzero(ok)
    q = O4[r[:, None], C[c]].sum(1)
    return r, _minv(q), key_of(code_ids(cc[r, c])), C[c]


def _eta3_objects(O4, Oc, Ob):
    r, m, key, mem = _combos(O4, Oc, Ob, 3)
    sel = np.isin(key, list(ETA_PATTERN_KEYS)) & (m >= ETA_WIN[0]) & (m < ETA_WIN[1])
    r = r[sel]
    bits = np.bitwise_or.reduce(Ob[r[:, None], mem[sel]], axis=-1)
    q = O4[r[:, None], mem[sel]].sum(1)
    return r, np.full(len(r), ETA3, np.int64), bits, q


def _region_index(line: str, m: np.ndarray) -> np.ndarray:
    reg = np.full(m.shape, -1, dtype=np.int64)
    for i, name in enumerate(REGIONS):
        a, b = LINE_REGIONS[line][name]
        reg[(m >= a) & (m < b)] = i
    return reg


def _accumulate(counts, env, line, rows, m, B, overflow):
    lo, hi = LINE_ENVELOPE[line]
    sel = (m >= lo) & (m < hi)
    if not sel.any():
        return
    rows, m = rows[sel], m[sel]
    reg = _region_index(line, m)
    ok = reg >= 0
    np.add.at(counts[line], (rows[ok], reg[ok]), 1)
    o = np.argsort(rows, kind="stable")
    rows, m = rows[o], m[o]
    first = np.searchsorted(rows, np.arange(B))
    have = np.zeros(B, dtype=np.int64)
    np.add.at(have, rows, 0)
    start = np.count_nonzero(np.isfinite(env[line]), axis=1)
    pos = np.arange(len(rows)) - first[rows] + start[rows]
    keep = pos < env[line].shape[1]
    env[line][rows[keep], pos[keep]] = m[keep]
    np.add.at(overflow, rows[~keep], 1)


def _chunk_columns(pdg, p4, valid, vis_over):
    B, M = valid.shape
    counts = {ln: np.zeros((B, len(REGIONS)), dtype=np.int64) for ln in FINE_LINES}
    env = {ln: np.full((B, ENVELOPE_SLOTS), np.nan, dtype=np.float64) for ln in FINE_LINES}
    overflow = vis_over.astype(np.int64).copy()
    iu = np.triu_indices(M, 1)
    pair_ok = (valid[:, :, None] & valid[:, None, :])[:, iu[0], iu[1]]
    r, c = np.nonzero(pair_ok)
    a, b = iu[0][c], iu[1][c]
    pa, pb = pdg[r, a], pdg[r, b]
    qa, qb = p4[r, a], p4[r, b]
    m = _minv(qa + qb)
    # two-body lines
    gg = (pa == 22) & (pb == 22)
    lg = ((pa == 3122) & (pb == 22)) | ((pa == 22) & (pb == 3122))
    for ln, d in TWO_BODY.items():
        sel = gg if d["group"] == "gg" else lg
        _accumulate(counts, env, ln, r[sel], m[sel], B, overflow)
    # general pair misfit: every visible pair, excess mass
    Q = m - _rest_mass(qa) - _rest_mass(qb)
    keep = (Q >= 0.0) & (Q < Q_MAX)
    pr = r[keep]
    pcode = key_of(np.stack((code_ids(pa[keep]), code_ids(pb[keep])), -1))
    pq = Q[keep].astype(np.float32)
    # multi-body lines (Test 31 scan)
    Op = _build_objects(p4, valid, pdg, True, K_PAIR)
    Ot = _build_objects(p4, valid, pdg, False, K_TRI)
    overflow += Op[3].astype(np.int64) + Ot[3].astype(np.int64)
    sets = [(2, _combos(*Op[:3], 2)), (3, _combos(*Ot[:3], 3))]
    er, ec, eb, eq = _eta3_objects(*Ot[:3])
    if len(er):
        O4, Oc, Ob, _ = Ot
        rr, ss = np.nonzero(Oc != 0)
        O2 = _pack(np.concatenate((rr, er)), np.concatenate((Oc[rr, ss], ec)), np.concatenate((Ob[rr, ss], eb)),
                   np.concatenate((O4[rr, ss], eq)), B, K_TRI + 4)
        sets.append((2, _combos(*O2[:3], 2, require_code=ETA3)))
        sets.append((3, _combos(*O2[:3], 3, require_code=ETA3)))
    for k, (rk, mk, key, _mem) in sets:
        for ln in MULTI:
            if LINE_K[ln] != k:
                continue
            sel = np.isin(key, list(LINE_KEYS[ln]))
            _accumulate(counts, env, ln, rk[sel], mk[sel], B, overflow)
    # general triple misfit: first MAX_LIGHT light particles
    light = valid & (_rest_mass(p4) < LIGHT_MASS)
    lpos = np.cumsum(light, axis=1) - 1
    lkeep = light & (lpos < MAX_LIGHT)
    lr, ls = np.nonzero(lkeep)
    Lp4 = np.zeros((B, MAX_LIGHT, 4))
    Lid = np.zeros((B, MAX_LIGHT), dtype=np.int64)
    Lp4[lr, lpos[lr, ls]] = p4[lr, ls]
    Lid[lr, lpos[lr, ls]] = code_ids(pdg[lr, ls])
    overflow += (light.sum(1) > MAX_LIGHT).astype(np.int64)
    C = _comb(MAX_LIGHT, 3)
    ok = (Lid[:, C] != 0).all(-1)
    tr, tc = np.nonzero(ok)
    q3 = Lp4[tr[:, None], C[tc]]
    Qt = _minv(q3.sum(1)) - _rest_mass(q3).sum(-1)
    tkeep = (Qt >= 0.0) & (Qt < Q_MAX)
    trr = tr[tkeep]
    tcode = key_of(Lid[tr[tkeep][:, None], C[tc[tkeep]]])
    tq = Qt[tkeep].astype(np.float32)
    return counts, env, overflow, (pr, pcode, pq), (trr, tcode, tq)


def _ragged(rows, code, q, B):
    o = np.argsort(rows, kind="stable")
    return np.bincount(rows, minlength=B).astype(np.int32), code[o].astype(np.int32), q[o].astype(np.float32)


def event_columns(final_pdg: np.ndarray, final_p4: np.ndarray, final_mask: np.ndarray, *, chunk: int = 1024) -> dict[str, np.ndarray]:
    """Per-event fine-structure columns (see the module docstring) for final-state arrays [N, M] / [N, M, 4] (E, p)."""
    final_pdg = np.asarray(final_pdg, dtype=np.int64)
    final_p4 = np.asarray(final_p4, dtype=np.float64)
    final_mask = np.asarray(final_mask, dtype=bool) & np.isfinite(final_p4).all(-1)
    N = final_pdg.shape[0]
    counts = {ln: [] for ln in FINE_LINES}
    env = {ln: [] for ln in FINE_LINES}
    over, pairs, trips = [], [], []
    for s in range(0, N, chunk):
        pdg, p4, valid, vo = _compact(final_pdg[s:s + chunk], final_p4[s:s + chunk], final_mask[s:s + chunk], MAX_VISIBLE)
        c, e, o, pr, tr = _chunk_columns(pdg, p4, valid, vo)
        B = pdg.shape[0]
        for ln in FINE_LINES:
            counts[ln].append(c[ln])
            env[ln].append(e[ln])
        over.append(o)
        pairs.append(_ragged(*pr, B))
        trips.append(_ragged(*tr, B))
    out: dict[str, np.ndarray] = {}
    for ln in FINE_LINES:
        out[f"fsl_{ln}"] = (np.concatenate(counts[ln]) if counts[ln] else np.zeros((0, len(REGIONS)))).clip(0, 32767).astype(np.int16)
        out[f"fsm_{ln}"] = (np.concatenate(env[ln]) if env[ln] else np.zeros((0, ENVELOPE_SLOTS))).astype(np.float32)
    out["fs_overflow"] = (np.concatenate(over) if over else np.zeros(0)).clip(0, 32767).astype(np.int16)
    for group, parts in (("fsx_pair", pairs), ("fsx_trip", trips)):
        out[f"{group}__n"] = np.concatenate([p[0] for p in parts]) if parts else np.zeros(0, np.int32)
        out[f"{group}__code"] = np.concatenate([p[1] for p in parts]) if parts else np.zeros(0, np.int32)
        out[f"{group}__q"] = np.concatenate([p[2] for p in parts]) if parts else np.zeros(0, np.float32)
    return out


def has_columns(table: Mapping[str, Any]) -> bool:
    return all(f"fsl_{ln}" in table for ln in FINE_LINES) and all(f"{g}__n" in table for g in RAGGED_GROUPS)


def subset_ragged(table: Mapping[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    """Row subset of the ragged groups (generic row subsetting cannot see which flat entries belong to which row)."""
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    out: dict[str, np.ndarray] = {}
    for group in RAGGED_GROUPS:
        nk = f"{group}__n"
        if nk not in table:
            continue
        n = np.asarray(table[nk]).reshape(-1)
        if n.shape != mask.shape:
            continue
        flat = np.repeat(mask, n.astype(np.int64))
        out[nk] = n[mask]
        for field in RAGGED_FIELDS:
            key = f"{group}__{field}"
            if key in table and np.asarray(table[key]).shape[0] == flat.shape[0]:
                out[key] = np.asarray(table[key])[flat]
    return out


def ragged_rows(table: Mapping[str, np.ndarray], group: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """(row index, code, q) of a ragged group, or None when its columns are missing or inconsistent."""
    if f"{group}__n" not in table:
        return None
    n = np.asarray(table[f"{group}__n"]).astype(np.int64).reshape(-1)
    code = np.asarray(table[f"{group}__code"]).reshape(-1)
    q = np.asarray(table[f"{group}__q"]).reshape(-1)
    if int(n.sum()) != code.shape[0] or code.shape != q.shape:
        return None
    return np.repeat(np.arange(n.shape[0]), n), code, q


# ---------------------------------------------------------------------------------------------- statistics
def _weights(table: Mapping[str, np.ndarray]) -> np.ndarray:
    n = np.asarray(table["fs_overflow"]).shape[0]
    w = np.asarray(table.get("sample_weight", np.ones(n)), dtype=np.float64).reshape(-1)
    if w.shape[0] != n:
        w = np.ones(n)
    return np.where(np.isfinite(w), w, 0.0)


def _rates(c: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    W = max(float(w.sum()), 1e-300)
    peak = float((w * c[:, 0]).sum()) / W
    side = float((w * (c[:, 1] + c[:, 2])).sum()) / W
    return peak, side


def _ratios(pm, sm, pt, st):
    return dict(yield_=pm / pt if pt > 0 else float("nan"),
                contrast=(pm / sm) / (pt / st) if (sm > 0 and st > 0 and pt > 0) else float("nan"),
                leak=(sm - st) / pt if pt > 0 else float("nan"))


def _boot_rates(c: np.ndarray, w: np.ndarray, rng: np.random.Generator, n_boot: int) -> tuple[np.ndarray, np.ndarray]:
    W = max(float(w.sum()), 1e-300)
    peak = w * c[:, 0]
    side = w * (c[:, 1] + c[:, 2])
    nz = np.nonzero((peak != 0) | (side != 0))[0]
    peak, side = peak[nz], side[nz]
    out_p, out_s = [], []
    for b0 in range(0, n_boot, 200):
        nb = min(200, n_boot - b0)
        pw = rng.poisson(1.0, size=(nb, len(nz))).astype(np.float64)
        out_p.append(pw @ peak / W)
        out_s.append(pw @ side / W)
    return np.concatenate(out_p), np.concatenate(out_s)


def line_stats(ref: Mapping[str, np.ndarray], other: Mapping[str, np.ndarray], line: str, *, n_boot: int = 1000,
               seed: int = 27) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    ct, cm = np.asarray(ref[f"fsl_{line}"], np.float64), np.asarray(other[f"fsl_{line}"], np.float64)
    wt, wm = _weights(ref), _weights(other)
    pt, st = _rates(ct, wt)
    pm, sm = _rates(cm, wm)
    point = _ratios(pm, sm, pt, st)
    side_ok = int((ct[:, 1] + ct[:, 2]).sum()) >= MIN_SIDE_COMBINATIONS
    btp, bts = _boot_rates(ct, wt, rng, n_boot)
    bmp, bms = _boot_rates(cm, wm, rng, n_boot)
    with np.errstate(divide="ignore", invalid="ignore"):
        boots = dict(yield_=bmp / btp, contrast=(bmp / bms) / (btp / bts), leak=(bms - bts) / btp)
    ci = {}
    for k, v in boots.items():
        v = v[np.isfinite(v)]
        ci[k] = (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if v.size >= 20 else (float("nan"), float("nan"))
    if not side_ok:                       # contrast needs a populated reference sideband
        point["contrast"] = float("nan")
        ci["contrast"] = (float("nan"), float("nan"))
    return dict(point=point, ci95=ci, ref_peak_per_1k=1e3 * pt, ref_side_per_1k=1e3 * st, peak_per_1k=1e3 * pm,
                side_per_1k=1e3 * sm, ref_peak_combinations=int(ct[:, 0].sum()), peak_combinations=int(cm[:, 0].sum()))


def _lepton_counts(table: Mapping[str, np.ndarray]) -> np.ndarray | None:
    if "W_leptonic" not in table or "Q2" not in table:
        return None
    W = np.asarray(table["W_leptonic"], np.float64).reshape(-1)
    Q2 = np.asarray(table["Q2"], np.float64).reshape(-1)
    cols = [((W >= a) & (W < b)) for a, b in LEP_WINDOWS.values()]
    cols += [(Q2 < t) & np.isfinite(Q2) for t in Q2_THRESHOLDS]
    cols.append(np.isfinite(W) & np.isfinite(Q2))
    return np.stack(cols, -1).astype(np.float64)


def _lepton_metrics(c: np.ndarray, d: np.ndarray) -> dict[str, float]:
    """c, d: weighted window sums [..., 8] (5 W windows, 2 Q2 thresholds, valid) of sample and reference."""
    keys = list(LEP_WINDOWS)
    width = {k: b - a for k, (a, b) in LEP_WINDOWS.items()}
    out = {}
    for name, a, b in LEP_CONTRASTS:
        ia, ib = keys.index(a), keys.index(b)
        cs = (c[..., ia] / width[a]) / np.maximum(c[..., ib] / width[b], 1e-300)
        cr = (d[..., ia] / width[a]) / np.maximum(d[..., ib] / width[b], 1e-300)
        out[f"contrast {name}"] = cs / np.maximum(cr, 1e-300)
    nv = len(LEP_WINDOWS) + len(Q2_THRESHOLDS)
    for j, t in enumerate(Q2_THRESHOLDS):
        k = len(LEP_WINDOWS) + j
        out[f"P(Q2<{t:g})"] = (c[..., k] / np.maximum(c[..., nv], 1e-300)) / np.maximum(d[..., k] / np.maximum(d[..., nv], 1e-300), 1e-300)
    return out


def lepton_stats(ref: Mapping[str, np.ndarray], other: Mapping[str, np.ndarray], *, n_boot: int = 1000, seed: int = 30) -> dict[str, Any] | None:
    ct, cm = _lepton_counts(ref), _lepton_counts(other)
    if ct is None or cm is None:
        return None
    wt = np.asarray(ref.get("sample_weight", np.ones(len(ct))), np.float64).reshape(-1)
    wm = np.asarray(other.get("sample_weight", np.ones(len(cm))), np.float64).reshape(-1)
    wt = wt if wt.shape[0] == len(ct) else np.ones(len(ct))
    wm = wm if wm.shape[0] == len(cm) else np.ones(len(cm))
    point = {k: float(v) for k, v in _lepton_metrics((wm[:, None] * cm).sum(0), (wt[:, None] * ct).sum(0)).items()}
    rng = np.random.default_rng(seed)
    bt, bm = [], []
    for b0 in range(0, n_boot, 100):
        nb = min(100, n_boot - b0)
        bt.append(rng.poisson(1.0, size=(nb, len(ct))) @ (wt[:, None] * ct))
        bm.append(rng.poisson(1.0, size=(nb, len(cm))) @ (wm[:, None] * cm))
    boots = _lepton_metrics(np.concatenate(bm), np.concatenate(bt))
    ci = {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for k, v in boots.items()}
    return dict(point=point, ci95=ci)


def family_histograms(table: Mapping[str, np.ndarray], group: str, rows: np.ndarray | None = None):
    """Per-family weighted histograms at every resolution: (codes [F], {res: (sum w [F, nb], clustered var [F, nb],
    raw entries [F, nb])}, total event weight). The clustered variance sums (n_e w_e)^2 over events, where n_e is the event's
    number of entries in the bin, so correlated combinations from one event are counted together. rows: optional
    boolean row selection."""
    rr = ragged_rows(table, group)
    if rr is None:
        return None
    row, code, q = rr
    w = _weights(table)
    if rows is not None:
        rsel = np.asarray(rows, dtype=bool)
        sel = rsel[row]
        row, code, q = row[sel], code[sel], q[sel]
        W = float(w[rsel].sum())
    else:
        W = float(w.sum())
    b = np.clip((q / Q_BIN).astype(np.int64), 0, N_QBINS - 1)
    codes, inv = np.unique(code, return_inverse=True)
    F = len(codes)
    ww = w[row]
    out = {}
    for res, m in zip(RESOLUTIONS, MERGE):
        nb = N_QBINS // m
        size = F * nb
        key = inv.astype(np.int64) * nb + b // m
        hw = np.bincount(key, weights=ww, minlength=size)
        hn = np.bincount(key, minlength=size)
        u, cnt = np.unique(row.astype(np.int64) * size + key, return_counts=True)
        kk, er = u % size, u // size
        hv = np.bincount(kk, weights=(cnt * w[er]) ** 2, minlength=size)
        out[res] = (hw.reshape(F, nb), hv.reshape(F, nb), hn.reshape(F, nb))
    return codes, out, max(W, 1e-300)


def _aligned(ha, hb, res):
    codes = np.union1d(ha[0], hb[0])
    def take(h):
        nb = h[1][res][0].shape[1]
        out = [np.zeros((len(codes), nb)) for _ in range(3)]
        if len(h[0]):
            idx = np.searchsorted(codes, h[0])
            for z, arr in zip(out, h[1][res]):
                z[idx] = arr
        return out
    return codes, take(ha), take(hb)


def chi2_by_family(ha, hb) -> dict[str, dict[int, tuple[float, int]]]:
    """{resolution: {code: (chi2, ndf)}} between two family-histogram sets: densities per event, clustered variances,
    bins with at least MIN_BIN_ENTRIES raw entries in total. Under the null, chi2 averages about ndf."""
    out: dict[str, dict[int, tuple[float, int]]] = {}
    for res in RESOLUTIONS:
        codes, (aw, av, an), (bw, bv, bn) = _aligned(ha, hb, res)
        A, VA = aw / ha[2], av / ha[2] ** 2
        Bv, VB = bw / hb[2], bv / hb[2] ** 2
        use = (an + bn) >= MIN_BIN_ENTRIES
        var = np.where(use, VA + VB, 1.0)
        c2 = np.where(use, (A - Bv) ** 2 / np.maximum(var, 1e-300), 0.0).sum(1)
        ndf = use.sum(1)
        out[res] = {int(c): (float(x), int(n)) for c, x, n in zip(codes, c2, ndf)}
    return out


def misfit_summary(chi: Mapping[str, Mapping[int, tuple[float, int]]]) -> dict[str, Any]:
    """Per resolution: sum over families (ndf >= 5) of max(0, z)^2 with z = (chi2 - ndf) / sqrt(2 ndf), and the worst
    families as (code, chi2/ndf, ndf, z)."""
    out: dict[str, Any] = {}
    for res, fam in chi.items():
        z2, rows = 0.0, []
        for code, (c2, ndf) in fam.items():
            if ndf < 5:
                continue
            z = (c2 - ndf) / math.sqrt(2 * ndf)
            z2 += max(0.0, z) ** 2
            rows.append((code, c2 / ndf, ndf, z))
        rows.sort(key=lambda r: -r[3])
        out[res] = dict(sum_zpos2=z2, families=len(rows), worst=rows[:12])
    return out


# ------------------------------------------------------------------------------------------------- plotting
# Every page goes through nutmeg.plotting.validation: PAGE_SIZE, one header (title, subtitle, legend row), the
# reference in ink over a faint fill, models in palette order with solid / dashed / dash-dot / dotted lines, and ratio
# panels with the shared y-range rule.
MASS_LABEL = r"$m$ [GeV]"
#: Narrow states marked (evaluation-only reading aids) on the family spectra: name -> PDG mass (GeV).
REFERENCE_MASSES = {r"$\pi^0$": M_PI0, r"$K^0_S$": 0.497611, r"$\eta$": M_ETA, r"$\omega$": M_OMEGA, r"$\eta'$": M_ETAP,
                    r"$\Sigma^0$": M_SIG0}
PDG_MASS = {22: 0.0, 111: M_PI0, 211: 0.13957039, -211: 0.13957039, 2212: 0.938272, 2112: 0.939565, 3122: 1.115683,
            11: 0.000511, -11: 0.000511}
#: Lines whose sideband-subtracted excess is plotted against W (lepton).
RATE_VS_W_LINES = ("pi0_gg", "eta_gg", "sig0_Lg", "eta_pipipi0", "eta_3pi0", "omega_pipipi0")
#: Particle families for the invariant-mass spectra: page -> [(key, label, species combinations)].
SPECTRUM_FAMILIES: dict[str, tuple[tuple[str, str, tuple[tuple[int, ...], ...]], ...]] = {
    "photons": (
        ("gg", r"$\gamma\gamma$", ((22, 22),)),
        ("pi0g", r"$\pi^0\gamma$", ((111, 22),)),
        ("Lg", r"$\Lambda\gamma$", ((3122, 22),)),
        ("ggg", r"$\gamma\gamma\gamma$", ((22, 22, 22),)),
        ("pipig", r"$\pi^+\pi^-\gamma$", ((211, -211, 22),)),
        ("pipipi0", r"$\pi^+\pi^-\pi^0$", ((211, -211, 111),)),
    ),
    "hadrons": (
        ("pipi", r"$\pi^+\pi^-$", ((211, -211),)),
        ("piN", r"$\pi N$ (all charges)", tuple((a, b) for a in (211, -211, 111) for b in (2212, 2112))),
        ("pip_p", r"$\pi^+p$", ((211, 2212),)),
        ("pp", r"$pp$", ((2212, 2212),)),
        ("pn", r"$pn$", ((2212, 2112),)),
        ("nn", r"$nn$", ((2112, 2112),)),
    ),
}
#: Narrow states marked on each family (reading aids; evaluation only): states that decay into the family.
SPECTRUM_MARKS = {
    "gg": (r"$\pi^0$", r"$\eta$"),
    "pi0g": (r"$\omega$",),
    "Lg": (r"$\Sigma^0$",),
    "ggg": (),
    "pipig": (r"$\eta$", r"$\eta'$"),
    "pipipi0": (r"$\eta$", r"$\omega$"),
    "pipi": (r"$K^0_S$",),
}
SPECTRUM_FINE_WINDOW = 0.8   # GeV above threshold shown at 2 MeV
SPECTRUM_BINNINGS = (("fine", 1), ("coarse", 16))   # merge factors of the 2 MeV base bin: 2 MeV and 32 MeV


_SPECIES_TEX = {"gamma": r"\gamma", "pi0": r"\pi^0", "pi+": r"\pi^+", "pi-": r"\pi^-", "K+": "K^+", "K-": "K^-", "K0": "K^0",
                "K0bar": r"\bar{K}^0", "KL": "K^0_L", "KS": "K^0_S", "p": "p", "pbar": r"\bar{p}", "n": "n", "nbar": r"\bar{n}",
                "Lambda": r"\Lambda", "Lambdabar": r"\bar{\Lambda}", "Sigma0": r"\Sigma^0", "Sigma+": r"\Sigma^+",
                "Sigma-": r"\Sigma^-", "e-": "e^-", "e+": "e^+", "mu-": r"\mu^-", "mu+": r"\mu^+", "eta": r"\eta",
                "omega": r"\omega", "eta'": r"\eta'"}


def family_tex(code: int, k: int) -> str:
    """Mathtext label of a family code, e.g. gamma gamma pi+ -> $\\gamma\\,\\gamma\\,\\pi^+$ (unknown species keep plain names)."""
    parts = []
    for name in family_name(code, k).split(","):
        parts.append(_SPECIES_TEX.get(name, r"\mathrm{" + name.replace("_", r"\_") + "}"))
    return "$" + r"\,".join(parts) + "$"


def _hist_density(values: np.ndarray, weights: np.ndarray, edges: np.ndarray, total: float):
    h, _ = np.histogram(values, edges, weights=weights)
    h2, _ = np.histogram(values, edges, weights=weights * weights)
    width = np.diff(edges)
    return h / (total * width), np.sqrt(h2) / (total * width)


def _env_values(table, line):
    m = np.asarray(table[f"fsm_{line}"], np.float64)
    w = np.broadcast_to(_weights(table)[:, None], m.shape)
    ok = np.isfinite(m)
    return m[ok], w[ok], float(_weights(table).sum())


def _style_series(i: int):
    """(colour, linestyle) of sample i (0 = reference) in the shared validation convention."""
    from nutmeg.plotting.validation import series_styles

    style = series_styles([str(k) for k in range(i + 1)])[i]
    return style.color, style.linestyle


def _styles(samples) -> list[Any]:
    from nutmeg.plotting.validation import series_styles

    return series_styles([label for label, _t in samples])


def _save(fig, path: Path):
    from nutmeg.plotting.validation import save_page

    save_page(fig, path)


def _write_rows(path: Path, header: Sequence[str], rows: Iterable[Sequence[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def _grid_shape(n: int) -> tuple[int, int]:
    if n <= 3:
        return 1, n
    if n == 4:
        return 2, 2
    return int(math.ceil(n / 3)), 3


def _shade(ax, a: float, b: float) -> None:
    from nutmeg.plotting import theme_colors

    ax.axvspan(a, b, color=theme_colors()["ink"], alpha=0.07, lw=0)


def _plot_line_panels(samples, lines, path: Path, csv_path: Path, title: str, ratio: bool) -> None:
    import matplotlib.ticker as mticker

    from nutmeg.plotting import validation as vs

    styles = _styles(samples)
    nrow, ncol = _grid_shape(len(lines))
    rows_out = []
    subtitle = "zoom on each line; shaded = peak window; combinations per event per GeV"
    if ratio:
        subtitle = vs.reference_subtitle(samples[0][0], subtitle)
    with vs.validation_style():
        fig, rect = vs.new_page(title, subtitle=subtitle, styles=styles)
        grid = vs.panel_grid(fig, rect, nrow, ncol, ratio=ratio, hspace=0.45 if ratio else 0.55, wspace=0.30,
                             main_height=2.4)
        flat = [p for row in grid for p in row]
        for panel, ln in zip(flat, lines):
            ax = panel.main
            edges = line_bins(ln)
            ref = None
            models = []
            dmax = 0.0
            for i, (label, table) in enumerate(samples):
                v, w, W = _env_values(table, ln)
                d, e = _hist_density(v, w, edges, W)
                dmax = max(dmax, float(np.nanmax(d)) if d.size else 0.0)
                vs.draw_hist(ax, edges, d, styles[i])
                if i == 0:
                    ref = (d, e)
                else:
                    models.append((styles[i], d))
                rows_out += [[ln, label, a, b, dv, ev] for a, b, dv, ev in zip(edges[:-1], edges[1:], d, e)]
            a, b = LINE_REGIONS[ln]["peak"]
            _shade(ax, a, b)
            if dmax > 0:
                ax.set_yscale("log")
                ax.yaxis.set_minor_formatter(mticker.NullFormatter())
            else:
                vs.empty_panel(ax, "no combinations")
            vs.panel_title(ax, LINE_LABELS[ln])
            ax.set_ylabel("per event / GeV")
            ax.set_xlim(edges[0], edges[-1])
            ax.grid(False, axis="x")
            if ratio and ref is not None:
                vs.draw_ratio(panel.ratio, edges, ref[0], ref[1], models)
                _shade(panel.ratio, a, b)
                panel.ratio.set_xlabel(MASS_LABEL)
            else:
                ax.set_xlabel(MASS_LABEL)
        for panel in flat[len(lines):]:
            panel.main.set_axis_off()
            if panel.ratio is not None:
                panel.ratio.set_axis_off()
        _save(fig, path)
    _write_rows(csv_path, ["line", "sample", "m_lo_GeV", "m_hi_GeV", "density_per_event_per_GeV", "stat_err"], rows_out)


def _dot_rows(ax, values, styles, lines, *, ref_line: float | None, band: tuple[float, float] | None, xlabel: str,
              log: bool = False) -> None:
    """Horizontal dot plot: one row per line, one marker per model with its 95 % interval."""
    from nutmeg.plotting import theme_colors

    ink = theme_colors()["ink"]
    n = len(styles) - 1
    for k, style in enumerate(styles[1:], start=1):
        off = (k - 1 - (n - 1) / 2) * min(0.18, 0.7 / max(n, 1))
        for y, ln in enumerate(lines):
            item = values.get(style.label, {}).get(ln)
            if not item:
                continue
            p, lo, hi = item
            if not np.isfinite(p):
                continue
            xerr = [[max(p - lo, 0.0)], [max(hi - p, 0.0)]] if np.isfinite(lo) and np.isfinite(hi) else None
            ax.errorbar([p], [y + off], xerr=xerr, fmt=style.marker, ms=3.6, color=style.color, lw=1.0, capsize=0)
    if ref_line is not None:
        ax.axvline(ref_line, color=ink, lw=0.9)
    if band is not None:
        ax.axvspan(*band, color=ink, alpha=0.06, lw=0)
    if log:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_yticks(range(len(lines)))
    ax.set_ylim(len(lines) - 0.5, -0.5)
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")


def _plot_yields(stats: Mapping[str, Mapping[str, Any]], labels: Sequence[str], path: Path, csv_path: Path) -> None:
    from nutmeg.plotting import validation as vs

    lines = list(FINE_LINES)
    styles = vs.series_styles(list(labels))
    rows = []
    for label in labels[1:]:
        for ln in lines:
            s = stats.get(label, {}).get(ln)
            if s:
                rows.append([label, ln, s["point"]["yield_"], *s["ci95"]["yield_"], s["point"]["contrast"], *s["ci95"]["contrast"],
                             s["point"]["leak"], *s["ci95"]["leak"], s["ref_peak_per_1k"], s["peak_per_1k"],
                             s["ref_peak_combinations"], s["peak_combinations"]])
    with vs.validation_style():
        fig, rect = vs.new_page("Narrow lines: yield, contrast and leak",
                                subtitle=f"sample / {labels[0]} with 95 % row-bootstrap intervals; band = within 10 %",
                                styles=styles)
        left, bottom, right, top = rect
        grid = fig.add_gridspec(1, 3, left=left + 1.9 / fig.get_size_inches()[0], right=right, bottom=bottom, top=top, wspace=0.10)
        for k, (metric, name) in enumerate((("yield_", "yield"), ("contrast", "contrast"), ("leak", "leak (side excess / ref. peak)"))):
            ax = fig.add_subplot(grid[0, k])
            values = {label: {ln: (s["point"][metric], *s["ci95"][metric]) for ln, s in stats.get(label, {}).items()} for label in labels[1:]}
            _dot_rows(ax, values, styles, lines, ref_line=0.0 if metric == "leak" else 1.0,
                      band=None if metric == "leak" else (0.9, 1.1), xlabel=name, log=metric == "contrast")
            if k == 0:
                ax.set_yticklabels([LINE_LABELS[ln] for ln in lines])
            else:
                ax.tick_params(labelleft=False)
        _save(fig, path)
    _write_rows(csv_path, ["sample", "line", "yield", "yield_lo", "yield_hi", "contrast", "contrast_lo", "contrast_hi", "leak",
                           "leak_lo", "leak_hi", "ref_peak_per_1k_events", "peak_per_1k_events", "ref_peak_combinations",
                           "peak_combinations"], rows)


def _lepton_hist(table, key, edges, logx):
    v = np.asarray(table[key], np.float64).reshape(-1)
    w = np.asarray(table.get("sample_weight", np.ones(len(v))), np.float64).reshape(-1)
    w = w if w.shape == v.shape else np.ones(len(v))
    ok = np.isfinite(v)
    total = float(w.sum())
    if logx:
        h, _ = np.histogram(np.log10(np.clip(v[ok], 1e-30, None)), np.log10(edges), weights=w[ok])
        h2, _ = np.histogram(np.log10(np.clip(v[ok], 1e-30, None)), np.log10(edges), weights=w[ok] ** 2)
        width = np.diff(np.log10(edges))
        return h / (total * width), np.sqrt(h2) / (total * width)
    return _hist_density(v[ok], w[ok], edges, total)


def _plot_lepton(samples, lstats, path: Path, csv_path: Path) -> None:
    from nutmeg.plotting import theme_colors
    from nutmeg.plotting import validation as vs

    ink = theme_colors()["ink"]
    styles = _styles(samples)
    panels = (("W_leptonic", np.arange(0.85, 2.2001, 0.01), r"$W$ from the lepton [GeV]", False),
              ("Q2", np.arange(0.0, 0.3001, 0.005), r"$Q^2$ [GeV$^2$]", False),
              ("Q2", np.logspace(-4, math.log10(5.0), 61), r"$Q^2$ [GeV$^2$] (log scale)", True))
    rows = []
    with vs.validation_style():
        fig, rect = vs.new_page("Lepton-side sharp structure: $W$ windows and low $Q^2$",
                                subtitle=vs.reference_subtitle(samples[0][0], "shaded = QE / dip / $\\Delta$ / 2nd dip / 2nd windows"),
                                styles=styles)
        grid = vs.panel_grid(fig, rect, 2, 2, ratio=True, hspace=0.42, wspace=0.26, main_height=2.4)
        flat = [p for row in grid for p in row]
        for panel, (key, edges, xl, logx) in zip(flat, panels):
            ax, rax = panel.main, panel.ratio
            ref = None
            models = []
            for i, (label, table) in enumerate(samples):
                if key not in table:
                    continue
                d, e = _lepton_hist(table, key, edges, logx)
                vs.draw_hist(ax, edges, d, styles[i])
                if i == 0:
                    ref = (d, e)
                else:
                    models.append((styles[i], d))
                rows += [[key + (" (log)" if logx else ""), label, a, b, dv, ev] for a, b, dv, ev in zip(edges[:-1], edges[1:], d, e)]
            if ref is not None:
                vs.draw_ratio(rax, edges, ref[0], ref[1], models)
            if key == "W_leptonic":
                for name, (a, b) in LEP_WINDOWS.items():
                    _shade(ax, a, b)
                    _shade(rax, a, b)
                    ax.text(0.5 * (a + b), 1.0, {"qe": "QE", "dip": "dip", "delta": r"$\Delta$", "side2": "2nd dip", "second": "2nd"}[name],
                            transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8.5, color=ink)
            else:
                for t in Q2_THRESHOLDS:
                    for a_ in (ax, rax):
                        a_.axvline(t, color=ink, lw=0.7, ls=":")
            if logx:
                ax.set_xscale("log")
                ax.set_ylabel("per event / decade")
            else:
                ax.set_ylabel("per event / unit")
            ax.set_xlim(edges[0], edges[-1])
            ax.grid(False, axis="x")
            rax.set_xlabel(xl)
        # metric panel
        mpanel = flat[3]
        mpanel.ratio.set_axis_off()
        ax = mpanel.main
        names = [f"contrast {n}" for n, _, _ in LEP_CONTRASTS] + [f"P(Q2<{t:g})" for t in Q2_THRESHOLDS]
        values = {}
        for label, s in lstats.items():
            values[label] = {nm: (s["point"][nm], *s["ci95"][nm]) for nm in names}
            rows += [["metric", label, nm, "", s["point"][nm], f"{s['ci95'][nm][0]}|{s['ci95'][nm][1]}"] for nm in names]
        _dot_rows(ax, values, styles, names, ref_line=1.0, band=(0.97, 1.03), xlabel=f"sample / {samples[0][0]} (95 % CI)")
        ax.set_yticklabels([n.replace("contrast W_Delta", r"contrast $W_\Delta$").replace("contrast W_QE", r"contrast $W_{QE}$")
                            .replace("contrast W_2nd", r"contrast $W_{2nd}$").replace("P(Q2<", r"P($Q^2$<") for n in names])
        ax.yaxis.tick_right()
        pos = ax.get_position()
        ax.set_position([pos.x0, pos.y0, pos.width - 1.25 / fig.get_size_inches()[0], pos.height])
        vs.panel_title(ax, "window contrasts and low-$Q^2$ fractions")
        _save(fig, path)
    _write_rows(csv_path, ["observable", "sample", "lo_or_metric", "hi", "density_or_ratio", "stat_err_or_ci95"], rows)


def _plot_misfit(misfit: Mapping[str, Any], floor: Mapping[str, Any], labels: Sequence[str], path: Path, csv_path: Path) -> None:
    from nutmeg.plotting import theme_colors
    from nutmeg.plotting import validation as vs

    ink = theme_colors()["ink"]
    styles = vs.series_styles(list(labels))
    rows = []
    with vs.validation_style():
        fig, rect = vs.new_page("Line-free general misfit",
                                subtitle="excess-mass spectra of every species pair / light triple vs the reference; "
                                         "event-clustered variances; dashed = reference even-vs-odd noise floor",
                                styles=styles)
        grid = vs.panel_grid(fig, rect, 1, 2, wspace=0.22)
        for panel, (group, title) in zip(grid[0], (("fsx_pair", "particle pairs (all non-ion final-state)"), ("fsx_trip", "light triples"))):
            ax = panel.main
            n = len(labels) - 1
            w = 0.8 / max(n, 1)
            for i, style in enumerate(styles[1:], start=1):
                m = misfit.get(style.label, {}).get(group)
                if not m:
                    continue
                ys = [m[r]["sum_zpos2"] for r in RESOLUTIONS]
                ax.bar([j + (i - 1 - (n - 1) / 2) * w for j in range(len(RESOLUTIONS))], ys, width=w, color=style.color, alpha=0.92)
                rows += [[style.label, group, r, m[r]["sum_zpos2"], m[r]["families"]] for r in RESOLUTIONS]
            f = floor.get(group)
            if f:
                ys = [f[r]["sum_zpos2"] for r in RESOLUTIONS]
                for j, y in enumerate(ys):
                    ax.plot([j - 0.45, j + 0.45], [y, y], color=ink, lw=1.6, ls=(0, (4.2, 1.7)))
                rows += [[f"floor ({labels[0]} even vs odd)", group, r, f[r]["sum_zpos2"], f[r]["families"]] for r in RESOLUTIONS]
            ax.set_xticks(range(len(RESOLUTIONS)))
            ax.set_xticklabels([r.replace("MeV", " MeV") for r in RESOLUTIONS])
            ax.set_xlabel("bin width")
            ax.set_ylabel(r"misfit $\sum z_+^2$")
            ax.set_yscale("symlog", linthresh=1.0)
            ax.grid(False, axis="x")
            vs.panel_title(ax, title)
        _save(fig, path)
    _write_rows(csv_path, ["sample", "kind", "resolution", "sum_zpos2", "families_ndf_ge_5"], rows)


def _plot_worst(samples, misfit, hists, path: Path, csv_path: Path, n_show: int = 6) -> None:
    from nutmeg.plotting import validation as vs

    label1 = samples[1][0]
    picks = []
    for group, k in (("fsx_pair", 2), ("fsx_trip", 3)):
        m = misfit.get(label1, {}).get(group, {}).get("8MeV")
        if m:
            picks += [(z, group, k, code) for code, _c2n, _ndf, z in m["worst"][:n_show]]
    picks = sorted(picks, key=lambda t: -t[0])[:n_show]
    if not picks:
        return
    styles = _styles(samples)
    rows = []
    m8 = MERGE[RESOLUTIONS.index("8MeV")]
    edges = np.arange(0, N_QBINS // m8 + 1) * Q_BIN * m8
    with vs.validation_style():
        fig, rect = vs.new_page(f"Worst-fitting families at 8 MeV ({label1} vs {samples[0][0]})",
                                subtitle=vs.reference_subtitle(samples[0][0], "excess mass Q = m - sum of rest masses; "
                                                               "event-clustered errors; ratio in 32 MeV bins"),
                                styles=styles)
        grid = vs.panel_grid(fig, rect, 2, 3, ratio=True, hspace=0.48, wspace=0.30, main_height=2.4)
        flat = [p for row in grid for p in row]
        for panel, (z, group, k, code) in zip(flat, picks):
            ax = panel.main
            ref = None
            models = []
            top = 0.1
            for i, (label, _t) in enumerate(samples):
                h = hists[label][group]
                if h is None:
                    continue
                idx = np.searchsorted(h[0], code)
                if idx >= len(h[0]) or h[0][idx] != code:
                    continue
                d = h[1]["8MeV"][0][idx] / h[2] / (Q_BIN * m8)
                e = np.sqrt(h[1]["8MeV"][1][idx]) / h[2] / (Q_BIN * m8)
                hi = np.nonzero(d > 0)[0]
                top = max(top, float(edges[min(len(edges) - 1, (hi.max() + 2) if hi.size else len(edges) - 1)]))
                vs.draw_hist(ax, edges, d, styles[i])
                if i == 0:
                    ref = (d, e)
                else:
                    models.append((styles[i], d))
                rows += [[family_name(code, k), label, a, b, v] for a, b, v in zip(edges[:-1], edges[1:], d)]
            ax.set_xlim(0, min(Q_MAX, top))
            ax.grid(False, axis="x")
            vs.panel_title(ax, f"{family_tex(code, k)}   $z = {z:.0f}$")
            ax.set_ylabel("per event / GeV")
            if ref is not None:
                vs.draw_ratio(panel.ratio, edges, ref[0], ref[1], models, max_bins=64)
            panel.ratio.set_xlabel("excess mass $Q$ [GeV]")
        for panel in flat[len(picks):]:
            panel.main.set_axis_off()
            panel.ratio.set_axis_off()
        _save(fig, path)
    _write_rows(csv_path, ["family", "sample", "Q_lo_GeV", "Q_hi_GeV", "density_per_event_per_GeV"], rows)


# ------------------------------------------------------------------------- line excess, line rate vs W, spectra
def _side_scale(line: str) -> float:
    """Peak-window width over the summed sideband width: the flat-background scale of the sideband count."""
    R = LINE_REGIONS[line]
    (a, b), (s1, s2), (s3, s4) = R["peak"], R["side_lo"], R["side_hi"]
    return (b - a) / max((s2 - s1) + (s4 - s3), 1e-12)


def _event_excess(table: Mapping[str, np.ndarray], line: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    c = np.asarray(table[f"fsl_{line}"], np.float64)
    peak, side = c[:, 0], c[:, 1] + c[:, 2]
    return peak, side, peak - _side_scale(line) * side


def line_excess_stats(ref: Mapping[str, np.ndarray], other: Mapping[str, np.ndarray], line: str, *, n_boot: int = 1000,
                      seed: int = 64) -> dict[str, Any]:
    """Sideband-subtracted signal excess S = r_peak - k r_side (k = peak width / sideband width, flat background) per
    event, sample / reference with a Poisson(1) row-bootstrap 95 % interval (as line_stats)."""
    rng = np.random.default_rng(seed)
    ct, cm = np.asarray(ref[f"fsl_{line}"], np.float64), np.asarray(other[f"fsl_{line}"], np.float64)
    wt, wm = _weights(ref), _weights(other)
    k = _side_scale(line)
    pt, st = _rates(ct, wt)
    pm, sm = _rates(cm, wm)
    s_ref, s_mod = pt - k * st, pm - k * sm
    btp, bts = _boot_rates(ct, wt, rng, n_boot)
    bmp, bms = _boot_rates(cm, wm, rng, n_boot)
    with np.errstate(divide="ignore", invalid="ignore"):
        boots = (bmp - k * bms) / (btp - k * bts)
    boots = boots[np.isfinite(boots)]
    ci = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))) if boots.size >= 20 else (float("nan"), float("nan"))
    ref_boot = btp - k * bts
    ref_sig = float(np.mean(ref_boot) / np.std(ref_boot)) if ref_boot.size > 1 and np.std(ref_boot) > 0 else float("nan")
    return dict(point=dict(excess=s_mod / s_ref if s_ref > 0 else float("nan")), ci95=dict(excess=ci), side_scale=k,
                ref_excess_per_1k=1e3 * s_ref, excess_per_1k=1e3 * s_mod, ref_excess_significance=ref_sig)


def _plot_excess(samples, lstats, xstats, path: Path, csv_path: Path) -> None:
    from nutmeg.plotting import theme_colors
    from nutmeg.plotting import validation as vs

    ink = theme_colors()["ink"]
    labels = [label for label, _t in samples]
    styles = vs.series_styles(labels)
    lines = list(FINE_LINES)
    rows = []
    for label in labels[1:]:
        for ln in lines:
            s, x = lstats[label][ln], xstats[label][ln]
            rows.append([label, ln, s["point"]["yield_"], *s["ci95"]["yield_"], x["point"]["excess"], *x["ci95"]["excess"],
                         x["ref_excess_per_1k"], x["excess_per_1k"], x["side_scale"], x["ref_excess_significance"]])
    with vs.validation_style():
        fig, rect = vs.new_page("Narrow lines: peak-window yield vs sideband-subtracted excess",
                                subtitle=f"sample / {labels[0]} with 95 % row-bootstrap intervals; excess = peak - "
                                         "(peak width / sideband width) x sideband, per event",
                                styles=styles)
        left, bottom, right, top = rect
        grid = fig.add_gridspec(1, 3, left=left + 1.9 / fig.get_size_inches()[0], right=right, bottom=bottom, top=top, wspace=0.10,
                                width_ratios=(1, 1, 1.1))
        ax0 = fig.add_subplot(grid[0, 0])
        _dot_rows(ax0, {lb: {ln: (s["point"]["yield_"], *s["ci95"]["yield_"]) for ln, s in lstats[lb].items()} for lb in labels[1:]},
                  styles, lines, ref_line=1.0, band=(0.9, 1.1), xlabel="peak-window yield")
        ax0.set_yticklabels([LINE_LABELS[ln] for ln in lines])
        ax1 = fig.add_subplot(grid[0, 1], sharey=ax0)
        _dot_rows(ax1, {lb: {ln: (x["point"]["excess"], *x["ci95"]["excess"]) for ln, x in xstats[lb].items()} for lb in labels[1:]},
                  styles, lines, ref_line=1.0, band=(0.9, 1.1), xlabel="sideband-subtracted excess")
        ax1.tick_params(labelleft=False)
        lo, hi = ax0.get_xlim()
        lo1, hi1 = ax1.get_xlim()
        common = (max(min(lo, lo1), -0.5), min(max(hi, hi1), 3.0))
        ax0.set_xlim(*common)
        ax1.set_xlim(*common)
        ax2 = fig.add_subplot(grid[0, 2], sharey=ax0)
        ax2.tick_params(labelleft=False)
        ref_vals = [xstats[labels[1]][ln]["ref_excess_per_1k"] for ln in lines]
        for y, v in enumerate(ref_vals):
            if np.isfinite(v) and v > 0:
                ax2.plot([v], [y], marker="o", ms=6.5, mfc="white", mec=ink, mew=1.3, ls="none")
        n = len(styles) - 1
        for k, style in enumerate(styles[1:], start=1):
            off = (k - 1 - (n - 1) / 2) * min(0.18, 0.7 / max(n, 1))
            for y, ln in enumerate(lines):
                v = xstats[style.label][ln]["excess_per_1k"]
                if np.isfinite(v) and v > 0:
                    ax2.plot([v], [y + off], marker=style.marker, ms=3.6, color=style.color, ls="none")
        ax2.set_xscale("log")
        ax2.set_xlabel("excess per 1000 events (open = reference)")
        ax2.grid(True, axis="x")
        ax2.grid(False, axis="y")
        _save(fig, path)
    _write_rows(csv_path, ["sample", "line", "yield", "yield_lo", "yield_hi", "excess_ratio", "excess_ratio_lo", "excess_ratio_hi",
                           "ref_excess_per_1k_events", "excess_per_1k_events", "side_scale", "ref_excess_significance"], rows)


def _w_edges(ref: Mapping[str, np.ndarray]) -> np.ndarray | None:
    if "W_leptonic" not in ref:
        return None
    W = np.asarray(ref["W_leptonic"], np.float64).reshape(-1)
    W = W[np.isfinite(W)]
    if W.size < 10:
        return None
    lo = math.floor(float(np.percentile(W, 0.5)) / 0.05) * 0.05
    hi = math.ceil(float(np.percentile(W, 99.5)) / 0.05) * 0.05
    n = int(np.clip(round((hi - lo) / 0.1), 8, 36))
    return np.linspace(lo, hi, n + 1)


def line_rate_vs_w(table: Mapping[str, np.ndarray], line: str, edges: np.ndarray) -> dict[str, np.ndarray]:
    """Per W (lepton) bin: events, peak / side / sideband-subtracted excess combinations per event, with event-level
    (clustered) errors."""
    W = np.asarray(table["W_leptonic"], np.float64).reshape(-1)
    w = _weights(table)
    peak, side, exc = _event_excess(table, line)
    ok = np.isfinite(W) & (w > 0)
    b = np.digitize(W[ok], edges) - 1
    inside = (b >= 0) & (b < len(edges) - 1)
    b, ww = b[inside], w[ok][inside]
    nb = len(edges) - 1
    W_sum = np.bincount(b, weights=ww, minlength=nb)
    out: dict[str, np.ndarray] = {"weight_sum": W_sum, "events": np.bincount(b, minlength=nb).astype(np.float64)}
    for name, vals in (("peak", peak), ("side", side), ("excess", exc)):
        v = vals[ok][inside]
        s = np.bincount(b, weights=ww * v, minlength=nb)
        s2 = np.bincount(b, weights=(ww * v) ** 2, minlength=nb)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[name] = np.where(W_sum > 0, s / W_sum, np.nan)
            out[f"{name}_err"] = np.where(W_sum > 0, np.sqrt(s2) / W_sum, np.nan)
    return out


def _plot_rate_vs_w(samples, path: Path, csv_path: Path) -> bool:
    from nutmeg.plotting import validation as vs

    edges = _w_edges(samples[0][1])
    if edges is None or any("W_leptonic" not in t for _l, t in samples):
        return False
    styles = _styles(samples)
    centers = 0.5 * (edges[1:] + edges[:-1])
    rows = []
    with vs.validation_style():
        fig, rect = vs.new_page("Narrow-line excess per event vs $W$",
                                subtitle=vs.reference_subtitle(samples[0][0], "sideband-subtracted combinations per event in "
                                                               "each W (lepton) bin; event-level errors"),
                                styles=styles)
        nrow, ncol = _grid_shape(len(RATE_VS_W_LINES))
        grid = vs.panel_grid(fig, rect, nrow, ncol, ratio=True, hspace=0.45, wspace=0.30, main_height=2.4)
        flat = [p for row in grid for p in row]
        for panel, ln in zip(flat, RATE_VS_W_LINES):
            curves = [line_rate_vs_w(t, ln, edges) for _l, t in samples]
            for style, c in zip(styles, curves):
                vs.draw_profile(panel.main, centers, c["excess"], c["excess_err"], style)
            for (label, _t), c in zip(samples, curves):
                for i in range(len(centers)):
                    rows.append([ln, label, edges[i], edges[i + 1], c["events"][i], c["weight_sum"][i], c["peak"][i], c["peak_err"][i],
                                 c["side"][i], c["side_err"][i], c["excess"][i], c["excess_err"][i]])
            vs.panel_title(panel.main, LINE_LABELS[ln])
            panel.main.set_ylabel("excess / event")
            panel.main.grid(False, axis="x")
            panel.main.set_xlim(edges[0], edges[-1])
            vs.draw_ratio_points(panel.ratio, centers, curves[0]["excess"], curves[0]["excess_err"],
                                 [(s, c["excess"], c["excess_err"]) for s, c in zip(styles[1:], curves[1:])])
            panel.ratio.set_xlabel(r"$W$ from the lepton [GeV]")
        for panel in flat[len(RATE_VS_W_LINES):]:
            panel.main.set_axis_off()
            panel.ratio.set_axis_off()
        _save(fig, path)
    _write_rows(csv_path, ["line", "sample", "W_lo_GeV", "W_hi_GeV", "events", "weight_sum", "peak_per_event", "peak_err",
                           "side_per_event", "side_err", "excess_per_event", "excess_err"], rows)
    return True


def _family_offsets(combos: Sequence[Sequence[int]]) -> tuple[int, dict[int, float]]:
    k = len(combos[0])
    offsets: dict[int, float] = {}
    for combo in combos:
        key = int(key_of(code_ids(np.asarray(combo))[None])[0])
        offsets[key] = float(sum(PDG_MASS.get(int(c), 0.0) for c in combo))
    return k, offsets


def family_spectrum(table: Mapping[str, np.ndarray], combos: Sequence[Sequence[int]], edges: np.ndarray):
    """Invariant-mass density m = Q + sum of PDG rest masses (exact for on-shell particles) of a family (union of species
    combinations): (density per event per GeV, event-clustered error, raw entries)."""
    k, offsets = _family_offsets(combos)
    rr = ragged_rows(table, "fsx_pair" if k == 2 else "fsx_trip")
    nb = len(edges) - 1
    if rr is None:
        return None
    row, code, q = rr
    keys = np.fromiter(offsets, dtype=np.int64)
    sel = np.isin(code, keys)
    row, code, q = row[sel], code[sel], np.asarray(q[sel], np.float64)
    off = np.zeros(len(code))
    for key, o in offsets.items():
        off[code == key] = o
    m = q + off
    b = np.searchsorted(edges, m, side="right") - 1
    inside = (b >= 0) & (b < nb)
    row, b = row[inside], b[inside]
    w = _weights(table)
    total = max(float(w.sum()), 1e-300)
    hw = np.bincount(b, weights=w[row], minlength=nb)
    hn = np.bincount(b, minlength=nb)
    u, cnt = np.unique(row.astype(np.int64) * nb + b, return_counts=True)
    hv = np.bincount(u % nb, weights=(cnt * w[u // nb]) ** 2, minlength=nb)
    width = np.diff(edges)
    return hw / (total * width), np.sqrt(hv) / (total * width), hn


def _family_edges(combos, ref_table, binning_merge: int, fine: bool) -> np.ndarray:
    _k, offsets = _family_offsets(combos)
    lo = min(offsets.values())
    step = Q_BIN * binning_merge
    hi = lo + (SPECTRUM_FINE_WINDOW if fine else Q_MAX)
    if not fine:
        spec = family_spectrum(ref_table, combos, np.arange(lo, lo + Q_MAX + 1e-9, Q_BIN * 4))
        if spec is not None:
            d = spec[0]
            cum = np.cumsum(d)
            if cum[-1] > 0:
                q995 = lo + (np.searchsorted(cum, 0.995 * cum[-1]) + 1) * Q_BIN * 4
                hi = min(hi, max(lo + 0.3, q995))
    n = max(1, int(round((hi - lo) / step)))
    return lo + np.arange(n + 1) * step


def _plot_family_spectra(samples, page: str, binning: str, merge: int, path: Path, csv_path: Path) -> bool:
    from nutmeg.plotting import theme_colors
    from nutmeg.plotting import validation as vs

    muted = theme_colors()["muted"]
    families = SPECTRUM_FAMILIES[page]
    styles = _styles(samples)
    fine = binning == "fine"
    rows = []
    drew_any = False
    title = {"photons": "Photon and light-meson families", "hadrons": "Pion-nucleon and nucleon-nucleon families"}[page]
    width_mev = int(round(Q_BIN * merge * 1000))
    with vs.validation_style():
        fig, rect = vs.new_page(f"{title}: invariant mass, {width_mev} MeV bins",
                                subtitle=vs.reference_subtitle(samples[0][0], "all combinations per event; m = Q + sum of "
                                                               "PDG masses; dotted = PDG masses" + ("; ratio in 8 MeV bins" if fine else "")),
                                styles=styles)
        nrow, ncol = _grid_shape(len(families))
        grid = vs.panel_grid(fig, rect, nrow, ncol, ratio=True, hspace=0.45, wspace=0.30, main_height=2.4)
        flat = [p for row in grid for p in row]
        for panel, (key, label, combos) in zip(flat, families):
            edges = _family_edges(combos, samples[0][1], merge, fine)
            specs = [family_spectrum(t, combos, edges) for _l, t in samples]
            if specs[0] is None or not np.any(specs[0][2] > 0):
                vs.panel_title(panel.main, label)
                vs.empty_panel(panel.main, "no reference combinations")
                panel.ratio.set_axis_off()
                continue
            drew_any = True
            for style, spec in zip(styles, specs):
                if spec is not None:
                    vs.draw_hist(panel.main, edges, spec[0], style)
            for (lab, _t), spec in zip(samples, specs):
                if spec is None:
                    continue
                rows += [[key, lab, binning, a, b, d, e, int(n)] for a, b, d, e, n in zip(edges[:-1], edges[1:], *spec)]
            if fine:
                panel.main.set_yscale("log")
            else:
                panel.main.set_ylim(bottom=0.0)
            for name in SPECTRUM_MARKS.get(key, ()):
                mass = REFERENCE_MASSES[name]
                if edges[0] < mass < edges[-1]:
                    panel.main.axvline(mass, color=muted, lw=0.6, ls=":", zorder=0)
                    panel.main.text(mass, 0.97, name + " ", transform=panel.main.get_xaxis_transform(), ha="right", va="top",
                                    rotation=90, fontsize=7.5, color=muted)
            vs.panel_title(panel.main, label)
            panel.main.set_ylabel("per event / GeV")
            panel.main.set_xlim(edges[0], edges[-1])
            panel.main.grid(False, axis="x")
            vs.draw_ratio(panel.ratio, edges, specs[0][0], specs[0][1], [(s, sp[0]) for s, sp in zip(styles[1:], specs[1:]) if sp is not None],
                          max_bins=100 if fine else None)
            panel.ratio.set_xlabel(MASS_LABEL)
        for panel in flat[len(families):]:
            panel.main.set_axis_off()
            panel.ratio.set_axis_off()
        if drew_any:
            _save(fig, path)
    if not drew_any:
        return False
    _write_rows(csv_path, ["family", "sample", "binning", "m_lo_GeV", "m_hi_GeV", "density_per_event_per_GeV", "stat_err_clustered",
                           "entries"], rows)
    return True


# --------------------------------------------------------------------------------------------- entry point
def write_fine_structure_plots(samples: Sequence[tuple[str, Mapping[str, np.ndarray]]], output_dir: str | Path, *,
                               kind_prefix: str = "", n_boot: int = 1000,
                               keep_pngs: bool | None = None) -> list[dict[str, Any]]:
    """Render the fine-structure pages for samples [(label, table), ...] (first = reference). Returns manifest rows.
    Writes vector PDF pages (and optional PNGs when keep_pngs=True) under plots/fine_structure/,
    plot_data/fine_structure/*.csv and fine_structure_summary.json / .md."""
    from contextlib import nullcontext

    from nutmeg.plotting.validation import page_output_mode

    ctx = nullcontext() if keep_pngs is None else page_output_mode(pdf=True, png=bool(keep_pngs))
    with ctx:
        return _write_fine_structure_plots_impl(samples, output_dir, kind_prefix=kind_prefix, n_boot=n_boot)


def _write_fine_structure_plots_impl(samples: Sequence[tuple[str, Mapping[str, np.ndarray]]], output_dir: str | Path, *,
                                     kind_prefix: str = "", n_boot: int = 1000) -> list[dict[str, Any]]:
    output = Path(output_dir)
    samples = [(str(label), table) for label, table in samples]
    if len(samples) < 2:
        return []
    missing = [label for label, table in samples if not has_columns(table)]
    if missing:
        note = ("Fine-structure pages skipped: the observable tables of " + ", ".join(missing) + " predate the fine-structure "
                "columns (reused caches). Rerun without cache reuse (--force-cache) to get them.\n")
        (output / "fine_structure_summary.md").write_text("## Fine structure\n\n" + note, encoding="utf-8")
        return []
    labels = [label for label, _ in samples]
    ref_label, ref = samples[0]
    plot_dir, data_dir = output / "plots" / "fine_structure", output / "plot_data" / "fine_structure"
    pre = f"{kind_prefix}_" if kind_prefix else ""
    manifest: list[dict[str, Any]] = []

    def add(stem: str, kind: str, observable: str) -> None:
        manifest.append(dict(plot=f"plots/fine_structure/{stem}.png", data=f"plot_data/fine_structure/{stem}.csv",
                             kind=f"{pre}fine_structure_{kind}", observable=observable))

    lstats = {label: {ln: line_stats(ref, table, ln, n_boot=n_boot) for ln in FINE_LINES} for label, table in samples[1:]}
    lep = {label: lepton_stats(ref, table, n_boot=n_boot) for label, table in samples[1:]}
    hists = {label: {g: family_histograms(table, g) for g in RAGGED_GROUPS} for label, table in samples}
    n_ref = np.asarray(ref["fs_overflow"]).shape[0]
    even = np.zeros(n_ref, bool)
    even[0::2] = True
    floor = {}
    for g in RAGGED_GROUPS:
        he, ho = family_histograms(ref, g, rows=even), family_histograms(ref, g, rows=~even)
        if he is not None and ho is not None:
            floor[g] = misfit_summary(chi2_by_family(he, ho))
    misfit = {}
    for label, _t in samples[1:]:
        misfit[label] = {}
        for g in RAGGED_GROUPS:
            if hists[label][g] is not None and hists[ref_label][g] is not None:
                misfit[label][g] = misfit_summary(chi2_by_family(hists[label][g], hists[ref_label][g]))
    xstats = {label: {ln: line_excess_stats(ref, table, ln, n_boot=n_boot) for ln in FINE_LINES} for label, table in samples[1:]}
    _plot_line_panels(samples, LINE_GROUPS["two_body"], plot_dir / "01_two_body_lines.png", data_dir / "01_two_body_lines.csv",
                      "Two-body lines", ratio=True)
    add("01_two_body_lines", "two_body_lines", "pair_masses")
    _plot_line_panels(samples, LINE_GROUPS["multi_body"], plot_dir / "02_multi_body_lines.png", data_dir / "02_multi_body_lines.csv",
                      "Multi-body lines", ratio=False)
    add("02_multi_body_lines", "multi_body_lines", "multi_body_masses")
    _plot_line_panels(samples, LINE_GROUPS["nested"], plot_dir / "03_nested_lines.png", data_dir / "03_nested_lines.csv",
                      r"Nested lines: final-state $\pi^0$ vs $\pi^0$ rebuilt from two photons", ratio=True)
    add("03_nested_lines", "nested_lines", "nested_masses")
    _plot_yields(lstats, labels, plot_dir / "04_line_yields.png", data_dir / "04_line_yields.csv")
    add("04_line_yields", "line_yields", "line_yield_contrast_leak")
    if any(v is not None for v in lep.values()):
        _plot_lepton(samples, {k: v for k, v in lep.items() if v is not None}, plot_dir / "05_lepton_windows.png",
                     data_dir / "05_lepton_windows.csv")
        add("05_lepton_windows", "lepton_windows", "W_leptonic_Q2")
    if any(misfit.values()):
        _plot_misfit(misfit, floor, labels, plot_dir / "06_general_misfit.png", data_dir / "06_general_misfit.csv")
        add("06_general_misfit", "general_misfit", "excess_mass_families")
        _plot_worst(samples, misfit, hists, plot_dir / "07_worst_families.png", data_dir / "07_worst_families.csv")
        if (plot_dir / "07_worst_families.png").exists() or (plot_dir / "07_worst_families.pdf").exists():
            add("07_worst_families", "worst_families", "excess_mass_families")
    if _plot_rate_vs_w(samples, plot_dir / "08_line_rate_vs_W.png", data_dir / "08_line_rate_vs_W.csv"):
        add("08_line_rate_vs_W", "line_rate_vs_W", "line_excess_vs_W_leptonic")
    _plot_excess(samples, lstats, xstats, plot_dir / "09_line_excess.png", data_dir / "09_line_excess.csv")
    add("09_line_excess", "line_excess", "line_sideband_subtracted_excess")
    number = 10
    for page in SPECTRUM_FAMILIES:
        for binning, merge in SPECTRUM_BINNINGS:
            stem = f"{number:02d}_family_spectra_{page}_{binning}"
            if _plot_family_spectra(samples, page, binning, merge, plot_dir / f"{stem}.png", data_dir / f"{stem}.csv"):
                add(stem, f"family_spectra_{binning}", f"invariant_mass_{page}")
            number += 1
    # per-family misfit table and summaries
    fam_rows = []
    for label, groups in misfit.items():
        for g, per_res in groups.items():
            k = 2 if g == "fsx_pair" else 3
            for res, m in per_res.items():
                fam_rows += [[label, g, res, family_name(code, k), c2n, ndf, z] for code, c2n, ndf, z in m["worst"]]
    _write_rows(data_dir / "misfit_worst_families.csv", ["sample", "kind", "resolution", "family", "chi2_per_ndf", "ndf", "z"], fam_rows)
    overflow = {label: int((np.asarray(t["fs_overflow"]) > 0).sum()) for label, t in samples}
    summary = dict(schema="genie_vae_fine_structure_v1", reference=ref_label, lines=lstats, lepton=lep,
                   misfit={label: {g: {res: dict(sum_zpos2=m["sum_zpos2"], families=m["families"]) for res, m in per.items()}
                                   for g, per in groups.items()} for label, groups in misfit.items()},
                   misfit_floor={g: {res: dict(sum_zpos2=m["sum_zpos2"], families=m["families"]) for res, m in per.items()}
                                 for g, per in floor.items()},
                   events={label: int(np.asarray(t["fs_overflow"]).shape[0]) for label, t in samples},
                   events_with_truncation=overflow,
                   line_excess={label: {ln: dict(point=x["point"], ci95=x["ci95"], ref_excess_per_1k=x["ref_excess_per_1k"],
                                                 excess_per_1k=x["excess_per_1k"], side_scale=x["side_scale"])
                                        for ln, x in per.items()} for label, per in xstats.items()})
    (output / "fine_structure_summary.json").write_text(json.dumps(_clean(summary), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (output / "fine_structure_summary.md").write_text(summary_markdown(summary), encoding="utf-8")
    return manifest


def _clean(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def summary_markdown(summary: Mapping[str, Any]) -> str:
    """Markdown block for summary.md: line yields, lepton windows and the general misfit per compared sample."""
    def f(v, nd=2):
        return "-" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"
    out = ["## Fine structure", "", f"Reference: `{summary['reference']}`. Ratios are sample / reference with 95 % row-bootstrap intervals.", ""]
    for label, lines in summary["lines"].items():
        out += [f"### {label}", "", "| line | yield | contrast | leak |", "|---|---|---|---|"]
        for ln in FINE_LINES:
            s = lines[ln]
            p, c = s["point"], s["ci95"]
            out.append(f"| {ln} | {f(p['yield_'])} [{f(c['yield_'][0])}, {f(c['yield_'][1])}] | {f(p['contrast'])} "
                       f"[{f(c['contrast'][0])}, {f(c['contrast'][1])}] | {f(p['leak'], 3)} [{f(c['leak'][0], 3)}, {f(c['leak'][1], 3)}] |")
        lep = summary["lepton"].get(label)
        if lep:
            out += ["", "| lepton metric | ratio [95 % CI] |", "|---|---|"]
            for k, v in lep["point"].items():
                out.append(f"| {k} | {f(v, 3)} [{f(lep['ci95'][k][0], 3)}, {f(lep['ci95'][k][1], 3)}] |")
        mf = summary["misfit"].get(label)
        if mf:
            out += ["", "| general misfit (sum z+^2) | " + " | ".join(RESOLUTIONS) + " |", "|---|" + "---|" * len(RESOLUTIONS)]
            for g, per in mf.items():
                out.append(f"| {'pairs' if g == 'fsx_pair' else 'light triples'} | " + " | ".join(f(per[r]['sum_zpos2'], 0) for r in RESOLUTIONS) + " |")
            for g, per in summary.get("misfit_floor", {}).items():
                out.append(f"| noise floor, {'pairs' if g == 'fsx_pair' else 'light triples'} (reference even vs odd) | "
                           + " | ".join(f(per[r]['sum_zpos2'], 0) for r in RESOLUTIONS) + " |")
        out.append("")
    return "\n".join(out) + "\n"
