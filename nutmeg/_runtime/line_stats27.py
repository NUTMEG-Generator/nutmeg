"""Test 27 reusable narrow-line statistics (2026-10-27). Shared with Test 29 and later tests.

Definitions (Codex evaluation/summarize_activation.py == test24 summarize24.CON windows, unchanged):
  pi0_gg  : gamma-gamma unordered pairs, peak [133.5, 136.5) MeV, sidebands [115,130) + [140,155) MeV
  eta_gg  : gamma-gamma unordered pairs, peak [546, 549) MeV,     sidebands [500,540) + [555,600) MeV
  sig0_Lg : Lambda(3122)-gamma unordered pairs, peak [1190,1196) MeV, sidebands [1150,1185) + [1200,1250) MeV
Pairs use final-state, non-ion slots (|pdg| < 1e9); gamma = pdg 22, Lambda = pdg +3122 (as eval24.observables). The pair
mass is Lorentz invariant, so any frame of the four-momenta can be passed. Extra diagnostic regions are the gaps between
the peak and the sidebands (and for eta the 543-546 MeV slice inside the low gap); they do not enter any metric.

Metrics (per line, model draws vs a truth reference; all rates are pairs per row; Lambda-gamma pairs unordered):
  yield    = r_peak(model) / r_peak(truth)
  contrast = [r_peak(model) / r_side(model)] / [r_peak(truth) / r_side(truth)]      (window widths cancel)
  leak     = [r_side(model) - r_side(truth)] / r_peak(truth)   -- fraction of line pairs misplaced into the sidebands
95% CIs: Poisson row bootstrap of the model (every row keeps all its draws together; weights ~ Poisson(1) on rows with
non-zero counts, denominator rows x draws fixed) x independent resampling of the truth-pool counts: Poisson, inflated to
quasi-Poisson (negative binomial, variance = dispersion x count) where pairs cluster within rows (pi0: several pi0 per event
give several peak and combinatorial pairs; dispersion from the 300-part chi2/dof, floored at 1); percentile intervals.
Three-way verdict at threshold t: PASS if CI_lo >= t, FAIL if CI_hi < t, else INCONCLUSIVE.

API
  row_counts(p4, slot_mask, pdg)            -> {line: int64 [B, n_regions]} (REGIONS order), torch or numpy inputs
  pair_masses(p4, slot_mask, pdg)           -> {'gg': (row, m), 'Lg': (row, m)} numpy arrays (GeV)
  hist_counts(masses_by_group)              -> {line: counts in VBINS[line]}
  load_truth_ref(path=TRUTH_REF27.json)     -> dict with pooled counts/rows per line
  line_metrics(model_rows, n_draws, truth)  -> {line: {yield, contrast, leak: (point, lo, hi)}, ...}
  verdict(lo, hi, thr)                      -> 'PASS' | 'FAIL' | 'INCONCLUSIVE'
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TRUTH_REF_PATH = os.path.join(HERE, 'TRUTH_REF27.json')

LINES = {
    'pi0_gg': dict(group='gg', peak=(0.1335, 0.1365), sides=((0.115, 0.130), (0.140, 0.155))),
    'eta_gg': dict(group='gg', peak=(0.546, 0.549), sides=((0.50, 0.54), (0.555, 0.60))),
    'sig0_Lg': dict(group='Lg', peak=(1.190, 1.196), sides=((1.15, 1.185), (1.20, 1.25))),
}
REGIONS = ('peak', 'side', 'side_lo', 'side_hi', 'gap_lo', 'gap_hi', 'x543_546')


def _regions(line):
    d = LINES[line]
    (a, b), ((s1, s2), (s3, s4)) = d['peak'], d['sides']
    r = {'peak': [(a, b)], 'side': [(s1, s2), (s3, s4)], 'side_lo': [(s1, s2)], 'side_hi': [(s3, s4)],
         'gap_lo': [(s2, a)], 'gap_hi': [(b, s3)], 'x543_546': [(0.543, 0.546)] if line == 'eta_gg' else []}
    return [r[k] for k in REGIONS]


REGION_RANGES = {ln: _regions(ln) for ln in LINES}


def _vb(*segs):
    """Concatenate (lo, hi, width) segments in GeV into variable bin edges."""
    e = []
    for lo, hi, w in segs:
        n = max(1, int(round((hi - lo) / w)))
        x = np.linspace(lo, hi, n + 1)
        e.extend(x if not e else x[1:])
    return np.array(e)


# fine at the peak, 5-10 MeV in the sidebands
VBINS = {
    'pi0_gg': _vb((0.115, 0.130, 0.005), (0.130, 0.1335, 0.0035), (0.1335, 0.1365, 0.00025), (0.1365, 0.140, 0.0035), (0.140, 0.155, 0.005)),
    'eta_gg': _vb((0.500, 0.540, 0.005), (0.540, 0.543, 0.003), (0.543, 0.546, 0.003), (0.546, 0.549, 0.00025), (0.549, 0.555, 0.006),
                  (0.555, 0.600, 0.005)),
    'sig0_Lg': _vb((1.150, 1.185, 0.005), (1.185, 1.190, 0.005), (1.190, 1.196, 0.0005), (1.196, 1.200, 0.004), (1.200, 1.250, 0.010)),
}


def _np(x):
    try:
        import torch
        if torch.is_tensor(x):
            return x.detach().cpu().numpy()
    except ImportError:
        pass
    return np.asarray(x)


def pair_masses(p4, slot_mask, pdg, chunk=4096):
    """Unordered gamma-gamma and Lambda-gamma pair masses (GeV) with their row index. p4 [B, M, 4] (E, px, py, pz)."""
    p4, msk, pdg = _np(p4).astype(np.float64), _np(slot_mask).astype(bool), _np(pdg).astype(np.int64)
    out = {'gg': ([], []), 'Lg': ([], [])}
    M = msk.shape[1]
    iu = np.triu_indices(M, 1)
    for s in range(0, len(p4), chunk):
        p, m, d = p4[s:s + chunk], msk[s:s + chunk], pdg[s:s + chunk]
        fin = m & (np.abs(d) < 1000000000)
        g = fin & (d == 22); lam = fin & (d == 3122)
        if not (g.sum(1) >= 1).any():
            continue
        q = p[:, :, None, :] + p[:, None, :, :]
        m2 = q[..., 0] ** 2 - (q[..., 1:] ** 2).sum(-1)
        mm = np.sign(m2) * np.sqrt(np.abs(m2))
        gg = (g[:, :, None] & g[:, None, :])[:, iu[0], iu[1]]
        lg = ((lam[:, :, None] & g[:, None, :]) | (g[:, :, None] & lam[:, None, :]))[:, iu[0], iu[1]]
        mu = mm[:, iu[0], iu[1]]
        for key, sel in (('gg', gg), ('Lg', lg)):
            r, c = np.nonzero(sel)
            out[key][0].append(r + s); out[key][1].append(mu[r, c])
    return {k: (np.concatenate(v[0]) if v[0] else np.zeros(0, int), np.concatenate(v[1]) if v[1] else np.zeros(0)) for k, v in out.items()}


def counts_from_masses(pm, n_rows):
    """{line: int64 [n_rows, len(REGIONS)]} from pair_masses output."""
    out = {}
    for ln, d in LINES.items():
        rows, m = pm[d['group']]
        c = np.zeros((n_rows, len(REGIONS)), np.int64)
        for k, ranges in enumerate(REGION_RANGES[ln]):
            sel = np.zeros(len(m), bool)
            for a, b in ranges:
                sel |= (m >= a) & (m < b)
            if sel.any():
                np.add.at(c[:, k], rows[sel], 1)
        out[ln] = c
    return out


def row_counts(p4, slot_mask, pdg):
    pm = pair_masses(p4, slot_mask, pdg)
    return counts_from_masses(pm, len(_np(slot_mask)))


def hist_counts(pm):
    return {ln: np.histogram(pm[d['group']][1], VBINS[ln])[0].astype(np.int64) for ln, d in LINES.items()}


# --------------------------------------------------------------------------------------------- statistics
def poisson_ci(n, cl=0.95):
    """Exact (Garwood) central interval for a Poisson count."""
    a = 1 - cl
    try:
        from scipy.stats import chi2
        lo = 0.0 if n == 0 else chi2.ppf(a / 2, 2 * n) / 2
        hi = chi2.ppf(1 - a / 2, 2 * n + 2) / 2
        return float(lo), float(hi)
    except ImportError:  # Wilson-Hilferty
        z = 1.959963984540054
        def q(k, zz):
            return k * (1 - 1 / (9 * k) + zz / (3 * math.sqrt(k))) ** 3
        lo = 0.0 if n == 0 else q(n, -z)
        hi = q(n + 1, z)
        return float(lo), float(hi)


def verdict(lo, hi, thr):
    if lo >= thr:
        return 'PASS'
    if hi < thr:
        return 'FAIL'
    return 'INCONCLUSIVE'


def load_truth_ref(path=TRUTH_REF_PATH):
    return json.load(open(path))


def truth_rates(truth, line):
    t = truth['lines'][line]
    return t['counts']['peak'], t['counts']['side'], truth['pool']['rows']


def truth_dispersion(truth, line):
    """Quasi-Poisson variance factor of the pool counts (pairs cluster within rows: several pi0 per event give several
    peak AND combinatorial pairs). Estimated from the 300-part chi2/dof, floored at 1."""
    d = truth['lines'][line].get('part_dispersion_chi2_per_dof', {})
    return max(1.0, d.get('peak', 1.0)), max(1.0, d.get('side', 1.0))


def _truth_draw(rng, n, disp, size):
    if disp <= 1.0 + 1e-9 or n <= 0:
        return rng.poisson(n, size)
    r = n / (disp - 1.0)                 # negative binomial with mean n, variance disp * n
    return rng.negative_binomial(r, 1.0 / disp, size)


def line_metrics(model_rows, n_draws, truth, n_boot=4000, seed=27, thr=0.9, rowmatched_truth=None):
    """model_rows: {line: int [N_rows, len(REGIONS)]} summed over n_draws independent draws per row.
    truth: TRUTH_REF27 dict (pool). rowmatched_truth (optional): {line: int [N_rows, R]} truth counts of the SAME rows
    (single realization) for a secondary paired yield. Returns per-line point estimates, 95% CIs and verdicts."""
    rng = np.random.default_rng(seed)
    ip, isd = REGIONS.index('peak'), REGIONS.index('side')
    res = {}
    for ln, c in model_rows.items():
        c = np.asarray(c)
        N = c.shape[0]
        den = N * n_draws
        Pt, St, Nt = truth_rates(truth, ln)
        dP, dS = truth_dispersion(truth, ln)
        nz = np.nonzero(c[:, ip] + c[:, isd])[0]
        cp, cs = c[nz, ip].astype(float), c[nz, isd].astype(float)
        pm, sm = cp.sum() / den, cs.sum() / den
        pt, st = Pt / Nt, St / Nt
        point = dict(yield_=pm / pt, contrast=(pm / sm) / (pt / st) if sm > 0 else float('inf'), leak=(sm - st) / pt,
                     model_peak_per_row=pm, model_side_per_row=sm, truth_peak_per_row=pt, truth_side_per_row=st,
                     model_peak_pairs=int(cp.sum()), model_side_pairs=int(cs.sum()), draws=n_draws, rows=N)
        boots = {k: [] for k in ('yield_', 'contrast', 'leak')}
        rm = None
        if rowmatched_truth is not None:
            tr = np.asarray(rowmatched_truth[ln])[:, ip].astype(float)
            nz2 = np.nonzero(c[:, ip] + tr)[0]
            a2, b2 = c[nz2, ip].astype(float), tr[nz2]
            rm = dict(point=(a2.sum() / n_draws) / max(b2.sum(), 1), boot=[])
        for b0 in range(0, n_boot, 500):
            nb = min(500, n_boot - b0)
            w = rng.poisson(1.0, size=(nb, len(nz)))
            pmb, smb = (w @ cp) / den, (w @ cs) / den
            ptb, stb = _truth_draw(rng, Pt, dP, nb) / Nt, _truth_draw(rng, St, dS, nb) / Nt
            boots['yield_'].append(pmb / ptb)
            boots['contrast'].append(np.where(smb > 0, (pmb / np.maximum(smb, 1e-300)) / (ptb / np.maximum(stb, 1e-300)), np.inf))
            boots['leak'].append((smb - stb) / ptb)
            if rm is not None:
                w2 = rng.poisson(1.0, size=(nb, len(nz2)))
                rm['boot'].append(((w2 @ a2) / n_draws) / np.maximum(w2 @ b2, 1))
        ci = {k: (float(np.percentile(np.concatenate(v), 2.5)), float(np.percentile(np.concatenate(v), 97.5))) for k, v in boots.items()}
        r = dict(point=point, ci95=ci,
                 verdict={k: verdict(ci[k][0], ci[k][1], thr) for k in ('yield_', 'contrast')})
        if rm is not None:
            bb = np.concatenate(rm['boot'])
            r['rowmatched_yield'] = dict(point=rm['point'], ci95=(float(np.percentile(bb, 2.5)), float(np.percentile(bb, 97.5))))
        res[ln] = r
    return res


def arm_verdict(per_seed_line_results, lines=tuple(LINES), metrics=('yield_', 'contrast')):
    """Pre-registered arm verdict: PASS iff every (seed, line, metric) PASS; FAIL if any FAIL; else INCONCLUSIVE."""
    v = [r[ln]['verdict'][k] for r in per_seed_line_results for ln in lines for k in metrics]
    return 'PASS' if all(x == 'PASS' for x in v) else ('FAIL' if any(x == 'FAIL' for x in v) else 'INCONCLUSIVE')


# ------------------------------------------------------------------------- user rule of 2026-10-27 (Tests 27 and 29)
# "judge the eta and Sigma0 lines by a leak bound of at most 1% of line pairs at 95%, and report contrast for
#  information only."  pi0: yield and contrast >= 0.9; eta / Sigma0: yield >= 0.9 and leak <= 1%; three-way on 95% CIs.
LEAK_BOUND = 0.010
GATED = {'pi0_gg': ('yield_', 'contrast'), 'eta_gg': ('yield_', 'leak'), 'sig0_Lg': ('yield_', 'leak')}


def leak_verdict(lo, hi, bound=LEAK_BOUND):
    """One-sided bound: PASS if CI_hi <= bound, FAIL if CI_lo > bound, else INCONCLUSIVE (negative leak is fine)."""
    if hi <= bound:
        return 'PASS'
    if lo > bound:
        return 'FAIL'
    return 'INCONCLUSIVE'


def rule_verdicts(line_result, line, thr=0.9, bound=LEAK_BOUND):
    """Verdicts under the 2026-10-27 rule for one line's {'ci95': {...}} result (paired or pool)."""
    ci = line_result['ci95']
    out = {}
    for k in GATED[line]:
        out[k] = leak_verdict(*ci['leak'], bound) if k == 'leak' else verdict(ci[k][0], ci[k][1], thr)
    return out


def rule_arm_verdict(per_seed):
    """per_seed: list of {line: rule_verdicts(...)}. PASS iff every gated cell PASS; FAIL if any FAIL; else INCONCLUSIVE."""
    v = [x for r in per_seed for ln in GATED for x in r[ln].values()]
    return 'PASS' if all(x == 'PASS' for x in v) else ('FAIL' if any(x == 'FAIL' for x in v) else 'INCONCLUSIVE')


def paired_metrics(model_rows, draws_per_row, truth_rows, n_boot=4000, seed=27):
    """PAIRED metrics: model draws vs the SAME rows' own truth. model_rows {line: [N, R]} summed over the row's draws;
    draws_per_row: int or array [N] (rows from samples with different draw counts can be combined); truth_rows {line: [N, R]}.
    Poisson(1) row bootstrap keeps a row's draws and its truth together (handles within-row pair clustering, e.g. pi0)."""
    rng = np.random.default_rng(seed)
    ip, isd = REGIONS.index('peak'), REGIONS.index('side')
    res = {}
    for ln in model_rows:
        m = np.asarray(model_rows[ln], float); t = np.asarray(truth_rows[ln], float)
        nd = np.broadcast_to(np.asarray(draws_per_row, float), (len(m),))
        nz = np.nonzero(m[:, ip] + m[:, isd] + t[:, ip] + t[:, isd])[0]
        mp, ms = m[nz, ip] / nd[nz], m[nz, isd] / nd[nz]
        tp, ts = t[nz, ip], t[nz, isd]
        def stats(a, b, c, d):
            return dict(yield_=a / c, contrast=(a / b) / (c / d) if (b > 0 and d > 0) else float('inf'), leak=(b - d) / c)
        point = stats(mp.sum(), ms.sum(), tp.sum(), ts.sum())
        point.update(model_peak_per_pass=float(mp.sum()), model_side_per_pass=float(ms.sum()), truth_peak=float(tp.sum()), truth_side=float(ts.sum()),
                     rows=len(m), rows_with_any=len(nz))
        bs = {k: [] for k in ('yield_', 'contrast', 'leak')}
        for b0 in range(0, n_boot, 500):
            nb = min(500, n_boot - b0)
            w = rng.poisson(1.0, size=(nb, len(nz))).astype(float)
            a, b, c, d = w @ mp, w @ ms, w @ tp, w @ ts
            bs['yield_'].append(a / np.maximum(c, 1e-30))
            bs['contrast'].append(np.where((b > 0) & (d > 0), (a / np.maximum(b, 1e-30)) / (c / np.maximum(d, 1e-30)), np.inf))
            bs['leak'].append((b - d) / np.maximum(c, 1e-30))
        ci = {k: (float(np.percentile(np.concatenate(v), 2.5)), float(np.percentile(np.concatenate(v), 97.5))) for k, v in bs.items()}
        res[ln] = dict(point=point, ci95=ci)
    return res


def effective_events(per_row_counts):
    """Effective number of contributing events (sum c)^2 / sum c^2 and the number of rows with c > 0."""
    c = np.asarray(per_row_counts, float)
    s2 = (c ** 2).sum()
    return dict(effective=float(c.sum() ** 2 / s2) if s2 > 0 else 0.0, rows_with_any=int((c > 0).sum()), total=float(c.sum()))
