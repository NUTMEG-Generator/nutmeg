"""Final-state harmonisation to GENIE's final-state conventions (UQ front E, 22 Nov 2026). Stand-alone; numpy + torch only.

User's rule (22 Nov): "for now just stick to GENIE's final state particle list". Three rules, each a switch, applied in this
order to a dict of H5 v2 event columns (gst_event_shard 2.0.0 names: final_pdg [N, M], final_p4 [N, M, 4], final_mask [N, M],
initial_p4 [N, 2, 4]; optional source_row_id [N] for reproducible randomness, remnant_* untouched):

  'neutral_kaon'  K0S (310) and K0L (130) -> K0 (311) or K0bar (-311), the strangeness states GENIE writes (census 22 Nov:
                  tune A has 311 / -311 and almost no 130, never 310; NEUT writes 310 / 130 about 50 / 50, NuWro writes every
                  neutral kaon as 130). Assignment by the event's strangeness balance: the signs s_i = +1 (K0) / -1 (K0bar)
                  of the n mapped kaons are chosen to make the total final-state strangeness 0; if several assignments do
                  (e.g. a K0 K0bar pair) or none does (e.g. a lone neutral kaon from a Delta S = 1 process), one of the
                  assignments closest to 0 is drawn uniformly ("50 / 50 where it is not determined"). Momenta unchanged
                  (same mass). Counted: determined / ambiguous kaons.
  'eta_decay'     eta (221) decayed: GENIE decays eta, so its final states never contain one. PDG 2024 branching fractions
                  of the modes below (renormalised to their sum, 99.92 %); two-body decays isotropic in the eta rest frame,
                  three-body decays by flat phase space (a stated approximation: no Dalitz matrix element). Exact
                  four-momentum conservation with the eta's own four-vector; daughters on their PDG shells. An event whose
                  daughters would exceed the slot capacity is dropped (counted).
  'mass_shell'    every final particle put on its PDG mass shell with its three-momentum kept (E recomputed), photons
                  massless. Directions and transverse kinematics stay exact; the remnant, which the table builder obtains by
                  closure, absorbs the energy change. Counted: particles moved, |dE| distribution per species.

The receipt records the rules applied, so a table always says which harmonisations it went through.
"""
from __future__ import annotations

import math

import numpy as np

VERSION = 'harmonise-v1'

# PDG 2024 masses (GeV) for every species G4 knows plus the eta's daughters; checked against G4's catalog by the tests.
MASS = {22: 0.0, 11: 0.00051099895, -11: 0.00051099895, 13: 0.1056583755, -13: 0.1056583755, 12: 0.0, -12: 0.0,
        14: 0.0, -14: 0.0, 111: 0.1349768, 211: 0.13957039, -211: 0.13957039, 130: 0.497611, 310: 0.497611,
        311: 0.497611, -311: 0.497611, 321: 0.493677, -321: 0.493677, 411: 1.86966, 421: 1.86484, 431: 1.96835,
        2112: 0.93956542052, -2112: 0.93956542052, 2212: 0.93827208816, -2212: 0.93827208816, 3112: 1.197449,
        3122: 1.115683, -3122: 1.115683, 3212: 1.192642, 3222: 1.18937, 4122: 2.28646, 4212: 2.45265, 4222: 2.45397,
        221: 0.547862}
STRANGENESS = {321: 1, 311: 1, -321: -1, -311: -1, 3122: -1, -3122: 1, 3112: -1, 3212: -1, 3222: -1, -3112: 1, -3212: 1,
               -3222: 1, 3312: -2, 3322: -2, 431: 1, -431: -1}
# G4's nuclear removal envelope (nutmeg full_event_cm_nuclear_support, numu Ar40): remnant energy >= M(40Ar) -
# (40 - A) x sqrt(m_n^2 + (1 GeV)^2) - 5e-5 GeV
M_AR40 = 37.21552658081055
E_NMAX = math.hypot(0.9395654204788153, 1.0)
SUPPORT_TOL = 5e-5
ETA_MODES = [((22, 22), 0.3936), ((111, 111, 111), 0.3257), ((211, -211, 111), 0.2302), ((211, -211, 22), 0.0428),
             ((11, -11, 22), 0.0069)]


def _boost(p4, beta):
    """Boost four-vectors p4 [..., 4] by velocity beta [3]."""
    b2 = float(beta @ beta)
    if b2 <= 0:
        return p4
    g = 1.0 / math.sqrt(1.0 - b2)
    bp = p4[..., 1:] @ beta
    gamma2 = (g - 1.0) / b2
    out = np.empty_like(p4)
    out[..., 0] = g * (p4[..., 0] + bp)
    out[..., 1:] = p4[..., 1:] + (gamma2 * bp + g * p4[..., 0])[..., None] * beta
    return out


def _two_body(M, m1, m2, rng):
    p = math.sqrt(max(0.0, (M * M - (m1 + m2) ** 2) * (M * M - (m1 - m2) ** 2))) / (2 * M)
    c = rng.uniform(-1, 1); phi = rng.uniform(0, 2 * math.pi); s = math.sqrt(1 - c * c)
    n = np.array([s * math.cos(phi), s * math.sin(phi), c])
    return (np.array([math.sqrt(p * p + m1 * m1), *(p * n)]), np.array([math.sqrt(p * p + m2 * m2), *(-p * n)]))


def _three_body(M, ms, rng):
    """Flat three-body phase space (Raubold-Lynch with weight rejection)."""
    m1, m2, m3 = ms
    tmax = M - m1 - m2 - m3
    def pq(a, b, c):
        return math.sqrt(max(0.0, (a * a - (b + c) ** 2) * (a * a - (b - c) ** 2))) / (2 * a)
    wmax = pq(M, m1 + m2, m3) * pq(m1 + m2 + tmax, m1, m2)
    while True:
        m12 = m1 + m2 + rng.uniform() * tmax
        if m12 + m3 > M:
            continue
        w = pq(M, m12, m3) * pq(m12, m1, m2)
        if rng.uniform() * wmax <= w:
            break
    p12, p3 = _two_body(M, m12, m3, rng)
    a, b = _two_body(m12, m1, m2, rng)
    beta = p12[1:] / p12[0]
    return _boost(a, beta), _boost(b, beta), p3


def _rng(seed, rid):
    return np.random.default_rng([int(seed) & 0xffffffff, int(rid) & 0xffffffff])


def load_masses(path=None):
    """G4's catalog masses (GENIE's convention), as shipped in g4_masses.json beside this module (written by the
    builder from the frozen catalog; the eta, decayed here, keeps its PDG 2024 mass). Falls back to the PDG 2024 table."""
    import json
    import os
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'g4_masses.json')
    if not os.path.exists(path):
        return dict(MASS)
    m = {int(k): float(v) for k, v in json.load(open(path))['masses'].items()}
    m.setdefault(221, MASS[221])
    return m


def harmonise(ev, rules, seed=20261122, masses=None):
    """ev: dict of numpy arrays (see module doc). masses: {pdg: GeV} (default: load_masses(), G4's catalog). Returns (new
    dict, keep mask [N] bool, receipt)."""
    MASS = load_masses() if masses is None else masses
    rules = set(rules)
    assert all(r in ('neutral_kaon', 'eta_decay', 'mass_shell') or str(r).startswith('removal_shift_') for r in rules), rules
    pdg = ev['final_pdg'].copy()
    p4 = ev['final_p4'].astype(np.float64).copy()
    mask = ev['final_mask'].copy()
    N, M = pdg.shape
    rid = ev.get('source_row_id', np.arange(N))
    keep = np.ones(N, bool)
    rec = dict(version=VERSION, rules=sorted(rules), events=int(N))
    if 'neutral_kaon' in rules:
        nk = (np.isin(pdg, (130, 310)) & mask)
        rows = np.flatnonzero(nk.any(1))
        det = amb = 0
        for i in rows:
            slots = np.flatnonzero(nk[i])
            s_rest = sum(STRANGENESS.get(int(c), 0) for c in pdg[i][mask[i]] if c not in (130, 310))
            n = len(slots)
            cands = [np.array([1 if (b >> j) & 1 else -1 for j in range(n)]) for b in range(2 ** n)]
            tot = np.array([abs(s_rest + c.sum()) for c in cands])
            best = [c for c, t in zip(cands, tot) if t == tot.min()]
            # 'determined' = the strangeness balance fixes the multiset of signs (which kaon is which may still be random)
            sums = {int(c.sum()) for c in best}
            if len(best) == 1 or (len(sums) == 1 and tot.min() == 0):
                det += n
            else:
                amb += n
            pick = best[int(_rng(seed, rid[i]).integers(len(best)))]
            pdg[i, slots] = np.where(pick > 0, 311, -311)
        rec['neutral_kaon'] = dict(events=int(len(rows)), kaons=int(nk.sum()), determined=int(det), ambiguous=int(amb))
    if 'eta_decay' in rules:
        bf = np.array([b for _, b in ETA_MODES]); bf = bf / bf.sum()
        rows = np.flatnonzero(((pdg == 221) & mask).any(1))
        modes = {str(m_): 0 for m_, _ in ETA_MODES}
        overflow = 0
        for i in rows:
            rng = _rng(seed + 1, rid[i])
            slots = list(np.flatnonzero((pdg[i] == 221) & mask[i]))
            free = list(np.flatnonzero(~mask[i]))
            for s in slots:
                k = int(rng.choice(len(ETA_MODES), p=bf))
                ds = ETA_MODES[k][0]
                modes[str(ds)] += 1
                P = p4[i, s]
                Minv = math.sqrt(max(P[0] ** 2 - P[1:] @ P[1:], 0.0))
                ms = [MASS[d] for d in ds]
                if Minv <= sum(ms):
                    keep[i] = False; break
                parts = _two_body(Minv, *ms, rng) if len(ds) == 2 else _three_body(Minv, ms, rng)
                beta = P[1:] / P[0]
                parts = [_boost(q, beta) for q in parts]
                if len(free) < len(ds) - 1:
                    keep[i] = False; overflow += 1; break
                targets = [s] + [free.pop(0) for _ in range(len(ds) - 1)]
                for t_, d, q in zip(targets, ds, parts):
                    pdg[i, t_] = d; p4[i, t_] = q; mask[i, t_] = True
        rec['eta_decay'] = dict(events=int(len(rows)), modes=modes, dropped_slot_overflow=int(overflow),
                                note='two-body isotropic, three-body flat phase space')
    if 'mass_shell' in rules:
        moved = 0; dE = {}
        unknown = set()
        for code in np.unique(pdg[mask]):
            code = int(code)
            if code not in MASS:
                unknown.add(code); continue
            sel = (pdg == code) & mask
            p3 = p4[..., 1:][sel]
            E_new = np.sqrt((p3 * p3).sum(-1) + MASS[code] ** 2)
            d = E_new - p4[..., 0][sel]
            big = np.abs(d) > 2e-6
            moved += int(big.sum())
            if big.any():
                dE[str(code)] = dict(n=int(big.sum()), median_abs_MeV=round(float(np.median(np.abs(d[big]))) * 1e3, 4),
                                     max_abs_MeV=round(float(np.abs(d).max()) * 1e3, 4))
            e = p4[..., 0]; e[sel] = E_new
        # Second form (superintendent's decision, 23 Nov): where keeping the three-momentum leaves the remnant (obtained by
        # closure) below G4's nuclear removal envelope while the original event was inside it (NuWro's coherent events with
        # the intact 40Ar recoil), that event's moved particles keep their ENERGY instead (|p| rescaled, direction kept).
        keep_e = np.zeros(N, bool)
        if 'remnant_A' in ev:
            P0 = ev['initial_p4'].astype(np.float64).sum(1)
            p4_old = ev['final_p4'].astype(np.float64)
            A_r = ev['remnant_A'].astype(np.float64)
            floor = M_AR40 - (40 - A_r) * E_NMAX - SUPPORT_TOL
            m_old, m_new = ev['final_mask'], mask
            e_old = P0[:, 0] - (p4_old[..., 0] * m_old).sum(1)
            e_new = P0[:, 0] - (p4[..., 0] * m_new).sum(1)
            keep_e = (e_new < floor) & (e_old >= floor)
            # only events whose particle list is unchanged by the earlier rules (eta decay changes slots)
            keep_e &= (pdg == ev['final_pdg']).all(1) & (mask == ev['final_mask']).all(1)
            for i in np.flatnonzero(keep_e):
                for s in np.flatnonzero(mask[i]):
                    m_ = MASS.get(int(pdg[i, s]))
                    if m_ is None:
                        continue
                    E0 = p4_old[i, s, 0]
                    q = p4_old[i, s, 1:]
                    pn = float(np.sqrt(q @ q))
                    if E0 < m_ or pn == 0:
                        keep[i] = False; break
                    p4[i, s, 0] = E0
                    p4[i, s, 1:] = q * (math.sqrt(E0 * E0 - m_ * m_) / pn)
        rec['mass_shell'] = dict(particles_moved=moved, by_species=dE, species_without_mass=sorted(unknown),
                                 keep_energy_events=int(keep_e.sum()),
                                 note='three-momentum kept; energy kept instead where the remnant would fall below the '
                                      'removal envelope (counted in keep_energy_events)')
    # 'removal_shift_<MeV>' (front E test, 23 Nov; NOT a production rule): the leading (highest-|p|) final nucleon pays
    # delta more removal energy: kinetic energy T -> T - delta, direction kept, on shell; the remnant (closure) absorbs it.
    # Rows whose leading nucleon has T <= delta, or with no nucleon, are unchanged (counted).
    for rule in rules:
        if not str(rule).startswith('removal_shift_'):
            continue
        delta = float(str(rule).split('_')[-1]) * 1e-3
        shifted = skipped = nonuc = 0
        for i in range(N):
            nuc = np.flatnonzero(mask[i] & np.isin(pdg[i], (2212, 2112)))
            if not len(nuc):
                nonuc += 1; continue
            pn = np.sqrt((p4[i, nuc, 1:] ** 2).sum(-1)); s_ = nuc[int(np.argmax(pn))]
            m_ = MASS[int(pdg[i, s_])]; q = p4[i, s_, 1:]; pq = float(np.sqrt(q @ q))
            T = float(np.sqrt(pq * pq + m_ * m_)) - m_
            if T <= delta or pq == 0:
                skipped += 1; continue
            T2 = T - delta; p2 = math.sqrt(T2 * (T2 + 2 * m_))
            p4[i, s_, 1:] = q * (p2 / pq); p4[i, s_, 0] = T2 + m_
            shifted += 1
        rec[str(rule)] = dict(delta_GeV=delta, shifted=shifted, skipped_T_le_delta=skipped, no_nucleon=nonuc,
                              note='test rule: leading nucleon pays delta more removal energy; remnant by closure')
    out = dict(ev)
    out['final_pdg'] = pdg; out['final_p4'] = p4; out['final_mask'] = mask      # float64 kept: float32 rounding breaks 2e-6 GeV shells
    rec['kept'] = int(keep.sum())
    return out, keep, rec
