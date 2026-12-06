"""M2 residual-nucleus treatment (front E, 23 Nov 2026; NOTE_M2_RESIDUAL.md, accepted by the superintendent). Separate source,
default off (SC_ZP_RSMEAR unset or 0). numpy only.

The residual nucleus's mass m_r is shifted by delta ~ N(0, sigma^2) (truncated at +-3 sigma); the BEAM ENERGY is changed so that
four-momentum closes exactly with every visible lab momentum unchanged. Lab frame, target at rest (mass M_A), beam along +z,
massless projectile p_in = (E, 0, 0, E). With V = sum of the visible final four-momenta and the remnant by closure,
    p_r(E) = (E + M_A - V0, -Vx, -Vy, E - Vz),   m_r(E)^2 = 2 E (a + b) + a^2 - b^2 - c,
    a = M_A - V0,  b = Vz,  c = Vx^2 + Vy^2,
which is LINEAR in E, so the new beam energy is exact in closed form:
    E' = E + ((m_r + delta)^2 - m_r^2) / (2 (a + b)).
Support (a draw outside it is redrawn, up to max_tries, then the row keeps delta = 0; both counted):
    E' in [e_lo, e_hi)  (0.2, 9.0 GeV: the model's beam-energy support, upper edge excluded);
    the remnant energy above G4's removal envelope  E_r >= M_Ar40 - (40 - A_r) E_NMAX - tol  (as harmonise.py);
    m_r + delta >= m_lo (an optional per-row lower edge of the remnant-mass window, e.g. the table's mass_lower).
The rule uses only the event record (visible particles, beam, target): no generator history or process label.

rsmear-v2 (24 Nov 2026, M2 decision D1 under the superintendent's revised acceptance (c)):
  * INTACT-TARGET EXEMPTION: a row whose residual is the target nucleus itself (remnant A == target A AND remnant Z == target
    Z, the target read from the initial state's ion PDG 100ZZZAAAI) is NOT smeared (delta = 0, beam unchanged) and is counted
    (`intact_exempt`). There the ground state is physics (coherent / elastic-like), not bookkeeping, and the removal envelope
    made the v1 draw one-sided (+0.7-0.8 sigma mean shift; rsmear_footprint/README.md). Draws are taken for every row and
    then zeroed for exempt rows, so the other rows' draws do not depend on the exemption.
  * KEYS: v1 keyed the draw by (seed, variant, source_row_id) with source_row_id = the row index INSIDE one H5 file, so row r
    of every file of every world got the same normal. v2 adds a per-(world, file) salt (`salt_of`). The normals are
    counter-based (splitmix64 hash -> Box-Muller), vectorised: reproducible per (seed, variant, salt, row) whatever the batch.
  * WHERE THE DRAW LIVES: one draw per row per table build (variant = build pass), NOT a fresh draw per serve.
    NOTE_M2_RESIDUAL.md (a) describes a per-serve draw; RUNCARD_M2.md (d) records the table-build draw as the approximation
    M2 trains (<= ~2 passes, so each row is seen with one draw <= ~2 times). A per-serve draw would need the CM-frame row
    fields (classes, mass coordinates, BRC, parse sidecars) rebuilt inside the trainer's row-serving path for every batch;
    that is the frozen builder's job and is not available in the trainer. `hashed_normals` takes any integer `variant`, so a
    serving path that can rebuild rows may key by (seed, epoch, row id) with variant = epoch.
v1 behaviour is kept bitwise under smear_raw(..., version=1) (no exemption, v1 keys) for the footprint record."""
from __future__ import annotations

import math

import numpy as np

M_AR40 = 37.21552658081055
E_NMAX = math.hypot(0.9395654204788153, 1.0)
SUPPORT_TOL = 5e-5
VERSION = 'rsmear-v2'
VERSION_V1 = 'rsmear-v1'
_M64 = np.uint64(0xFFFFFFFFFFFFFFFF)


def remnant_mass(E, V, M_A):
    a = M_A - V[..., 0]; b = V[..., 3]; c = V[..., 1] ** 2 + V[..., 2] ** 2
    return np.sqrt(np.clip(2 * E * (a + b) + a * a - b * b - c, 0.0, None))


def keyed_normals(keys, seed, variant, k=20):
    """[N, k] standard normals keyed by (seed, variant, row key): reproducible per event whatever the batch composition."""
    out = np.empty((len(keys), k))
    for i, key in enumerate(np.asarray(keys, dtype=np.int64).tolist()):
        out[i] = np.random.Generator(np.random.Philox(np.random.SeedSequence([int(seed), int(variant), key & 0x7fffffffffffffff]))).standard_normal(k)
    return out


def _splitmix(x):
    """splitmix64 finaliser on uint64 arrays (wrap-around arithmetic)."""
    x = np.asarray(x, dtype=np.uint64)
    with np.errstate(over='ignore'):
        z = x + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def salt_of(*parts):
    """Stable 63-bit integer salt from strings / ints (e.g. world tag, file basename)."""
    import hashlib
    h = hashlib.sha256('|'.join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:15], 16)


def hashed_normals(keys, seed, variant, salt=0, k=20):
    """[N, k] standard normals, counter-based: normal j of row `key` = Box-Muller of two splitmix64 words of
    hash(seed, variant, salt, key, j). Vectorised; reproducible per (seed, variant, salt, key) whatever the batch."""
    keys = np.asarray(keys, dtype=np.int64).astype(np.uint64)
    base = _splitmix(_splitmix(_splitmix(np.uint64(int(seed) & 0x7fffffffffffffff)) ^ np.uint64(int(variant) & 0x7fffffffffffffff))
                     ^ np.uint64(int(salt) & 0x7fffffffffffffff))
    h = _splitmix(keys ^ base)
    j = np.arange(k, dtype=np.uint64)
    with np.errstate(over='ignore'):
        a = _splitmix(h[:, None] ^ (np.uint64(2) * j[None, :] + np.uint64(1)) * np.uint64(0xD6E8FEB86659FD93))
        b = _splitmix(h[:, None] ^ (np.uint64(2) * j[None, :] + np.uint64(2)) * np.uint64(0xD6E8FEB86659FD93))
    u1 = ((a >> np.uint64(11)).astype(np.float64) + 1.0) * 2.0 ** -53          # (0, 1]
    u2 = (b >> np.uint64(11)).astype(np.float64) * 2.0 ** -53                  # [0, 1)
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def target_AZ(initial_pdg):
    """[N] (A, Z) of the target from the initial state's ion PDG (slot 1; 100ZZZAAAI). Non-ion targets give (1, 1) for a
    proton (2212) and (1, 0) for a neutron (2112)."""
    p = np.asarray(initial_pdg, dtype=np.int64)
    p = p[:, 1] if p.ndim == 2 else p
    A = np.where(p >= 1000000000, (p // 10) % 1000, np.where(p == 2212, 1, np.where(p == 2112, 1, 0)))
    Z = np.where(p >= 1000000000, (p // 10000) % 1000, np.where(p == 2212, 1, 0))
    return A, Z


def smear_lab(E, V, M_A, A_r, sigma, rng=None, e_lo=0.2, e_hi=9.0, m_lo=None, max_tries=20, trunc=3.0, draws=None, exempt=None, f32=False, e_only=None):
    """E [N] beam energies (GeV), V [N, 4] visible four-momentum sums (lab), M_A [N] target masses, A_r [N] remnant mass numbers,
    sigma (GeV). Normals from `draws` [N, max_tries] (keyed, reproducible) or from rng. exempt [N] bool (v2: intact target):
    those rows keep delta = 0 and are not counted as redrawn / kept0 (the draws are still consumed for every row). Returns
    dict(E_new, delta, m_r, m_r_new, tries, kept0, exempt) with kept0 = rows left unsmeared after max_tries.
    f32 (v2): the support test is applied to E' as STORED (float32): a float64 E' just below e_hi can round to e_hi in float32
    (the 24 Nov M2 build stopped on 'energy exclusion violated' for exactly this).
    e_only [N] bool (rsmear-v2.1, superintendent 24 Nov): REMNANT-ABSENT rows (no residual nucleus in the record, e.g. G18_10c's
    INCL++ full break-ups). There is no remnant mass to shift, so the SAME symmetric draw (sigma, trunc) is applied to the beam
    energy alone, E' = E + delta, with only the energy-support rule (float32 edges when f32); visible momenta unchanged, so
    the event no longer closes by delta (stated approximation). Why: the remnant rule accepts a draw only if m_r + delta > 0,
    and for these rows the closure 'remnant' has m_r ~ 0 (sqrt of a clipped, often spacelike m^2), so negative deltas were
    redrawn and the applied shift was one-sided (+2.7 MeV over a G18_10c shard)."""
    E = np.asarray(E, dtype=np.float64); V = np.asarray(V, dtype=np.float64); M_A = np.broadcast_to(np.asarray(M_A, dtype=np.float64), E.shape)
    A_r = np.broadcast_to(np.asarray(A_r, dtype=np.float64), E.shape)
    a = M_A - V[:, 0]; b = V[:, 3]; c = V[:, 1] ** 2 + V[:, 2] ** 2
    m2 = 2 * E * (a + b) + a * a - b * b - c
    m = np.sqrt(np.clip(m2, 0.0, None))
    floor_E = M_AR40 - (40.0 - A_r) * E_NMAX - SUPPORT_TOL
    delta = np.zeros_like(E); tries = np.zeros(E.shape, dtype=np.int64); done = np.zeros(E.shape, dtype=bool)
    En = E.copy()
    ex = np.zeros(E.shape, bool) if exempt is None else np.asarray(exempt, bool)
    eo = np.zeros(E.shape, bool) if e_only is None else (np.asarray(e_only, bool) & ~ex)
    if sigma <= 0:
        return dict(E_new=En, delta=delta, m_r=m, m_r_new=m, tries=tries, kept0=np.zeros(E.shape, bool), exempt=ex, e_only=eo, version=VERSION)
    for t_ in range(max_tries):
        todo = ~done
        if not todo.any():
            break
        d = (draws[todo, t_] if draws is not None else rng.standard_normal(int(todo.sum()))) * sigma
        d = np.clip(d, -trunc * sigma, trunc * sigma)
        mn = m[todo] + d
        en = E[todo] + (mn * mn - m2[todo]) / (2 * (a[todo] + b[todo]))
        er = en + a[todo]                                     # remnant energy after the shift
        if f32:
            e32 = en.astype(np.float32)
            ok = (e32 >= np.float32(e_lo)) & (e32 < np.float32(e_hi)) & (er >= floor_E[todo]) & (mn > 0)
        else:
            ok = (en >= e_lo) & (en < e_hi) & (er >= floor_E[todo]) & (mn > 0)
        if m_lo is not None:
            ok &= mn >= np.asarray(m_lo, dtype=np.float64)[todo]
        if eo.any():                                          # E-only branch: beam energy alone, support rule only
            eot = eo[todo]
            en = np.where(eot, E[todo] + d, en)
            e32 = en.astype(np.float32) if f32 else en
            lo_, hi_ = (np.float32(e_lo), np.float32(e_hi)) if f32 else (e_lo, e_hi)
            ok = np.where(eot, (e32 >= lo_) & (e32 < hi_), ok)
        idx = np.flatnonzero(todo)
        tries[idx] += 1
        acc = idx[ok]
        delta[acc] = d[ok]; En[acc] = en[ok]; done[acc] = True
    kept0 = ~done & ~ex
    if ex.any():                                              # exemption after the draws: other rows' draws unaffected
        delta[ex] = 0.0; En[ex] = E[ex]; tries[ex] = 0
    mrn = remnant_mass(En, V, M_A)
    if eo.any():
        mrn = np.where(eo, m, mrn)                            # no remnant: nothing re-closed
    return dict(E_new=En, delta=delta, m_r=m, m_r_new=mrn, tries=tries, kept0=kept0, exempt=ex, e_only=eo,
                version=VERSION + ('.1' if eo.any() else ''))


def apply_lab_event(initial_p4, E_new):
    """initial_p4 [N, 2, 4] (projectile along +z, target at rest) -> a copy with the projectile at E_new (massless, along +z).
    The remnant is NOT stored here: consumers re-close it from the visible particles (as the H5 converter does)."""
    out = np.array(initial_p4, dtype=np.float64, copy=True)
    out[:, 0, 0] = E_new; out[:, 0, 3] = E_new; out[:, 0, 1] = 0.0; out[:, 0, 2] = 0.0
    return out


CLASS_NAMES = {0: 'remnant', 1: 'intact_target', 2: 'intact_in_final_list', 3: 'remnant_fields_unflagged', 4: 'residual_in_final_list',
               5: 'no_nucleus'}
CLASS_RULE = {0: 'remnant rule', 1: 'exempt', 2: 'exempt (as intact target)', 3: 'remnant rule (remnant_A > 0)',
              4: 'E-only (PENDING: heaviest-nucleus rule failed its check, 24 Nov)', 5: 'E-only'}


def residual_classes(final_pdg, final_mask, remnant_present, remnant_A, remnant_Z, target_A, target_Z):
    """[N] int residual class per row (superintendent's rulings, 24 Nov; event content only, no generator history):
    0 remnant flagged (standard rule); 1 intact target (flagged remnant (A, Z) == target): exempt;
    2 remnant not flagged, remnant_A == 0, and the TARGET ion itself is in the final list (e.g. nu-e scattering, Ar40 untouched):
      exempt as an intact target;
    3 remnant not flagged but remnant_A > 0 (inconsistent record; closure mass = the recorded remnant): standard remnant rule;
    4 remnant not flagged, remnant_A == 0, a (non-target) nucleus in the final list (G18_10c INCL++ break-ups): E-only for now
      (the heaviest-nucleus rule is pending a ruling);
    5 remnant not flagged, remnant_A == 0, no nucleus in the final list: E-only."""
    pdg = np.asarray(final_pdg, np.int64); m = np.asarray(final_mask, bool)
    rp = np.asarray(remnant_present, bool); A = np.asarray(remnant_A, np.int64); Z = np.asarray(remnant_Z, np.int64)
    tA = np.asarray(target_A, np.int64); tZ = np.asarray(target_Z, np.int64)
    nuc = (np.abs(pdg) >= 1000000000) & m
    tgt_pdg = 1000000000 + tZ * 10000 + tA * 10
    tgt_in_list = ((pdg == tgt_pdg[:, None]) & m).any(1)
    cls = np.zeros(len(rp), np.int64)
    cls[rp & (A == tA) & (Z == tZ)] = 1
    ab = ~rp
    cls[ab & (A > 0)] = 3
    ab0 = ab & (A <= 0)
    cls[ab0 & tgt_in_list] = 2
    cls[ab0 & ~tgt_in_list & nuc.any(1)] = 4
    cls[ab0 & ~nuc.any(1)] = 5
    return cls


def intact_mask(raw):
    """[N] bool: the residual is the target nucleus (remnant (A, Z) == target (A, Z) from initial_pdg). Needs remnant_A,
    remnant_Z and initial_pdg in raw (the bank reader provides all three); missing fields raise (no silent default)."""
    for k in ('remnant_A', 'remnant_Z', 'initial_pdg'):
        if k not in raw:
            raise KeyError(f'rsmear v2 intact-target exemption needs raw[{k!r}]')
    A_t, Z_t = target_AZ(raw['initial_pdg'].long().numpy())
    A_r = raw['remnant_A'].long().numpy(); Z_r = raw['remnant_Z'].long().numpy()
    pres = raw['remnant_present'].numpy().astype(bool) if 'remnant_present' in raw else np.ones(len(A_r), bool)
    return pres & (A_r == A_t) & (Z_r == Z_t)


def smear_raw(raw, sigma, seed, variant, stats=None, salt=0, version=2, exempt_intact=True, e_only_absent=False, classes=False):
    """Bank-reader raw dict (torch tensors: initial_p4 [N,2,4], final_p4 [N,M,4], final_mask [N,M], remnant_A/Z [N],
    initial_pdg [N,2], source_row_id [N]) -> raw with the projectile at the smeared beam energy (visible particles untouched;
    the builder re-closes the remnant). v2 (default): draws keyed by (seed, variant, salt, source_row_id) (hashed_normals;
    salt = salt_of(world, file)), intact-target rows exempt. version=1: the v1 rule bitwise (keyed_normals, no exemption).
    stats (dict) gets counts: events, redrawn, kept_unsmeared, intact_target, intact_exempt, delta_sum, delta_sq."""
    import torch
    ip = raw['initial_p4'].double().numpy(); fp = raw['final_p4'].double().numpy(); fm = raw['final_mask'].numpy().astype(bool)
    V = (fp * fm[..., None]).sum(1)
    A_r = raw['remnant_A'].double().numpy() if 'remnant_A' in raw else np.full(len(ip), 39.0)
    keys = raw['source_row_id'].long().numpy()
    if version == 1:
        intact = (A_r >= 40)
        r = smear_lab(ip[:, 0, 0], V, ip[:, 1, 0], A_r, sigma, draws=keyed_normals(keys, seed, variant))
        r['version'] = VERSION_V1
    else:
        intact = intact_mask(raw)
        absent = None
        if classes:                                           # v2.2: residual classes (residual_classes); overrides e_only_absent
            A_t, Z_t = target_AZ(raw['initial_pdg'].long().numpy())
            rpres = raw['remnant_present'].numpy().astype(bool) if 'remnant_present' in raw else np.ones(len(ip), bool)
            cls = residual_classes(raw['final_pdg'].numpy(), raw['final_mask'].numpy(), rpres, raw['remnant_A'].numpy(),
                                   raw['remnant_Z'].numpy(), A_t, Z_t)
            intact = intact | (cls == 2)
            absent = (cls == 4) | (cls == 5)
            if stats is not None:
                cc = stats.setdefault('rsmear_classes', {CLASS_NAMES[k]: 0 for k in CLASS_NAMES})
                for k, v in zip(*np.unique(cls, return_counts=True)):
                    cc[CLASS_NAMES[int(k)]] += int(v)
        elif e_only_absent:                                     # v2.1: remnant-absent rows get the E-only symmetric draw
            absent = ~(raw['remnant_present'].numpy().astype(bool)) if 'remnant_present' in raw else (A_r <= 0)
        r = smear_lab(ip[:, 0, 0], V, ip[:, 1, 0], A_r, sigma, draws=hashed_normals(keys, seed, variant, salt),
                      exempt=intact if exempt_intact else None, f32=raw['initial_p4'].dtype == torch.float32, e_only=absent)
        if raw['initial_p4'].dtype == torch.float32 and stats is not None:     # what the float32 rule changed vs the float64 rule
            r64 = smear_lab(ip[:, 0, 0], V, ip[:, 1, 0], A_r, sigma, draws=hashed_normals(keys, seed, variant, salt),
                            exempt=intact if exempt_intact else None, e_only=absent)
            r['f32_edge_redrawn'] = int(((r['tries'] > 1) & (r64['tries'] <= 1)).sum())
            r['f32_edge_kept_unsmeared'] = int((r['kept0'] & ~r64['kept0']).sum())
            r['f32_edge_changed'] = int((r['E_new'] != r64['E_new']).sum())
    out = dict(raw)
    out['initial_p4'] = torch.as_tensor(apply_lab_event(ip, r['E_new'])).to(raw['initial_p4'].dtype)
    dE = r['E_new'] - ip[:, 0, 0]
    # stored remnant columns follow the closure (the builder checks them): p_r = p_in - sum visible, so p_rz and E_r move by dE
    if 'remnant_p3' in raw:
        rp = raw['remnant_p3'].double().clone(); rp[:, 2] += torch.as_tensor(dE); out['remnant_p3'] = rp.to(raw['remnant_p3'].dtype)
    if 'remnant_p4' in raw:
        rq = raw['remnant_p4'].double().clone(); rq[:, 0] += torch.as_tensor(dE); rq[:, 3] += torch.as_tensor(dE)
        out['remnant_p4'] = rq.to(raw['remnant_p4'].dtype)
    if stats is not None:
        h = stats.setdefault('rsmear', dict(version=r['version'], sigma=sigma, variant=int(variant), seed=int(seed), events=0, redrawn=0,
                                            kept_unsmeared=0, intact_target=0, intact_exempt=0, delta_sum=0.0, delta_sq=0.0,
                                            exempt_rule='remnant (A,Z) == target (A,Z)' if version != 1 else 'none (v1)'))
        h['events'] += int(len(ip)); h['redrawn'] += int((r['tries'] > 1).sum()); h['kept_unsmeared'] += int(r['kept0'].sum())
        h['intact_target'] += int(np.asarray(intact).sum()); h['intact_exempt'] += int(r['exempt'].sum())
        h['delta_sum'] += float(r['delta'].sum()); h['delta_sq'] += float((r['delta'] ** 2).sum())
        for k in ('f32_edge_redrawn', 'f32_edge_kept_unsmeared', 'f32_edge_changed'):
            h[k] = h.get(k, 0) + int(r.get(k, 0))
        h['e_only_smear'] = h.get('e_only_smear', 0) + int(np.asarray(r.get('e_only', np.zeros(0, bool))).sum())
    return out
