"""Test 65 free chooser: exact conservation tables and the lightest valid completion (DESIGN65 Change 2).

Catalog quantum numbers (charge Q, baryon number B, lepton numbers Le, Lmu; no tau species in the catalog, so Ltau = 0 is
asserted) for the 277 classes of runs/test59_recursive_subsystems/data/catalog_cache.pt, from the PDG codes only:
particles from a fixed PDG table (32 codes, standard quantum numbers), nuclei from 10LZZZAAAI (L = 0 for every catalog
nucleus, asserted). Class 0 (pdg 0) is the padding class: never an option.

Remnant lower mass. A nucleus in the remnant slot is fixed-mass (ground state = catalog reference mass) or variable-mass
(effective closure) with the lower bound of the GENIE target-rest removal envelope (nutmeg/data/
full_event_cm_nuclear_support.py, the bank's own support contract):
    L(A) = max(M_Ar40 - (40 - A) * hypot(m_n, 1 GeV) - 5e-5, 0),   floor(A, E) = sqrt(max(L^2 - (M_Ar40 + 2E - L)^2, 0)),
E = the projectile energy in the target rest frame = (W^2 + M^2) / (2M) - M (W = initial-state invariant mass). It depends on
the class through A only, and on the initial state; S0-1 checks it equals the data's mass_lower on every variable remnant.

Lightest valid completion of the implied remnant state X = (A, Z, Le, Lmu) after an object, with s free slots left:
    LC0(X)       = floor(A, E)                        if (A, Z) is a catalog nucleus and Le = Lmu = 0, else +inf   (k = 0)
    LC1(X)       = min_x [m_x + floor(A - B_x, E)]    over particles x making the rest a catalog nucleus, lepton-exact (k = 1)
    LC2(X, s)    = min over <= s particles + one catalog nucleus (photons pad to >= 2 at zero cost)          (k >= 2, s >= 2)
LC2 = min_{A_c} [floor(A_c, E) + R_s(A_c)[X]], R_s(A_c)[X] = min over catalog Z_c of P_s(X - (A_c, Z_c, 0, 0)), P_s = the
lightest multiset of <= s catalog particles with the given quantum numbers (dynamic programme on a bounded grid; a state
outside the grid is infeasible, which can only make a bound larger, so S0-1 would see it as a counterexample).
Anchor completion (features, not support): the same with every nucleus at its catalog reference (ground) mass.
"""
from __future__ import annotations

import math

import torch

CATALOG = '${NUTMEG_WORK_DIR:-/tmp/nutmeg}/runs/test59_recursive_subsystems/data/catalog_cache.pt'
# PDG code -> (Q, B, Le, Lmu)
PARTICLE_Q = {
    0: (0, 0, 0, 0),
    -3122: (0, -1, 0, 0), -2212: (-1, -1, 0, 0), -2112: (0, -1, 0, 0), -321: (-1, 0, 0, 0), -311: (0, 0, 0, 0),
    -211: (-1, 0, 0, 0), -13: (1, 0, 0, -1), -12: (0, 0, -1, 0), -11: (1, 0, -1, 0), 11: (-1, 0, 1, 0), 13: (-1, 0, 0, 1),
    14: (0, 0, 0, 1), -14: (0, 0, 0, -1), 22: (0, 0, 0, 0), 111: (0, 0, 0, 0), 130: (0, 0, 0, 0), 211: (1, 0, 0, 0),
    311: (0, 0, 0, 0), 321: (1, 0, 0, 0), 411: (1, 0, 0, 0), 421: (0, 0, 0, 0), 431: (1, 0, 0, 0), 2112: (0, 1, 0, 0),
    2212: (1, 1, 0, 0), 3112: (-1, 1, 0, 0), 3122: (0, 1, 0, 0), 3212: (0, 1, 0, 0), 3222: (1, 1, 0, 0),
    4122: (1, 1, 0, 0), 4212: (1, 1, 0, 0), 4222: (2, 1, 0, 0)}
M_N = 0.9395654204788153          # neutron mass of the envelope (nuclear_support.nucleon_energy_max)
P_FERMI = 1.0
TOL = 5e-5
A_T, Z_T = 40, 18                 # Ar40 target; numu projectile: (Q, B, Le, Lmu) = (0, 0, 0, 1)
INIT = (Z_T, A_T, 0, 1)           # initial (Q, B, Le, Lmu) of the remnant ledger
# DP grid: remaining baryon number a, charge z, Le, Lmu
A_RANGE = (-4, 48)
Z_RANGE = (-24, 72)
L_RANGE = (-3, 3)
S_MAX = 32                        # max non-remnant slots (slot table width 33 = 32 + remnant)


class Tables:
    def __init__(self, path=CATALOG, dev='cpu', s_max=S_MAX, anchors=True):
        c = torch.load(path, map_location='cpu', weights_only=False)
        self.pdg = c['pdg'].long()
        self.ref = c['reference_mass'].double()
        n = len(self.pdg)
        self.nuc = self.pdg >= 1000000000
        q = torch.zeros(n, 4, dtype=torch.long)
        for i, p in enumerate(self.pdg.tolist()):
            if p >= 1000000000:
                assert (p // 10000000) % 10 == 0 and p % 10 == 0, ('hypernucleus / isomer in catalog', p)
                Z, A = (p // 10000) % 1000, (p // 10) % 1000
                q[i] = torch.tensor((Z, A, 0, 0))
            else:
                assert p in PARTICLE_Q, ('PDG code without a quantum-number entry', p)
                q[i] = torch.tensor(PARTICLE_Q[p])
        self.q = q                                            # [n, 4] = (Q, B, Le, Lmu)
        self.A = torch.where(self.nuc, q[:, 1], torch.zeros_like(q[:, 1]))
        self.Z = torch.where(self.nuc, q[:, 0], torch.zeros_like(q[:, 0]))
        self.part = (~self.nuc) & (self.pdg != 0)            # completion particles (class 0 = padding excluded)
        ia = [i for i, p in enumerate(self.pdg.tolist()) if p == 1000180400]
        assert len(ia) >= 1 and len(set(float(self.ref[i]) for i in ia)) == 1   # Ar40 appears twice (classes 31, 271)
        self.M_T = float(self.ref[ia[0]])                     # Ar40 ground mass (catalog reference = AME2020)
        self.EN = math.hypot(M_N, P_FERMI)
        self.dev = dev
        self.s_max = s_max
        self.lo = torch.tensor((A_RANGE[0], Z_RANGE[0], L_RANGE[0], L_RANGE[0]))
        self.shape = (A_RANGE[1] - A_RANGE[0] + 1, Z_RANGE[1] - Z_RANGE[0] + 1, L_RANGE[1] - L_RANGE[0] + 1,
                      L_RANGE[1] - L_RANGE[0] + 1)
        # nucleus lookup on (A, Z)
        self.nucAZ = torch.zeros(self.shape[0], self.shape[1], dtype=torch.bool)
        self.refAZ = torch.full(self.shape[:2], math.inf, dtype=torch.float64)
        for i in self.nuc.nonzero().flatten().tolist():
            a, z = int(self.A[i]) - A_RANGE[0], int(self.Z[i]) - Z_RANGE[0]
            self.nucAZ[a, z] = True
            self.refAZ[a, z] = self.ref[i]
        self.Ac = sorted(set(int(self.A[i]) for i in self.nuc.nonzero().flatten().tolist()))
        self._dp()
        self._R = {}
        self._RA = {}
        self.anchors = anchors

    # ---------------------------------------------------------------------------------------------- nuclear floor
    def L(self, A):
        return (self.M_T - (A_T - A.double()) * self.EN - TOL).clamp_min(0)

    def energy(self, W):
        W = W.double()
        return (W.square() + self.M_T ** 2) / (2 * self.M_T) - self.M_T

    def floor(self, A, E):
        """Remnant lower mass for nucleus mass number A [..] at projectile energy E [..] (broadcast)."""
        L = self.L(A)
        return (L.square() - (self.M_T + 2 * E.double() - L).square()).clamp_min(0).sqrt()

    # ---------------------------------------------------------------------------------------------- particle DP
    def _shift(self, T, d, fill=math.inf):
        """out[x] = T[x - d] (d a 4-vector of ints), +inf outside."""
        out = torch.full_like(T, fill)
        src, dst = [], []
        for k in range(4):
            L = T.shape[k + (T.dim() - 4)]
            dk = int(d[k])
            if dk >= 0:
                src.append(slice(0, L - dk)); dst.append(slice(dk, L))
            else:
                src.append(slice(-dk, L)); dst.append(slice(0, L + dk))
        pre = (slice(None),) * (T.dim() - 4)
        out[pre + tuple(dst)] = T[pre + tuple(src)]
        return out

    def _dp(self):
        """P[s] = lightest multiset of <= s catalog particles with quantum numbers (B, Q, Le, Lmu) = grid point."""
        P0 = torch.full(self.shape, math.inf, dtype=torch.float64)
        o = (-self.lo).tolist()
        P0[o[0], o[1], o[2], o[3]] = 0.0
        parts = self.part.nonzero().flatten().tolist()
        self.parts = parts
        steps = [((int(self.q[i, 1]), int(self.q[i, 0]), int(self.q[i, 2]), int(self.q[i, 3])), float(self.ref[i]))
                 for i in parts]
        P = [P0]
        for s in range(1, self.s_max + 1):
            prev = P[-1]
            cur = prev.clone()
            for d, m in steps:
                cur = torch.minimum(cur, self._shift(prev, d) + m)
            P.append(cur)
        self.P = torch.stack(P)                               # [s_max + 1, *grid]

    def R(self, s):
        """[len(Ac), *grid]: min over catalog Z_c of P_s(X - (A_c, Z_c, 0, 0)), per catalog A_c."""
        if s not in self._R:
            Ps = self.P[s]
            out = torch.full((len(self.Ac),) + self.shape, math.inf, dtype=torch.float64)
            for i in self.nuc.nonzero().flatten().tolist():
                k = self.Ac.index(int(self.A[i]))
                out[k] = torch.minimum(out[k], self._shift(Ps, (int(self.A[i]), int(self.Z[i]), 0, 0)))
            self._R[s] = out
        return self._R[s]

    def RA(self, s):
        """Anchor table [*grid]: min over catalog nuclei c of ref_c + P_s(X - q_c)."""
        if s not in self._RA:
            Ps = self.P[s]
            out = torch.full(self.shape, math.inf, dtype=torch.float64)
            for i in self.nuc.nonzero().flatten().tolist():
                out = torch.minimum(out, self._shift(Ps, (int(self.A[i]), int(self.Z[i]), 0, 0)) + float(self.ref[i]))
            self._RA[s] = out
        return self._RA[s]

    # ---------------------------------------------------------------------------------------------- queries
    def idx(self, X):
        """X [N, 4] = (Q, B, Le, Lmu) remnant ledger -> grid index [N, 4] (a, z, le, lmu) and in-grid flag [N]."""
        g = torch.stack((X[:, 1], X[:, 0], X[:, 2], X[:, 3]), 1) - self.lo[None]
        ok = ((g >= 0) & (g < torch.tensor(self.shape)[None])).all(1)
        return g.clamp_min(0).minimum(torch.tensor(self.shape)[None] - 1), ok

    def is_nucleus(self, X):
        g, ok = self.idx(X)
        return ok & self.nucAZ[g[:, 0], g[:, 1]] & (X[:, 2] == 0) & (X[:, 3] == 0)

    def LC0(self, X, E):
        return torch.where(self.is_nucleus(X), self.floor(X[:, 1], E), torch.full_like(E, math.inf, dtype=torch.float64))

    def LC1(self, X, E, anchor=False):
        best = torch.full((len(X),), math.inf, dtype=torch.float64)
        for i in self.parts:
            Y = X - self.q[i][None]
            ok = self.is_nucleus(Y)
            if anchor:
                g, _ = self.idx(Y)
                rest = self.refAZ[g[:, 0], g[:, 1]]
            else:
                rest = self.floor(Y[:, 1], E)
            best = torch.where(ok, torch.minimum(best, float(self.ref[i]) + rest), best)
        return best

    def LC2(self, X, E, s, anchor=False):
        """s free slots (s >= 2 for k >= 2): lightest completion with <= s particles + one catalog nucleus."""
        g, ok = self.idx(X)
        if anchor:
            v = self.RA(s)[g[:, 0], g[:, 1], g[:, 2], g[:, 3]]
        else:
            Rs = self.R(s)[:, g[:, 0], g[:, 1], g[:, 2], g[:, 3]]           # [nAc, N]
            fl = self.floor(torch.tensor(self.Ac)[:, None], E[None])        # [nAc, N]
            v = (Rs + fl).amin(0)
        return torch.where(ok, v, torch.full_like(v, math.inf))


# ================================================================================================ model / geometry bounds
# Compact grid for the model and the TF geometry (B, Q, Le, Lmu); a state outside it is infeasible (masked / +inf bound).
# S0-3 checks that every truth state of every checked row lies inside and that the compact values equal the census values.
CB_RANGE = (-2, 46)
CQ_RANGE = (-16, 60)
CL_RANGE = (-2, 2)
REMNANT_AR40 = 271          # U4: the Ar40 remnant class (class 31, same PDG and mass, never occurs in the data)
CACHE = '${NUTMEG_WORK_DIR:-/tmp/nutmeg}/runs/test65_free_chooser_prob_groups/results/lb65_bounds.pt'
VERSION = 'lb65-bounds-v2'          # v2: LC2 tables in float64 (v1 float32 rounded down caused dead ends at the boundary)


def fingerprint():
    return dict(version=VERSION, catalog=CATALOG, B=CB_RANGE, Q=CQ_RANGE, L=CL_RANGE, S_MAX=S_MAX, grid_census=dict(
        A=A_RANGE, Z=Z_RANGE, L=L_RANGE), M_N=M_N, P_FERMI=P_FERMI, TOL=TOL, remnant_ar40=REMNANT_AR40)


def _down32(x):
    """float64 -> float32 rounded towards -inf (a lower bound stays a lower bound)."""
    y = x.float()
    hi = y.double() > x
    return torch.where(hi, torch.nextafter(y, torch.full_like(y, -math.inf)), y)


def build_compact(tb=None):
    """Compact tables (CPU) from the census Tables (the same dynamic programme, sliced to the compact grid)."""
    tb = tb or Tables(CATALOG)
    b0, q0, l0 = CB_RANGE[0] - A_RANGE[0], CQ_RANGE[0] - Z_RANGE[0], CL_RANGE[0] - L_RANGE[0]
    nb, nq, nl = CB_RANGE[1] - CB_RANGE[0] + 1, CQ_RANGE[1] - CQ_RANGE[0] + 1, CL_RANGE[1] - CL_RANGE[0] + 1
    sl = (slice(b0, b0 + nb), slice(q0, q0 + nq), slice(l0, l0 + nl), slice(l0, l0 + nl))
    Rl, RAl = [], []
    for s in range(S_MAX + 1):                                                                    # [S+1, nAc, ...]
        Rl.append(tb.R(s)[(slice(None),) + sl].clone()); tb._R.pop(s)                         # float64: exact DP identities
        RAl.append(tb.RA(s)[sl].float()); tb._RA.pop(s)                                          # anchors: not bounds
    R, RA = torch.stack(Rl), torch.stack(RAl)
    shape = (nb, nq, nl, nl)
    # LC1 pieces: T1[b] = min over particles x with B_x = b of m_x such that X - q_x is a catalog nucleus, lepton-exact
    ib = torch.arange(nb)[:, None, None, None] + CB_RANGE[0]
    iq = torch.arange(nq)[None, :, None, None] + CQ_RANGE[0]
    ie = torch.arange(nl)[None, None, :, None] + CL_RANGE[0]
    im = torch.arange(nl)[None, None, None, :] + CL_RANGE[0]
    X = torch.stack(torch.broadcast_tensors(iq, ib, ie, im), -1).reshape(-1, 4)                    # (Q, B, Le, Lmu)
    T1 = torch.full((3, X.shape[0]), math.inf, dtype=torch.float64)
    A1 = torch.full((X.shape[0],), math.inf, dtype=torch.float64)
    for i in tb.parts:
        Y = X - tb.q[i][None]
        ok = tb.is_nucleus(Y)
        g, _ = tb.idx(Y)
        rest = tb.refAZ[g[:, 0], g[:, 1]]
        bx = int(tb.q[i, 1])
        T1[bx + 1] = torch.where(ok, torch.minimum(T1[bx + 1], torch.full_like(rest, float(tb.ref[i]))), T1[bx + 1])
        A1 = torch.where(ok, torch.minimum(A1, float(tb.ref[i]) + rest), A1)
    # remnant class / reference per (B, Q) of the compact grid
    azc = torch.full((nb, nq), -1, dtype=torch.long)
    for i in tb.nuc.nonzero().flatten().tolist():
        a, z = int(tb.A[i]) - CB_RANGE[0], int(tb.Z[i]) - CQ_RANGE[0]
        if 0 <= a < nb and 0 <= z < nq and (azc[a, z] < 0 or i == REMNANT_AR40):
            azc[a, z] = i
    assert int(azc[40 - CB_RANGE[0], 18 - CQ_RANGE[0]]) == REMNANT_AR40
    return dict(R=R, RA=RA, T1=T1.reshape((3,) + shape), A1=A1.reshape(shape), azc=azc, Ac=torch.tensor(tb.Ac),
                q=tb.q, ref=tb.ref, nuc=tb.nuc, part=tb.part, M_T=tb.M_T, EN=tb.EN, fp=fingerprint())


def load_compact(path=CACHE, build=True):
    import os
    if os.path.exists(path):
        d = torch.load(path, map_location='cpu', weights_only=False)
        assert d['fp'] == fingerprint(), ('lb65 cache fingerprint mismatch', path)
        return d
    assert build, path
    d = build_compact()
    tmp = path + f'.tmp{os.getpid()}'
    torch.save(d, tmp)
    os.replace(tmp, path)
    return d


class Bounds:
    """Device-side conservation tables: ledger X = (Q, B, Le, Lmu) [..., 4] long, E [...] float64."""

    def __init__(self, dev='cpu', d=None):
        d = d or load_compact()
        self.dev = torch.device(dev)
        t = lambda x: x.to(self.dev)  # noqa: E731
        self.R, self.RA, self.T1, self.A1, self.azc, self.Ac = t(d['R']), t(d['RA']), t(d['T1']), t(d['A1']), t(d['azc']), t(d['Ac'])
        self.q, self.ref, self.nuc, self.part = t(d['q']), t(d['ref']), t(d['nuc']), t(d['part'])
        self.M_T, self.EN = d['M_T'], d['EN']
        self.shape = tuple(self.A1.shape)
        self.lo = torch.tensor((CQ_RANGE[0], CB_RANGE[0], CL_RANGE[0], CL_RANGE[0]), device=self.dev)   # (Q, B, Le, Lmu)
        self.hi = torch.tensor((CQ_RANGE[1], CB_RANGE[1], CL_RANGE[1], CL_RANGE[1]), device=self.dev)
        self.init = torch.tensor(INIT, device=self.dev)
        self.fp = d['fp']

    def energy(self, W):
        W = W.double()
        return (W.square() + self.M_T ** 2) / (2 * self.M_T) - self.M_T

    def floor(self, A, E):
        L = (self.M_T - (A_T - A.double()) * self.EN - TOL).clamp_min(0)
        return (L.square() - (self.M_T + 2 * E.double() - L).square()).clamp_min(0).sqrt()

    def _ix(self, X):
        ok = ((X >= self.lo) & (X <= self.hi)).all(-1)
        g = (X - self.lo).clamp_min(0).minimum(self.hi - self.lo)
        return g[..., 1], g[..., 0], g[..., 2], g[..., 3], ok          # (b, q, le, lm) indices

    def remnant(self, X):
        """(class [...] long (-1 if X is not a lepton-exact catalog nucleus), ok [...] bool)."""
        b, q, le, lm, ok = self._ix(X)
        c = self.azc[b, q]
        ok = ok & (c >= 0) & (X[..., 2] == 0) & (X[..., 3] == 0)
        return torch.where(ok, c, torch.full_like(c, -1)), ok

    def LC0(self, X, E, ground):
        """STOP bound: the implied remnant at its ground (reference) or continuum (floor) lower mass; +inf if no nucleus."""
        c, ok = self.remnant(X)
        v = torch.where(ground, self.ref[c.clamp_min(0)], self.floor(X[..., 1], E))
        return torch.where(ok, v, torch.full_like(v, math.inf))

    def LC1(self, X, E):
        b, q, le, lm, ok = self._ix(X)
        v = torch.full(X.shape[:-1], math.inf, dtype=torch.float64, device=self.dev)
        for k, bx in enumerate((-1, 0, 1)):
            v = torch.minimum(v, self.T1[k][b, q, le, lm] + self.floor(X[..., 1] - bx, E))
        return torch.where(ok, v, torch.full_like(v, math.inf))

    def AC1(self, X):
        b, q, le, lm, ok = self._ix(X)
        v = self.A1[b, q, le, lm]
        return torch.where(ok, v, torch.full_like(v, math.inf))

    def LC2(self, X, s, E):
        """<= s particles (photons pad) + one catalog nucleus; s [...] long in [0, S_MAX]."""
        b, q, le, lm, ok = self._ix(X)
        s = torch.as_tensor(s, device=self.dev).long().clamp(0, S_MAX).expand(X.shape[:-1])
        Rv = self.R[s[..., None], torch.arange(len(self.Ac), device=self.dev), b[..., None], q[..., None], le[..., None],
                    lm[..., None]].double()                                                    # [..., nAc]
        fl = self.floor(self.Ac.to(self.dev).expand(X.shape[:-1] + (len(self.Ac),)), E[..., None])
        v = (Rv + fl).amin(-1)
        return torch.where(ok, v, torch.full_like(v, math.inf))

    def AC2(self, X, s):
        b, q, le, lm, ok = self._ix(X)
        s = torch.as_tensor(s, device=self.dev).long().clamp(0, S_MAX).expand(X.shape[:-1])
        v = self.RA[s, b, q, le, lm].double()
        return torch.where(ok, v, torch.full_like(v, math.inf))


_BOUNDS = {}


def bounds(dev):
    k = str(torch.device(dev))
    if k not in _BOUNDS:
        _BOUNDS[k] = Bounds(dev)
    return _BOUNDS[k]
