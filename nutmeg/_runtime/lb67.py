"""Test 67 (DESIGN67): exact feasibility of the topology block T's species lists (version lb67-v1).

Tokens: the 31 catalog particle classes in ascending catalog index (PART = [1..30, 272]); token j in 0..30, EOS = 31, BOS = 32.
A list is the multiset of the event's non-remnant particles; the remnant is the catalog nucleus with the remaining (A, Z) =
target + projectile - particles, lepton-exact (Le = Lmu = 0 left), as in the bank (one nucleus per row, in the last slot).

Table (float64, exact): P[j, s, Y] = mass of the lightest multiset of <= s particles of token classes >= j with totals
Y = (B, Q, Le, Lmu) on a bounded grid (a state outside it is infeasible), j = 31 = no class left (only the empty multiset):
    P[31, s] = delta(Y = 0);  P[j, 0] = delta(Y = 0);  P[j, s] = min(P[j + 1, s], m_j + P[j, s - 1](Y - q_j)).
Lightest completion of a state (next class >= j, s slots left, remnant ledger X = (Q, B, Le, Lmu), projectile energy E):
    LC(j, s, X, E) = min over catalog nuclei n of P[j, s, X - q_n] + floor(A_n, E)
floor = the bank's continuum floor (lb65.floor, the GENIE target-rest removal envelope); it is below the ground mass of every
catalog nucleus, so it is the lower remnant mass of either mode.
Masks (state after t particles: last token j_t (0 at the start), s = 32 - t slots left, ledger X, M = sum of reference masses
so far, W = initial invariant mass):
    token j allowed  iff j >= j_t, s >= 1 and M + m_j + LC(j, s - 1, X - q_j, E) <= W + TOL
    EOS allowed      iff X is a lepton-exact catalog nucleus and M + floor(A_X, E) <= W + TOL
    mode (after EOS) ground iff M + ref(remnant) <= W + TOL, continuum iff M + floor(A_rem, E) <= W + TOL
An allowed token always has a completion inside the grid whose first element is allowed at the next state (the DP path), so
sampling cannot dead-end (S67-2 checks it); teacher forcing and sampling call the same functions.
Test 74 (source74): the residual set is a property of the TARGET (LB74_TARGET, default 'ar40' = lb67-v2 exactly):
  'free_p' / 'free_n'  free nucleon: the only residual is the NULL residual (A = Z = 0). EOS iff the remaining ledger
                       (Q, B, Le, Lmu) is exactly 0; floor 0; the mode is 'ground' (deterministic); INIT = the initial-state
                       ledger of (projectile LB74_PROJ, default 14, + target nucleon); M_T = the nucleon's reference mass.
                       Lightest completions use the same P table (target-independent) with the null residual only.
With LB74_TARGET unset every value is lb67-v2's (the completion nuclei, floors and INIT are the attributes cA / cZ / cfloor /
INIT, equal to nucA / nucZ / floor / INIT for Ar40).
"""
from __future__ import annotations

import math
import os

import torch

import lb65

VERSION = 'lb67-v2'                # v2: lepton grid +-3 (v1 +-2 excluded 4 training rows, census 1)
CATALOG = lb65.CATALOG
S_MAX = 32                       # non-remnant particles per event (table width 33 = 32 + remnant)
NTOK = 31
EOS, BOS = 31, 32
INIT = (18, 40, 0, 1)            # remnant ledger (Q, B, Le, Lmu) of numu + Ar40 before any particle
B_RANGE = (-8, 36)               # completion totals grid (B, Q, Le, Lmu)
Q_RANGE = (-16, 36)
L_RANGE = (-3, 3)
TOL = 1e-6                       # GeV, energy-mask tolerance (rounding of reference masses)
CACHE = os.environ.get('LB67_CACHE', '${NUTMEG_WORK_DIR:-/tmp/nutmeg}/runs/test67_factorised_topology/results/lb67_tables_v2.pt')
TARGET = os.environ.get('LB74_TARGET', 'ar40')   # Test 74: 'ar40' (lb67-v2) | 'free_p' | 'free_n'
PROJ = int(os.environ.get('LB74_PROJ', '14'))
assert TARGET in ('ar40', 'free_p', 'free_n'), TARGET


class Tables:
    def __init__(self, dev='cpu', cache=CACHE, build=True):
        c = torch.load(CATALOG, map_location='cpu', weights_only=False)
        pdg = c['pdg'].long()
        ref = c['reference_mass'].double()
        n = len(pdg)
        nuc = pdg >= 1000000000
        q = torch.zeros(n, 4, dtype=torch.long)                # (Q, B, Le, Lmu)
        for i, p in enumerate(pdg.tolist()):
            if p >= 1000000000:
                Z, A = (p // 10000) % 1000, (p // 10) % 1000
                q[i] = torch.tensor((Z, A, 0, 0))
            else:
                q[i] = torch.tensor(lb65.PARTICLE_Q[p])
        assert not any(abs(int(p)) in (15, 16) for p in pdg), 'tau species in the catalog (Ltau not tracked)'
        self.pdg, self.ref, self.q, self.nuc = pdg, ref, q, nuc
        part = [i for i in range(n) if not nuc[i] and pdg[i] != 0]
        assert len(part) == NTOK, len(part)
        self.part = torch.tensor(part)                          # token j -> catalog class
        self.tok_of_class = torch.full((n,), -1, dtype=torch.long)
        self.tok_of_class[self.part] = torch.arange(NTOK)
        self.qtok = q[self.part]                                # [31, 4] (Q, B, Le, Lmu)
        self.mtok = ref[self.part]                              # [31] reference masses
        ia = [i for i, p in enumerate(pdg.tolist()) if p == 1000180400]
        self.M_T = float(ref[ia[0]])
        self.EN = math.hypot(lb65.M_N, lb65.P_FERMI)
        # nuclei: unique (A, Z); the remnant class of an (A, Z) = the class the bank uses (Ar40: 271, the larger index)
        az = {}
        for i in nuc.nonzero().flatten().tolist():
            k = (int(q[i, 1]), int(q[i, 0]))
            az[k] = max(az.get(k, -1), i)
        dup = [k for k in az if sum(1 for i in nuc.nonzero().flatten().tolist() if (int(q[i, 1]), int(q[i, 0])) == k) > 1]
        assert dup == [(40, 18)], dup
        self.nucA = torch.tensor([k[0] for k in az], dtype=torch.long)
        self.nucZ = torch.tensor([k[1] for k in az], dtype=torch.long)
        self.nucCls = torch.tensor([az[k] for k in az], dtype=torch.long)
        self.nucRef = ref[self.nucCls]
        # Test 74: the target's residual set (completion residuals cA / cZ with floor cfloor), INIT, M_T, W offset
        self.target = TARGET
        self.free = TARGET != 'ar40'
        if self.free:
            tpdg = 2212 if TARGET == 'free_p' else 2112
            it = [i for i, p in enumerate(pdg.tolist()) if p == tpdg]
            self.M_T = float(ref[it[0]])
            self.INIT = tuple(int(a) + int(b) for a, b in zip(lb65.PARTICLE_Q[PROJ], lb65.PARTICLE_Q[tpdg]))
            self.cA = torch.zeros(1, dtype=torch.long)
            self.cZ = torch.zeros(1, dtype=torch.long)
            self.W_OFF = self.M_T
        else:
            self.INIT = INIT
            self.cA, self.cZ = self.nucA, self.nucZ
            self.W_OFF = 37.2
        self.amax, self.zmin, self.zmax = int(self.nucA.max()), int(self.nucZ.min()), int(self.nucZ.max())
        self.azcls = torch.full((self.amax + 1, self.zmax + 1), -1, dtype=torch.long)
        self.azcls[self.nucA, self.nucZ] = self.nucCls
        self.shape = (B_RANGE[1] - B_RANGE[0] + 1, Q_RANGE[1] - Q_RANGE[0] + 1, L_RANGE[1] - L_RANGE[0] + 1, L_RANGE[1] - L_RANGE[0] + 1)
        self.G = self.shape[0] * self.shape[1] * self.shape[2] * self.shape[3]
        if cache and os.path.exists(cache):
            d = torch.load(cache, map_location='cpu', weights_only=False)
            assert d['version'] == VERSION and tuple(d['shape']) == self.shape and torch.equal(d['part'], self.part)
            P = d['P']
        else:
            assert build, 'lb67 table cache missing'
            P = self._dp()
            if cache:
                os.makedirs(os.path.dirname(cache), exist_ok=True)
                torch.save(dict(version=VERSION, shape=self.shape, part=self.part, P=P), cache + f'.tmp{os.getpid()}')
                os.replace(cache + f'.tmp{os.getpid()}', cache)
        self.to(dev, P)

    # ------------------------------------------------------------------------------------------------ build
    def _shift(self, T, d):
        """out[Y] = T[Y - d] over the 4 trailing grid dims, +inf outside (d = (B, Q, Le, Lmu) ints)."""
        out = torch.full_like(T, math.inf)
        src, dst = [], []
        for k in range(4):
            L = T.shape[k - 4]
            dk = int(d[k])
            if abs(dk) >= L:
                return out
            if dk >= 0:
                src.append(slice(0, L - dk)); dst.append(slice(dk, L))
            else:
                src.append(slice(-dk, L)); dst.append(slice(0, L + dk))
        out[(Ellipsis,) + tuple(dst)] = T[(Ellipsis,) + tuple(src)]
        return out

    def _dp(self):
        P = torch.full((NTOK + 1, S_MAX + 1) + self.shape, math.inf, dtype=torch.float64)
        o = (-B_RANGE[0], -Q_RANGE[0], -L_RANGE[0], -L_RANGE[0])
        P[:, :, o[0], o[1], o[2], o[3]] = 0.0                   # the empty multiset, every j and s
        for j in range(NTOK - 1, -1, -1):
            d = (int(self.qtok[j, 1]), int(self.qtok[j, 0]), int(self.qtok[j, 2]), int(self.qtok[j, 3]))
            m = float(self.mtok[j])
            for s in range(1, S_MAX + 1):
                P[j, s] = torch.minimum(P[j + 1, s], self._shift(P[j, s - 1], d) + m)
        return P

    def to(self, dev, P=None):
        self.dev = torch.device(dev)
        if P is None:
            P = self.Pf.view((NTOK + 1, S_MAX + 1) + self.shape)
        self.Pf = P.reshape((NTOK + 1) * (S_MAX + 1), self.G).to(self.dev)
        for k in ('qtok', 'mtok', 'nucA', 'nucZ', 'nucCls', 'nucRef', 'azcls', 'part', 'tok_of_class', 'ref', 'q', 'nuc', 'pdg', 'cA', 'cZ'):
            setattr(self, k, getattr(self, k).to(self.dev))
        st = self.shape
        self.stride = torch.tensor((st[1] * st[2] * st[3], st[2] * st[3], st[3], 1), device=self.dev)
        self.lo = torch.tensor((B_RANGE[0], Q_RANGE[0], L_RANGE[0], L_RANGE[0]), device=self.dev)
        self.hi = torch.tensor((B_RANGE[1], Q_RANGE[1], L_RANGE[1], L_RANGE[1]), device=self.dev)
        return self

    def nbytes(self):
        return self.Pf.numel() * self.Pf.element_size()

    # ------------------------------------------------------------------------------------------------ physics
    def energy(self, W):
        W = W.double()
        return (W.square() + self.M_T ** 2) / (2 * self.M_T) - self.M_T

    def floor(self, A, E):
        L = (self.M_T - (40 - A.double()) * self.EN - lb65.TOL).clamp_min(0)
        return (L.square() - (self.M_T + 2 * E.double() - L).square()).clamp_min(0).sqrt()

    def cfloor(self, A, E):
        """Lower mass of the completion residual (A) of this target: the Ar40 envelope, or 0 (null residual, free nucleon)."""
        if self.free:
            return torch.zeros(torch.broadcast_shapes(A.shape, E.shape), dtype=torch.float64, device=self.dev)
        return self.floor(A, E)

    def remnant(self, X):
        """X [..., 4] (Q, B, Le, Lmu) -> catalog class of the lepton-exact nucleus (A, Z) = (X_B, X_Q), -1 if none.
        Free nucleon (Test 74): 0 (the null residual) iff X == 0, else -1."""
        if self.free:
            z = (X == 0).all(-1)
            return torch.where(z, torch.zeros_like(X[..., 0]), torch.full_like(X[..., 0], -1))
        A, Z = X[..., 1], X[..., 0]
        ok = (A >= 0) & (A <= self.amax) & (Z >= 0) & (Z <= self.zmax) & (X[..., 2] == 0) & (X[..., 3] == 0)
        c = self.azcls[A.clamp(0, self.amax), Z.clamp(0, self.zmax)]
        return torch.where(ok, c, torch.full_like(c, -1))

    # ------------------------------------------------------------------------------------------------ queries
    def LC(self, j, s, X, E, chunk=16384):
        """Lightest completion [N] (float64, +inf if none) of states j [N] (next class >= j, 0..31), s [N] (slots, 0..32),
        X [N, 4] ledger (Q, B, Le, Lmu), E [N] projectile energy."""
        N = len(j)
        out = torch.empty(N, dtype=torch.float64, device=self.dev)
        lo, hi, st = self.lo.tolist(), self.hi.tolist(), self.stride.tolist()
        for a in range(0, N, chunk):
            b = min(N, a + chunk)
            Xa = X[a:b].long()
            yb = Xa[:, 1:2] - self.cA[None]                  # completion totals per nucleus [n, nN] (B, Q); Le, Lmu per row
            yq = Xa[:, 0:1] - self.cZ[None]
            yl, ym = Xa[:, 2], Xa[:, 3]
            okr = (yl >= lo[2]) & (yl <= hi[2]) & (ym >= lo[3]) & (ym <= hi[3])
            ok = (yb >= lo[0]) & (yb <= hi[0]) & (yq >= lo[1]) & (yq <= hi[1]) & okr[:, None]
            g = (yb - lo[0]) * st[0] + (yq - lo[1]) * st[1] + ((yl - lo[2]) * st[2] + (ym - lo[3]))[:, None]
            row = (j[a:b].long() * (S_MAX + 1) + s[a:b].long().clamp(0, S_MAX))[:, None]
            v = self.Pf[row, g.clamp(0, self.G - 1)]
            v = torch.where(ok, v, torch.full_like(v, math.inf))
            fl = self.cfloor(self.cA[None], E[a:b, None])
            out[a:b] = (v + fl).amin(1)
        return out

    def masks(self, jl, s, X, M, W, E, chunk=1024):
        """Allowed next tokens [N, 32] (31 classes + EOS) of states (last token jl (0 at the start), slots left s, ledger X,
        mass so far M, W, E), and the state's own lightest completion LCs [N] (classes >= jl, s slots; slack = W - M - LCs).
        Fused form of masks_ref (identical values): the nucleus floors are computed once per state and shared by its 31
        candidates, and the candidate and state completions are gathered in one pass per chunk of states."""
        N = len(jl)
        allowed = torch.empty(N, NTOK + 1, dtype=torch.bool, device=self.dev)
        lcs_out = torch.empty(N, dtype=torch.float64, device=self.dev)
        lo, hi, st = self.lo.tolist(), self.hi.tolist(), self.stride.tolist()
        qb, qq, ql, qm = (self.qtok[:, k] for k in (1, 0, 2, 3))
        jt = torch.arange(NTOK, device=self.dev)
        for a in range(0, N, chunk):
            b = min(N, a + chunk)
            Xa, sa, ja = X[a:b].long(), s[a:b].long(), jl[a:b].long()
            Ea, Ma, Wa = E[a:b], M[a:b], W[a:b]
            n = b - a
            fl = self.cfloor(self.cA[None], Ea[:, None])                      # [n, nN]
            # completion totals after candidate j: (X - q_j) - q_nucleus; columns 0..30 candidates, 31 = the state itself
            xb = torch.cat((Xa[:, 1:2] - qb[None], Xa[:, 1:2]), 1)              # [n, 32]
            xq = torch.cat((Xa[:, 0:1] - qq[None], Xa[:, 0:1]), 1)
            xl = torch.cat((Xa[:, 2:3] - ql[None], Xa[:, 2:3]), 1)
            xm = torch.cat((Xa[:, 3:4] - qm[None], Xa[:, 3:4]), 1)
            jj = torch.cat((jt[None].expand(n, -1), ja[:, None]), 1)
            ss = torch.cat(((sa - 1).clamp_min(0)[:, None].expand(n, NTOK), sa[:, None]), 1)
            yb = xb[..., None] - self.cA[None, None]                            # [n, 32, nN]
            yq = xq[..., None] - self.cZ[None, None]
            okl = (xl >= lo[2]) & (xl <= hi[2]) & (xm >= lo[3]) & (xm <= hi[3])
            ok = (yb >= lo[0]) & (yb <= hi[0]) & (yq >= lo[1]) & (yq <= hi[1]) & okl[..., None]
            g = (yb - lo[0]) * st[0] + (yq - lo[1]) * st[1] + ((xl - lo[2]) * st[2] + (xm - lo[3]))[..., None]
            row = (jj * (S_MAX + 1) + ss.clamp(0, S_MAX))[..., None]
            v = self.Pf[row, g.clamp(0, self.G - 1)]
            v = torch.where(ok, v, torch.full_like(v, math.inf))
            lc = (v + fl[:, None, :]).amin(2)                                   # [n, 32]
            tok_ok = (jt[None] >= ja[:, None]) & (sa[:, None] >= 1) & (Ma[:, None] + self.mtok[None] + lc[:, :NTOK] <= Wa[:, None] + TOL)
            rc = self.remnant(Xa)
            eos_ok = (rc >= 0) & (Ma + self.cfloor(Xa[:, 1], Ea) <= Wa + TOL)
            allowed[a:b, :NTOK] = tok_ok
            allowed[a:b, NTOK] = eos_ok
            lcs_out[a:b] = lc[:, NTOK]
        return allowed, lcs_out

    def masks_ref(self, jl, s, X, M, W, E):
        """Reference implementation of masks (unfused; used by the equality check)."""
        N = len(jl)
        Xc = (X[:, None, :] - self.qtok[None]).reshape(N * NTOK, 4)
        jc = torch.arange(NTOK, device=self.dev).repeat(N)
        sc = (s - 1).clamp_min(0).repeat_interleave(NTOK)
        lc = self.LC(jc, sc, Xc, E.repeat_interleave(NTOK)).view(N, NTOK)
        tok_ok = (torch.arange(NTOK, device=self.dev)[None] >= jl[:, None]) & (s[:, None] >= 1) & \
                 (M[:, None] + self.mtok[None] + lc <= W[:, None] + TOL)
        rc = self.remnant(X)
        eos_ok = (rc >= 0) & (M + self.cfloor(X[:, 1], E) <= W + TOL)
        lcs = self.LC(jl, s, X, E)
        return torch.cat((tok_ok, eos_ok[:, None]), 1), lcs

    def mode_masks(self, X, M, W, E):
        """[N, 2] (ground, continuum) after EOS at ledger X."""
        rc = self.remnant(X)
        if self.free:                                   # null residual: ground only (no mass, no continuum)
            g = (rc >= 0) & (M <= W + TOL)
            return torch.stack((g, torch.zeros_like(g)), 1)
        ref = self.ref[rc.clamp_min(0)]
        g = (rc >= 0) & (M + ref <= W + TOL)
        c = (rc >= 0) & (M + self.floor(X[:, 1], E) <= W + TOL)
        return torch.stack((g, c), 1)


_T = {}


def tables(dev='cpu'):
    k = str(torch.device(dev))
    if k not in _T:
        _T[k] = Tables(dev)
    return _T[k]
