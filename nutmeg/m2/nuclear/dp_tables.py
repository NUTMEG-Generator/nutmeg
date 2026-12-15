"""4D quantum-number DP completion tables, conservation bounds, and Triton isotope kernel.

Promotes ``lb65``, ``lb67``, ``open_remnant91.composition``, and ``open_remnant91.fast_completion``
into clean instance-parameterized classes (zero process-global ``S_MAX`` or ``NTOK`` mutation,
zero ``${NUTMEG_WORK_DIR:-...}`` shell literals, and ``weights_only=True`` tensor cache loads).
"""
from __future__ import annotations

import math
import os
from collections import OrderedDict
from collections.abc import Mapping
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .catalog import (
    INITIAL,
    M_N,
    P_FERMI,
    PARTICLE_Q,
    TOL,
    load_stock_open_catalog_mapping,
    standalone_cache_dir,
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["N"])
    def _minimum(
        a, z, query, groups, costs, energy_ids, remnant, out, N,
        COUNT: tl.constexpr, SLOTS: tl.constexpr, TILE: tl.constexpr, ROWS: tl.constexpr,
    ):
        row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        idx = tl.arange(0, TILE)
        az = idx < COUNT
        valid_row = row < N
        group = tl.load(groups + row, valid_row, 0)
        q = tl.load(query + row * 4, valid_row, 0)
        b = tl.load(query + row * 4 + 1, valid_row, 0)
        e = tl.load(energy_ids + row, valid_row, 0)
        rb = tl.load(a + idx, az, 0)
        rq = tl.load(z + idx, az, 0)
        db = b[:, None] - rb[None, :]
        dq = q[:, None] - rq[None, :]
        good = az[None, :] & valid_row[:, None] & (tl.abs(db) <= SLOTS)
        good = good & (dq >= -SLOTS) & (dq <= 2 * SLOTS)
        address = (group[:, None] * (2 * SLOTS + 1) + db + SLOTS) * (3 * SLOTS + 1) + dq + SLOTS
        p = tl.load(costs + address, good, float("inf"))
        m = tl.load(remnant + e[:, None] * COUNT + idx[None, :], az[None, :] & valid_row[:, None], 0)
        total = tl.where(good, p + m, float("inf"))
        is_nan = total != total
        minimum = tl.min(tl.where(is_nan, float("inf"), total), axis=1)
        any_nan = tl.sum(is_nan.to(tl.int32), axis=1) != 0
        tl.store(out + row, tl.where(any_nan, float("nan"), minimum), valid_row)
else:
    _minimum = None


def hadron_dp(q, masses, slots: int) -> torch.Tensor:
    """Minimum mass of ``<= s`` hadrons, each ``>= j``, at specified net baryon and charge."""
    ntok = len(q)
    shape = (2 * slots + 1, 3 * slots + 1)
    result = np.full((ntok + 1, slots + 1, *shape), np.inf, dtype=np.float64)
    result[:, :, slots, slots] = 0.0
    for j in range(ntok - 1, -1, -1):
        result[j] = result[j + 1]
        charge, baryon, electron, muon = q[j]
        if electron or muon:
            continue
        src, dst = [], []
        for shift, size in zip((baryon, charge), shape, strict=True):
            src.append(slice(max(0, -shift), min(size, size - shift)))
            dst.append(slice(max(0, shift), min(size, size + shift)))
        a, b = src
        c, d = dst
        for budget in range(1, slots + 1):
            np.minimum(
                result[j, budget, c, d],
                result[j, budget - 1, a, b] + masses[j],
                out=result[j, budget, c, d],
            )
    return torch.from_numpy(result)


# ---------------------------------------------------------------------------
# Native 31-token stock DP table (replaces lb67.Tables without process globals)
# ---------------------------------------------------------------------------
LB67_VERSION = "lb67-v2"
LB67_NTOK = 31
LB67_S_MAX = 32
LB67_B_RANGE = (-8, 36)
LB67_Q_RANGE = (-16, 36)
LB67_L_RANGE = (-3, 3)
LB67_TOL = 1e-6


class NativeStockTables:
    """Stock 31-particle quantum-number completion DP table on device ``dev``."""

    def __init__(self, dev: str | torch.device = "cpu", *, s_max: int = LB67_S_MAX, cache_path: Path | None = None):
        c = load_stock_open_catalog_mapping()
        pdg = c["pdg"].long()
        ref = c["reference_mass"].double()
        n = len(pdg)
        nuc = pdg >= 1_000_000_000
        q = torch.zeros(n, 4, dtype=torch.long)
        for i, p in enumerate(pdg.tolist()):
            if p >= 1_000_000_000:
                Z, A = (p // 10000) % 1000, (p // 10) % 1000
                q[i] = torch.tensor((Z, A, 0, 0))
            else:
                q[i] = torch.tensor(PARTICLE_Q[p])
        self.pdg, self.ref, self.q, self.nuc = pdg, ref, q, nuc
        self.ntok = LB67_NTOK
        self.s_max = int(s_max)
        part = [i for i in range(n) if not nuc[i] and pdg[i] != 0]
        if len(part) != self.ntok:
            raise ValueError(f"Expected {self.ntok} stock ordinary particles, got {len(part)}")
        self.part = torch.tensor(part, dtype=torch.long)
        self.tok_of_class = torch.full((n,), -1, dtype=torch.long)
        self.tok_of_class[self.part] = torch.arange(self.ntok)
        self.qtok = q[self.part]
        self.mtok = ref[self.part]
        ia = [i for i, p in enumerate(pdg.tolist()) if p == 1000180400]
        self.M_T = float(ref[ia[0]])
        self.EN = math.hypot(M_N, P_FERMI)
        az: dict[tuple[int, int], int] = {}
        for i in nuc.nonzero().flatten().tolist():
            k = (int(q[i, 1]), int(q[i, 0]))
            az[k] = max(az.get(k, -1), i)
        self.nucA = torch.tensor([k[0] for k in az], dtype=torch.long)
        self.nucZ = torch.tensor([k[1] for k in az], dtype=torch.long)
        self.nucCls = torch.tensor([az[k] for k in az], dtype=torch.long)
        self.nucRef = ref[self.nucCls]
        self.target = "ar40"
        self.free = False
        self.INIT = INITIAL
        self.cA, self.cZ = self.nucA, self.nucZ
        self.W_OFF = 37.2
        self.amax, self.zmin, self.zmax = int(self.nucA.max()), int(self.nucZ.min()), int(self.nucZ.max())
        self.azcls = torch.full((self.amax + 1, self.zmax + 1), -1, dtype=torch.long)
        self.azcls[self.nucA, self.nucZ] = self.nucCls
        self.shape = (
            LB67_B_RANGE[1] - LB67_B_RANGE[0] + 1,
            LB67_Q_RANGE[1] - LB67_Q_RANGE[0] + 1,
            LB67_L_RANGE[1] - LB67_L_RANGE[0] + 1,
            LB67_L_RANGE[1] - LB67_L_RANGE[0] + 1,
        )
        self.G = self.shape[0] * self.shape[1] * self.shape[2] * self.shape[3]
        if cache_path is None:
            cache_path = standalone_cache_dir() / f"nutmeg_lb67_tables_v2_s{self.s_max}.pt"
        P: torch.Tensor | None = None
        if cache_path.is_file():
            try:
                d = torch.load(cache_path, map_location="cpu", weights_only=True)
                if (
                    d.get("version") == LB67_VERSION
                    and tuple(d.get("shape", ())) == self.shape
                    and torch.equal(d["part"], self.part)
                    and d["P"].shape[1] == self.s_max + 1
                ):
                    P = d["P"]
            except Exception:
                P = None
        if P is None:
            P = self._dp()
            try:
                tmp = cache_path.with_suffix(f".pt.tmp{os.getpid()}")
                torch.save(dict(version=LB67_VERSION, shape=self.shape, part=self.part, P=P), tmp)
                os.replace(tmp, cache_path)
            except OSError:
                pass
        self.to(dev, P)

    @staticmethod
    def _shift(T: torch.Tensor, d: tuple[int, int, int, int]) -> torch.Tensor:
        out = torch.full_like(T, math.inf)
        src, dst = [], []
        for k in range(4):
            L = T.shape[k - 4]
            dk = int(d[k])
            if abs(dk) >= L:
                return out
            if dk >= 0:
                src.append(slice(0, L - dk))
                dst.append(slice(dk, L))
            else:
                src.append(slice(-dk, L))
                dst.append(slice(0, L + dk))
        out[(Ellipsis,) + tuple(dst)] = T[(Ellipsis,) + tuple(src)]
        return out

    def _dp(self) -> torch.Tensor:
        P = torch.full((self.ntok + 1, self.s_max + 1) + self.shape, math.inf, dtype=torch.float64)
        o = (-LB67_B_RANGE[0], -LB67_Q_RANGE[0], -LB67_L_RANGE[0], -LB67_L_RANGE[0])
        P[:, :, o[0], o[1], o[2], o[3]] = 0.0
        for j in range(self.ntok - 1, -1, -1):
            d = (int(self.qtok[j, 1]), int(self.qtok[j, 0]), int(self.qtok[j, 2]), int(self.qtok[j, 3]))
            m = float(self.mtok[j])
            for s in range(1, self.s_max + 1):
                P[j, s] = torch.minimum(P[j + 1, s], self._shift(P[j, s - 1], d) + m)
        return P

    def to(self, dev: str | torch.device, P: torch.Tensor | None = None) -> "NativeStockTables":
        self.dev = torch.device(dev)
        if P is None:
            P = self.Pf.view((self.ntok + 1, self.s_max + 1) + self.shape)
        self.Pf = P.reshape((self.ntok + 1) * (self.s_max + 1), self.G).to(self.dev)
        for k in (
            "qtok", "mtok", "nucA", "nucZ", "nucCls", "nucRef", "azcls",
            "part", "tok_of_class", "ref", "q", "nuc", "pdg", "cA", "cZ",
        ):
            setattr(self, k, getattr(self, k).to(self.dev))
        st = self.shape
        self.stride = torch.tensor((st[1] * st[2] * st[3], st[2] * st[3], st[3], 1), device=self.dev)
        self.lo = torch.tensor((LB67_B_RANGE[0], LB67_Q_RANGE[0], LB67_L_RANGE[0], LB67_L_RANGE[0]), device=self.dev)
        self.hi = torch.tensor((LB67_B_RANGE[1], LB67_Q_RANGE[1], LB67_L_RANGE[1], LB67_L_RANGE[1]), device=self.dev)
        return self

    def energy(self, W: torch.Tensor) -> torch.Tensor:
        Wd = W.double()
        return (Wd.square() + self.M_T**2) / (2 * self.M_T) - self.M_T

    def floor(self, A: torch.Tensor, E: torch.Tensor) -> torch.Tensor:
        L = (self.M_T - (40 - A.double()) * self.EN - TOL).clamp_min(0)
        return (L.square() - (self.M_T + 2 * E.double() - L).square()).clamp_min(0).sqrt()


_NATIVE_TABLES_CACHE: dict[tuple[str, int], NativeStockTables] = {}


def native_tables(dev: str | torch.device = "cpu", *, s_max: int = LB67_S_MAX) -> NativeStockTables:
    key = (str(torch.device(dev)), int(s_max))
    if key not in _NATIVE_TABLES_CACHE:
        _NATIVE_TABLES_CACHE[key] = NativeStockTables(dev, s_max=int(s_max))
    return _NATIVE_TABLES_CACHE[key]


# ---------------------------------------------------------------------------
# OpenTables (open nuclear remnant DP completion base class for MultiChannelTables)
# ---------------------------------------------------------------------------
class OpenTables:
    """Open nuclear remnant completion tables over full reachable charge/baryon plane."""

    def __init__(self, native, catalog, slots: int = 32, chunk: int = 128, *, fast_completion: bool | None = None):
        if native.free or tuple(native.INIT) != (18, 40, 0, 1):
            raise ValueError("Open remnant support requires stock Ar40 native tables")
        self.native = native
        self.dev = native.dev
        self.free = False
        self.chunk = chunk
        self.slots = int(slots)
        if fast_completion is None:
            fast_completion = os.environ.get("OPEN_REMNANT_FAST_COMPLETION", "0") == "1"
        self.fast_completion = bool(fast_completion and torch.device(self.dev).type == "cuda")
        self.order = tuple(native.pdg[native.part].tolist())
        needed = {
            "pdg", "ref", "q", "nuc", "azcls", "nucA", "nucZ",
            "nucCls", "nucRef", "continuum_min", "ground_allowed",
        }
        fields = catalog if isinstance(catalog, Mapping) else vars(catalog)
        if not needed.issubset(fields):
            raise ValueError("Open catalog lacks native mass or identity fields")
        for key in needed:
            setattr(self, key, torch.as_tensor(fields[key], device=self.dev))
        self.part = native.part
        self.qtok = native.qtok
        self.mtok = native.mtok
        self.INIT = native.INIT
        self.cA, self.cZ = self.nucA, self.nucZ
        self.amax, self.zmax = self.azcls.shape[0] - 1, self.azcls.shape[1] - 1
        if not (
            torch.equal(self.pdg[: len(native.pdg)], native.pdg)
            and torch.equal(self.q[: len(native.q)], native.q)
            and torch.equal(self.ref[: len(native.ref)], native.ref)
        ):
            raise ValueError("Open catalog altered a historical class")
        shape = self.azcls[: native.azcls.shape[0], : native.azcls.shape[1]]
        exists = native.azcls >= 0
        if not torch.equal(shape[exists], native.azcls[exists]):
            raise ValueError("Open catalog changed known remnant class IDs")
        self.tok_of_class = torch.full((len(self.pdg),), -1, device=self.dev, dtype=torch.long)
        self.tok_of_class[self.part] = torch.arange(len(self.part), device=self.dev)
        self.native_floor = native.floor
        self.energy = native.energy
        self._q = tuple(map(tuple, self.qtok.tolist()))
        self._mass = tuple(self.mtok.tolist())
        self._lepton = {pdg: j for j, pdg in enumerate(self.order) if any(self._q[j][2:])}

    @cached_property
    def hadron(self) -> torch.Tensor:
        return hadron_dp(self._q, self._mass, self.slots)

    def remnant(self, X: torch.Tensor) -> torch.Tensor:
        Z, A, Le, Lm = X.unbind(-1)
        ok = (A >= 1) & (A <= self.amax) & (Z >= 0) & (Z <= A) & (Z <= self.zmax) & (Le == 0) & (Lm == 0)
        candidate = self.azcls[A.clamp(0, self.amax), Z.clamp(0, self.zmax)]
        return torch.where(ok, candidate, torch.full_like(candidate, -1))

    def continuum_floor(self, cls: torch.Tensor, E: torch.Tensor) -> torch.Tensor:
        return torch.maximum(self.native_floor(self.q[cls, 1], E), self.continuum_min[cls])

    def mode_masks(self, X: torch.Tensor, M: torch.Tensor, W: torch.Tensor, E: torch.Tensor) -> torch.Tensor:
        cls = self.remnant(X)
        valid = cls >= 0
        index = cls.clamp_min(0)
        ground = valid & self.ground_allowed[index] & (M + self.ref[index] < W)
        continuum = valid & (M + self.continuum_floor(index, E) < W)
        return torch.stack((ground, continuum), dim=-1)

    def minimum_remnant_mass(self, E: torch.Tensor) -> torch.Tensor:
        ids = self.nucCls[None, :]
        floor = self.continuum_floor(ids, E[:, None])
        return torch.where(self.ground_allowed[ids], torch.minimum(floor, self.ref[ids]), floor)

    @lru_cache(maxsize=16384)
    def lepton_effects(self, last: int, budget: int, Le: int, Lm: int):
        best: dict[tuple[int, int], float] = {}
        for qe in range(-budget, budget + 1):
            antie = -Le - qe
            if antie < 0:
                continue
            el = ((-11, max(qe, 0)), (11, max(-qe, 0)), (-12, antie))
            for qm in range(-budget, budget + 1):
                dnu = Lm + qm
                counts = el + ((-13, max(qm, 0)), (13, max(-qm, 0)), (14, max(dnu, 0)), (-14, max(-dnu, 0)))
                n = sum(c for _, c in counts)
                if n > budget or any(c and self._lepton[p] < last for p, c in counts):
                    continue
                key = (qe + qm, n)
                mass = sum(self._mass[self._lepton[p]] * c for p, c in counts)
                best[key] = min(best.get(key, np.inf), mass)
        out = []
        minimum: dict[int, float] = {}
        for (charge, n), mass in sorted(best.items()):
            if mass < minimum.get(charge, np.inf):
                out.append((charge, n, mass))
                minimum[charge] = mass
        return tuple(out)

    @lru_cache(maxsize=2048)
    def particle_grid(self, suffix: int, remaining: int, Le: int, Lm: int) -> torch.Tensor:
        effects = self.lepton_effects(suffix, remaining, Le, Lm)
        grid = torch.full_like(self.hadron[suffix, 0], torch.inf)
        for charge, used, mass in effects:
            hadron = self.hadron[suffix, remaining - used]
            width = hadron.shape[-1]
            source = slice(max(0, -charge), min(width, width - charge))
            dest = slice(max(0, charge), min(width, width + charge))
            torch.minimum(grid[:, dest], hadron[:, source] + mass, out=grid[:, dest])
        return grid

    def completion(self, last: torch.Tensor, budget: torch.Tensor, X: torch.Tensor, E: torch.Tensor) -> torch.Tensor:
        if self.fast_completion and _HAS_TRITON and X.is_cuda:
            return self.fused_completion(last, budget, X, E)
        return self.reference_completion(last, budget, X, E)

    @cached_property
    def _gpu_grid_cache(self) -> ParticleGridCache:
        return ParticleGridCache(self, capacity=2048)

    def fused_completion(self, last: torch.Tensor, budget: torch.Tensor, X: torch.Tensor, E: torch.Tensor) -> torch.Tensor:
        if not len(X):
            return E.new_empty(0)
        if not _HAS_TRITON or not X.is_cuda:
            return self.reference_completion(last, budget, X, E)
        bits = E.contiguous().view(torch.int64)
        identity = torch.cat((last[:, None], budget[:, None], X, bits[:, None]), dim=1)
        queries, restore_q = torch.unique(identity, dim=0, return_inverse=True)
        x = queries[:, 2:6].contiguous()
        packed = (
            (queries[:, 0].long() << 48)
            | (queries[:, 1].long() << 32)
            | ((x[:, 2].long() + 32768) << 16)
            | (x[:, 3].long() + 32768)
        )
        uniq_packed, group_map = torch.unique(packed, return_inverse=True)
        costs, dev_group_map = self._gpu_grid_cache.resolve(uniq_packed, group_map)
        unique_e, energy_ids = torch.unique(queries[:, 6].contiguous(), return_inverse=True)
        remnant = self.minimum_remnant_mass(unique_e.view(torch.float64)).contiguous()
        output = E.new_empty(len(queries))
        rows = 2
        count_iso = self.nucA.numel()
        _minimum[(triton.cdiv(len(queries), rows),)](
            self.nucA.contiguous(), self.nucZ.contiguous(), x, dev_group_map, costs,
            energy_ids, remnant, output, len(queries), count_iso, self.slots,
            triton.next_power_of_2(count_iso), rows, enable_fp_fusion=False, num_warps=8,
        )
        return output[restore_q]

    def reference_completion(self, last: torch.Tensor, budget: torch.Tensor, X: torch.Tensor, E: torch.Tensor) -> torch.Tensor:
        if not len(X):
            return E.new_empty(0)
        identity = torch.cat((last[:, None], budget[:, None], X, E.contiguous().view(torch.int64)[:, None]), dim=1)
        unique_queries, restore = torch.unique(identity, dim=0, return_inverse=True)
        last_u, budget_u = unique_queries[:, 0], unique_queries[:, 1]
        X_u = unique_queries[:, 2:6]
        E_u = unique_queries[:, 6].contiguous().view(torch.float64)
        states = torch.stack((last_u, budget_u, X_u[:, 2], X_u[:, 3]), dim=1)
        groups, group_map = torch.unique(states, dim=0, return_inverse=True)
        masses = torch.stack([self.particle_grid(*args) for args in groups.tolist()]).to(self.dev)
        out = torch.full((len(X_u),), torch.inf, device=self.dev, dtype=torch.float64)
        for begin in range(0, len(X_u), self.chunk):
            stop = min(begin + self.chunk, len(X_u))
            b = X_u[begin:stop, 1, None] - self.nucA[None, :]
            q = X_u[begin:stop, 0, None] - self.nucZ[None, :]
            good = (b.abs() <= self.slots) & (q >= -self.slots) & (q <= 2 * self.slots)
            mass = masses[
                group_map[begin:stop, None],
                b.clamp(-self.slots, self.slots) + self.slots,
                q.clamp(-self.slots, 2 * self.slots) + self.slots,
            ]
            value = mass + self.minimum_remnant_mass(E_u[begin:stop])
            out[begin:stop] = value.masked_fill(~good, torch.inf).amin(dim=1)
        return out[restore]

    def LC(self, last: torch.Tensor, budget: torch.Tensor, X: torch.Tensor, E: torch.Tensor, chunk: int = 16384) -> torch.Tensor:
        return self.completion(last, budget, X, E)

    def masks(self, last: torch.Tensor, budget: torch.Tensor, X: torch.Tensor, M: torch.Tensor, W: torch.Tensor,
              E: torch.Tensor, chunk: int = 1024) -> tuple[torch.Tensor, torch.Tensor]:
        ntok = len(self.part)
        tokens = torch.arange(ntok, device=self.dev)
        candidate = (tokens[None] >= last[:, None]) & (budget[:, None] >= 1)
        row, col = candidate.nonzero(as_tuple=True)
        nx = X[row] - self.qtok[col]
        value = self.completion(col, budget[row] - 1, nx, E[row])
        candidate[row, col] = M[row] + self.mtok[col] + value < W[row]
        eos = self.mode_masks(X, M, W, E).any(dim=1)
        least = self.completion(last, budget, X, E)
        return torch.cat((candidate, eos[:, None]), dim=1), least


class ParticleGridCache:
    """GPU-resident LRU cache of ``OpenTables.particle_grid`` tensors."""

    def __init__(self, tables: OpenTables, capacity: int = 2048) -> None:
        self.tables = tables
        self.capacity = int(capacity)
        self.slots: OrderedDict[tuple[int, int, int, int], int] = OrderedDict()
        self.storage: torch.Tensor | None = None

    def resolve(self, packed_keys: torch.Tensor, mapping: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        keys_t = torch.stack(
            (
                packed_keys >> 48,
                (packed_keys >> 32) & 65535,
                ((packed_keys >> 16) & 65535) - 32768,
                (packed_keys & 65535) - 32768,
            ),
            dim=1,
        )
        key_list = [tuple(row) for row in keys_t.tolist()]
        if len(key_list) > self.capacity:
            values = [self.tables.particle_grid(*k) for k in key_list]
            return torch.stack(values).to(self.tables.dev), mapping
        requested = set(key_list)
        ids: list[int] = []
        missing_ids: list[int] = []
        missing: list[torch.Tensor] = []
        for k in key_list:
            if k in self.slots:
                self.slots.move_to_end(k)
                ids.append(self.slots[k])
                continue
            if len(self.slots) < self.capacity:
                idx = len(self.slots)
            else:
                old = next(item for item in self.slots if item not in requested)
                idx = self.slots.pop(old)
            self.slots[k] = idx
            ids.append(idx)
            missing_ids.append(idx)
            missing.append(self.tables.particle_grid(*k))
        dev = self.tables.dev
        if missing:
            block = torch.stack(missing).to(dev)
            if self.storage is None:
                self.storage = block.new_empty((self.capacity, *block.shape[1:]))
            self.storage.index_copy_(0, torch.tensor(missing_ids, device=dev, dtype=torch.long), block)
        assert self.storage is not None
        return self.storage, torch.tensor(ids, device=dev, dtype=torch.long)[mapping]


# ---------------------------------------------------------------------------
# ConservationBounds (replaces lb65.Bounds for K geometry / chooser features)
# ---------------------------------------------------------------------------
A_RANGE = (-4, 48)
Z_RANGE = (-24, 72)
L_RANGE_65 = (-3, 3)
CB_RANGE = (-2, 46)
CQ_RANGE = (-16, 60)
CL_RANGE = (-2, 2)
REMNANT_AR40 = 271
LB65_VERSION = "lb65-bounds-v2"


def _build_compact_bounds(s_max: int = 32) -> dict[str, Any]:
    c = load_stock_open_catalog_mapping()
    pdg = c["pdg"].long()
    ref = c["reference_mass"].double()
    n = len(pdg)
    nuc = pdg >= 1_000_000_000
    q = torch.zeros(n, 4, dtype=torch.long)
    for i, p in enumerate(pdg.tolist()):
        if p >= 1_000_000_000:
            Z, A = (p // 10000) % 1000, (p // 10) % 1000
            q[i] = torch.tensor((Z, A, 0, 0))
        else:
            q[i] = torch.tensor(PARTICLE_Q[p])
    A_vec = torch.where(nuc, q[:, 1], torch.zeros_like(q[:, 1]))
    Z_vec = torch.where(nuc, q[:, 0], torch.zeros_like(q[:, 0]))
    part_mask = (~nuc) & (pdg != 0)
    ia = [i for i, p in enumerate(pdg.tolist()) if p == 1000180400]
    m_t = float(ref[ia[0]])
    en = math.hypot(M_N, P_FERMI)
    lo_c = torch.tensor((A_RANGE[0], Z_RANGE[0], L_RANGE_65[0], L_RANGE_65[0]))
    shape_c = (
        A_RANGE[1] - A_RANGE[0] + 1,
        Z_RANGE[1] - Z_RANGE[0] + 1,
        L_RANGE_65[1] - L_RANGE_65[0] + 1,
        L_RANGE_65[1] - L_RANGE_65[0] + 1,
    )
    nucAZ = torch.zeros(shape_c[0], shape_c[1], dtype=torch.bool)
    refAZ = torch.full(shape_c[:2], math.inf, dtype=torch.float64)
    for i in nuc.nonzero().flatten().tolist():
        a, z = int(A_vec[i]) - A_RANGE[0], int(Z_vec[i]) - Z_RANGE[0]
        nucAZ[a, z] = True
        refAZ[a, z] = ref[i]
    Ac = sorted(set(int(A_vec[i]) for i in nuc.nonzero().flatten().tolist()))

    def _shift4(T: torch.Tensor, d: tuple[int, int, int, int]) -> torch.Tensor:
        out = torch.full_like(T, math.inf)
        src, dst = [], []
        for k in range(4):
            L = T.shape[k + (T.dim() - 4)]
            dk = int(d[k])
            if dk >= 0:
                src.append(slice(0, L - dk))
                dst.append(slice(dk, L))
            else:
                src.append(slice(-dk, L))
                dst.append(slice(0, L + dk))
        pre = (slice(None),) * (T.dim() - 4)
        out[pre + tuple(dst)] = T[pre + tuple(src)]
        return out

    P0 = torch.full(shape_c, math.inf, dtype=torch.float64)
    o = (-lo_c).tolist()
    P0[o[0], o[1], o[2], o[3]] = 0.0
    parts = part_mask.nonzero().flatten().tolist()
    steps = [((int(q[i, 1]), int(q[i, 0]), int(q[i, 2]), int(q[i, 3])), float(ref[i])) for i in parts]
    P_list = [P0]
    for _ in range(1, s_max + 1):
        prev = P_list[-1]
        cur = prev.clone()
        for d, m in steps:
            cur = torch.minimum(cur, _shift4(prev, d) + m)
        P_list.append(cur)

    b0, q0, l0 = CB_RANGE[0] - A_RANGE[0], CQ_RANGE[0] - Z_RANGE[0], CL_RANGE[0] - L_RANGE_65[0]
    nb, nq, nl = CB_RANGE[1] - CB_RANGE[0] + 1, CQ_RANGE[1] - CQ_RANGE[0] + 1, CL_RANGE[1] - CL_RANGE[0] + 1
    sl = (slice(b0, b0 + nb), slice(q0, q0 + nq), slice(l0, l0 + nl), slice(l0, l0 + nl))
    nuc_list = nuc.nonzero().flatten().tolist()
    Rl, RAl = [], []
    for s in range(s_max + 1):
        Ps = P_list[s]
        R_s = torch.full((len(Ac),) + shape_c, math.inf, dtype=torch.float64)
        RA_s = torch.full(shape_c, math.inf, dtype=torch.float64)
        for i in nuc_list:
            ai, zi, ri = int(A_vec[i]), int(Z_vec[i]), float(ref[i])
            k_ac = Ac.index(ai)
            sh = _shift4(Ps, (ai, zi, 0, 0))
            R_s[k_ac] = torch.minimum(R_s[k_ac], sh)
            RA_s = torch.minimum(RA_s, sh + ri)
        Rl.append(R_s[(slice(None),) + sl].clone())
        RAl.append(RA_s[sl].float())
    R, RA = torch.stack(Rl), torch.stack(RAl)
    shape = (nb, nq, nl, nl)

    ib = torch.arange(nb)[:, None, None, None] + CB_RANGE[0]
    iq = torch.arange(nq)[None, :, None, None] + CQ_RANGE[0]
    ie = torch.arange(nl)[None, None, :, None] + CL_RANGE[0]
    im = torch.arange(nl)[None, None, None, :] + CL_RANGE[0]
    X = torch.stack(torch.broadcast_tensors(iq, ib, ie, im), -1).reshape(-1, 4)
    T1 = torch.full((3, X.shape[0]), math.inf, dtype=torch.float64)
    A1 = torch.full((X.shape[0],), math.inf, dtype=torch.float64)
    shape_c_t = torch.tensor(shape_c)[None]
    for i in parts:
        Y = X - q[i][None]
        g = torch.stack((Y[:, 1], Y[:, 0], Y[:, 2], Y[:, 3]), 1) - lo_c[None]
        in_g = ((g >= 0) & (g < shape_c_t)).all(1)
        gc = g.clamp_min(0).minimum(shape_c_t - 1)
        ok = in_g & nucAZ[gc[:, 0], gc[:, 1]] & (Y[:, 2] == 0) & (Y[:, 3] == 0)
        rest = refAZ[gc[:, 0], gc[:, 1]]
        bx = int(q[i, 1])
        T1[bx + 1] = torch.where(ok, torch.minimum(T1[bx + 1], torch.full_like(rest, float(ref[i]))), T1[bx + 1])
        A1 = torch.where(ok, torch.minimum(A1, float(ref[i]) + rest), A1)

    azc = torch.full((nb, nq), -1, dtype=torch.long)
    for i in nuc_list:
        a, z = int(A_vec[i]) - CB_RANGE[0], int(Z_vec[i]) - CQ_RANGE[0]
        if 0 <= a < nb and 0 <= z < nq and (azc[a, z] < 0 or i == REMNANT_AR40):
            azc[a, z] = i
    return dict(
        version=LB65_VERSION,
        s_max=int(s_max),
        R=R,
        RA=RA,
        T1=T1.reshape((3,) + shape),
        A1=A1.reshape(shape),
        azc=azc,
        Ac=torch.tensor(Ac, dtype=torch.long),
        q=q,
        ref=ref,
        nuc=nuc,
        part=part_mask,
        M_T=m_t,
        EN=en,
    )


class ConservationBounds:
    """Device-side conservation tables ``LC0/LC1/LC2/AC1/AC2`` parameterized by ``s_max``."""

    def __init__(self, dev: str | torch.device = "cpu", *, s_max: int = 32, data: dict | None = None):
        self.s_max = int(s_max)
        if data is None:
            cache_file = standalone_cache_dir() / f"nutmeg_lb65_bounds_v2_s{self.s_max}.pt"
            if cache_file.is_file():
                try:
                    loaded = torch.load(cache_file, map_location="cpu", weights_only=True)
                    if loaded.get("version") == LB65_VERSION and int(loaded.get("s_max", -1)) == self.s_max:
                        data = loaded
                except Exception:
                    data = None
            if data is None:
                data = _build_compact_bounds(self.s_max)
                try:
                    tmp = cache_file.with_suffix(f".pt.tmp{os.getpid()}")
                    torch.save(data, tmp)
                    os.replace(tmp, cache_file)
                except OSError:
                    pass
        self.dev = torch.device(dev)
        self.R = data["R"].to(self.dev)
        self.RA = data["RA"].to(self.dev)
        self.T1 = data["T1"].to(self.dev)
        self.A1 = data["A1"].to(self.dev)
        self.azc = data["azc"].to(self.dev)
        self.Ac = data["Ac"].to(self.dev)
        self.q = data["q"].to(self.dev)
        self.ref = data["ref"].to(self.dev)
        self.nuc = data["nuc"].to(self.dev)
        self.part = data["part"].to(self.dev)
        self.M_T, self.EN = float(data["M_T"]), float(data["EN"])
        self.shape = tuple(self.A1.shape)
        self.lo = torch.tensor((CQ_RANGE[0], CB_RANGE[0], CL_RANGE[0], CL_RANGE[0]), device=self.dev)
        self.hi = torch.tensor((CQ_RANGE[1], CB_RANGE[1], CL_RANGE[1], CL_RANGE[1]), device=self.dev)
        self.init = torch.tensor(INITIAL, device=self.dev)

    def energy(self, W: torch.Tensor) -> torch.Tensor:
        Wd = W.double()
        return (Wd.square() + self.M_T**2) / (2 * self.M_T) - self.M_T

    def floor(self, A: torch.Tensor, E: torch.Tensor) -> torch.Tensor:
        L = (self.M_T - (40 - A.double()) * self.EN - TOL).clamp_min(0)
        return (L.square() - (self.M_T + 2 * E.double() - L).square()).clamp_min(0).sqrt()

    def _ix(self, X: torch.Tensor):
        ok = ((X >= self.lo) & (X <= self.hi)).all(-1)
        g = (X - self.lo).clamp_min(0).minimum(self.hi - self.lo)
        return g[..., 1], g[..., 0], g[..., 2], g[..., 3], ok

    def remnant(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, q, _le, _lm, ok = self._ix(X)
        c = self.azc[b, q]
        ok = ok & (c >= 0) & (X[..., 2] == 0) & (X[..., 3] == 0)
        return torch.where(ok, c, torch.full_like(c, -1)), ok

    def LC0(self, X: torch.Tensor, E: torch.Tensor, ground: torch.Tensor) -> torch.Tensor:
        c, ok = self.remnant(X)
        v = torch.where(ground, self.ref[c.clamp_min(0)], self.floor(X[..., 1], E))
        return torch.where(ok, v, torch.full_like(v, math.inf))

    def LC1(self, X: torch.Tensor, E: torch.Tensor) -> torch.Tensor:
        b, q, le, lm, ok = self._ix(X)
        v = torch.full(X.shape[:-1], math.inf, dtype=torch.float64, device=self.dev)
        for k, bx in enumerate((-1, 0, 1)):
            v = torch.minimum(v, self.T1[k][b, q, le, lm] + self.floor(X[..., 1] - bx, E))
        return torch.where(ok, v, torch.full_like(v, math.inf))

    def AC1(self, X: torch.Tensor) -> torch.Tensor:
        b, q, le, lm, ok = self._ix(X)
        v = self.A1[b, q, le, lm]
        return torch.where(ok, v, torch.full_like(v, math.inf))

    def LC2(self, X: torch.Tensor, s: torch.Tensor | int, E: torch.Tensor) -> torch.Tensor:
        b, q, le, lm, ok = self._ix(X)
        st = torch.as_tensor(s, device=self.dev).long().clamp(0, self.s_max).expand(X.shape[:-1])
        Rv = self.R[
            st[..., None], torch.arange(len(self.Ac), device=self.dev),
            b[..., None], q[..., None], le[..., None], lm[..., None],
        ].double()
        fl = self.floor(self.Ac.to(self.dev).expand(X.shape[:-1] + (len(self.Ac),)), E[..., None])
        v = (Rv + fl).amin(-1)
        return torch.where(ok, v, torch.full_like(v, math.inf))

    def AC2(self, X: torch.Tensor, s: torch.Tensor | int) -> torch.Tensor:
        b, q, le, lm, ok = self._ix(X)
        st = torch.as_tensor(s, device=self.dev).long().clamp(0, self.s_max).expand(X.shape[:-1])
        v = self.RA[st, b, q, le, lm].double()
        return torch.where(ok, v, torch.full_like(v, math.inf))


_BOUNDS_CACHE: dict[tuple[str, int], ConservationBounds] = {}


def bounds(dev: str | torch.device = "cpu", *, s_max: int = 32) -> ConservationBounds:
    key = (str(torch.device(dev)), int(s_max))
    if key not in _BOUNDS_CACHE:
        _BOUNDS_CACHE[key] = ConservationBounds(dev, s_max=int(s_max))
    return _BOUNDS_CACHE[key]
