"""Opt-in native C76 masks and sampler row encoding for open Ar40 remnants."""

from collections.abc import Mapping
from contextvars import ContextVar
from functools import cached_property, lru_cache, wraps
import os
from types import MethodType

import numpy as np
import torch


_ROWS = ContextVar("open_remnant91_rows", default=None)


def hadron_dp(q, masses, slots):
    """Minimum mass of <=s hadrons, each >= j, at specified net baryon and charge."""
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


class OpenTables:
    """Unchanged particle grammar, full reachable charge plane, strict shared floors."""

    def __init__(self, native, catalog, slots=32, chunk=128, *, fast_completion=None):
        if native.free or tuple(native.INIT) != (18, 40, 0, 1):
            raise ValueError("Open remnant support is registered only for νμ–Ar40")
        self.native = native
        self.dev = native.dev
        self.free = False
        self.chunk = chunk
        self.slots = slots
        if fast_completion is None:
            fast_completion = os.environ.get("OPEN_REMNANT_FAST_COMPLETION", "0") == "1"
        self.fast_completion = bool(fast_completion and torch.device(self.dev).type == "cuda")
        if self.fast_completion:
            from .fast_completion import fused_completion

            self._fused_completion = MethodType(fused_completion, self)
        self.order = tuple(native.pdg[native.part].tolist())
        needed = {
            "pdg",
            "ref",
            "q",
            "nuc",
            "azcls",
            "nucA",
            "nucZ",
            "nucCls",
            "nucRef",
            "continuum_min",
            "ground_allowed",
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
        expected = {-13, -12, -11, 11, 13, 14, -14}
        if self._lepton.keys() != expected:
            raise ValueError("Unexpected native lepton grammar for exact completion")

    @cached_property
    def hadron(self):
        return hadron_dp(self._q, self._mass, self.slots)

    def remnant(self, X):
        Z, A, Le, Lm = X.unbind(-1)
        ok = (
            (A >= 1)
            & (A <= self.amax)
            & (Z >= 0)
            & (Z <= A)
            & (Z <= self.zmax)
            & (Le == 0)
            & (Lm == 0)
        )
        candidate = self.azcls[A.clamp(0, self.amax), Z.clamp(0, self.zmax)]
        return torch.where(ok, candidate, torch.full_like(candidate, -1))

    def continuum_floor(self, cls, E):
        return torch.maximum(self.native_floor(self.q[cls, 1], E), self.continuum_min[cls])

    def mode_masks(self, X, M, W, E):
        cls = self.remnant(X)
        valid = cls >= 0
        index = cls.clamp_min(0)
        ground = valid & self.ground_allowed[index] & (M + self.ref[index] < W)
        continuum = valid & (M + self.continuum_floor(index, E) < W)
        return torch.stack((ground, continuum), dim=-1)

    def minimum_remnant_mass(self, E):
        ids = self.nucCls[None, :]
        floor = self.continuum_floor(ids, E[:, None])
        return torch.where(self.ground_allowed[ids], torch.minimum(floor, self.ref[ids]), floor)

    @lru_cache(maxsize=16384)
    def lepton_effects(self, last, budget, Le, Lm):
        # Opposite-sign copies of a charged species or νμ do not improve a
        # minimum-mass completion; removing pairs preserves Q/Le/Lμ.
        best = {}
        for qe in range(-budget, budget + 1):
            antie = -Le - qe
            if antie < 0:
                continue
            el = ((-11, max(qe, 0)), (11, max(-qe, 0)), (-12, antie))
            for qm in range(-budget, budget + 1):
                dnu = Lm + qm
                counts = el + (
                    (-13, max(qm, 0)),
                    (13, max(-qm, 0)),
                    (14, max(dnu, 0)),
                    (-14, max(-dnu, 0)),
                )
                n = sum(c for _, c in counts)
                if n > budget or any(c and self._lepton[p] < last for p, c in counts):
                    continue
                key = (qe + qm, n)
                mass = sum(self._mass[self._lepton[p]] * c for p, c in counts)
                best[key] = min(best.get(key, np.inf), mass)
        # For a fixed net charge, a completion with fewer slots and no
        # greater mass dominates because the hadron table uses <= slots.
        out = []
        minimum = {}
        for (charge, n), mass in sorted(best.items()):
            if mass < minimum.get(charge, np.inf):
                out.append((charge, n, mass))
                minimum[charge] = mass
        return tuple(out)

    def completion(self, last, budget, X, E):
        if self.fast_completion:
            return self._fused_completion(last, budget, X, E)
        return self.reference_completion(last, budget, X, E)

    def reference_completion(self, last, budget, X, E):
        """Exact min of mass of future particles and the final remnant."""
        if not len(X):
            return E.new_empty(0)
        # Identical energy/ledger states, common in fixed-state draws, have
        # identical completion costs. Preserve exact IEEE energy bits.
        identity = torch.cat(
            (last[:, None], budget[:, None], X, E.contiguous().view(torch.int64)[:, None]), dim=1
        )
        unique_queries, restore = torch.unique(identity, dim=0, return_inverse=True)
        last, budget = unique_queries[:, 0], unique_queries[:, 1]
        X = unique_queries[:, 2:6]
        E = unique_queries[:, 6].contiguous().view(torch.float64)
        states = torch.stack((last, budget, X[:, 2], X[:, 3]), dim=1)
        groups, group_map = torch.unique(states, dim=0, return_inverse=True)
        masses = torch.stack([self.particle_grid(*args) for args in groups.tolist()]).to(self.dev)
        out = torch.full((len(X),), torch.inf, device=self.dev, dtype=torch.float64)
        for begin in range(0, len(X), self.chunk):
            stop = min(begin + self.chunk, len(X))
            b = X[begin:stop, 1, None] - self.nucA[None, :]
            q = X[begin:stop, 0, None] - self.nucZ[None, :]
            good = (b.abs() <= self.slots) & (q >= -self.slots) & (q <= 2 * self.slots)
            mass = masses[
                group_map[begin:stop, None],
                b.clamp(-self.slots, self.slots) + self.slots,
                q.clamp(-self.slots, 2 * self.slots) + self.slots,
            ]
            value = mass + self.minimum_remnant_mass(E[begin:stop])
            out[begin:stop] = value.masked_fill(~good, torch.inf).amin(dim=1)
        return out[restore]

    @lru_cache(maxsize=2048)
    def particle_grid(self, suffix, remaining, Le, Lm):
        """Minimum suffix particle mass at each B/Q, after exact lepton closure."""
        effects = self.lepton_effects(suffix, remaining, Le, Lm)
        grid = torch.full_like(self.hadron[suffix, 0], torch.inf)
        for charge, used, mass in effects:
            hadron = self.hadron[suffix, remaining - used]
            width = hadron.shape[-1]
            source = slice(max(0, -charge), min(width, width - charge))
            dest = slice(max(0, charge), min(width, width + charge))
            torch.minimum(grid[:, dest], hadron[:, source] + mass, out=grid[:, dest])
        return grid

    def LC(self, last, budget, X, E, chunk=16384):
        return self.completion(last, budget, X, E)

    def masks(self, last, budget, X, M, W, E, chunk=1024):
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


def _bind_rows(fact67, topo67):
    from night_draws.exact_topology import _patch

    if getattr(fact67.sample_rows, "_open_remnant91", False):
        return
    original_rows = topo67.rows_from_sample
    opened_rows = _patch(
        original_rows,
        [
            ("LB = lb67.tables('cpu')", "LB = _active_rows()"),
            ("LB.floor(LB.q.cpu()[clc, 1], E[:, None])", "LB.continuum_floor(clc, E[:, None])"),
        ],
        {"_active_rows": _ROWS.get},
    )

    @wraps(original_rows)
    def rows_from_sample(rows, out, Mg=33):
        if _ROWS.get() is None:
            return original_rows(rows, out, Mg)
        return opened_rows(rows, out, Mg)

    original_sample = fact67.sample_rows

    @wraps(original_sample)
    def sample_rows(model, rows, gen):
        owner = getattr(model, "_open_rows91", None)
        if owner is None:
            return original_sample(model, rows, gen)
        token = _ROWS.set(owner("cpu"))
        try:
            return original_sample(model, rows, gen)
        finally:
            _ROWS.reset(token)

    sample_rows._open_remnant91 = True
    topo67.rows_from_sample = rows_from_sample
    fact67.sample_rows = sample_rows


def install(model, catalog):
    """Install after native strict V2 support; no parameters or vocab change."""
    import fact67
    import lb67
    import topo67

    if not getattr(model, "exact_topology91", None) or hasattr(model, "_open_rows91"):
        raise ValueError("Open remnant requires one native strict V2 C model")
    native_tables = model.tables
    native_nll_rows = model.nll_rows
    tables = {}

    def by_device(device):
        device = torch.device(device)
        if device not in tables:
            native = native_tables() if device == model.cls.weight.device else lb67.tables(device)
            tables[device] = OpenTables(native, catalog)
        return tables[device]

    def get_tables(self):
        return by_device(self.cls.weight.device)

    def checked_nll_rows(self, rows):
        table = self.tables()
        classes = rows["classes"].long().to(table.dev)
        mask = rows["slot_mask"].bool().to(table.dev)
        count = mask.sum(dim=1)
        slots = torch.arange(classes.shape[1], device=table.dev)[None, :]
        terminal = (count - 1).clamp_min(0)
        in_range = (classes >= 0) & (classes < len(table.pdg))
        safe = classes.clamp(0, len(table.pdg) - 1)
        supplied = classes.gather(1, terminal[:, None])[:, 0]
        ordinary = mask & (slots < terminal[:, None])
        remainder = classes.new_tensor(table.INIT) - (table.q[safe] * ordinary[..., None]).sum(1)
        actual = table.remnant(remainder)
        valid = (count > 0) & (mask == (slots < count[:, None])).all(1)
        valid &= (~mask | in_range).all(1) & (~ordinary | (table.tok_of_class[safe] >= 0)).all(1)
        valid &= (actual >= 0) & (supplied == actual)
        if valid.all():
            return native_nll_rows(rows)
        good = valid.nonzero().flatten()
        values = torch.full((len(valid),), torch.inf, device=table.dev, dtype=torch.float64)
        info = dict(
            masked_truth=~valid,
            n=terminal,
            nll_s=values.clone(),
            nll_list=values.clone(),
            s_inside=torch.zeros_like(valid),
        )
        if len(good):
            selected = {
                k: v[good.to(v.device)]
                if torch.is_tensor(v) and v.ndim and len(v) == len(valid)
                else v
                for k, v in rows.items()
            }
            nll, diagnostics = native_nll_rows(selected)
            values = values.index_copy(0, good, nll)
            for key, v in diagnostics.items():
                if key in info:
                    info[key] = info[key].index_copy(0, good, v)
        return values, info

    _bind_rows(fact67, topo67)
    model._open_rows91 = by_device
    model.tables = MethodType(get_tables, model)
    model.nll_rows = MethodType(checked_nll_rows, model)
    return model


def build_rows(model, rows, out):
    """Encode an observed/thawed C sampler tape with the same actual remnant fields."""
    import topo67

    owner = getattr(model, "_open_rows91", None)
    if owner is None:
        raise ValueError("Open C table is required to encode open-remnant rows")
    token = _ROWS.set(owner("cpu"))
    try:
        return topo67.rows_from_sample(rows, out)
    finally:
        _ROWS.reset(token)
