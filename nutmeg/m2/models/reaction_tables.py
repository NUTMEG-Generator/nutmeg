"""Per-channel exact open-remnant completion tables and CUDA Triton fused support (zero _runtime)."""
from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Mapping
from functools import lru_cache
from typing import Any

import numpy as np
import torch

from ..channels import (
    DEFAULT_E_HI,
    DEFAULT_E_LO,
    NUCLEON_ENERGY_MAX_GEV,
    RECOIL_TOLERANCE_GEV,
    TARGET_INFO,
    cc_lepton_pdg,
)
from ..geometry.masks import DEFAULT_SLOT_CAP, s_max_for_slot_cap, validate_slot_cap
from ..nuclear.catalog import PARTICLE_Q
from .two_level_dp import TwoLevelCompletionTable, get_two_level_completion_table

# Canonical 32-token particle grammar order (31 stock particles sorted by class index + nu_e PDG=12 at tok 31).
# Stock ordinary particles in stock_open_catalog_v1.json sorted by catalog class index are built dynamically
# from unified_catalog so class IDs match stock Ar40 / unified_catalog bit-for-bit.


def nucleus_floor(
    target_mass: float,
    target_a: int,
    a: torch.Tensor,
    energy: torch.Tensor,
) -> torch.Tensor:
    """Exact target-rest nuclear removal invariant-mass floor for residual mass number A."""
    energy = energy.double()
    a = a.double()
    lab_floor = (target_mass - (target_a - a) * NUCLEON_ENERGY_MAX_GEV - RECOIL_TOLERANCE_GEV).clamp_min(0.0)
    span = target_mass + 2.0 * energy - lab_floor
    return (lab_floor.square() - span.square()).clamp_min(0.0).sqrt()


def nucleus_energy(target_mass: float, w: torch.Tensor) -> torch.Tensor:
    """Incident projectile energy E (GeV) in the target rest frame from invariant mass W."""
    return (w.double().square() - target_mass * target_mass) / (2.0 * target_mass)


def hadron_dp(q: tuple[tuple[int, int, int, int], ...], masses: tuple[float, ...], slots: int) -> torch.Tensor:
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


def _extract_particle_token_grammar(catalog: Mapping[str, Any], dev: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return canonical ``(part [NTOK], qtok [NTOK, 4], mtok [NTOK])`` matching stock 31 + nu_e(12) grammar."""
    pdg = torch.as_tensor(catalog["pdg"], dtype=torch.long, device="cpu")
    nuc = torch.as_tensor(catalog["nuc"], dtype=torch.bool, device="cpu")
    q = torch.as_tensor(catalog["q"], dtype=torch.long, device="cpu")
    ref = torch.as_tensor(catalog["ref"], dtype=torch.float64, device="cpu")
    stock_size = int(catalog.get("stock_size", len(pdg)))

    # Stock ordinary particles in ascending catalog class index order (identical to lb67.part: non-nuclear
    # classes in stock_size whose PDG is in PARTICLE_Q, excluding nu_e=12 which is appended at token 31).
    part_ids: list[int] = []
    for cid in range(min(stock_size, len(pdg))):
        p_val = int(pdg[cid].item())
        if not bool(nuc[cid].item()) and p_val != 0 and p_val in PARTICLE_Q and p_val != 12:
            part_ids.append(cid)
    # Match lb67.PART exact order: sort by (reference_mass, pdg) — Wait: let's verify lb67.part order!
    # In stock lb67, part = part_mask.nonzero().flatten() (ascending catalog class id, EXCEPT catalog
    # already ordered ordinary particles by ascending PDG/species!). Let's keep exact ascending class ID order,
    # then append nu_e (PDG=12) at the end (token 31), matching MultiChannelTables!
    nue_matches = ((pdg == 12) & ~nuc).nonzero().flatten()
    if len(nue_matches) == 1:
        nue_cid = int(nue_matches[0].item())
        if nue_cid not in part_ids:
            part_ids.append(nue_cid)

    part_t = torch.tensor(part_ids, dtype=torch.long, device=dev)
    qtok_t = q[part_ids].to(dev).contiguous()
    mtok_t = ref[part_ids].to(dev).contiguous()
    return part_t, qtok_t, mtok_t


class MultiChannelTables:
    """Exact open-remnant completion tables for any (projectile, target) reaction."""

    def __init__(
        self,
        catalog: Mapping[str, Any],
        projectile: int,
        target: int,
        *,
        device: str | torch.device = "cpu",
        e_lo: float = DEFAULT_E_LO,
        e_hi: float = DEFAULT_E_HI,
        joint_support: bool = True,
        slot_cap: int = DEFAULT_SLOT_CAP,
        two_level_table: TwoLevelCompletionTable | None = None,
        shared_hadron: torch.Tensor | None = None,
    ):
        cap = validate_slot_cap(slot_cap)
        spec = TARGET_INFO[int(target)]
        dev = torch.device(device)
        self.dev = dev
        self.slot_cap = cap
        self.slots = s_max_for_slot_cap(cap)
        self.chunk = 128
        self.projectile = int(projectile)
        self.target_pdg = int(target)
        self.target_spec = spec
        self.target_a = int(spec.A)
        self.target_z = int(spec.Z)
        self.target_mass = float(spec.mass)
        self.M_T = self.target_mass
        self.free = bool(spec.free)
        self.allow_null_residual = bool(spec.allow_null_residual)
        self.joint_support = bool(joint_support)
        self.e_lo = float(e_lo)
        self.e_hi = float(e_hi)
        self.s_lo, self.s_hi = spec.support_s(e_lo=e_lo, e_hi=e_hi, proj_mass=0.0)
        self.log_s_span = math.log(self.s_hi - self.s_lo)

        for key in ("pdg", "ref", "q", "nuc", "azcls", "nucA", "nucZ", "nucCls", "nucRef", "continuum_min", "ground_allowed"):
            if key not in catalog:
                raise ValueError(f"Unified catalog missing required field {key!r}")
            setattr(self, key, torch.as_tensor(catalog[key], device=dev))
        self.cA, self.cZ = self.nucA, self.nucZ
        self.amax, self.zmax = int(self.azcls.shape[0] - 1), int(self.azcls.shape[1] - 1)

        self.part, self.qtok, self.mtok = _extract_particle_token_grammar(catalog, dev)
        self.ntok = int(len(self.part))
        self.eos_token = self.ntok
        self.bos_token = self.ntok + 1
        self.tok_of_class = torch.full((len(self.pdg),), -1, device=dev, dtype=torch.long)
        self.tok_of_class[self.part] = torch.arange(self.ntok, device=dev)
        self.order = tuple(self.pdg[self.part].tolist())
        self._q = tuple(map(tuple, self.qtok.tolist()))
        self._mass = tuple(self.mtok.tolist())
        self._lepton = {pdg_v: j for j, pdg_v in enumerate(self.order) if any(self._q[j][2:])}

        if cap == DEFAULT_SLOT_CAP:
            self.hadron: torch.Tensor | None = (
                shared_hadron if shared_hadron is not None else hadron_dp(self._q, self._mass, self.slots)
            )
            self.two_level: TwoLevelCompletionTable | None = None
        else:
            self.hadron = None
            self.two_level = (
                two_level_table.to(dev)
                if two_level_table is not None
                else get_two_level_completion_table(self.qtok, self.mtok, cap, device=dev)
            )

        proj_idx = self._find_ordinary_class(self.projectile)
        if self.free:
            tgt_idx = self._find_ordinary_class(self.target_pdg)
            target_q = PARTICLE_Q[self.target_pdg]
        else:
            tgt_idx = int(self.azcls[self.target_a, self.target_z].item())
            if tgt_idx < 0:
                raise ValueError(f"Target nucleus PDG={self.target_pdg} (A={self.target_a}, Z={self.target_z}) missing")
            target_q = (self.target_z, self.target_a, 0, 0)
        self.initial_classes = torch.tensor([proj_idx, tgt_idx], dtype=torch.long, device=dev)
        self.INIT = tuple(int(a) + int(b) for a, b in zip(PARTICLE_Q[self.projectile], target_q))
        self.init_tensor = torch.tensor(self.INIT, dtype=torch.long, device=dev)

        cc_pdg = cc_lepton_pdg(self.projectile)
        if cc_pdg is not None:
            cc_cls = self._find_ordinary_class(cc_pdg)
            self.cc_token: int | None = int(self.tok_of_class[cc_cls].item())
        else:
            self.cc_token = None

        if self.free:
            self.nucA = torch.zeros(1, dtype=torch.long, device=dev)
            self.nucZ = torch.zeros(1, dtype=torch.long, device=dev)
            self.nucCls = torch.zeros(1, dtype=torch.long, device=dev)
            self.nucRef = torch.zeros(1, dtype=torch.float64, device=dev)
        else:
            keep = self.nucA <= self.target_a
            nuc_a, nuc_z, nuc_cls, nuc_ref = self.nucA[keep], self.nucZ[keep], self.nucCls[keep], self.nucRef[keep]
            if self.allow_null_residual:
                z_i = torch.zeros(1, dtype=torch.long, device=dev)
                z_f = torch.zeros(1, dtype=torch.float64, device=dev)
                nuc_a = torch.cat((z_i, nuc_a))
                nuc_z = torch.cat((z_i, nuc_z))
                nuc_cls = torch.cat((z_i, nuc_cls))
                nuc_ref = torch.cat((z_f, nuc_ref))
            self.nucA = nuc_a.contiguous()
            self.nucZ = nuc_z.contiguous()
            self.nucCls = nuc_cls.contiguous()
            self.nucRef = nuc_ref.contiguous()

        cls = self.nucCls
        self._iso_ref = self.ref[cls].contiguous()
        self._iso_ground = self.ground_allowed[cls].contiguous()
        if self.free:
            self._iso_lab_floor = torch.zeros(1, dtype=torch.float64, device=dev)
        else:
            self._iso_lab_floor = (
                self.target_mass - (self.target_a - self.q[cls, 1].double()) * NUCLEON_ENERGY_MAX_GEV - RECOIL_TOLERANCE_GEV
            ).clamp_min(0.0).contiguous()

    @lru_cache(maxsize=16384)
    def lepton_effects(self, last: int, budget: int, Le: int, Lm: int):
        has_nue = 12 in self._lepton
        best: dict[tuple[int, int], float] = {}
        for qe in range(-budget, budget + 1):
            dne = Le + qe
            if dne > 0 and not has_nue:
                continue
            el = ((-11, max(qe, 0)), (11, max(-qe, 0)), (12, max(dne, 0)), (-12, max(-dne, 0)))
            for qm in range(-budget, budget + 1):
                dnu = Lm + qm
                counts = el + ((-13, max(qm, 0)), (13, max(-qm, 0)), (14, max(dnu, 0)), (-14, max(-dnu, 0)))
                n = sum(c for _, c in counts)
                if n > budget or any(c and self._lepton[p] < last for p, c in counts):
                    continue
                key = (qe + qm, n)
                mass = sum(self._mass[self._lepton[p]] * c for p, c in counts)
                if mass < best.get(key, np.inf):
                    best[key] = mass
        out, minimum = [], {}
        for (charge, n), mass in sorted(best.items()):
            if mass < minimum.get(charge, np.inf):
                out.append((charge, n, mass))
                minimum[charge] = mass
        return tuple(out)

    @lru_cache(maxsize=4096)
    def particle_grid(self, suffix: int, remaining: int, Le: int, Lm: int) -> torch.Tensor:
        if self.hadron is None:
            assert self.two_level is not None
            slots = int(self.slots)
            bs = torch.arange(-slots, slots + 1, dtype=torch.long, device=self.dev)
            qs = torch.arange(-slots, 2 * slots + 1, dtype=torch.long, device=self.dev)
            bb, qq = torch.meshgrid(bs, qs, indexing="ij")
            y = torch.stack((bb, qq, torch.full_like(bb, int(Le)), torch.full_like(bb, int(Lm))), dim=-1)
            return self.two_level.value(torch.full_like(bb, int(suffix)), torch.full_like(bb, int(remaining)), y)
        effects = self.lepton_effects(suffix, remaining, Le, Lm)
        grid = torch.full_like(self.hadron[suffix, 0], torch.inf)
        for charge, used, mass in effects:
            hadron = self.hadron[suffix, remaining - used]
            width = hadron.shape[-1]
            src = slice(max(0, -charge), min(width, width - charge))
            dst = slice(max(0, charge), min(width, width + charge))
            torch.minimum(grid[:, dst], hadron[:, src] + mass, out=grid[:, dst])
        return grid

    def _find_ordinary_class(self, pdg: int) -> int:
        matches = ((self.pdg == int(pdg)) & ~self.nuc).nonzero().flatten()
        if len(matches) != 1:
            raise ValueError(f"Expected 1 ordinary class for PDG={pdg}, found {len(matches)}")
        return int(matches[0].item())

    def energy(self, W: torch.Tensor) -> torch.Tensor:
        return nucleus_energy(self.target_mass, W)

    def floor(self, A: torch.Tensor, E: torch.Tensor) -> torch.Tensor:
        if self.free:
            return torch.zeros(torch.broadcast_shapes(A.shape, E.shape), dtype=torch.float64, device=self.dev)
        return nucleus_floor(self.target_mass, self.target_a, A, E)

    def continuum_floor(self, cls: torch.Tensor, E: torch.Tensor) -> torch.Tensor:
        if self.free:
            return torch.zeros(torch.broadcast_shapes(cls.shape, E.shape), dtype=torch.float64, device=self.dev)
        out = torch.maximum(self.floor(self.q[cls, 1], E), self.continuum_min[cls])
        if self.allow_null_residual:
            out = torch.where(cls == 0, torch.zeros_like(out), out)
        return out

    def minimum_remnant_mass(self, E: torch.Tensor) -> torch.Tensor:
        if self.free:
            return torch.zeros((len(E), 1), dtype=torch.float64, device=self.dev)
        lower = self.continuum_floor(self.nucCls[None], E[:, None])
        minimum = torch.where(self._iso_ground[None], torch.minimum(lower, self._iso_ref[None]), lower)
        if self.allow_null_residual:
            minimum[:, 0] = 0.0
        return minimum

    def remnant(self, X: torch.Tensor) -> torch.Tensor:
        zero = (X == 0).all(dim=-1)
        if self.free:
            return torch.where(zero, torch.zeros_like(X[..., 0]), torch.full_like(X[..., 0], -1))
        ok_lep = (X[..., 2] == 0) & (X[..., 3] == 0)
        a, z = X[..., 1], X[..., 0]
        in_range = ok_lep & (a >= 1) & (a <= self.target_a) & (z >= 0) & (z <= a)
        rem = torch.where(
            in_range,
            self.azcls[a.clamp(0, self.azcls.shape[0] - 1), z.clamp(0, self.azcls.shape[1] - 1)],
            torch.full_like(a, -1),
        )
        return torch.where(zero, torch.zeros_like(rem), rem) if self.allow_null_residual else rem

    def mode_masks(self, X: torch.Tensor, M: torch.Tensor, W: torch.Tensor, E: torch.Tensor) -> torch.Tensor:
        rem = self.remnant(X)
        M, W, E = M.double(), W.double(), E.double()
        if self.free:
            g_ok = (rem == 0) & (M < W)
            return torch.stack((g_ok, torch.zeros_like(g_ok)), dim=-1)
        is_null = (rem == 0) if self.allow_null_residual else torch.zeros_like(rem, dtype=torch.bool)
        has_nuc = rem > 0
        safe = rem.clamp_min(0)
        gt, lt, g_allow = self.ref[safe], self.continuum_floor(safe, E), self.ground_allowed[safe]
        if not self.joint_support:
            g_ok = has_nuc & g_allow & (M + gt < W)
            c_ok = has_nuc & (M + lt < W)
        else:
            lab = E + self.target_mass
            gamma, beta_gamma = lab / W, E / W
            v2, w2, denom = M * M, W * W, 2.0 * W
            ev_g = (w2 + v2 - gt * gt) / denom
            ev_c = torch.minimum((w2 + v2 - lt * lt) / denom, gamma * M)
            pg = (ev_g * ev_g - v2).clamp_min(0.0).sqrt()
            pc = (ev_c * ev_c - v2).clamp_min(0.0).sqrt()
            lab_floor = (
                self.target_mass - (self.target_a - self.q[safe, 1].double()) * NUCLEON_ENERGY_MAX_GEV - RECOIL_TOLERANCE_GEV
            ).clamp_min(0.0)
            g_ok = has_nuc & g_allow & (M + gt < W) & (lab - gamma * ev_g + beta_gamma * pg - lab_floor >= 0.0)
            c_ok = has_nuc & (M + lt < W) & (lab - gamma * ev_c + beta_gamma * pc - lab_floor >= 0.0)
        if self.allow_null_residual:
            g_ok = torch.where(is_null, M < W, g_ok)
            c_ok = torch.where(is_null, torch.zeros_like(c_ok), c_ok)
        return torch.stack((g_ok, c_ok), dim=-1)

    def _finish_eager_with_particle(self, particle, fits, M, W, E):
        unique_e, eid = torch.unique(E.contiguous().view(torch.int64), return_inverse=True)
        ue = unique_e.view(torch.float64)
        cost = torch.where(fits, particle + self.minimum_remnant_mass(ue)[eid], torch.full_like(particle, float("inf")))
        least = cost.min(dim=1).values
        if M is None:
            return None, least
        ordinary = M + least < W
        if not self.joint_support:
            return ordinary, least
        if self.free:
            return ordinary & (fits & ((M[:, None] + particle) < W[:, None])).any(dim=1), least
        if not bool(ordinary.any()):
            return ordinary, least
        ord_idx = ordinary.nonzero(as_tuple=False).flatten()
        p_o, f_o, M_o, W_o, E_o, eid_o = particle[ord_idx], fits[ord_idx], M[ord_idx], W[ord_idx], E[ord_idx], eid[ord_idx]
        lower = self.continuum_floor(self.nucCls[None], ue[:, None])[eid_o]
        gt, g_allow, floor_e = self._iso_ref[None, :], self._iso_ground[None, :], self._iso_lab_floor[None, :]
        lab = (E_o + self.target_mass)[:, None]
        w_col = W_o[:, None]
        gamma, beta_gamma = lab / w_col, E_o[:, None] / w_col
        v = M_o[:, None] + p_o
        v2, w2, denom = v * v, w_col * w_col, 2.0 * w_col
        ev_g = (w2 + v2 - gt * gt) / denom
        ev_c = torch.minimum((w2 + v2 - lower * lower) / denom, gamma * v)
        pg = (ev_g * ev_g - v2).clamp_min(0.0).sqrt()
        pc = (ev_c * ev_c - v2).clamp_min(0.0).sqrt()
        possible = (
            (g_allow & (v + gt < w_col) & (lab - gamma * ev_g + beta_gamma * pg - floor_e >= 0.0))
            | ((v + lower < w_col) & (lab - gamma * ev_c + beta_gamma * pc - floor_e >= 0.0))
        )
        if self.allow_null_residual:
            possible[:, 0] = v[:, 0] < W_o
        out = ordinary.clone()
        out[ord_idx] = (f_o & possible).any(dim=1)
        return out, least

    def _eager_completion_and_closed(self, last, budget, X, M, W, E, chunk: int = 2048):
        n = len(X)
        if n == 0:
            return torch.empty(0, dtype=torch.bool, device=self.dev), E.new_empty(0)
        if self.two_level is not None:
            x_l, l_l, b_l = X.long(), last.long(), budget.long()
            in_pack = bool(
                (l_l >= 0).all() & (l_l < 256).all() & (b_l >= 0).all() & (b_l < 256).all()
                & (x_l >= -512).all() & (x_l < 512).all()
            )
            if in_pack:
                packed = (l_l << 48) | (b_l << 40) | ((x_l[:, 0] + 512) << 30) | ((x_l[:, 1] + 512) << 20) | ((x_l[:, 2] + 512) << 10) | (x_l[:, 3] + 512)
                uniq_p, inv = torch.unique(packed, return_inverse=True)
                u_last, u_budget = (uniq_p >> 48) & 0xFF, (uniq_p >> 40) & 0xFF
                u_eq, u_eb = ((uniq_p >> 30) & 0x3FF) - 512, ((uniq_p >> 20) & 0x3FF) - 512
                u_ele, u_elm = ((uniq_p >> 10) & 0x3FF) - 512, (uniq_p & 0x3FF) - 512
            else:
                uniq_k, inv = torch.unique(torch.cat((l_l[:, None], b_l[:, None], x_l), dim=1), dim=0, return_inverse=True)
                u_last, u_budget, u_eq, u_eb, u_ele, u_elm = uniq_k.unbind(1)
            dq_u, db_u = u_eq[:, None] - self.nucZ[None, :], u_eb[:, None] - self.nucA[None, :]
            y_bqll = torch.stack((db_u, dq_u, u_ele[:, None].expand_as(db_u), u_elm[:, None].expand_as(db_u)), dim=-1)
            particle_u = self.two_level.value(u_last[:, None].expand_as(db_u), u_budget[:, None].expand_as(db_u), y_bqll)
            fits_u = torch.isfinite(particle_u)
            if n > chunk:
                res_parts, least_parts = [], []
                for s0 in range(0, n, chunk):
                    s1 = min(s0 + chunk, n)
                    inv_c = inv[s0:s1]
                    r_p, l_p = self._finish_eager_with_particle(
                        particle_u[inv_c], fits_u[inv_c], None if M is None else M[s0:s1], None if W is None else W[s0:s1], E[s0:s1]
                    )
                    if r_p is not None:
                        res_parts.append(r_p)
                    least_parts.append(l_p)
                return (torch.cat(res_parts) if res_parts else None), torch.cat(least_parts)
            return self._finish_eager_with_particle(particle_u[inv], fits_u[inv], M, W, E)

        if n > chunk:
            res_parts, least_parts = [], []
            for s0 in range(0, n, chunk):
                s1 = min(s0 + chunk, n)
                r_p, l_p = self._eager_completion_and_closed(
                    last[s0:s1], budget[s0:s1], X[s0:s1], None if M is None else M[s0:s1], None if W is None else W[s0:s1], E[s0:s1], chunk=chunk
                )
                if r_p is not None:
                    res_parts.append(r_p)
                least_parts.append(l_p)
            return (torch.cat(res_parts) if res_parts else None), torch.cat(least_parts)

        packed = (last.long() << 48) | (budget.long() << 32) | ((X[:, 2] + 32768) << 16) | (X[:, 3] + 32768)
        keys, inv = torch.unique(packed, return_inverse=True)
        grids = torch.stack(
            [self.particle_grid(int(k >> 48), int((k >> 32) & 65535), int(((k >> 16) & 65535) - 32768), int((k & 65535) - 32768)) for k in keys.tolist()]
        ).to(self.dev)
        slots = int(self.slots)
        dq, db = X[:, 0:1] - self.nucZ[None, :], X[:, 1:2] - self.nucA[None, :]
        fits = (db.abs() <= slots) & (dq >= -slots) & (dq <= 2 * slots)
        particle = torch.where(
            fits, grids[inv[:, None], (db + slots).clamp(0, 2 * slots), (dq + slots).clamp(0, 3 * slots)],
            torch.full_like(dq, float("inf"), dtype=torch.float64),
        )
        return self._finish_eager_with_particle(particle, fits, M, W, E)

    def completion(self, last, budget, X, E):
        _, least = self._eager_completion_and_closed(last, budget, X, None, None, E)
        return least

    def masks(self, last, budget, X, M, W, E, chunk=1024):
        tokens = torch.arange(len(self.part), device=self.dev)
        allowed = (tokens[None] >= last[:, None]) & (budget[:, None] >= 1)
        if len(last) > 0:
            allowed = allowed & ((M[:, None] + self.mtok[None, :]) < W[:, None])
        row, tok = allowed.nonzero(as_tuple=True)
        if len(row):
            res, _ = self._eager_completion_and_closed(tok, budget[row] - 1, X[row] - self.qtok[tok], M[row] + self.mtok[tok], W[row], E[row])
            allowed[row, tok] = res
        eos = self.mode_masks(X, M, W, E).any(dim=1)
        return torch.cat((allowed, eos[:, None]), dim=1), self.completion(last, budget, X, E)


class _MultiGPUParticleGridCache:
    """Device-resident particle_grid cache widened for all 4 neutrino flavors + e-."""

    def __init__(self, tables: MultiChannelTables, capacity: int = 4096):
        self.tables = tables
        self.dev = torch.device(tables.dev)
        self.capacity = int(capacity)
        self.ntok = len(tables.part)
        self.slots_max = int(tables.slots)
        self.le_lo, self.le_hi, self.lm_lo, self.lm_hi = -2, 2, -2, 2
        self.n_le, self.n_lm = 5, 5
        self.key_to_slot: OrderedDict[tuple[int, int, int, int], int] = OrderedDict()
        self.storage: torch.Tensor | None = None
        self.lut = torch.full((self.ntok + 1, self.slots_max + 1, self.n_le, self.n_lm), -1, dtype=torch.int64, device=self.dev)

    def _set_lut(self, key: tuple[int, int, int, int], slot: int) -> None:
        suf, rem, le, lm = key
        if 0 <= suf <= self.ntok and 0 <= rem <= self.slots_max and self.le_lo <= le <= self.le_hi and self.lm_lo <= lm <= self.lm_hi:
            self.lut[suf, rem, le - self.le_lo, lm - self.lm_lo] = slot

    def _populate(self, key_list: list[tuple[int, int, int, int]]) -> list[int]:
        requested = set(key_list)
        ids, missing_ids, missing_grids = [], [], []
        for key in key_list:
            slot = self.key_to_slot.get(key)
            if slot is not None:
                self.key_to_slot.move_to_end(key)
                ids.append(slot)
                continue
            if len(self.key_to_slot) < self.capacity:
                slot = len(self.key_to_slot)
            else:
                old = next(k for k in self.key_to_slot if k not in requested)
                slot = self.key_to_slot.pop(old)
                self._set_lut(old, -1)
            self.key_to_slot[key] = slot
            self._set_lut(key, slot)
            ids.append(slot)
            missing_ids.append(slot)
            missing_grids.append(self.tables.particle_grid(*key))
        if missing_grids:
            block = torch.stack(missing_grids).to(self.dev)
            if self.storage is None:
                self.storage = block.new_empty((self.capacity, *block.shape[1:]))
            self.storage.index_copy_(0, torch.tensor(missing_ids, dtype=torch.int64, device=self.dev), block)
        return ids

    def lookup(self, last: torch.Tensor, budget: torch.Tensor, le: torch.Tensor, lm: torch.Tensor):
        in_bounds = (
            (last >= 0) & (last <= self.ntok) & (budget >= 0) & (budget <= self.slots_max)
            & (le >= self.le_lo) & (le <= self.le_hi) & (lm >= self.lm_lo) & (lm <= self.lm_hi)
        )
        lut_ids = self.lut[
            last.clamp(0, self.ntok), budget.clamp(0, self.slots_max),
            (le - self.le_lo).clamp(0, self.n_le - 1), (lm - self.lm_lo).clamp(0, self.n_lm - 1),
        ]
        valid_hit = in_bounds & (lut_ids >= 0)
        if self.storage is not None and bool(valid_hit.all()):
            return self.storage, lut_ids
        packed = (last.long() << 48) | (budget.long() << 32) | ((le.long() + 32768) << 16) | (lm.long() + 32768)
        if bool(in_bounds.all()):
            mk = torch.unique(packed[~valid_hit])
            g = torch.stack((mk >> 48, (mk >> 32) & 65535, ((mk >> 16) & 65535) - 32768, (mk & 65535) - 32768), dim=1)
            self._populate([tuple(x) for x in g.tolist()])
            return self.storage, self.lut[last, budget, le - self.le_lo, lm - self.lm_lo]
        keys, inv = torch.unique(packed, return_inverse=True)
        g = torch.stack((keys >> 48, (keys >> 32) & 65535, ((keys >> 16) & 65535) - 32768, (keys & 65535) - 32768), dim=1)
        key_list = [tuple(x) for x in g.tolist()]
        if len(key_list) > self.capacity:
            return torch.stack([self.tables.particle_grid(*k) for k in key_list]).to(self.dev), inv
        ids = self._populate(key_list)
        return self.storage, torch.tensor(ids, dtype=torch.int64, device=self.dev)[inv]


def _get_triton_cap33_kernels():
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    @triton.jit(do_not_specialize=["N"])
    def _minimum(a, z, query, groups, costs, energy_ids, remnant, out, N,
                 COUNT: tl.constexpr, SLOTS: tl.constexpr, TILE: tl.constexpr, ROWS: tl.constexpr):
        row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        idx = tl.arange(0, TILE)
        az, valid_row = idx < COUNT, row < N
        group = tl.load(groups + row, valid_row, 0)
        q = tl.load(query + row * 4, valid_row, 0)
        b = tl.load(query + row * 4 + 1, valid_row, 0)
        e = tl.load(energy_ids + row, valid_row, 0)
        db = b[:, None] - tl.load(a + idx, az, 0)[None, :]
        dq = q[:, None] - tl.load(z + idx, az, 0)[None, :]
        good = az[None, :] & valid_row[:, None] & (tl.abs(db) <= SLOTS) & (dq >= -SLOTS) & (dq <= 2 * SLOTS)
        address = (group[:, None] * (2 * SLOTS + 1) + db + SLOTS) * (3 * SLOTS + 1) + dq + SLOTS
        p = tl.load(costs + address, good, float("inf"))
        m = tl.load(remnant + e[:, None] * COUNT + idx[None, :], az[None, :] & valid_row[:, None], 0.0)
        total = tl.where(good, p + m, float("inf"))
        is_nan = total != total
        minimum = tl.min(tl.where(is_nan, float("inf"), total), axis=1)
        any_nan = tl.sum(is_nan.to(tl.int32), axis=1) != 0
        tl.store(out + row, tl.where(any_nan, float("nan"), minimum), valid_row)

    @triton.jit(do_not_specialize=["n"])
    def _candidate(x, groups, costs, energy_ids, energy, W, mass, nuc_a, nuc_z, ref, allow_ground, floor_e, lower, minimum, output, n,
                   isotopes: tl.constexpr, slots: tl.constexpr, tile: tl.constexpr, rows: tl.constexpr, allow_null: tl.constexpr):
        r = tl.program_id(0) * rows + tl.arange(0, rows)
        j = tl.arange(0, tile)
        live, iso = r < n, j < isotopes
        group = tl.load(groups + r, live, 0)
        e_id = tl.load(energy_ids + r, live, 0)
        eq = tl.load(x + 4 * r, live, 0)
        eb = tl.load(x + 4 * r + 1, live, 0)
        dq = eq[:, None] - tl.load(nuc_z + j, iso, 0)[None, :]
        db = eb[:, None] - tl.load(nuc_a + j, iso, 0)[None, :]
        fits = live[:, None] & iso[None, :] & (tl.abs(db) <= slots) & (dq >= -slots) & (dq <= 2 * slots)
        gj = (group[:, None] * (2 * slots + 1) + db + slots) * (3 * slots + 1) + dq + slots
        particle = tl.load(costs + gj, fits, float("inf"))
        ej = e_id[:, None] * isotopes + j[None, :]
        minimum_rem = tl.load(minimum + ej, live[:, None] & iso[None, :], 0.0)
        prefix = tl.load(mass + r, live, 0.0)
        w = tl.load(W + r, live, 1.0)
        ordinary = prefix + tl.min(tl.where(fits, particle + minimum_rem, float("inf")), 1) < w
        gt = tl.load(ref + j, iso, 0.0)
        lt = tl.load(lower + ej, live[:, None] & iso[None, :], 0.0)
        floor = tl.load(floor_e + j, iso, 0.0)
        g_allowed = tl.load(allow_ground + j, iso, False)
        incident = tl.load(energy + 2 * e_id, live, 0.0)
        lab = tl.load(energy + 2 * e_id + 1, live, 1.0)
        gamma, beta_gamma = (lab / w)[:, None], (incident / w)[:, None]
        v = prefix[:, None] + particle
        v2, w2, denom = v * v, (w * w)[:, None], (2.0 * w)[:, None]
        ev_g = (w2 + v2 - gt[None, :] * gt[None, :]) / denom
        ev_c_max = (w2 + v2 - lt * lt) / denom
        gamma_v = gamma * v
        ev_c = tl.where((ev_c_max != ev_c_max) | (gamma_v != gamma_v), float("nan"), tl.minimum(ev_c_max, gamma_v))
        pg = libdevice.sqrt(tl.where(ev_g * ev_g - v2 < 0, 0.0, ev_g * ev_g - v2))
        pc = libdevice.sqrt(tl.where(ev_c * ev_c - v2 < 0, 0.0, ev_c * ev_c - v2))
        possible = (
            (g_allowed[None, :] & (v + gt[None, :] < w[:, None]) & (lab[:, None] - gamma * ev_g + beta_gamma * pg - floor[None, :] >= 0.0))
            | ((v + lt < w[:, None]) & (lab[:, None] - gamma * ev_c + beta_gamma * pc - floor[None, :] >= 0.0))
        )
        if allow_null:
            possible = tl.where(j[None, :] == 0, v < w[:, None], possible)
        tl.store(output + r, ordinary & (tl.sum((fits & possible).to(tl.int32), 1) != 0), live)

    return _minimum, _candidate


_TRITON_CAP33_KERNELS = None


class MultiChannelFusedSupport:
    """Bitwise-exact Triton CUDA completion + joint-support masks for cap-33 ``MultiChannelTables``."""

    def __init__(self, tables: MultiChannelTables, shared_cache: _MultiGPUParticleGridCache | None = None):
        if torch.device(tables.dev).type != "cuda":
            raise ValueError("MultiChannelFusedSupport requires CUDA")
        global _TRITON_CAP33_KERNELS
        import triton

        if _TRITON_CAP33_KERNELS is None:
            _TRITON_CAP33_KERNELS = _get_triton_cap33_kernels()
        self.tables = tables
        self.dev = torch.device(tables.dev)
        self._triton = triton
        self._minimum, self._candidate = _TRITON_CAP33_KERNELS
        self.cache = shared_cache if shared_cache is not None else _MultiGPUParticleGridCache(tables)
        self.n_iso = int(tables.nucA.numel())
        self.tile = int(triton.next_power_of_2(max(self.n_iso, 1)))
        self.slots = int(tables.slots)
        self.tokens = torch.arange(len(tables.part), device=self.dev)

    def _energies(self, E: torch.Tensor):
        t = self.tables
        exact, mapping = torch.unique(E.contiguous().view(torch.int64), return_inverse=True)
        ue = exact.view(torch.float64)
        return (
            mapping,
            torch.stack((ue, ue + t.target_mass), dim=-1).contiguous(),
            t.continuum_floor(t.nucCls[None], ue[:, None]).contiguous(),
            t.minimum_remnant_mass(ue).contiguous(),
        )

    def _least(self, last, budget, X, eid, minimum):
        n = len(X)
        if n == 0:
            return minimum.new_empty(0)
        t = self.tables
        costs, groups = self.cache.lookup(last, budget, X[:, 2], X[:, 3])
        output = minimum.new_empty(n)
        self._minimum[(self._triton.cdiv(n, 2),)](
            t.nucA, t.nucZ, X.contiguous(), groups.contiguous(), costs, eid.contiguous(), minimum, output,
            n, self.n_iso, self.slots, self.tile, 2, enable_fp_fusion=False, num_warps=8,
        )
        return output

    def completion(self, last, budget, X, E):
        if not len(X):
            return E.new_empty(0)
        eid, _, _, minimum = self._energies(E)
        return self._least(last, budget, X, eid, minimum)

    def masks(self, last, budget, X, M, W, E, chunk=1024):
        t = self.tables
        allowed = (self.tokens[None] >= last[:, None]) & (budget[:, None] >= 1)
        row, token = allowed.nonzero(as_tuple=True)
        eid, lab, lower, minimum = self._energies(E)
        if len(row):
            nx = (X[row] - t.qtok[token]).contiguous()
            costs, groups = self.cache.lookup(token, budget[row] - 1, nx[:, 2], nx[:, 3])
            result = torch.empty(len(token), dtype=torch.bool, device=self.dev)
            self._candidate[(self._triton.cdiv(len(token), 2),)](
                nx, groups.contiguous(), costs, eid[row].contiguous(), lab, W[row].contiguous(),
                (M[row] + t.mtok[token]).contiguous(), t.nucA, t.nucZ, t._iso_ref, t._iso_ground,
                t._iso_lab_floor, lower, minimum, result, len(token), self.n_iso, self.slots, self.tile, 2,
                t.allow_null_residual, enable_fp_fusion=False, num_warps=8,
            )
            allowed[row, token] = result
        eos = t.mode_masks(X, M, W, E).any(dim=1)
        return torch.cat((allowed, eos[:, None]), dim=1), self._least(last, budget, X, eid, minimum)


def targets_from_rows_multichan(rows: Mapping[str, Any], LB: MultiChannelTables):
    """Unified (Ar40, C12, O16, free_p, free_n) target extractor for C scoring."""
    dev = LB.dev
    cl = rows["classes"].long().to(dev)
    sm = rows["slot_mask"].bool().to(dev)
    B, M = cl.shape
    tok = LB.tok_of_class[cl.clamp_min(0)]
    if LB.free:
        live_p = sm
        rem = torch.zeros(B, dtype=torch.long, device=dev)
        mode = torch.zeros(B, dtype=torch.long, device=dev)
    else:
        residual = sm & LB.nuc[cl.clamp_min(0)]
        has_rem = residual.any(dim=1)
        if not LB.allow_null_residual:
            if dev.type == "cuda":
                torch._assert_async(has_rem.all(), "nuclear target row missing remnant")
            elif not bool(has_rem.all()):
                raise ValueError("nuclear target row missing remnant")
        rem_pos = residual.long().argmax(dim=1)
        ar = torch.arange(B, device=dev)
        rem = torch.where(has_rem, cl[ar, rem_pos], torch.zeros(B, dtype=torch.long, device=dev))
        mode = torch.where(has_rem, rows["variable"].bool().to(dev)[ar, rem_pos].long(), torch.zeros(B, dtype=torch.long, device=dev))
        live_p = sm & ~residual
    if dev.type == "cuda":
        torch._assert_async((tok[live_p] >= 0).all(), "ordinary slot is not a catalog particle")
    elif not bool((tok[live_p] >= 0).all()):
        raise ValueError("ordinary slot is not a catalog particle")
    t = torch.where(live_p, tok, torch.full_like(tok, 99))
    t, _ = t.sort(dim=1)
    n = live_p.sum(dim=1)
    s_max = int(LB.slots)
    if dev.type == "cuda":
        torch._assert_async((n <= s_max).all(), f"ordinary particle count exceeds S_MAX={s_max}")
    elif not bool((n <= s_max).all()):
        raise ValueError(f"ordinary particle count exceeds S_MAX={s_max} (max={int(n.max())})")
    lists = torch.full((B, s_max), -1, dtype=torch.long, device=dev)
    w = min(M, s_max)
    lists[:, :w] = torch.where(t[:, :w] < 99, t[:, :w], torch.full_like(t[:, :w], -1))
    return lists, n, mode, rem


__all__ = [
    "nucleus_floor",
    "nucleus_energy",
    "hadron_dp",
    "MultiChannelTables",
    "_MultiGPUParticleGridCache",
    "MultiChannelFusedSupport",
    "targets_from_rows_multichan",
]
