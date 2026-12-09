"""Multi-target, multi-projectile composition model (SharedC76Multi + MultiChannelTables + MultiChannelFusedSupport).

Generalizes Codex's four-channel composition_support / composition_fused_support to all
physical (projectile, target) reactions across Ar40, C12, O16, H1 proton, and neutron,
with per-channel s-support (s_loss=True), prefix-only z' injection (zdim=16), and
compiled causal-SDPA FastMultiC execution (M2_FAST_TIER=exact).
"""
from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import contextmanager
from functools import lru_cache
from types import MethodType, SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from .channels import (
    CHANNELS,
    DEFAULT_E_HI,
    DEFAULT_E_LO,
    MAX_ALLOWED_E_HI,
    NUCLEON_ENERGY_MAX_GEV,
    RECOIL_TOLERANCE_GEV,
    TARGET_INFO,
    cc_lepton_pdg,
    resolve_energy_support,
    resolve_world_energy_support,
)
from .slot_cap import (
    DEFAULT_SLOT_CAP,
    MultiChannelTwoLevelFusedSupport,
    TwoLevelCompletionTable,
    configure_c_slot_cap,
    extend_c_capacity,
    get_two_level_completion_table,
    s_max_for_slot_cap,
    upcast_slot_cap_state_dict,
    validate_slot_cap,
)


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


class MultiChannelTables:
    """Exact open-remnant completion tables for any (projectile, target) reaction.

    Supports:
      - Heavy nuclei without null residual (Ar40: A=40 > S_MAX=32)
      - Light/medium nuclei with null residual for complete breakup (C12: A=12, O16: A=16)
      - Free nucleon targets where ONLY the null residual (A=0, Z=0) exists (p=2212, n=2112)
    """

    def __init__(
        self,
        native,
        catalog: dict,
        projectile: int,
        target: int,
        *,
        e_lo: float = DEFAULT_E_LO,
        e_hi: float = DEFAULT_E_HI,
        joint_support: bool = True,
        slot_cap: int = DEFAULT_SLOT_CAP,
        two_level_table: TwoLevelCompletionTable | None = None,
    ):
        import lb65
        from open_remnant91.composition import OpenTables

        cap = validate_slot_cap(slot_cap)
        spec = TARGET_INFO[int(target)]
        self.slot_cap = cap
        self.projectile = int(projectile)
        self.target_pdg = int(target)
        self.target_spec = spec
        self.target_a = int(spec.A)
        self.target_z = int(spec.Z)
        self.target_mass = float(spec.mass)
        self.free = bool(spec.free)
        self.allow_null_residual = bool(spec.allow_null_residual)
        self.joint_support = bool(joint_support)
        self.e_lo = float(e_lo)
        self.e_hi = float(e_hi)
        self.s_lo, self.s_hi = spec.support_s(e_lo=e_lo, e_hi=e_hi, proj_mass=0.0)
        self.log_s_span = math.log(self.s_hi - self.s_lo)

        # Build OpenTables base (reuses native particle DP; then extend with nu_e PDG=12 at tok 31).
        # Copy only non-callable attributes so base.energy (Ar40-hardcoded) never shadows MultiChannelTables.energy!
        lb65.PARTICLE_Q.setdefault(12, (0, 0, 1, 0))
        base = OpenTables(native, catalog, fast_completion=False)
        self.__dict__.update({k: v for k, v in base.__dict__.items() if not callable(v)})
        dev = self.dev
        self.slot_cap = cap
        if cap != DEFAULT_SLOT_CAP:
            self.slots = s_max_for_slot_cap(cap)

        # Extend particle token grammar from 31 -> 32 by appending nu_e (PDG=12) at token 31.
        nue_matches = ((self.pdg == 12) & ~self.nuc).nonzero().flatten()
        if len(nue_matches) == 1:
            nue_cls = nue_matches[0:1].to(dev)
            if not bool((self.part == nue_cls).any()):
                self.part = torch.cat((self.part.to(dev), nue_cls)).contiguous()
                self.qtok = torch.cat((self.qtok.to(dev), torch.tensor([[0, 0, 1, 0]], dtype=self.qtok.dtype, device=dev))).contiguous()
                self.mtok = torch.cat((self.mtok.to(dev), torch.tensor([0.0], dtype=self.mtok.dtype, device=dev))).contiguous()
                self.tok_of_class = torch.full((len(self.pdg),), -1, device=dev, dtype=torch.long)
                self.tok_of_class[self.part] = torch.arange(len(self.part), device=dev)
                self.order = tuple(self.pdg[self.part].tolist())
                self._q = tuple(map(tuple, self.qtok.tolist()))
                self._mass = tuple(self.mtok.tolist())
                self._lepton = {pdg: j for j, pdg in enumerate(self.order) if any(self._q[j][2:])}
                # Clear cached hadron DP so it rebuilds cleanly for 32 tokens!
                self.__dict__.pop("hadron", None)

        if cap == DEFAULT_SLOT_CAP:
            # Bit-identical stock cap-33 path: exact 32-token dense hadron DP.
            from open_remnant91.composition import hadron_dp

            self.hadron = hadron_dp(self._q, self._mass, self.slots)
            self.two_level: TwoLevelCompletionTable | None = None
        else:
            # Elevated cap 64/120 path: compact channel-shared two-level exact completion table.
            self.hadron = None
            self.two_level = (
                two_level_table.to(dev)
                if two_level_table is not None
                else get_two_level_completion_table(self.qtok, self.mtok, cap, device=dev)
            )

        # Re-establish reaction-specific attributes overwritten by base.__dict__.
        self.projectile = int(projectile)
        self.target_pdg = int(target)
        self.target_spec = spec
        self.target_a = int(spec.A)
        self.target_z = int(spec.Z)
        self.target_mass = float(spec.mass)
        self.free = bool(spec.free)
        self.allow_null_residual = bool(spec.allow_null_residual)
        self.joint_support = bool(joint_support)
        self.e_lo = float(e_lo)
        self.e_hi = float(e_hi)
        self.s_lo, self.s_hi = spec.support_s(e_lo=e_lo, e_hi=e_hi, proj_mass=0.0)
        self.log_s_span = math.log(self.s_hi - self.s_lo)
        self.M_T = self.target_mass

        # Initial-state catalog indices and exact 4-ledger (Q, B, Le, Lmu).
        proj_idx = self._find_ordinary_class(self.projectile)
        if self.free:
            tgt_idx = self._find_ordinary_class(self.target_pdg)
            target_q = lb65.PARTICLE_Q[self.target_pdg]
        else:
            tgt_idx = int(self.azcls[self.target_a, self.target_z].item())
            if tgt_idx < 0:
                raise ValueError(f"Target nucleus PDG={self.target_pdg} (A={self.target_a}, Z={self.target_z}) missing from catalog")
            target_q = (self.target_z, self.target_a, 0, 0)
        self.initial_classes = torch.tensor([proj_idx, tgt_idx], dtype=torch.long, device=dev)
        self.INIT = tuple(int(a) + int(b) for a, b in zip(lb65.PARTICLE_Q[self.projectile], target_q))
        self.init_tensor = torch.tensor(self.INIT, dtype=torch.long, device=dev)

        # Outgoing CC charged-lepton token (for GiBUU option3 across all 4 neutrino flavors).
        cc_pdg = cc_lepton_pdg(self.projectile)
        if cc_pdg is not None:
            cc_cls = self._find_ordinary_class(cc_pdg)
            self.cc_token: int | None = int(self.tok_of_class[cc_cls].item())
            assert self.cc_token >= 0, f"CC lepton PDG {cc_pdg} has no particle token"
        else:
            self.cc_token = None

        # Restrict isotope completion table to reachable nuclear residuals for this target.
        if self.free:
            # Free nucleon: ONLY null residual (A=0, Z=0, cls=0) in column 0.
            self.nucA = torch.zeros(1, dtype=torch.long, device=dev)
            self.nucZ = torch.zeros(1, dtype=torch.long, device=dev)
            self.nucCls = torch.zeros(1, dtype=torch.long, device=dev)
            self.nucRef = torch.zeros(1, dtype=torch.float64, device=dev)
        else:
            keep = self.nucA <= self.target_a
            nuc_a = self.nucA[keep]
            nuc_z = self.nucZ[keep]
            nuc_cls = self.nucCls[keep]
            nuc_ref = self.nucRef[keep]
            if self.allow_null_residual:
                # Prepend null residual (A=0, Z=0, cls=0) in column 0 for complete breakup.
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

        # Precompute static per-isotope lab-energy floor for joint nuclear support.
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
        """Exact 4-flavor lepton completion supporting {-13,-12,-11,11,12,13,14,-14}."""
        has_nue = 12 in self._lepton
        best: dict[tuple[int, int], float] = {}
        for qe in range(-budget, budget + 1):
            dne = Le + qe
            if dne > 0 and not has_nue:
                continue
            el = (
                (-11, max(qe, 0)),
                (11, max(-qe, 0)),
                (12, max(dne, 0)),
                (-12, max(-dne, 0)),
            )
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
                if mass < best.get(key, np.inf):
                    best[key] = mass
        out = []
        minimum: dict[int, float] = {}
        for (charge, n), mass in sorted(best.items()):
            if mass < minimum.get(charge, np.inf):
                out.append((charge, n, mass))
                minimum[charge] = mass
        return tuple(out)

    @lru_cache(maxsize=4096)
    def particle_grid(self, suffix: int, remaining: int, Le: int, Lm: int):
        """Minimum suffix particle mass at each B/Q after exact 4-flavor lepton closure."""
        if self.hadron is None:
            assert self.two_level is not None
            slots = int(self.slots)
            bs = torch.arange(-slots, slots + 1, dtype=torch.long, device=self.dev)
            qs = torch.arange(-slots, 2 * slots + 1, dtype=torch.long, device=self.dev)
            bb, qq = torch.meshgrid(bs, qs, indexing="ij")
            y = torch.stack(
                (
                    bb,
                    qq,
                    torch.full_like(bb, int(Le)),
                    torch.full_like(bb, int(Lm)),
                ),
                dim=-1,
            )
            j_t = torch.full_like(bb, int(suffix))
            s_t = torch.full_like(bb, int(remaining))
            return self.two_level.value(j_t, s_t, y)
        effects = self.lepton_effects(suffix, remaining, Le, Lm)
        grid = torch.full_like(self.hadron[suffix, 0], torch.inf)
        for charge, used, mass in effects:
            hadron = self.hadron[suffix, remaining - used]
            width = hadron.shape[-1]
            source = slice(max(0, -charge), min(width, width - charge))
            dest = slice(max(0, charge), min(width, width + charge))
            torch.minimum(grid[:, dest], hadron[:, source] + mass, out=grid[:, dest])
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
        a = self.q[cls, 1]
        cmin = self.continuum_min[cls]
        fl = self.floor(a, E)
        out = torch.maximum(fl, cmin)
        if self.allow_null_residual:
            out = torch.where(cls == 0, torch.zeros_like(out), out)
        return out

    def minimum_remnant_mass(self, E: torch.Tensor) -> torch.Tensor:
        """[len(E), len(nucCls)] minimum allowed remnant mass at each beam energy."""
        if self.free:
            return torch.zeros((len(E), 1), dtype=torch.float64, device=self.dev)
        lower = self.continuum_floor(self.nucCls[None], E[:, None])
        minimum = torch.where(self._iso_ground[None], torch.minimum(lower, self._iso_ref[None]), lower)
        if self.allow_null_residual:
            minimum[:, 0] = 0.0
        return minimum

    def remnant(self, X: torch.Tensor) -> torch.Tensor:
        """X [..., 4] -> residual class (0 for null residual when allowed, -1 if invalid)."""
        zero = (X == 0).all(dim=-1)
        if self.free:
            return torch.where(zero, torch.zeros_like(X[..., 0]), torch.full_like(X[..., 0], -1))
        ok_lep = (X[..., 2] == 0) & (X[..., 3] == 0)
        a = X[..., 1]
        z = X[..., 0]
        in_range = ok_lep & (a >= 1) & (a <= self.target_a) & (z >= 0) & (z <= a)
        rem = torch.where(
            in_range,
            self.azcls[a.clamp(0, self.azcls.shape[0] - 1), z.clamp(0, self.azcls.shape[1] - 1)],
            torch.full_like(a, -1),
        )
        if self.allow_null_residual:
            rem = torch.where(zero, torch.zeros_like(rem), rem)
        return rem

    def mode_masks(self, X: torch.Tensor, M: torch.Tensor, W: torch.Tensor, E: torch.Tensor) -> torch.Tensor:
        """[B, 2] bool: [ground_allowed, continuum_allowed] at EOS state (X, M, W, E)."""
        rem = self.remnant(X)
        M = M.double()
        W = W.double()
        E = E.double()
        if self.free:
            g_ok = (rem == 0) & (M < W)
            c_ok = torch.zeros_like(g_ok)
            return torch.stack((g_ok, c_ok), dim=-1)

        is_null = (rem == 0) if self.allow_null_residual else torch.zeros_like(rem, dtype=torch.bool)
        has_nuc = rem > 0
        safe = rem.clamp_min(0)
        gt = self.ref[safe]
        lt = self.continuum_floor(safe, E)
        g_allow = self.ground_allowed[safe]

        if not self.joint_support:
            g_ok = has_nuc & g_allow & (M + gt < W)
            c_ok = has_nuc & (M + lt < W)
        else:
            lab = E + self.target_mass
            gamma = lab / W
            beta_gamma = E / W
            v2 = M * M
            w2 = W * W
            denom = 2.0 * W
            ev_g = (w2 + v2 - gt * gt) / denom
            ev_c_max = (w2 + v2 - lt * lt) / denom
            ev_c = torch.minimum(ev_c_max, gamma * M)
            pg = (ev_g * ev_g - v2).clamp_min(0.0).sqrt()
            pc = (ev_c * ev_c - v2).clamp_min(0.0).sqrt()
            lab_floor = (
                self.target_mass - (self.target_a - self.q[safe, 1].double()) * NUCLEON_ENERGY_MAX_GEV - RECOIL_TOLERANCE_GEV
            ).clamp_min(0.0)
            margin_g = lab - gamma * ev_g + beta_gamma * pg - lab_floor
            margin_c = lab - gamma * ev_c + beta_gamma * pc - lab_floor
            g_ok = has_nuc & g_allow & (M + gt < W) & (margin_g >= 0.0)
            c_ok = has_nuc & (M + lt < W) & (margin_c >= 0.0)

        if self.allow_null_residual:
            g_ok = torch.where(is_null, M < W, g_ok)
            c_ok = torch.where(is_null, torch.zeros_like(c_ok), c_ok)
        return torch.stack((g_ok, c_ok), dim=-1)

    def _finish_eager_with_particle(self, particle, fits, M, W, E):
        unique_e, eid = torch.unique(E.contiguous().view(torch.int64), return_inverse=True)
        ue = unique_e.view(torch.float64)
        min_rem = self.minimum_remnant_mass(ue)[eid]
        cost = torch.where(fits, particle + min_rem, torch.full_like(particle, float("inf")))
        least = cost.min(dim=1).values

        if M is None:
            return None, least

        ordinary = M + least < W
        if not self.joint_support:
            return ordinary, least

        if self.free:
            possible = (M[:, None] + particle) < W[:, None]
            closed = (fits & possible).any(dim=1)
            return ordinary & closed, least

        if not bool(ordinary.any()):
            return ordinary, least

        ord_idx = ordinary.nonzero(as_tuple=False).flatten()
        p_o = particle[ord_idx]
        f_o = fits[ord_idx]
        M_o = M[ord_idx]
        W_o = W[ord_idx]
        E_o = E[ord_idx]
        eid_o = eid[ord_idx]

        lower = self.continuum_floor(self.nucCls[None], ue[:, None])[eid_o]
        gt = self._iso_ref[None, :]
        g_allow = self._iso_ground[None, :]
        floor_e = self._iso_lab_floor[None, :]
        lab = (E_o + self.target_mass)[:, None]
        w_col = W_o[:, None]
        gamma = lab / w_col
        beta_gamma = E_o[:, None] / w_col
        v = M_o[:, None] + p_o
        v2 = v * v
        w2 = w_col * w_col
        denom = 2.0 * w_col
        ev_g = (w2 + v2 - gt * gt) / denom
        ev_c_max = (w2 + v2 - lower * lower) / denom
        ev_c = torch.minimum(ev_c_max, gamma * v)
        pg = (ev_g * ev_g - v2).clamp_min(0.0).sqrt()
        pc = (ev_c * ev_c - v2).clamp_min(0.0).sqrt()
        margin_g = lab - gamma * ev_g + beta_gamma * pg - floor_e
        margin_c = lab - gamma * ev_c + beta_gamma * pc - floor_e
        ground = g_allow & (v + gt < w_col) & (margin_g >= 0.0)
        continuum = (v + lower < w_col) & (margin_c >= 0.0)
        possible = ground | continuum
        if self.allow_null_residual:
            possible[:, 0] = v[:, 0] < W_o
        closed_o = (f_o & possible).any(dim=1)
        out = ordinary.clone()
        out[ord_idx] = closed_o
        return out, least

    def _eager_completion_and_closed(self, last, budget, X, M, W, E, chunk: int = 2048):
        """Reference eager exact masks/completion for CPU and parity verification."""
        n = len(X)
        if n == 0:
            return torch.empty(0, dtype=torch.bool, device=self.dev), E.new_empty(0)
        if self.two_level is not None:
            x_l = X.long()
            l_l = last.long()
            b_l = budget.long()
            in_pack_range = bool(
                (l_l >= 0).all()
                & (l_l < 256).all()
                & (b_l >= 0).all()
                & (b_l < 256).all()
                & (x_l >= -512).all()
                & (x_l < 512).all()
            )
            if in_pack_range:
                packed = (
                    (l_l << 48)
                    | (b_l << 40)
                    | ((x_l[:, 0] + 512) << 30)
                    | ((x_l[:, 1] + 512) << 20)
                    | ((x_l[:, 2] + 512) << 10)
                    | (x_l[:, 3] + 512)
                )
                uniq_p, inv = torch.unique(packed, return_inverse=True)
                u_last = (uniq_p >> 48) & 0xFF
                u_budget = (uniq_p >> 40) & 0xFF
                u_eq = ((uniq_p >> 30) & 0x3FF) - 512
                u_eb = ((uniq_p >> 20) & 0x3FF) - 512
                u_ele = ((uniq_p >> 10) & 0x3FF) - 512
                u_elm = (uniq_p & 0x3FF) - 512
            else:
                keys_6 = torch.cat((l_l[:, None], b_l[:, None], x_l), dim=1)
                uniq_k, inv = torch.unique(keys_6, dim=0, return_inverse=True)
                u_last, u_budget = uniq_k[:, 0], uniq_k[:, 1]
                u_eq, u_eb, u_ele, u_elm = uniq_k[:, 2], uniq_k[:, 3], uniq_k[:, 4], uniq_k[:, 5]

            dq_u = u_eq[:, None] - self.nucZ[None, :]
            db_u = u_eb[:, None] - self.nucA[None, :]
            y_bqll = torch.stack(
                (db_u, dq_u, u_ele[:, None].expand_as(db_u), u_elm[:, None].expand_as(db_u)),
                dim=-1,
            )
            particle_u = self.two_level.value(
                u_last[:, None].expand_as(db_u),
                u_budget[:, None].expand_as(db_u),
                y_bqll,
            )
            fits_u = torch.isfinite(particle_u)

            if n > chunk:
                res_parts, least_parts = [], []
                for s0 in range(0, n, chunk):
                    s1 = min(s0 + chunk, n)
                    inv_c = inv[s0:s1]
                    r_p, l_p = self._finish_eager_with_particle(
                        particle_u[inv_c],
                        fits_u[inv_c],
                        None if M is None else M[s0:s1],
                        None if W is None else W[s0:s1],
                        E[s0:s1],
                    )
                    if r_p is not None:
                        res_parts.append(r_p)
                    least_parts.append(l_p)
                return (torch.cat(res_parts) if res_parts else None), torch.cat(least_parts)

            return self._finish_eager_with_particle(particle_u[inv], fits_u[inv], M, W, E)
        else:
            if n > chunk:
                res_parts, least_parts = [], []
                for s0 in range(0, n, chunk):
                    s1 = min(s0 + chunk, n)
                    r_p, l_p = self._eager_completion_and_closed(
                        last[s0:s1],
                        budget[s0:s1],
                        X[s0:s1],
                        None if M is None else M[s0:s1],
                        None if W is None else W[s0:s1],
                        E[s0:s1],
                        chunk=chunk,
                    )
                    if r_p is not None:
                        res_parts.append(r_p)
                    least_parts.append(l_p)
                return (torch.cat(res_parts) if res_parts else None), torch.cat(least_parts)
            packed = ((last.long() << 48) | (budget.long() << 32) | ((X[:, 2] + 32768) << 16) | (X[:, 3] + 32768))
            keys, inv = torch.unique(packed, return_inverse=True)
            grids = torch.stack(
                [
                    self.particle_grid(
                        int(k >> 48),
                        int((k >> 32) & 65535),
                        int(((k >> 16) & 65535) - 32768),
                        int((k & 65535) - 32768),
                    )
                    for k in keys.tolist()
                ]
            ).to(self.dev)
            slots = int(self.slots)
            eq = X[:, 0:1]
            eb = X[:, 1:2]
            dq = eq - self.nucZ[None, :]
            db = eb - self.nucA[None, :]
            fits = (db.abs() <= slots) & (dq >= -slots) & (dq <= 2 * slots)
            db_cl = (db + slots).clamp(0, 2 * slots)
            dq_cl = (dq + slots).clamp(0, 3 * slots)
            particle = torch.where(
                fits, grids[inv[:, None], db_cl, dq_cl], torch.full_like(dq, float("inf"), dtype=torch.float64)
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
            nx = X[row] - self.qtok[tok]
            nm = M[row] + self.mtok[tok]
            res, _ = self._eager_completion_and_closed(tok, budget[row] - 1, nx, nm, W[row], E[row])
            allowed[row, tok] = res
        eos = self.mode_masks(X, M, W, E).any(dim=1)
        least = self.completion(last, budget, X, E)
        return torch.cat((allowed, eos[:, None]), dim=1), least


class _MultiGPUParticleGridCache:
    """Device-resident particle_grid cache widened for all 4 neutrino flavors + e-."""

    def __init__(self, tables: MultiChannelTables, capacity: int = 4096):
        self.tables = tables
        self.dev = torch.device(tables.dev)
        self.capacity = int(capacity)
        self.ntok = len(tables.part)
        self.slots_max = int(tables.slots)
        self.le_lo, self.le_hi = -2, 2
        self.lm_lo, self.lm_hi = -2, 2
        self.n_le = self.le_hi - self.le_lo + 1
        self.n_lm = self.lm_hi - self.lm_lo + 1
        self.key_to_slot: OrderedDict[tuple[int, int, int, int], int] = OrderedDict()
        self.storage: torch.Tensor | None = None
        self.lut = torch.full(
            (self.ntok + 1, self.slots_max + 1, self.n_le, self.n_lm),
            -1,
            dtype=torch.int64,
            device=self.dev,
        )

    def _set_lut(self, key: tuple[int, int, int, int], slot: int):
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
            (last >= 0)
            & (last <= self.ntok)
            & (budget >= 0)
            & (budget <= self.slots_max)
            & (le >= self.le_lo)
            & (le <= self.le_hi)
            & (lm >= self.lm_lo)
            & (lm <= self.lm_hi)
        )
        lut_ids = self.lut[
            last.clamp(0, self.ntok),
            budget.clamp(0, self.slots_max),
            (le - self.le_lo).clamp(0, self.n_le - 1),
            (lm - self.lm_lo).clamp(0, self.n_lm - 1),
        ]
        valid_hit = in_bounds & (lut_ids >= 0)
        if self.storage is not None and bool(valid_hit.all()):
            return self.storage, lut_ids
        packed = (
            (last.long() << 48)
            | (budget.long() << 32)
            | ((le.long() + 32768) << 16)
            | (lm.long() + 32768)
        )
        if bool(in_bounds.all()):
            miss_keys = torch.unique(packed[~valid_hit])
            g = torch.stack(
                (
                    miss_keys >> 48,
                    (miss_keys >> 32) & 65535,
                    ((miss_keys >> 16) & 65535) - 32768,
                    (miss_keys & 65535) - 32768,
                ),
                dim=1,
            )
            self._populate([tuple(x) for x in g.tolist()])
            return self.storage, self.lut[last, budget, le - self.le_lo, lm - self.lm_lo]
        keys, inv = torch.unique(packed, return_inverse=True)
        g = torch.stack(
            (
                keys >> 48,
                (keys >> 32) & 65535,
                ((keys >> 16) & 65535) - 32768,
                (keys & 65535) - 32768,
            ),
            dim=1,
        )
        key_list = [tuple(x) for x in g.tolist()]
        if len(key_list) > self.capacity:
            block = torch.stack([self.tables.particle_grid(*k) for k in key_list]).to(self.dev)
            return block, inv
        ids = self._populate(key_list)
        return self.storage, torch.tensor(ids, dtype=torch.int64, device=self.dev)[inv]


def _get_triton_candidate():
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    @triton.jit(do_not_specialize=["n"])
    def _candidate(
        x,
        groups,
        costs,
        energy_ids,
        energy,
        W,
        mass,
        nuc_a,
        nuc_z,
        ref,
        allow_ground,
        floor_e,
        lower,
        minimum,
        output,
        n,
        isotopes: tl.constexpr,
        slots: tl.constexpr,
        tile: tl.constexpr,
        rows: tl.constexpr,
        allow_null: tl.constexpr,
    ):
        r = tl.program_id(0) * rows + tl.arange(0, rows)
        j = tl.arange(0, tile)
        live = r < n
        iso = j < isotopes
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
        cost = tl.where(fits, particle + minimum_rem, float("inf"))
        prefix = tl.load(mass + r, live, 0.0)
        w = tl.load(W + r, live, 1.0)
        ordinary = prefix + tl.min(cost, 1) < w

        gt = tl.load(ref + j, iso, 0.0)
        lt = tl.load(lower + ej, live[:, None] & iso[None, :], 0.0)
        floor = tl.load(floor_e + j, iso, 0.0)
        g_allowed = tl.load(allow_ground + j, iso, False)
        incident = tl.load(energy + 2 * e_id, live, 0.0)
        lab = tl.load(energy + 2 * e_id + 1, live, 1.0)
        gamma = (lab / w)[:, None]
        beta_gamma = (incident / w)[:, None]
        v = prefix[:, None] + particle
        v2 = v * v
        w2 = (w * w)[:, None]
        denominator = (2.0 * w)[:, None]
        ev_g = (w2 + v2 - gt[None, :] * gt[None, :]) / denominator
        ev_c_max = (w2 + v2 - lt * lt) / denominator
        gamma_v = gamma * v
        ev_c = tl.where((ev_c_max != ev_c_max) | (gamma_v != gamma_v), float("nan"), tl.minimum(ev_c_max, gamma_v))
        diff_g = ev_g * ev_g - v2
        diff_c = ev_c * ev_c - v2
        pg = libdevice.sqrt(tl.where(diff_g < 0, 0.0, diff_g))
        pc = libdevice.sqrt(tl.where(diff_c < 0, 0.0, diff_c))
        margin_g = lab[:, None] - gamma * ev_g + beta_gamma * pg - floor[None, :]
        margin_c = lab[:, None] - gamma * ev_c + beta_gamma * pc - floor[None, :]
        ground = g_allowed[None, :] & (v + gt[None, :] < w[:, None]) & (margin_g >= 0.0)
        continuum = (v + lt < w[:, None]) & (margin_c >= 0.0)
        possible = ground | continuum
        if allow_null:
            possible = tl.where(j[None, :] == 0, v < w[:, None], possible)
        closed = tl.sum((fits & possible).to(tl.int32), 1) != 0
        tl.store(output + r, ordinary & closed, live)

    return _candidate


_TRITON_CANDIDATE = None


class MultiChannelFusedSupport:
    """Bitwise-exact Triton CUDA completion + joint-support masks for any MultiChannelTables."""

    def __init__(self, tables: MultiChannelTables, shared_cache: _MultiGPUParticleGridCache | None = None):
        if torch.device(tables.dev).type != "cuda":
            raise ValueError("MultiChannelFusedSupport requires CUDA")
        global _TRITON_CANDIDATE
        import triton
        from open_remnant91.fast_completion import _minimum

        if _TRITON_CANDIDATE is None:
            _TRITON_CANDIDATE = _get_triton_candidate()
        self.tables = tables
        self.dev = torch.device(tables.dev)
        self._triton = triton
        self._minimum = _minimum
        self._candidate = _TRITON_CANDIDATE
        # Particle DP grids depend ONLY on ordinary particles, so ONE GPU cache can be shared across all 18 channels!
        self.cache = shared_cache if shared_cache is not None else _MultiGPUParticleGridCache(tables)
        self.n_iso = int(tables.nucA.numel())
        self.tile = int(triton.next_power_of_2(max(self.n_iso, 1)))
        self.slots = int(tables.slots)
        self.tokens = torch.arange(len(tables.part), device=self.dev)

    def _energies(self, E: torch.Tensor):
        t = self.tables
        exact, mapping = torch.unique(E.contiguous().view(torch.int64), return_inverse=True)
        ue = exact.view(torch.float64)
        lower = t.continuum_floor(t.nucCls[None], ue[:, None]).contiguous()
        minimum = t.minimum_remnant_mass(ue).contiguous()
        lab = torch.stack((ue, ue + t.target_mass), dim=-1).contiguous()
        return mapping, lab, lower, minimum

    def _least(self, last, budget, X, eid, minimum):
        n = len(X)
        if n == 0:
            return minimum.new_empty(0)
        t = self.tables
        costs, groups = self.cache.lookup(last, budget, X[:, 2], X[:, 3])
        output = minimum.new_empty(n)
        self._minimum[(self._triton.cdiv(n, 2),)](
            t.nucA,
            t.nucZ,
            X.contiguous(),
            groups.contiguous(),
            costs,
            eid.contiguous(),
            minimum,
            output,
            n,
            self.n_iso,
            self.slots,
            self.tile,
            2,
            enable_fp_fusion=False,
            num_warps=8,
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
                nx,
                groups.contiguous(),
                costs,
                eid[row].contiguous(),
                lab,
                W[row].contiguous(),
                (M[row] + t.mtok[token]).contiguous(),
                t.nucA,
                t.nucZ,
                t._iso_ref,
                t._iso_ground,
                t._iso_lab_floor,
                lower,
                minimum,
                result,
                len(token),
                self.n_iso,
                self.slots,
                self.tile,
                2,
                t.allow_null_residual,
                enable_fp_fusion=False,
                num_warps=8,
            )
            allowed[row, token] = result
        eos = t.mode_masks(X, M, W, E).any(dim=1)
        least = self._least(last, budget, X, eid, minimum)
        return torch.cat((allowed, eos[:, None]), dim=1), least


def targets_from_rows_multichan(rows: dict, LB: MultiChannelTables):
    """Unified (Ar40, C12, O16, free_p, free_n) target extractor for C scoring."""
    import lb67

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
            else:
                assert bool(has_rem.all()), "nuclear target row missing remnant"
        rem_pos = residual.long().argmax(dim=1)
        ar = torch.arange(B, device=dev)
        rem = torch.where(has_rem, cl[ar, rem_pos], torch.zeros(B, dtype=torch.long, device=dev))
        mode = torch.where(has_rem, rows["variable"].bool().to(dev)[ar, rem_pos].long(), torch.zeros(B, dtype=torch.long, device=dev))
        live_p = sm & ~residual
    if dev.type == "cuda":
        torch._assert_async((tok[live_p] >= 0).all(), "ordinary slot is not a catalog particle")
    else:
        assert bool((tok[live_p] >= 0).all()), "ordinary slot is not a catalog particle"
    t = torch.where(live_p, tok, torch.full_like(tok, 99))
    t, _ = t.sort(dim=1)
    n = live_p.sum(dim=1)
    s_max = int(getattr(LB, "slots", lb67.S_MAX))
    if dev.type == "cuda":
        torch._assert_async((n <= s_max).all(), f"ordinary particle count exceeds S_MAX={s_max}")
    else:
        assert bool((n <= s_max).all()), f"ordinary particle count exceeds S_MAX={s_max} (max={int(n.max())})"
    lists = torch.full((B, s_max), -1, dtype=torch.long, device=dev)
    w = min(M, s_max)
    lists[:, :w] = torch.where(t[:, :w] < 99, t[:, :w], torch.full_like(t[:, :w], -1))
    return lists, n, mode, rem


# --------------------------------------------------------------------------- Compiled FastMultiC (exact FP32/TF32)
class _FastMultiCBucketForward(nn.Module):
    """Parameter-sharing compiled TopoModel76 forward supporting dynamic per-channel (s_lo, s_hi)."""

    def __init__(self, tmdl, *, ntok: int, u_eps: float, part: torch.Tensor):
        super().__init__()
        self.cls = tmdl.cls
        self.role = tmdl.role
        self.eos = tmdl.eos
        self.pos = tmdl.pos
        self.cond = tmdl.cond
        self.s_in = tmdl.s_in
        self.feat = tmdl.feat
        self.layers = tmdl.tr.layers
        self.norm = tmdl.norm
        self.nfreq = int(tmdl.nfreq)
        self.ntok = int(ntok)
        self.u_eps = float(u_eps)
        dev = tmdl.cls.weight.device
        self.register_buffer("part", part.to(dev), persistent=False)
        self.register_buffer(
            "freq_k",
            torch.arange(1, self.nfreq + 1, device=dev, dtype=torch.float32) * (math.pi / 2.5),
            persistent=False,
        )

    def _cond_features(self, s: torch.Tensor, m1: torch.Tensor, m2: torch.Tensor, s_lo: torch.Tensor, s_hi: torch.Tensor) -> torch.Tensor:
        W = s.double().clamp_min(0).sqrt()
        tcm = (W - m1.double() - m2.double()).clamp_min(1e-4)
        lt = torch.log(tcm).float()
        u = ((s.double() - s_lo) / (s_hi - s_lo)).clamp(self.u_eps, 1.0 - self.u_eps)
        y = torch.log(u) - torch.log1p(-u)
        ang = lt[:, None] * self.freq_k[None]
        return torch.cat(
            (
                lt[:, None],
                (tcm.float() / 8.0)[:, None],
                (y.float().clamp(-12.0, 12.0) / 4.0)[:, None],
                torch.sin(ang),
                torch.cos(ang),
            ),
            dim=1,
        )

    def forward(
        self,
        cls_i: torch.Tensor,
        s: torch.Tensor,
        m: torch.Tensor,
        zc: torch.Tensor,
        x_tok: torch.Tensor,
        feats: torch.Tensor,
        s_lo: torch.Tensor,
        s_hi: torch.Tensor,
    ) -> torch.Tensor:
        e = self.cls(cls_i) + self.role.weight[0]
        cf = self._cond_features(s, m[:, 0], m[:, 1], s_lo, s_hi)
        prefix = torch.cat((e, self.s_in(cf)[:, None]), dim=1) + zc[:, None].to(e.dtype)
        B, Lt = x_tok.shape
        is_eos = x_tok >= self.ntok
        cl = self.part[x_tok.clamp_max(self.ntok - 1)]
        et = torch.where(is_eos[..., None], self.eos.weight[0].expand(B, Lt, -1), self.cls(cl)) + self.role.weight[1]
        h = torch.cat((prefix, et), dim=1)
        L = h.shape[1]
        h = h + self.pos.weight[None, :L]
        add = self.cond(cf)[:, None] + self.feat(feats[:, : L - 2])
        h = torch.cat((h[:, :2], h[:, 2:] + add), dim=1)
        x = h
        for layer in self.layers:
            nx = layer.norm1(x)
            mha = layer.self_attn
            B_, L_, D_ = nx.shape
            H = mha.num_heads
            dh = D_ // H
            qkv = F.linear(nx, mha.in_proj_weight, mha.in_proj_bias)
            q, k, v = qkv.view(B_, L_, 3, H, dh).unbind(dim=2)
            a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
            x = x + mha.out_proj(a.transpose(1, 2).reshape(B_, L_, D_))
            x = x + layer.linear2(F.gelu(layer.linear1(layer.norm2(x))))
        return self.norm(x)


class _FastMultiCPostHead(nn.Module):
    """Parameter-sharing compiled C head + mode_head + dynamic-support s_logpdf."""

    def __init__(self, tmdl, *, nmix: int, u_eps: float, logs_min: float, logs_max: float):
        super().__init__()
        self.head = tmdl.head
        self.mode_head = tmdl.mode_head
        self.s_head = tmdl.s_head
        self.s_loss = bool(tmdl.s_loss)
        self.nmix = int(nmix)
        self.u_eps = float(u_eps)
        self.logs_min = float(logs_min)
        self.logs_max = float(logs_max)

    def forward(
        self,
        h: torch.Tensor,
        n: torch.Tensor,
        y: torch.Tensor,
        mode: torch.Tensor,
        allowed: torch.Tensor,
        live_T: torch.Tensor,
        mm: torch.Tensor,
        s: torch.Tensor,
        zp_sfac: torch.Tensor,
        s_lo: torch.Tensor,
        s_hi: torch.Tensor,
        log_s_span: torch.Tensor,
    ):
        B, T = y.shape
        ar = torch.arange(B, device=h.device)
        logits = self.head(h[:, 2 : 2 + T])
        mlog = self.mode_head(h[ar, n + 3])
        tgt_ok = allowed.gather(2, y[..., None])[..., 0] | ~live_T
        mode_ok = mm.gather(1, mode[:, None])[:, 0]

        u = (s.double() - s_lo) / (s_hi - s_lo)
        inside = (u > 0.0) & (u < 1.0)
        u_cl = u.clamp(self.u_eps, 1.0 - self.u_eps)
        y_s = torch.log(u_cl) - torch.log1p(-u_cl)
        a_s, mu_s, ls_s = self.s_head(h[:, 1]).double().split(self.nmix, -1)
        ls_s = ls_s.clamp(self.logs_min, self.logs_max)
        z_s = (y_s[:, None] - mu_s) * torch.exp(-ls_s)
        lpk_s = -z_s - ls_s - 2.0 * F.softplus(-z_s)
        lp_y = torch.logsumexp(torch.log_softmax(a_s, -1) + lpk_s, -1)
        lps = (lp_y - torch.log(u_cl) - torch.log1p(-u_cl) - log_s_span) * zp_sfac.double()

        masked_truth = ~tgt_ok.all(1) | ~mode_ok | ~inside
        al_eff = allowed | ~live_T[..., None] | ~tgt_ok[..., None]
        mm_eff = mm | ~mode_ok[:, None]
        lg = logits.float().masked_fill(~al_eff, float("-inf"))
        lp = torch.log_softmax(lg, -1).gather(2, y[..., None])[..., 0]
        lp = torch.where(live_T, lp, torch.zeros_like(lp))
        ml = mlog.float().masked_fill(~mm_eff, float("-inf"))
        lpm = torch.log_softmax(ml, -1).gather(1, mode[:, None])[:, 0]
        ntok = -lp.double().sum(1)
        nmode = -lpm.double()
        nll_list = ntok + nmode
        nll_s = -lps
        nll = nll_list + (nll_s if self.s_loss else torch.zeros_like(nll_s))
        nll = torch.where(masked_truth, torch.full_like(nll, math.inf), nll)
        return nll, masked_truth, nll_s, nll_list, inside, ntok, nmode, lp, mode_ok


def log_s_interval_mass(
    a_s: torch.Tensor,
    mu_s: torch.Tensor,
    ls_s: torch.Tensor,
    u_a: float,
    u_b: float,
    *,
    u_eps: float = 1e-6,
    logs_min: float | None = None,
    logs_max: float | None = None,
) -> torch.Tensor:
    """Exact log probability mass ``log int_{u_a}^{u_b} p_C(u) du`` of C's logistic mixture in logit(u).

    Numerically exact in float64 across all tail regimes via ``logsigmoid`` and ``-expm1(-(z_b - z_a))``.
    When ``u_a <= 0`` and ``u_b >= 1``, returns exact ``0.0`` with zero overhead.
    """
    a_d = a_s.double()
    mu_d = mu_s.double()
    ls_d = ls_s.double()
    if logs_min is not None or logs_max is not None:
        ls_d = ls_d.clamp(
            min=float(logs_min) if logs_min is not None else -1e9,
            max=float(logs_max) if logs_max is not None else 1e9,
        )
    lo_open = float(u_a) > 1e-12
    hi_open = float(u_b) < 1.0 - 1e-12
    if not lo_open and not hi_open:
        return torch.zeros(a_d.shape[:-1], dtype=torch.float64, device=a_d.device)

    lpi = torch.log_softmax(a_d, dim=-1)
    inv_sig = torch.exp(-ls_d)
    if lo_open:
        ua_cl = min(max(float(u_a), float(u_eps)), 1.0 - float(u_eps))
        ya = math.log(ua_cl) - math.log1p(-ua_cl)
        za = (ya - mu_d) * inv_sig
    else:
        za = None
    if hi_open:
        ub_cl = min(max(float(u_b), float(u_eps)), 1.0 - float(u_eps))
        yb = math.log(ub_cl) - math.log1p(-ub_cl)
        zb = (yb - mu_d) * inv_sig
    else:
        zb = None

    if za is not None and zb is None:
        log_pk = F.logsigmoid(-za)
    elif za is None and zb is not None:
        log_pk = F.logsigmoid(zb)
    else:
        assert za is not None and zb is not None
        dz = (zb - za).clamp_min(1e-15)
        log_pk = F.logsigmoid(zb) + F.logsigmoid(-za) + torch.log((-torch.expm1(-dz)).clamp_min(1e-300))
    return torch.logsumexp(lpi + log_pk, dim=-1)


# --------------------------------------------------------------------------- Native Absolute Cross-Section Head (RateHeadM2)
def _eval_clamped_bspline_np(u: np.ndarray, n_basis: int, degree: int) -> np.ndarray:
    """Evaluate ``n_basis`` clamped B-spline basis functions of ``degree`` on ``u in [0, 1]``."""
    x = np.clip(np.asarray(u, dtype=np.float64).reshape(-1), 0.0, 1.0)
    n_pts = int(x.size)
    k_tot = int(n_basis)
    p = int(degree)
    if k_tot < p + 1:
        raise ValueError(f"n_basis={k_tot} must be >= degree + 1 = {p + 1}")
    n_int = k_tot - p - 1
    interior = np.linspace(0.0, 1.0, n_int + 2, dtype=np.float64)[1:-1] if n_int > 0 else np.empty(0, dtype=np.float64)
    knots = np.concatenate([np.zeros(p + 1, dtype=np.float64), interior, np.ones(p + 1, dtype=np.float64)])

    b_mat = np.zeros((n_pts, k_tot + p), dtype=np.float64)
    for i in range(k_tot + p):
        lo, hi = knots[i], knots[i + 1]
        if hi > lo:
            b_mat[:, i] = np.where((x >= lo) & (x < hi), 1.0, 0.0)
    right_mask = x >= 1.0 - 1e-15
    if np.any(right_mask):
        last_valid = int(np.max(np.flatnonzero(knots[1:] > knots[:-1])))
        b_mat[right_mask, :] = 0.0
        b_mat[right_mask, last_valid] = 1.0

    for d in range(1, p + 1):
        n_cur = k_tot + p - d
        b_next = np.zeros((n_pts, n_cur), dtype=np.float64)
        for i in range(n_cur):
            d1 = knots[i + d] - knots[i]
            d2 = knots[i + d + 1] - knots[i + 1]
            t1 = ((x - knots[i]) / d1) * b_mat[:, i] if d1 > 0.0 else 0.0
            t2 = ((knots[i + d + 1] - x) / d2) * b_mat[:, i + 1] if d2 > 0.0 else 0.0
            b_next[:, i] = t1 + t2
        b_mat = b_next
    return b_mat, knots


def _eval_clamped_bspline_torch(
    u: torch.Tensor,
    knots_list: tuple[float, ...],
    n_basis: int,
    degree: int,
    *,
    knots_t: torch.Tensor | None = None,
) -> torch.Tensor:
    """Vectorized differentiable PyTorch Cox-de Boor clamped B-spline evaluation on ``u in [0, 1]``."""
    orig_shape = u.shape
    x = u.double().clamp(0.0, 1.0).reshape(-1)
    n_pts = int(x.numel())
    k_tot = int(n_basis)
    p = int(degree)
    dev = x.device
    if n_pts == 0:
        return torch.empty((*orig_shape, k_tot), dtype=torch.float64, device=dev)

    kt = (
        knots_t.to(device=dev, dtype=torch.float64)
        if knots_t is not None
        else torch.tensor(knots_list, dtype=torch.float64, device=dev)
    )
    x_col = x[:, None]
    b_mat = ((x_col >= kt[:-1][None, :]) & (x_col < kt[1:][None, :])).to(torch.float64)
    last_valid = 0
    for i in range(k_tot + p):
        if knots_list[i + 1] > knots_list[i]:
            last_valid = i
    right_mask = x >= (1.0 - 1e-15)
    one_hot_last = torch.zeros((1, k_tot + p), dtype=torch.float64, device=dev)
    one_hot_last[0, last_valid] = 1.0
    b_mat = torch.where(right_mask[:, None], one_hot_last, b_mat)

    for d in range(1, p + 1):
        n_cur = k_tot + p - d
        k_i = kt[:n_cur][None, :]
        k_id = kt[d : d + n_cur][None, :]
        k_i1 = kt[1 : 1 + n_cur][None, :]
        k_id1 = kt[d + 1 : d + 1 + n_cur][None, :]
        d1 = k_id - k_i
        d2 = k_id1 - k_i1
        pos1 = d1 > 0.0
        pos2 = d2 > 0.0
        safe_d1 = torch.where(pos1, d1, torch.ones_like(d1))
        safe_d2 = torch.where(pos2, d2, torch.ones_like(d2))
        w1 = torch.where(pos1, (x_col - k_i) / safe_d1, torch.zeros_like(x_col))
        w2 = torch.where(pos2, (k_id1 - x_col) / safe_d2, torch.zeros_like(x_col))
        b_mat = w1 * b_mat[:, :-1] + w2 * b_mat[:, 1:]
    return b_mat.reshape(*orig_shape, k_tot)


def _build_orthonormal_log_e_bspline_transform(
    rate_knots: int,
    *,
    n_quad_per_span: int = 16,
) -> tuple[tuple[float, ...], np.ndarray, np.ndarray, int]:
    """Construct exact continuous zero-mean orthonormal clamped B-spline transform in ``log E``.

    Returns ``(knots_tuple, m_perp [K, K-1], r_norm [K-1, K-1], degree)`` such that on
    ``u(E) = (log E - log E_lo) / (log E_hi - log E_lo) in [0, 1]``:
      - ``B_perp(log E) = S(u(E)) @ m_perp`` has exact continuous zero integral:
        ``int_{E_lo}^{E_hi} B_perp(log E) d(log E) == 0``,
      - exact continuous L2 orthonormality:
        ``(1 / log(E_hi / E_lo)) int_{E_lo}^{E_hi} B_perp^T B_perp d(log E) == I_{K-1}``,
      - modes ordered from smoothest (linear log-E tilt) to wiggliest via second-difference roughness.
    """
    k_tot = int(rate_knots)
    if k_tot < 1:
        raise ValueError(f"rate_knots must be >= 1, got {rate_knots!r}")
    if k_tot == 1:
        return (0.0, 1.0), np.zeros((1, 0), dtype=np.float64), np.zeros((0, 0), dtype=np.float64), 0

    deg = min(3, k_tot - 1)
    n_int = k_tot - deg - 1
    breaks = np.linspace(0.0, 1.0, n_int + 2, dtype=np.float64)
    gx, gw = np.polynomial.legendre.leggauss(int(n_quad_per_span))
    u_parts, w_parts = [], []
    for a, b in zip(breaks[:-1], breaks[1:]):
        u_parts.append(0.5 * (b - a) * gx + 0.5 * (a + b))
        w_parts.append(0.5 * (b - a) * gw)
    u_quad = np.concatenate(u_parts)
    w_quad = np.concatenate(w_parts)

    s_quad, knots = _eval_clamped_bspline_np(u_quad, k_tot, deg)  # [Q, K]
    c_vec = s_quad.T @ w_quad  # [K], exact integral int_0^1 S_k(u) du
    g_mat = (s_quad * w_quad[:, None]).T @ s_quad  # [K, K], exact Gram matrix
    g_mat = 0.5 * (g_mat + g_mat.T)

    # Exact nullspace of c_vec^T -> zero continuous integral int_0^1 (S(u) @ N) du == 0
    _, _, vt = np.linalg.svd(c_vec.reshape(1, k_tot), full_matrices=True)
    n_null = vt[1:, :].T  # [K, K-1]
    g_sub = n_null.T @ g_mat @ n_null
    g_sub = 0.5 * (g_sub + g_sub.T)
    l_sub = np.linalg.cholesky(g_sub)
    q0 = np.linalg.solve(l_sub, n_null.T).T  # [K, K-1], q0^T G q0 == I_{K-1} and c_vec^T q0 == 0

    # Order modes from smoothest to wiggliest via discrete second-difference roughness in log E
    u_dense = np.linspace(0.0, 1.0, 256, dtype=np.float64)
    s_dense, _ = _eval_clamped_bspline_np(u_dense, k_tot, deg)
    b0_dense = s_dense @ q0  # [256, K-1]
    d2_b0 = b0_dense[2:] - 2.0 * b0_dense[1:-1] + b0_dense[:-2]
    r0 = 0.5 * (d2_b0.T @ d2_b0 + (d2_b0.T @ d2_b0).T)
    _, vec_r = np.linalg.eigh(r0)
    m_perp = q0 @ vec_r  # [K, K-1]

    b_dense = s_dense @ m_perp
    for j in range(k_tot - 1):
        col = b_dense[:, j]
        slope = float(col[-1] - col[0])
        if abs(slope) > 1e-12:
            if slope < 0.0:
                m_perp[:, j] = -m_perp[:, j]
        else:
            idx_m = int(np.argmax(np.abs(col)))
            if col[idx_m] < 0.0:
                m_perp[:, j] = -m_perp[:, j]

    b_signed = s_dense @ m_perp
    d2_signed = b_signed[2:] - 2.0 * b_signed[1:-1] + b_signed[:-2]
    r_mat = 0.5 * (d2_signed.T @ d2_signed + (d2_signed.T @ d2_signed).T)
    mean_rough = max(float(np.trace(r_mat)) / float(k_tot - 1), 1e-12)
    r_norm = r_mat / mean_rough
    return tuple(float(x) for x in knots.tolist()), m_perp, r_norm, deg


VALID_RATE_MODES = ("s_head_residual", "direct_log_sigma_over_e")


class RateHeadM2(nn.Module):
    """Absolute cross-section rate & log-E B-spline shape head reading C's position-1 state ``h[:, 1]``.

    Supports two parameterizations on ``[E_lo, E_hi)`` (in ``10^-38 cm^2 / target``):
      - ``rate_mode="s_head_residual"`` (legacy):
          ``log sigma_tot(E | c, z') = log(2 * M_T * p_C(s(E) | c, z')) + log_i_ref + delta_log_i(h1) + B_perp(log E) @ theta_shape(h1)``
      - ``rate_mode="direct_log_sigma_over_e"`` (decoupled, flux-independent, future-proof default for high-E):
          ``log sigma_tot(E | c, z') = log(E) + log_i_ref + delta_log_i(h1) + B_perp(log E) @ theta_shape(h1)``
    with zero-initialized final linear layer and ``log_i_ref = 0.0`` so a fresh head outputs exact zero offset
    (exact flat Bjorken scaling ``sigma(E)/E = 1`` in ``direct_log_sigma_over_e`` mode).
    """

    def __init__(
        self,
        d: int,
        *,
        rate_knots: int = 5,
        e_lo: float = DEFAULT_E_LO,
        e_hi: float = DEFAULT_E_HI,
        log_i_ref: float = 0.0,
        rate_mode: str = "s_head_residual",
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        if str(rate_mode) not in VALID_RATE_MODES:
            raise ValueError(f"Unsupported rate_mode={rate_mode!r}; expected one of {VALID_RATE_MODES}")
        self.d = int(d)
        self.rate_knots = int(rate_knots)
        self.n_shape = max(0, self.rate_knots - 1)
        self.rate_mode = str(rate_mode)
        self.e_lo = float(e_lo)
        self.e_hi = float(e_hi)
        self.log_e_lo = math.log(self.e_lo)
        self.log_e_span = math.log(self.e_hi) - math.log(self.e_lo)
        self._default_log_i_ref = float(log_i_ref)

        knots_tuple, m_perp, r_norm, deg = _build_orthonormal_log_e_bspline_transform(self.rate_knots)
        self._knots_tuple = knots_tuple
        self._degree = int(deg)

        dev = torch.device(device)
        if self.rate_mode == "direct_log_sigma_over_e":
            self.in_norm = nn.LayerNorm(self.d).to(dev)
            self.fc1 = nn.Linear(self.d, self.d).to(dev)
            self.fc2 = nn.Linear(self.d, self.d).to(dev)
            self.out_proj = nn.Linear(self.d, self.rate_knots).to(dev)
            self.net = None
        else:
            self.net = nn.Sequential(
                nn.Linear(self.d, max(1, self.d // 2)),
                nn.GELU(),
                nn.Linear(max(1, self.d // 2), self.rate_knots),
            ).to(dev)
            self.in_norm = None
            self.fc1 = None
            self.fc2 = None
            self.out_proj = None
        self.register_buffer("log_i_ref", torch.tensor(float(log_i_ref), dtype=torch.float64, device=dev))
        self.register_buffer("_knots_t", torch.as_tensor(knots_tuple, dtype=torch.float64, device=dev), persistent=False)
        self.register_buffer("_m_perp", torch.as_tensor(m_perp, dtype=torch.float64, device=dev), persistent=False)
        self.register_buffer("_r_norm", torch.as_tensor(r_norm, dtype=torch.float64, device=dev), persistent=False)
        self.reset_zero_offset_init()

        def _pre_load_hook(
            module: "RateHeadM2",
            state_dict: dict[str, Any],
            prefix: str,
            local_metadata: Any,
            strict: bool,
            missing_keys: list[str],
            unexpected_keys: list[str],
            error_msgs: list[str],
        ) -> None:
            # Allow ONLY pre-rate-head parent checkpoints (where ALL rate_head.* keys are absent
            # while parent keys are present) to load cleanly with zero-offset initialization!
            if prefix != "" and len(state_dict) > 0 and not any(k.startswith(prefix) for k in state_dict):
                module.reset_zero_offset_init()
                for k, v in module.state_dict().items():
                    state_dict[prefix + k] = v.detach().clone()

        self._register_load_state_dict_pre_hook(_pre_load_hook, with_module=True)

    @torch.no_grad()
    def reset_zero_offset_init(self) -> None:
        """Reset final linear layer and ``log_i_ref`` so the head outputs exact ``0.0`` everywhere."""
        if self.rate_mode == "direct_log_sigma_over_e":
            assert self.out_proj is not None
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)
        else:
            assert self.net is not None
            nn.init.zeros_(self.net[2].weight)
            nn.init.zeros_(self.net[2].bias)
        self.log_i_ref.fill_(self._default_log_i_ref)

    def eval_b_perp(self, e_gev: torch.Tensor) -> torch.Tensor:
        """Evaluate zero-mean orthonormal clamped cubic B-spline basis ``B_perp(log E)`` ``[..., K - 1]``."""
        e_d = e_gev.double().clamp_min(1e-12)
        if self.n_shape == 0:
            return torch.zeros((*e_d.shape, 0), dtype=torch.float64, device=e_d.device)
        u = ((torch.log(e_d) - self.log_e_lo) / self.log_e_span).clamp(0.0, 1.0)
        s_u = _eval_clamped_bspline_torch(
            u, self._knots_tuple, self.rate_knots, self._degree, knots_t=self._knots_t
        )
        return s_u @ self._m_perp.to(device=e_d.device, dtype=torch.float64)

    def precompute_head(self, h1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Alias for ``self(h1)`` returning ``(delta_log_i, theta_shape)`` in float64."""
        return self(h1)

    def forward(self, h1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map position-1 prefix hidden state ``h1 [..., d]`` -> ``(delta_log_i [...], theta_shape [..., K-1])``."""
        if self.rate_mode == "direct_log_sigma_over_e":
            assert self.in_norm is not None and self.fc1 is not None and self.fc2 is not None and self.out_proj is not None
            x = F.gelu(self.fc1(self.in_norm(h1.to(dtype=self.fc1.weight.dtype))))
            x = x + F.gelu(self.fc2(x))
            raw = self.out_proj(x).double()
            return raw[..., 0], raw[..., 1:]
        assert self.net is not None
        raw = self.net(h1.to(dtype=self.net[0].weight.dtype)).double()
        return raw[..., 0], raw[..., 1:]

    def delta_log_sigma(
        self,
        h1: torch.Tensor,
        e_gev: torch.Tensor,
        *,
        b_perp: torch.Tensor | None = None,
        precomputed_head: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Evaluate ``log_i_ref + delta_log_i(h1) + B_perp(log E) @ theta_shape(h1)`` in float64.

        Supports elementwise ``(h1 [N, d], e_gev [N]) -> [N]`` and outer/grid ``(h1 [N, d], e_gev [N, M] or [1, M]) -> [N, M]``.
        Optional ``b_perp`` and ``precomputed_head=(delta_i, theta_sh)`` skip redundant spline/MLP recomputation.
        """
        delta_i, theta_sh = self(h1) if precomputed_head is None else precomputed_head
        base = self.log_i_ref.to(delta_i.device) + delta_i
        if self.n_shape == 0:
            if e_gev.ndim > delta_i.ndim:
                out_shape = torch.broadcast_shapes(base[:, None].shape, e_gev.shape)
                return base[:, None].expand(out_shape)
            return base
        bp = self.eval_b_perp(e_gev) if b_perp is None else b_perp.to(device=theta_sh.device, dtype=torch.float64)
        if bp.ndim == theta_sh.ndim + 1:
            # h1: [N, d], bp: [N, M, K-1] or [1, M, K-1] -> [N, M]
            if bp.ndim == 3 and int(bp.shape[0]) == 1 and theta_sh.ndim == 2:
                shape_term = theta_sh @ bp[0].transpose(-1, -2)
            else:
                shape_term = (bp * theta_sh[:, None, :]).sum(dim=-1)
            return base[:, None] + shape_term
        shape_term = (bp * theta_sh).sum(dim=-1)
        return base + shape_term

    def smoothness_penalty(self, theta_shape: torch.Tensor) -> torch.Tensor:
        """Normalized discrete second-difference roughness penalty ``theta_shape^T R_norm theta_shape``."""
        ts = theta_shape.double()
        if self.n_shape == 0:
            return torch.zeros(ts.shape[:-1], dtype=torch.float64, device=ts.device)
        r_mat = self._r_norm.to(device=ts.device, dtype=torch.float64)
        return ((ts @ r_mat) * ts).sum(dim=-1)


def project_rate_head_knots_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    target_rate_head: RateHeadM2,
    *,
    prefix: str = "rate_head.",
    src_e_lo: float | None = None,
    src_e_hi: float | None = None,
    tail_roughness_reg: float = 1e-3,
) -> dict[str, torch.Tensor]:
    """Project a ``RateHeadM2`` state_dict from ``K_src`` knots (e.g. ``5``) onto ``target_rate_head`` (e.g. ``K=7``).

    Maps the final linear layer ``(delta_log_i, theta_shape_src)`` onto ``target_rate_head``'s
    continuous log-E orthonormal clamped B-spline basis via exact L2 Galerkin projection over
    the source/target overlap ``[max(src_e_lo, dst_e_lo), min(src_e_hi, dst_e_hi)]``. When the
    target domain extends beyond the source domain (e.g. ``[0.11, 9.0] -> [0.11, 30.0]`` GeV),
    adds ``tail_roughness_reg`` times ``target_rate_head._r_norm`` so the unobserved extension
    receives smooth natural-spline continuation without boundary blow-up.
    """
    sd = {k: v.clone() if torch.is_tensor(v) else v for k, v in state_dict.items()}
    w_key = prefix + "net.2.weight"
    b_key = prefix + "net.2.bias"
    if w_key not in sd or b_key not in sd:
        return sd
    w_src = sd[w_key]
    b_src = sd[b_key]
    k_src = int(w_src.shape[0])
    k_dst = int(target_rate_head.rate_knots)
    e_lo_s = float(target_rate_head.e_lo if src_e_lo is None else src_e_lo)
    e_hi_s = float(target_rate_head.e_hi if src_e_hi is None else src_e_hi)
    if k_src == k_dst and abs(e_lo_s - target_rate_head.e_lo) < 1e-12 and abs(e_hi_s - target_rate_head.e_hi) < 1e-12:
        return sd

    src_head = RateHeadM2(
        target_rate_head.d,
        rate_knots=k_src,
        e_lo=e_lo_s,
        e_hi=e_hi_s,
        device="cpu",
    )
    # Dense log-uniform quadrature across the overlap support [max(e_lo), min(e_hi)]
    ov_lo = max(e_lo_s, target_rate_head.e_lo)
    ov_hi = min(e_hi_s, target_rate_head.e_hi)
    if ov_lo >= ov_hi:
        raise ValueError(f"Empty overlap between src [{e_lo_s}, {e_hi_s}] and dst [{target_rate_head.e_lo}, {target_rate_head.e_hi}]")
    n_quad = 512
    e_grid = torch.exp(torch.linspace(math.log(ov_lo), math.log(ov_hi), n_quad, dtype=torch.float64))
    phi_src = torch.cat([torch.ones((n_quad, 1), dtype=torch.float64), src_head.eval_b_perp(e_grid)], dim=1)  # [N, K_src]
    phi_dst = torch.cat([torch.ones((n_quad, 1), dtype=torch.float64), target_rate_head.eval_b_perp(e_grid)], dim=1)  # [N, K_dst]
    # Exact L2 Galerkin projection on overlap; apply natural roughness ridge only when extending domain
    lhs = (phi_dst.T @ phi_dst) / float(n_quad) + 1e-10 * torch.eye(k_dst, dtype=torch.float64)
    extends_domain = (ov_lo > target_rate_head.e_lo + 1e-12) or (ov_hi < target_rate_head.e_hi - 1e-12)
    if extends_domain and target_rate_head.n_shape > 0 and tail_roughness_reg > 0.0:
        r_full = torch.zeros((k_dst, k_dst), dtype=torch.float64)
        r_full[1:, 1:] = target_rate_head._r_norm.detach().cpu().double()
        lhs = lhs + float(tail_roughness_reg) * r_full
    rhs = (phi_dst.T @ phi_src) / float(n_quad)
    t_mat = torch.linalg.solve(lhs, rhs).to(device=w_src.device, dtype=torch.float64)  # [K_dst, K_src]
    sd[w_key] = (t_mat @ w_src.double()).to(dtype=w_src.dtype)
    sd[b_key] = (t_mat @ b_src.double()).to(dtype=b_src.dtype)
    return sd


def load_multichan_c_state_dict(
    c_model: nn.Module,
    state_dict: Mapping[str, torch.Tensor],
    *,
    allow_rate_knots_projection: bool = False,
    allow_rate_head_upgrade: bool = False,
    src_rate_e_lo: float | None = None,
    src_rate_e_hi: float | None = None,
    allow_slot_cap_upcast: bool = True,
):
    """Load ``c_model`` state_dict strictly while allowing ONLY ``rate_head.*`` keys to be absent as a group.

    When loading pre-rate-head checkpoints (such as ``step_0100000.pt``), resets ``c_model.rate_head``
    to its exact zero-offset initialization and loads all other parameters/buffers with ``strict=True``.
    When ``allow_rate_knots_projection=True``, projects a mismatched ``rate_head`` knot count (e.g.
    ``rate_knots=5 -> 7``) onto ``c_model.rate_head`` via ``project_rate_head_knots_state_dict``.
    When ``allow_rate_head_upgrade=True``, cleanly drops incompatible legacy ``rate_head.*`` weights
    (e.g. upgrading ``s_head_residual`` -> ``direct_log_sigma_over_e``) and initializes the new head
    at zero-offset while keeping ``strict=True`` on every non-rate parameter.
    When ``allow_slot_cap_upcast=True`` (default), zero-pads lower-capacity ``pos.weight`` rows into
    higher-capacity models (e.g. ``slot_cap=33 -> 64/120``) while failing closed on downcasts.
    Raises ``RuntimeError`` on any other missing key, any unexpected key, or partially missing ``rate_head.*`` keys.
    """
    sd = dict(state_dict)
    cur_sd = c_model.state_dict()
    if allow_slot_cap_upcast:
        sd = upcast_slot_cap_state_dict(sd, cur_sd)
    expected = set(cur_sd.keys())
    rh_keys = {k for k in expected if k.startswith("rate_head.")}
    if allow_rate_head_upgrade and rh_keys:
        sd_rh_keys = {k for k in sd.keys() if k.startswith("rate_head.")}
        mismatch = (sd_rh_keys != rh_keys) or any(
            tuple(sd[k].shape) != tuple(cur_sd[k].shape) for k in rh_keys if k in sd
        )
        if mismatch:
            for k in list(sd_rh_keys):
                sd.pop(k, None)
    provided = set(sd.keys())

    unexpected = sorted(provided - expected)
    missing = sorted(expected - provided)
    missing_non_rate = [k for k in missing if k not in rh_keys]

    if unexpected or missing_non_rate:
        parts = []
        if missing_non_rate:
            parts.append(f"Missing key(s) in state_dict: {missing_non_rate}.")
        if unexpected:
            parts.append(f"Unexpected key(s) in state_dict: {unexpected}.")
        raise RuntimeError("Error(s) in loading state_dict for SharedC76Multi:\n\t" + "\n\t".join(parts))

    missing_rate = [k for k in missing if k in rh_keys]
    if missing_rate:
        if len(missing_rate) != len(rh_keys):
            raise RuntimeError(
                f"Error(s) in loading state_dict for SharedC76Multi:\n\t"
                f"Partially missing rate_head key(s) in state_dict: {missing_rate}."
            )
        rate_mod = getattr(c_model, "rate_head", None)
        if rate_mod is not None and hasattr(rate_mod, "reset_zero_offset_init"):
            rate_mod.reset_zero_offset_init()
        cur_sd = c_model.state_dict()
        for k in rh_keys:
            sd[k] = cur_sd[k].detach().clone()
        c_model.load_state_dict(sd, strict=True)
        return nn.modules.module._IncompatibleKeys(missing_keys=missing_rate, unexpected_keys=[])

    if allow_rate_knots_projection:
        rate_mod = getattr(c_model, "rate_head", None)
        if isinstance(rate_mod, RateHeadM2) and rate_mod.rate_mode == "s_head_residual":
            sd = project_rate_head_knots_state_dict(
                sd, rate_mod, prefix="rate_head.", src_e_lo=src_rate_e_lo, src_e_hi=src_rate_e_hi
            )

    return c_model.load_state_dict(sd, strict=True)


def load_multichan_network_state_dict(
    network: nn.ModuleDict,
    state_dict: Mapping[str, torch.Tensor],
    *,
    allow_slot_cap_upcast: bool = True,
    allow_rate_head_upgrade: bool = False,
    ckpt_contract: Mapping[str, Any] | None = None,
):
    """Load top-level ``ModuleDict({composition, kinematics, context, zmap})`` strictly,
    allowing ONLY ``composition.rate_head.*`` keys to be absent on pre-rate-head checkpoints
    (or cleanly upgraded when ``allow_rate_head_upgrade=True``)."""
    if ckpt_contract is not None and "kinematics" in network:
        from .qmax import resolve_qmax, verify_k_model_qmax

        verify_k_model_qmax(network["kinematics"], resolve_qmax(ckpt_contract))
    sd = dict(state_dict)
    cur_sd = network.state_dict()
    if allow_slot_cap_upcast:
        sd = upcast_slot_cap_state_dict(sd, cur_sd)
    expected = set(cur_sd.keys())
    rh_keys = {k for k in expected if k.startswith("composition.rate_head.")}
    if allow_rate_head_upgrade and rh_keys:
        sd_rh_keys = {k for k in sd.keys() if k.startswith("composition.rate_head.")}
        mismatch = (sd_rh_keys != rh_keys) or any(
            tuple(sd[k].shape) != tuple(cur_sd[k].shape) for k in rh_keys if k in sd
        )
        if mismatch:
            for k in list(sd_rh_keys):
                sd.pop(k, None)
    provided = set(sd.keys())

    unexpected = sorted(provided - expected)
    missing = sorted(expected - provided)
    missing_non_rate = [k for k in missing if k not in rh_keys]
    if unexpected or missing_non_rate:
        parts = []
        if missing_non_rate:
            parts.append(f"Missing key(s) in state_dict: {missing_non_rate}.")
        if unexpected:
            parts.append(f"Unexpected key(s) in state_dict: {unexpected}.")
        raise RuntimeError("Error(s) in loading state_dict for ModuleDict:\n\t" + "\n\t".join(parts))

    missing_rate = [k for k in missing if k in rh_keys]
    if missing_rate:
        if len(missing_rate) != len(rh_keys):
            raise RuntimeError(
                f"Error(s) in loading state_dict for ModuleDict:\n\t"
                f"Partially missing composition.rate_head key(s): {missing_rate}."
            )
        comp = network["composition"]
        if getattr(comp, "rate_head", None) is not None:
            comp.rate_head.reset_zero_offset_init()
        cur_sd = network.state_dict()
        for k in rh_keys:
            sd[k] = cur_sd[k].detach().clone()
        network.load_state_dict(sd, strict=True)
        return nn.modules.module._IncompatibleKeys(missing_keys=missing_rate, unexpected_keys=[])

    return network.load_state_dict(sd, strict=True)


def _eval_flux_spec_np(e_arr: np.ndarray, flux_spec: Mapping[str, Any]) -> np.ndarray:
    """Evaluate bank flux weight ``phi(E)`` (matching H5 ``/rate/normalization/exposure`` convention)."""
    e = np.asarray(e_arr, dtype=np.float64)
    kind = str(flux_spec.get("flux_kind", flux_spec.get("kind", ""))).lower()
    if kind == "power_law":
        pw = float(flux_spec["flux_power"])
        eref = float(flux_spec["flux_reference_gev"])
        if not (math.isfinite(pw) and math.isfinite(eref) and eref > 0.0):
            raise ValueError(f"Invalid power_law flux_spec: {flux_spec}")
        return np.power(np.maximum(e, 1e-12) / eref, pw)
    if kind == "uniform":
        val = float(flux_spec.get("flux_value", 1.0))
        if not (math.isfinite(val) and val > 0.0):
            raise ValueError(f"Invalid uniform flux_spec: {flux_spec}")
        return np.full_like(e, val, dtype=np.float64)
    if kind == "histogram":
        fe = np.asarray(flux_spec["flux_edges"], dtype=np.float64)
        fv = np.asarray(flux_spec["flux_values"], dtype=np.float64)
        if fe.ndim != 1 or fv.ndim != 1 or fe.size != fv.size + 1 or np.any(np.diff(fe) <= 0.0):
            raise ValueError("Invalid histogram flux_spec edges/values")
        idx = np.clip(np.searchsorted(fe, e, side="right") - 1, 0, fv.size - 1)
        inside = (e >= fe[0]) & (e <= fe[-1])
        return np.where(inside, np.maximum(fv[idx], 0.0), 0.0)
    raise ValueError(f"Unsupported calibrated flux_spec kind: {kind!r}")


def _validate_flux_rate_bins(frb: Any) -> tuple[bool, float | None, dict[str, Any] | None]:
    """Validate a ``flux_rate_bins`` dict and return ``(ok, rate_total_1e38, copy)``."""
    if not isinstance(frb, Mapping):
        return False, None, None
    edges = np.asarray(frb.get("edges", []), dtype=np.float64)
    l_int = np.asarray(frb.get("log_int_target_1e38", []), dtype=np.float64)
    if (
        edges.ndim != 1
        or l_int.ndim != 1
        or edges.size < 2
        or l_int.size != edges.size - 1
        or np.any(~np.isfinite(edges))
        or np.any(np.diff(edges) <= 0.0)
        or np.any(~np.isfinite(l_int))
    ):
        return False, None, None
    # Fail closed unless flux_spec is evaluable and strictly positive over bin midpoints
    try:
        mids = np.sqrt(edges[:-1] * edges[1:])
        phi_mid = _eval_flux_spec_np(mids, frb)
    except Exception:
        return False, None, None
    if not (np.all(np.isfinite(phi_mid)) and np.all(phi_mid > 0.0)):
        return False, None, None
    rt_f = float(frb.get("rate_total_1e38", float(np.sum(np.exp(l_int)))))
    if not (math.isfinite(rt_f) and rt_f > 0.0):
        return False, None, None
    return True, rt_f, dict(frb)


def _validate_cal_sigma_bins(csb: Any) -> tuple[bool, np.ndarray | None, np.ndarray | None, np.ndarray | None, bool]:
    """Validate a ``cal_sigma_bins`` dict (from calibrated histogram-flux experiment H5 banks).

    Returns ``(ok, e_gev, log_sigma_1e38, weights, is_cc_only)``.
    """
    if not isinstance(csb, Mapping):
        return False, None, None, None, False
    e_arr = np.asarray(csb.get("e_gev", []), dtype=np.float64)
    lsig = np.asarray(csb.get("log_sigma_1e38", []), dtype=np.float64)
    if (
        e_arr.ndim != 1
        or lsig.ndim != 1
        or e_arr.size < 2
        or lsig.shape != e_arr.shape
        or np.any(~np.isfinite(e_arr))
        or np.any(e_arr <= 0.0)
        or np.any(~np.isfinite(lsig))
    ):
        return False, None, None, None, False
    w_raw = csb.get("weights", None)
    if w_raw is not None:
        w_arr = np.asarray(w_raw, dtype=np.float64)
        if w_arr.shape != e_arr.shape or np.any(~np.isfinite(w_arr)) or np.any(w_arr <= 0.0):
            w_arr = np.ones_like(e_arr)
    else:
        w_arr = np.ones_like(e_arr)
    w_arr = w_arr / max(float(np.sum(w_arr)), 1e-300)
    pc = str(csb.get("process_coverage", "inclusive")).strip().lower()
    is_cc = pc in ("cc_only", "cc")
    return True, e_arr, lsig, w_arr, is_cc


def resolve_world_rate_spec(world: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve normalized-vs-absolute cross-section supervision contract for one ``worlds.json`` entry.

    Hard normalized-data safety rules:
      - ``has_abs_rate = False`` on ``dial_world=True``, ``normalized_only=True``, ``held_out=True``,
        explicit ``has_abs_rate=False``, uncalibrated ``off``/``flux_tilt`` worlds lacking validated
        ``flux_rate_bins`` or ``cal_sigma_bins``, and legacy worlds lacking absolute targets.
      - ``has_abs_rate = True`` ONLY on:
        1. ``grid`` (``zp_smode=4``) / ``grid_cc`` (``zp_smode=5``) with valid positive cross-section targets,
        2. calibrated continuous banks carrying validated ``flux_rate_bins`` (``kind="flux_calibrated_bins"``),
        3. calibrated histogram-flux experiment banks carrying validated ``cal_sigma_bins``
           (``kind="cal_sigma_bins"`` for inclusive CC+NC, or ``kind="cal_sigma_cc_bins"`` for CC-only GiBUU), or
        4. legacy scalar-only ``stock`` / ``weighted`` carrying ``rate_total_1e38`` (``kind="integral"``).
    """
    st = world.get("s_term") or {}
    mode = str(st.get("mode", world.get("s_mode", "off")))
    out: dict[str, Any] = dict(
        mode=mode,
        has_abs_rate=False,
        kind=None,
        log_rate_total_1e38=None,
        e_grid_gev=None,
        delta_grid_gev=None,
        log_sigma_grid_1e38=None,
        flux_rate_bins=None,
        cal_sigma_bins=None,
    )
    is_cc_off = (mode == "off") and (str(world.get("selection", "incl")).lower() == "cc")
    if (
        bool(world.get("held_out", False))
        or bool(world.get("dial_world", False))
        or bool(world.get("normalized_only", False))
        or bool(st.get("normalized_only", False))
        or (mode not in ("stock", "weighted", "grid", "grid_cc", "flux_tilt") and not is_cc_off)
    ):
        return out

    explicit_flag = world.get("has_abs_rate", st.get("has_abs_rate", None))
    if explicit_flag is False:
        return out

    if mode == "flux_tilt" or is_cc_off:
        if mode == "flux_tilt":
            ok_frb, rt_f, frb_d = _validate_flux_rate_bins(st.get("flux_rate_bins") or world.get("flux_rate_bins"))
            if ok_frb and rt_f is not None and frb_d is not None:
                out.update(
                    has_abs_rate=True,
                    kind="flux_calibrated_bins",
                    log_rate_total_1e38=math.log(rt_f),
                    flux_rate_bins=frb_d,
                )
                return out
        csb_raw = st.get("cal_sigma_bins") or world.get("cal_sigma_bins")
        ok_csb, e_csb, lsig_csb, w_csb, is_cc_csb = _validate_cal_sigma_bins(csb_raw)
        if ok_csb and e_csb is not None and lsig_csb is not None and w_csb is not None:
            is_cc_eff = bool(is_cc_csb or is_cc_off)
            out.update(
                has_abs_rate=True,
                kind="cal_sigma_cc_bins" if is_cc_eff else "cal_sigma_bins",
                e_grid_gev=e_csb,
                delta_grid_gev=w_csb,
                log_sigma_grid_1e38=lsig_csb,
                cal_sigma_bins=dict(csb_raw),
            )
            return out
        return out

    if mode in ("grid", "grid_cc"):
        grid = st.get("grid") or {}
        has_explicit_target = (
            (explicit_flag is True)
            or ("log_sigma_grid_1e38" in grid)
            or (world.get("rate_total_1e38") is not None)
            or (st.get("rate_total_1e38") is not None)
        )
        if not has_explicit_target:
            return out
        e_arr = np.asarray(grid.get("E", []), dtype=np.float64)
        if e_arr.size == 0 or not np.all(np.isfinite(e_arr)):
            return out
        if grid.get("log_sigma_grid_1e38") is not None:
            lsig = np.asarray(grid["log_sigma_grid_1e38"], dtype=np.float64)
        elif grid.get("sigma") is not None:
            tgt_pdg = int(world.get("target", 0))
            if tgt_pdg not in TARGET_INFO:
                return out
            sig_nuc = np.asarray(grid["sigma"], dtype=np.float64)
            if sig_nuc.shape != e_arr.shape or np.any(~np.isfinite(sig_nuc)) or np.any(sig_nuc <= 0.0):
                return out
            lsig = np.log(sig_nuc * (float(TARGET_INFO[tgt_pdg].A) / 1.0e-38))
        else:
            return out
        if lsig.shape != e_arr.shape or not np.all(np.isfinite(lsig)):
            return out
        delta = np.asarray(grid.get("Delta", np.ones_like(e_arr)), dtype=np.float64)
        if delta.shape != e_arr.shape or np.any(delta <= 0.0) or not np.all(np.isfinite(delta)):
            delta = np.ones_like(e_arr)
        rt_est = float(np.sum(np.exp(lsig) * delta))
        out.update(
            has_abs_rate=True,
            kind=mode,
            log_rate_total_1e38=math.log(max(rt_est, 1e-300)),
            e_grid_gev=e_arr,
            delta_grid_gev=delta,
            log_sigma_grid_1e38=lsig,
        )
        return out

    # stock / weighted continuous-energy worlds: prefer unified multi-bin flux_rate_bins
    # (identical to calibrated flux_tilt banks across all energy slices); fall back to legacy
    # scalar integral only when worlds.json carries scalar rate_total_1e38 without flux_rate_bins.
    ok_frb, rt_f_bin, frb_d = _validate_flux_rate_bins(st.get("flux_rate_bins") or world.get("flux_rate_bins"))
    if ok_frb and rt_f_bin is not None and frb_d is not None:
        out.update(
            has_abs_rate=True,
            kind="flux_calibrated_bins",
            log_rate_total_1e38=math.log(rt_f_bin),
            flux_rate_bins=frb_d,
        )
        return out

    rt_raw = world.get("rate_total_1e38", st.get("rate_total_1e38", None))
    lrt_raw = world.get("log_rate_total_1e38", st.get("log_rate_total_1e38", None))
    if rt_raw is None and lrt_raw is None:
        return out
    if rt_raw is not None:
        rt_f = float(rt_raw)
        if (not math.isfinite(rt_f)) or rt_f <= 0.0:
            return out
        lrt_val = float(lrt_raw) if (lrt_raw is not None and math.isfinite(float(lrt_raw))) else math.log(rt_f)
    else:
        lrt_f = float(lrt_raw)
        if not math.isfinite(lrt_f):
            return out
        lrt_val = lrt_f

    out.update(
        has_abs_rate=True,
        kind="integral",
        log_rate_total_1e38=lrt_val,
    )
    return out


def _huber_mse(residual: torch.Tensor, delta: float) -> torch.Tensor:
    r = residual.double()
    if delta <= 0.0:
        return r * r
    abs_r = r.abs()
    d = float(delta)
    return torch.where(abs_r <= d, r * r, d * (2.0 * abs_r - d))


def _world_gen_rate_key(world: Mapping[str, Any]) -> tuple[str, str, str, str] | None:
    """Return canonical generator-family key for sibling rate-supervision grouping, or None if unnamed."""
    ch = str(world.get("channel") or "").strip()
    nm = str(world.get("name") or "").strip()
    rl = str(world.get("release") or "").strip()
    tn = str(world.get("tune") or "").strip()
    if not (ch and nm and tn):
        return None
    return (ch, nm, rl, tn)


class ChannelRateManager:
    """Supervises ``C.rate_head`` strictly on ``has_abs_rate=True`` non-mixed worlds/rows with zero leak from normalized data."""

    def __init__(
        self,
        registry: Mapping[str, Any],
        device: str | torch.device = "cpu",
        *,
        huber_delta: float = 1.0,
        smooth_weight: float = 1e-3,
        integral_shape_l2: float = 1.0,
        world_balance: str = "row",
        n_quad: int = 64,
        e_lo: float | None = None,
        e_hi: float | None = None,
    ):
        if str(world_balance) not in ("row", "equal"):
            raise ValueError(f"Unsupported world_balance={world_balance!r}; expected 'row' or 'equal'")
        self.dev = torch.device(device)
        self.huber_delta = float(huber_delta)
        self.smooth_weight = float(smooth_weight)
        self.integral_shape_l2 = float(integral_shape_l2)
        self.world_balance = str(world_balance)
        reg_e_lo, reg_e_hi = resolve_energy_support(registry)
        allow_hi = reg_e_hi > MAX_ALLOWED_E_HI + 1e-12
        self.e_lo, self.e_hi = resolve_energy_support(
            None,
            default_e_lo=reg_e_lo if e_lo is None else float(e_lo),
            default_e_hi=reg_e_hi if e_hi is None else float(e_hi),
            allow_high_e_beyond_9_gev=allow_hi,
        )

        gx, gw = np.polynomial.legendre.leggauss(int(n_quad))
        e_q = 0.5 * (self.e_hi - self.e_lo) * gx + 0.5 * (self.e_hi + self.e_lo)
        w_q = 0.5 * (self.e_hi - self.e_lo) * gw
        self.e_quad = torch.as_tensor(e_q, dtype=torch.float64, device=self.dev)
        self.log_w_quad = torch.as_tensor(np.log(w_q), dtype=torch.float64, device=self.dev)
        self._quad_cache: dict[tuple[float, float], tuple[torch.Tensor, torch.Tensor]] = {
            (round(self.e_lo, 9), round(self.e_hi, 9)): (self.e_quad, self.log_w_quad)
        }
        self._b_perp_cache: dict[tuple[Any, ...], torch.Tensor] = {}
        self._all_worlds_plan_cache: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()

        worlds = list(registry.get("worlds", []))
        self.n_worlds = len(worlds)
        self.specs: dict[int, dict[str, Any]] = {}
        self.worlds_by_channel: dict[str, list[int]] = {}
        self.cc_worlds_by_channel: dict[str, list[int]] = {}
        has_abs = []
        is_grid_cc = []
        is_cal_flux = []
        is_cal_sigma_cc = []
        gx_bin, gw_bin = np.polynomial.legendre.leggauss(4)
        self._flux_bin_cache: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor, int]] = {}

        # Identify generator families (channel, name, release, tune) with multi-interval or multi-bin
        # rate supervision so their scalar-integral siblings do not impose artificial theta->0 bias!
        gen_rate_counts: dict[tuple[str, str, str, str], int] = {}
        gen_has_shape_rate: set[tuple[str, str, str, str]] = set()
        resolved_specs = [resolve_world_rate_spec(w) for w in worlds]
        for w, sp in zip(worlds, resolved_specs):
            if not sp["has_abs_rate"]:
                continue
            gkey = _world_gen_rate_key(w)
            if gkey is None:
                continue
            gen_rate_counts[gkey] = gen_rate_counts.get(gkey, 0) + 1
            if sp["kind"] in ("grid", "grid_cc", "flux_calibrated_bins", "cal_sigma_bins", "cal_sigma_cc_bins"):
                gen_has_shape_rate.add(gkey)

        for wi, (w, sp) in enumerate(zip(worlds, resolved_specs)):
            has_abs.append(bool(sp["has_abs_rate"]))
            is_cc_k = sp["kind"] in ("grid_cc", "cal_sigma_cc_bins")
            is_grid_cc.append(is_cc_k)
            is_cal_flux.append(sp["kind"] in ("flux_calibrated_bins", "cal_sigma_bins"))
            is_cal_sigma_cc.append(sp["kind"] == "cal_sigma_cc_bins")
            if sp["has_abs_rate"]:
                ch_w = str(w.get("channel", ""))
                entry: dict[str, Any] = dict(kind=sp["kind"], mode=sp["mode"], channel=ch_w, is_cc=is_cc_k)
                if sp["kind"] in ("grid", "grid_cc", "cal_sigma_bins", "cal_sigma_cc_bins"):
                    e_g = torch.as_tensor(sp["e_grid_gev"], dtype=torch.float64, device=self.dev)
                    del_g = torch.as_tensor(sp["delta_grid_gev"], dtype=torch.float64, device=self.dev)
                    lsig_g = torch.as_tensor(sp["log_sigma_grid_1e38"], dtype=torch.float64, device=self.dev)
                    entry["e_grid"] = e_g
                    entry["grid_key"] = ("grid", tuple(round(float(x), 9) for x in sp["e_grid_gev"].tolist()))
                    entry["weights"] = del_g / del_g.sum().clamp_min(1e-300)
                    entry["log_sigma_grid"] = lsig_g
                elif sp["kind"] == "flux_calibrated_bins":
                    frb = sp["flux_rate_bins"]
                    edges = np.asarray(frb["edges"], dtype=np.float64)
                    l_int_b = np.asarray(frb["log_int_target_1e38"], dtype=np.float64)
                    n_bins = int(len(l_int_b))
                    f_key = (
                        "flux_bins",
                        tuple(round(float(x), 9) for x in edges.tolist()),
                        str(frb.get("flux_kind", "")),
                        round(float(frb.get("flux_power", 0.0)), 9),
                        round(float(frb.get("flux_reference_gev", 1.0)), 9),
                        round(float(frb.get("flux_value", 1.0)), 9),
                    )
                    if f_key not in self._flux_bin_cache:
                        a_b = edges[:-1, None]
                        b_b = edges[1:, None]
                        e_bq = 0.5 * (b_b - a_b) * gx_bin[None, :] + 0.5 * (b_b + a_b)  # [B, 4]
                        w_bq = 0.5 * (b_b - a_b) * gw_bin[None, :]  # [B, 4]
                        phi_bq = _eval_flux_spec_np(e_bq, frb)
                        lw_phi_bq = np.log(np.maximum(w_bq * phi_bq, 1e-300))  # [B, 4]
                        self._flux_bin_cache[f_key] = (
                            torch.as_tensor(e_bq.reshape(-1), dtype=torch.float64, device=self.dev),
                            torch.as_tensor(lw_phi_bq, dtype=torch.float64, device=self.dev),
                            n_bins,
                        )
                    entry["f_key"] = f_key
                    entry["log_int_bins"] = torch.as_tensor(l_int_b, dtype=torch.float64, device=self.dev)
                    entry["log_rate_total"] = torch.tensor(
                        float(sp["log_rate_total_1e38"]), dtype=torch.float64, device=self.dev
                    )
                else:
                    e_lo_w, e_hi_w = resolve_world_energy_support(
                        w,
                        default_e_lo=self.e_lo,
                        default_e_hi=self.e_hi,
                        allow_high_e_beyond_9_gev=allow_hi,
                    )
                    q_key = (round(e_lo_w, 9), round(e_hi_w, 9))
                    if q_key not in self._quad_cache:
                        e_qw = 0.5 * (e_hi_w - e_lo_w) * gx + 0.5 * (e_hi_w + e_lo_w)
                        w_qw = 0.5 * (e_hi_w - e_lo_w) * gw
                        self._quad_cache[q_key] = (
                            torch.as_tensor(e_qw, dtype=torch.float64, device=self.dev),
                            torch.as_tensor(np.log(w_qw), dtype=torch.float64, device=self.dev),
                        )
                    e_qw_t, lw_qw_t = self._quad_cache[q_key]
                    gkey = _world_gen_rate_key(w)
                    overdet = (gkey is not None) and (
                        (gkey in gen_has_shape_rate) or (gen_rate_counts.get(gkey, 0) > 1)
                    )
                    entry["e_lo_w"] = e_lo_w
                    entry["e_hi_w"] = e_hi_w
                    entry["q_key"] = q_key
                    entry["e_quad"] = e_qw_t
                    entry["log_w_quad"] = lw_qw_t
                    entry["use_shape_l2"] = not overdet
                    entry["log_rate_total"] = torch.tensor(
                        float(sp["log_rate_total_1e38"]), dtype=torch.float64, device=self.dev
                    )
                self.specs[wi] = entry
                if ch_w:
                    self.worlds_by_channel.setdefault(ch_w, []).append(wi)
                    if is_cc_k:
                        self.cc_worlds_by_channel.setdefault(ch_w, []).append(wi)

        self.has_abs_rate_tbl = torch.tensor(has_abs, dtype=torch.bool, device=self.dev)
        self.is_grid_cc_tbl = torch.tensor(is_grid_cc, dtype=torch.bool, device=self.dev)
        self.is_calibrated_flux_tbl = torch.tensor(is_cal_flux, dtype=torch.bool, device=self.dev)
        self.is_cal_sigma_cc_tbl = torch.tensor(is_cal_sigma_cc, dtype=torch.bool, device=self.dev)
        self._has_any_grid_cc = any(is_grid_cc)

    def _get_cached_b_perp(self, rate_head: RateHeadM2, grid_key: Any, e_1d: torch.Tensor) -> torch.Tensor:
        """Cache static ``B_perp(log E)`` spline basis ``[1, Q, K-1]`` per energy grid and spline contract."""
        cache_key = (
            grid_key,
            int(rate_head.rate_knots),
            round(float(rate_head.log_e_lo), 12),
            round(float(rate_head.log_e_span), 12),
            str(e_1d.device),
        )
        hit = self._b_perp_cache.get(cache_key)
        if hit is None:
            with torch.no_grad():
                hit = rate_head.eval_b_perp(e_1d[None, :]).detach()
            self._b_perp_cache[cache_key] = hit
        return hit

    def loss_and_stats(
        self,
        c_model: nn.Module,
        channel: str,
        rows: Mapping[str, Any],
        *,
        mix_mask: torch.Tensor | None = None,
        ok_c: torch.Tensor | None = None,
        lpc_map: Mapping[int, torch.Tensor | None] | None = None,
        step: int = 1,
        pcc_warmup: int = 0,
        global_batch: int | float | None = None,
        want_stats: bool = True,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Compute per-microbatch ``C_rate`` objective and unweighted stats.

        Guarantees exact ``0.0`` loss and **zero autograd graph connection** into ``c_model.rate_head``,
        ``c_model``, or ``ZMap`` whenever all rows in ``rows`` have ``has_abs_rate == False``.
        """
        rate_head: RateHeadM2 | None = getattr(c_model, "rate_head", None)
        dev = self.dev
        if rate_head is None or self.n_worlds == 0 or not self.specs or "zp_world" not in rows:
            return torch.zeros((), dtype=torch.float64, device=dev), dict(loss_sum=0.0, n_rows=0, mean_loss=float("nan"))

        zw = rows["zp_world"].to(device=dev, dtype=torch.long)
        b_size = int(zw.numel())
        if b_size == 0:
            return torch.zeros((), dtype=torch.float64, device=dev), dict(loss_sum=0.0, n_rows=0, mean_loss=float("nan"))

        valid_w = (zw >= 0) & (zw < self.n_worlds)
        zw_safe = zw.clamp(0, max(self.n_worlds - 1, 0))
        elig = valid_w & self.has_abs_rate_tbl[zw_safe]
        if mix_mask is not None:
            elig = elig & ~mix_mask.to(device=dev, dtype=torch.bool)
        if ok_c is not None:
            elig = elig & ok_c.to(device=dev, dtype=torch.bool)
        if "zp_smode" in rows and rows["zp_smode"] is not None:
            smode = rows["zp_smode"].to(device=dev, dtype=torch.long)
            elig = elig & ((smode != 0) | self.is_cal_sigma_cc_tbl[zw_safe]) & (
                (smode != 3) | self.is_calibrated_flux_tbl[zw_safe]
            )
        if "zp_dial" in rows and rows["zp_dial"] is not None:
            dial0 = ~(rows["zp_dial"].to(device=dev).reshape(b_size, -1) != 0).any(dim=1)
            elig = elig & dial0

        # Gate CC-only worlds (grid_cc / cal_sigma_cc_bins) on step > pcc_warmup and certified lpc_map[wi]
        if self._has_any_grid_cc:
            if int(step) <= int(pcc_warmup) or lpc_map is None:
                elig = elig & ~self.is_grid_cc_tbl[zw_safe]
            else:
                for wi, sp in self.specs.items():
                    if sp.get("is_cc", False) and lpc_map.get(wi) is None:
                        elig = elig & (zw != wi)

        w_row = (
            rows["zp_w"].to(device=dev, dtype=torch.float64)
            if ("zp_w" in rows and rows["zp_w"] is not None)
            else torch.ones(b_size, dtype=torch.float64, device=dev)
        )
        counts_t = torch.zeros(self.n_worlds, dtype=torch.long, device=dev)
        counts_t.scatter_add_(0, zw_safe, elig.long())
        w_sums_t = torch.zeros(self.n_worlds, dtype=torch.float64, device=dev)
        w_sums_t.scatter_add_(0, zw_safe, torch.where(elig, w_row, torch.zeros_like(w_row)))

        # Single device->host sync gives active worlds and exact per-world counts.
        counts_list = counts_t.tolist()
        u_list = [wi for wi, n_w in enumerate(counts_list) if n_w > 0 and wi in self.specs]
        if not u_list:
            return torch.zeros((), dtype=torch.float64, device=dev), dict(loss_sum=0.0, n_rows=0, mean_loss=float("nan"))

        loss_total, raw_loss_sum, n_elig_total = self._eval_world_subset(
            c_model,
            channel,
            u_list,
            lpc_map=lpc_map,
            counts_list=counts_list,
            w_sums_t=w_sums_t,
            denom=float(global_batch) if (global_batch is not None and float(global_batch) > 0.0) else float(b_size),
            equal_world_weights=(self.world_balance == "equal"),
            want_stats=want_stats,
        )
        if not want_stats:
            return loss_total, dict(loss_sum=0.0, n_rows=n_elig_total, mean_loss=float("nan"))
        mean_loss = raw_loss_sum / max(n_elig_total, 1)
        return loss_total, dict(loss_sum=raw_loss_sum, n_rows=n_elig_total, mean_loss=mean_loss)

    def _eval_world_subset(
        self,
        c_model: nn.Module,
        channel: str,
        u_list: list[int],
        *,
        lpc_map: Mapping[int, torch.Tensor | None] | None = None,
        counts_list: list[int] | None = None,
        w_sums_t: torch.Tensor | None = None,
        denom: float = 1.0,
        equal_world_weights: bool = False,
        want_stats: bool = True,
    ) -> tuple[torch.Tensor, float, int]:
        """Batched loss evaluation for a list of calibrated world indices on ``channel``."""
        rate_head: RateHeadM2 = c_model.rate_head
        dev = self.dev
        u_tensor = torch.tensor(u_list, dtype=torch.long, device=dev)
        h1_all = c_model.prefix_h1(channel, u_tensor)
        delta_all, theta_all = rate_head(h1_all)
        smooth_all = self.smooth_weight * rate_head.smoothness_penalty(theta_all)

        grid_groups: dict[Any, list[tuple[int, int]]] = {}
        flux_bin_groups: dict[Any, list[tuple[int, int]]] = {}
        int_groups: dict[tuple[float, float], list[tuple[int, int]]] = {}
        for idx_u, wi in enumerate(u_list):
            sp = self.specs[wi]
            if sp["kind"] in ("grid", "grid_cc", "cal_sigma_bins", "cal_sigma_cc_bins"):
                grid_groups.setdefault(sp["grid_key"], []).append((idx_u, wi))
            elif sp["kind"] == "flux_calibrated_bins":
                flux_bin_groups.setdefault(sp["f_key"], []).append((idx_u, wi))
            else:
                int_groups.setdefault(sp["q_key"], []).append((idx_u, wi))

        n_u = float(max(len(u_list), 1))
        loss_terms: list[torch.Tensor] = []
        raw_stat_terms: list[torch.Tensor] = []
        n_elig_total = 0

        def _acc(wi_l: list[int], ell_grp: torch.Tensor) -> None:
            nonlocal n_elig_total
            if equal_world_weights or w_sums_t is None:
                loss_terms.append(ell_grp.sum() / n_u)
            else:
                wi_t = torch.tensor(wi_l, dtype=torch.long, device=dev)
                loss_terms.append((w_sums_t[wi_t] * ell_grp).sum() / denom)
            if counts_list is not None:
                n_grp = [int(counts_list[wi]) for wi in wi_l]
            else:
                n_grp = [1 for _ in wi_l]
            n_elig_total += sum(n_grp)
            if want_stats:
                n_grp_t = torch.tensor(n_grp, dtype=torch.float64, device=dev)
                raw_stat_terms.append((ell_grp.detach() * n_grp_t).sum())

        for g_key, members in grid_groups.items():
            idx_l = [m[0] for m in members]
            wi_l = [m[1] for m in members]
            sp0 = self.specs[wi_l[0]]
            e_g = sp0["e_grid"]
            b_perp_g = self._get_cached_b_perp(rate_head, g_key, e_g)
            idx_t = torch.tensor(idx_l, dtype=torch.long, device=dev)
            log_sig_pred, _ = c_model._log_sigma_from_h1(
                channel,
                h1_all[idx_t],
                e_g[None, :],
                detach_s_head=False,
                b_perp=b_perp_g,
                precomputed_head=(delta_all[idx_t], theta_all[idx_t]),
            )
            if any(self.specs[wi].get("is_cc", False) for wi in wi_l):
                lpc_rows = [
                    lpc_map[wi].to(device=dev, dtype=torch.float64)  # type: ignore[index]
                    if self.specs[wi].get("is_cc", False)
                    else torch.zeros_like(e_g)
                    for wi in wi_l
                ]
                log_sig_pred = log_sig_pred + torch.stack(lpc_rows, dim=0)
            log_sig_tgt = torch.stack([self.specs[wi]["log_sigma_grid"] for wi in wi_l], dim=0)
            w_grid = torch.stack([self.specs[wi]["weights"] for wi in wi_l], dim=0)
            res = log_sig_pred - log_sig_tgt
            ell_grp = (w_grid * _huber_mse(res, self.huber_delta)).sum(dim=-1) + smooth_all[idx_t]
            _acc(wi_l, ell_grp)

        for f_key, members in flux_bin_groups.items():
            idx_l = [m[0] for m in members]
            wi_l = [m[1] for m in members]
            e_flat, lw_phi_bq, n_bins = self._flux_bin_cache[f_key]
            b_perp_f = self._get_cached_b_perp(rate_head, f_key, e_flat)
            idx_t = torch.tensor(idx_l, dtype=torch.long, device=dev)
            log_sig_f, _ = c_model._log_sigma_from_h1(
                channel,
                h1_all[idx_t],
                e_flat[None, :],
                detach_s_head=True,
                b_perp=b_perp_f,
                precomputed_head=(delta_all[idx_t], theta_all[idx_t]),
            )
            log_sig_bq = log_sig_f.view(len(wi_l), n_bins, 4)
            log_int_pred_b = torch.logsumexp(log_sig_bq + lw_phi_bq[None, :, :], dim=-1)
            log_int_tgt_b = torch.stack([self.specs[wi]["log_int_bins"] for wi in wi_l], dim=0)
            log_tot_pred = torch.logsumexp(log_int_pred_b, dim=-1)
            log_tot_tgt = torch.stack([self.specs[wi]["log_rate_total"] for wi in wi_l], dim=0)
            ell_bins = _huber_mse(log_int_pred_b - log_int_tgt_b, self.huber_delta).mean(dim=-1)
            ell_tot = 0.5 * _huber_mse(log_tot_pred - log_tot_tgt, self.huber_delta)
            ell_grp = ell_bins + ell_tot + smooth_all[idx_t]
            _acc(wi_l, ell_grp)

        for q_key, members in int_groups.items():
            idx_l = [m[0] for m in members]
            wi_l = [m[1] for m in members]
            e_q_w, lw_q_w = self._quad_cache[q_key]
            b_perp_q = self._get_cached_b_perp(rate_head, ("quad", q_key), e_q_w)
            idx_t = torch.tensor(idx_l, dtype=torch.long, device=dev)
            theta_grp = theta_all[idx_t]
            log_sig_q, _ = c_model._log_sigma_from_h1(
                channel,
                h1_all[idx_t],
                e_q_w[None, :],
                detach_s_head=True,
                b_perp=b_perp_q,
                precomputed_head=(delta_all[idx_t], theta_grp),
            )
            log_int_pred = torch.logsumexp(log_sig_q + lw_q_w[None, :], dim=-1)
            log_rt_tgt = torch.stack([self.specs[wi]["log_rate_total"] for wi in wi_l], dim=0)
            res = log_int_pred - log_rt_tgt
            if rate_head.n_shape > 0:
                l2_mask = torch.tensor(
                    [1.0 if self.specs[wi].get("use_shape_l2", True) else 0.0 for wi in wi_l],
                    dtype=torch.float64,
                    device=dev,
                )
                shape_l2 = self.integral_shape_l2 * l2_mask * theta_grp.pow(2).sum(dim=-1)
            else:
                shape_l2 = 0.0
            ell_grp = _huber_mse(res, self.huber_delta) + smooth_all[idx_t] + shape_l2
            _acc(wi_l, ell_grp)

        loss_total = torch.stack(loss_terms).sum()
        raw_loss_sum = float(torch.stack(raw_stat_terms).sum().item()) if want_stats and raw_stat_terms else 0.0
        return loss_total, raw_loss_sum, n_elig_total

    def _get_or_build_all_worlds_plan(
        self,
        c_model: nn.Module,
        rate_head: RateHeadM2,
        local_pairs: list[tuple[str, int]],
        *,
        use_native_fast: bool,
    ) -> dict[str, Any]:
        """Cache pre-packed device tensors for a rank's deterministic ``all_worlds_loss`` shard."""
        dev = self.dev
        rate_mode = str(getattr(rate_head, "rate_mode", "s_head_residual"))
        use_s_head = rate_mode != "direct_log_sigma_over_e"
        n_cls = int(c_model.cls.num_embeddings) if (use_native_fast and hasattr(c_model, "cls")) else 0
        plan_key = (
            tuple(local_pairs),
            bool(use_native_fast),
            rate_mode,
            int(rate_head.rate_knots),
            round(float(rate_head.log_e_lo), 12),
            round(float(rate_head.log_e_span), 12),
            round(float(getattr(c_model, "e_lo", 0.0)), 9) if (use_native_fast and use_s_head) else 0.0,
            round(float(getattr(c_model, "e_hi", 0.0)), 9) if (use_native_fast and use_s_head) else 0.0,
            n_cls,
            str(dev),
        )
        hit = self._all_worlds_plan_cache.get(plan_key)
        if hit is not None:
            self._all_worlds_plan_cache.move_to_end(plan_key)
            return hit

        n_local = len(local_pairs)
        u_tensor = torch.tensor([wi for _, wi in local_pairs], dtype=torch.long, device=dev)
        plan: dict[str, Any] = dict(
            use_native_fast=bool(use_native_fast),
            use_s_head=bool(use_s_head),
            n_local=n_local,
            u_tensor=u_tensor,
        )

        if use_native_fast:
            plan["cls_i"] = (
                torch.stack([c_model.reactions[ch].initial_classes for ch, _ in local_pairs], dim=0)
                .to(device=dev, dtype=torch.long)
                .contiguous()
            )
            grid_items: list[tuple[int, str, int]] = []
            flux_items: list[tuple[int, str, int]] = []
            int_items_by_q: dict[int, list[tuple[int, str, int]]] = {}
            for pos, (ch, wi) in enumerate(local_pairs):
                sp = self.specs[wi]
                kind = sp["kind"]
                if kind in ("grid", "grid_cc", "cal_sigma_bins", "cal_sigma_cc_bins"):
                    grid_items.append((pos, ch, wi))
                elif kind == "flux_calibrated_bins":
                    flux_items.append((pos, ch, wi))
                else:
                    q_len = int(sp["e_quad"].numel())
                    int_items_by_q.setdefault(q_len, []).append((pos, ch, wi))

            if grid_items:
                g_idx, g_log_e, g_bp, g_tgt, g_w, g_p2w = [], [], [], [], [], []
                g_ys, g_cj = [], []
                g_cc_entries: list[tuple[int, bool, torch.Tensor | None]] = []
                g_has_cc = False
                for g_pos, (pos, ch, wi) in enumerate(grid_items):
                    sp = self.specs[wi]
                    e_g = sp["e_grid"].to(device=dev, dtype=torch.float64)
                    q_len = int(e_g.numel())
                    g_idx.append(pos)
                    g_log_e.append(torch.log(e_g.clamp_min(1e-12)))
                    g_bp.append(self._get_cached_b_perp(rate_head, sp["grid_key"], e_g)[0])
                    g_tgt.append(sp["log_sigma_grid"].to(device=dev, dtype=torch.float64))
                    g_w.append(sp["weights"].to(device=dev, dtype=torch.float64))
                    g_p2w.append(torch.full((q_len,), g_pos, dtype=torch.long, device=dev))
                    is_cc = bool(sp.get("is_cc", False))
                    if is_cc:
                        g_has_cc = True
                    g_cc_entries.append((wi, is_cc, None if is_cc else torch.zeros(q_len, dtype=torch.float64, device=dev)))
                    if use_s_head:
                        ys_j, cj_j = c_model._precompute_s_head_geom(ch, e_g)
                        g_ys.append(ys_j)
                        g_cj.append(cj_j)
                plan["grid"] = dict(
                    idx_t=torch.tensor(g_idx, dtype=torch.long, device=dev),
                    pt_to_w=torch.cat(g_p2w, dim=0),
                    log_e=torch.cat(g_log_e, dim=0),
                    b_perp=torch.cat(g_bp, dim=0).contiguous(),
                    tgt=torch.cat(g_tgt, dim=0),
                    w=torch.cat(g_w, dim=0),
                    has_cc=g_has_cc,
                    cc_entries=g_cc_entries,
                    y_s=torch.cat(g_ys, dim=0) if use_s_head else None,
                    const_jac=torch.cat(g_cj, dim=0) if use_s_head else None,
                )
            else:
                plan["grid"] = None

            if flux_items:
                f_idx, f_log_e, f_bp, f_lw, f_int_tgt, f_tot_tgt = [], [], [], [], [], []
                f_b2w, f_bin_inv = [], []
                f_ys, f_cj = [], []
                for f_pos, (pos, ch, wi) in enumerate(flux_items):
                    sp = self.specs[wi]
                    e_flat, lw_phi_bq, n_bins = self._flux_bin_cache[sp["f_key"]]
                    e_flat_d = e_flat.to(device=dev, dtype=torch.float64)
                    f_idx.append(pos)
                    f_log_e.append(torch.log(e_flat_d.clamp_min(1e-12)).view(n_bins, 4))
                    bp_f = self._get_cached_b_perp(rate_head, sp["f_key"], e_flat_d)[0]
                    f_bp.append(bp_f.view(n_bins, 4, int(rate_head.n_shape)))
                    f_lw.append(lw_phi_bq.to(device=dev, dtype=torch.float64))
                    f_int_tgt.append(sp["log_int_bins"].to(device=dev, dtype=torch.float64))
                    f_tot_tgt.append(sp["log_rate_total"].to(device=dev, dtype=torch.float64))
                    f_b2w.append(torch.full((n_bins,), f_pos, dtype=torch.long, device=dev))
                    f_bin_inv.append(torch.full((n_bins,), 1.0 / float(n_bins), dtype=torch.float64, device=dev))
                    if use_s_head:
                        ys_j, cj_j = c_model._precompute_s_head_geom(ch, e_flat_d)
                        f_ys.append(ys_j)
                        f_cj.append(cj_j)
                bin_to_w = torch.cat(f_b2w, dim=0)
                plan["flux"] = dict(
                    m_f=len(flux_items),
                    n_bins_tot=int(bin_to_w.numel()),
                    idx_t=torch.tensor(f_idx, dtype=torch.long, device=dev),
                    bin_to_w=bin_to_w,
                    bin_inv_n=torch.cat(f_bin_inv, dim=0),
                    log_e_bq=torch.cat(f_log_e, dim=0).contiguous(),
                    b_perp_bq=torch.cat(f_bp, dim=0).contiguous(),
                    lw_phi_bq=torch.cat(f_lw, dim=0).contiguous(),
                    int_tgt=torch.cat(f_int_tgt, dim=0),
                    tot_tgt=torch.stack(f_tot_tgt, dim=0),
                    y_s=torch.cat(f_ys, dim=0) if use_s_head else None,
                    const_jac=torch.cat(f_cj, dim=0) if use_s_head else None,
                    pt_to_w=bin_to_w.repeat_interleave(4) if use_s_head else None,
                )
            else:
                plan["flux"] = None

            int_plans: list[dict[str, Any]] = []
            for q_len, items in int_items_by_q.items():
                i_idx, i_log_e, i_bp, i_lw, i_tgt, i_l2 = [], [], [], [], [], []
                i_ys, i_cj = [], []
                for pos, ch, wi in items:
                    sp = self.specs[wi]
                    e_qw, lw_qw = self._quad_cache[sp["q_key"]]
                    e_qw_d = e_qw.to(device=dev, dtype=torch.float64)
                    i_idx.append(pos)
                    i_log_e.append(torch.log(e_qw_d.clamp_min(1e-12)))
                    i_bp.append(self._get_cached_b_perp(rate_head, ("quad", sp["q_key"]), e_qw_d)[0])
                    i_lw.append(lw_qw.to(device=dev, dtype=torch.float64))
                    i_tgt.append(sp["log_rate_total"].to(device=dev, dtype=torch.float64))
                    i_l2.append(1.0 if sp.get("use_shape_l2", True) else 0.0)
                    if use_s_head:
                        ys_j, cj_j = c_model._precompute_s_head_geom(ch, e_qw_d)
                        i_ys.append(ys_j)
                        i_cj.append(cj_j)
                int_plans.append(
                    dict(
                        idx_t=torch.tensor(i_idx, dtype=torch.long, device=dev),
                        log_e_q=torch.stack(i_log_e, dim=0).contiguous(),
                        b_perp_q=torch.stack(i_bp, dim=0).contiguous(),
                        lw_q=torch.stack(i_lw, dim=0).contiguous(),
                        tot_tgt=torch.stack(i_tgt, dim=0),
                        l2_mask=torch.tensor(i_l2, dtype=torch.float64, device=dev),
                        y_s_q=torch.stack(i_ys, dim=0).contiguous() if use_s_head else None,
                        const_jac_q=torch.stack(i_cj, dim=0).contiguous() if use_s_head else None,
                    )
                )
            plan["integral"] = int_plans
        else:
            # Fallback plan for custom/mock c_model stubs: group prefix_h1 by channel and batch rate_head once!
            ch_order: list[str] = []
            ch_to_wis: dict[str, list[int]] = {}
            for ch, wi in local_pairs:
                if ch not in ch_to_wis:
                    ch_order.append(ch)
                    ch_to_wis[ch] = []
                ch_to_wis[ch].append(wi)

            ch_entries: list[tuple[str, torch.Tensor]] = []
            flat_pairs: list[tuple[str, int]] = []
            for ch in ch_order:
                wis = ch_to_wis[ch]
                ch_entries.append((ch, torch.tensor(wis, dtype=torch.long, device=dev)))
                for wi in wis:
                    flat_pairs.append((ch, wi))
            plan["ch_entries"] = ch_entries

            grid_groups: dict[tuple[str, Any], list[tuple[int, int]]] = {}
            flux_groups: dict[tuple[str, Any], list[tuple[int, int]]] = {}
            int_groups: dict[tuple[str, tuple[float, float]], list[tuple[int, int]]] = {}
            for pos, (ch, wi) in enumerate(flat_pairs):
                sp = self.specs[wi]
                if sp["kind"] in ("grid", "grid_cc", "cal_sigma_bins", "cal_sigma_cc_bins"):
                    grid_groups.setdefault((ch, sp["grid_key"]), []).append((pos, wi))
                elif sp["kind"] == "flux_calibrated_bins":
                    flux_groups.setdefault((ch, sp["f_key"]), []).append((pos, wi))
                else:
                    int_groups.setdefault((ch, sp["q_key"]), []).append((pos, wi))

            fb_grid = []
            for (ch, g_key), members in grid_groups.items():
                idx_l = [m[0] for m in members]
                wi_l = [m[1] for m in members]
                e_g = self.specs[wi_l[0]]["e_grid"].to(device=dev, dtype=torch.float64)
                fb_grid.append(
                    dict(
                        ch=ch,
                        idx_t=torch.tensor(idx_l, dtype=torch.long, device=dev),
                        wi_l=wi_l,
                        e_g=e_g,
                        b_perp=self._get_cached_b_perp(rate_head, g_key, e_g),
                        has_cc=any(self.specs[wi].get("is_cc", False) for wi in wi_l),
                        tgt=torch.stack([self.specs[wi]["log_sigma_grid"].to(device=dev, dtype=torch.float64) for wi in wi_l], dim=0),
                        w=torch.stack([self.specs[wi]["weights"].to(device=dev, dtype=torch.float64) for wi in wi_l], dim=0),
                    )
                )
            fb_flux = []
            for (ch, f_key), members in flux_groups.items():
                idx_l = [m[0] for m in members]
                wi_l = [m[1] for m in members]
                e_flat, lw_phi_bq, n_bins = self._flux_bin_cache[f_key]
                e_flat_d = e_flat.to(device=dev, dtype=torch.float64)
                fb_flux.append(
                    dict(
                        ch=ch,
                        idx_t=torch.tensor(idx_l, dtype=torch.long, device=dev),
                        m_f=len(wi_l),
                        n_bins=n_bins,
                        e_flat=e_flat_d,
                        lw_phi_bq=lw_phi_bq.to(device=dev, dtype=torch.float64),
                        b_perp=self._get_cached_b_perp(rate_head, f_key, e_flat_d),
                        int_tgt=torch.stack([self.specs[wi]["log_int_bins"].to(device=dev, dtype=torch.float64) for wi in wi_l], dim=0),
                        tot_tgt=torch.stack([self.specs[wi]["log_rate_total"].to(device=dev, dtype=torch.float64) for wi in wi_l], dim=0),
                    )
                )
            fb_int = []
            for (ch, q_key), members in int_groups.items():
                idx_l = [m[0] for m in members]
                wi_l = [m[1] for m in members]
                e_q_w, lw_q_w = self._quad_cache[q_key]
                e_q_d = e_q_w.to(device=dev, dtype=torch.float64)
                fb_int.append(
                    dict(
                        ch=ch,
                        idx_t=torch.tensor(idx_l, dtype=torch.long, device=dev),
                        e_q=e_q_d,
                        lw_q=lw_q_w.to(device=dev, dtype=torch.float64),
                        b_perp=self._get_cached_b_perp(rate_head, ("quad", q_key), e_q_d),
                        tot_tgt=torch.stack([self.specs[wi]["log_rate_total"].to(device=dev, dtype=torch.float64) for wi in wi_l], dim=0),
                        l2_mask=torch.tensor(
                            [1.0 if self.specs[wi].get("use_shape_l2", True) else 0.0 for wi in wi_l],
                            dtype=torch.float64,
                            device=dev,
                        ),
                    )
                )
            plan["fb_grid"] = fb_grid
            plan["fb_flux"] = fb_flux
            plan["fb_int"] = fb_int

        self._all_worlds_plan_cache[plan_key] = plan
        while len(self._all_worlds_plan_cache) > 16:
            self._all_worlds_plan_cache.popitem(last=False)
        return plan

    def _eval_all_worlds_shard(
        self,
        c_model: nn.Module,
        local_pairs: list[tuple[str, int]],
        *,
        lpc_map: Mapping[int, torch.Tensor | None] | None = None,
    ) -> torch.Tensor:
        """Evaluate sum of per-world ``C_rate`` losses over ``local_pairs`` in one fused batched pass."""
        rate_head: RateHeadM2 = c_model.rate_head
        dev = self.dev
        use_native_fast = bool(getattr(c_model, "_m2_native_rate_ops", False)) and isinstance(rate_head, RateHeadM2)
        plan = self._get_or_build_all_worlds_plan(c_model, rate_head, local_pairs, use_native_fast=use_native_fast)

        if plan["use_native_fast"]:
            h1_all = c_model.prefix_h1_multi(plan["cls_i"], plan["u_tensor"])
            delta_all, theta_all = rate_head(h1_all)
            smooth_all = self.smooth_weight * rate_head.smoothness_penalty(theta_all)
            log_i_ref = rate_head.log_i_ref.to(device=dev, dtype=torch.float64)
            use_s_head = bool(plan["use_s_head"])
            has_shape = rate_head.n_shape > 0

            ell_parts: list[torch.Tensor] = []

            gp = plan["grid"]
            if gp is not None:
                idx_t = gp["idx_t"]
                pt_to_w = gp["pt_to_w"]
                base_g = (
                    c_model._s_head_log_2mt_ps_flat(
                        h1_all[idx_t], gp["y_s"], gp["const_jac"], pt_to_w, detach_s_head=False
                    )
                    if use_s_head
                    else gp["log_e"]
                )
                delta_g = log_i_ref + delta_all[idx_t]
                log_sig_pred = base_g + delta_g[pt_to_w]
                if has_shape:
                    theta_g = theta_all[idx_t]
                    log_sig_pred = log_sig_pred + (gp["b_perp"] * theta_g[pt_to_w]).sum(dim=-1)
                if gp["has_cc"]:
                    lpc_parts = [
                        lpc_map[wi].to(device=dev, dtype=torch.float64)  # type: ignore[index]
                        if is_cc
                        else zero_v
                        for wi, is_cc, zero_v in gp["cc_entries"]
                    ]
                    log_sig_pred = log_sig_pred + torch.cat(lpc_parts, dim=0)
                pt_loss = gp["w"] * _huber_mse(log_sig_pred - gp["tgt"], self.huber_delta)
                ell_parts.append(pt_loss.sum() + smooth_all[idx_t].sum())

            fp = plan["flux"]
            if fp is not None:
                idx_t = fp["idx_t"]
                bin_to_w = fp["bin_to_w"]
                base_f = (
                    c_model._s_head_log_2mt_ps_flat(
                        h1_all[idx_t], fp["y_s"], fp["const_jac"], fp["pt_to_w"], detach_s_head=True
                    ).view(fp["n_bins_tot"], 4)
                    if use_s_head
                    else fp["log_e_bq"]
                )
                delta_f = log_i_ref + delta_all[idx_t]
                log_sig_bq = base_f + delta_f[bin_to_w, None]
                if has_shape:
                    theta_f = theta_all[idx_t]
                    log_sig_bq = log_sig_bq + (fp["b_perp_bq"] * theta_f[bin_to_w][:, None, :]).sum(dim=-1)
                log_int_pred_b = torch.logsumexp(log_sig_bq + fp["lw_phi_bq"], dim=-1)
                ell_bins_sum = (_huber_mse(log_int_pred_b - fp["int_tgt"], self.huber_delta) * fp["bin_inv_n"]).sum()
                m_f = int(fp["m_f"])
                mx = torch.full((m_f,), -math.inf, dtype=torch.float64, device=dev).scatter_reduce(
                    0, bin_to_w, log_int_pred_b.detach(), "amax"
                )
                s_exp = torch.zeros(m_f, dtype=torch.float64, device=dev).index_add(
                    0, bin_to_w, torch.exp(log_int_pred_b - mx[bin_to_w])
                )
                log_tot_pred = torch.log(s_exp) + mx
                ell_tot_sum = (0.5 * _huber_mse(log_tot_pred - fp["tot_tgt"], self.huber_delta)).sum()
                ell_parts.append(ell_bins_sum + ell_tot_sum + smooth_all[idx_t].sum())

            for ip in plan["integral"]:
                idx_t = ip["idx_t"]
                base_i = (
                    c_model._s_head_log_2mt_ps_2d(
                        h1_all[idx_t], ip["y_s_q"], ip["const_jac_q"], detach_s_head=True
                    )
                    if use_s_head
                    else ip["log_e_q"]
                )
                delta_i = log_i_ref + delta_all[idx_t]
                log_sig_q = base_i + delta_i[:, None]
                if has_shape:
                    theta_i = theta_all[idx_t]
                    log_sig_q = log_sig_q + (ip["b_perp_q"] * theta_i[:, None, :]).sum(dim=-1)
                    shape_l2_sum = (self.integral_shape_l2 * ip["l2_mask"] * theta_i.pow(2).sum(dim=-1)).sum()
                else:
                    shape_l2_sum = 0.0
                log_int_pred = torch.logsumexp(log_sig_q + ip["lw_q"], dim=-1)
                ell_parts.append(
                    _huber_mse(log_int_pred - ip["tot_tgt"], self.huber_delta).sum()
                    + smooth_all[idx_t].sum()
                    + shape_l2_sum
                )

            return torch.stack(ell_parts).sum()

        # Fallback path for mock/stub c_model implementations: batch rate_head across all channels on this rank
        h1_parts = [c_model.prefix_h1(ch, wi_t) for ch, wi_t in plan["ch_entries"]]
        h1_all = torch.cat(h1_parts, dim=0)
        delta_all, theta_all = rate_head(h1_all)
        smooth_all = self.smooth_weight * rate_head.smoothness_penalty(theta_all)
        ell_parts = []

        for g in plan["fb_grid"]:
            idx_t = g["idx_t"]
            log_sig_pred, _ = c_model._log_sigma_from_h1(
                g["ch"],
                h1_all[idx_t],
                g["e_g"][None, :],
                detach_s_head=False,
                b_perp=g["b_perp"],
                precomputed_head=(delta_all[idx_t], theta_all[idx_t]),
            )
            if g["has_cc"]:
                lpc_rows = [
                    lpc_map[wi].to(device=dev, dtype=torch.float64)  # type: ignore[index]
                    if self.specs[wi].get("is_cc", False)
                    else torch.zeros_like(g["e_g"])
                    for wi in g["wi_l"]
                ]
                log_sig_pred = log_sig_pred + torch.stack(lpc_rows, dim=0)
            ell_grp = (g["w"] * _huber_mse(log_sig_pred - g["tgt"], self.huber_delta)).sum(dim=-1) + smooth_all[idx_t]
            ell_parts.append(ell_grp.sum())

        for f in plan["fb_flux"]:
            idx_t = f["idx_t"]
            log_sig_f, _ = c_model._log_sigma_from_h1(
                f["ch"],
                h1_all[idx_t],
                f["e_flat"][None, :],
                detach_s_head=True,
                b_perp=f["b_perp"],
                precomputed_head=(delta_all[idx_t], theta_all[idx_t]),
            )
            log_sig_bq = log_sig_f.view(f["m_f"], f["n_bins"], 4)
            log_int_pred_b = torch.logsumexp(log_sig_bq + f["lw_phi_bq"][None, :, :], dim=-1)
            log_tot_pred = torch.logsumexp(log_int_pred_b, dim=-1)
            ell_bins = _huber_mse(log_int_pred_b - f["int_tgt"], self.huber_delta).mean(dim=-1)
            ell_tot = 0.5 * _huber_mse(log_tot_pred - f["tot_tgt"], self.huber_delta)
            ell_parts.append((ell_bins + ell_tot + smooth_all[idx_t]).sum())

        for qg in plan["fb_int"]:
            idx_t = qg["idx_t"]
            theta_grp = theta_all[idx_t]
            log_sig_q, _ = c_model._log_sigma_from_h1(
                qg["ch"],
                h1_all[idx_t],
                qg["e_q"][None, :],
                detach_s_head=True,
                b_perp=qg["b_perp"],
                precomputed_head=(delta_all[idx_t], theta_grp),
            )
            log_int_pred = torch.logsumexp(log_sig_q + qg["lw_q"][None, :], dim=-1)
            shape_l2 = (
                self.integral_shape_l2 * qg["l2_mask"] * theta_grp.pow(2).sum(dim=-1)
                if rate_head.n_shape > 0
                else 0.0
            )
            ell_parts.append((_huber_mse(log_int_pred - qg["tot_tgt"], self.huber_delta) + smooth_all[idx_t] + shape_l2).sum())

        return torch.stack(ell_parts).sum()

    def all_worlds_loss(
        self,
        c_model: nn.Module,
        *,
        lpc_map: Mapping[int, torch.Tensor | None] | None = None,
        step: int = 1,
        pcc_warmup: int = 0,
        want_stats: bool = True,
        rank: int = 0,
        world_size: int = 1,
        ddp: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Evaluate exact equal-weight ``C_rate`` across ALL calibrated worlds on ALL channels in one pass.

        Eliminates channel-weight starvation (e.g. ``nu14_C12`` getting 5x fewer updates than ``nu14_Ar40``)
        and normalized-row batch dilution while preserving strict ``has_abs_rate`` isolation.

        Supports exact DDP sharding via ``(rank, world_size)``: each rank evaluates a balanced contiguous
        slice of the active calibrated worlds weighted by ``world_size / total_active_worlds`` so that
        mean-reduced DDP gradients ``(1 / world_size) * sum_r grad_r`` (equivalently ``(loss / world_size).backward()``
        followed by ``c_flat()`` SUM all-reduce) are mathematically identical to evaluating all worlds on
        every rank — even when ``total_active_worlds`` is not divisible by ``world_size`` or some ranks
        receive 0 worlds.
        """
        ws = int(world_size)
        rk = int(rank)
        if ws < 1 or not (0 <= rk < ws):
            raise ValueError(f"Invalid DDP shard arguments: rank={rank!r}, world_size={world_size!r}")

        rate_head: RateHeadM2 | None = getattr(c_model, "rate_head", None)
        dev = self.dev
        if rate_head is None or not self.worlds_by_channel:
            return (
                torch.zeros((), dtype=torch.float64, device=dev),
                dict(loss_sum=0.0, n_worlds=0, n_local_worlds=0, mean_loss=float("nan")),
            )

        allow_cc = (int(step) > int(pcc_warmup)) and (lpc_map is not None)
        reactions = getattr(c_model, "reactions", {})
        active_pairs: list[tuple[str, int]] = []
        for ch, w_indices in self.worlds_by_channel.items():
            if ch not in reactions:
                continue
            for wi in w_indices:
                if (not self.specs[wi].get("is_cc", False)) or (
                    allow_cc and lpc_map is not None and lpc_map.get(wi) is not None
                ):
                    active_pairs.append((ch, wi))

        n_total = len(active_pairs)
        if n_total == 0:
            return (
                torch.zeros((), dtype=torch.float64, device=dev),
                dict(loss_sum=0.0, n_worlds=0, n_local_worlds=0, mean_loss=float("nan")),
            )

        if ws == 1:
            local_pairs = active_pairs
        else:
            q_cnt, rem = divmod(n_total, ws)
            start = rk * q_cnt + min(rk, rem)
            end = start + q_cnt + (1 if rk < rem else 0)
            local_pairs = active_pairs[start:end]
        n_local = len(local_pairs)

        if n_local == 0:
            loss_local = torch.zeros((), dtype=torch.float64, device=dev)
            local_loss_sum_t = torch.zeros((), dtype=torch.float64, device=dev)
        else:
            ell_sum = self._eval_all_worlds_shard(c_model, local_pairs, lpc_map=lpc_map)
            loss_local = ell_sum * (float(ws) / float(n_total))
            local_loss_sum_t = ell_sum.detach()

        if not want_stats:
            return (
                loss_local,
                dict(loss_sum=0.0, n_worlds=n_total, n_local_worlds=n_local, mean_loss=float("nan")),
            )

        if ddp and ws > 1 and dist.is_available() and dist.is_initialized():
            stat_buf = torch.stack(
                (
                    local_loss_sum_t.to(device=dev, dtype=torch.float64),
                    torch.tensor(float(n_local), dtype=torch.float64, device=dev),
                )
            )
            dist.all_reduce(stat_buf, op=dist.ReduceOp.SUM)
            g_sum, g_cnt_f = stat_buf.tolist()
            g_cnt = int(round(g_cnt_f))
            mean_val = (float(g_sum) / float(g_cnt)) if g_cnt > 0 else float("nan")
            return (
                loss_local,
                dict(loss_sum=float(g_sum), n_worlds=g_cnt, n_local_worlds=n_local, mean_loss=mean_val),
            )

        local_sum_val = float(local_loss_sum_t.item()) if n_local > 0 else 0.0
        mean_val = (local_sum_val / float(n_local)) if n_local > 0 else float("nan")
        return (
            loss_local,
            dict(loss_sum=local_sum_val, n_worlds=n_total, n_local_worlds=n_local, mean_loss=mean_val),
        )


def make_multichan_composition(
    unified_catalog: dict,
    zmap: nn.Module,
    *,
    channels: tuple[str, ...] | list[str] | None = None,
    device: str | torch.device = "cpu",
    seed: int = 1,
    s_loss: bool = True,
    joint_support: bool = True,
    compile_fast: bool = False,
    small: bool = False,
    rate_head: bool = True,
    rate_knots: int = 5,
    rate_mode: str = "s_head_residual",
    e_lo: float = DEFAULT_E_LO,
    e_hi: float = DEFAULT_E_HI,
    slot_cap: int = DEFAULT_SLOT_CAP,
    allow_high_e_beyond_9_gev: bool = False,
):
    """Build SharedC76Multi with unified catalog, per-channel tables, FusedSupport, and ZTopoM2."""
    from .kinematics import ensure_m2_standalone_env

    ensure_m2_standalone_env()
    import lb67
    import topo76
    from night_draws import exact_topology
    from zp import conly, m2

    try:
        from nutmeg.m2.fast.c_fast import _FastCPrepFeats
    except ImportError:
        from nutmeg.m2.fast.c_fast import _FastCPrepFeats

    cap = validate_slot_cap(slot_cap)
    e_lo, e_hi = resolve_energy_support(
        None,
        default_e_lo=e_lo,
        default_e_hi=e_hi,
        allow_high_e_beyond_9_gev=bool(allow_high_e_beyond_9_gev),
    )
    dev = torch.device(device)
    # Pre-populate native 31-token lb67.tables caches BEFORE expanding NTOK -> 32 or S_MAX -> 63/119!
    # Never clobber smaller test S_MAX (e.g. 6) when cap == 33; only reset if a prior elevated cap (>32) was active.
    if getattr(lb67, "S_MAX", 32) > 32:
        configure_c_slot_cap(DEFAULT_SLOT_CAP)
    lb67.tables("cpu")
    native = lb67.tables(str(dev))

    # Activate 32-token particle grammar (31 native + nu_e PDG=12 at tok 31) BEFORE TopoModel76 init!
    has_nue = bool(((unified_catalog["pdg"] == 12) & ~unified_catalog["nuc"]).any())
    if has_nue:
        lb67.NTOK = 32
        lb67.EOS = 32
        lb67.BOS = 33
    sup = topo76.support_record(0.0, TARGET_INFO[1000180400].mass, e_lo, e_hi)
    arch = dict(d=64, L=2, H=4, ff=2, nfreq=8) if small else dict(d=256, L=6, H=8, ff=4, nfreq=8)
    with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
        torch.manual_seed(6700 + int(seed))
        model = topo76.TopoModel76(**arch, support=sup, s_loss=s_loss, dev=dev)

    # Zero-RNG capacity extension (rows 0..35 bitwise identical to cap-33 build) + activate S_MAX/LMAX/LMAX76.
    if cap > DEFAULT_SLOT_CAP:
        configure_c_slot_cap(cap)
        extend_c_capacity(model, cap)
    else:
        model.slot_cap = cap

    # Expand cls embedding to cover the entire unified open catalog.
    expanded_size = int(len(unified_catalog["pdg"]))
    old_cls = model.cls
    if expanded_size > old_cls.num_embeddings:
        new_cls = nn.Embedding(expanded_size, old_cls.embedding_dim, device=dev, dtype=old_cls.weight.dtype)
        with torch.no_grad():
            new_cls.weight[: old_cls.num_embeddings].copy_(old_cls.weight)
            proxy = unified_catalog["proxy_class"][old_cls.num_embeddings :].long().to(dev)
            new_cls.weight[old_cls.num_embeddings :].copy_(old_cls.weight[proxy])
        model.cls = new_cls

    # Exact topology + split term capture (nll_tok, nll_mode).
    exact_topology.install(model, train_serial_prefix=True)
    conly._install_nll(model)

    # Build per-channel tables and shared CUDA Triton FusedSupport (or TwoLevelFusedSupport for cap 64/120).
    chan_list = list(channels) if channels is not None else list(CHANNELS.keys())
    reactions: dict[str, MultiChannelTables] = {}
    fused: dict[str, Any] = {}
    shared_grid_cache = None
    shared_two_level: TwoLevelCompletionTable | None = None
    for ch in chan_list:
        proj, tgt = CHANNELS[ch]
        tbl = MultiChannelTables(
            native,
            unified_catalog,
            proj,
            tgt,
            e_lo=e_lo,
            e_hi=e_hi,
            joint_support=joint_support,
            slot_cap=cap,
            two_level_table=shared_two_level,
        )
        if cap > DEFAULT_SLOT_CAP and shared_two_level is None:
            shared_two_level = tbl.two_level
        reactions[ch] = tbl
        if dev.type == "cuda":
            if cap == DEFAULT_SLOT_CAP:
                if shared_grid_cache is None:
                    shared_grid_cache = _MultiGPUParticleGridCache(tbl)
                fs = MultiChannelFusedSupport(tbl, shared_cache=shared_grid_cache)
            else:
                assert shared_two_level is not None
                fs = MultiChannelTwoLevelFusedSupport(tbl, shared_two_level)
            tbl._orig_masks = tbl.masks
            tbl._orig_completion = tbl.completion
            tbl.masks = fs.masks
            tbl.completion = fs.completion
            fused[ch] = fs

    # Pass the 32-token part table to FastMultiCBucketForward!
    part_table = next(iter(reactions.values())).part

    model.reactions = reactions
    model.fused_support = fused
    model.active = None
    model.unified_catalog = unified_catalog
    model.label_map = zmap
    model.e_lo = float(e_lo)
    model.e_hi = float(e_hi)

    def _tables():
        if model.active is None:
            raise RuntimeError("Call with c.reaction(channel) before scoring or sampling")
        return model.active

    model.tables = _tables

    @contextmanager
    def reaction(channel: str):
        prev = model.active
        prev_s = (model.s_lo, model.s_hi)
        tbl = model.reactions[channel]
        model.active = tbl
        model.s_lo = tbl.s_lo
        model.s_hi = tbl.s_hi
        try:
            yield tbl
        finally:
            model.active = prev
            model.s_lo, model.s_hi = prev_s

    model.reaction = reaction

    # Override initial() to use active channel's exact initial_classes & INIT ledger (zero sid lookup).
    def multi_initial(self_c, init):
        tbl = self_c.tables()
        B = init["s"].shape[0]
        cls_i = tbl.initial_classes[None].expand(B, 2).contiguous()
        m = init["mass"].to(dev).double()
        X0 = tbl.init_tensor[None].expand(B, 4).contiguous()
        return cls_i, m, X0

    model.initial = MethodType(multi_initial, model)

    # Install prefix-only ZTopoM2 z' injection (NO zp_sel, NO forward override).
    m2.install_c(model, SimpleNamespace(zmap=zmap), seed)
    model._c_mode_drop = False  # Always train full C (tokens + mode); MDS strips nll_mode separately.

    # Native absolute cross-section rate & log-E B-spline residual shape head on position-1 causal prefix h[:, 1].
    if rate_head:
        with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
            torch.manual_seed(73000 + int(seed))
            model.add_module(
                "rate_head",
                RateHeadM2(
                    arch["d"],
                    rate_knots=int(rate_knots),
                    e_lo=e_lo,
                    e_hi=e_hi,
                    log_i_ref=0.0,
                    rate_mode=str(rate_mode),
                    device=dev,
                ),
            )

        def _c_pre_load_hook(
            c_mod: nn.Module,
            state_dict: dict[str, Any],
            prefix: str,
            local_metadata: Any,
            strict: bool,
            missing_keys: list[str],
            unexpected_keys: list[str],
            error_msgs: list[str],
        ) -> None:
            rh_mod: RateHeadM2 | None = getattr(c_mod, "rate_head", None)
            if rh_mod is None or len(state_dict) == 0:
                return
            rh_prefix = prefix + "rate_head."
            if not any(k.startswith(rh_prefix) for k in state_dict):
                rh_mod.reset_zero_offset_init()
                for k_rh, v_rh in rh_mod.state_dict().items():
                    state_dict[rh_prefix + k_rh] = v_rh.detach().clone()

        model._register_load_state_dict_pre_hook(_c_pre_load_hook, with_module=True)
    else:
        model.rate_head = None

    def _resolve_zc_for_rate(self_c, z_or_rows: Any = None) -> tuple[torch.Tensor, bool, bool]:
        from zp import install as ZI

        zm = self_c.__dict__["_zp_map"]
        dt = self_c.cls.weight.dtype
        d_emb = int(self_c.cls.embedding_dim)
        if z_or_rows is None:
            return torch.zeros(1, d_emb, dtype=dt, device=dev), True, False
        if isinstance(z_or_rows, Mapping):
            if "zp_world" in z_or_rows:
                p_z = ZI.pack(z_or_rows, zm).to(dev)
                zc = self_c.zp_inj(ZI.z_of_payload(zm, p_z).to(dt))
                return zc, False, True
            for k_b in ("initial_p4", "s", "W", "classes"):
                if k_b in z_or_rows and z_or_rows[k_b] is not None:
                    b_len = int(len(z_or_rows[k_b]))
                    return torch.zeros(b_len, d_emb, dtype=dt, device=dev), False, True
            return torch.zeros(1, d_emb, dtype=dt, device=dev), False, True
        if isinstance(z_or_rows, (int, np.integer)):
            w_t = torch.tensor([int(z_or_rows)], dtype=torch.long, device=dev)
            return self_c.zp_inj(zm.label_z(w_t).to(dt)), True, False

        t_in = z_or_rows.to(dev) if torch.is_tensor(z_or_rows) else torch.as_tensor(z_or_rows, device=dev)
        if not torch.is_floating_point(t_in):
            if t_in.ndim == 0:
                return self_c.zp_inj(zm.label_z(t_in.reshape(1).long()).to(dt)), True, False
            if t_in.ndim == 1:
                return self_c.zp_inj(zm.label_z(t_in.long()).to(dt)), False, False
            raise ValueError(f"Expected 0-D or 1-D integer world index tensor, got shape {tuple(t_in.shape)}")

        if t_in.ndim == 1:
            return self_c.zp_inj(t_in.unsqueeze(0).to(dt)), True, False
        if t_in.ndim == 3 and t_in.shape[1] == 1:
            t_in = t_in[:, 0, :]
        if t_in.ndim == 2:
            return self_c.zp_inj(t_in.to(dt)), False, False
        raise ValueError(f"Unsupported z' tensor shape for rate prediction: {tuple(t_in.shape)}")

    def _prefix_h1_from_cls_and_zc(self_c, cls_i: torch.Tensor, zc: torch.Tensor) -> torch.Tensor:
        n_b = int(zc.shape[0])
        if n_b == 0:
            return torch.empty((0, int(self_c.cls.embedding_dim)), dtype=self_c.cls.weight.dtype, device=dev)
        e_tok = self_c.cls(cls_i) + self_c.role.weight[0]
        x = e_tok + zc[:, None].to(e_tok.dtype) + self_c.pos.weight[None, :2]
        for layer in self_c.tr.layers:
            nx = layer.norm1(x)
            mha = layer.self_attn
            b_, l_, d_ = nx.shape
            h_heads = mha.num_heads
            dh = d_ // h_heads
            qkv = F.linear(nx, mha.in_proj_weight, mha.in_proj_bias)
            q, kk, vv = qkv.view(b_, l_, 3, h_heads, dh).unbind(dim=2)
            a = F.scaled_dot_product_attention(q.transpose(1, 2), kk.transpose(1, 2), vv.transpose(1, 2), is_causal=True)
            x = x + mha.out_proj(a.transpose(1, 2).reshape(b_, l_, d_))
            x = x + layer.linear2(F.gelu(layer.linear1(layer.norm2(x))))
        return self_c.norm(x)[:, 1, :]

    def _prefix_h1_from_zc(self_c, channel: str, zc: torch.Tensor) -> torch.Tensor:
        tbl = self_c.reactions[channel]
        n_b = int(zc.shape[0])
        if n_b == 0:
            return torch.empty((0, int(self_c.cls.embedding_dim)), dtype=self_c.cls.weight.dtype, device=dev)
        cls_i = tbl.initial_classes[None].expand(n_b, 2).contiguous()
        return _prefix_h1_from_cls_and_zc(self_c, cls_i, zc)

    def prefix_h1(self_c, channel: str, z_or_rows: Any = None) -> torch.Tensor:
        """Compute exact position-1 causal prefix state ``h[:, 1]`` ``[N, d]`` prior to seeing ``s``."""
        zc, _, _ = _resolve_zc_for_rate(self_c, z_or_rows)
        return _prefix_h1_from_zc(self_c, channel, zc)

    def prefix_h1_multi(self_c, channels_or_cls_i: Any, z_or_rows: Any) -> torch.Tensor:
        """Compute position-1 prefix state ``h[:, 1]`` ``[N, d]`` across heterogeneous channels in ONE transformer pass."""
        zc, _, _ = _resolve_zc_for_rate(self_c, z_or_rows)
        n_b = int(zc.shape[0])
        if n_b == 0:
            return torch.empty((0, int(self_c.cls.embedding_dim)), dtype=self_c.cls.weight.dtype, device=dev)
        if torch.is_tensor(channels_or_cls_i):
            cls_i = channels_or_cls_i.to(device=dev, dtype=torch.long)
        else:
            cls_i = torch.stack(
                [self_c.reactions[ch].initial_classes for ch in channels_or_cls_i], dim=0
            ).to(device=dev, dtype=torch.long)
        return _prefix_h1_from_cls_and_zc(self_c, cls_i, zc)

    def prefix_h1_channels_shared_z(
        self_c,
        channels_or_cls_ch: Any,
        z_batch: Any,
    ) -> torch.Tensor:
        """Compute ``h[:, 1]`` ``[N_ch, N_z, d]`` for shared ``z_batch`` across ``N_ch`` channels in ONE pass."""
        zc, _, _ = _resolve_zc_for_rate(self_c, z_batch)
        if torch.is_tensor(channels_or_cls_ch):
            cls_ch = channels_or_cls_ch.to(device=dev, dtype=torch.long)
        else:
            cls_ch = torch.stack(
                [self_c.reactions[ch].initial_classes for ch in channels_or_cls_ch], dim=0
            ).to(device=dev, dtype=torch.long)
        n_ch = int(cls_ch.shape[0])
        n_z = int(zc.shape[0])
        if n_ch == 0 or n_z == 0:
            return torch.empty((n_ch, n_z, int(self_c.cls.embedding_dim)), dtype=self_c.cls.weight.dtype, device=dev)
        cls_flat = cls_ch[:, None, :].expand(n_ch, n_z, 2).reshape(n_ch * n_z, 2).contiguous()
        zc_flat = zc[None, :, :].expand(n_ch, n_z, -1).reshape(n_ch * n_z, -1).contiguous()
        return _prefix_h1_from_cls_and_zc(self_c, cls_flat, zc_flat).view(n_ch, n_z, -1)

    def _precompute_s_head_geom(self_c, channel: str, e_gev_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Precompute static ``(y_s, const_jac)`` for ``s_head`` log(2*M_T*p_C(s(E))) evaluation."""
        tbl = self_c.reactions[channel]
        e_d = e_gev_t.to(device=dev, dtype=torch.float64)
        mt = float(tbl.target_mass)
        s = mt * mt + 2.0 * mt * e_d
        u = ((s - float(tbl.s_lo)) / float(tbl.s_hi - tbl.s_lo)).clamp(topo76.U_EPS, 1.0 - topo76.U_EPS)
        y_s = torch.log(u) - torch.log1p(-u)
        const_jac = -torch.log(u) - torch.log1p(-u) - float(tbl.log_s_span) + math.log(2.0 * mt)
        return y_s, const_jac

    def _s_head_log_2mt_ps_flat(
        self_c,
        h1: torch.Tensor,
        y_s_flat: torch.Tensor,
        const_jac_flat: torch.Tensor,
        pt_to_w: torch.Tensor,
        *,
        detach_s_head: bool = False,
    ) -> torch.Tensor:
        """Vectorized ``log(2*M_T*p_C(s(E)))`` across ragged per-world energy points."""
        h1_s = h1.detach() if detach_s_head else h1
        with torch.no_grad() if detach_s_head else torch.enable_grad():
            a_s, mu_s, ls_s = self_c.s_head(h1_s).double().split(topo76.NMIX, -1)
            ls_s = ls_s.clamp(topo76.LOGS_MIN, topo76.LOGS_MAX)
            lsm_a = torch.log_softmax(a_s, -1)
            inv_sig = torch.exp(-ls_s)
            z_s = (y_s_flat[:, None] - mu_s[pt_to_w]) * inv_sig[pt_to_w]
            lpk_s = -z_s - ls_s[pt_to_w] - 2.0 * F.softplus(-z_s)
            lp_y = torch.logsumexp(lsm_a[pt_to_w] + lpk_s, dim=-1)
            return lp_y + const_jac_flat

    def _s_head_log_2mt_ps_2d(
        self_c,
        h1: torch.Tensor,
        y_s_2d: torch.Tensor,
        const_jac_2d: torch.Tensor,
        *,
        detach_s_head: bool = False,
    ) -> torch.Tensor:
        """Vectorized ``log(2*M_T*p_C(s(E)))`` for ``[M, Q]`` rectangular grids."""
        h1_s = h1.detach() if detach_s_head else h1
        with torch.no_grad() if detach_s_head else torch.enable_grad():
            a_s, mu_s, ls_s = self_c.s_head(h1_s).double().split(topo76.NMIX, -1)
            ls_s = ls_s.clamp(topo76.LOGS_MIN, topo76.LOGS_MAX)
            lsm_a = torch.log_softmax(a_s, -1)
            inv_sig = torch.exp(-ls_s)
            z_s = (y_s_2d[:, :, None] - mu_s[:, None, :]) * inv_sig[:, None, :]
            lpk_s = -z_s - ls_s[:, None, :] - 2.0 * F.softplus(-z_s)
            lp_y = torch.logsumexp(lsm_a[:, None, :] + lpk_s, dim=-1)
            return lp_y + const_jac_2d

    def _s_head_log_2mt_ps_3d(
        self_c,
        h1_3d: torch.Tensor,
        y_s_ch: torch.Tensor,
        const_jac_ch: torch.Tensor,
    ) -> torch.Tensor:
        """Vectorized ``log(2*M_T*p_C(s(E)))`` for ``[N_ch, N_z, d]`` against per-channel ``[N_ch, N_E]``."""
        a_s, mu_s, ls_s = self_c.s_head(h1_3d).double().split(topo76.NMIX, -1)
        ls_s = ls_s.clamp(topo76.LOGS_MIN, topo76.LOGS_MAX)
        lsm_a = torch.log_softmax(a_s, -1)
        inv_sig = torch.exp(-ls_s)
        z_s = (y_s_ch[:, None, :, None] - mu_s[:, :, None, :]) * inv_sig[:, :, None, :]
        lpk_s = -z_s - ls_s[:, :, None, :] - 2.0 * F.softplus(-z_s)
        lp_y = torch.logsumexp(lsm_a[:, :, None, :] + lpk_s, dim=-1)
        return lp_y + const_jac_ch[:, None, :]

    def _log_sigma_from_h1(
        self_c,
        channel: str,
        h1: torch.Tensor,
        e_gev_t: torch.Tensor,
        *,
        detach_s_head: bool = False,
        b_perp: torch.Tensor | None = None,
        precomputed_head: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        e_d = e_gev_t.to(device=dev, dtype=torch.float64)
        rh: RateHeadM2 | None = getattr(self_c, "rate_head", None)
        if rh is not None and getattr(rh, "rate_mode", "s_head_residual") == "direct_log_sigma_over_e":
            log_sig = torch.log(e_d.clamp_min(1e-12)) + rh.delta_log_sigma(
                h1, e_d, b_perp=b_perp, precomputed_head=precomputed_head
            )
            return log_sig, torch.exp(log_sig)

        tbl = self_c.reactions[channel]
        mt = float(tbl.target_mass)
        s = mt * mt + 2.0 * mt * e_d
        u = ((s - float(tbl.s_lo)) / float(tbl.s_hi - tbl.s_lo)).clamp(topo76.U_EPS, 1.0 - topo76.U_EPS)
        y_s = torch.log(u) - torch.log1p(-u)

        h1_s = h1.detach() if detach_s_head else h1
        with torch.no_grad() if detach_s_head else torch.enable_grad():
            a_s, mu_s, ls_s = self_c.s_head(h1_s).double().split(topo76.NMIX, -1)
            ls_s = ls_s.clamp(topo76.LOGS_MIN, topo76.LOGS_MAX)
            lsm_a = torch.log_softmax(a_s, -1)

            if e_d.ndim == 2:
                z_s = (y_s[:, :, None] - mu_s[:, None, :]) * torch.exp(-ls_s[:, None, :])
                lpk_s = -z_s - ls_s[:, None, :] - 2.0 * F.softplus(-z_s)
                lp_y = torch.logsumexp(lsm_a[:, None, :] + lpk_s, dim=-1)
            elif e_d.ndim == 1:
                z_s = (y_s[:, None] - mu_s) * torch.exp(-ls_s)
                lpk_s = -z_s - ls_s - 2.0 * F.softplus(-z_s)
                lp_y = torch.logsumexp(lsm_a + lpk_s, dim=-1)
            else:
                raise ValueError(f"Expected 1-D or 2-D energy tensor, got shape {tuple(e_d.shape)}")

            lp_s = lp_y - torch.log(u) - torch.log1p(-u) - float(tbl.log_s_span)
            log_2mt_ps = lp_s + math.log(2.0 * mt)
        if rh is not None:
            log_sig = log_2mt_ps + rh.delta_log_sigma(h1, e_d, b_perp=b_perp, precomputed_head=precomputed_head)
        else:
            log_sig = log_2mt_ps
        return log_sig, torch.exp(log_sig)

    def predict_log_sigma_tot(
        self_c,
        channel: str,
        e_gev: Any = None,
        z_or_rows: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict ``(log_sigma_tot, sigma_tot)`` in units of ``10^-38 cm^2 / target`` on ``[E_lo, E_hi)``."""
        tbl = self_c.reactions[channel]
        zc, single_z, is_rows_dict = _resolve_zc_for_rate(self_c, z_or_rows)
        h1 = _prefix_h1_from_zc(self_c, channel, zc)
        n_b = int(h1.shape[0])

        if e_gev is None:
            if is_rows_dict and isinstance(z_or_rows, Mapping):
                if "initial_p4" in z_or_rows:
                    e_gev = z_or_rows["initial_p4"][:, 0, 0]
                elif "W" in z_or_rows:
                    e_gev = tbl.energy(z_or_rows["W"].to(dev))
                elif "s" in z_or_rows:
                    e_gev = tbl.energy(z_or_rows["s"].to(dev).double().clamp_min(0).sqrt())
            if e_gev is None:
                raise ValueError("e_gev must be provided when z_or_rows does not contain initial_p4/W/s")

        e_t = e_gev.to(device=dev, dtype=torch.float64) if torch.is_tensor(e_gev) else torch.as_tensor(
            e_gev, dtype=torch.float64, device=dev
        )
        if single_z:
            if e_t.ndim == 0:
                lsig, sig = _log_sigma_from_h1(self_c, channel, h1, e_t.reshape(1, 1))
                return lsig.reshape(()), sig.reshape(())
            if e_t.ndim == 1:
                lsig, sig = _log_sigma_from_h1(self_c, channel, h1, e_t.unsqueeze(0))
                return lsig[0], sig[0]
            if e_t.ndim == 2:
                return _log_sigma_from_h1(self_c, channel, h1, e_t)
            raise ValueError(f"Unsupported e_gev shape {tuple(e_t.shape)}")

        if e_t.ndim == 0:
            return _log_sigma_from_h1(self_c, channel, h1, e_t.expand(n_b))
        if e_t.ndim == 1:
            if is_rows_dict or int(e_t.shape[0]) == n_b:
                if int(e_t.shape[0]) != n_b:
                    raise ValueError(f"Row batch size {n_b} != e_gev length {int(e_t.shape[0])}")
                return _log_sigma_from_h1(self_c, channel, h1, e_t)
            return _log_sigma_from_h1(self_c, channel, h1, e_t.unsqueeze(0))
        if e_t.ndim == 2:
            return _log_sigma_from_h1(self_c, channel, h1, e_t)
        raise ValueError(f"Unsupported e_gev shape {tuple(e_t.shape)}")

    def s_log_interval_mass(
        self_c,
        h1: torch.Tensor,
        channel: str,
        e_lo_w: float,
        e_hi_w: float,
    ) -> torch.Tensor:
        """Exact closed-form ``log int_{s(e_lo_w)}^{s(e_hi_w)} p_C(s | h1) ds`` in float64."""
        tbl = self_c.reactions[channel]
        s_a, s_b = tbl.target_spec.support_s(e_lo=float(e_lo_w), e_hi=float(e_hi_w), proj_mass=0.0)
        span = float(tbl.s_hi - tbl.s_lo)
        u_a = (s_a - float(tbl.s_lo)) / span
        u_b = (s_b - float(tbl.s_lo)) / span
        if u_a <= 1e-12 and u_b >= 1.0 - 1e-12:
            return torch.zeros(h1.shape[:-1], dtype=torch.float64, device=h1.device)
        a_s, mu_s, ls_s = self_c.s_head(h1).double().split(topo76.NMIX, -1)
        return log_s_interval_mass(
            a_s,
            mu_s,
            ls_s,
            u_a,
            u_b,
            u_eps=topo76.U_EPS,
            logs_min=topo76.LOGS_MIN,
            logs_max=topo76.LOGS_MAX,
        )

    model.prefix_h1 = MethodType(prefix_h1, model)
    model.prefix_h1_multi = MethodType(prefix_h1_multi, model)
    model.prefix_h1_channels_shared_z = MethodType(prefix_h1_channels_shared_z, model)
    model._precompute_s_head_geom = MethodType(_precompute_s_head_geom, model)
    model._s_head_log_2mt_ps_flat = MethodType(_s_head_log_2mt_ps_flat, model)
    model._s_head_log_2mt_ps_2d = MethodType(_s_head_log_2mt_ps_2d, model)
    model._s_head_log_2mt_ps_3d = MethodType(_s_head_log_2mt_ps_3d, model)
    model._m2_native_rate_ops = True
    model._log_sigma_from_h1 = MethodType(_log_sigma_from_h1, model)
    model.predict_log_sigma_tot = MethodType(predict_log_sigma_tot, model)
    model.s_log_interval_mass = MethodType(s_log_interval_mass, model)

    # Guarantee that SharedC76Multi.sample() ALWAYS returns training-canonical closure-slot order:
    # (1) strip trailing null-residual padding slots (cls == 0) on complete nuclear breakup, and
    # (2) place argmax (is_nuc, ref_mass, pdg) in slot n - 1 so high-cid neutrinos (-14, +12) can
    #     never land in K91's fixed closure slot on free-nucleon or complete-breakup events.
    from .kinematics import canonicalize_closure_slot

    orig_sample = model.sample

    def multi_canonical_sample(self_c, init, generator=None, free_s=False):
        out = orig_sample(init, generator=generator, free_s=free_s)
        tbl = self_c.tables()
        cls = out["classes"]
        n = out["n"].clone()
        B, M = cls.shape
        if B > 0 and M > 0:
            ar = torch.arange(B, device=cls.device)
            if not tbl.free and tbl.allow_null_residual:
                has_pos = n > 0
                last_pos = (n - 1).clamp_min(0).clamp_max(M - 1)
                is_null = has_pos & (cls[ar, last_pos] == 0)
                n = torch.where(is_null, (n - 1).clamp_min(0), n)
            sm = torch.arange(M, device=cls.device)[None] < n[:, None]
            cls_clean = torch.where(sm, cls.clamp_min(0), torch.zeros_like(cls))
            cls_canon, _ = canonicalize_closure_slot(cls_clean, sm, unified_catalog)
            out["classes"] = torch.where(sm, cls_canon, torch.full_like(cls_canon, -1))
            out["n"] = n
        return out

    model.sample = MethodType(multi_canonical_sample, model)
    dev_model = next(model.parameters()).device
    if dev_model.type == "cuda":
        from .fast_inference import install_fast_m2_c_sample

        install_fast_m2_c_sample(model, unified_catalog, device=dev_model)

    # Override nll_rows to use targets_from_rows_multichan (handles Ar40, C12, O16, p, n uniformly!).
    def multi_nll_rows(self_c, rows: dict):
        tbl = self_c.tables()
        lists, n, mode, _ = targets_from_rows_multichan(rows, tbl)
        init = topo76.init_features(rows)
        # Preserve z' payload keys on init.
        for k in ("zp_world", "zp_dial", "zp_free", "zp_sfac"):
            if k in rows:
                init[k] = rows[k]
        return self_c.nll(init, lists, mode, n=n, return_info=True)

    model.nll_rows = MethodType(multi_nll_rows, model)

    # Fast causal SDPA + optional torch.compile execution for training (exact FP32/TF32 parity).
    mass_prefix = exact_topology._verified_cuda_prefix() if dev.type == "cuda" else exact_topology._eager_mass_prefix
    prep_s_max = lb67.S_MAX if cap == DEFAULT_SLOT_CAP else s_max_for_slot_cap(cap)
    prep_mod = _FastCPrepFeats(lb67.NTOK, lb67.EOS, prep_s_max)
    bucket_mod = _FastMultiCBucketForward(model, ntok=lb67.NTOK, u_eps=topo76.U_EPS, part=part_table)
    post_mod = _FastMultiCPostHead(
        model, nmix=topo76.NMIX, u_eps=topo76.U_EPS, logs_min=topo76.LOGS_MIN, logs_max=topo76.LOGS_MAX
    )
    if compile_fast and dev.type == "cuda":
        prep_exec = torch.compile(prep_mod, dynamic=True)
        bucket_exec = torch.compile(bucket_mod, dynamic=True)
        post_exec = torch.compile(post_mod, dynamic=True)
    else:
        prep_exec, bucket_exec, post_exec = prep_mod, bucket_mod, post_mod

    # Pre-cache per-channel scalar GPU tensors (s_lo, s_hi, log_s_span) so switching channels causes 0 Dynamo guards!
    s_tensors = {
        ch: (
            torch.tensor(tbl.s_lo, dtype=torch.float64, device=dev),
            torch.tensor(tbl.s_hi, dtype=torch.float64, device=dev),
            torch.tensor(tbl.log_s_span, dtype=torch.float64, device=dev),
        )
        for ch, tbl in reactions.items()
    }

    def _run_bucketed(cls_i, s, m, zc, x_tok, feats, s_lo_t, s_hi_t, *, short_max=12, node_prefix=None, eager=False):
        tokens = x_tok.size(1)
        short_tokens = short_max + 1
        b_fn = bucket_mod if eager else bucket_exec

        def _call(cls_a, s_a, m_a, zc_a, x_a, f_a):
            if node_prefix is None:
                return b_fn(cls_a, s_a, m_a, zc_a, x_a, f_a, s_lo_t, s_hi_t), None
            cls_g, s_g, m_g, zc_g = node_prefix
            Lg = cls_g.shape[0]
            h_cat = b_fn(
                torch.cat((cls_a, cls_g), dim=0),
                torch.cat((s_a, s_g), dim=0),
                torch.cat((m_a, m_g), dim=0),
                torch.cat((zc_a, zc_g), dim=0),
                torch.cat((x_a, x_a.new_full((Lg, x_a.shape[1]), lb67.NTOK)), dim=0),
                torch.cat((f_a, f_a.new_zeros((Lg, f_a.shape[1], f_a.shape[2]))), dim=0),
                s_lo_t,
                s_hi_t,
            )
            return h_cat[:-Lg], h_cat[-Lg:, 1]

        if tokens <= short_tokens or x_tok.size(0) == 0:
            return _call(cls_i, s, m, zc, x_tok, feats)
        is_long = x_tok[:, short_max] < lb67.NTOK
        short_count = int((~is_long).sum())
        if short_count == 0:
            return _call(cls_i, s, m, zc, x_tok, feats)
        pad = (0, 0, 0, tokens - short_tokens)
        if short_count == x_tok.size(0):
            sh, hs_nodes = _call(cls_i, s, m, zc, x_tok[:, :short_tokens], feats[:, : short_tokens + 1])
            return F.pad(sh, pad), hs_nodes
        order = is_long.to(torch.int32).argsort(stable=True)
        short_idx, long_idx = order.split((short_count, len(order) - short_count))
        sh, hs_nodes = _call(
            cls_i[short_idx],
            s[short_idx],
            m[short_idx],
            zc[short_idx],
            x_tok[short_idx, :short_tokens],
            feats[short_idx, : short_tokens + 1],
        )
        lh = b_fn(
            cls_i[long_idx],
            s[long_idx],
            m[long_idx],
            zc[long_idx],
            x_tok[long_idx],
            feats[long_idx],
            s_lo_t,
            s_hi_t,
        )
        hidden = torch.cat((F.pad(sh, pad), lh), dim=0)
        return torch.empty_like(hidden).index_copy_(0, order, hidden), hs_nodes

    def fast_score_channel(
        channel: str,
        rows: dict,
        *,
        node_worlds: torch.Tensor | None = None,
        want_mds_cache: bool = False,
        eager: bool = False,
        include_s_loss: bool = True,
        c_prep: dict | None = None,
        want_c_prep: bool = False,
    ):
        """Fast exact C scoring for one homogeneous channel microbatch.

        Supports:
          - Standard labeled rows (zp_world >= 0) + dial vectors (zp_dial)
          - Mixed/free z' rows (zp_world == -1 with zp_free [B, 1, zdim])
          - Fused STerms node prefix evaluation (node_worlds [Lg]) inside the short bucket
          - Optional MDS prefix/mask cache reuse (zero duplicate LB.masks for MDS)
          - Optional structural prep cache reuse (``c_prep``) for repeated z'/LoRA scoring
        """
        from zp import install as ZI

        prep_cached = c_prep if c_prep is not None else rows.get("_c_prep")
        with model.reaction(channel) as tbl:
            s_lo_t, s_hi_t, log_span_t = s_tensors[channel]
            zm = model.__dict__["_zp_map"]
            if prep_cached is not None and prep_cached.get("channel") == channel:
                cls_i = prep_cached["cls_i"]
                m = prep_cached["m"]
                s = prep_cached["s"]
                n = prep_cached["n"]
                mode = prep_cached["mode"]
                allowed = prep_cached["allowed"]
                live_T = prep_cached["live_T"]
                mm = prep_cached["mm"]
                feats = prep_cached["feats"]
                x_tok = prep_cached["x_tok"]
                y = prep_cached["y"]
                B = int(n.shape[0])
            else:
                lists, n, mode, _ = targets_from_rows_multichan(rows, tbl)
                init = topo76.init_features(rows)
                B = lists.shape[0]
                cls_i, m, X0 = model.initial(init)
                s = init["s"].to(dev).double()
                Xc, Mc, jl, sl, live, W, E = exact_topology._strict_prefix(model, lists, n, init, mass_prefix=mass_prefix)
                Xc = X0[:, None] - (tbl.init_tensor[None, None] - Xc)
                lists_p = F.pad(lists, (0, 1), value=-1)
                T = int(n.max()) + 1
                live_T = live[:, :T]
                r_, t_ = live_T.nonzero(as_tuple=True)
                with torch.no_grad():
                    al, lcs = tbl.masks(jl[r_, t_], sl[r_, t_], Xc[r_, t_], Mc[r_, t_], W[r_], E[r_])
                    allowed = torch.zeros(B, T, lb67.NTOK + 1, dtype=torch.bool, device=dev)
                    allowed[r_, t_] = al
                    lcs_f = torch.full((B, T), math.inf, dtype=torch.float64, device=dev)
                    lcs_f[r_, t_] = lcs
                    ar = torch.arange(B, device=dev)
                    mm = tbl.mode_masks(Xc[ar, n], Mc[ar, n], W, E)
                    p_fn = prep_mod if eager else prep_exec
                    feats, x_tok, y = p_fn(Xc[:, :T], sl[:, :T], Mc[:, :T], W, lcs_f, X0, lists_p[:, :T], n)

            if "zp_world" in rows:
                p_z = ZI.pack(rows, zm).to(dev)
                zc_v = model.zp_inj(ZI.z_of_payload(zm, p_z).to(model.cls.weight))
            else:
                zc_v = torch.zeros(B, model.cls.embedding_dim, dtype=model.cls.weight.dtype, device=dev)
            sfac = rows["zp_sfac"].to(dev).double() if "zp_sfac" in rows else torch.ones(B, dtype=torch.float64, device=dev)

            node_prefix = None
            if node_worlds is not None and len(node_worlds) > 0 and B > 0:
                Lg = len(node_worlds)
                zc_g = model.zp_inj(zm.label_z(node_worlds.to(dev)).to(model.cls.weight))
                node_prefix = (
                    cls_i[:1].expand(Lg, -1).contiguous(),
                    s[:1].expand(Lg).contiguous(),
                    m[:1].expand(Lg, -1).contiguous(),
                    zc_g,
                )

            h, hs_nodes = _run_bucketed(
                cls_i, s, m, zc_v, x_tok, feats, s_lo_t, s_hi_t, node_prefix=node_prefix, eager=eager
            )
            post_fn = post_mod if eager else post_exec
            nll, masked_truth, nll_s, nll_list, inside, ntok_v, nmode_v, lp, mode_ok = post_fn(
                h, n, y, mode, allowed, live_T, mm, s, sfac, s_lo_t, s_hi_t, log_span_t
            )
            if not include_s_loss:
                nll = torch.where(masked_truth, torch.full_like(nll_list, math.inf), nll_list)
            info = dict(
                masked_truth=masked_truth,
                n=n,
                nll_s=nll_s.detach(),
                nll_list=nll_list.detach(),
                s_inside=inside,
                nll_tok=ntok_v.detach(),
                nll_mode=nmode_v.detach(),
                lp_tok=lp.detach(),
                y_tok=y,
                mode_ok=mode_ok,
                _hs_nodes=hs_nodes,
                _h1=h[:, 1],
            )
            if want_mds_cache or want_c_prep:
                prep_out = dict(
                    channel=channel,
                    cls_i=cls_i,
                    m=m,
                    s=s,
                    n=n,
                    mode=mode,
                    allowed=allowed,
                    live_T=live_T,
                    mm=mm,
                    feats=feats,
                    x_tok=x_tok,
                    y=y,
                )
                if want_mds_cache:
                    info["_mds_c_cache"] = prep_out
                if want_c_prep:
                    info["_c_prep"] = prep_out
            return nll, info

    @torch.no_grad()
    def fast_mds_c_nll_tok(cache: dict, rdev_: torch.Tensor, wj_: torch.Tensor) -> torch.Tensor:
        """Re-score ONLY observable C token NLL (nll_tok, stripping nll_mode) at partner world wj_."""
        if len(rdev_) == 0:
            return torch.empty(0, dtype=torch.float64, device=dev)
        channel = cache["channel"]
        s_lo_t, s_hi_t, log_span_t = s_tensors[channel]
        zm = model.__dict__["_zp_map"]
        n_s = cache["n"][rdev_]
        T_s = int(n_s.max()) + 1
        zc_sw = model.zp_inj(zm.label_z(wj_.to(dev)).to(model.cls.weight))
        h_s, _ = _run_bucketed(
            cache["cls_i"][rdev_],
            cache["s"][rdev_],
            cache["m"][rdev_],
            zc_sw,
            cache["x_tok"][rdev_, :T_s],
            cache["feats"][rdev_, : T_s + 1],
            s_lo_t,
            s_hi_t,
            node_prefix=None,
        )
        zeros = torch.zeros(len(rdev_), dtype=torch.float64, device=dev)
        _, _, _, _, _, ntok_s, _, _, _ = post_exec(
            h_s,
            n_s,
            cache["y"][rdev_, :T_s],
            cache["mode"][rdev_],
            cache["allowed"][rdev_, :T_s],
            cache["live_T"][rdev_, :T_s],
            cache["mm"][rdev_],
            cache["s"][rdev_],
            zeros,
            s_lo_t,
            s_hi_t,
            log_span_t,
        )
        return ntok_s

    model.fast_score_channel = fast_score_channel
    model.fast_mds_c_nll_tok = fast_mds_c_nll_tok
    model.__dict__["_m2_fast_bucket_exec"] = bucket_exec
    model.__dict__["_m2_fast_post_exec"] = post_exec
    model.__dict__["_m2_fast_prep_exec"] = prep_exec
    model.__dict__["_m2_s_tensors"] = s_tensors
    return model
