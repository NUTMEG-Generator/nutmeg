"""Explicit, bank-qualified energy support for an effective nuclear residual.

This is a conservative GENIE bookkeeping envelope, not a ground-state shell
condition or a claim to reconstruct the microscopic struck nucleons. See
docs/full_event_cm_nuclear_support.md for the source audit and its scope.
"""

from __future__ import annotations

import copy
import math

import torch

from .ordered_cm_phase_space import lookup_remnant_ground_mass


class NuclearRemovalSupport:
    def __init__(self, config):
        self.config = copy.deepcopy(config)
        if config.get("kind") != "genie_target_rest_removal_v1":
            raise ValueError("unknown nuclear energy support")
        required = {
            "target_pdg",
            "projectile_pdg",
            "fermi_domain_max_GeV",
            "energy_max_GeV",
            "provenance",
        }
        if not required <= config.keys() or not config["provenance"]:
            raise ValueError("nuclear support needs an explicit source-qualified contract")
        # This qualification is intentionally narrow. Other beams/targets need
        # their own source audit; never silently infer a multi-nucleus budget.
        self.target_pdg = int(config["target_pdg"])
        self.projectile_pdg = int(config["projectile_pdg"])
        if self.target_pdg != 1000180400 or self.projectile_pdg != 14:
            raise ValueError("nuclear removal envelope is qualified only for numu Ar40")
        self.A = 40
        self.mass = float(
            lookup_remnant_ground_mass(
                torch.tensor(40), torch.tensor(18), dtype=torch.float64
            ).ground_mass_GeV
        )
        self.energy_max = float(config["energy_max_GeV"])
        pmax = float(config["fermi_domain_max_GeV"])
        if pmax != 1.0 or not 0 < self.energy_max <= 10.0:
            raise ValueError("unqualified nuclear removal envelope parameters")
        self.nucleon_energy_max = math.hypot(0.9395654204788153, pmax)
        # Same raw-p4 roundoff scale as the stamped recoil equality contract.
        self.tolerance = 5e-5

    def residual_energy_floor(self, A):
        return (self.mass - (self.A - A) * self.nucleon_energy_max - self.tolerance).clamp_min(0)

    def mass_floor(self, A, energy=None):
        """Necessary invariant bound implied by the *joint* energy constraint.

        R0 >= L and |Rvec| <= E_nu + E_ordinary = M_A+2E_nu-R0.
        Thus m_R^2 >= L^2-(M_A+2Emax-L)^2, if positive. Using the
        declared maximum energy gives one conservative catalog-wide floor.
        The exact energy constraint is still checked on every decoded event.
        """
        L = self.residual_energy_floor(A)
        energy = self.energy_max if energy is None else energy
        return (L.square() - (self.mass + 2 * energy - L).square()).clamp_min(0).sqrt()

    def validate_initial(self, batch):
        p, mask, pdg = batch["initial_p4"], batch["initial_mask"], batch["initial_pdg"]
        if (
            p.shape[1] != 2
            or not bool(mask.all())
            or not bool((batch["projectile_index"] == 0).all())
        ):
            raise ValueError("nuclear support requires the qualified projectile/target pair")
        valid = (pdg[:, 0] == self.projectile_pdg) & (pdg[:, 1] == self.target_pdg)
        valid &= p[:, 1, 1:].abs().amax(1) < 1e-8
        valid &= (p[:, 1, 0].double() - self.mass).abs() <= self.tolerance
        valid &= (p[:, 0, 0] > 0) & (p[:, 0, 0] <= self.energy_max)
        if not bool(valid.all()):
            raise ValueError("initial state outside qualified nuclear support")

    def validate_catalog(self, catalog):
        residual = catalog.role != 0
        A = catalog.quantum[:, 1].double() / 3
        if bool((residual & ((A < 1) | (A > self.A) | (A != A.round()))).any()):
            raise ValueError("residual identity outside qualified nuclear support")

    def energy_cost(self, catalog):
        minimum = catalog.mode_value.masked_fill(~catalog.mode_valid, torch.inf).min(1).values
        A = catalog.quantum[:, 1].to(minimum) / 3
        return torch.where(
            catalog.role != 0, torch.maximum(minimum, self.residual_energy_floor(A)), minimum
        )

    def budget_from_W(self, W):
        # Only the authenticated massless-projectile, stationary-target lane.
        return (W.square() + self.mass**2) / (2 * self.mass)

    def endpoint(self, p4, classes, catalog):
        residual = (catalog.role[classes] != 0) & (classes > 0)
        A = (catalog.quantum[classes, 1] * residual).sum(1).double() / 3
        energy = (p4[..., 0] * residual).sum(1)
        margin = energy - self.residual_energy_floor(A)
        # An entirely explicit on-shell endpoint needs no closure-blob debit.
        # Ordinary fixed-mass ions still pay their full rest mass in both budgets.
        valid = (residual.sum(1) <= 1) & torch.isfinite(margin) & (margin >= 0)
        return valid, margin
