"""Explicit endpoint/mass semantics for the experimental full-event model.

This adapter does not change H5 bytes, infer microscopic history, or infer
excitation from a zero placeholder. A finite identity catalog is a capability
declaration; unknown identities fail rather than becoming OTHER.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math

import torch
from torch import Tensor, nn

from . import full_event_cm_phase_space as geometry
from .nuclear_pdg import ion_pdg_code_from_AZ, ion_pdg_code_to_AZ
from .ordered_cm_phase_space import boost_to_rest_frame, lookup_remnant_ground_mass
from .vocab import SpeciesProperties, SpeciesTable

ORDINARY, PHYSICAL_RESIDUAL, EFFECTIVE_RESIDUAL = 0, 1, 2
DEPENDENT_FIRST = "dependent_first_v1"
COMPLETE_FIRST = "complete_then_dependent_v2"


def pack_complete_topology(classes: Tensor, catalog: "IdentityCatalog") -> tuple[Tensor, Tensor]:
    """Choose the dependent identity only after completion; preserve other ranks.

    Equal maximal identities use the first emitted representative. The returned
    permutation gathers emission slots into independent-then-dependent slots.
    """
    orders = []
    for row in classes:
        active = (row > 0).nonzero().flatten().tolist()
        padding = (row == 0).nonzero().flatten().tolist()
        if active:
            dep = max(
                active,
                key=lambda i: (
                    float(catalog.reference_mass[row[i]]),
                    int(catalog.identity_key[row[i]]),
                ),
            )
            active = [i for i in active if i != dep] + [dep]
        orders.append(torch.tensor(active + padding, device=classes.device))
    order = torch.stack(orders)
    return geometry.gather_slots(classes, order), order


def physical_properties(table: SpeciesTable, pdg: int) -> SpeciesProperties:
    az = ion_pdg_code_to_AZ(pdg)
    if az is not None:
        A, Z = az
        lookup = lookup_remnant_ground_mass(torch.tensor(A), torch.tensor(Z), dtype=torch.float64)
        if not bool(lookup.valid_mass):
            raise ValueError(f"missing ground reference mass for ion {pdg}")
        sign = 1 if pdg > 0 else -1
        return SpeciesProperties(
            mass_GeV=float(lookup.ground_mass_GeV),
            charge_e=sign * Z,
            baryon_number=sign * A,
            A=A,
            Z=Z,
            N=A - Z,
            is_nucleus=1,
            is_antiparticle=float(sign < 0),
        )
    if pdg == 0 or pdg not in table.pdg_to_id:
        raise ValueError(f"unsupported signed PDG {pdg}; no OTHER fallback")
    props = table.properties_for_id(table.encode_pdg(pdg))
    if not (props.valid_mass and props.valid_charge and props.valid_baryon and props.valid_lepton):
        raise ValueError(f"incomplete physical ledger for PDG {pdg}")
    return props


def ledger(props: SpeciesProperties) -> list[int]:
    values = [
        3 * props.charge_e,
        3 * props.baryon_number,
        props.lepton_number_e,
        props.lepton_number_mu,
        props.lepton_number_tau,
    ]
    if any(abs(x - round(x)) > 1e-7 for x in values):
        raise ValueError("nonintegral charge/baryon/lepton ledger")
    return [round(x) for x in values]


class IdentityCatalog(nn.Module):
    """Registered physical identities + semantic roles + declared mass modes.

    Each entry has pdg, optional role (0/1/2), and modes. A mode is fixed with
    mass_GeV (default registry mass), effective_closure (lower=0), or
    physical_excitation (lower=ground mass). Non-fixed modes require provenance.
    """

    def __init__(self, table: SpeciesTable, entries: list[dict], nuclear_support=None):
        super().__init__()
        self.nuclear_support = None
        if nuclear_support is not None:
            from .full_event_cm_nuclear_support import NuclearRemovalSupport

            self.nuclear_support = NuclearRemovalSupport(nuclear_support)
        if not entries:
            raise ValueError("full-event identities must be explicitly declared")
        self.entries = copy.deepcopy(entries)
        self.table = table
        self.index = {}
        self.mode_kinds = []
        pdgs, roles, refs, props, sids, quantum = (
            [0],
            [0],
            [0.0],
            [[0.0] * table.property_dim],
            [0],
            [[0] * 5],
        )
        all_modes = [[(0.0, False)]]
        for i, entry in enumerate(entries, 1):
            pdg, role = int(entry["pdg"]), int(entry.get("role", 0))
            if role not in (0, 1, 2) or (pdg, role) in self.index:
                raise ValueError("duplicate identity or unsupported semantic role")
            prop = physical_properties(table, pdg)
            modes = entry.get("modes", [{"kind": "fixed"}])
            if not modes:
                raise ValueError("identity requires a mass mode")
            resolved, kinds = [], []
            for mode in modes:
                kind = mode["kind"]
                if kind == "fixed":
                    value = float(mode.get("mass_GeV", prop.mass_GeV))
                    if (
                        role == ORDINARY
                        and not (prop.is_variable_mass or prop.is_nucleus)
                        and abs(value - prop.mass_GeV) > 1e-10
                    ):
                        raise ValueError("stable ordinary particle cannot be made off-shell")
                    if abs(value - prop.mass_GeV) > 1e-10 and not mode.get("provenance"):
                        raise ValueError("discrete mass state requires provenance")
                    variable = False
                elif kind in {"effective_closure", "physical_excitation"}:
                    if not mode.get("provenance"):
                        raise ValueError("continuous mass semantics require provenance")
                    if kind == "effective_closure" and role != EFFECTIVE_RESIDUAL:
                        raise ValueError("effective closure requires an effective residual role")
                    if kind == "physical_excitation" and not (
                        prop.is_nucleus or prop.is_variable_mass
                    ):
                        raise ValueError("physical continuous mass requires an eligible species")
                    value = 0.0 if kind == "effective_closure" else prop.mass_GeV
                    if kind == "effective_closure" and self.nuclear_support is not None:
                        value = float(
                            self.nuclear_support.mass_floor(
                                torch.tensor(prop.baryon_number, dtype=torch.float64)
                            )
                        )
                    variable = True
                else:
                    raise ValueError(f"unsupported mass kind {kind}")
                if not math.isfinite(value) or value < 0:
                    raise ValueError("invalid mass support")
                resolved.append((value, variable))
                kinds.append(kind)
            if sum(v for _, v in resolved) > 1:
                raise ValueError("overlapping continuous modes need external labels; unsupported")
            fixed = [m for m, v in resolved if not v]
            if len(set(fixed)) != len(fixed):
                raise ValueError("duplicate fixed-mass atom")
            self.index[pdg, role] = i
            pdgs.append(pdg)
            roles.append(role)
            refs.append(prop.mass_GeV)
            props.append(list(prop.encoded(schema_version=table.property_schema_version)))
            sids.append(table.encode_pdg(pdg))
            quantum.append(ledger(prop))
            all_modes.append(resolved)
            self.mode_kinds.append(kinds)
        width = max(map(len, all_modes))
        values = torch.zeros(len(all_modes), width, dtype=torch.float64)
        variable = torch.zeros_like(values, dtype=torch.bool)
        mode_valid = torch.zeros_like(variable)
        for i, modes in enumerate(all_modes):
            for j, (value, var) in enumerate(modes):
                values[i, j] = value
                variable[i, j] = var
                mode_valid[i, j] = True
        # Deterministic identity tie key, independent of entry order and momenta.
        keys = {key: rank + 1 for rank, key in enumerate(sorted(self.index))}
        for name, value in dict(
            pdg=torch.tensor(pdgs),
            role=torch.tensor(roles),
            reference_mass=torch.tensor(refs, dtype=torch.float64),
            properties=torch.tensor(props),
            species_id=torch.tensor(sids),
            quantum=torch.tensor(quantum),
            mode_value=values,
            mode_variable=variable,
            mode_valid=mode_valid,
            identity_key=torch.tensor([0] + [keys[(p, r)] for p, r in zip(pdgs[1:], roles[1:])]),
        ).items():
            self.register_buffer(name, value)
        binding = dict(entries=self.entries, registry=table.contract_dict())
        if self.nuclear_support is not None:
            self.nuclear_support.validate_catalog(self)
            binding["nuclear_support"] = self.nuclear_support.config
        self.fingerprint = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()

    @property
    def size(self):
        return len(self.entries) + 1

    def resolve(self, pdg: int, role: int = 0) -> int:
        try:
            return self.index[int(pdg), int(role)]
        except KeyError as exc:
            raise ValueError(f"unsupported full-event identity PDG={pdg}, role={role}") from exc

    def mode_values(self, classes: Tensor, W: Tensor | None = None) -> Tensor:
        values = self.mode_value[classes]
        if self.nuclear_support is not None and W is not None:
            energy = self.nuclear_support.budget_from_W(W) - self.nuclear_support.mass
            A = self.quantum[classes, 1].to(values) / 3
            floor = self.nuclear_support.mass_floor(A, energy[:, None])
            effective = (self.role[classes] == EFFECTIVE_RESIDUAL)[..., None] & self.mode_variable[
                classes
            ]
            values = torch.where(effective, torch.maximum(values, floor[..., None]), values)
        return values

    def mass_support(
        self, classes: Tensor, modes: Tensor, W: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        if bool(((classes < 0) | (classes >= self.size)).any()) or bool(
            ((modes < 0) | (modes >= self.mode_value.shape[1])).any()
        ):
            raise ValueError("invalid identity or mass-mode index")
        if not bool(self.mode_valid[classes, modes].all()):
            raise ValueError("mass mode outside identity support")
        if self.nuclear_support is not None and W is None:
            raise ValueError("nuclear mass support requires the actual event CM energy")
        return self.mode_values(classes, W).gather(-1, modes[..., None])[
            ..., 0
        ], self.mode_variable[classes, modes]


def prepare_initial(batch: dict[str, Tensor], table: SpeciesTable) -> dict[str, Tensor]:
    """Keep physical incoming rows; use explicit projectile index, never a lepton heuristic."""
    required = ("initial_pdg", "initial_p4", "initial_mask", "projectile_index")
    if any(k not in batch for k in required):
        raise ValueError(f"full-event batch requires {required}")
    p4 = batch["initial_p4"]
    active = batch["initial_mask"]
    if active.dtype != torch.bool or p4.shape != (*active.shape, 4):
        raise ValueError("initial p4 requires a matching boolean mask")
    if batch["initial_pdg"].shape != active.shape:
        raise ValueError("initial PDG/mask shape mismatch")
    geometry.initial_frame(p4, active, batch["projectile_index"])
    ids = torch.zeros_like(batch["initial_pdg"])
    props = torch.zeros(*ids.shape, table.property_dim, device=p4.device)
    masses = torch.zeros_like(ids, dtype=torch.float64)
    q = torch.zeros(*ids.shape, 5, device=p4.device, dtype=torch.long)
    for b, j in batch["initial_mask"].nonzero().tolist():
        pdg = int(batch["initial_pdg"][b, j])
        prop = physical_properties(table, pdg)
        ids[b, j] = table.encode_pdg(pdg)
        props[b, j] = torch.tensor(
            prop.encoded(schema_version=table.property_schema_version), device=p4.device
        )
        masses[b, j] = prop.mass_GeV
        q[b, j] = torch.tensor(ledger(prop), device=p4.device)
    physical = geometry.work(p4)
    expected = (masses.to(physical).square() + physical[..., 1:].square().sum(-1)).sqrt()
    shell = torch.isfinite(physical).all(-1) & (physical[..., 0] > 0)
    shell &= (expected - physical[..., 0]).abs() <= geometry.ABS_TOL + geometry.REL_TOL * physical[
        ..., 0
    ].abs()
    if not bool((~active.to(shell.device) | shell).all()):
        raise ValueError("incoming particle is nonfinite or outside declared mass shell")
    return dict(
        batch,
        initial_species_id=ids,
        initial_properties=props,
        initial_masses=masses.to(p4.device),
        initial_quantum=q.sum(1),
    )


def build_targets(
    batch: dict[str, Tensor],
    catalog: IdentityCatalog,
    capacity: int,
    *,
    generator: torch.Generator | None = None,
    randomize_identical: bool = False,
    topology_factorization: str = DEPENDENT_FIRST,
) -> dict[str, Tensor]:
    """Raw physical p4 -> explicit full endpoint -> packed coordinates.

    Unsupported identity/ambiguous semantics raises. Physical invalidity returns
    masks and reasons; the loss refuses to silently train a filtered population.
    """
    if "final_p4" not in batch:
        raise ValueError("raw final_p4 required; nominal-mass reconstruction is not lossless")
    if "was_truncated" in batch and bool(batch["was_truncated"].any()):
        raise ValueError("truncated final-state records cannot define complete endpoints")
    init = prepare_initial(batch, catalog.table)
    if catalog.nuclear_support is not None:
        catalog.nuclear_support.validate_initial(init)
    frame = geometry.initial_frame(
        init["initial_p4"], init["initial_mask"], init["projectile_index"]
    )
    device = frame["P"].device
    B = len(frame["P"])
    p4 = torch.zeros(B, capacity, 4, device=device, dtype=torch.float64)
    classes = torch.zeros(B, capacity, device=device, dtype=torch.long)
    source = torch.full_like(classes, -2)
    for b in range(B):
        active = batch["final_mask"][b].nonzero().flatten().tolist()
        rows = []
        for j in active:
            role = (
                int(batch["final_semantic_role"][b, j])
                if "final_semantic_role" in batch
                else ORDINARY
            )
            rows.append(
                (
                    catalog.resolve(int(batch["final_pdg"][b, j]), role),
                    geometry.work(batch["final_p4"])[b, j],
                    j,
                )
            )
        if bool(batch.get("remnant_present", torch.zeros(B, dtype=torch.bool))[b]):
            if any(int(catalog.role[c]) != ORDINARY for c, _, _ in rows):
                raise ValueError("duplicate explicit and separate residual")
            if "remnant_semantic_role" not in batch:
                raise ValueError("separate residual requires explicit remnant_semantic_role")
            for key in ("remnant_valid_AZ", "remnant_valid_closure"):
                if key not in batch or not bool(batch[key][b]):
                    raise ValueError(f"residual lacks valid {key}")
            A, Z = int(batch["remnant_A"][b]), int(batch["remnant_Z"][b])
            pdg = (2212 if Z == 1 else 2112) if A == 1 else ion_pdg_code_from_AZ(A, Z)
            c = catalog.resolve(pdg, int(batch["remnant_semantic_role"][b]))
            emitted = sum(
                (p for _, p, _ in rows), torch.zeros(4, device=device, dtype=torch.float64)
            )
            residual = frame["P"][b] - emitted
            if "remnant_p3" in batch and not torch.allclose(
                residual[1:], geometry.work(batch["remnant_p3"])[b], atol=2e-6, rtol=2e-6
            ):
                raise ValueError("stored residual momentum disagrees with external closure")
            rows.append((c, residual, -1))
        if not rows or len(rows) > capacity:
            raise ValueError("empty or over-capacity full endpoint; no truncation")
        for j, (c, p, original) in enumerate(rows):
            classes[b, j] = c
            p4[b, j] = p
            source[b, j] = original
    if topology_factorization not in {DEPENDENT_FIRST, COMPLETE_FIRST}:
        raise ValueError("unknown topology factorization")
    mask = classes > 0
    cm = boost_to_rest_frame(p4, frame["P"]).p4
    topology_classes = None
    topology_order = None
    if topology_factorization == COMPLETE_FIRST:
        realized_mass = (cm[..., 0].square() - cm[..., 1:].square().sum(-1)).clamp_min(0).sqrt()
        topology_order = geometry.output_order(
            cm, realized_mass, mask, catalog.identity_key[classes]
        )
        topology_classes = geometry.gather_slots(classes, topology_order)
        # Same representative at training and generation; no momentum-dependent
        # decision is required once the completed identity sequence is given.
        _, packing_order = pack_complete_topology(topology_classes, catalog)
        order = geometry.gather_slots(topology_order, packing_order)
    else:
        order = geometry.canonical_order(
            cm,
            mask,
            catalog.reference_mass[classes],
            catalog.identity_key[classes],
            generator=generator,
            randomize_identical=randomize_identical,
        )
    p4, classes, source = (geometry.gather_slots(t, order) for t in (p4, classes, source))
    modes = torch.zeros_like(classes)
    for b, j in mask.nonzero().tolist():
        c = int(classes[b, j])
        available = catalog.mode_valid[c].nonzero().flatten().tolist()
        source_slot = int(source[b, j])
        declared = None
        if source_slot >= 0 and "final_mass_mode" in batch:
            declared = int(batch["final_mass_mode"][b, source_slot])
        elif source_slot == -1 and "remnant_mass_mode" in batch:
            declared = int(batch["remnant_mass_mode"][b])
        if declared is not None:
            if declared not in available:
                raise ValueError("declared mass mode outside identity support")
            modes[b, j] = declared
            continue
        # Fixed ordinary species are validated by energy, avoiding unstable
        # small-mass subtraction from stored float32 lepton four-vectors.
        fixed = [k for k in available if not bool(catalog.mode_variable[c, k])]
        if len(available) == 1 and fixed:
            modes[b, j] = fixed[0]
            continue
        energy = p4[b, j, 0]
        momentum2 = p4[b, j, 1:].square().sum()
        atoms = [
            k
            for k in fixed
            if abs(float((catalog.mode_value[c, k].square() + momentum2).sqrt() - energy))
            <= geometry.ABS_TOL + geometry.REL_TOL * abs(float(energy))
        ]
        if len(atoms) > 1:
            raise ValueError("ambiguous discrete mass assignment")
        continuous = [k for k in available if bool(catalog.mode_variable[c, k])]
        if atoms:
            modes[b, j] = atoms[0]
        elif continuous:
            modes[b, j] = continuous[0]
        else:
            raise ValueError("truth mass outside declared discrete support")
    fixed, variable = catalog.mass_support(classes, modes, frame["W"])
    target = geometry.encode(p4, fixed, fixed, variable, mask, frame["P"], frame["basis"])
    qvalid = (catalog.quantum[classes].sum(1) == init["initial_quantum"].to(device)).all(1)
    residual_valid = (catalog.role[classes] != ORDINARY).sum(1) <= 1
    target["valid"] &= frame["valid"] & qvalid & residual_valid
    if catalog.nuclear_support is not None:
        support_valid, margin = catalog.nuclear_support.endpoint(p4, classes, catalog)
        target["nuclear_support_valid"] = support_valid
        target["nuclear_energy_margin_GeV"] = margin
        target["valid"] &= support_valid
    emission = torch.zeros(B, capacity + 1, device=device, dtype=torch.long)
    emission_mask = torch.zeros_like(emission, dtype=torch.bool)
    for b in range(B):
        n = int(mask[b].sum())
        if topology_classes is not None:
            emission[b, :n] = topology_classes[b, :n]
        else:
            emission[b, 0] = classes[b, n - 1]
            emission[b, 1:n] = classes[b, : n - 1]
        emission_mask[b, : n + 1] = True  # EOS supervised once
    return dict(
        target,
        classes=classes,
        modes=modes,
        slot_mask=mask,
        fixed_mass=fixed,
        mass_lower=fixed,
        variable=variable,
        source_index=source,
        source_order=order,
        emission=emission,
        emission_mask=emission_mask,
        emission_to_packed=(
            packing_order
            if topology_classes is not None
            else torch.stack(
                [
                    torch.tensor(
                        list(range(1, int(m.sum()))) + [0] + list(range(int(m.sum()), capacity)),
                        device=device,
                    )
                    for m in mask
                ]
            )
        ),
        P=frame["P"],
        W=frame["W"],
        basis=frame["basis"],
        ledger_valid=qvalid,
        p4=p4,
    )
