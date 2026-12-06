"""Experimental vectorized cache adapter; the scalar CPU reference is unchanged.

Metadata, tie ordering and discrete mass assignment use CPU FP64. Only the
existing dense encode/decode kernels are offloaded. Instances persist across
blocks, so immutable physical properties and CUDA context are reused.
"""

from __future__ import annotations

import time
from collections import Counter

import torch

from . import full_event_cm_phase_space as geometry
from .full_event_cm_targets import (
    COMPLETE_FIRST,
    DEPENDENT_FIRST,
    ORDINARY,
    ledger,
    physical_properties,
)
from .nuclear_pdg import ion_pdg_code_from_AZ
from .ordered_cm_phase_space import boost_to_rest_frame

VERSION = "vectorized_cpu_metadata_fp64_geometry_v1"


def stable_order(p4, masses, mask, keys):
    """Stable lexicographic order, including the reference's structural N=2 tie."""
    n = mask.sum(1)
    magnitude = p4[..., 1:].norm(dim=-1)
    magnitude = torch.where(n[:, None] == 2, 0.0, magnitude)
    order = torch.arange(mask.shape[1]).expand_as(keys)
    # Least significant first. Padding preserves source order, regardless of
    # its unused p4/property values.
    for value, descending in ((keys, False), (masses, True), (magnitude, True)):
        value = value.masked_fill(~mask, 0)
        rank = torch.argsort(value.gather(1, order), dim=1, descending=descending, stable=True)
        order = order.gather(1, rank)
    return order.gather(1, torch.argsort((~mask).gather(1, order).long(), dim=1, stable=True))


def pack_order(classes, catalog):
    """First maximal (reference mass, identity key) is the dependent slot."""
    mask = classes > 0
    ref = catalog.reference_mass[classes].masked_fill(~mask, -torch.inf)
    largest = ref == ref.max(1, keepdim=True).values
    key = catalog.identity_key[classes].masked_fill(~largest | ~mask, -1)
    dep = key.argmax(1)
    index = torch.arange(classes.shape[1]).expand_as(classes)
    category = torch.where(~mask, 2, (index == dep[:, None]).long())
    return torch.argsort(category, dim=1, stable=True)


class TargetPreparer:
    def __init__(self, catalog, capacity, topology_factorization=COMPLETE_FIRST, device="cpu"):
        if catalog.pdg.device.type != "cpu":
            raise ValueError("preparation metadata catalog must remain on CPU")
        if topology_factorization not in (COMPLETE_FIRST, DEPENDENT_FIRST):
            raise ValueError("unknown topology factorization")
        self.catalog, self.capacity = catalog, capacity
        self.factorization = topology_factorization
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("preparation geometry requires CPU or CUDA FP64")
        self.properties = {}
        self.remnants = {}
        self.timings = Counter()
        encoded = catalog.pdg * 3 + catalog.role
        self.identity_keys, self.identity_classes = encoded.sort()

    def prepare_initial(self, batch, table=None):
        table = self.catalog.table
        required = ("initial_pdg", "initial_p4", "initial_mask", "projectile_index")
        if any(k not in batch for k in required):
            raise ValueError(f"full-event batch requires {required}")
        p4, active, pdg = (batch["initial_p4"], batch["initial_mask"], batch["initial_pdg"])
        if p4.device.type != "cpu":
            raise ValueError("raw preparation batch must be on CPU")
        if active.dtype != torch.bool or p4.shape != (*active.shape, 4):
            raise ValueError("initial p4 requires a matching boolean mask")
        if pdg.shape != active.shape:
            raise ValueError("initial PDG/mask shape mismatch")
        geometry.initial_frame(p4, active, batch["projectile_index"])
        unique, inverse = torch.unique(pdg[active], sorted=True, return_inverse=True)
        for p in unique.tolist():
            if p not in self.properties:
                prop = physical_properties(table, p)
                self.properties[p] = (
                    table.encode_pdg(p),
                    prop.encoded(schema_version=table.property_schema_version),
                    prop.mass_GeV,
                    ledger(prop),
                )
        rows = [self.properties[p] for p in unique.tolist()]
        ids = torch.zeros_like(pdg)
        props = torch.zeros(*pdg.shape, table.property_dim)
        masses = torch.zeros_like(pdg, dtype=torch.float64)
        q = torch.zeros(*pdg.shape, 5, dtype=torch.long)
        if rows:
            ids[active] = torch.tensor([r[0] for r in rows])[inverse]
            props[active] = torch.tensor([r[1] for r in rows])[inverse]
            masses[active] = torch.tensor([r[2] for r in rows], dtype=torch.float64)[inverse]
            q[active] = torch.tensor([r[3] for r in rows])[inverse]
        physical = geometry.work(p4)
        expected = (masses.square() + physical[..., 1:].square().sum(-1)).sqrt()
        shell = torch.isfinite(physical).all(-1) & (physical[..., 0] > 0)
        shell &= (expected - physical[..., 0]).abs() <= (
            geometry.ABS_TOL + geometry.REL_TOL * physical[..., 0].abs()
        )
        if not bool((~active | shell).all()):
            raise ValueError("incoming particle is nonfinite or outside declared mass shell")
        return dict(
            batch,
            initial_species_id=ids,
            initial_properties=props,
            initial_masses=masses,
            initial_quantum=q.sum(1),
        )

    def resolve(self, pdg, role):
        if bool(((role < 0) | (role > 2)).any()):
            raise ValueError("unsupported full-event identity semantic role")
        key = pdg.long() * 3 + role.long()
        at = torch.searchsorted(self.identity_keys, key).clamp_max(len(self.identity_keys) - 1)
        valid = (self.identity_keys[at] == key) & (self.identity_classes[at] != 0)
        if not bool(valid.all()):
            i = (~valid).nonzero()[0]
            raise ValueError(
                f"unsupported full-event identity PDG={int(pdg[tuple(i)])}, "
                f"role={int(role[tuple(i)])}"
            )
        return self.identity_classes[at]

    def build_targets(
        self,
        batch,
        catalog=None,
        capacity=None,
        *,
        topology_factorization=None,
        randomize_identical=False,
        generator=None,
    ):
        begin = time.perf_counter()
        if randomize_identical:
            raise ValueError("cache preparation requires deterministic identical-particle ordering")
        if catalog is not None and catalog is not self.catalog:
            raise ValueError("preparation catalog changed; construct a new adapter")
        if capacity is not None and capacity != self.capacity:
            raise ValueError("preparation capacity changed")
        if topology_factorization is not None and topology_factorization != self.factorization:
            raise ValueError("preparation topology factorization changed")
        if "final_p4" not in batch:
            raise ValueError("raw final_p4 required; nominal-mass reconstruction is not lossless")
        if "was_truncated" in batch and bool(batch["was_truncated"].any()):
            raise ValueError("truncated final-state records cannot define complete endpoints")
        c = self.catalog
        init = self.prepare_initial(batch)
        if c.nuclear_support is not None:
            c.nuclear_support.validate_initial(init)
        frame = geometry.initial_frame(
            init["initial_p4"], init["initial_mask"], init["projectile_index"]
        )
        B, capacity = len(frame["P"]), self.capacity
        active = batch["final_mask"]
        final = geometry.work(batch["final_p4"])
        present = batch.get("remnant_present", torch.zeros(B, dtype=torch.bool))
        nfinal = active.sum(1)
        count = nfinal + present
        if bool(((count == 0) | (count > capacity)).any()):
            raise ValueError("empty or over-capacity full endpoint; no truncation")
        p4 = torch.zeros(B, capacity, 4, dtype=torch.float64)
        classes = torch.zeros(B, capacity, dtype=torch.long)
        source = torch.full_like(classes, -2)
        roles = batch.get("final_semantic_role", torch.zeros_like(batch["final_pdg"]))
        row, old = active.nonzero(as_tuple=True)
        slot = active.long().cumsum(1)[row, old] - 1
        classes[row, slot] = self.resolve(batch["final_pdg"][row, old], roles[row, old])
        p4[row, slot], source[row, slot] = final[row, old], old
        if bool(present.any()):
            if bool((present & ((roles != ORDINARY) & active).any(1)).any()):
                raise ValueError("duplicate explicit and separate residual")
            if "remnant_semantic_role" not in batch:
                raise ValueError("separate residual requires explicit remnant_semantic_role")
            for key in ("remnant_valid_AZ", "remnant_valid_closure"):
                if key not in batch or not bool(batch[key][present].all()):
                    raise ValueError(f"residual lacks valid {key}")
            az = torch.stack((batch["remnant_A"][present], batch["remnant_Z"][present]), 1)
            unique, inverse = torch.unique(az, dim=0, return_inverse=True)
            for A, Z in unique.tolist():
                if (A, Z) not in self.remnants:
                    self.remnants[A, Z] = (
                        (2212 if Z == 1 else 2112) if A == 1 else ion_pdg_code_from_AZ(A, Z)
                    )
            pdg = torch.tensor([self.remnants[A, Z] for A, Z in unique.tolist()])[inverse]
            remclass = self.resolve(pdg, batch["remnant_semantic_role"][present])
            # Same left-to-right addition as Python sum in the reference. A
            # reduction tree would change residual mass atom decisions at ties.
            emitted = torch.zeros(B, 4, dtype=torch.float64)
            for j in range(active.shape[1]):
                emitted = emitted + final[:, j].masked_fill(~active[:, j, None], 0)
            residual = frame["P"] - emitted
            if "remnant_p3" in batch and not torch.allclose(
                residual[present, 1:],
                geometry.work(batch["remnant_p3"])[present],
                atol=2e-6,
                rtol=2e-6,
            ):
                raise ValueError("stored residual momentum disagrees with external closure")
            row = present.nonzero().flatten()
            classes[row, nfinal[row]] = remclass
            p4[row, nfinal[row]], source[row, nfinal[row]] = residual[row], -1
        mask = classes > 0
        cm = boost_to_rest_frame(p4, frame["P"]).p4
        realized = (cm[..., 0].square() - cm[..., 1:].square().sum(-1)).clamp_min(0).sqrt()
        # Python's NaN ordering is not a total order. Preserve its exact legacy
        # behavior for such invalid records; they remain in the all-row audit.
        if not bool(torch.isfinite(cm).all()):
            from .full_event_cm_targets import build_targets

            return build_targets(batch, c, capacity, topology_factorization=self.factorization)
        if self.factorization == COMPLETE_FIRST:
            topology_order = stable_order(cm, realized, mask, c.identity_key[classes])
            topology_classes = geometry.gather_slots(classes, topology_order)
            packing = pack_order(topology_classes, c)
            order = topology_order.gather(1, packing)
        else:
            # Historical path is retained, including its distinct N=2 rule.
            order = geometry.canonical_order(
                cm, mask, c.reference_mass[classes], c.identity_key[classes]
            )
            topology_classes = None
        p4, classes, source = (geometry.gather_slots(t, order) for t in (p4, classes, source))
        valid_modes = c.mode_valid[classes]
        variable_modes = c.mode_variable[classes]
        fixed_modes = valid_modes & ~variable_modes
        energy = p4[..., 0]
        momentum2 = p4[..., 1:].square().sum(-1)
        difference = (c.mode_value[classes].square() + momentum2[..., None]).sqrt() - energy[
            ..., None
        ]
        atoms = fixed_modes & (
            difference.abs() <= (geometry.ABS_TOL + geometry.REL_TOL * energy.abs())[..., None]
        )
        single = (valid_modes.sum(-1) == 1) & fixed_modes.any(-1)
        declared = torch.full_like(classes, -1)
        has_declared = torch.zeros_like(mask)
        if "final_mass_mode" in batch:
            has_declared |= source >= 0
            declared = torch.where(
                source >= 0,
                batch["final_mass_mode"].gather(
                    1, source.clamp(0, batch["final_mass_mode"].shape[1] - 1)
                ),
                declared,
            )
        if "remnant_mass_mode" in batch:
            has_declared |= source == -1
            declared = torch.where(source == -1, batch["remnant_mass_mode"][:, None], declared)
        safe_declared = declared.clamp(0, valid_modes.shape[-1] - 1)
        declared_valid = (
            (declared >= 0)
            & (declared < valid_modes.shape[-1])
            & valid_modes.gather(2, safe_declared[..., None])[..., 0]
        )
        if bool((mask & has_declared & ~declared_valid).any()):
            raise ValueError("declared mass mode outside identity support")
        infer = mask & ~has_declared & ~single
        if bool((infer & (atoms.sum(-1) > 1)).any()):
            raise ValueError("ambiguous discrete mass assignment")
        continuous = valid_modes & variable_modes
        if bool((infer & ~atoms.any(-1) & ~continuous.any(-1)).any()):
            raise ValueError("truth mass outside declared discrete support")
        modes = torch.where(atoms.any(-1), atoms.long().argmax(-1), continuous.long().argmax(-1))
        modes = torch.where(single, fixed_modes.long().argmax(-1), modes)
        modes = torch.where(has_declared, declared, modes).masked_fill(~mask, 0)
        fixed, variable = c.mass_support(classes, modes, frame["W"])
        args = (p4, fixed, fixed, variable, mask, frame["P"], frame["basis"])
        self.timings["metadata_seconds"] += time.perf_counter() - begin
        target = self.geometry_call("encode", args)
        begin = time.perf_counter()
        qvalid = (c.quantum[classes].sum(1) == init["initial_quantum"]).all(1)
        residual_valid = (c.role[classes] != ORDINARY).sum(1) <= 1
        target["valid"] &= frame["valid"] & qvalid & residual_valid
        if c.nuclear_support is not None:
            ok, margin = c.nuclear_support.endpoint(p4, classes, c)
            target.update(nuclear_support_valid=ok, nuclear_energy_margin_GeV=margin)
            target["valid"] &= ok
        index = torch.arange(capacity)[None].expand(B, -1)
        emission = torch.zeros(B, capacity + 1, dtype=torch.long)
        if topology_classes is not None:
            emission[:, :capacity] = topology_classes
        else:
            source_slot = torch.where(index == 0, count[:, None] - 1, index - 1).clamp_min(0)
            emission[:, :capacity] = classes.gather(1, source_slot).masked_fill(~mask, 0)
            packing = torch.where(
                index < count[:, None] - 1,
                index + 1,
                torch.where(index == count[:, None] - 1, 0, index),
            )
        result = dict(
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
            emission_mask=torch.arange(capacity + 1)[None] <= count[:, None],
            emission_to_packed=packing,
            P=frame["P"],
            W=frame["W"],
            basis=frame["basis"],
            ledger_valid=qvalid,
            p4=p4,
        )
        self.timings["metadata_seconds"] += time.perf_counter() - begin
        return result

    def geometry_call(self, name, args):
        def sync():
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)

        sync()
        begin = time.perf_counter()
        transferred = [t.to(self.device) for t in args]
        sync()
        self.timings[name + "_host_to_device_seconds"] += time.perf_counter() - begin
        begin = time.perf_counter()
        result = getattr(geometry, name)(*transferred)
        sync()
        self.timings[name + "_kernel_seconds"] += time.perf_counter() - begin
        begin = time.perf_counter()
        result = {k: v.cpu() for k, v in result.items()}
        sync()
        self.timings[name + "_device_to_host_seconds"] += time.perf_counter() - begin
        return result

    def decode(self, target):
        args = [
            target[k]
            for k in (
                "radial",
                "direction",
                "mass_coordinate",
                "fixed_mass",
                "mass_lower",
                "variable",
                "slot_mask",
                "P",
                "basis",
            )
        ]
        return self.geometry_call("decode", args)
