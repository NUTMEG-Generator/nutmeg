from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Mapping

if TYPE_CHECKING:
    import torch

from .nuclear_pdg import ion_pdg_code_to_AZ
from .vocab import (
    SpeciesProperties,
    SpeciesTable,
    default_species_table,
    make_dynamic_nucleus_properties,
)

AME2020_NUCLEAR_MASS_PATH = (
    Path(__file__).resolve().parent / "reference" / "ame2020" / "nuclear_masses_ame2020.json"
)

FALLBACK_NUCLEAR_MASSES: dict[tuple[int, int], float] = {
    (1, 1): 0.9382720745342353,
    (1, 0): 0.9395654204788153,
    (12, 6): 11.17486323534,
    (16, 8): 14.895080644952127,
    (39, 17): 36.28978279356098,
    (39, 18): 36.28582981771221,
    (40, 18): 37.21552621572881,
}


@dataclass(frozen=True)
class RemnantTarget:
    present: bool
    A: int
    Z: int
    N: int
    ground_mass: float
    p3: torch.Tensor
    excitation: float
    valid_AZ: bool
    valid_closure: bool


def nuclear_mass_key(A: int, Z: int) -> str:
    return f"A={int(A)},Z={int(Z)}"


def parse_nuclear_mass_key(key: str) -> tuple[int, int]:
    parts = dict(part.strip().split("=", maxsplit=1) for part in key.split(","))
    return int(parts["A"]), int(parts["Z"])


@lru_cache(maxsize=None)
def load_ame2020_nuclear_masses(path: str | Path | None = None) -> dict[tuple[int, int], float]:
    source = Path(path) if path is not None else AME2020_NUCLEAR_MASS_PATH
    with source.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    records = payload.get("records", payload)
    masses: dict[tuple[int, int], float] = {}
    for key, record in records.items():
        A, Z = parse_nuclear_mass_key(str(key))
        masses[(A, Z)] = float(record.get("nuclear_mass_GeV", record.get("mass_GeV")))
    return masses


def default_nuclear_masses() -> dict[tuple[int, int], float]:
    try:
        return load_ame2020_nuclear_masses()
    except (FileNotFoundError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return dict(FALLBACK_NUCLEAR_MASSES)


DEFAULT_NUCLEAR_MASSES: dict[tuple[int, int], float] = default_nuclear_masses()


def nuclear_masses_to_json(masses: Mapping[tuple[int, int], float] | None = None) -> dict[str, dict[str, object]]:
    masses = default_nuclear_masses() if masses is None else masses
    return {
        nuclear_mass_key(A, Z): {"mass_GeV": float(mass), "source": "AME2020 nuclear mass table"}
        for (A, Z), mass in masses.items()
    }


def ground_state_nuclear_mass(
    A: int,
    Z: int,
    masses: Mapping[tuple[int, int], float] | None = None,
    allow_approximation: bool = False,
) -> float:
    masses = default_nuclear_masses() if masses is None else masses
    key = (int(A), int(Z))
    if key in masses:
        return float(masses[key])
    if allow_approximation:
        return 0.9315 * float(A)
    raise KeyError(f"missing nuclear mass for {nuclear_mass_key(A, Z)}")


def dynamic_nucleus_properties(A: int, Z: int, mass_GeV: float) -> SpeciesProperties:
    return make_dynamic_nucleus_properties(A, Z, mass_GeV)


def _sum_property(
    species_ids: torch.Tensor,
    mask: torch.Tensor,
    table: SpeciesTable,
    field: str,
    pdgs: torch.Tensor | None = None,
) -> float:
    total = 0.0
    flat_pdgs = None if pdgs is None else pdgs.reshape(-1).tolist()
    for idx, (species_id, keep) in enumerate(zip(species_ids.reshape(-1).tolist(), mask.reshape(-1).tolist())):
        if not keep:
            continue
        if flat_pdgs is not None and field in {"baryon_number", "charge_e"}:
            pdg = int(flat_pdgs[idx])
            az = ion_pdg_code_to_AZ(pdg)
            if az is not None:
                A, Z = az
                sign = -1.0 if pdg < 0 else 1.0
                total += sign * float(A if field == "baryon_number" else Z)
                continue
        total += float(getattr(table.properties_for_id(int(species_id)), field))
    return total


def derive_remnant_target(
    initial_species_id: torch.Tensor,
    initial_p4: torch.Tensor,
    initial_mask: torch.Tensor,
    final_species_id: torch.Tensor,
    final_p3: torch.Tensor,
    final_mask: torch.Tensor,
    species_table: SpeciesTable | None = None,
    nuclear_masses: Mapping[tuple[int, int], float] | None = None,
    allow_mass_approximation: bool = False,
    tolerance: float = 1.0e-5,
    initial_pdg: torch.Tensor | None = None,
    final_pdg: torch.Tensor | None = None,
) -> RemnantTarget:
    import torch

    def p4_from_p3_mass(p3: torch.Tensor, mass: torch.Tensor) -> torch.Tensor:
        e = torch.sqrt(torch.clamp((p3 * p3).sum(dim=-1, keepdim=True) + mass.unsqueeze(-1) ** 2, min=0.0))
        return torch.cat([e, p3], dim=-1)

    table = species_table or default_species_table()
    A_in = _sum_property(initial_species_id, initial_mask, table, "baryon_number", initial_pdg)
    Z_in = _sum_property(initial_species_id, initial_mask, table, "charge_e", initial_pdg)
    A_emit = _sum_property(final_species_id, final_mask, table, "baryon_number", final_pdg)
    Z_emit = _sum_property(final_species_id, final_mask, table, "charge_e", final_pdg)
    A = int(round(A_in - A_emit))
    Z = int(round(Z_in - Z_emit))
    N = A - Z
    valid_AZ = A >= 0 and Z >= 0 and Z <= A
    present = bool(valid_AZ and A > 0)
    p3_zero = torch.zeros(3, dtype=torch.float32)
    if not present:
        return RemnantTarget(False, max(A, 0), max(Z, 0), max(N, 0), 0.0, p3_zero, 0.0, valid_AZ, valid_AZ)

    final_masses = []
    flat_final_pdgs = None if final_pdg is None else final_pdg.reshape(-1).tolist()
    for idx, species_id in enumerate(final_species_id.reshape(-1).tolist()):
        mass = table.properties_for_id(int(species_id)).mass_GeV
        if flat_final_pdgs is not None:
            az = ion_pdg_code_to_AZ(int(flat_final_pdgs[idx]))
            if az is not None:
                A_final, Z_final = az
                try:
                    mass = ground_state_nuclear_mass(A_final, Z_final, nuclear_masses, allow_mass_approximation)
                except KeyError:
                    mass = 0.0
        final_masses.append(mass)
    masses_t = torch.tensor(final_masses, dtype=final_p3.dtype, device=final_p3.device).reshape(final_species_id.shape)
    final_p4 = p4_from_p3_mass(final_p3, masses_t)
    mask_f = final_mask.to(dtype=final_p4.dtype).unsqueeze(-1)
    p_in = (initial_p4 * initial_mask.to(dtype=initial_p4.dtype).unsqueeze(-1)).sum(dim=0)
    p_emit = (final_p4 * mask_f).sum(dim=0)
    p_remnant = p_in - p_emit
    remnant_p3 = p_remnant[1:].detach().to(dtype=torch.float32)
    m2 = float(p_remnant[0] ** 2 - (p_remnant[1:] ** 2).sum())
    valid_closure = bool(m2 >= -tolerance and float(p_remnant[0]) >= -tolerance)
    M = max(m2, 0.0) ** 0.5
    M0 = ground_state_nuclear_mass(A, Z, nuclear_masses, allow_mass_approximation)
    excitation = max(M - M0, 0.0)
    return RemnantTarget(present, A, Z, N, M0, remnant_p3, excitation, valid_AZ, valid_closure)
