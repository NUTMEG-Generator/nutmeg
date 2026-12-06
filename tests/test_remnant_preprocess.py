from __future__ import annotations

import torch

from nutmeg.data.remnant import derive_remnant_target, ground_state_nuclear_mass
from nutmeg.data.vocab import default_species_table


def p4_from_p3_mass(p3: torch.Tensor, mass: torch.Tensor) -> torch.Tensor:
    energy = torch.sqrt(torch.clamp((p3 * p3).sum(dim=-1, keepdim=True) + mass.unsqueeze(-1) ** 2, min=0.0))
    return torch.cat([energy, p3], dim=-1)


def test_toy_closed_event_derives_expected_remnant_az():
    table = default_species_table()
    nu = table.encode_name("nu_mu")
    ar = table.encode_name("Ar40")
    mu = table.encode_name("mu-")
    proton = table.encode_name("p")
    initial_species = torch.tensor([nu, ar])
    initial_p4 = torch.tensor([[3.0, 0.0, 0.0, 3.0], [37.26, 0.0, 0.0, 0.0]])
    final_species = torch.tensor([mu, proton])
    final_p3 = torch.tensor([[0.0, 0.0, 1.0], [0.1, 0.0, 0.2]])
    target = derive_remnant_target(
        initial_species,
        initial_p4,
        torch.ones(2, dtype=torch.bool),
        final_species,
        final_p3,
        torch.ones(2, dtype=torch.bool),
        table,
        allow_mass_approximation=True,
    )
    assert target.present
    assert target.A == 39
    assert target.Z == 18
    assert torch.allclose(target.p3, initial_p4.sum(dim=0)[1:] - p4_from_p3_mass(final_p3, torch.tensor([0.105658, 0.938272])).sum(dim=0)[1:])
    assert target.excitation >= 0


def test_invalid_az_cases_are_flagged():
    table = default_species_table()
    initial_species = torch.tensor([table.encode_name("nu_mu")])
    initial_p4 = torch.tensor([[3.0, 0.0, 0.0, 3.0]])
    final_species = torch.tensor([table.encode_name("p")])
    final_p3 = torch.tensor([[0.1, 0.0, 0.2]])
    target = derive_remnant_target(
        initial_species,
        initial_p4,
        torch.ones(1, dtype=torch.bool),
        final_species,
        final_p3,
        torch.ones(1, dtype=torch.bool),
        table,
        allow_mass_approximation=True,
    )
    assert not target.present
    assert not target.valid_AZ


def test_below_ground_missing_mass_does_not_invalidate_closure():
    table = default_species_table()
    electron = table.encode_name("e-")
    ar = table.encode_name("Ar40")
    proton = table.encode_name("p")
    initial_species = torch.tensor([electron, ar])
    initial_p4 = torch.tensor([[1.0, 0.0, 0.0, 1.0], [ground_state_nuclear_mass(40, 18), 0.0, 0.0, 0.0]])
    final_species = torch.tensor([electron, proton])
    final_p3 = torch.tensor([[0.0, 0.0, 0.2], [0.0, 0.0, 1.84]])
    target = derive_remnant_target(
        initial_species,
        initial_p4,
        torch.ones(2, dtype=torch.bool),
        final_species,
        final_p3,
        torch.ones(2, dtype=torch.bool),
        table,
        allow_mass_approximation=True,
    )
    assert target.present
    assert target.A == 39
    assert target.Z == 17
    assert target.ground_mass > 36.0
    assert target.excitation == 0.0
    assert target.valid_closure
