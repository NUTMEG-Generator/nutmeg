from __future__ import annotations

import pytest
import torch

from nutmeg.data.ordered_cm_phase_space import lookup_remnant_ground_mass
from nutmeg.data.remnant import (
    ground_state_nuclear_mass,
    load_ame2020_nuclear_masses,
)
from nutmeg.physics.constants import APPROX_NUCLEON_MASS_GEV, NEUTRON_MASS_GEV, PROTON_MASS_GEV
from nutmeg.physics.nuclear import load_ame2020_extrapolated_az


def test_ame2020_and_extrapolated_nuclear_masses_load_cleanly() -> None:
    masses = load_ame2020_nuclear_masses()
    extrap = load_ame2020_extrapolated_az()
    assert len(masses) > 3500
    assert len(extrap) == 177
    assert (40, 18) in masses
    assert ground_state_nuclear_mass(1, 1) == pytest.approx(PROTON_MASS_GEV)
    assert ground_state_nuclear_mass(1, 0) == pytest.approx(NEUTRON_MASS_GEV)
    assert ground_state_nuclear_mass(40, 18) == pytest.approx(37.2155, rel=1e-4)

    sample_extrap_az = next(iter(extrap))
    assert ground_state_nuclear_mass(*sample_extrap_az) > 0.0
    assert ground_state_nuclear_mass(500, 200, allow_approximation=True) == pytest.approx(
        500.0 * APPROX_NUCLEON_MASS_GEV
    )


def test_lookup_remnant_ground_mass_vectorized_torch_parity() -> None:
    rem_A = torch.tensor([40, 39, 12, 1, 1, 0], dtype=torch.int64)
    rem_Z = torch.tensor([18, 17, 6, 1, 0, 0], dtype=torch.int64)
    lookup = lookup_remnant_ground_mass(
        rem_A,
        rem_Z,
        allow_approximation=True,
        dtype=torch.float64,
    )
    masses = lookup.ground_mass_GeV
    assert masses[0].item() == pytest.approx(ground_state_nuclear_mass(40, 18), abs=1e-12)
    assert masses[1].item() == pytest.approx(ground_state_nuclear_mass(39, 17), abs=1e-12)
    assert masses[2].item() == pytest.approx(ground_state_nuclear_mass(12, 6), abs=1e-12)
    assert masses[3].item() == pytest.approx(PROTON_MASS_GEV, abs=1e-12)
    assert masses[4].item() == pytest.approx(NEUTRON_MASS_GEV, abs=1e-12)
    assert masses[5].item() == 0.0
    assert lookup.present.tolist() == [True, True, True, True, True, False]
    assert lookup.approximated.tolist() == [False, False, False, False, False, False]
