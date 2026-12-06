"""Shared pytest fixtures for the NUTMEG test suite."""
from __future__ import annotations

import pytest

from nutmeg.data.vocab import default_allowed_final_species, default_species_table


@pytest.fixture()
def species_table():
    return default_species_table()


@pytest.fixture()
def allowed_final(species_table):
    return default_allowed_final_species(species_table)


@pytest.fixture()
def vocab_sizes(species_table, allowed_final):
    return {"species": species_table.size, "allowed_final": allowed_final.size}
