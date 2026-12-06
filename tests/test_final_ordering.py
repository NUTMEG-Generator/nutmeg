from __future__ import annotations

import torch

from nutmeg.data.ordering import (
    sort_final_particles_momentum_desc_batch,
    sort_final_particles_momentum_desc_event,
)


def test_final_ordering_sorts_active_event_fields_and_keeps_padding():
    event = {
        "final_species_id": torch.tensor([10, 20, 30, 0, 0]),
        "final_class_id": torch.tensor([1, 2, 3, 0, 0]),
        "final_pdg": torch.tensor([100, 200, 300, 0, 0]),
        "final_properties": torch.arange(10, dtype=torch.float32).view(5, 2),
        "final_p3": torch.tensor([[1.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 3.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        "final_p3_feat": torch.tensor([[1.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 3.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        "final_mask": torch.tensor([True, True, True, False, False]),
    }

    out = sort_final_particles_momentum_desc_event(event)

    assert out["final_species_id"].tolist() == [20, 30, 10, 0, 0]
    assert out["final_class_id"].tolist() == [2, 3, 1, 0, 0]
    assert out["final_pdg"].tolist() == [200, 300, 100, 0, 0]
    assert out["final_properties"][:3, 0].tolist() == [2.0, 4.0, 0.0]
    assert out["final_mask"].tolist() == [True, True, True, False, False]


def test_final_ordering_handles_empty_and_full_batch_rows():
    batch = {
        "final_species_id": torch.tensor([[1, 2, 3], [4, 5, 6], [0, 0, 0]]),
        "final_class_id": torch.tensor([[1, 2, 3], [4, 5, 6], [0, 0, 0]]),
        "final_pdg": torch.tensor([[10, 20, 30], [40, 50, 60], [0, 0, 0]]),
        "final_properties": torch.arange(18, dtype=torch.float32).view(3, 3, 2),
        "final_p3": torch.tensor(
            [
                [[1.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 3.0]],
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.0], [9.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            ]
        ),
        "final_p3_feat": torch.zeros(3, 3, 3),
        "final_mask": torch.tensor([[True, True, True], [True, True, True], [False, False, False]]),
    }

    out = sort_final_particles_momentum_desc_batch(batch)

    assert out["final_pdg"][0].tolist() == [20, 30, 10]
    assert out["final_pdg"][1].tolist() == [60, 40, 50]
    assert out["final_pdg"][2].tolist() == [0, 0, 0]
    assert out["final_mask"].tolist() == [[True, True, True], [True, True, True], [False, False, False]]
