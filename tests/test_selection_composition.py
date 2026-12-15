from __future__ import annotations

import h5py
import numpy as np
import pytest

from nutmeg.data.selection import (
    SELECTION_ATTR,
    SELECTION_KEYS,
    SelectionObservableID,
    SelectionSubjectKindID,
    canonical_selection_json,
    h5_has_per_event_selection,
    h5_selection_signature,
    normalize_conditions,
    selection_enabled,
    selection_max_constraints,
    selection_tensors_equal,
    selection_tensors_from_conditions,
)
from nutmeg.data.vocab import default_species_table


def _q2_and_theta_payload() -> dict:
    return {
        "conditions": [
            {
                "observable": "Q2",
                "subject": {"kind": "event", "role": "final_emitted"},
                "min": 0.1,
                "units": "GeV2",
                "hard": True,
            },
            {
                "observable": "theta_beam",
                "subject": {"kind": "distinguished", "pdg": 11, "role": "final_emitted"},
                "min": 0.2,
                "max": 0.3,
                "units": "rad",
                "hard": True,
            },
        ]
    }


def test_canonical_selection_json_and_tensors_roundtrip() -> None:
    payload = _q2_and_theta_payload()
    assert selection_enabled({"enabled": True, "conditions": payload["conditions"]})
    assert not selection_enabled({"enabled": False, "conditions": []})
    assert selection_max_constraints({"enabled": True, "conditions": payload["conditions"]}) == 8

    norm = normalize_conditions(payload)
    assert len(norm) == 2
    canon = canonical_selection_json(payload)
    assert canonical_selection_json(canon) == canon

    tensors = selection_tensors_from_conditions(payload, max_constraints=4)
    assert tensors["selection_mask"].tolist() == [True, True, False, False]
    assert tensors["selection_observable_id"][:2].tolist() == [
        int(SelectionObservableID.Q2),
        int(SelectionObservableID.THETA_BEAM),
    ]
    assert tensors["selection_subject_kind_id"][1] == int(SelectionSubjectKindID.DISTINGUISHED)
    assert tensors["selection_subject_species_id"][1] == default_species_table().encode_pdg(11)
    assert tensors["selection_value"][0, 0] == pytest.approx(0.1)
    assert tensors["selection_value"][1].tolist() == pytest.approx([0.2, 0.3])

    unpadded = selection_tensors_from_conditions(payload)
    assert selection_tensors_equal(tensors, unpadded)


def test_h5_selection_signature_detects_attrs_and_per_event_groups(tmp_path) -> None:
    canon = canonical_selection_json(_q2_and_theta_payload())
    attr_only = tmp_path / "attr_only.h5"
    with h5py.File(attr_only, "w") as handle:
        handle.attrs[SELECTION_ATTR] = canon
        grp = handle.create_group("train")
        grp.attrs[SELECTION_ATTR] = canon
        assert not h5_has_per_event_selection(grp)

    sig = h5_selection_signature(attr_only, "train")
    assert sig["root_attr"] == canon
    assert sig["split_attr"] == canon
    assert sig["per_event"] is False

    per_ev = tmp_path / "per_event.h5"
    with h5py.File(per_ev, "w") as handle:
        grp = handle.create_group("train")
        sel = grp.create_group("selection")
        for key in SELECTION_KEYS:
            shape = (2, 4, 2) if key in {"selection_value", "selection_bound_mask"} else (2, 4)
            dtype = np.float32 if key == "selection_value" else (np.bool_ if key.endswith("mask") else np.int64)
            sel.create_dataset(key, data=np.zeros(shape, dtype=dtype))
        assert h5_has_per_event_selection(grp)

    sig_ev = h5_selection_signature(per_ev, "train")
    assert sig_ev["per_event"] is True
    assert set(sig_ev["datasets"]) == set(SELECTION_KEYS)


def test_invalid_condition_without_bounds_raises() -> None:
    with pytest.raises(ValueError, match="requires at least one of min or max"):
        normalize_conditions({"conditions": [{"observable": "Q2", "subject": {"kind": "event"}}]})
