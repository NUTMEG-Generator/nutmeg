from __future__ import annotations

import json

import h5py
import numpy as np
import pytest

from nutmeg.data.selection import (
    SELECTION_ATTR,
    SELECTION_KEYS,
    SelectionObservableID,
    SelectionSubjectKindID,
    hard_selection_acceptance_from_observables,
    resolve_selection_source,
)
from nutmeg.data.vocab import default_species_table


def _q2_condition() -> dict:
    return {
        "conditions": [
            {
                "observable": "Q2",
                "subject": {"kind": "event", "role": "final_emitted"},
                "min": 0.1,
                "units": "GeV2",
                "hard": True,
            }
        ]
    }


def _theta_condition() -> dict:
    return {
        "observable": "theta_beam",
        "subject": {
            "kind": "distinguished",
            "pdg": 11,
            "role": "final_emitted",
        },
        "min": 0.2,
        "max": 0.3,
        "units": "rad",
        "hard": True,
    }


def _write_support_h5(path, *, per_event: bool = False) -> None:
    payload = json.dumps(_q2_condition())
    with h5py.File(path, "w") as handle:
        handle.attrs[SELECTION_ATTR] = payload
        group = handle.create_group("train")
        group.attrs[SELECTION_ATTR] = payload
        if per_event:
            selection = group.create_group("selection")
            for key in SELECTION_KEYS:
                if key == "selection_value" or key == "selection_bound_mask":
                    shape = (1, 8, 2)
                else:
                    shape = (1, 8)
                dtype = np.float32 if key == "selection_value" else (
                    np.bool_ if key.endswith("mask") else np.int64
                )
                selection.create_dataset(key, data=np.zeros(shape, dtype=dtype))


def test_append_composition_preserves_q2_then_appends_theta(tmp_path):
    path = tmp_path / "q2.h5"
    _write_support_h5(path)
    source = resolve_selection_source(
        path,
        "train",
        {
            "enabled": True,
            "max_constraints": 8,
            "composition": "append",
            "conditions": [_theta_condition()],
        },
    )
    assert source.default is not None
    assert source.default["selection_mask"][:2].tolist() == [True, True]
    assert source.default["selection_observable_id"][:2].tolist() == [
        int(SelectionObservableID.Q2),
        int(SelectionObservableID.THETA_BEAM),
    ]
    assert source.default["selection_subject_kind_id"][1] == int(
        SelectionSubjectKindID.DISTINGUISHED
    )
    assert source.default["selection_subject_species_id"][1] == (
        default_species_table().encode_pdg(11)
    )
    assert source.default["selection_value"][0, 0] == pytest.approx(0.1)
    assert source.default["selection_value"][1].tolist() == pytest.approx([0.2, 0.3])


def test_empty_append_preserves_h5_support_for_global_lane(tmp_path):
    path = tmp_path / "q2.h5"
    _write_support_h5(path)
    source = resolve_selection_source(
        path,
        "train",
        {"enabled": True, "composition": "append", "conditions": []},
    )
    assert source.default is not None
    assert source.default["selection_mask"].sum() == 1
    assert source.default["selection_observable_id"][0] == int(SelectionObservableID.Q2)


def test_append_rejects_semantic_collision_with_h5_support(tmp_path):
    path = tmp_path / "q2.h5"
    _write_support_h5(path)
    with pytest.raises(ValueError, match="cannot overwrite or duplicate"):
        resolve_selection_source(
            path,
            "train",
            {
                "enabled": True,
                "composition": "append",
                "conditions": _q2_condition()["conditions"],
            },
        )


def test_append_rejects_per_event_selection_rows(tmp_path):
    path = tmp_path / "q2_per_event.h5"
    _write_support_h5(path, per_event=True)
    with pytest.raises(ValueError, match="not supported for HDF5 per-event"):
        resolve_selection_source(
            path,
            "train",
            {
                "enabled": True,
                "composition": "append",
                "conditions": [_theta_condition()],
            },
        )


def test_canonical_hard_observable_acceptance_combines_q2_and_theta(tmp_path):
    path = tmp_path / "q2.h5"
    _write_support_h5(path)
    source = resolve_selection_source(
        path,
        "train",
        {
            "enabled": True,
            "max_constraints": 8,
            "composition": "append",
            "conditions": [_theta_condition()],
        },
    )
    assert source.default is not None
    accepted, receipt = hard_selection_acceptance_from_observables(
        source.default,
        {
            "Q2": np.asarray([0.11, 0.09, 0.20, 0.20, np.nan]),
            "lepton_theta_deg": np.degrees(
                np.asarray([0.21, 0.25, 0.19, 0.31, 0.25])
            ),
            "sample_weight": np.ones(5),
        },
    )

    # Lower bounds are inclusive; upper bounds are half-open, matching the
    # indexed-view and gate contracts.
    assert accepted.tolist() == [True, False, False, False, False]
    assert receipt["interval_semantics"] == "lower_inclusive_upper_exclusive"
    assert receipt["hard_constraint_count"] == 2
    assert receipt["accepted_count"] == 1
    assert [row["generated_key"] for row in receipt["constraints"]] == [
        "Q2",
        "lepton_theta_deg",
    ]


def test_canonical_hard_observable_acceptance_fails_closed_for_group_subject():
    selection = {
        "selection_observable_id": np.asarray(
            [int(SelectionObservableID.P)], dtype=np.int64
        ),
        "selection_subject_kind_id": np.asarray(
            [int(SelectionSubjectKindID.GROUP)], dtype=np.int64
        ),
        "selection_value": np.asarray([[0.2, 0.0]], dtype=np.float32),
        "selection_bound_mask": np.asarray([[True, False]], dtype=np.bool_),
        "selection_hard_mask": np.asarray([True], dtype=np.bool_),
        "selection_mask": np.asarray([True], dtype=np.bool_),
    }
    with pytest.raises(ValueError, match="distinguished subject"):
        hard_selection_acceptance_from_observables(
            selection,
            {"lepton_p": np.asarray([0.5]), "sample_weight": np.ones(1)},
        )
