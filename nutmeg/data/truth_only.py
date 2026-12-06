"""Generator-internal truth stored in event H5 files but never usable for training.

Some converters keep information that only exists inside a generator, such as the
pre-FSI primary-vertex hadrons and the struck nucleon(s).  It is useful for
validation and diagnostics, but it is not an input-output observable, so it must
never become a training input, conditioning variable, target or weight.

The label is structural:

* every such dataset lives under ``<split>/truth_only_not_for_training/``;
* that group and each of its subgroups carry ``training_use = "forbidden"`` and a
  one-line ``description``;
* code that enumerates H5 datasets generically skips the group, and code that
  reads a dataset by a configurable path refuses it, unless the caller passes an
  explicit opt-in (:func:`require_truth_only_opt_in`).
"""

from __future__ import annotations

from typing import Any

TRUTH_ONLY_GROUP = "truth_only_not_for_training"
TRAINING_USE_ATTR = "training_use"
TRAINING_USE_FORBIDDEN = "forbidden"
DESCRIPTION_ATTR = "description"
TRUTH_ONLY_DESCRIPTION = (
    "Generator-internal truth (pre-FSI primary vertex, struck nucleons) for validation and diagnostics only; "
    "never a training input, condition, target or weight."
)
TRUTH_ONLY_SUBGROUP_DESCRIPTIONS = {
    "pre_fsi": (
        "Pre-FSI primary-vertex hadrons (GST pdgi analogue) and their validity flag; "
        "truth only, forbidden in training."
    ),
    "struck_nucleon": (
        "Struck nucleon(s) or GENIE MEC cluster: PDG (GST hitnuc), summed four-vector and count; "
        "truth only, forbidden in training."
    ),
}


class TruthOnlyAccessError(PermissionError):
    """A training-facing reader was pointed at truth-only H5 content."""


def is_truth_only_path(path: str | bytes) -> bool:
    """True when any component of an H5 path is the truth-only group."""

    text = path.decode("utf-8") if isinstance(path, bytes) else str(path)
    return TRUTH_ONLY_GROUP in [part for part in text.split("/") if part]


def is_truth_only_object(obj: Any) -> bool:
    """True for an h5py object inside the truth-only group (by path or stamp)."""

    name = getattr(obj, "name", None)
    if name is not None and is_truth_only_path(name):
        return True
    node = obj
    while node is not None:
        attrs = getattr(node, "attrs", None)
        if attrs is not None and _attr_text(attrs.get(TRAINING_USE_ATTR)) == TRAINING_USE_FORBIDDEN:
            return True
        parent = getattr(node, "parent", None)
        if parent is None or getattr(parent, "name", None) == getattr(node, "name", None):
            break
        node = parent
    return False


def require_truth_only_opt_in(path: str, *, allow_truth_only: bool = False, context: str = "") -> None:
    """Refuse a truth-only path unless the caller explicitly opted in."""

    if is_truth_only_path(path) and not allow_truth_only:
        where = f" ({context})" if context else ""
        raise TruthOnlyAccessError(
            f"H5 path {path!r}{where} is inside {TRUTH_ONLY_GROUP!r} "
            f"({TRAINING_USE_ATTR}={TRAINING_USE_FORBIDDEN!r}); pass allow_truth_only=True only for "
            "validation or diagnostics, never for training"
        )


def stamp_truth_only_group(group: Any, *, subgroup: str | None = None) -> None:
    """Set the forbidden-in-training attributes on a truth-only (sub)group."""

    group.attrs[TRAINING_USE_ATTR] = TRAINING_USE_FORBIDDEN
    description = TRUTH_ONLY_SUBGROUP_DESCRIPTIONS.get(str(subgroup), TRUTH_ONLY_DESCRIPTION) if subgroup else (
        TRUTH_ONLY_DESCRIPTION
    )
    group.attrs[DESCRIPTION_ATTR] = description


def _attr_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)
