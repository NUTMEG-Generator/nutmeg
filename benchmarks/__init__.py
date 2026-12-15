"""Standalone NUTMEG downstream physics & out-of-distribution (OOD) UQ benchmarks.

These benchmark suites live outside the core ``nutmeg`` wheel so downstream validation
harnesses remain decoupled from the runtime library while consuming its public APIs
(``nutmeg.uq`` and ``nutmeg.experiments``):

- :mod:`benchmarks.oscillation_nd_fd` — Near-to-Far Detector (ND -> FD) neutrino oscillation
  and reconstructed-energy (``E_nu^rec``) bias extraction benchmark using ``UQReleaseBundle``
  (DUNE-like calorimetric ``Ar40`` and T2K-like CC0pi QE ``CH``/``O16``).
- :mod:`benchmarks.ood_holdout_eval` — Strictly held-out unseen event-generator OOD evaluator,
  provenance-leakage guard integration, exposure-invariant OOD gate sweep, and frequentist
  ``T1 x T2`` coverage scorecard.
"""
from __future__ import annotations

__all__ = [
    "ood_holdout_eval",
    "oscillation_nd_fd",
]
