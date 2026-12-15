"""Backward-compatible re-export of histogram chi-square helpers from ``nutmeg.uq.linalg``."""
from __future__ import annotations

from nutmeg.uq.linalg import (
    Chi2Result,
    full_covariance_chi2,
    psd_factor,
    shape_chi2,
    shape_constrained_covariance,
)

__all__ = ["Chi2Result", "full_covariance_chi2", "psd_factor", "shape_chi2", "shape_constrained_covariance"]
