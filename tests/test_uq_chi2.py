from __future__ import annotations

import numpy as np
import pytest

from nutmeg.uq.chi2 import (
    full_covariance_chi2,
    psd_factor,
    shape_chi2,
    shape_constrained_covariance,
)


def test_diagonal_covariance_matches_diagonal_chi2():
    residual = np.asarray([1.0, -2.0, 0.5])
    sigma = np.asarray([0.5, 1.0, 0.25])
    covariance = np.diag(np.square(sigma))
    result = full_covariance_chi2(residual, covariance)
    expected = float(np.sum(np.square(residual / sigma)))
    assert result.method == "cholesky"
    assert result.treatment == "full"
    assert result.ndof == 3
    assert result.rank == 3
    assert result.dropped_modes == 0
    assert result.chi2 == pytest.approx(expected)
    assert result.chi2_per_ndof == pytest.approx(expected / 3.0)


def test_correlated_covariance_analytic_two_bin():
    # C = [[2, 1], [1, 2]] -> C^-1 = (1/3) [[2, -1], [-1, 2]]
    residual = np.asarray([1.0, 1.0])
    covariance = np.asarray([[2.0, 1.0], [1.0, 2.0]])
    result = full_covariance_chi2(residual, covariance)
    assert result.chi2 == pytest.approx(2.0 / 3.0)
    assert result.method == "cholesky"


def test_rank_one_plus_diagonal_matches_direct_inverse():
    rng = np.random.default_rng(7)
    shift = np.asarray([0.3, -0.1, 0.2, 0.05])
    covariance = np.outer(shift, shift) + np.diag([0.04, 0.09, 0.01, 0.16])
    residual = rng.normal(size=4)
    result = full_covariance_chi2(residual, covariance)
    expected = float(residual @ np.linalg.solve(covariance, residual))
    assert result.chi2 == pytest.approx(expected)
    assert result.ndof == 4


def test_singular_covariance_falls_back_to_pseudoinverse():
    shift = np.asarray([1.0, 2.0, 3.0])
    covariance = np.outer(shift, shift)  # rank one
    residual = 0.5 * shift  # entirely inside the kept mode
    result = full_covariance_chi2(residual, covariance)
    assert result.method == "pseudoinverse"
    assert result.rank == 1
    assert result.ndof == 1
    assert result.dropped_modes == 2
    # chi2 = (u^T r)^2 / lambda with lambda = |s|^2, u = s/|s| -> (0.5|s|)^2/|s|^2
    assert result.chi2 == pytest.approx(0.25)
    assert result.null_residual_fraction == pytest.approx(0.0, abs=1e-12)


def test_null_residual_fraction_flags_residual_outside_support():
    shift = np.asarray([1.0, 0.0])
    covariance = np.outer(shift, shift)
    residual = np.asarray([1.0, 1.0])  # half the norm lives in the dropped mode
    result = full_covariance_chi2(residual, covariance)
    assert result.method == "pseudoinverse"
    assert result.null_residual_fraction == pytest.approx(1.0 / np.sqrt(2.0))


def test_force_pseudoinverse_matches_cholesky_on_pd_matrix():
    covariance = np.asarray([[2.0, 1.0], [1.0, 2.0]])
    residual = np.asarray([1.0, -1.0])
    direct = full_covariance_chi2(residual, covariance)
    forced = full_covariance_chi2(residual, covariance, force_pseudoinverse=True)
    assert forced.method == "pseudoinverse"
    assert forced.chi2 == pytest.approx(direct.chi2)
    assert forced.ndof == direct.ndof == 2


def test_shape_constrained_covariance_annihilates_ones():
    rng = np.random.default_rng(11)
    base = rng.normal(size=(4, 4))
    covariance = base @ base.T + np.eye(4)
    central = np.asarray([0.1, 0.2, 0.3, 0.4])
    constrained = shape_constrained_covariance(covariance, central)
    ones = np.ones(4)
    assert np.allclose(constrained @ ones, 0.0, atol=1e-12)
    assert np.allclose(constrained, constrained.T)


def test_shape_chi2_ndof_and_analytic_value():
    # Diagonal unconstrained covariance, 3 bins, unit-sum central values.
    central = np.asarray([0.5, 0.3, 0.2])
    covariance = np.diag([0.01, 0.02, 0.03])
    candidate = np.asarray([0.55, 0.27, 0.18])
    residual = candidate - central
    assert candidate.sum() == pytest.approx(1.0)
    result = shape_chi2(residual, covariance, central)
    assert result.treatment == "shape_projected"
    assert result.method == "pseudoinverse"
    assert result.ndof == 2
    assert result.dropped_modes == 1
    # residual satisfies 1^T r = 0, so nothing may live in the null mode
    assert result.null_residual_fraction == pytest.approx(0.0, abs=1e-9)
    # cross-check against explicit pseudoinverse
    projector = np.eye(3) - np.outer(central, np.ones(3))
    constrained = projector @ covariance @ projector.T
    expected = float(residual @ np.linalg.pinv(constrained) @ residual)
    assert result.chi2 == pytest.approx(expected, rel=1e-9)


def test_shape_chi2_normalizes_central_values():
    central_unnormalized = np.asarray([5.0, 3.0, 2.0])
    covariance = np.diag([0.01, 0.02, 0.03])
    residual = np.asarray([0.05, -0.03, -0.02])
    a = shape_chi2(residual, covariance, central_unnormalized)
    b = shape_chi2(residual, covariance, central_unnormalized / 10.0)
    assert a.chi2 == pytest.approx(b.chi2)


def test_eigen_rtol_drops_near_null_modes():
    covariance = np.diag([1.0, 1e-14])
    residual = np.asarray([1.0, 1.0])
    result = full_covariance_chi2(residual, covariance, force_pseudoinverse=True, eigen_rtol=1e-10)
    assert result.rank == 1
    assert result.chi2 == pytest.approx(1.0)
    kept = full_covariance_chi2(residual, covariance, force_pseudoinverse=True, eigen_rtol=1e-16)
    assert kept.rank == 2


def test_covariance_shape_mismatch_raises():
    with pytest.raises(ValueError, match="covariance shape"):
        full_covariance_chi2(np.ones(3), np.eye(2))


def test_non_finite_inputs_raise():
    covariance = np.eye(2)
    with pytest.raises(ValueError, match="residual"):
        full_covariance_chi2(np.asarray([np.nan, 0.0]), covariance)
    bad = covariance.copy()
    bad[0, 1] = np.inf
    with pytest.raises(ValueError, match="covariance"):
        full_covariance_chi2(np.ones(2), bad)


def test_psd_factor_reconstructs_pd_and_singular_matrices():
    pd = np.asarray([[2.0, 1.0], [1.0, 2.0]])
    factor = psd_factor(pd)
    assert np.allclose(factor @ factor.T, pd)
    shift = np.asarray([1.0, 2.0, 3.0])
    singular = np.outer(shift, shift)
    factor = psd_factor(singular)
    assert np.allclose(factor @ factor.T, singular, atol=1e-10)
