"""Full-covariance chi-square conventions for histogram-bank comparisons.

Pure numpy/scipy module: it must not import anything from ``nutmeg.mockexp``
(``mockexp.compare`` imports this module; see ``nutmeg/uq/__init__.py``).

Conventions (``uq_chi2_v1``):

- Vectors and covariances refer to C-order ``values.reshape(-1)`` flattening,
  matching ``nutmeg.mockexp.uncertainty``.
- Covariances are symmetrized before use.
- Non-shape measurements: ``chi2 = r^T C^{-1} r`` via Cholesky when the
  covariance is positive definite; otherwise an eigendecomposition
  pseudoinverse keeps modes with eigenvalue above ``eigen_rtol * max(eig)``
  and ``ndof`` counts the kept modes.
- Shape measurements (histograms normalized to unit sum): the stored
  covariance describes unconstrained fluctuations in normalized units. The
  unit-sum constraint is applied through the linearized renormalization map
  ``A = I - v 1^T`` (``v`` = central values, unit sum), giving the constrained
  covariance ``A C A^T`` which is exactly singular along the ones direction.
  The residual between two unit-sum histograms satisfies ``1^T r = 0``, so the
  pseudoinverse chi2 is well-posed with ``ndof = rank(A C A^T)`` (``n - 1``
  for full-rank ``C``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve


@dataclass(frozen=True)
class Chi2Result:
    chi2: float
    ndof: int
    rank: int
    n_bins: int
    method: str  # "cholesky" | "pseudoinverse"
    treatment: str  # "full" | "shape_projected"
    dropped_modes: int
    null_residual_fraction: float
    eigen_rtol: float

    @property
    def chi2_per_ndof(self) -> float:
        return float(self.chi2 / self.ndof) if self.ndof > 0 else float("nan")

    def to_dict(self) -> dict[str, float | int | str]:
        out = asdict(self)
        out["chi2_per_ndof"] = self.chi2_per_ndof
        return out


def _symmetrize(covariance: np.ndarray) -> np.ndarray:
    covariance = np.asarray(covariance, dtype=np.float64)
    return 0.5 * (covariance + covariance.T)


def _validated(residual: np.ndarray, covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    residual = np.asarray(residual, dtype=np.float64).reshape(-1)
    covariance = _symmetrize(covariance)
    n = residual.size
    if covariance.shape != (n, n):
        raise ValueError(f"covariance shape {covariance.shape} does not match residual size {n}")
    if not np.isfinite(residual).all():
        raise ValueError("residual contains non-finite entries")
    if not np.isfinite(covariance).all():
        raise ValueError("covariance contains non-finite entries")
    return residual, covariance


def full_covariance_chi2(
    residual: np.ndarray,
    covariance: np.ndarray,
    *,
    eigen_rtol: float = 1e-10,
    force_pseudoinverse: bool = False,
    treatment: str = "full",
) -> Chi2Result:
    """Generalized chi2 ``r^T C^+ r`` with explicit rank/ndof accounting.

    ``null_residual_fraction`` is the fraction of the residual norm living in
    discarded (near-null) covariance modes; it is reported, never added to chi2.
    """
    residual, covariance = _validated(residual, covariance)
    n = residual.size
    if not force_pseudoinverse:
        try:
            factor = cho_factor(covariance, lower=True)
            chi2 = float(residual @ cho_solve(factor, residual))
            return Chi2Result(
                chi2=chi2,
                ndof=n,
                rank=n,
                n_bins=n,
                method="cholesky",
                treatment=treatment,
                dropped_modes=0,
                null_residual_fraction=0.0,
                eigen_rtol=float(eigen_rtol),
            )
        except LinAlgError:
            pass
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    max_eigenvalue = float(np.max(eigenvalues, initial=0.0))
    threshold = float(eigen_rtol) * max(max_eigenvalue, 0.0)
    kept = eigenvalues > threshold
    rank = int(kept.sum())
    projected = eigenvectors[:, kept].T @ residual
    chi2 = float(np.sum(np.square(projected) / eigenvalues[kept])) if rank else 0.0
    residual_norm = float(np.linalg.norm(residual))
    null_component = residual - eigenvectors[:, kept] @ projected
    null_fraction = float(np.linalg.norm(null_component)) / residual_norm if residual_norm > 0.0 else 0.0
    return Chi2Result(
        chi2=chi2,
        ndof=rank,
        rank=rank,
        n_bins=n,
        method="pseudoinverse",
        treatment=treatment,
        dropped_modes=n - rank,
        null_residual_fraction=null_fraction,
        eigen_rtol=float(eigen_rtol),
    )


def shape_constrained_covariance(covariance: np.ndarray, central_values: np.ndarray) -> np.ndarray:
    """Map an unconstrained covariance through the linearized renormalization.

    ``A = I - v 1^T`` with ``v`` the unit-sum central values; ``A C A^T`` is the
    covariance of renormalized fluctuations and is exactly singular along the
    ones direction (``1^T A = 0``).
    """
    covariance = _symmetrize(covariance)
    v = np.asarray(central_values, dtype=np.float64).reshape(-1)
    n = v.size
    if covariance.shape != (n, n):
        raise ValueError(f"covariance shape {covariance.shape} does not match central values size {n}")
    total = float(v.sum())
    if total > 0.0 and not np.isclose(total, 1.0):
        v = v / total
    projector = np.eye(n) - np.outer(v, np.ones(n))
    return _symmetrize(projector @ covariance @ projector.T)


def shape_chi2(
    residual: np.ndarray,
    covariance: np.ndarray,
    central_values: np.ndarray,
    *,
    eigen_rtol: float = 1e-10,
) -> Chi2Result:
    """Chi2 for unit-sum (shape) histograms with the null mode projected out."""
    constrained = shape_constrained_covariance(covariance, central_values)
    return full_covariance_chi2(
        residual,
        constrained,
        eigen_rtol=eigen_rtol,
        force_pseudoinverse=True,
        treatment="shape_projected",
    )


def psd_factor(covariance: np.ndarray, *, eigen_rtol: float = 1e-10) -> np.ndarray:
    """Factor ``L`` with ``L L^T ~= C`` for Gaussian sampling.

    Cholesky when positive definite; otherwise an eigendecomposition factor
    with eigenvalues below ``eigen_rtol * max(eig)`` clipped to zero (the
    nearest-PSD draw for indefinite numerical noise).
    """
    covariance = _symmetrize(covariance)
    if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]:
        raise ValueError(f"covariance must be square, got shape {covariance.shape}")
    if not np.isfinite(covariance).all():
        raise ValueError("covariance contains non-finite entries")
    try:
        return np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError:
        pass
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    max_eigenvalue = float(np.max(eigenvalues, initial=0.0))
    threshold = float(eigen_rtol) * max(max_eigenvalue, 0.0)
    clipped = np.where(eigenvalues > threshold, eigenvalues, 0.0)
    return eigenvectors * np.sqrt(clipped)[None, :]
