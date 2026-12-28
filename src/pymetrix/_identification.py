"""Which parameters of a nonlinear least-squares fit the data do not identify, read from the Jacobian at the estimates.

Gauss-Newton's covariance, ``s2 * pinv(J'J)``, gives a direction of the parameters that does not change the fitted
values zero variance rather than none: its parameters come out perfectly correlated, with finite standard errors that
are too small. ``unidentified(J)`` names those parameters, so that an estimator can report no standard error for them
(NaN in its covariance) and keep pinv's covariance only where the prediction moves in identified directions.
"""

from __future__ import annotations

import numpy as np

__all__ = ["UNIDENTIFIED", "hide", "unidentified"]

UNIDENTIFIED = 1e-6  # a direction of the column-scaled Jacobian whose singular value is below this share of the largest


def unidentified(J: np.ndarray) -> list[int]:
    """The parameters (column positions of ``J``, the fitted values' derivatives) that move in a direction the fit
    cannot identify: a singular value of the Jacobian, its columns scaled to unit length, below ``UNIDENTIFIED`` times
    the largest, and any column that is zero (a parameter that does not move the fit at all). A Jacobian with values
    that are not finite is not judged (an empty list)."""
    J = np.asarray(J, float)
    if J.ndim != 2 or J.size == 0 or not np.all(np.isfinite(J)):
        return []
    norms = np.linalg.norm(J, axis=0)
    live = norms > 0
    hidden = set(np.flatnonzero(~live).tolist())
    if live.any():
        cols = np.flatnonzero(live)
        _, sv, vt = np.linalg.svd(J[:, cols] / norms[cols], full_matrices=False)
        null = vt[sv < UNIDENTIFIED * sv[0]]
        if len(null):
            loading = np.abs(null).max(axis=0)
            hidden.update(int(cols[i]) for i in np.flatnonzero(loading > UNIDENTIFIED * loading.max()))
    return sorted(int(i) for i in hidden)


def hide(cov: np.ndarray, hidden: list[int]) -> np.ndarray:
    """``cov`` with the rows and columns of the ``hidden`` parameters missing (NaN): a copy, when there are any."""
    if not hidden:
        return cov
    reported = np.array(cov, float, copy=True)
    reported[hidden, :] = np.nan
    reported[:, hidden] = np.nan
    return reported
