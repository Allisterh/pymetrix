"""Which parameters of a least-squares fit the data do not identify, read from the Jacobian at the estimates (for a
linear model, the design matrix).

Gauss-Newton's covariance, ``s2 * pinv(J'J)``, gives a direction of the parameters that does not change the fitted
values zero variance rather than none: its parameters come out perfectly correlated, with finite standard errors that
are too small. ``unidentified(J)`` names those parameters, so that an estimator can report no standard error for them
(NaN in its covariance) and keep pinv's covariance only where the prediction moves in identified directions;
``outside(J, x)`` says whether a prediction ``x @ beta`` moves in such a direction, where pinv would give it too
little variance.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["UNIDENTIFIED", "held", "hide", "holding", "outside", "unidentified"]

UNIDENTIFIED = 1e-6  # a direction of the column-scaled Jacobian whose singular value is below this share of the largest


def _null(J: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """The directions the fit cannot identify, in the coordinates of ``J`` with its columns scaled to unit length (a
    zero column left as it is: its own direction is one of them), and the scales; None when ``J`` cannot be judged."""
    J = np.asarray(J, float)
    if J.ndim != 2 or J.size == 0 or not np.all(np.isfinite(J)):
        return None
    norms = np.linalg.norm(J, axis=0)
    scale = np.where(norms > 0, norms, 1.0)
    _, sv, vt = np.linalg.svd(J / scale, full_matrices=True)
    sv = np.r_[sv, np.zeros(J.shape[1] - len(sv))]  # fewer rows than columns: the rest have no singular value
    largest = sv[0]
    null = vt[sv <= UNIDENTIFIED * largest] if largest > 0 else vt
    return null, scale


def unidentified(J: np.ndarray, basis: np.ndarray | None = None) -> list[int]:
    """The parameters (column positions of ``J``, the fitted values' derivatives) that move in a direction the fit
    cannot identify: a singular value of the Jacobian, its columns scaled to unit length, below ``UNIDENTIFIED`` times
    the largest, and any column that is zero (a parameter that does not move the fit at all). A Jacobian with values
    that are not finite is not judged (an empty list). With linear restrictions, ``basis`` (parameters by free
    directions, e.g. the null space of the restrictions) spans the parameters the fit can move: the directions are then
    found in ``J @ basis`` and the parameters that move in them named."""
    J = np.asarray(J, float)
    found = _null(J if basis is None else J @ basis)
    if found is None or not len(found[0]):
        return []
    null, scale = found
    directions = null if basis is None else (np.asarray(basis, float) @ (null / scale).T).T  # in the parameters' own units
    loading = np.abs(directions).max(axis=0)
    if basis is not None:  # judge each parameter in its own scale, as the columns are without restrictions
        loading = loading * np.where(np.linalg.norm(J, axis=0) > 0, np.linalg.norm(J, axis=0), 1.0)
    top = loading.max()
    return [int(i) for i in np.flatnonzero(loading > UNIDENTIFIED * top)] if top > 0 else []


def outside(J: np.ndarray, x: np.ndarray) -> bool:
    """Whether the prediction ``x @ beta`` depends on a direction of ``beta`` that the fit with Jacobian ``J`` cannot
    identify (a regressor that was zero, or collinear with others, in every observation so far, say): its variance is
    then unbounded, where ``x @ pinv(J'J) @ x`` would make it finite."""
    found = _null(J)
    if found is None or not len(found[0]):
        return False
    null, scale = found
    xs = np.asarray(x, float) * scale  # x @ beta = (x * scale) @ (beta / scale)
    size = float(np.linalg.norm(xs))
    return size > 0 and float(np.abs(null @ xs).max()) > UNIDENTIFIED * size


def hide(cov: np.ndarray, hidden: list[int]) -> np.ndarray:
    """``cov`` with the rows and columns of the ``hidden`` parameters missing (NaN): a copy, when there are any."""
    if not hidden:
        return cov
    reported = np.array(cov, float, copy=True)
    reported[hidden, :] = np.nan
    reported[:, hidden] = np.nan
    return reported


def held(cov: Any) -> list[int] | None:
    """The parameters ``hide`` left out of ``cov`` (whole rows and columns missing), when the rest of it is complete:
    an empty list for a complete covariance, None when its missing values are anything else (no covariance to use)."""
    cov = np.asarray(cov, dtype=float)
    if np.all(np.isfinite(cov)):
        return []
    out = [int(i) for i in np.flatnonzero(np.isnan(np.diag(cov)))]
    keep = np.setdiff1d(np.arange(len(cov)), out)
    complete = (bool(out) and bool(np.all(np.isnan(cov[out, :]))) and bool(np.all(np.isnan(cov[:, out])))
                and bool(np.all(np.isfinite(cov[np.ix_(keep, keep)]))))
    return out if complete else None


def holding(cov: Any) -> np.ndarray:
    """``cov`` for a prediction's variance or for draws: the parameters ``hide`` left out held at their estimates (no
    variance, as the pseudo-inverse covariance gave them), so they add none and take none from the rest. Unchanged
    when complete, or when its missing values are anything else."""
    cov = np.asarray(cov, dtype=float)
    out = held(cov)
    if not out:
        return cov
    fixed = cov.copy()
    fixed[out, :] = 0.0
    fixed[:, out] = 0.0
    return fixed
