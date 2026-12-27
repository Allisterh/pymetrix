"""Weighted summaries of draws: weights checked, a weighted mean, standard deviation and quantile.

With equal weights each gives exactly NumPy's own result (``np.mean``, ``np.std(ddof=1)``, ``np.quantile`` with its
default linear interpolation), so passing ``weights=None`` or equal weights changes no number.

The weighted quantile interpolates the inverse of the weighted empirical distribution at the positions
``(S_i - w_i) / (1 - w_n)`` of the sorted draws (``S_i`` the cumulative weight, the weights summing to one): with
equal weights these are ``(i - 1) / (n - 1)``, NumPy's (Hyndman and Fan's type 7). Draws of zero weight are left out.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .errors import SpecificationError

__all__ = ["checked_weights", "weighted_mean", "weighted_quantile", "weighted_sd"]

TOLERANCE = 1e-8  # how far from one the weights' total may be


def checked_weights(weights: Any, draws: int) -> np.ndarray | None:
    """``weights`` as a float array, one per draw, non-negative, finite, summing to one; None stays None."""
    if weights is None:
        return None
    w = np.asarray(weights, dtype=float).ravel()
    if w.size != draws:
        raise SpecificationError(f"weights has a weight per draw ({draws}), not {w.size}")
    if not np.all(np.isfinite(w)):
        raise SpecificationError("weights are finite numbers")
    if np.any(w < 0):
        raise SpecificationError("weights are not negative")
    total = float(w.sum())
    if abs(total - 1.0) > TOLERANCE * max(1, draws):
        raise SpecificationError(f"weights sum to one, not {total:.10g}")
    return w


def _normalised(weights: np.ndarray | None, n: int) -> np.ndarray:
    if weights is None:
        return np.full(n, 1.0 / n) if n else np.zeros(0)
    total = weights.sum()
    return weights / total if total > 0 else np.full(n, np.nan)


def weighted_mean(values: np.ndarray, weights: np.ndarray | None, skipna: bool = False) -> np.ndarray:
    """The mean over the draws (the first axis), weighted (``None``: ``np.mean``, or ``np.nanmean`` with ``skipna``,
    which leaves out each column's missing values and scales the rest's weights to sum to one)."""
    if weights is None:
        return np.nanmean(values, axis=0) if skipna else values.mean(axis=0)
    w = np.asarray(weights, dtype=float)
    if not skipna:
        return np.tensordot(_normalised(w, len(values)), values, axes=(0, 0))
    finite = np.isfinite(values)
    wb = w.reshape((-1,) + (1,) * (values.ndim - 1)) * finite
    with np.errstate(invalid="ignore", divide="ignore"):
        return (np.where(finite, values, 0.0) * wb).sum(axis=0) / wb.sum(axis=0)


def weighted_sd(values: np.ndarray, weights: np.ndarray | None, skipna: bool = False) -> np.ndarray:
    """The standard deviation over the draws, weighted, with the reliability-weights correction (``np.std(ddof=1)``
    with equal weights); ``skipna`` leaves out each column's missing values."""
    if weights is None:
        return np.nanstd(values, axis=0, ddof=1) if skipna else values.std(axis=0, ddof=1)
    flat = values.reshape(len(values), -1)
    out = np.full(flat.shape[1], np.nan)
    for j in range(flat.shape[1]):
        x, w = flat[:, j], np.asarray(weights, dtype=float)
        keep = np.isfinite(x) if skipna else np.ones(len(x), dtype=bool)
        if not skipna and not np.all(np.isfinite(x)):
            continue
        x, w = x[keep], _normalised(w[keep], int(keep.sum()))
        denom = 1.0 - float((w ** 2).sum())
        if len(x) > 1 and denom > 0:
            m = float(w @ x)
            out[j] = np.sqrt(float(w @ (x - m) ** 2) / denom)
    return out.reshape(values.shape[1:])


def weighted_quantile(values: np.ndarray, q: float, weights: np.ndarray | None, skipna: bool = False) -> np.ndarray:
    """The ``q`` quantile over the draws (the first axis), weighted (``None``: ``np.quantile``, or ``np.nanquantile``
    with ``skipna``). Without ``skipna`` a column with a missing value gives a missing quantile, as NumPy's does."""
    if weights is None:
        return np.nanquantile(values, q, axis=0) if skipna else np.quantile(values, q, axis=0)
    flat = values.reshape(len(values), -1)
    w_all = np.asarray(weights, dtype=float)
    out = np.full(flat.shape[1], np.nan)
    for j in range(flat.shape[1]):
        x = flat[:, j]
        finite = np.isfinite(x)
        if not skipna and not finite.all():
            continue
        keep = finite & (w_all > 0)
        if not keep.any():
            continue
        x, w = x[keep], w_all[keep]
        order = np.argsort(x, kind="stable")
        x, w = x[order], w[order] / w.sum()
        if len(x) == 1:
            out[j] = x[0]
            continue
        cum = np.cumsum(w)
        positions = (cum - w) / (1.0 - w[-1])
        out[j] = float(np.interp(q, positions, x))
    return out.reshape(values.shape[1:])
