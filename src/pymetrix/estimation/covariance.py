"""Covariance estimators shared by least-squares methods.

``X`` is the regressor matrix (or the Jacobian of the residuals for NLS),
``u`` the residuals, and ``df_resid`` the residual degrees of freedom after
any absorbed fixed effects.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .._calendar import calendar_positions, calendar_span
from ..errors import SpecificationError
from typing import ClassVar
from .._positional import positional


@positional()
@dataclass(frozen=True)
class Cluster:
    """Cluster-robust covariance by one or two grouping variables or axes."""
    maturity: ClassVar[str] = "stable"

    levels: tuple[str, ...]

    def __init__(self, *levels: str):
        if not 1 <= len(levels) <= 2:
            raise SpecificationError("Cluster takes one or two grouping names")
        object.__setattr__(self, "levels", tuple(levels))


def default_hac_lags(n: int) -> int:
    return int(np.floor(4 * (n / 100) ** (2 / 9)))


def hac_positions(method: Any, index: Any) -> np.ndarray | None:
    """Each row's calendar period (``calendar_positions``) when ``method``'s covariance is HAC, so its lags count
    calendar periods; None otherwise (no lags to count) or without a calendar."""
    return calendar_positions(index) if getattr(method, "cov", None) == "hac" else None


def hac_lag_choice(hac_lags: int | None, n: int, positions: np.ndarray | None = None) -> int:
    """The HAC truncation lag: as given (0 included: no autocovariances, White's), else (None or empty: automatic) Newey
    and West's rule 4 (T / 100)^(2/9), T the calendar periods the sample spans (its rows when there is no gap: the
    same number)."""
    return int(hac_lags) if hac_lags not in (None, "") else default_hac_lags(calendar_span(n, positions))


def bartlett_meat(scores: np.ndarray, lags: int, positions: np.ndarray | None = None) -> np.ndarray:
    """sum_t s_t s_t' + sum_{j=1..L} (1 - j / (L + 1)) (Gamma_j + Gamma_j'), Gamma_j = sum s_t s_{t-j}' over pairs of
    rows ``j`` calendar periods apart (``positions``: each row's period). Without positions, or with no gap, rows
    ``j`` apart: the same thing, and statsmodels' (row-order) number."""
    S = scores.T @ scores
    if positions is None or len(positions) < 2 or np.all(np.diff(positions) == 1):
        for lag in range(1, lags + 1):
            gamma = scores[lag:].T @ scores[:-lag]
            S += (1 - lag / (lags + 1)) * (gamma + gamma.T)
        return S
    order = np.argsort(positions, kind="stable")
    pos, sc = np.asarray(positions)[order], scores[order]
    for lag in range(1, lags + 1):
        at = np.searchsorted(pos, pos + lag)
        hit = at < len(pos)
        hit[hit] = pos[at[hit]] == pos[hit] + lag
        if not hit.any():
            continue
        gamma = sc[at[hit]].T @ sc[hit]  # s_{t+j} s_t'
        S += (1 - lag / (lags + 1)) * (gamma + gamma.T)
    return S


def covariance(
    kind: str | Cluster,
    X: np.ndarray,
    u: np.ndarray,
    df_resid: int,
    *,
    groups: Sequence[np.ndarray] = (),
    hac_lags: int | None = None,
    hac_correction: bool = True,
    leverage: np.ndarray | None = None,
    positions: np.ndarray | None = None,
) -> np.ndarray:
    """``positions``: each row's calendar period (``calendar_positions``), so that HAC lags count periods, not rows:
    a gap in the sample is not treated as adjacency. Without gaps, or without positions, lags are rows apart."""
    n = len(u)
    # In the orthonormal basis of X's singular value decomposition, X = U S V': (X'X)^-1 = T T' with T = V S^-1, and
    # every sandwich is T (U' Omega U) T'. Forming X'X and inverting it squares X's condition number; this does not,
    # so near-collinear (full-rank) designs get the same numbers as a well-scaled basis.
    Q, T = orthonormal_basis(X)
    if isinstance(kind, Cluster):
        return _sandwich(T, _cluster(Q, u, groups, df_resid))
    if kind == "classic":
        return (u @ u / df_resid) * (T @ T.T)
    scores = Q * u[:, None]
    if kind == "white":  # HC1
        return n / df_resid * _sandwich(T, scores.T @ scores)
    if kind == "hc0":
        return _sandwich(T, scores.T @ scores)
    if kind in LEVERAGE_KINDS:
        h = np.einsum("ij,ij->i", Q, Q) if leverage is None else np.asarray(leverage, dtype=float)
        if np.any(h > 1 - 1e-10):
            raise SpecificationError(f"{kind.upper()} divides by 1 - h_ii, and an observation has leverage 1 (it alone "
                                     "determines a coefficient); use 'hc0' or 'white'")
        scaled = scores * leverage_weights(kind, h)[:, None]
        return _sandwich(T, scaled.T @ scaled)
    if kind == "hac":  # Newey-West, Bartlett kernel; times n / (n - k) unless hac_correction is False (statsmodels' default)
        # lags in calendar periods: pairs of observations j periods apart (rows j apart when the sample has no gap)
        lags = hac_lag_choice(hac_lags, n, positions)
        S = bartlett_meat(scores, lags, positions)
        return (n / df_resid if hac_correction else 1.0) * _sandwich(T, S)
    raise SpecificationError(f"unknown covariance {kind!r}; use {COVARIANCES} or Cluster(...)")


def orthonormal_basis(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(Q, T)`` with ``X T = Q``, Q's columns orthonormal and ``T T' = (X'X)^-1``, from the singular value
    decomposition X = U S V' (Q = U, T = V S^-1), the factorisation least squares solves the coefficients with
    (``lstsq``). The leverages are the squared row norms of Q. A singular X (a zero singular value, or one below
    ``lstsq``'s and ``matrix_rank``'s cut-off, max(n, k) eps s_max) raises ``LinAlgError``, as inverting X'X did."""
    U, s, Vt = np.linalg.svd(np.asarray(X, dtype=float), full_matrices=False)
    if not len(s) or not np.all(np.isfinite(s)) or s.min() <= max(X.shape) * np.finfo(float).eps * s.max():
        raise np.linalg.LinAlgError("Singular matrix")
    return U, Vt.T / s


def stable_bread(X: np.ndarray) -> np.ndarray:
    """(X'X)^-1 from X's singular value decomposition, without forming X'X (``orthonormal_basis``)."""
    T = orthonormal_basis(X)[1]
    return T @ T.T


def _sandwich(T: np.ndarray, meat: np.ndarray) -> np.ndarray:
    V = T @ meat @ T.T
    return (V + V.T) / 2


COVARIANCES = "'classic', 'white' (HC1), 'hc0', 'hc2', 'hc3', 'hc4', 'hc5', 'hac'"
LEVERAGE_KINDS = ("hc2", "hc3", "hc4", "hc5")  # need the hat matrix of a linear least-squares fit
HC5_K = 0.7  # Cribari-Neto, Souza and Vasconcellos (2007), as R's sandwich::vcovHC


def leverage_weights(kind: str, h: np.ndarray) -> np.ndarray:
    """The factor each score is multiplied by (the square root of the weight on u_i^2), from the leverages ``h``.

    HC2: u_i^2 / (1 - h_ii); HC3: / (1 - h_ii)^2 (MacKinnon and White 1985); HC4: / (1 - h_ii)^d_i with
    d_i = min(4, h_ii / mean(h)) (Cribari-Neto 2004); HC5: / (1 - h_ii)^(a_i / 2) with
    a_i = min(h_ii / mean(h), max(4, 0.7 max(h) / mean(h))) (Cribari-Neto, Souza and Vasconcellos 2007). h / mean(h)
    is n h_ii / k, k the number of coefficients (fixed effects included), as R's sandwich::vcovHC.
    """
    one = 1 - h
    if kind == "hc2":
        return 1 / np.sqrt(one)
    if kind == "hc3":
        return 1 / one
    ratio = h / h.mean()
    if kind == "hc4":
        power = np.minimum(4.0, ratio)
    else:  # hc5
        power = np.minimum(ratio, max(4.0, HC5_K * ratio.max())) / 2
    return one ** (-power / 2)


def fixed_effect_leverage(codes: Sequence[np.ndarray], limit: int = 5000) -> np.ndarray:
    """The leverages of the fe() dummies alone: the diagonal of D (D'D)^+ D', D the dummies of every fe() term.

    The leverage of the full regression (regressors and dummies) is this plus the hat values of the demeaned
    regressors, since the projection on [D, X] is the projection on D plus that on X with D partialled out. One fe()
    term: 1 / n_g, exactly. Several: from the sparse dummy matrix's cross-product, inverted (pseudo-inverse, so
    disconnected levels are allowed) when it has no more than ``limit`` levels in all; more are refused.
    """
    from scipy import sparse

    codes = [np.asarray(c, dtype=np.int64) for c in codes]
    if len(codes) == 1:
        return 1.0 / np.bincount(codes[0])[codes[0]]
    sizes = [int(c.max()) + 1 for c in codes]
    if sum(sizes) > limit:
        raise SpecificationError(f"HC2 to HC5 with several fe() terms need the leverage of {sum(sizes)} fixed-effect "
                                 f"levels, more than {limit}; use 'hc0', 'white' or clustered errors, or put the "
                                 "smaller effects in as C() dummies")
    offsets = np.cumsum([0, *sizes[:-1]])
    n = len(codes[0])
    cols = np.concatenate([c + o for c, o in zip(codes, offsets)])
    rows = np.tile(np.arange(n), len(codes))
    D = sparse.csr_matrix((np.ones(len(cols)), (rows, cols)), shape=(n, sum(sizes)))
    A = np.linalg.pinv((D.T @ D).toarray(), hermitian=True)
    h = np.zeros(n)
    for a, oa in zip(codes, offsets):
        for b, ob in zip(codes, offsets):
            h += A[a + oa, b + ob]
    return h


def hat_values(X: np.ndarray, bread: np.ndarray | None = None) -> np.ndarray:
    """The leverages h_ii: the diagonal of X (X'X)^-1 X' (``bread``: (X'X)^-1, or the restricted fit's M (X'X)^-1)."""
    if bread is None:
        Q = orthonormal_basis(X)[0]
        return np.einsum("ij,ij->i", Q, Q)
    return np.einsum("ij,jk,ik->i", X, bread, X)


def check_leverage_kind(kind: object, what: str) -> None:
    """HC2 and HC3 are defined for linear least squares, where the hat matrix exists: refuse them elsewhere."""
    if isinstance(kind, str) and kind in LEVERAGE_KINDS:
        raise SpecificationError(f"{kind.upper()} uses the leverages of a linear least-squares fit and is not available "
                                 f"for {what}; use 'hc0' or 'white'")


def _cluster(X: np.ndarray, u: np.ndarray, groups: Sequence[np.ndarray], df_resid: int) -> np.ndarray:
    """The clustered meat (scaled), sum_g s_g s_g' with s_g the sum of the scores X u over cluster g (X: the design in
    the orthonormal basis); the covariance is ``_sandwich(T, meat)``."""
    n = len(u)
    k_eff = n - df_resid

    for g in groups:  # pandas codes a missing label -1, which np.add.at would take as the last group
        if pd.isna(np.asarray(g, dtype=object)).any():
            raise SpecificationError("a cluster label is missing for some rows; drop those rows before the clustered covariance")

    def one(values: np.ndarray) -> np.ndarray:
        codes = pd.factorize(values)[0]
        if len(codes) and codes.min() < 0:
            raise SpecificationError("negative cluster code: a cluster label is missing")
        G = codes.max() + 1
        sums = np.zeros((G, X.shape[1]))
        np.add.at(sums, codes, X * u[:, None])
        c = G / (G - 1) * (n - 1) / (n - k_eff)
        return c * (sums.T @ sums)

    if len(groups) == 1:
        return one(groups[0])
    a, b = (pd.factorize(np.asarray(g, dtype=object), use_na_sentinel=False)[0] for g in groups)
    # the intersection groups: pairs of codes (not joined labels, which "A|B" + "C" and "A" + "B|C" would share)
    both = a.astype(np.int64) * (int(b.max()) + 1) + b
    return one(a) + one(b) - one(both)
