"""Temporal aggregation of ARMA and VAR processes: the low-frequency process a high-frequency one implies when it is
observed as sums, averages or single periods of every k (Amemiya and Wu 1972; Brewer 1973; Lutkepohl 1987; Marcellino
1999).

    aggregate_arma(ar=[0.8], k=4, conversion="sum")      # quarterly AR(1) summed to years: ARMA(1, 1), AR 0.8^4
    aggregate_var([A], Sigma, k=3, conversion="last")    # a monthly VAR(1) sampled quarterly: VAR(1) with A^3

Everything is computed exactly from the autocovariances (the high-frequency process's, from its companion form and a
discrete Lyapunov equation): the low-frequency autocovariances, the implied ARMA (AR roots raised to the k-th power,
MA by spectral factorisation of what is left), and for a VAR the implied VARMA(1, 1) of a VAR(1), or the best linear
VAR of any order (the population Yule-Walker projection). ``check()`` compares the implied model's autocovariances
with the aggregate's.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from pymetrix import Table
from pymetrix.errors import SpecificationError
from scipy import linalg

from ._provenance import provenance

CONVERSIONS = ("sum", "average", "first", "last")


def _weights(k: int, conversion: str, weights: Any) -> np.ndarray:
    if weights is not None:
        w = np.asarray(weights, dtype=float).ravel()
        if len(w) != k:
            raise SpecificationError(f"weights has {len(w)} values for k = {k}")
        return w
    if conversion not in CONVERSIONS:
        raise SpecificationError(f"conversion is one of {', '.join(CONVERSIONS)}, not {conversion!r}")
    w = np.zeros(k)
    if conversion == "sum":
        w[:] = 1.0
    elif conversion == "average":
        w[:] = 1.0 / k
    elif conversion == "first":
        w[0] = 1.0
    else:
        w[-1] = 1.0
    return w


def _check_k(k: int) -> int:
    if int(k) != k or k < 1:
        raise SpecificationError(f"k (high-frequency periods per low-frequency period) is a positive whole number, not {k!r}")
    return int(k)


def _stationary(T: np.ndarray, what: str) -> None:
    roots = np.abs(np.linalg.eigvals(T)) if T.size else np.zeros(0)
    if roots.size and roots.max() >= 1 - 1e-10:
        raise SpecificationError(f"the {what} is not stationary (a root of modulus {roots.max():.4g}): aggregate its "
                                 "differences, or a stationary transformation")


def _acov_from_companion(T: np.ndarray, RQR: np.ndarray, J: np.ndarray, lags: int) -> np.ndarray:
    """Gamma(h) = E[y(t+h) y(t)'] for h = 0..lags, with y = J x and x(t+1) = T x(t) + noise of covariance RQR."""
    S = linalg.solve_discrete_lyapunov(T, RQR)
    out = np.empty((lags + 1, J.shape[0], J.shape[0]))
    M = S.copy()
    for h in range(lags + 1):
        out[h] = J @ M @ J.T
        M = T @ M
    return out


def _gamma(acov: np.ndarray, m: int) -> np.ndarray:
    return acov[m] if m >= 0 else acov[-m].T


def _aggregate_acov(acov: np.ndarray, w: np.ndarray, lags: int) -> np.ndarray:
    """The aggregate's autocovariances: Gamma_Y(h) = sum_i sum_j w_i w_j Gamma(k h + i - j)."""
    k = len(w)
    out = np.zeros((lags + 1, *acov.shape[1:]))
    for h in range(lags + 1):
        for i in range(k):
            for j in range(k):
                if w[i] and w[j]:
                    out[h] += w[i] * w[j] * _gamma(acov, k * h + i - j)
    return out


# -- ARMA ----------------------------------------------------------------------------------------------------------------


def _arma_companion(ar: np.ndarray, ma: np.ndarray, sigma2: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Harvey's form: x(t) = T x(t-1) + R e(t), y(t) = x_1(t), with r = max(p, q + 1)."""
    p, q = len(ar), len(ma)
    r = max(p, q + 1)
    T = np.zeros((r, r))
    T[:p, 0] = ar
    T[: r - 1, 1:] = np.eye(r - 1)
    R = np.zeros(r)
    R[0] = 1.0
    R[1 : q + 1] = ma
    J = np.zeros((1, r))
    J[0, 0] = 1.0
    return T, sigma2 * np.outer(R, R), J


def arma_autocovariances(ar: Sequence[float] = (), ma: Sequence[float] = (), sigma2: float = 1.0, lags: int = 10) -> np.ndarray:
    """The autocovariances gamma(0..lags) of y(t) = ar_1 y(t-1) + ... + e(t) + ma_1 e(t-1) + ..., var e = sigma2."""
    ar_, ma_ = np.asarray(ar, dtype=float).ravel(), np.asarray(ma, dtype=float).ravel()
    T, RQR, J = _arma_companion(ar_, ma_, float(sigma2))
    _stationary(T, "ARMA process")
    return _acov_from_companion(T, RQR, J, lags)[:, 0, 0]


def _ar_from_inverse_roots(inv_roots: np.ndarray) -> np.ndarray:
    """phi with 1 - phi_1 L - ... = prod (1 - r_i L)."""
    poly = np.real_if_close(np.poly(inv_roots), tol=1e6).real  # coefficients of prod (z - r_i), z^p first
    return -poly[1:]


def _ma_from_acov(c: np.ndarray) -> tuple[np.ndarray, float]:
    """The invertible MA(q) with these autocovariances c(0..q): theta (theta_1..theta_q) and the innovation variance,
    by spectral factorisation (the roots of z^q c(z) come in pairs r, 1/r; the MA keeps those outside the unit circle)."""
    q = len(c) - 1
    if q == 0:
        return np.zeros(0), float(c[0])
    full = np.concatenate([c[::-1], c[1:]])  # c_q .. c_0 .. c_q: coefficients of z^(2q) .. z^0
    roots = np.roots(full)
    outside = roots[np.abs(roots) > 1]
    if len(outside) < q:  # roots on the unit circle (a non-invertible MA): take those of modulus 1 too, once each
        on = sorted(roots[np.abs(roots) <= 1], key=lambda r: -abs(r))
        outside = np.concatenate([outside, on[: q - len(outside)]])
    outside = outside[:q]
    poly = np.poly(1 / outside)  # prod (z - 1/r)
    theta = np.real_if_close(poly, tol=1e6).real[1:]  # 1 + theta_1 L + ... = prod (1 - L / r)
    s2 = float(c[0] / (1 + theta @ theta))
    return theta, s2


@dataclass(frozen=True, eq=False)
class AggregatedARMA:
    """The low-frequency ARMA a high-frequency ARMA implies: ``ar``, ``ma``, ``sigma2`` (low frequency), the
    aggregate's ``autocovariances``, and the high-frequency model and aggregation it came from."""

    ar: np.ndarray
    ma: np.ndarray
    sigma2: float
    autocovariances: np.ndarray
    k: int
    weights: np.ndarray
    source: tuple[np.ndarray, np.ndarray, float]

    @property
    def provenance(self) -> Any:
        """The high-frequency ARMA and the aggregation."""
        ar, ma, s2 = self.source
        return provenance({"ar": ar, "ma": ma, "sigma2": s2}, {"method": "temporal aggregation of an ARMA", "k": self.k,
                          "weights": self.weights}, wraps="pymetrix_mixedfreq.aggregate_arma")

    def check(self, lags: int | None = None) -> float:
        """The largest difference between the implied ARMA's autocovariances and the aggregate's (zero to rounding)."""
        lags = len(self.autocovariances) - 1 if lags is None else lags
        implied = arma_autocovariances(self.ar, self.ma, self.sigma2, lags)
        return float(np.max(np.abs(implied - self.autocovariances[: lags + 1])))

    def summary(self) -> Table:
        p_hi, q_hi = len(self.source[0]), len(self.source[1])
        rows = [[f"ar{i + 1}", v] for i, v in enumerate(self.ar)] + [[f"ma{i + 1}", v] for i, v in enumerate(self.ma)]
        rows.append(["sigma2", self.sigma2])
        notes = [f"High frequency: ARMA({p_hi}, {q_hi}); aggregated over k = {self.k} with weights "
                 f"{np.array2string(self.weights, precision=3)}: ARMA({len(self.ar)}, {len(self.ma)})",
                 f"The implied autocovariances match the aggregate's to {self.check():.2e}"]
        return Table(["parameter", "value"], rows, title="Temporally aggregated ARMA", notes=notes)

    def autocovariance_frame(self) -> pd.DataFrame:
        """The aggregate's autocovariances by lag (also the view "Autocovariances": ``to_frame("Autocovariances")``)."""
        return pd.DataFrame({"autocovariance": self.autocovariances}, index=pd.RangeIndex(len(self.autocovariances), name="lag"))


def aggregate_arma(ar: Sequence[float] = (), ma: Sequence[float] = (), sigma2: float = 1.0, k: int = 4,
                   conversion: str = "sum", weights: Any = None, lags: int = 12) -> AggregatedARMA:
    """The low-frequency ARMA implied by the high-frequency ARMA y(t) = ar_1 y(t-1) + ... + e(t) + ma_1 e(t-1) + ...
    observed every ``k`` periods as a ``sum``, ``average``, the ``first`` or the ``last`` period (or any ``weights``
    over the k periods, oldest first). The AR part's inverse roots are raised to the k-th power (so a quarterly AR(1)
    with 0.8 is annually 0.8^4 = 0.41); the MA part, of order at most p + 1 + (q - p - 1) // k for sums
    (Brewer 1973), comes from factorising the autocovariances of the AR-filtered aggregate. Stationary processes only."""
    k = _check_k(k)
    w = _weights(k, conversion, weights)
    ar_, ma_ = np.asarray(ar, dtype=float).ravel(), np.asarray(ma, dtype=float).ravel()
    p, q = len(ar_), len(ma_)
    span = max(lags, p + q + 2)
    acov = arma_autocovariances(ar_, ma_, sigma2, k * (span + p + 1))[:, None, None]
    G = _aggregate_acov(acov, w, span + p)[:, 0, 0]
    inv = np.roots(np.concatenate([[1.0], -ar_])) if p else np.zeros(0)
    ar_low = _ar_from_inverse_roots(inv**k) if p else np.zeros(0)
    phi = np.concatenate([[1.0], -ar_low])
    c = np.array([sum(phi[a] * phi[b] * G[abs(h + a - b)] for a in range(p + 1) for b in range(p + 1)) for h in range(p + q + 3)])
    tol = 1e-10 * max(abs(c[0]), 1e-300)
    nz = np.flatnonzero(np.abs(c) > tol)
    q_low = int(nz.max()) if nz.size else 0
    theta, s2 = _ma_from_acov(c[: q_low + 1])
    return AggregatedARMA(ar_low, theta, s2, G[: lags + 1], k, w, (ar_, ma_, float(sigma2)))


# -- VAR -----------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class AggregatedVAR:
    """The low-frequency process a high-frequency VAR implies: ``autocovariances`` (lags by K by K), and, for a VAR(1),
    the exact VARMA(1, 1) (``ar``, ``ma``, ``sigma``: for single periods the MA is zero, a VAR(1)); ``projection(p)``
    gives the best linear VAR(p) of any order."""

    autocovariances: np.ndarray
    k: int
    weights: np.ndarray
    ar: np.ndarray | None
    ma: np.ndarray | None
    sigma: np.ndarray | None
    source: tuple[np.ndarray, np.ndarray] | None = None

    @property
    def provenance(self) -> Any:
        """The high-frequency VAR and the aggregation."""
        A, S = self.source if self.source is not None else (None, None)
        return provenance({"A": A, "sigma": S}, {"method": "temporal aggregation of a VAR", "k": self.k,
                          "weights": self.weights}, wraps="pymetrix_mixedfreq.aggregate_var")

    def summary(self) -> Table:
        """The exact low-frequency VARMA(1, 1) of a VAR(1) (else the VAR(1) projection) and the aggregate's variance."""
        K = self.autocovariances.shape[1]
        names = [f"y{i + 1}" for i in range(K)]
        if self.ar is not None:
            parts, title = [("AR", self.ar), ("MA", self.ma), ("Sigma", self.sigma)], "Temporally aggregated VAR(1): VARMA(1, 1)"
            notes = [f"The implied autocovariances match the aggregate's to {self.check():.2e}"]
        else:
            coefs, sig = self.projection(1)
            parts, title = [("AR", coefs[0]), ("Sigma", sig)], "Temporally aggregated VAR: best linear VAR(1)"
            notes = ["The aggregate of a VAR of order above one is a VARMA; this is its population VAR(1) projection "
                     "(projection(p) for other orders)"]
        parts.append(("Variance", self.autocovariances[0]))
        rows, index = [], []
        for label, M in parts:
            for i in range(K):
                index.append(f"{label} {names[i]}")
                rows.append([float(v) for v in M[i]])
        notes.insert(0, f"Aggregated over k = {self.k} with weights {np.array2string(self.weights, precision=3)}")
        return Table(names, rows, index=index, title=title, notes=notes)

    def projection(self, p: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """The population Yule-Walker VAR(p) of the aggregate: (coefficients p by K by K, innovation covariance)."""
        G = self.autocovariances
        if p < 1 or p >= len(G):
            raise SpecificationError(f"p is between 1 and {len(G) - 1}")
        K = G.shape[1]
        big = np.block([[_gamma(G, j - i) for j in range(p)] for i in range(p)])  # E[x x'], x = (Y(t-1), ..., Y(t-p))
        rhs = np.hstack([G[i + 1] for i in range(p)])  # E[Y(t) x']
        B = linalg.solve(big.T, rhs.T).T
        coefs = np.stack([B[:, i * K : (i + 1) * K] for i in range(p)])
        sigma = G[0] - B @ rhs.T
        return coefs, (sigma + sigma.T) / 2

    def check(self, lags: int = 4) -> float:
        """For the exact VARMA(1, 1): the largest difference between its autocovariances and the aggregate's."""
        if self.ar is None:
            raise SpecificationError("the exact low-frequency VARMA is computed for a high-frequency VAR(1) only")
        K = self.ar.shape[0]
        T = np.block([[self.ar, self.ma], [np.zeros((K, 2 * K))]])
        R = np.vstack([np.eye(K), np.eye(K)])
        RQR = R @ self.sigma @ R.T
        J = np.hstack([np.eye(K), np.zeros((K, K))])
        implied = _acov_from_companion(T, RQR, J, lags)
        return float(np.max(np.abs(implied - self.autocovariances[: lags + 1])))


def aggregate_var(A: Any, sigma: Any, k: int = 3, conversion: str = "sum", weights: Any = None, lags: int = 8) -> AggregatedVAR:
    """The low-frequency process implied by the VAR(p) y(t) = A_1 y(t-1) + ... + A_p y(t-p) + e(t), var e = ``sigma``,
    observed every ``k`` periods as a sum, average, first or last period (or ``weights``). Its autocovariances, exactly;
    for a VAR(1) the exact VARMA(1, 1) with AR A^k (Lutkepohl 1987: a VAR(1) sampled at single periods stays a VAR(1),
    with innovation covariance sum_j A^j sigma A^j'; sums and averages add an MA(1)); for any order, ``projection``."""
    k = _check_k(k)
    w = _weights(k, conversion, weights)
    A_ = np.asarray(A, dtype=float)
    if A_.ndim == 2:
        A_ = A_[None]
    p, K, _ = A_.shape
    S = np.asarray(sigma, dtype=float)
    if S.shape != (K, K):
        raise SpecificationError(f"sigma is {K} by {K}, not {S.shape}")
    T = np.zeros((K * p, K * p))
    T[:K] = np.hstack(list(A_))
    T[K:, : K * (p - 1)] = np.eye(K * (p - 1))
    _stationary(T, "VAR")
    RQR = np.zeros((K * p, K * p))
    RQR[:K, :K] = S
    J = np.hstack([np.eye(K), np.zeros((K, K * (p - 1)))])
    reach = (lags + 2) * k + k
    acov = _acov_from_companion(T, RQR, J, reach)
    G = _aggregate_acov(acov, w, lags + 1)
    ar = ma = sig = None
    if p == 1:
        ar = np.linalg.matrix_power(A_[0], k)
        c0 = G[0] - ar @ G[1].T - G[1] @ ar.T + ar @ G[0] @ ar.T  # var(W), W(tau) = Y(tau) - A^k Y(tau-1)
        c1 = _w_cov1(G, ar)
        ma, sig = _vma1(c0, c1)
    return AggregatedVAR(G[: lags + 1], k, w, ar, ma, sig, (A_, S))


def _w_cov1(G: np.ndarray, B: np.ndarray) -> np.ndarray:
    """E[W(t+1) W(t)'] for W(t) = Y(t) - B Y(t-1): G1 - B G0 - G2 B' + B G1 B'."""
    g = lambda m: _gamma(G, m)  # noqa: E731
    return g(1) - B @ g(0) - g(2) @ B.T + B @ g(1) @ B.T


def _vma1(c0: np.ndarray, c1: np.ndarray, iterations: int = 10_000) -> tuple[np.ndarray, np.ndarray]:
    """Theta and Omega with Omega + Theta Omega Theta' = c0 and Theta Omega = c1 (the invertible solution): the
    fixed point Omega = c0 - c1 Omega^-1 c1' from Omega = c0."""
    K = c0.shape[0]
    if np.max(np.abs(c1)) < 1e-14 * max(np.max(np.abs(c0)), 1e-300):
        return np.zeros((K, K)), c0
    omega = c0.copy()
    for _ in range(iterations):
        new = c0 - c1 @ np.linalg.solve(omega, c1.T)
        new = (new + new.T) / 2
        if np.max(np.abs(new - omega)) < 1e-14 * np.max(np.abs(c0)):
            omega = new
            break
        omega = new
    theta = c1 @ np.linalg.inv(omega)
    return theta, omega
