"""The state-space form shared by the plugin's models: a high-frequency dynamic regression observed through its
low-frequency aggregates and, optionally, noisy indicators of it.

    y[t] = rho_1 y[t-1] + rho_2 y[t-2] + x[t]'b + shift[t] + u[t]
    u[t] = phi u[t-1] + e[t]          (or u[t] = e[t])                    e[t] ~ N(0, sigma^2)
    Y[a] = sum over a's span of w[t] y[t]                                 (observed exactly)
    z_j[t] = a_j + l_j y[t] + v_j[t]                                      v_j[t] ~ N(0, sigma^2 kappa_j)

The state is (y[t], y[t-1] when there are two lags, u[t] with AR(1) errors, b, a, cumulator). The coefficients b
and the indicators' intercepts a are states with a diffuse start, so the filter estimates them by GLS for given
(rho, phi, l, kappa), and so are the first values of y when it has lags (their starting values are unknown): the
profile likelihood is concentrated over them and over sigma^2. The cumulator adds w[t] y[t] over each low-frequency
span and restarts with the next, so an annual value is a sum (or average, or a single quarter) of the latent quarters,
never an observation of the fourth quarter.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pymetrix.errors import SpecificationError
from pymetrix.extension import TimeVaryingSystem
from scipy import optimize


def spans(C: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each period's weight, whether it starts a span, and each row's last period, for an aggregation matrix whose rows
    weight separate contiguous spans."""
    n = C.shape[1]
    w, start, end = np.zeros(n), np.zeros(n, bool), []
    taken = np.zeros(n, bool)
    for i, row in enumerate(C):
        where = np.flatnonzero(row)
        if not where.size:
            raise SpecificationError(f"low-frequency value {i} covers no high-frequency period")
        a, b = int(where[0]), int(where[-1])
        if taken[a : b + 1].any():
            raise SpecificationError("two low-frequency values cover the same high-frequency periods: each must cover a "
                                     "span of its own")
        taken[a : b + 1] = True
        w[a : b + 1] = row[a : b + 1]
        start[a] = True
        end.append(b)
    return w, start, np.asarray(end, dtype=int)


@dataclass(frozen=True)
class Layout:
    """Where each part sits in the state vector."""

    y: int
    lag: int | None
    u: int | None
    b: slice
    a: slice
    cum: int
    m: int
    diffuse_start: int  # the number of diffuse columns for y's starting values (before b's and a's)
    offset: int = 0  # with two lags the system starts at the second period, y's first two values diffuse


def layout(k: int, lags: int, ar_errors: bool, indicators: int) -> Layout:
    i = 1
    lag = None
    if lags == 2:
        lag, i = i, i + 1
    u = None
    if ar_errors:
        u, i = i, i + 1
    b = slice(i, i + k)
    i += k
    a = slice(i, i + indicators)
    i += indicators
    return Layout(0, lag, u, b, a, i, i + 1, lags, 1 if lags == 2 else 0)


def build(X: np.ndarray, C: np.ndarray, rho: tuple[float, ...], phi: float | None, loadings: np.ndarray,
          kappa: np.ndarray, shift: np.ndarray | None = None, beta: np.ndarray | None = None) -> tuple[TimeVaryingSystem, Layout]:
    """The system for given dynamics (``rho``: the lag coefficients, none to two; ``phi``: AR(1) errors or None), the
    indicators' loadings and variance ratios, a known ``shift`` in y's equation, and ``beta`` fixed (None: diffuse
    states, estimated by the filter)."""
    n, k = X.shape
    p, J = len(rho), len(loadings)
    if p > 2:
        raise SpecificationError("one or two lags of the dependent variable")
    L = layout(k, p, phi is not None, J)
    m = L.m
    shift = np.zeros(n) if shift is None else np.asarray(shift, dtype=float)
    w, start, end = spans(C)
    off = L.offset
    if off and np.any(end < off):
        raise SpecificationError("with two lags the first high-frequency period cannot end a low-frequency span")
    ns = n - off  # the system's periods: period t of the system is period t + off of the data
    v0 = 1.0 / (1.0 - phi * phi) if phi is not None else 1.0
    T = np.zeros((ns, m, m))
    c = np.zeros((ns, m))
    RQR = np.zeros((ns, m, m))
    for t in range(ns):  # the transition from t to t + 1 (the last is not used)
        u = min(t + off + 1, n - 1)
        Ts = np.zeros((m, m))
        cs = np.zeros(m)
        r = np.zeros(m)
        Ts[L.y, L.y] = rho[0] if p else 0.0
        if p == 2:
            Ts[L.y, L.lag] = rho[1]
            Ts[L.lag, L.y] = 1.0
        Ts[L.y, L.b] = X[u]
        cs[L.y] = shift[u]
        r[L.y] = 1.0
        if L.u is not None:
            Ts[L.u, L.u] = phi
            Ts[L.y, L.u] = phi
            r[L.u] = 1.0
        Ts[L.b, L.b] = np.eye(k)
        Ts[L.a, L.a] = np.eye(J)
        Ts[L.cum] = w[u] * Ts[L.y]
        Ts[L.cum, L.cum] = 0.0 if start[u] else 1.0
        cs[L.cum] = w[u] * cs[L.y]
        r[L.cum] = w[u]
        T[t], c[t], RQR[t] = Ts, cs, np.outer(r, r)
    q_beta = 0 if beta is not None else k
    q = p + q_beta + J
    A = np.zeros((m, q))
    a0 = np.zeros(m)
    P0 = np.zeros((m, m))
    col = 0
    if p:
        A[L.y, 0] = 1.0  # y's starting values unknown: y[0], or y[1] and y[0] with two lags
        if p == 2:
            A[L.lag, 1] = 1.0
        col = p
    else:
        if beta is None:
            A[L.y, col : col + k] = X[0]
        else:
            a0[L.y] = X[0] @ beta
        a0[L.y] += shift[0]
        P0[L.y, L.y] = v0
        if L.u is not None:
            P0[L.y, L.u] = P0[L.u, L.y] = v0
    if L.u is not None:
        P0[L.u, L.u] = v0
    if beta is None:
        A[L.b, col : col + k] = np.eye(k)
        col += k
    else:
        a0[L.b] = beta
    A[L.a, col : col + J] = np.eye(J)
    A[L.cum] = w[off] * A[L.y] + (w[0] * A[L.lag] if off and not start[off] else 0.0)
    a0[L.cum] = w[off] * a0[L.y]
    P0[L.cum] = w[off] * P0[L.y]
    P0[:, L.cum] = P0[L.cum]
    P0[L.cum, L.cum] = w[off] ** 2 * P0[L.y, L.y]
    Z = np.zeros((1 + J, m))
    Z[0, L.cum] = 1.0
    H = np.zeros((1 + J, 1 + J))
    for j in range(J):
        Z[1 + j, L.y] = loadings[j]
        Z[1 + j, L.a.start + j] = 1.0
        H[1 + j, 1 + j] = kappa[j]
    return TimeVaryingSystem.build(ns, Z=Z, T=T, RQR=RQR, H=H, c=c, a0=a0, P0=P0, A=A), L


def data(C: np.ndarray, y_low: np.ndarray, indicators: np.ndarray) -> np.ndarray:
    """The observations on the high-frequency calendar: the low-frequency values at their spans' last periods, then
    the indicators (NaN where missing)."""
    n = C.shape[1]
    _, _, end = spans(C)
    out = np.full((n, 1 + indicators.shape[1]), np.nan)
    out[end, 0] = y_low
    out[:, 1:] = indicators
    return out


def concentrated(system: TimeVaryingSystem, y: np.ndarray) -> tuple[float, float, int]:
    """The log likelihood concentrated over sigma^2 (and the diffuse states, at their GLS estimates), sigma^2's
    estimate and the number of observations."""
    wrss, logdet, n = system.profile_terms(y)
    sigma2 = wrss / n
    if not np.isfinite(sigma2) or sigma2 <= 0:
        return -np.inf, sigma2, n
    return -n / 2 * (np.log(2 * np.pi * sigma2) + 1) - logdet / 2, sigma2, n


def polished(fun, x0: np.ndarray, bounds) -> optimize.OptimizeResult:
    """L-BFGS-B at its default tolerances, then again from there at tight ones; the better point is kept.

    These likelihoods are flat near the top, and the default stopping rule can leave the maximum a few units in the
    fourth decimal away (rho 0.384 against 0.391 on tempdisagg's two-indicator Chow-Lin case). Tight tolerances from
    the start can end in a line-search failure at the maximum, which L-BFGS-B reports as not converged, so
    convergence is judged by the first run and the second only polishes."""
    first = optimize.minimize(fun, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 500})
    if not np.isfinite(first.fun):
        return first
    second = optimize.minimize(fun, first.x, method="L-BFGS-B", bounds=bounds, jac="3-point",
                               options={"maxiter": 500, "ftol": 1e-13, "gtol": 1e-8})
    if np.isfinite(second.fun) and second.fun <= first.fun:
        return optimize.OptimizeResult(x=second.x, fun=second.fun, success=bool(first.success or second.success))
    return first


def best_run(runs: list[tuple[np.ndarray, float, bool]]) -> tuple[np.ndarray, float, bool] | None:
    """The run with the highest log likelihood, from ``(x, loglike, success)`` per start, converged if any run that
    reached that maximum (to a relative 1e-6) converged: starts that end at the same maximum differ only in far
    decimals, and which of them comes out on top should not decide whether the estimate converged."""
    runs = [r for r in runs if np.isfinite(r[1])]
    if not runs:
        return None
    x, ll, _ = max(runs, key=lambda r: r[1])
    near = ll - 1e-6 * max(1.0, abs(ll))
    return x, ll, any(ok for _, value, ok in runs if value >= near)
