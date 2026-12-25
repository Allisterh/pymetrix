"""A dynamic factor model with annual targets (brief section 18): quarterly (or monthly) GDP components that nobody
has ever observed at that frequency, estimated from their annual values, the national-accounts identity that adds
them up, and the common factors of a panel of high-frequency indicators with a ragged edge.

    fit = AnnualTargetDFM(["cons", "inv", "gov"], indicators=["ip", "retail", "imports", "credit"], total="gdp",
                          factors=1).fit(annual, quarterly)
    fit.series            # quarterly cons, inv, gov and gdp: each adds up to its annual values, gdp = cons + inv + gov
    fit.sd                # their standard deviations given the data
    fit.draws(500)        # paths, each meeting every annual value and the identity
    fit.factors           # the common factors, as the Kalman smoother estimates them

**The model**, at the indicators' frequency t:

    f[t] = Phi f[t-1] + eta[t]                     eta ~ N(0, Q)          the common factors (a VAR(1))
    x_i[t] = lambda_i' f[t] + e_i[t]               e_i ~ N(0, psi_i)       each standardised indicator
    y_j[t] = mu_j + gamma_j' f[t] + u_j[t]         (form="levels")         each component
    y_j[t] = y_j[t-1] + mu_j + gamma_j' f[t] + u_j[t]  (form="differences": the factors drive its changes)
    u_j[t] = rho_j u_j[t-1] + v_j[t]               v_j ~ N(0, sigma_j^2)  its own (idiosyncratic) part
    Y_j[a] = sum over year a of w[t] y_j[t]        observed exactly        (sum, average, first or last)
    GDP[t] = sum_j y_j[t]                          the identity, exact in every period and every draw

The annual totals of ``total`` (where given) are observed as the sum of the components' annual values, so years with
GDP but no breakdown still count. A component or the total observed at the high frequency for some periods (a
quarterly series that starts late) is measured exactly there. ``mu_j`` and, with ``form="differences"``, the
starting levels have diffuse priors: the filter estimates them (by GLS, given the rest).

**Estimation** is in two steps (Doz, Giannone and Reichlin 2011): the factors' parameters (lambda, psi, Phi, Q) by
principal components of the standardised indicators (missing values filled iteratively, Stock and Watson 2002) and
least squares; then each component's gamma_j, rho_j and sigma_j by maximum likelihood of the whole system, the
factors as states, so the components' quarters come from the indicators through the factors and are tied to the
annual values by the cumulators. Experimental: with few years, the components' loadings rest on the annual data
alone and can be weakly determined; ``summary()`` gives their standard errors from the likelihood's curvature.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from pymetrix import Dataset, Paths, Table
from pymetrix.errors import DataError, NotFoundError, SpecificationError
from pymetrix.extension import (TimeVaryingSystem, conversion_for, conversion_matrix, numerical_hessian,
                                random_number_generator)
from scipy import linalg

from ._provenance import provenance
from ._system import best_run, polished, spans

FORMS = ("levels", "differences")
RHO_BOUND = 0.99
EXPERIMENTAL = ("Experimental: the components' loadings on the factors rest on the annual values; with few years read "
                "their standard errors before relying on the quarterly pattern")


# -- step 1: the factors ---------------------------------------------------------------------------------------------


def principal_factors(X: np.ndarray, r: int, iterations: int = 200, tol: float = 1e-9) -> tuple[np.ndarray, np.ndarray]:
    """Factors (n by r, F'F/n = I) and loadings (N by r) of the standardised panel X (NaN where missing), by principal
    components with the missing values filled by the fitted common component and the fit repeated until it settles
    (Stock and Watson 2002)."""
    observed = np.isfinite(X)
    filled = np.where(observed, X, 0.0)
    n = len(X)
    previous = np.inf
    for _ in range(iterations):
        U, s, Vt = np.linalg.svd(filled, full_matrices=False)
        F = U[:, :r] * np.sqrt(n)
        L = Vt[:r].T * s[:r] / np.sqrt(n)
        common = F @ L.T
        filled = np.where(observed, X, common)
        loss = float(np.sum((X[observed] - common[observed]) ** 2))
        if abs(previous - loss) <= tol * max(loss, 1.0):
            break
        previous = loss
    sign = np.sign(L.sum(axis=0))  # a factor that most indicators load on positively: rises with them
    sign[sign == 0] = 1.0
    return F * sign, L * sign


def _stationary_cov(T: np.ndarray, Q: np.ndarray) -> np.ndarray:
    return linalg.solve_discrete_lyapunov(T, Q)


@dataclass(frozen=True)
class _Factors:
    """The factor block, estimated in step 1."""

    loadings: np.ndarray  # N by r
    psi: np.ndarray  # N
    Phi: np.ndarray  # r by r
    Q: np.ndarray  # r by r
    F: np.ndarray  # n by r: the principal-components estimate (starting values, and for the summary)
    center: np.ndarray  # the indicators' means and standard deviations used to standardise them
    scale: np.ndarray


def _factor_block(X: np.ndarray, r: int, names: Sequence[str] | None = None) -> _Factors:
    seen = np.isfinite(X).any(axis=0)
    names = list(names) if names is not None else [f"indicator {j + 1}" for j in range(X.shape[1])]
    if not seen.all():
        raise DataError(f"{names[int(np.flatnonzero(~seen)[0])]} has no values in the sample: drop it")
    center = np.nanmean(X, axis=0)
    scale = np.nanstd(X, axis=0)
    if np.any(~(scale > 0)):
        raise DataError(f"{names[int(np.flatnonzero(~(scale > 0))[0])]} does not vary over the sample: drop it")
    Xs = (X - center) / scale
    F, L = principal_factors(Xs, r)
    resid = Xs - F @ L.T
    psi = np.array([np.nanmean(resid[:, i] ** 2) for i in range(X.shape[1])])
    psi = np.maximum(psi, 1e-3)
    Y, Z = F[1:], F[:-1]
    Phi = np.linalg.lstsq(Z, Y, rcond=None)[0].T
    rad = np.max(np.abs(np.linalg.eigvals(Phi)))
    if rad >= 0.98:
        Phi = Phi * 0.98 / rad  # keep the factor VAR stationary (its start is the stationary distribution)
    E = Y - Z @ Phi.T
    Q = E.T @ E / len(E)
    return _Factors(L, psi, Phi, (Q + Q.T) / 2, F, center, scale)


# -- the state-space form ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Layout:
    r: int
    J: int
    form: str

    @property
    def f(self) -> slice:
        return slice(0, self.r)

    @property
    def u(self) -> slice:
        return slice(self.r, self.r + self.J)

    @property
    def mu(self) -> slice:
        return slice(self.r + self.J, self.r + 2 * self.J)

    @property
    def level(self) -> slice:
        a = self.r + 2 * self.J
        return slice(a, a + (self.J if self.form == "differences" else 0))

    @property
    def cum(self) -> slice:
        a = self.level.stop
        return slice(a, a + self.J)

    @property
    def m(self) -> int:
        return self.cum.stop

    @property
    def q(self) -> int:  # diffuse columns: the mu's, and the starting levels
        return self.J * (2 if self.form == "differences" else 1)

    def component(self, gamma: np.ndarray) -> np.ndarray:
        """G (J by m): each component's value in the period from the state."""
        G = np.zeros((self.J, self.m))
        if self.form == "differences":
            G[:, self.level] = np.eye(self.J)
        else:
            G[:, self.f] = gamma
            G[:, self.u] = np.eye(self.J)
            G[:, self.mu] = np.eye(self.J)
        return G


def _system(n: int, w: np.ndarray, start: np.ndarray, lay: _Layout, fac: _Factors, gamma: np.ndarray, rho: np.ndarray,
            sigma2: np.ndarray, high_rows: int, total_high: bool, total_low: bool) -> TimeVaryingSystem:
    """The system for given components' parameters. Observations, in order: each component's annual value (at its
    span's last period), the annual total, each component at the high frequency, the high-frequency total, then the
    indicators."""
    r, J, m = lay.r, lay.J, lay.m
    core = lay.level.stop  # the states other than the cumulators
    Tc = np.zeros((core, core))
    Tc[lay.f, lay.f] = fac.Phi
    Tc[lay.u, lay.u] = np.diag(rho)
    Tc[lay.mu, lay.mu] = np.eye(J)
    Rc = np.zeros((core, r + J))
    Rc[lay.f, :r] = np.eye(r)
    Rc[lay.u, r:] = np.eye(J)
    if lay.form == "differences":  # level' = level + mu + gamma'(Phi f + eta) + rho u + v
        Tc[lay.level, lay.level] = np.eye(J)
        Tc[lay.level, lay.mu] = np.eye(J)
        Tc[lay.level, lay.f] = gamma @ fac.Phi
        Tc[lay.level, lay.u] = np.diag(rho)
        Rc[lay.level, :r] = gamma
        Rc[lay.level, r:] = np.eye(J)
    Qbig = linalg.block_diag(fac.Q, np.diag(sigma2))
    G = lay.component(gamma)[:, :core]
    GT, GR = G @ Tc, G @ Rc  # the next period's components, from this period's state and the disturbances
    T = np.zeros((n, m, m))
    RQR = np.zeros((n, m, m))
    for t in range(n):
        u = min(t + 1, n - 1)
        Tt = np.zeros((m, m))
        Tt[:core, :core] = Tc
        Rt = np.zeros((m, r + J))
        Rt[:core] = Rc
        Tt[lay.cum, :core] = w[u] * GT
        if not start[u]:
            Tt[lay.cum, lay.cum] = np.eye(J)
        Rt[lay.cum] = w[u] * GR
        T[t], RQR[t] = Tt, Rt @ Qbig @ Rt.T
    # the start: factors and u stationary, mu and the starting levels diffuse, the cumulators w[0] times the components
    P0c = np.zeros((core, core))
    P0c[lay.f, lay.f] = _stationary_cov(fac.Phi, fac.Q)
    P0c[lay.u, lay.u] = np.diag(sigma2 / (1 - rho**2))
    Ac = np.zeros((core, lay.q))
    Ac[lay.mu, :J] = np.eye(J)
    if lay.form == "differences":
        Ac[lay.level, J:] = np.eye(J)
    M = np.vstack([np.eye(core), w[0] * G])  # all states from the core ones at the start
    P0 = M @ P0c @ M.T
    A = M @ Ac
    N = len(fac.psi)
    rows = J + int(total_low) + (J if high_rows else 0) + int(total_high) + N
    Z = np.zeros((rows, m))
    H = np.zeros((rows, rows))
    i = 0
    Z[i : i + J, lay.cum] = np.eye(J)
    i += J
    if total_low:
        Z[i, lay.cum] = 1.0
        i += 1
    Gfull = lay.component(gamma)
    if high_rows:
        Z[i : i + J] = Gfull
        i += J
    if total_high:
        Z[i] = Gfull.sum(axis=0)
        i += 1
    Z[i:, lay.f] = fac.loadings
    H[i:, i:] = np.diag(fac.psi)
    return TimeVaryingSystem.build(n, Z=Z, T=T, RQR=RQR, H=H, P0=P0, A=A)


# -- the specification ------------------------------------------------------------------------------------------------


def _names(value: Any, what: str) -> list[str]:
    if value is None:
        return []
    out = [value] if isinstance(value, str) else list(value)
    if not all(isinstance(v, str) for v in out):
        raise SpecificationError(f"{what} are series names")
    return out


@dataclass(frozen=True)
class AnnualTargetDFM:
    """A dynamic factor model of high-frequency indicators whose targets, the ``components`` (and their ``total``),
    are observed only as annual (low-frequency) values. See the module notes.

    ``components``: the annual series to disaggregate (one, or the parts of a total); ``indicators``: the
    high-frequency series (stationary: growth rates, surveys); ``total``: the annual series equal to the components'
    sum (optional); ``factors``: how many common factors; ``form``: "differences" (the factors drive the components'
    changes, for levels that trend, the default) or "levels"; ``errors``: "ar1" or "white" for each component's own
    part; ``conversion``: how an annual value is made of its periods ("sum", "average", "first", "last"; default from
    the first component's measure, else a sum); ``fixed``: parameters held at given values (``gamma:cons``,
    ``gamma:cons:2`` for the second factor, ``rho:cons``, ``sigma:cons``)."""

    components: Sequence[str]
    indicators: Sequence[str]
    total: str | None = None
    factors: int = 1
    form: str = "differences"
    errors: str = "ar1"
    conversion: str | None = None
    fixed: Mapping[str, float] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "components", tuple(_names(self.components, "components")))
        object.__setattr__(self, "indicators", tuple(_names(self.indicators, "indicators")))
        if not self.components:
            raise SpecificationError("give at least one component")
        if not self.indicators:
            raise SpecificationError("give the high-frequency indicators")
        if self.total is not None and self.total in self.components:
            raise SpecificationError("the total is not one of its components")
        if self.form not in FORMS:
            raise SpecificationError(f"form is one of {', '.join(FORMS)}, not {self.form!r}")
        if self.errors not in ("ar1", "white"):
            raise SpecificationError(f"errors is 'ar1' or 'white', not {self.errors!r}")
        if not isinstance(self.factors, (int, np.integer)) or isinstance(self.factors, bool) or self.factors < 1:
            raise SpecificationError(f"factors is a number of factors, 1 or more, not {self.factors!r}")
        if self.factors > len(self.indicators):
            raise SpecificationError("more factors than indicators")
        known = set(self.parameter_names())
        unknown = [k for k in (self.fixed or {}) if k not in known]
        if unknown:
            raise SpecificationError(f"fixed names {', '.join(unknown)}; the parameters are {', '.join(sorted(known))}")

    def parameter_names(self) -> list[str]:
        out = []
        for c in self.components:
            out += [f"gamma:{c}"] if self.factors == 1 else [f"gamma:{c}:{k + 1}" for k in range(self.factors)]
            if self.errors == "ar1":
                out.append(f"rho:{c}")
            out.append(f"sigma:{c}")
        return out

    def fit(self, low: Dataset, high: Dataset) -> FittedAnnualTargetDFM:
        """Estimate on the annual (low-frequency) data ``low`` and the indicators' data ``high``: the sample is the
        indicators' periods from the first annual value's span to their last observation (the ragged edge
        extrapolated); annual values outside it are not used."""
        prep = _prepare(self, low, high)
        return _estimate(self, prep)


@dataclass(frozen=True)
class _Prepared:
    index: pd.PeriodIndex
    low_index: pd.PeriodIndex
    conversion: str
    C: np.ndarray
    w: np.ndarray
    start: np.ndarray
    end: np.ndarray
    y: np.ndarray  # the observations on the high-frequency calendar
    high_rows: bool
    total_high: bool
    total_low: bool
    factors: _Factors
    dropped: tuple[str, ...]  # notes on redundant observations dropped


def _prepare(spec: AnnualTargetDFM, low: Dataset, high: Dataset) -> _Prepared:
    comps, ind = list(spec.components), list(spec.indicators)
    for name in comps + ([spec.total] if spec.total else []):
        if name not in low.names:
            raise NotFoundError(f"no {name!r} in the low-frequency data")
    missing = [z for z in ind if z not in high.names]
    if missing:
        raise NotFoundError(f"no indicator {missing[0]!r} in the high-frequency data")
    hi_all = pd.PeriodIndex(high.frame.index)
    X_all = np.column_stack([high[z].reindex(hi_all).to_numpy(float) for z in ind])
    seen = np.isfinite(X_all).any(axis=1)
    if not seen.any():
        raise DataError("the indicators have no observations")
    first, last = np.flatnonzero(seen)[[0, -1]]
    hi = hi_all[first : last + 1]
    lo_all = pd.PeriodIndex(low.frame.index)
    targets = comps + ([spec.total] if spec.total else [])
    frame = pd.DataFrame({n: low[n].reindex(lo_all).to_numpy(float) for n in targets}, index=lo_all)
    frame = frame[frame.notna().any(axis=1)]
    if len(lo_all) and lo_all[0].end_time <= lo_all[0].asfreq(hi.freqstr, "s").end_time:
        raise SpecificationError(f"the low-frequency data are by {lo_all.freqstr} and the indicators by {hi.freqstr}: "
                                 "the annual (low-frequency) data need a lower frequency than the indicators'")
    covered = [p for p in frame.index if p.start_time >= hi[0].start_time and p.end_time <= hi[-1].end_time]
    if len(covered) < 5:
        raise DataError(f"only {len(covered)} annual values fall within the indicators' sample: too few")
    skip = int(np.searchsorted(hi.start_time, pd.PeriodIndex(covered)[0].start_time))
    hi = hi[skip:]
    X = X_all[first + skip : last + 1]
    # the low-frequency periods: every one within the sample (spans restart the cumulators even when not observed)
    lo = pd.period_range(pd.PeriodIndex(covered)[0], hi[-1].asfreq(pd.PeriodIndex(covered).freqstr), freq=pd.PeriodIndex(covered).freq)
    lo = pd.PeriodIndex([p for p in lo if p.end_time <= hi[-1].end_time])
    conv, _ = conversion_for(spec.conversion, low, comps[0])
    C = conversion_matrix(lo, hi, conv)
    w, start, end = spans(C)  # periods after the last full year (the ragged edge) have weight 0: never observed
    n, J = len(hi), len(comps)
    sub = frame.reindex(lo)
    never = [n for n in targets if not sub[n].notna().any()]
    if never:
        raise DataError(f"{never[0]} has no low-frequency value within the indicators' sample: drop it or give its values")
    Ylow = sub[comps].to_numpy(float)
    Tlow = sub[spec.total].to_numpy(float) if spec.total else None
    notes = []
    if Tlow is not None:
        complete = np.isfinite(Ylow).all(axis=1) & np.isfinite(Tlow)
        gap = np.abs(Ylow[complete].sum(axis=1) - Tlow[complete])
        scale = np.maximum(np.abs(Tlow[complete]), 1.0)
        bad = np.flatnonzero(gap > 1e-6 * scale)
        if bad.size:
            year = lo[np.flatnonzero(complete)[bad[0]]]
            raise DataError(f"{spec.total} is not the sum of {', '.join(comps)} in {year} (off by "
                            f"{gap[bad[0]]:.6g}): the identity cannot hold; fix the data or leave the total out")
        if complete.any():
            Tlow = Tlow.copy()
            Tlow[complete] = np.nan  # redundant where every component is observed
            notes.append(f"{spec.total}'s annual value is used only in years without the full breakdown "
                         f"({int((~complete & np.isfinite(sub[spec.total].to_numpy(float))).sum())} years)")
        if not np.isfinite(Tlow).any():
            Tlow = None
    in_high = [c for c in comps if c in high.names]
    high_rows = bool(in_high)
    total_high = bool(spec.total and spec.total in high.names)
    cols = J + int(Tlow is not None) + (J if high_rows else 0) + int(total_high) + len(ind)
    y = np.full((n, cols), np.nan)
    y[end, :J] = Ylow[: len(end)]
    i = J
    if Tlow is not None:
        y[end, i] = Tlow[: len(end)]
        i += 1
    if high_rows:
        for j, c in enumerate(comps):
            if c in high.names:
                y[:, i + j] = high[c].reindex(hi).to_numpy(float)
        i += J
    if total_high:
        y[:, i] = high[spec.total].reindex(hi).to_numpy(float)
        i += 1
    fac = _factor_block(X, int(spec.factors), ind)
    y[:, i:] = (X - fac.center) / fac.scale
    if high_rows or total_high:
        _check_high(y, end, start, w, J, Tlow is not None, high_rows, total_high, comps, spec.total, lo)
    return _Prepared(hi, lo, conv, C, w, start, end, y, high_rows, total_high, Tlow is not None, fac, tuple(notes))


def _check_high(y, end, start, w, J, total_low, high_rows, total_high, comps, total, lo) -> None:
    """Where a series is observed in every period of a year as well as for the year, the two must agree, and the
    observation they make redundant is dropped (with exact observations a redundant one leaves the filter singular):
    a component's annual value given all its periods; the annual total given the total's periods; and, when the
    total's periods and every component's annual value are known, one component's annual value (implied by the
    others and the total)."""
    starts = np.flatnonzero(start)
    col = J + int(total_low)
    tcol = col + (J if high_rows else 0)

    def full(c, s, e):
        values = y[s : e + 1, c]
        return float(w[s : e + 1] @ values) if np.isfinite(values).all() else None

    for a, e in enumerate(end):
        s = int(starts[starts <= e].max())
        for j in range(J if high_rows else 0):
            agg = full(col + j, s, e)
            if agg is not None and np.isfinite(y[e, j]):
                if abs(agg - y[e, j]) > 1e-6 * max(abs(y[e, j]), 1.0):
                    raise DataError(f"{comps[j]}'s high-frequency values do not add up to its value for {lo[a]}")
                y[e, j] = np.nan
        if not total_high:
            continue
        agg = full(tcol, s, e)
        if agg is None:
            continue
        if total_low and np.isfinite(y[e, J]):
            if abs(agg - y[e, J]) > 1e-6 * max(abs(y[e, J]), 1.0):
                raise DataError(f"{total}'s high-frequency values do not add up to its value for {lo[a]}")
            y[e, J] = np.nan
        known = [j for j in range(J) if np.isfinite(y[e, j]) or (high_rows and full(col + j, s, e) is not None)]
        if len(known) == J:
            parts = sum(y[e, j] if np.isfinite(y[e, j]) else full(col + j, s, e) for j in range(J))
            if abs(agg - parts) > 1e-6 * max(abs(agg), 1.0):
                raise DataError(f"{total}'s high-frequency values do not add up to its components' values for {lo[a]}")
            annual = [j for j in range(J) if np.isfinite(y[e, j])]
            if annual:
                y[e, annual[-1]] = np.nan
            else:  # every component known period by period: drop the total's last period instead
                y[e, tcol] = np.nan


# -- estimation --------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Problem:
    spec: AnnualTargetDFM
    prep: _Prepared

    @property
    def lay(self) -> _Layout:
        return _Layout(int(self.spec.factors), len(self.spec.components), self.spec.form)

    @property
    def free(self) -> list[str]:
        fixed = self.spec.fixed or {}
        return [n for n in self.spec.parameter_names() if n not in fixed]

    def values(self, vec: np.ndarray) -> dict[str, float]:
        out = {k: float(v) for k, v in (self.spec.fixed or {}).items()}
        for name, v in zip(self.free, vec):
            out[name] = float(np.exp(v)) if name.startswith("sigma:") else float(np.tanh(v) * RHO_BOUND) if name.startswith("rho:") else float(v)
        return out

    def internal(self, values: Mapping[str, float]) -> np.ndarray:
        out = []
        for name in self.free:
            v = values[name]
            out.append(np.log(v) if name.startswith("sigma:") else np.arctanh(v / RHO_BOUND) if name.startswith("rho:") else v)
        return np.asarray(out, dtype=float)

    def unpack(self, values: Mapping[str, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r = int(self.spec.factors)
        comps = self.spec.components
        gamma = np.array([[values[f"gamma:{c}"]] if r == 1 else [values[f"gamma:{c}:{k + 1}"] for k in range(r)] for c in comps])
        rho = np.array([values.get(f"rho:{c}", 0.0) for c in comps])
        sigma2 = np.array([values[f"sigma:{c}"] ** 2 for c in comps])
        return gamma, rho, sigma2

    def system(self, values: Mapping[str, float]) -> TimeVaryingSystem:
        p = self.prep
        gamma, rho, sigma2 = self.unpack(values)
        return _system(len(p.index), p.w, p.start, self.lay, p.factors, gamma, rho, sigma2, p.high_rows, p.total_high,
                       p.total_low)

    def loglike(self, vec: np.ndarray) -> float:
        try:
            wrss, logdet, n = self.system(self.values(vec)).profile_terms(self.prep.y)
        except (SpecificationError, np.linalg.LinAlgError, ValueError):
            return -np.inf
        out = -0.5 * (n * np.log(2 * np.pi) + logdet + wrss)
        return float(out) if np.isfinite(out) else -np.inf

    def starts(self) -> list[np.ndarray]:
        """From annual regressions of each component (or its changes) on the factors' annual aggregates."""
        p = self.prep
        Fa = p.C @ p.factors.F
        base: dict[str, float] = {}
        for j, c in enumerate(self.spec.components):
            Y = p.y[p.end, j]
            ok = np.isfinite(Y)
            k = p.C.sum(axis=1)
            if self.spec.form == "differences":
                Yd, Fd, kd, okd = np.diff(Y), Fa[1:], k[1:] ** 2, ok[1:] & ok[:-1]
            else:
                Yd, Fd, kd, okd = Y, Fa, k, ok
            g = np.zeros(int(self.spec.factors))
            s = max(float(np.nanstd(Yd)) / max(np.sqrt(np.mean(kd)), 1.0), 1e-3)
            if okd.sum() > int(self.spec.factors) + 2:
                D = np.column_stack([kd[okd], Fd[okd]])
                coef, *_ = np.linalg.lstsq(D, Yd[okd], rcond=None)
                g = coef[1:] / max(float(np.mean(kd)), 1.0)
                e = Yd[okd] - D @ coef
                s = max(float(np.std(e)) / max(np.sqrt(np.mean(kd)), 1.0), 1e-3)
            for i in range(int(self.spec.factors)):
                base[f"gamma:{c}" if self.spec.factors == 1 else f"gamma:{c}:{i + 1}"] = float(g[i])
            base[f"rho:{c}"] = 0.5
            base[f"sigma:{c}"] = s
        base.update({k: float(v) for k, v in (self.spec.fixed or {}).items()})
        one = self.internal(base)
        two = self.internal({**base, **{k: 0.0 for k in base if k.startswith("rho:")}})
        return [one, two]

    def maximise(self) -> tuple[np.ndarray, float, bool]:
        runs = []
        for x0 in self.starts():
            with np.errstate(all="ignore"):
                res = polished(lambda v: -self.loglike(v), x0, None)
            runs.append((np.asarray(res.x, dtype=float), -float(res.fun), bool(res.success)))
        best = best_run(runs)
        if best is None:
            raise SpecificationError("the likelihood could not be evaluated at the starting values")
        return best


def _estimate(spec: AnnualTargetDFM, prep: _Prepared) -> FittedAnnualTargetDFM:
    problem = _Problem(spec, prep)
    vec, ll, converged = problem.maximise() if problem.free else (np.zeros(0), problem.loglike(np.zeros(0)), True)
    values = problem.values(vec)
    try:
        H = numerical_hessian(problem.loglike, vec) if len(vec) else np.zeros((0, 0))
        cov = np.linalg.inv(-H) if len(vec) else H
    except (np.linalg.LinAlgError, ValueError):
        cov = np.full((len(vec), len(vec)), np.nan)
    return FittedAnnualTargetDFM(spec, prep, values, float(ll), bool(converged), vec, cov)


# -- the result ---------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class FittedAnnualTargetDFM:
    """An annual-target dynamic factor model's estimates: ``series`` (each component and the total by high-frequency
    period), ``sd``, ``factors``, ``params``, ``draws()``, ``summary()``; ``check()`` gives the largest gap between
    the series and the annual values or the identity (zero to rounding)."""

    spec: AnnualTargetDFM
    prepared: _Prepared = field(repr=False)
    values: dict[str, float]
    loglike: float
    converged: bool
    internal: np.ndarray = field(repr=False)
    internal_cov: np.ndarray = field(repr=False)

    @property
    def _problem(self) -> _Problem:
        return _Problem(self.spec, self.prepared)

    @property
    def names(self) -> list[str]:
        return list(self.spec.components) + ([self.spec.total] if self.spec.total else ["total"] if len(self.spec.components) > 1 else [])

    def _outputs(self) -> np.ndarray:
        lay = self._problem.lay
        gamma, _, _ = self._problem.unpack(self.values)
        G = lay.component(gamma)
        return np.vstack([G, G.sum(axis=0)[None]]) if len(self.names) > len(self.spec.components) else G

    def _smoothed(self) -> Any:
        cache = self.__dict__.get("_cache")
        if cache is None:
            system = self._problem.system(self.values)
            W = self._outputs()
            sm = system.smooth(self.prepared.y, np.vstack([W, np.eye(self._problem.lay.m)[self._problem.lay.f]]))
            object.__setattr__(self, "_cache", sm)
            cache = sm
        return cache

    @property
    def series(self) -> pd.DataFrame:
        """Each component and the total by period (the Kalman smoother's mean, the diffuse states at their GLS
        estimates)."""
        k = len(self.names)
        return pd.DataFrame(self._smoothed().mean[:, :k], index=self.prepared.index, columns=self.names)

    @property
    def sd(self) -> pd.DataFrame:
        """Their standard deviations given the data (the diffuse states' estimation error included)."""
        k = len(self.names)
        v = np.einsum("tii->ti", self._smoothed().var)[:, :k]
        return pd.DataFrame(np.sqrt(np.clip(v, 0, None)), index=self.prepared.index, columns=self.names)

    @property
    def factors(self) -> pd.DataFrame:
        k = len(self.names)
        F = self._smoothed().mean[:, k:]
        return pd.DataFrame(F, index=self.prepared.index, columns=[f"factor {i + 1}" for i in range(F.shape[1])])

    @property
    def mu(self) -> pd.Series:
        """Each component's constant mu_j (its drift, in form "differences"): the filter's GLS estimate."""
        delta = self._smoothed().delta
        J = len(self.spec.components)
        return pd.Series(delta[:J], index=list(self.spec.components), name="mu")

    @property
    def params(self) -> pd.Series:
        return pd.Series({**self.values, **{f"mu:{c}": v for c, v in self.mu.items()}}, name="estimate")

    @property
    def bse(self) -> pd.Series:
        """Standard errors of the estimated parameters (the delta method from the likelihood's curvature on the
        internal scale: log sigma, the transformed rho)."""
        p = self._problem
        out = {}
        eps = 1e-6
        for i, name in enumerate(p.free):
            v = self.internal.copy()
            v[i] += eps
            d = (p.values(v)[name] - self.values[name]) / eps
            out[name] = float(np.sqrt(self.internal_cov[i, i]) * abs(d)) if np.isfinite(self.internal_cov[i, i]) and self.internal_cov[i, i] > 0 else np.nan
        dc = self._smoothed().delta_cov
        for j, c in enumerate(self.spec.components):
            out[f"mu:{c}"] = float(np.sqrt(dc[j, j]))
        return pd.Series(out, name="std err")

    def check(self) -> float:
        """The largest gap between the series' annual aggregates and the annual values, and between the total and
        the components' sum."""
        s = self.series
        C = self.prepared.C
        n = C.shape[1]
        gaps = [0.0]
        for j, c in enumerate(self.spec.components):
            Y = self.prepared.y[self.prepared.end, j]
            agg = C @ s[c].to_numpy()[:n]
            ok = np.isfinite(Y[: len(agg)])
            if ok.any():
                gaps.append(float(np.max(np.abs(agg[: len(Y)][ok] - Y[ok]))))
        if len(self.names) > len(self.spec.components):
            gaps.append(float(np.max(np.abs(s[self.names[-1]] - s[list(self.spec.components)].sum(axis=1)))))
        return max(gaps)

    def draws(self, draws: int = 500, seed: int | None = 0) -> Paths:
        """Paths of every component and the total given the data (Durbin and Koopman's simulation smoother, the
        constants and starting levels drawn too, the other parameters held at their estimates). Each meets every
        annual value and the identity."""
        if int(draws) < 1:
            raise SpecificationError(f"draws is a positive number, not {draws!r}")
        rng = random_number_generator(seed)
        system = self._problem.system(self.values)
        W = self._outputs()
        sims = system.simulation_smoother(self.prepared.y, int(draws), rng, W)  # draws by periods by outputs
        n = len(self.prepared.index)
        values = np.concatenate([sims[:, :, k] for k in range(sims.shape[2])], axis=1)
        point = self.series.to_numpy().T.ravel()
        return Paths(values, tuple(self.names), self.prepared.index, point, seed, ("constants and starting levels",),
                     f"annual-target dynamic factor model ({', '.join(self.spec.components)})",
                     notes=(f"{n} periods; the factors' parameters and the components' loadings, rho and sigma held at "
                            "their estimates",))

    def _table(self) -> pd.DataFrame:
        est, se = self.params, self.bse
        frame = pd.DataFrame({"estimate": est, "std err": se.reindex(est.index)})
        return frame

    def summary(self) -> Table:
        frame = self._table()
        p = self.prepared
        notes = [f"Annual-target dynamic factor model: {len(self.spec.components)} components "
                 f"({', '.join(self.spec.components)}){', total ' + self.spec.total if self.spec.total else ''}; "
                 f"{self.spec.factors} factor(s) from {len(self.spec.indicators)} indicators; form {self.spec.form}",
                 f"{len(p.index)} periods ({p.index[0]} to {p.index[-1]}), {len(p.low_index)} low-frequency periods "
                 f"({p.conversion}); log likelihood {self.loglike:.4f}{'' if self.converged else ' (not converged)'}",
                 "Two steps: the factors' parameters by principal components and least squares; the components' by "
                 "maximum likelihood with the factors as states",
                 f"The series meet the annual values and the identity to {self.check():.2e}",
                 *p.dropped, EXPERIMENTAL]
        return Table(["estimate", "std err"], frame.to_numpy().tolist(), index=list(frame.index),
                     title="Annual-target dynamic factor model", notes=notes)

    def loadings(self) -> pd.DataFrame:
        """The indicators' loadings on the factors and their idiosyncratic variances (standardised indicators)."""
        f = self.prepared.factors
        frame = pd.DataFrame(f.loadings, index=list(self.spec.indicators),
                             columns=[f"factor {i + 1}" for i in range(f.loadings.shape[1])])
        frame["idiosyncratic variance"] = f.psi
        return frame

    def to_dataset(self) -> Dataset:
        return Dataset.from_frame(self.series)

    @property
    def provenance(self) -> Any:
        p = self.prepared
        return provenance(self.spec, {"method": "annual-target dynamic factor model (two steps, state space)",
                                      "sample": f"{p.index[0]} to {p.index[-1]}", "conversion": p.conversion,
                                      "loglike": float(self.loglike)},
                          wraps="pymetrix_mixedfreq.AnnualTargetDFM", converged=bool(self.converged))


# -- an example economy -------------------------------------------------------------------------------------------------


def example_economy(years: int = 25, seed: int | None = 0, indicators: int = 6, edge: int = 2) -> tuple[Dataset, Dataset, Dataset]:
    """A simulated economy whose GDP has never been measured quarterly: ``annual`` (consumption ``cons``, investment
    ``inv`` and government ``gov`` from the sixth year on, ``gdp`` their sum in every year), ``quarterly``
    (``indicators`` growth-rate indicators of one common factor, the last ``edge`` quarters beyond the last year and
    some indicators starting late), and ``truth``: the quarterly components and GDP the annual values were made of.

        annual, quarterly, truth = example_economy()
    """
    rng = random_number_generator(seed)
    n = 4 * years + edge
    f = np.zeros(n)
    for t in range(1, n):
        f[t] = 0.7 * f[t - 1] + rng.standard_normal()
    gamma, mu = np.array([0.6, 0.9, 0.1]), np.array([0.8, 0.3, 0.2])
    levels = np.array([100.0, 30.0, 20.0])
    y = np.empty((n, 3))
    u = np.zeros(3)
    for t in range(n):
        u = 0.3 * u + rng.standard_normal(3) * np.array([0.3, 0.6, 0.15])
        levels = levels + mu + gamma * f[t] + u
        y[t] = levels
    load = np.linspace(1.0, 0.4, indicators)
    X = f[:, None] * load[None, :] + rng.standard_normal((n, indicators)) * 0.6
    X[: 8, indicators - 1] = np.nan  # an indicator that starts two years late
    X[-1, : indicators // 2] = np.nan  # and a ragged edge
    hi = pd.period_range("2000Q1", periods=n, freq="Q", name="time")
    lo = pd.period_range("2000", periods=years, freq="Y", name="time")
    A = y[: 4 * years].reshape(years, 4, 3).sum(axis=1)
    comps = {name: A[:, j].copy() for j, name in enumerate(("cons", "inv", "gov"))}
    for v in comps.values():
        v[:5] = np.nan  # the breakdown starts in the sixth year
    annual = Dataset.from_frame(pd.DataFrame({**comps, "gdp": A.sum(axis=1)}, index=lo))
    quarterly = Dataset.from_frame(pd.DataFrame({f"x{i + 1}": X[:, i] for i in range(indicators)}, index=hi))
    truth = Dataset.from_frame(pd.DataFrame({"cons": y[:, 0], "inv": y[:, 1], "gov": y[:, 2], "gdp": y.sum(axis=1)}, index=hi))
    return annual, quarterly, truth
