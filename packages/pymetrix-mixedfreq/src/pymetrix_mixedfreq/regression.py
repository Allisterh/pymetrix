"""Mixed-frequency dynamic regression (brief section 16) and error-correction models (section 17): a quarterly
behavioural equation estimated from the likelihood of the annual aggregates it implies, and of noisy quarterly
indicators of the dependent variable, without interpolating the dependent variable first.

    MixedFrequencyRegression("cons ~ income + remit", lags=1).fit(annual, quarterly)
    MixedFrequencyECM("cons ~ income", short_run="d(income) + d(remit)").fit(annual, quarterly)

Experimental: whether quarterly dynamics are identified from annual data depends on the data. Read
``identification()`` (profile likelihoods) and ``bootstrap()`` before relying on the estimates.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd
from pymetrix import Dataset, Paths, Table
from pymetrix.errors import DataError, NotFoundError, SpecificationError
from pymetrix.estimation import Equation
from pymetrix.expr import evaluate
from pymetrix.extension import conversion_for, conversion_matrix, numerical_hessian, random_number_generator
from scipy import stats

from . import _system
from ._provenance import provenance

EXPERIMENTAL = ("Experimental: quarterly dynamics estimated from annual data can be weakly identified, and standard "
                "errors from the curvature of the likelihood can mislead then; read identification() and bootstrap()")
KAPPA_LOG_BOUNDS = (-12.0, 9.0)  # the indicators' error variance relative to the equation's, on the log scale


# -- the estimation problem ----------------------------------------------------------------------------------------------


@dataclass
class _Problem:
    """Arrays and settings: regressors X (n by k, names), aggregation C, low-frequency values, indicators Z (n by J,
    NaN where missing), the lag count, AR(1) errors, fixed nonlinear parameters, a known shift (fixed coefficients'
    contribution), an ECM offset (multiplied by rho_1 - 1 = lambda) and the bounds on rho (or lambda) and phi."""

    X: np.ndarray
    names: list[str]
    C: np.ndarray
    y_low: np.ndarray
    Z: np.ndarray
    indicators: list[str]
    lags: int
    ar_errors: bool
    fixed: dict[str, float]
    shift: np.ndarray
    ecm_offset: np.ndarray | None
    rho_bounds: tuple[float, float]
    phi_bounds: tuple[float, float] = (-0.99, 0.99)
    parameters: list[str] = field(init=False)

    def __post_init__(self) -> None:
        first = ["lambda"] if self.ecm_offset is not None else (["rho1", "rho2"][: self.lags])
        self.parameters = [*first, *(["phi"] if self.ar_errors else []), *(f"loading:{z}" for z in self.indicators),
                           *(f"kappa:{z}" for z in self.indicators)]
        unknown = [k for k in self.fixed if k not in self.parameters]
        if unknown:
            raise NotFoundError(f"fixed names {unknown[0]!r}, which is not a parameter here ({', '.join(self.parameters)} "
                                "or a coefficient)")

    @property
    def free(self) -> list[str]:
        return [p for p in self.parameters if p not in self.fixed]

    def bounds(self, name: str) -> tuple[float | None, float | None]:
        if name.startswith("rho") or name == "lambda":
            lo, hi = self.rho_bounds
            return (lo - 1, hi - 1) if name == "lambda" else (lo, hi)
        if name == "phi":
            return self.phi_bounds
        if name.startswith("kappa:"):
            return KAPPA_LOG_BOUNDS
        return (None, None)

    def values(self, vec: np.ndarray) -> dict[str, float]:
        """Every nonlinear parameter (kappa on its natural scale) from the free ones (kappa as its log)."""
        out = {k: float(v) for k, v in self.fixed.items()}
        for name, v in zip(self.free, vec):
            out[name] = float(np.exp(v)) if name.startswith("kappa:") else float(v)
        return out

    def internal(self, values: Mapping[str, float]) -> np.ndarray:
        return np.array([np.log(values[n]) if n.startswith("kappa:") else values[n] for n in self.free], dtype=float)

    def rho(self, v: Mapping[str, float]) -> tuple[float, ...]:
        if self.ecm_offset is not None:
            return (1.0 + v["lambda"],)
        return tuple(v[f"rho{i + 1}"] for i in range(self.lags))

    def system(self, v: Mapping[str, float], beta: np.ndarray | None = None) -> tuple[Any, _system.Layout]:
        rho = self.rho(v)
        shift = self.shift + ((rho[0] - 1.0) * self.ecm_offset if self.ecm_offset is not None else 0.0)
        loadings = np.array([v[f"loading:{z}"] for z in self.indicators])
        kappa = np.array([v[f"kappa:{z}"] for z in self.indicators])
        return _system.build(self.X, self.C, rho, v.get("phi") if self.ar_errors else None, loadings, kappa, shift, beta)

    @property
    def offset(self) -> int:
        """With two lags the system starts at the second period (y's first two values diffuse)."""
        return 1 if self.ecm_offset is None and self.lags == 2 else 0

    def data(self, y_low: np.ndarray | None = None, Z: np.ndarray | None = None) -> np.ndarray:
        """The observations on the system's periods (with two lags, an indicator's first value is not used)."""
        return _system.data(self.C, self.y_low if y_low is None else y_low, self.Z if Z is None else Z)[self.offset :]

    def outputs(self, L: _system.Layout) -> np.ndarray:
        """The output rows: y, and with two lags its lag (the first period's value)."""
        W = np.zeros((1 + self.offset, L.m))
        W[0, L.y] = 1.0
        if self.offset:
            W[1, L.lag] = 1.0
        return W

    def assemble(self, values: np.ndarray) -> np.ndarray:
        """The high-frequency series from the outputs (..., system periods, outputs)."""
        if not self.offset:
            return values[..., 0]
        return np.concatenate([values[..., :1, 1], values[..., 0]], axis=-1)

    def concentrated(self, vec: np.ndarray, y: np.ndarray) -> float:
        try:
            system, _ = self.system(self.values(vec))
            ll, _, _ = _system.concentrated(system, y)
        except (SpecificationError, np.linalg.LinAlgError, FloatingPointError):
            return -np.inf
        return ll if np.isfinite(ll) else -np.inf

    def starts(self, y: np.ndarray) -> list[np.ndarray]:
        """Starting values: a few for the dynamics, the indicators' loadings from their aggregates' regression on the
        low-frequency values."""
        base: dict[str, float] = {}
        for j, z in enumerate(self.indicators):
            zl = self.C @ self.Z[:, j]
            ok = np.isfinite(zl)
            slope = 1.0
            if ok.sum() >= 3 and np.var(self.y_low[ok]) > 0:
                slope = float(np.polyfit(self.y_low[ok], zl[ok], 1)[0])
            base[f"loading:{z}"] = slope if np.isfinite(slope) and slope != 0 else 1.0
            base[f"kappa:{z}"] = 1.0
        out = []
        for r in (0.3, 0.6, 0.9):
            v = dict(base)
            for name in self.parameters:
                if name == "lambda":
                    v[name] = r - 1.0
                elif name == "rho1":
                    v[name] = r
                elif name == "rho2":
                    v[name] = 0.0
                elif name == "phi":
                    v[name] = 0.3
            v.update(self.fixed)
            out.append(self.internal(v))
        return out

    def maximise(self, y: np.ndarray, starts: list[np.ndarray] | None = None) -> tuple[np.ndarray, float, bool]:
        """The free parameters maximising the concentrated likelihood: L-BFGS-B from each start, the best kept."""
        free = self.free
        if not free:
            return np.zeros(0), self.concentrated(np.zeros(0), y), True
        bounds = [self.bounds(n) for n in free]
        runs: list[tuple[np.ndarray, float, bool]] = []
        for x0 in starts if starts is not None else self.starts(y):
            x0 = np.array([min(max(x, lo if lo is not None else x), hi if hi is not None else x) for x, (lo, hi) in zip(x0, bounds)])
            with np.errstate(all="ignore"):
                res = _system.polished(lambda x: -self.concentrated(x, y), x0, bounds)
            runs.append((np.asarray(res.x, dtype=float), -float(res.fun), bool(res.success)))
        best = _system.best_run(runs)
        if best is None:
            raise SpecificationError("the likelihood could not be evaluated at any starting value: check that the "
                                     "low-frequency values and the regressors cover the same periods")
        return best

    def full_loglike(self, vec: np.ndarray, y: np.ndarray) -> float:
        """The log likelihood in the free parameters, the coefficients and log sigma^2 (the indicators' intercepts and
        y's starting values profiled out): for the Hessian."""
        nf, k = len(self.free), self.X.shape[1]
        theta, beta, log_s2 = vec[:nf], vec[nf : nf + k], vec[nf + k]
        try:
            system, _ = self.system(self.values(theta), beta)
            wrss, logdet, n = system.profile_terms(y)
        except (SpecificationError, np.linalg.LinAlgError):
            return -np.inf
        s2 = np.exp(log_s2)
        return -0.5 * (n * np.log(2 * np.pi * s2) + logdet + wrss / s2)


# -- data ----------------------------------------------------------------------------------------------------------------


def _column(value: Any, index: pd.Index) -> np.ndarray:
    if isinstance(value, pd.Series):
        return value.reindex(index).to_numpy(float)
    arr = np.asarray(value, dtype=float)
    return np.full(len(index), float(arr)) if arr.ndim == 0 else arr


def _terms(formula: str, high: Dataset, index: pd.Index) -> tuple[str, list[str], list[np.ndarray], bool]:
    eq = Equation(formula)
    if eq.categoricals or eq.fixed_effects or eq.form != "linear" or eq.params:
        raise SpecificationError("a mixed-frequency regression is linear in its regressors (cons ~ income + income[-1])")
    target = eq.require_dependent()
    names, cols = [], []
    for term in eq.terms:
        names.append(term.label)
        cols.append(_column(evaluate(term.expr, high.lagged), index))
    return target, names, cols, bool(eq.intercept)


@dataclass(frozen=True)
class _Prepared:
    problem: _Problem
    target: str
    high_index: pd.PeriodIndex
    low_index: pd.PeriodIndex
    conversion: str
    conversion_reason: str | None
    long_run: list[str] = field(default_factory=list)  # ECM: the long-run terms whose coefficients are estimated
    long_run_fixed: dict[str, float] = field(default_factory=dict)


def _prepare(target: str, names: list[str], cols: list[np.ndarray], low: Dataset, high: Dataset, conversion: str | None,
             indicators: Any, lags: int, errors: str, fixed: Mapping[str, float] | None, rho_bounds: tuple[float, float],
             ecm: tuple[np.ndarray, list[str], dict[str, float]] | None = None) -> _Prepared:
    if high.time_axis is None or low.time_axis is None:
        raise SpecificationError("mixed-frequency estimation needs two time series datasets: low frequency and high")
    if target not in low.names:
        raise NotFoundError(f"no series {target!r} in the low-frequency data")
    if errors not in ("white", "ar1"):
        raise SpecificationError(f"errors is 'white' or 'ar1', not {errors!r}")
    if lags not in (0, 1, 2):
        raise SpecificationError(f"lags is 0, 1 or 2, not {lags!r}")
    hi_all = pd.PeriodIndex(high.frame.index)
    ind = [] if indicators is None else [indicators] if isinstance(indicators, str) else list(indicators)
    missing = [z for z in ind if z not in high.names]
    if missing:
        raise NotFoundError(f"no indicator {missing[0]!r} in the high-frequency data")
    fixed = dict(fixed or {})
    coef_fixed = {k: float(v) for k, v in fixed.items() if k in names}
    nonlinear = {k: float(v) for k, v in fixed.items() if k not in names}
    X_all = np.column_stack(cols) if cols else np.zeros((len(hi_all), 0))
    extra = [ecm[0]] if ecm is not None else []
    complete = np.all(np.isfinite(np.column_stack([X_all, *extra])), axis=1) if (cols or extra) else np.ones(len(hi_all), bool)
    if not complete.any():
        raise SpecificationError("the regressors have no complete observations")
    first, last = np.flatnonzero(complete)[[0, -1]]
    if not complete[first : last + 1].all():
        raise SpecificationError("the regressors have gaps: mixed-frequency estimation needs an unbroken high-frequency sample")
    hi = hi_all[first : last + 1]
    y_all = low[target].astype(float).dropna()
    covered = [p for p in y_all.index if p.start_time >= hi[0].start_time and p.end_time <= hi[-1].end_time]
    if len(covered) < 5:
        raise SpecificationError(f"only {len(covered)} low-frequency values fall within the regressors' sample: too few to "
                                 "estimate quarterly dynamics")
    lo = pd.PeriodIndex(covered)
    if len(lo) and lo[0].end_time <= lo[0].asfreq(hi.freqstr, "s").end_time:
        raise SpecificationError(f"the low-frequency data are by {lo.freqstr} and the high-frequency by {hi.freqstr}: "
                                 "the dependent variable's values need a lower frequency than the regressors'")
    # the high-frequency sample starts with the first low-frequency value's span: earlier periods carry no information
    # on y and would leave its diffuse starting values nearly collinear
    skip = int(np.searchsorted(hi.start_time, lo[0].start_time))
    first, hi = first + skip, hi[skip:]
    conv, why = conversion_for(conversion, low, target)
    C = conversion_matrix(lo, hi, conv)
    X = X_all[first : last + 1]
    keep = [i for i, n in enumerate(names) if n not in coef_fixed]
    shift = np.zeros(len(hi))
    for i, n in enumerate(names):
        if n in coef_fixed:
            shift += coef_fixed[n] * X[:, i]
    Z = np.column_stack([high[z].reindex(hi).to_numpy(float) for z in ind]) if ind else np.zeros((len(hi), 0))
    empty = [z for j, z in enumerate(ind) if not np.isfinite(Z[:, j]).any()]
    if empty:
        raise DataError(f"the indicator {empty[0]} has no values in the sample ({hi[0]} to {hi[-1]}): drop it")
    offset = ecm[0][first : last + 1] if ecm is not None else None
    problem = _Problem(X[:, keep], [names[i] for i in keep], C, y_all.loc[lo].to_numpy(float), Z, ind,
                       1 if ecm is not None else lags, errors == "ar1", nonlinear, shift, offset, rho_bounds)
    if coef_fixed:
        problem.fixed_coefficients = coef_fixed  # type: ignore[attr-defined]
    return _Prepared(problem, target, hi, lo, conv, why, *(ecm[1:] if ecm is not None else ()))


# -- the estimators ------------------------------------------------------------------------------------------------------


def _bounds(rho_bounds: Any) -> tuple[float, float]:
    b = tuple(float(x) for x in rho_bounds)
    if len(b) != 2 or not -1 < b[0] < b[1] < 1:
        raise SpecificationError(f"rho_bounds is two numbers between -1 and 1, low first, not {rho_bounds!r}")
    return b  # type: ignore[return-value]


@dataclass(frozen=True)
class MixedFrequencyRegression:
    """A quarterly (or monthly) dynamic regression whose dependent variable is observed only as low-frequency
    aggregates, estimated by maximum likelihood on those aggregates (Kalman filter with a cumulator; no interpolation
    first):

        y[t] = rho_1 y[t-1] (+ rho_2 y[t-2]) + x[t]'b + u[t],   u[t] = e[t] or phi u[t-1] + e[t]
        Y[a] = the sum (average, first or last) of y over a's quarters

    ``formula``: ``cons ~ income + income[-1] + remit`` (distributed lags as ``x[-1]``, a trend with ``obsnum()``,
    ``cons ~ 1`` for none); the regressors are high-frequency series. ``lags``: lags of y (0, 1, 2); with lags, y's
    starting values are unknown (diffuse). ``errors``: ``white`` or ``ar1``. ``conversion``: how the annual values
    aggregate the quarters (None: from the target's measure, as temporal disaggregation does). ``indicators``:
    high-frequency series that measure y with error, z[t] = a + l y[t] + v[t], v ~ N(0, kappa sigma^2), each with its
    own intercept, loading and variance ratio; they may be missing anywhere (ragged edges). ``fixed``: parameters held
    at values: ``rho1``, ``rho2``, ``phi``, ``loading:z``, ``kappa:z`` or any regressor's coefficient by its name.
    ``rho_bounds``: the range of rho_1 (and of rho_2), by default (-0.99, 0.999).

    The coefficients and the indicators' intercepts are diffuse states, estimated by GLS within the filter, so the
    likelihood is maximised over the dynamics and the indicators' loadings and variances only. Experimental.
    """

    formula: str
    lags: int = 1
    errors: str = "white"
    conversion: str | None = None
    indicators: Any = None
    fixed: Mapping[str, float] | None = None
    rho_bounds: tuple[float, float] = (-0.99, 0.999)

    def fit(self, low: Dataset, high: Dataset) -> FittedMixedFrequency:
        """Estimate from ``low`` (the dependent variable's low-frequency values) and ``high`` (the regressors and
        indicators at the high frequency)."""
        index = pd.PeriodIndex(high.frame.index)
        target, names, cols, intercept = _terms(self.formula, high, index)
        if intercept:
            names, cols = ["const", *names], [np.ones(len(index)), *cols]
        prep = _prepare(target, names, cols, low, high, self.conversion, self.indicators, self.lags, self.errors,
                        self.fixed, _bounds(self.rho_bounds))
        return _estimate(self, prep, "mixed-frequency regression")


@dataclass(frozen=True)
class MixedFrequencyECM:
    """A quarterly error-correction model whose dependent variable is observed only as low-frequency aggregates:

        d y[t] = c + lambda (y[t-1] - beta'x[t-1]) + gamma'w[t] + u[t]

    ``formula``: ``cons ~ income + wealth``: y and the long-run regressors x (no constant there; ``constant=True``
    puts c in the short run). ``short_run``: the short-run terms w, as a formula's right-hand side
    (``"d(income) + d(remit)"``; None: the differences of the long-run terms; ``""``: none). ``long_run``: the
    long-run coefficients held fixed, ``{"income": 1.0}`` (a calibrated relation); the others are estimated, as
    -theta/lambda from the coefficient theta on x[t-1], with delta-method standard errors. ``fixed``: ``lambda``,
    ``phi``, an indicator's ``loading:z`` or ``kappa:z``, or a short-run coefficient. ``indicators``, ``conversion``,
    ``errors``: as ``MixedFrequencyRegression``. ``lambda_bounds``: the range of the adjustment speed, by default
    (-1.99, -0.001): error correction, not explosive.

    In levels it is the dynamic regression y[t] = (1 + lambda) y[t-1] + c - lambda beta'x[t-1] + gamma'w[t] + u[t],
    estimated the same way. Experimental: identification of lambda and beta from annual data, and inference on them,
    are not established in general; read ``identification()`` and ``bootstrap()``.
    """

    formula: str
    short_run: str | None = None
    long_run: Mapping[str, float] | None = None
    constant: bool = True
    errors: str = "white"
    conversion: str | None = None
    indicators: Any = None
    fixed: Mapping[str, float] | None = None
    lambda_bounds: tuple[float, float] = (-1.99, -0.001)

    def fit(self, low: Dataset, high: Dataset) -> FittedMixedFrequency:
        index = pd.PeriodIndex(high.frame.index)
        target, lr_names, lr_cols, _ = _terms(self.formula, high, index)
        if not lr_names:
            raise SpecificationError("an error-correction model needs a long-run regressor (cons ~ income)")
        lr_fixed = {str(k): float(v) for k, v in (self.long_run or {}).items()}
        unknown = [k for k in lr_fixed if k not in lr_names]
        if unknown:
            raise NotFoundError(f"long_run names {unknown[0]!r}, which is not a long-run term ({', '.join(lr_names)})")
        sr = self.short_run if self.short_run is not None else " + ".join(f"d({n})" for n in lr_names)
        sr_names, sr_cols = ([], []) if not sr.strip() else _terms(f"{target} ~ {sr}", high, index)[1:3]
        lagged = [np.concatenate([[np.nan], c[:-1]]) for c in lr_cols]
        offset = np.zeros(len(index))
        names, cols = [], []
        if self.constant:
            names.append("const")
            cols.append(np.ones(len(index)))
        estimated = []
        for n, c in zip(lr_names, lagged):
            if n in lr_fixed:
                offset -= lr_fixed[n] * c
            else:
                names.append(f"{n}[-1]")
                cols.append(c)
                estimated.append(n)
        names += sr_names
        cols += sr_cols
        lo, hi = (float(b) for b in self.lambda_bounds)
        if not -2 < lo < hi < 0.5:
            raise SpecificationError(f"lambda_bounds is two numbers between -2 and 0.5, low first, not {self.lambda_bounds!r}")
        prep = _prepare(target, names, cols, low, high, self.conversion, self.indicators, 1, self.errors, self.fixed,
                        (lo + 1, hi + 1), ecm=(offset, estimated, lr_fixed))
        return _estimate(self, prep, "mixed-frequency error-correction model")


def _estimate(spec: Any, prep: _Prepared, kind: str) -> FittedMixedFrequency:
    problem = prep.problem
    y = problem.data()
    theta, ll, converged = problem.maximise(y)
    values = problem.values(theta)
    system, L = problem.system(values)
    sm = system.smooth(y, problem.outputs(L))
    n = sm.nobs
    sigma2 = sm.wrss / n
    k = problem.X.shape[1]
    q_start = L.diffuse_start
    beta = sm.delta[q_start : q_start + k]
    intercepts = sm.delta[q_start + k :]
    cov = _covariance(problem, theta, beta, sigma2, y)
    return FittedMixedFrequency(spec, kind, prep, values, beta, intercepts, sigma2, ll, n, cov, converged,
                                pd.Series(problem.assemble(sm.mean), index=prep.high_index, name=prep.target),
                                np.sqrt(np.clip(sigma2 * problem.assemble(np.einsum("tii->ti", sm.var)), 0, None)))


def _covariance(problem: _Problem, theta: np.ndarray, beta: np.ndarray, sigma2: float, y: np.ndarray) -> np.ndarray:
    """The inverse of the negative Hessian of the full log likelihood in (free parameters, coefficients, log sigma^2),
    NaN where it is not positive definite (a parameter at a bound, or not identified)."""
    vec = np.concatenate([theta, beta, [np.log(sigma2)]])
    with np.errstate(all="ignore"):
        H = numerical_hessian(lambda v: problem.full_loglike(v, y), vec)
    info = -(H + H.T) / 2
    try:
        np.linalg.cholesky(info)
        return np.linalg.inv(info)
    except np.linalg.LinAlgError:
        return np.full_like(info, np.nan)


# -- results -------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class FittedMixedFrequency:
    """A fitted mixed-frequency regression or ECM: ``params`` (with ``bse``), ``sigma2``, ``loglike``, ``series`` (the
    smoothed high-frequency dependent variable, which meets the low-frequency values) and ``sd`` (its standard
    deviation given the data, the parameters held at their estimates); ``summary()``, ``identification()``,
    ``profile(name)``, ``bootstrap(draws)``, ``intervals()``, ``draws()``, ``to_dataset()``."""

    spec: Any
    kind: str
    prepared: _Prepared = field(repr=False)
    values: dict[str, float]
    beta: np.ndarray
    intercepts: np.ndarray
    sigma2: float
    loglike: float
    nobs: int
    raw_cov: np.ndarray = field(repr=False)
    converged: bool
    series: pd.Series
    sd: np.ndarray = field(repr=False)

    @property
    def provenance(self) -> Any:
        """The specification, the samples and how it was estimated."""
        prep = self.prepared
        return provenance(self.spec, {"method": f"{self.kind} (exact likelihood, state space)",
                                      "high_sample": f"{prep.high_index[0]} to {prep.high_index[-1]}",
                                      "low_sample": f"{prep.low_index[0]} to {prep.low_index[-1]}",
                                      "conversion": prep.conversion, "indicators": list(self.problem.indicators),
                                      "nobs": int(self.nobs), "loglike": float(self.loglike)},
                          wraps=f"pymetrix_mixedfreq.{type(self.spec).__name__}", converged=bool(self.converged))

    @property
    def problem(self) -> _Problem:
        return self.prepared.problem

    def _raw_names(self) -> list[str]:
        return [*self.problem.free, *self.problem.names, "log sigma2"]

    def _raw(self) -> tuple[np.ndarray, np.ndarray]:
        """The estimates on the Hessian's scale and their covariance."""
        theta = self.problem.internal(self.values)
        return np.concatenate([theta, self.beta, [np.log(self.sigma2)]]), self.raw_cov

    @property
    def params(self) -> pd.Series:
        """The estimates: the dynamics (rho or lambda, phi), the coefficients (and, for an ECM, the long-run
        coefficients beta), the indicators' loadings, intercepts and variance ratios, and sigma2."""
        return self._table()["coef"]

    @property
    def bse(self) -> pd.Series:
        return self._table()["std err"]

    def _table(self) -> pd.DataFrame:
        p = self.problem
        est, cov = self._raw()
        se = np.sqrt(np.clip(np.diag(cov), 0, None)) if np.all(np.isfinite(cov)) else np.full(len(est), np.nan)
        rows: dict[str, tuple[float, float]] = {}
        free = {n: i for i, n in enumerate(p.free)}
        dyn = ["lambda"] if p.ecm_offset is not None else [f"rho{i + 1}" for i in range(p.lags)]
        for name in [*dyn, *(["phi"] if p.ar_errors else [])]:
            rows[name] = (self.values[name], se[free[name]] if name in free else 0.0)
        nf = len(p.free)
        for j, name in enumerate(p.names):
            rows[name] = (float(self.beta[j]), float(se[nf + j]))
        for name, value in getattr(p, "fixed_coefficients", {}).items():
            rows[name] = (value, 0.0)
        if p.ecm_offset is not None:
            lam = self.values["lambda"]
            i_lam = free.get("lambda")
            for n in self.prepared.long_run:
                j = p.names.index(f"{n}[-1]")
                b = -self.beta[j] / lam
                if i_lam is not None and np.all(np.isfinite(cov)):
                    g = np.zeros(len(est))
                    g[nf + j] = -1 / lam
                    g[i_lam] = self.beta[j] / lam**2
                    s = float(np.sqrt(max(g @ cov @ g, 0.0)))
                else:
                    s = float(se[nf + j] / abs(lam))
                rows[f"beta:{n}"] = (float(b), s)
            for n, v in self.prepared.long_run_fixed.items():
                rows[f"beta:{n}"] = (v, 0.0)
        for j, z in enumerate(p.indicators):
            name = f"loading:{z}"
            rows[name] = (self.values[name], se[free[name]] if name in free else 0.0)
            rows[f"intercept:{z}"] = (float(self.intercepts[j]), np.nan)
            name = f"kappa:{z}"
            rows[name] = (self.values[name], self.values[name] * se[free[name]] if name in free else 0.0)
        rows["sigma2"] = (self.sigma2, self.sigma2 * se[-1])
        frame = pd.DataFrame(rows, index=["coef", "std err"]).T
        frame["z"] = frame["coef"] / frame["std err"].where(frame["std err"] > 0)
        frame["p>|z|"] = 2 * stats.norm.sf(np.abs(frame["z"]))
        return frame

    def summary(self) -> Table:
        frame = self._table()
        p = self.prepared
        notes = [f"{self.kind.capitalize()} of {p.target}: {len(p.low_index)} low-frequency values ({p.low_index[0]} to "
                 f"{p.low_index[-1]}, {p.conversion}" + (f": {p.conversion_reason}" if p.conversion_reason else "")
                 + f"), {len(p.high_index)} high-frequency periods ({p.high_index[0]} to {p.high_index[-1]})",
                 f"Log likelihood {self.loglike:.4f} (concentrated; {self.nobs} observations)"
                 + ("" if self.converged else "; the optimiser did not report convergence"),
                 "Intercepts of indicators are estimated within the filter (no standard errors here)"
                 if self.problem.indicators else "",
                 EXPERIMENTAL]
        if not np.all(np.isfinite(self.raw_cov)):
            notes.append("The information matrix is not positive definite (a parameter at a bound, or not identified): no "
                         "standard errors")
        return Table(list(frame.columns), frame.to_numpy().tolist(), index=list(frame.index),
                     title=f"{self.kind.capitalize()}: {self.spec.formula}", notes=[n for n in notes if n])

    def check(self) -> float:
        """The largest gap between the aggregated series and the low-frequency values (zero to rounding)."""
        return float(np.max(np.abs(self.problem.C @ self.series.to_numpy() - self.problem.y_low)))

    def intervals(self, coverage: float = 0.9) -> pd.DataFrame:
        """The smoothed series with normal bounds, the parameters held at their estimates."""
        if not 0 < coverage < 1:
            raise SpecificationError(f"coverage is between 0 and 1, not {coverage!r}")
        z = stats.norm.ppf(0.5 + coverage / 2)
        y = self.series.to_numpy()
        return pd.DataFrame({"series": y, "lower": y - z * self.sd, "upper": y + z * self.sd, "sd": self.sd},
                            index=self.series.index)

    def draws(self, draws: int = 1000, seed: int | None = 0) -> Paths:
        """Simulated high-frequency paths given the data (Durbin and Koopman's simulation smoother; the coefficients
        and starting values drawn, the dynamics and sigma2 held at their estimates); each meets the low-frequency
        values."""
        if int(draws) < 1:
            raise SpecificationError(f"draws is a positive number, not {draws!r}")
        rng = random_number_generator(seed)
        system, L = self.problem.system(self.values)
        sims = self.problem.assemble(system.simulation_smoother(self.problem.data(), int(draws), rng,
                                                                self.problem.outputs(L)))
        y = self.series.to_numpy()
        values = y + np.sqrt(self.sigma2) * (sims - y)
        return Paths(values, (self.prepared.target,), self.prepared.high_index, y, seed, ("coefficients",),
                     f"{self.kind} ({self.spec.formula})", self.problem.C, self.problem.y_low,
                     ("Dynamics and sigma2 held at their estimates",))

    # -- identification ------------------------------------------------------------------------------------------------

    def profile(self, name: str, grid: Any = None, points: int = 21) -> pd.DataFrame:
        """The profile log likelihood of one of the dynamics or indicator parameters (``rho1``, ``lambda``, ``phi``,
        ``loading:z``, ``kappa:z``): the others re-estimated at each value of ``grid`` (None: ``points`` values across
        its range, or around the estimate for loadings and variance ratios). Columns ``value``, ``loglike``, ``lr``
        (twice the drop from the maximum: below 3.84 lies in the 95% profile likelihood interval)."""
        p = self.problem
        if name not in p.free:
            raise NotFoundError(f"{name!r} is not an estimated parameter of the dynamics or indicators ({', '.join(p.free)})")
        grid = np.sort(self._grid(name, points) if grid is None else np.asarray(grid, dtype=float))
        est = self.values[name]
        # continuation: walk out from the estimate each way, each point started from its neighbour's optimum
        start = self.problem.internal(self.values)
        found: dict[float, float] = {}
        for side in (grid[grid >= est], grid[grid < est][::-1]):
            x0 = start
            for value in side:
                ll, x = self._profile_at(name, float(value), x0)
                found[float(value)] = ll
                if x is not None:
                    x0 = x
        rows = sorted(found.items())
        if not np.any(np.isclose(grid, est)):
            rows = sorted(rows + [(est, self.loglike)])  # the estimate itself, so the maximum is on the grid
        frame = pd.DataFrame(rows, columns=["value", "loglike"])
        top = max(self.loglike, float(frame["loglike"].max()))
        frame["lr"] = 2 * (top - frame["loglike"])
        return frame

    def _profile_at(self, name: str, value: float, start: np.ndarray | None = None) -> tuple[float, np.ndarray | None]:
        """The log likelihood maximised over the other parameters with ``name`` held at ``value`` (from ``start``, the
        full internal vector, else the estimate), and the full internal vector at the maximum."""
        p = self.problem
        sub = _Problem(p.X, p.names, p.C, p.y_low, p.Z, p.indicators, p.lags, p.ar_errors, {**p.fixed, name: value},
                       p.shift, p.ecm_offset, p.rho_bounds, p.phi_bounds)
        if hasattr(p, "fixed_coefficients"):
            sub.fixed_coefficients = p.fixed_coefficients  # type: ignore[attr-defined]
        y = sub.data()
        full = p.values(start) if start is not None else dict(self.values)
        try:
            x, ll, _ = sub.maximise(y, [sub.internal({**full, name: value})])
        except SpecificationError:
            return -np.inf, None
        return ll, p.internal({**sub.values(x), name: value})

    def _grid(self, name: str, points: int) -> np.ndarray:
        """Across the range of a bounded parameter; around the estimate, by its standard error, for an unbounded one
        (loadings), on the log scale for a variance ratio."""
        lo, hi = self.problem.bounds(name)
        v = self.values[name]
        se = float(self.bse.get(name, np.nan))
        if name.startswith("kappa:"):
            half = min(6.0, max(1.5, 6 * se / v)) if np.isfinite(se) and v > 0 else 6.0
            return np.exp(np.linspace(max(lo, np.log(v) - half), min(hi, np.log(v) + half), points))
        if lo is None or hi is None:
            width = 6 * se if np.isfinite(se) and se > 0 else max(abs(v), 1.0) * 2
            return np.linspace(v - width, v + width, points)
        return np.linspace(lo, hi, points)

    def identification(self, points: int = 21) -> Table:
        """For each estimated parameter of the dynamics and indicators: the estimate, its standard error, the 95%
        profile likelihood interval on a grid, and a verdict: ``weak`` when the interval reaches an end of the grid
        (the data do not rule out a whole range) or the likelihood is nearly flat; the information matrix's condition
        number in the notes."""
        rows, index = [], []
        se = self.bse
        for name in self.problem.free:
            prof = self.profile(name, points=points)
            crit = float(stats.chi2.ppf(0.95, 1))
            inside = prof[prof["lr"] <= crit]
            top = max(self.loglike, float(prof["loglike"].max()))
            reaches = bool(inside.index.min() == 0 or inside.index.max() == len(prof) - 1)
            ends = []
            for edge, step in ((int(inside.index.min()), -1), (int(inside.index.max()), 1)):
                out = edge + step
                if 0 <= out < len(prof) and np.isfinite(prof["lr"].iloc[out]):
                    # the crossing, between two grid values: the root likelihood ratio is close to linear in the
                    # parameter, so interpolate it, then once more from the profile at the first interpolate
                    a, b = float(prof["value"].iloc[edge]), float(prof["value"].iloc[out])
                    ra, rb = np.sqrt(max(float(prof["lr"].iloc[edge]), 0.0)), np.sqrt(float(prof["lr"].iloc[out]))
                    if rb <= ra:
                        ends.append(b)
                        continue
                    c = a + (b - a) * (np.sqrt(crit) - ra) / (rb - ra)
                    rc = np.sqrt(max(2 * (top - self._profile_at(name, c)[0]), 0.0))
                    if np.isfinite(rc):
                        (a, ra), (b, rb) = ((c, rc), (b, rb)) if rc < np.sqrt(crit) else ((a, ra), (c, rc))
                        c = a + (b - a) * (np.sqrt(crit) - ra) / (rb - ra) if rb > ra else c
                    ends.append(float(c))
                else:
                    ends.append(float(prof["value"].iloc[edge]))
            lo, hi = min(ends), max(ends)
            spread = float(prof["lr"].replace(np.inf, np.nan).max())
            verdict = "weak" if reaches or not np.isfinite(spread) or spread < stats.chi2.ppf(0.95, 1) else "identified"
            rows.append([self.values[name], float(se.get(name, np.nan)), lo, hi, verdict])
            index.append(name)
        cov = self.raw_cov
        notes = [EXPERIMENTAL]
        if np.all(np.isfinite(cov)):
            ev = np.linalg.eigvalsh(np.linalg.inv(cov))
            notes.append(f"Information matrix condition number {ev.max() / max(ev.min(), 1e-300):.3g}")
        else:
            notes.append("The information matrix is not positive definite")
        notes.append("Interval: where the likelihood-ratio statistic crosses 3.84 (95%), interpolated between grid values; 'weak' when it "
                     "reaches an end of the grid (a bound) or the profile never falls that far")
        return Table(["estimate", "std err", "profile lower", "profile upper", "verdict"], rows, index=index,
                     title=f"Identification: {self.spec.formula}", notes=notes)

    # -- parametric bootstrap ------------------------------------------------------------------------------------------

    def simulate(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One simulated history from the fitted model with the observed regressors: the latent high-frequency series,
        its low-frequency values, and the indicators (missing where the data's are)."""
        p = self.problem
        n = len(p.X)
        rho = p.rho(self.values)
        phi = self.values.get("phi", 0.0) if p.ar_errors else 0.0
        shift = p.shift + ((rho[0] - 1.0) * p.ecm_offset if p.ecm_offset is not None else 0.0)
        mean = p.X @ self.beta + shift
        s = np.sqrt(self.sigma2)
        u = self._ar_path(n, phi, s, rng) if p.ar_errors else rng.standard_normal(n) * s
        y = mean + u
        start = self.series.to_numpy()
        for t in range(n):  # with lags, the first values are the smoothed ones (their starting values are not modelled)
            y[t] = start[t] if t < len(rho) else sum(r * y[t - 1 - i] for i, r in enumerate(rho)) + mean[t] + u[t]
        Z = np.full_like(p.Z, np.nan)
        for j, z in enumerate(p.indicators):
            noise = rng.standard_normal(n) * s * np.sqrt(self.values[f"kappa:{z}"])
            Z[:, j] = np.where(np.isnan(p.Z[:, j]), np.nan, self.intercepts[j] + self.values[f"loading:{z}"] * y + noise)
        return y, p.C @ y, Z

    @staticmethod
    def _ar_path(n: int, phi: float, s: float, rng: np.random.Generator) -> np.ndarray:
        u = np.empty(n)
        u[0] = rng.standard_normal() * s / np.sqrt(1 - phi * phi)
        for t in range(1, n):
            u[t] = phi * u[t - 1] + rng.standard_normal() * s
        return u

    def bootstrap(self, draws: int = 199, seed: int | None = 0) -> BootstrapResult:
        """A parametric bootstrap: ``draws`` histories simulated from the fitted model (the observed regressors, the
        estimated dynamics, coefficients and sigma2), each aggregated and re-estimated. The estimates' bootstrap bias,
        standard deviation and percentile intervals, which do not rely on the likelihood's curvature: the inference to
        use when identification is weak or the model is an ECM on annual data."""
        if int(draws) < 2:
            raise SpecificationError(f"draws is 2 or more, not {draws!r}")
        rng = random_number_generator(seed)
        p = self.problem
        point = self.params
        start = [p.internal(self.values)]
        rows, failures = [], 0
        for _ in range(int(draws)):
            _, y_low, Z = self.simulate(rng)
            sub = _Problem(p.X, p.names, p.C, y_low, Z, p.indicators, p.lags, p.ar_errors, p.fixed, p.shift, p.ecm_offset,
                           p.rho_bounds, p.phi_bounds)
            if hasattr(p, "fixed_coefficients"):
                sub.fixed_coefficients = p.fixed_coefficients  # type: ignore[attr-defined]
            try:
                y = sub.data()
                theta, ll, conv = sub.maximise(y, start + sub.starts(y)[1:2])
                values = sub.values(theta)
                system, L = sub.system(values)
                sm = system.smooth(y, np.zeros((1, system.shape[1])))
            except SpecificationError:
                failures += 1
                continue
            k = p.X.shape[1]
            fitted = FittedMixedFrequency(self.spec, self.kind, replace(self.prepared, problem=sub),
                                          values, sm.delta[L.diffuse_start : L.diffuse_start + k],
                                          sm.delta[L.diffuse_start + k :], sm.wrss / sm.nobs, ll, sm.nobs,
                                          np.full_like(self.raw_cov, np.nan), conv, self.series, self.sd)
            rows.append(fitted._table()["coef"].to_numpy())
        table = pd.DataFrame(rows, columns=point.index, index=pd.RangeIndex(len(rows), name="replication"))
        return BootstrapResult(point, table, failures, seed, self.provenance)


@dataclass(frozen=True, eq=False)
class BootstrapResult:
    """A parametric bootstrap's re-estimates (``draws``, one row per replication) beside the estimates (``point``):
    ``summary(coverage)`` gives the bias, standard deviation, bias-corrected estimate and percentile interval."""

    point: pd.Series
    draws: pd.DataFrame
    failures: int
    seed: int | None
    source: Any = field(default=None, repr=False)  # the provenance of the estimate bootstrapped

    @property
    def provenance(self) -> Any:
        """The estimate's provenance, with the bootstrap added."""
        from pymetrix.extension import derived_provenance

        method = {"bootstrap": "parametric", "replications": len(self.draws), "failures": self.failures, "seed": self.seed}
        if self.source is not None:
            return derived_provenance(self.source, **method)
        return provenance({}, method, wraps="pymetrix_mixedfreq.bootstrap", seed=self.seed)

    def summary(self, coverage: float = 0.9) -> Table:
        d = self.draws
        a = (1 - coverage) / 2
        frame = pd.DataFrame({"estimate": self.point, "bootstrap mean": d.mean(), "bias": d.mean() - self.point,
                              "bias-corrected": 2 * self.point - d.mean(), "bootstrap sd": d.std(ddof=1),
                              f"{a:.0%}": d.quantile(a), f"{1 - a:.0%}": d.quantile(1 - a)})
        mc = d.std(ddof=1) / np.sqrt(max(len(d), 1))
        notes = [f"{len(d)} replications (seed {self.seed})" + (f", {self.failures} failed to estimate" if self.failures else ""),
                 f"Monte Carlo standard error of the bootstrap mean: up to {float(mc.max()):.3g}",
                 "Percentile intervals; the bias-corrected estimate is 2 x estimate - bootstrap mean"]
        return Table(list(frame.columns), frame.to_numpy().tolist(), index=list(frame.index), title="Parametric bootstrap",
                     notes=notes)
