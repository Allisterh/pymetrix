"""Temporal disaggregation: quarterly or monthly series consistent with annual (or quarterly) totals.

    td = TemporalDisaggregation("gdp ~ ip", method="chow-lin")     # quarterly GDP from annual GDP and an indicator
    fit = td.fit(annual, quarterly)                                # the indicator's data may run past the last year
    quarterly = quarterly.with_series(gdp=fit.series)
    TemporalDisaggregation("gdp ~ 1", method="denton").fit(annual, quarterly)  # smooth, no indicator

Regression methods (Chow and Lin 1971; Fernández 1981; Litterman 1983) model the high-frequency series as
indicators times coefficients plus an autocorrelated residual, estimate them from the low-frequency data by GLS,
and distribute the low-frequency residual over the high-frequency periods. Chow-Lin's residual is AR(1), with rho
chosen by maximum likelihood (``chow-lin``, the default) or by minimising the GLS-weighted residual sum of squares
u'V^-1 u of the low-frequency regression with V from the AR(1) correlation matrix (``chow-lin-minrss``, R tempdisagg's
``chow-lin-minrss-ecotrim``), searched in ``rho_bounds`` (by default [0, 0.999]); Fernández's is a random walk;
Litterman's a random walk whose increments are AR(1) (``litterman``, ``litterman-minrss``, the latter minimising the
weighted residual sum of squares as tempdisagg's does; rho = 0 is Fernández). Checked against tempdisagg 1.2.0's output
(tests/test_disaggregation_tempdisagg.py).
Denton-Cholette moves a preliminary series (the indicator, or a constant) as little as possible, in proportional
(``denton``) or additive (``denton-additive``) first differences, in second differences (``differences="second"``,
which keeps the indicator's growth rather than its level), or in seasonal differences (``differences="seasonal"``),
to meet the totals. Cholette-Dagum (``cholette-dagum``; Dagum and Cholette 2006, the
IMF Quarterly National Accounts Manual 2017, chapter 6 and Annex 6.1) is regression-based benchmarking: the
indicator, corrected for its bias (``bias``), measures the target with an AR(1) error (``rho``) whose standard
deviation is proportional to the indicator to the power ``lambda_`` (1: proportional, 0: additive); the benchmarked
series is the GLS one, and past the last benchmark the error dies away at the rate rho.

Every method meets the low-frequency data exactly unless ``soft=`` says how far it may miss them: sums for flows
(``conversion="sum"``), averages for rates and indices, first or last values for stocks, or any weighted sums
given as an aggregation matrix (``fit(low, high, aggregation=C)``: calendar- and fiscal-year totals together,
overlapping or not). Where the indicators run past the last complete low-frequency period, the regression methods
extrapolate, which is how a current-year estimate is built from monthly indicators. ``reconcile`` (in
``pymetrix.reconciliation``) makes several disaggregated components add up to a high-frequency total.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np
import pandas as pd
from scipy import linalg, optimize

from .aggregation import Conversion, _aggregation_rows, _conversion_for, aggregation_matrix, conversion_matrix
from .errors import DataError, NotFoundError, NotSupportedError, SpecificationError
from .output import Table
from ._positional import positional

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["FittedDisaggregation", "TemporalDisaggregation", "aggregation_matrix", "conversion_matrix"]

Method = Literal["chow-lin", "chow-lin-minrss", "fernandez", "litterman", "litterman-minrss", "denton", "denton-additive",
                 "cholette-dagum", "sparse-chow-lin", "sparse-chow-lin-adaptive"]
Penalty = Literal["ridge", "lasso", "elastic-net"]
Tuning = Literal["bic", "aic", "rolling"]
Engine = Literal["gls", "state-space"]
Bias = Literal["auto", "none", "additive", "multiplicative"]
Differences = Literal["first", "second", "seasonal"]
METHODS = ("chow-lin", "chow-lin-minrss", "fernandez", "litterman", "litterman-minrss", "denton", "denton-additive",
           "cholette-dagum", "sparse-chow-lin", "sparse-chow-lin-adaptive")
PENALTIES = ("ridge", "lasso", "elastic-net")
ENGINES = ("gls", "state-space")
STATE_SPACE = ("chow-lin", "fernandez")  # the state-space engine's templates (Proietti 2006)
TUNINGS = ("bic", "aic", "rolling")
SPARSE = ("sparse-chow-lin", "sparse-chow-lin-adaptive")  # Mosley, Eckley and Gibberd (2022): named apart (D13)
PENALISABLE = ("chow-lin", "fernandez", "litterman")
BIASES = ("auto", "none", "additive", "multiplicative")
CHOLETTE_DAGUM_RHO = 0.84  # IMF QNA Manual 2017, ch. 6, para. 59: half the last quarter's error is left after a year
DEFAULT_LEVEL_PENALTY = 1e-3  # seasonal-difference Denton: the weight on first differences when level_penalty=None
_AT_BOUND = 1e-4  # an estimated rho this close to an end of its search range is reported as at the bound
SMALL_SAMPLE = 10  # regression methods: fewer low-frequency values than this are reported as a small sample


def _ar1_cov(n: int, rho: float) -> np.ndarray:
    i = np.arange(n)
    return rho ** np.abs(i[:, None] - i[None, :]) / (1 - rho**2)


def _rw_cov(n: int) -> np.ndarray:
    """Fernández: (D'D)^-1 with D the first-difference matrix whose first row is the first value: D^-1 is the
    lower-triangular matrix of ones, so the (i, j) element is min(i, j) + 1 (counting from 0), with no inverse."""
    i = np.arange(n)
    return (np.minimum(i[:, None], i[None, :]) + 1).astype(float)


def _litterman_factor(n: int, rho: float) -> np.ndarray:
    """M with M M' = (D'H'HD)^-1, Litterman's covariance: M = (HD)^-1 = D^-1 H^-1, where H^-1 is lower-triangular with
    rho^(i - j) and D^-1 sums down the rows (a cumulative sum), so nothing is inverted."""
    i = np.arange(n)
    lag = i[:, None] - i[None, :]
    H_inv = np.where(lag >= 0, rho ** np.maximum(lag, 0), 0.0)
    return np.cumsum(H_inv, axis=0)


def _litterman_cov(n: int, rho: float) -> np.ndarray:
    """Litterman: (D'H'HD)^-1, a random walk whose increments are AR(1) (H = I - rho L), as tempdisagg's CalcQ_Lit."""
    M = _litterman_factor(n, rho)
    return M @ M.T


def _samples(low: Dataset, high: Dataset, span: Any) -> tuple[Dataset, Dataset, str, dict[str, Any] | None]:
    """The data as the fit reads them, and the rule that chose the rows (for the provenance): ``span`` (low-frequency
    periods, first and last, the indicators' periods within them; or a ``Sample``) when given, else each dataset's
    active sample, the same as trimming it; values outside are blank, so the calendar and an aggregation matrix's
    positions stay as they are."""
    from .data.sample import Sample, as_span, blank_outside

    span = as_span(span)
    low_series = low.kind == "time_series" and low.time_axis is not None
    if span is not None:
        if isinstance(span, Sample):
            low_mask = low.sample_mask(span) if low_series else np.ones(len(low.frame), bool)
            high_mask = high.sample_mask(span)
            rule: dict[str, Any] = span.to_dict()
        else:
            start, end = (None if p is None or str(p).strip() == "" else str(p).strip() for p in span)
            rule = {"span": [start, end]}
            low_mask = low.sample_mask((start, end)) if low_series else np.ones(len(low.frame), bool)
            if low_series:
                lf, hf = pd.PeriodIndex(low.frame.index).freq, pd.PeriodIndex(high.frame.index).freq
                start = None if start is None else str(pd.Period(start, freq=lf).asfreq(hf, "s"))
                end = None if end is None else str(pd.Period(end, freq=lf).asfreq(hf, "e"))
            high_mask = high.sample_mask((start, end))
        return blank_outside(low, low_mask), blank_outside(high, high_mask), "explicit", rule
    rules = {k: d.sample.to_dict() for k, d in (("low", low), ("high", high)) if d.meta.sample is not None}
    if not rules:
        return low, high, "all observations", None
    definition = next(iter(rules.values())) if len(rules) == 1 else rules
    return blank_outside(low), blank_outside(high), "active sample of the dataset", definition


@dataclass(frozen=True)
class _GLS:
    beta: np.ndarray
    cov_beta: np.ndarray
    y: np.ndarray
    rho: float
    loglike: float
    rss: float  # u'u, the low-frequency residuals' plain sum of squares
    sigma2: float
    wrss: float = float("nan")  # u'V^-1 u with V = C Sigma C' as passed: the GLS-weighted sum of squares (min-RSS's criterion)


def _gls(y_low: np.ndarray, X: np.ndarray, C: np.ndarray, SC: np.ndarray, rho: float) -> _GLS:
    """GLS on the aggregated data; ``SC`` is Sigma C' (the covariance is used only so, and through C Sigma C')."""
    Xl = C @ X
    V = C @ SC
    cV = linalg.cho_factor(V)
    Vi_Xl = linalg.cho_solve(cV, Xl)
    A = Xl.T @ Vi_Xl
    beta = np.linalg.solve(A, Vi_Xl.T @ y_low)
    u = y_low - Xl @ beta
    Vi_u = linalg.cho_solve(cV, u)
    rss = float(u @ Vi_u)
    n = len(y_low)
    sigma2 = rss / n
    logdet = 2 * np.sum(np.log(np.diag(cV[0])))
    loglike = -n / 2 * (np.log(2 * np.pi * sigma2) + 1) - logdet / 2
    y = X @ beta + SC @ Vi_u
    k = X.shape[1]
    cov_beta = rss / max(n - k, 1) * np.linalg.inv(A)
    return _GLS(beta, cov_beta, y, rho, float(loglike), float(u @ u), sigma2, rss)


def _gls_state_space(y_low: np.ndarray, X: np.ndarray, C: np.ndarray, method: str, rho: float) -> _GLS:
    """``_gls`` by the Kalman filter and smoother on the state-space form (Proietti 2006): the same estimates, the
    coefficients as diffuse states, in time linear in the number of periods."""
    from .statespace_tv import disaggregation_data, disaggregation_outputs, disaggregation_system

    system = disaggregation_system(X, C, method, rho)
    sm = system.smooth(disaggregation_data(C, y_low), disaggregation_outputs(X))
    beta = sm.delta
    u = y_low - C @ (X @ beta)
    wrss, n = sm.wrss, sm.nobs
    sigma2 = wrss / n
    loglike = -n / 2 * (np.log(2 * np.pi * sigma2) + 1) - sm.logdet / 2
    k = X.shape[1]
    return _GLS(beta, wrss / max(n - k, 1) * sm.delta_cov, sm.mean[:, 0], rho, float(loglike), float(u @ u), sigma2, wrss)


def _gls_soft(y_low: np.ndarray, X: np.ndarray, C: np.ndarray, SC: np.ndarray, rho: float, var: np.ndarray) -> _GLS:
    """GLS with measurement error on the low-frequency values: Y = C X b + C u + e, u ~ (0, s2 Sigma), e ~ (0, diag(var)).

    ``var`` is in the data's units, so s2 cannot be concentrated out: it is chosen by maximum likelihood (a grid in
    log s2 around the exact-constraint estimate, then a bounded search). The series is X b + s2 Sigma C' V^-1 u; where
    var is zero the constraint still holds exactly. The coefficients' covariance is (X'C'V^-1 C X)^-1. ``SC`` is
    Sigma C'."""
    Xl, M, n = C @ X, C @ SC, len(y_low)

    def at(log_s2: float) -> tuple[float, Any]:
        s2 = float(np.exp(log_s2))
        V = s2 * M + np.diag(var)
        try:
            cV = linalg.cho_factor(V)
        except linalg.LinAlgError:
            return -np.inf, None
        Vi_Xl = linalg.cho_solve(cV, Xl)
        A = Xl.T @ Vi_Xl
        beta = np.linalg.solve(A, Vi_Xl.T @ y_low)
        u = y_low - Xl @ beta
        Vi_u = linalg.cho_solve(cV, u)
        logdet = 2 * np.sum(np.log(np.diag(cV[0])))
        ll = -0.5 * (n * np.log(2 * np.pi) + logdet + float(u @ Vi_u))
        return float(ll), (s2, beta, u, Vi_u, A)

    center = float(np.log(max(_gls(y_low, X, C, SC, rho).sigma2, 1e-300)))
    grid = center + np.linspace(-25.0, 5.0, 31)
    best = float(grid[int(np.argmax([at(g)[0] for g in grid]))])
    found = optimize.minimize_scalar(lambda g: -at(g)[0], bounds=(best - 1.0, best + 1.0), method="bounded", options={"xatol": 1e-8})
    ll, parts = at(float(found.x))
    if parts is None or ll < at(best)[0]:
        ll, parts = at(best)
    s2, beta, u, Vi_u, A = parts
    y = X @ beta + s2 * (SC @ Vi_u)
    return _GLS(beta, np.linalg.inv(A), y, rho, ll, float(u @ u), s2)


def _difference(n: int, lag: int) -> np.ndarray:
    return (np.eye(n) - np.eye(n, k=-lag))[lag:]


def _denton(y_low: np.ndarray, x: np.ndarray, C: np.ndarray, proportional: bool, seasonal: int = 0,
            level_penalty: float = 0.0, sd: np.ndarray | None = None, order: int = 1) -> np.ndarray:
    """Denton-Cholette: the series closest to ``x`` in (proportional) first differences that meets C y = y_low.

    ``seasonal`` (s, e.g. 4 or 12): differences at lag s instead, plus ``level_penalty`` times the first-difference
    criterion, which pins the within-year pattern seasonal differences leave free. ``order`` 2: second differences
    (tempdisagg's ``h = 2``), as Cholette's form, with no condition on the first two periods. ``sd``: soft constraints, where
    ((C y - y_low) / sd)^2 is added to the criterion (sd = 0: that constraint holds exactly)."""
    n = len(x)
    if seasonal and n <= seasonal:
        raise SpecificationError(f"seasonal differences need more than {seasonal} high-frequency periods")
    if order == 2 and n < 3:
        raise SpecificationError("second differences need three or more high-frequency periods")
    D = (np.eye(n) - np.eye(n, k=-1))[1:] if not seasonal else _difference(n, seasonal)  # no condition on the first periods (Cholette)
    if order == 2:
        D = _difference(n - 1, 1) @ D
    if proportional:
        if np.any(x == 0):
            raise SpecificationError("proportional Denton needs an indicator without zeros; use denton-additive")
        W = D @ np.diag(1.0 / x)  # first differences of the ratio y / x
        A, rhs = W.T @ W, np.zeros(n)
        if seasonal and level_penalty:
            W1 = _difference(n, 1) @ np.diag(1.0 / x)
            A = A + level_penalty * (W1.T @ W1)
    elif seasonal and level_penalty:
        D1 = _difference(n, 1)
        A = D.T @ D + level_penalty * (D1.T @ D1)
        rhs = A @ x
    else:
        A, rhs = D.T @ D, D.T @ D @ x
    m = len(y_low)
    if sd is None:
        K = np.block([[A, C.T], [C, np.zeros((m, m))]])
        solution = np.linalg.lstsq(K, np.r_[rhs, y_low], rcond=None)[0]
        return solution[:n]
    # soft constraints: C y + e = y_low with the error e costing (e / sd)^2. With the multipliers nu = sd * lambda the
    # KKT system is [[A, C'F], [F C, -I]] for soft rows (F = diag(1/sd)) and the exact system's rows where sd = 0:
    # scaled so that it stays well conditioned however small or large sd is
    soft = sd > 0
    f = np.where(soft, 1.0 / np.where(soft, sd, 1.0), 1.0)
    FC = f[:, None] * C
    K = np.block([[A, FC.T], [FC, -np.diag(soft.astype(float))]])
    b = np.r_[rhs, f * y_low]
    try:
        solution = np.linalg.solve(K, b)
    except np.linalg.LinAlgError:
        solution = np.linalg.lstsq(K, b, rcond=None)[0]
    return solution[:n]


def _cholette_dagum(y_low: np.ndarray, s: np.ndarray, C: np.ndarray, rho: float, lambda_: float,
                    bias: str) -> tuple[np.ndarray, float, str]:
    """Cholette-Dagum regression-based benchmarking with an AR(1) error and binding benchmarks; the series, the bias
    and its kind.

    The model (Dagum and Cholette 2006, ch. 3; IMF QNA Manual 2017, Annex 6.1, equations A10-A13): the indicator
    corrected for its bias, s*, measures the target x with an error, s* = x + e, whose standard deviation is
    proportional to |s|^lambda_ and whose standardised value follows an AR(1) with parameter rho; the benchmarks hold,
    C x = y_low. The bias is estimated first, as the Manual's historical BI ratio: ``multiplicative`` s* = b s with
    b = sum(y_low) / sum(C s), ``additive`` s* = s + b with b = (sum(y_low) - sum(C s)) / sum(C), ``none`` s* = s;
    ``auto`` is multiplicative unless lambda_ is 0 (additive). The GLS solution (Annex 6.1, para. 30) is
    x = s* + V C'(C V C')^-1 (y_low - C s*), with V = diag(|s|^lambda_) R(rho) diag(|s|^lambda_) and R(rho) the AR(1)
    correlations rho^|i - j|: the x that minimises e' V^-1 e subject to the benchmarks. Periods past the last
    benchmark carry the last error times rho^k (the Manual's equation 15)."""
    n = len(s)
    if bias == "auto":
        bias = "additive" if lambda_ == 0 else "multiplicative"
    covered = float(np.sum(C @ s))
    if bias == "multiplicative":
        if covered == 0 or not np.isfinite(covered):
            raise SpecificationError("a multiplicative bias needs an indicator whose aggregates do not add up to zero; use bias='additive'")
        b = float(np.sum(y_low) / covered)
        adjusted = b * s
    elif bias == "additive":
        b = float((np.sum(y_low) - covered) / np.sum(C))
        adjusted = s + b
    else:
        b, adjusted = float("nan"), s
    if lambda_ != 0 and np.any(s == 0):
        raise SpecificationError("Cholette-Dagum with lambda_ above 0 needs an indicator without zeros; use lambda_=0 (additive)")
    scale = np.abs(s) ** lambda_
    i = np.arange(n)
    V = scale[:, None] * (rho ** np.abs(i[:, None] - i[None, :])) * scale[None, :]
    VC = V @ C.T
    try:
        correction = VC @ np.linalg.solve(C @ VC, y_low - C @ adjusted)
    except np.linalg.LinAlgError:
        raise SpecificationError("the Cholette-Dagum system is singular: are the benchmarks independent?") from None
    return adjusted + correction, b, bias


def _default_rho(index: pd.PeriodIndex) -> float:
    """Cholette-Dagum's rho when not given: 0.84 for quarterly data (the IMF QNA Manual's value: half the last error
    is left after a year), and the rate that leaves the same half after a year at monthly frequency (0.84 ** (1/3))."""
    base = index.freqstr.split("-")[0].rstrip("E")
    per_year = {"Q": 4, "M": 12}.get(base)
    if per_year is None:
        raise SpecificationError(f"Cholette-Dagum has a default rho for quarterly and monthly data only; give rho for {index.freqstr} data")
    return CHOLETTE_DAGUM_RHO ** (4 / per_year)


def _season_length(index: pd.PeriodIndex) -> int:
    base = index.freqstr.split("-")[0].rstrip("E")
    if base == "Q":
        return 4
    if base == "M":
        return 12
    raise SpecificationError(f"seasonal differences need quarterly or monthly data, not {index.freqstr}")


def _normalise_soft(soft: Any) -> Any:
    if soft is None:
        return None
    if isinstance(soft, Mapping):
        soft = tuple((str(k), float(v)) for k, v in soft.items())
    elif isinstance(soft, (list, tuple)):
        try:
            soft = tuple((str(k), float(v)) for k, v in soft)
        except (TypeError, ValueError):
            raise SpecificationError("soft is a standard deviation, or {low-frequency period: standard deviation}") from None
    else:
        try:
            soft = float(soft)
        except (TypeError, ValueError):
            raise SpecificationError(f"soft is a standard deviation, or {{period: standard deviation}}, not {soft!r}") from None
    values = [soft] if isinstance(soft, float) else [v for _, v in soft]
    if any(not np.isfinite(v) or v < 0 for v in values):
        raise SpecificationError("soft constraints' standard deviations are zero (exact) or positive")
    return soft


def _too_few(method: str, n: int, what: str) -> str:
    """Why a regression method refuses fewer than three low-frequency periods (or values), and what needs fewer."""
    return (f"fewer than three low-frequency {what} are covered by the indicators ({n}): {method} estimates its parameters "
            "from them; Denton benchmarking (method='denton' or 'denton-additive') needs only one")


@positional()
@dataclass(frozen=True)
class TemporalDisaggregation:
    """``formula``: the low-frequency series on high-frequency indicators (``gdp ~ ip + emp``; ``gdp ~ 1`` for none).

    ``method``: ``chow-lin`` (AR(1) residual, rho by maximum likelihood), ``chow-lin-minrss`` (rho by the minimum
    GLS-weighted residual sum of squares, V from the AR(1) correlation matrix: tempdisagg's ``chow-lin-minrss-ecotrim``),
    ``fernandez`` (random walk), ``litterman`` and ``litterman-minrss`` (random walk with AR(1)
    increments, Litterman 1983), ``denton`` (proportional), ``denton-additive`` or ``cholette-dagum`` (regression-based
    benchmarking with an AR(1) error, Dagum and Cholette 2006).
    ``conversion``: how the low-frequency data aggregate the high-frequency series (sum, average, first, last). None
    (the default): from the target's ``Variable.measure``, as ``Dataset.to_freq`` aggregates (flows and counts summed,
    stocks the last value, rates, indices and ratios averaged), or a sum when it has no measure; the summary and
    ``provenance.resolved`` say which. ``fit(..., aggregation=C)`` gives any aggregation matrix instead.
    ``rho``: Chow-Lin and Litterman: fix rho instead of estimating it. Cholette-Dagum: the AR(1) parameter of the
    error, between -1 and 1 (not estimated; None: 0.84 for quarterly data, the IMF QNA Manual's value, which leaves
    half the last quarter's error after a year, and 0.84 ** (1/3) for monthly). Near 1, Cholette-Dagum approaches
    Denton (proportional with ``lambda_=1``); smaller, extrapolations return faster to the bias-corrected indicator.
    ``rho_bounds``: the range rho is estimated in, by default [0, 0.999] (tempdisagg's: rho is kept non-negative);
    ``(-0.999, 0.999)`` allows negative rho. An estimate at an end of the range is reported in the summary's notes.
    ``soft``: soft constraints: the standard deviation of the error on the low-frequency values (in their units), one
    for all, or ``{period: sd}`` (periods not named stay exact; 0 = exact). Regression methods treat it as measurement
    error on the aggregates (GLS); Denton adds ((C y - Y) / sd)^2 to its criterion. ``None`` (the default): exact.
    ``differences``: Denton: ``first`` (the default), ``second`` (second differences, tempdisagg's ``h = 2``: the
    adjustment's growth changes as little as possible, so it follows a trend rather than a level) or ``seasonal`` (lag
    4 for quarterly, 12 for monthly data), which keeps the indicator's seasonal pattern; ``level_penalty``: with seasonal differences, the weight on first
    differences that pins the pattern seasonal differences leave free (None: 0.001; 0: none, the minimum-norm solution).
    ``lambda_``: Cholette-Dagum: the error's standard deviation is proportional to the indicator to this power: 1
    (the default) proportional, 0 additive, 0.5 in between. ``bias``: Cholette-Dagum: the indicator's bias, removed
    before benchmarking: ``multiplicative`` (the indicator times the ratio of the benchmarks' sum to its aggregates'
    sum, the Manual's historical BI ratio), ``additive`` (plus the average difference per high-frequency period),
    ``none``; ``auto`` (the default) is multiplicative, or additive when lambda_ is 0. The benchmarks are binding:
    ``soft`` is not available for Cholette-Dagum.

    ``penalty``: ``ridge``, ``lasso`` or ``elastic-net`` on the GLS-whitened low-frequency regression (chow-lin,
    fernandez, litterman), for many indicators and few years: minimises (1/2m)||L^-1(Y - C X b)||^2 + alpha sum_j w_j
    (l1_ratio |b_j| + (1 - l1_ratio)/2 b_j^2) with V = L L' (glmnet's form), over indicators standardised in the
    whitened regression (``standardize``). ``alpha``: the penalty, or None to choose it by ``tuning``: ``bic`` (the
    default) or ``aic`` over a path of 50 values, or ``rolling`` (expanding-window one-step predictions of the next
    low-frequency value: validates the low-frequency fit, not the high-frequency path). ``l1_ratio``: elastic net's
    lasso share (None: 0.5). ``penalty_weights``: ``{term: weight}`` multiplying each term's penalty; the constant and
    deterministic terms (``obsnum()``, ``step("2010Q1")``, ``ramp(...)``) are not penalised unless given a weight, and weight 0
    leaves any term unpenalised. With rho estimated, it is chosen on a grid of 41 values in ``rho_bounds`` by the
    criterion (by BIC when ``tuning`` is rolling, which then chooses alpha at that rho). The coefficients have no
    standard errors (inference after selection is not available), so ``intervals`` and ``draws`` take them as known.
    ``sparse-chow-lin`` is the published sparse temporal disaggregation estimator (Mosley, Eckley and Gibberd 2022),
    as R DisaggregateTS's ``spTD`` computes it: the lasso path on the whitened Chow-Lin regression (every term
    penalised, the constant too, nothing standardised) cut at m/2 non-zero coefficients, each step refitted by least
    squares, the refit with the smallest BIC kept; rho by Brent's method on ``rho_bounds``. Its tuning is fixed
    (``penalty="lasso"`` is the extension with choices). ``sparse-chow-lin-adaptive``: a second path on the columns
    scaled by the first estimate (``adaptive-spTD``). Matched to DisaggregateTS 3.0.1. Judge either by
    ``pseudo_disaggregation``, not by its annual fit.

    ``engine``: ``gls`` (the default) or ``state-space``: Chow-Lin and Fernandez by the Kalman filter and smoother on
    the state-space form (Proietti 2006: the residual, the coefficients as diffuse states and a cumulator that adds up
    each low-frequency span), with the same estimates, rho, likelihood and covariances as GLS; ``draws`` then come from
    Durbin and Koopman's (2002) simulation smoother. Exact constraints, no penalty, and an aggregation matrix whose
    rows cover separate spans.
    """
    maturity: ClassVar[str] = "beta"

    formula: str
    method: Method = "chow-lin"
    conversion: Conversion | None = None  # None: from the target's measure (a sum when it has none)
    rho: float | None = None  # Chow-Lin and Litterman: fix rho instead of estimating it
    rho_bounds: tuple[float, float] = (0.0, 0.999)  # tempdisagg's default keeps rho non-negative
    soft: float | tuple[tuple[str, float], ...] | None = None  # exact constraints unless given
    differences: Differences = "first"  # Denton: first, second or seasonal differences
    level_penalty: float | None = None  # seasonal Denton: weight on first differences (None: 0.001)
    lambda_: float = 1.0  # Cholette-Dagum: the error's sd proportional to |indicator| ** lambda_ (1 proportional, 0 additive)
    bias: Bias = "auto"  # Cholette-Dagum: the indicator's bias (auto: multiplicative, or additive when lambda_ is 0)
    penalty: Penalty | None = None  # ridge, lasso or elastic-net on the whitened regression (chow-lin, fernandez, litterman)
    alpha: float | None = None  # the penalty's strength; None: chosen by tuning
    l1_ratio: float | None = None  # elastic net's lasso share (None: 0.5)
    penalty_weights: tuple[tuple[str, float], ...] | None = None  # {term: weight}; constant and deterministic terms 0
    standardize: bool = True  # penalise the whitened indicators standardised to unit root mean square
    tuning: Tuning = "bic"  # how alpha (and rho) are chosen: bic, aic or rolling
    engine: Engine = "gls"  # gls, or state-space (Kalman filter and smoother; chow-lin and fernandez)

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise SpecificationError(f"unknown method {self.method!r}; one of {', '.join(METHODS)}")
        if self.differences not in ("first", "second", "seasonal"):
            raise SpecificationError("differences is 'first', 'second' or 'seasonal'")
        if self.differences != "first" and not self.method.startswith("denton"):
            raise SpecificationError(f"{self.differences} differences are for Denton; the regression methods model the residual instead")
        if self.differences == "second" and self.level_penalty is not None:
            raise SpecificationError("level_penalty is for seasonal differences")
        if self.level_penalty is not None and (not np.isfinite(self.level_penalty) or self.level_penalty < 0):
            raise SpecificationError("level_penalty is zero or positive")
        object.__setattr__(self, "soft", _normalise_soft(self.soft))
        if self.bias not in BIASES:
            raise SpecificationError(f"bias is one of {', '.join(BIASES)}, not {self.bias!r}")
        try:
            lam = float(self.lambda_)
        except (TypeError, ValueError):
            raise SpecificationError(f"lambda_ is a number, not {self.lambda_!r}") from None
        if not np.isfinite(lam) or lam < 0:
            raise SpecificationError("lambda_ is zero (additive) or positive (1: proportional)")
        object.__setattr__(self, "lambda_", lam)
        if self.method == "cholette-dagum":
            if self.rho is not None and not -1 < self.rho < 1:
                raise SpecificationError(f"Cholette-Dagum's rho is between -1 and 1, not {self.rho!r}")
            if self.soft is not None:
                raise SpecificationError("Cholette-Dagum's benchmarks are binding here: soft constraints are for the other methods")
        elif lam != 1.0 or self.bias != "auto":
            raise SpecificationError("lambda_ and bias are for Cholette-Dagum (method='cholette-dagum')")
        self._check_penalty()
        self._check_engine()
        if self.method.endswith("minrss") and self.soft is not None and self.rho is None:
            raise SpecificationError("soft constraints need rho by maximum likelihood (chow-lin, litterman) or a fixed rho: "
                                     "the minimum weighted residual sum of squares is defined for exact constraints")
        bounds = tuple(float(b) for b in self.rho_bounds)
        if len(bounds) != 2 or not -1 < bounds[0] < bounds[1] < 1:
            raise SpecificationError(f"rho_bounds is two numbers between -1 and 1, low first, not {self.rho_bounds!r}")
        object.__setattr__(self, "rho_bounds", bounds)

    def _check_engine(self) -> None:
        if self.engine not in ENGINES:
            raise SpecificationError(f"engine is one of {', '.join(ENGINES)}, not {self.engine!r}")
        if self.engine == "gls":
            return
        if self.method not in STATE_SPACE or self.penalised:
            raise SpecificationError(f"the state-space engine has chow-lin and fernandez (Proietti 2006), not "
                                     f"{self.method if not self.penalised else 'penalised fits'}: use engine='gls'")
        if self.soft is not None:
            raise SpecificationError("the state-space engine needs exact constraints: soft= is for engine='gls'")

    @property
    def penalised(self) -> bool:
        return self.penalty is not None or self.method in SPARSE

    def _check_penalty(self) -> None:
        weights = self.penalty_weights
        if isinstance(weights, Mapping):
            weights = tuple((str(k), float(v)) for k, v in weights.items())
            object.__setattr__(self, "penalty_weights", weights)
        if self.method in SPARSE and self.penalty is not None:
            raise SpecificationError(f"{self.method} is the lasso by definition: give penalty= with chow-lin, fernandez or litterman instead")
        if self.method in SPARSE:
            given = [k for k, d in (("alpha", None), ("l1_ratio", None), ("penalty_weights", None), ("tuning", "bic"),
                                    ("standardize", True)) if getattr(self, k) != d]
            if given:
                raise SpecificationError(f"{self.method} is the published estimator, its tuning fixed (BIC on refitted steps): "
                                         f"{', '.join(given)} {'is' if len(given) == 1 else 'are'} for penalty='lasso' with chow-lin")
            if self.soft is not None:
                raise SpecificationError("penalised fits need exact constraints: soft= is for the unpenalised methods")
            return
        if not self.penalised:
            given = [k for k, d in (("alpha", None), ("l1_ratio", None), ("penalty_weights", None), ("tuning", "bic"),
                                    ("standardize", True)) if getattr(self, k) != d]
            if given:
                raise SpecificationError(f"{', '.join(given)} {'is' if len(given) == 1 else 'are'} for penalised fits: give penalty= "
                                         "(ridge, lasso, elastic-net) or method='sparse-chow-lin'")
            return
        if self.penalty is not None and self.penalty not in PENALTIES:
            raise SpecificationError(f"penalty is one of {', '.join(PENALTIES)}, not {self.penalty!r}")
        if self.penalty is not None and self.method not in PENALISABLE:
            raise SpecificationError(f"penalty= is for {', '.join(PENALISABLE)} (a regression with a residual model), not {self.method}")
        if self.soft is not None:
            raise SpecificationError("penalised fits need exact constraints: soft= is for the unpenalised methods")
        if self.tuning not in TUNINGS:
            raise SpecificationError(f"tuning is one of {', '.join(TUNINGS)}, not {self.tuning!r}")
        if self.alpha is not None and (not np.isfinite(self.alpha) or self.alpha < 0):
            raise SpecificationError(f"alpha is zero or positive, not {self.alpha!r}")
        if self.l1_ratio is not None:
            if self.penalty != "elastic-net":
                raise SpecificationError("l1_ratio is for penalty='elastic-net'")
            if not 0 < self.l1_ratio < 1:
                raise SpecificationError(f"l1_ratio is between 0 and 1 (exclusive), not {self.l1_ratio!r}")
        for k, v in weights or ():
            if not np.isfinite(v) or v < 0:
                raise SpecificationError(f"penalty weight for {k!r} is zero or positive, not {v!r}")

    def _l1_ratio(self) -> float:
        if self.method in SPARSE or self.penalty == "lasso":
            return 1.0
        if self.penalty == "ridge":
            return 0.0
        return 0.5 if self.l1_ratio is None else float(self.l1_ratio)

    def _penalty_weights(self, names: list[str], deterministic: list[bool]) -> np.ndarray:
        w = np.array([0.0 if d else 1.0 for d in deterministic])
        given = dict(self.penalty_weights or ())
        unknown = [k for k in given if k not in names]
        if unknown:
            raise NotFoundError(f"penalty_weights names {unknown[0]!r}, which is not a term of {self.formula!r} ({', '.join(names)})")
        for j, n in enumerate(names):
            if n in given:
                w[j] = given[n]
        if not np.any(w > 0):
            raise SpecificationError("every term is unpenalised: nothing for the penalty to act on")
        return w

    def _soft_sd(self, labels: list[str], every: list[str]) -> np.ndarray | None:
        """The standard deviation of each constraint's error (0 = exact), or None when every constraint is exact."""
        if self.soft is None:
            return None
        if isinstance(self.soft, float):
            sd = np.full(len(labels), self.soft)
        else:
            given = dict(self.soft)
            unknown = [k for k in given if k not in every]
            if unknown:
                raise NotFoundError(f"soft names {unknown[0]!r}, which is not a low-frequency period or constraint ({every[0]}...)")
            sd = np.array([given.get(k, 0.0) for k in labels])
        return sd if np.any(sd > 0) else None

    def fit(self, low: Dataset, high: Dataset, aggregation: Any = None, span: Any = None) -> FittedDisaggregation:
        """Disaggregate ``low``'s series with ``high``'s indicators.

        The sample: each dataset's active sample, the same as trimming it (the low-frequency values and the indicators
        outside it are not used, and a lag reaching before it is blank), or ``span``, the first and last low-frequency
        periods (the indicators' periods within them; or a ``Sample``), which replaces both. The provenance records
        the high-frequency periods fitted and the rule that chose them.

        ``aggregation``: an aggregation matrix C (low × high) in place of ``conversion``, so that C y = Y: a Matrix or
        DataFrame with one row per low-frequency value (named as ``low``'s rows: periods, or any labels in a
        cross-section dataset) and one column per high-frequency period (named as ``high``'s), a dataset at the high
        frequency with one series of weights per constraint, a CSV, Excel or Parquet file laid out like the Matrix, or
        an array matched by position (see ``aggregation_matrix``). Rows whose low-frequency value is missing are
        dropped; the rest must be independent and lie within the indicators' sample."""
        from .estimation.design import as_series
        from .estimation.equation import Equation
        from .expr import evaluate

        eq = Equation(self.formula)
        if "seasonal()" in eq.categoricals:
            raise SpecificationError("seasonal() dummies cannot be estimated from low-frequency data: every year has each "
                                     "season once, so they aggregate to the constant. The seasonal pattern comes from the "
                                     "indicators (or Denton in seasonal differences, differences='seasonal')")
        if eq.categoricals or eq.fixed_effects:
            raise SpecificationError("C() and fe() are not available in a disaggregation formula: give dummies as "
                                     "indicator series (a step or a pulse: step(\"2010Q1\"), pulse(\"2010Q1\"))")
        if eq.form != "linear" or eq.params:
            raise SpecificationError("a disaggregation formula is linear in its indicators (gdp ~ ip + emp)")
        target = eq.require_dependent()
        if target not in low.names:
            raise NotFoundError(f"no series {target!r} in the low-frequency data")
        if high.time_axis is None or high.kind != "time_series":
            raise SpecificationError("temporal disaggregation needs two time series datasets")
        if aggregation is None and (low.time_axis is None or low.kind != "time_series"):
            raise SpecificationError("temporal disaggregation needs two time series datasets (or an aggregation matrix)")
        if aggregation is not None and self.conversion not in (None, "sum"):
            raise SpecificationError("an aggregation matrix replaces conversion: put the averages' weights in the matrix")
        conversion, conversion_reason = None, None
        if aggregation is None:
            conversion, conversion_reason = _conversion_for(self.conversion, low, target)
        original_low, original_high = low, high
        low, high, sample_source, sample_definition = _samples(low, high, span)
        hi_index = high.frame.index
        y_low_all = low[target].astype(float)
        from .expr.nodes import row_function

        info: dict[str, Any] = {}
        cols = []
        names = []
        deterministic = []
        if eq.intercept:
            cols.append(np.ones(len(hi_index)))
            names.append("const")
            deterministic.append(True)
        for term in eq.terms:
            cols.append(as_series(evaluate(term.expr, high.lagged), hi_index).to_numpy(float))
            names.append(term.label)
            deterministic.append(any(row_function(node) for node in term.expr.walk()))
        if self.penalty is not None:
            info["penalty_weights"] = self._penalty_weights(names, deterministic)
        X_all = np.column_stack(cols) if cols else np.zeros((len(hi_index), 0))
        ok = np.all(np.isfinite(X_all), axis=1) if X_all.shape[1] else np.ones(len(hi_index), bool)
        if not ok.any():
            raise SpecificationError("the indicators have no complete observations")
        first, last = np.flatnonzero(ok)[[0, -1]]
        if not ok[first : last + 1].all():
            raise SpecificationError("the indicators have gaps; disaggregation needs an unbroken high-frequency sample")
        hi = pd.PeriodIndex(hi_index[first : last + 1])
        X = X_all[first : last + 1]
        dropped = 0
        if aggregation is None:
            covered = [p for p in y_low_all.dropna().index if p.start_time >= hi[0].start_time and p.end_time <= hi[-1].end_time]
            if len(covered) < (1 if self.method in ("denton", "denton-additive") else 3):  # Denton estimates nothing
                raise SpecificationError("no low-frequency period is covered by the indicators" if self.method in ("denton", "denton-additive")
                                         else _too_few(self.method, len(covered), "periods"))
            lo = pd.PeriodIndex(covered)
            used_rows: Any = lo
            y_low = y_low_all.loc[lo].to_numpy(float)
            C = conversion_matrix(lo, hi, conversion)
            labels = [str(p) for p in lo]
            every = [str(p) for p in y_low_all.index]
        else:
            C, lo, used_rows, y_low, labels, every, dropped = self._matrix_rows(aggregation, high, y_low_all, int(first), int(last))
            info["aggregation"] = f"an aggregation matrix of {len(labels)} constraints" + (f" ({dropped} dropped: no value)" if dropped else "")
        sd = self._soft_sd(labels, every)
        if sd is not None:
            info["soft"] = sd
        cd_rho = None
        if self.method.startswith("denton") or self.method == "cholette-dagum":
            preliminary = X @ np.ones(X.shape[1]) if names != ["const"] else np.ones(len(hi))
            if len(names) > 2 or (len(names) == 2 and names[0] != "const"):
                which = "Denton" if self.method.startswith("denton") else "Cholette-Dagum"
                raise SpecificationError(f"{which} takes one indicator (gdp ~ ip) or none (gdp ~ 1)")
            if len(names) == 2:
                preliminary = X[:, 1]
        if self.method == "cholette-dagum":
            cd_rho = float(self.rho) if self.rho is not None else _default_rho(hi)
            y, b, kind = _cholette_dagum(y_low, preliminary, C, cd_rho, self.lambda_, self.bias)
            info["preliminary"] = (b * preliminary if kind == "multiplicative" else preliminary + b if kind == "additive"
                                   else preliminary)  # the bias-corrected indicator
            info.update(bias=kind, bias_value=b, indicator=preliminary,
                        rho_criterion="given" if self.rho is not None else "the default for the frequency, not estimated")
            params, cov, rho = np.zeros(0), np.zeros((0, 0)), cd_rho
            names = []
        elif self.method.startswith("denton"):
            seasonal = _season_length(hi) if self.differences == "seasonal" else 0
            penalty = (DEFAULT_LEVEL_PENALTY if self.level_penalty is None else self.level_penalty) if seasonal else 0.0
            order = 2 if self.differences == "second" else 1
            if seasonal:
                info["differences"] = f"seasonal differences (lag {seasonal}), first-difference weight {penalty:g}"
            elif order == 2:
                info["differences"] = "second differences"
            y = _denton(y_low, preliminary, C, proportional=self.method == "denton", seasonal=seasonal, level_penalty=penalty, sd=sd,
                        order=order)
            info["preliminary"] = preliminary
            params, cov, rho = np.zeros(0), np.zeros((0, 0)), np.nan
            names = []
        else:
            g = self._regression(y_low, X, C, len(hi), sd, info)
            y, params, cov, rho = g.y, g.beta, g.cov_beta, g.rho
            info.update(loglike=g.loglike, sigma2=g.sigma2, preliminary=X @ params, indicators=X)
            if len(y_low) < SMALL_SAMPLE and not self.penalised:
                info["small_sample"] = (f"only {len(y_low)} low-frequency values for {len(names)} coefficient(s)"
                                        + (" and rho" if self.method != "fernandez" and self.rho is None else "")
                                        + ": the estimates are imprecise; read their standard errors, or fix rho")
        series = pd.Series(y, index=hi, name=target)
        if aggregation is None:  # each high-frequency period in a low-frequency period used, or between them
            owner = pd.PeriodIndex([p.asfreq(lo.freq, how="end") for p in hi])
            info["covered"] = np.asarray(owner.isin(lo))
        else:  # each constraint's span, from its first weighted period to its last
            covered = np.zeros(len(hi), bool)
            for row in C != 0:
                where = np.flatnonzero(row)
                covered[where[0] : where[-1] + 1] = True
            info["covered"] = covered
        if target in low.variables:
            info["target_variable"] = low.variables[target]
        info["conversion"] = conversion
        if conversion_reason:
            info["conversion_reason"] = conversion_reason
        from ._capture import data_fingerprint
        from ._version import __version__
        from .metadata import Provenance

        indicators = sorted(set().union(*(t.expr.variables() for t in eq.terms))) if eq.terms else []
        spec: dict[str, Any] = {"formula": self.formula, "method": self.method}
        if aggregation is not None:
            spec["aggregation"] = f"matrix ({len(labels)} constraints)"
        for key, default in (("soft", None), ("differences", "first"), ("level_penalty", None), ("lambda_", 1.0), ("bias", "auto"),
                             ("penalty", None), ("alpha", None), ("l1_ratio", None), ("penalty_weights", None), ("standardize", True),
                             ("tuning", "bic"), ("engine", "gls")):
            if getattr(self, key) != default:
                spec[key] = getattr(self, key)
        prov = Provenance(
            data_vintages={**{n: high.variables[n].vintage for n in indicators if n in high.variables},
                           **({target: low.variables[target].vintage} if target in low.variables else {})},
            spec=spec, method={"type": "temporal disaggregation", "method": self.method,
                               **({"rho": cd_rho, "bias": info["bias"]} if cd_rho is not None else {})},
            sample=(str(hi[0]), str(hi[-1])), nobs=len(lo), dropped=dropped, package_version=__version__,
            data_fingerprint=f"{data_fingerprint(original_low, [target], used_rows)}:{data_fingerprint(original_high, indicators, hi)}",
            messages=(info["rho_note"],) if "rho_note" in info else (), sample_source=sample_source,
            warnings=tuple(f"DisaggregationWarning: {info[k]}" for k in ("rho_note", "small_sample") if k in info),
            resolved={"conversion": f"{conversion} ({conversion_reason})"} if conversion_reason else None,
            sample_definition=sample_definition)
        return FittedDisaggregation(self, series, names, params, cov, rho, lo, y_low, C, info, prov)

    def _matrix_rows(self, aggregation: Any, high: Dataset, y_low_all: pd.Series, first: int, last: int) -> tuple[Any, ...]:
        """The aggregation matrix restricted to the indicators' sample and the low-frequency values it meets."""
        C_all, rows = _aggregation_rows(aggregation, high)
        low_labels = [str(i) for i in y_low_all.index]
        if rows is None:
            if C_all.shape[0] != len(y_low_all):
                raise SpecificationError(f"the aggregation matrix has {C_all.shape[0]} rows for {len(y_low_all)} low-frequency values; "
                                         "name its rows as the low-frequency data's to match them by name")
            labels, positions = low_labels, list(range(len(low_labels)))
        else:
            if len(set(rows)) != len(rows):
                raise SpecificationError("the aggregation matrix's rows need different names")
            where = {lab: i for i, lab in enumerate(low_labels)}
            labels, positions = list(rows), [where.get(r, -1) for r in rows]
        values = np.array([y_low_all.iloc[p] if p >= 0 else np.nan for p in positions], float)
        keep = np.isfinite(values)
        if not keep.any():
            raise DataError("no row of the aggregation matrix has a low-frequency value (its rows are named as the low-frequency data's)")
        C_keep = C_all[keep]
        outside = np.any(C_keep[:, :first] != 0, axis=1) | np.any(C_keep[:, last + 1 :] != 0, axis=1)
        kept = [lab for lab, k in zip(labels, keep) if k]
        if outside.any():
            raise SpecificationError(f"constraint {kept[int(np.flatnonzero(outside)[0])]!r} uses high-frequency periods outside the "
                                     "indicators' sample; drop its value or shorten the matrix")
        C = C_keep[:, first : last + 1]
        if np.any(np.all(C == 0, axis=1)):
            raise SpecificationError(f"constraint {kept[int(np.flatnonzero(np.all(C == 0, axis=1))[0])]!r} has no weights")
        if len(kept) < (1 if self.method in ("denton", "denton-additive") else 3):  # Denton estimates nothing
            raise SpecificationError("no low-frequency value is covered by the indicators" if self.method in ("denton", "denton-additive")
                                     else _too_few(self.method, len(kept), "values"))
        rank = np.linalg.matrix_rank(C)
        if rank < C.shape[0]:
            raise SpecificationError(f"the aggregation constraints are not independent (rank {rank} of {C.shape[0]}): a row repeats or "
                                     "is a combination of others")
        used = [y_low_all.index[p] for p, k in zip(positions, keep) if k]
        return C, pd.Index(kept), pd.Index(used), values[keep], kept, [*low_labels, *labels], int((~keep).sum())

    def _sparse_fit(self, y_low: np.ndarray, X: np.ndarray, C: np.ndarray, n: int, info: dict[str, Any], ar1_sc: Any) -> _GLS:
        """Sparse temporal disaggregation (Mosley, Eckley and Gibberd 2022), as DisaggregateTS's spTD and adaptive-spTD:
        every term penalised (the constant too), the whitened columns as they are, the lasso path refitted by least
        squares step by step and the smallest BIC kept; rho by Brent's method on rho_bounds (its BIC, minimised)."""
        from ._penalised import sparse_td

        adaptive = self.method.endswith("adaptive")

        def at(r: float) -> Any:
            return sparse_td(y_low, X, C, ar1_sc(n, r), r, adaptive)

        if self.rho is not None:
            res = at(float(self.rho))
        else:
            lo_b, hi_b = self.rho_bounds
            found = optimize.minimize_scalar(lambda r: at(r).criterion, bounds=(lo_b, hi_b), method="bounded", options={"xatol": 1e-16})
            res = at(float(found.x))
            info["rho_criterion"] = f"the smallest BIC (Brent's method on [{lo_b:g}, {hi_b:g}])"
            for end, bound in (("lower", lo_b), ("upper", hi_b)):
                if abs(res.rho - bound) < _AT_BOUND:
                    info["rho_note"] = f"rho is at the {end} end of its search range [{lo_b:g}, {hi_b:g}]"
        k = len(res.beta)
        info["penalty"] = {"kind": "lasso", "alpha": res.alpha, "l1_ratio": 1.0, "df": res.df, "tuning": "bic", "criterion": res.criterion,
                           "nonzero": int(np.sum(res.beta != 0)), "penalised_terms": k, "standardize": False, "path": {},
                           "refit": True}
        return _GLS(res.beta, np.full((k, k), np.nan), res.y, res.rho, res.loglike, res.rss, res.sigma2, res.wrss)

    def _penalised_fit(self, y_low: np.ndarray, X: np.ndarray, C: np.ndarray, n: int, info: dict[str, Any], ar1_sc: Any,
                       litterman_sc: Any) -> _GLS:
        """Ridge, lasso or elastic net on the whitened regression (``_penalised``), with alpha and rho tuned."""
        from ._penalised import penalised_gls, tune

        if self.method in SPARSE:
            return self._sparse_fit(y_low, X, C, n, info, ar1_sc)
        l1 = self._l1_ratio()
        w = np.asarray(info["penalty_weights"], float)
        method = self.method
        tuning = self.tuning
        cov_of = {"chow-lin": ar1_sc, "litterman": litterman_sc}.get(method)

        def at(r: float, how: str) -> Any:
            SC = _rw_cov(n) @ C.T if cov_of is None else cov_of(n, r)
            return penalised_gls(y_low, X, C, SC, r, l1_ratio=l1, w=w, standardize=self.standardize, alpha=self.alpha, tuning=how)

        if cov_of is None:
            res = at(1.0, tuning)
        elif self.rho is not None:
            res = at(float(self.rho), tuning)
        else:
            lo_b, hi_b = self.rho_bounds
            grid = np.linspace(lo_b, hi_b, 41)
            first_pass = "bic" if tuning == "rolling" else tuning
            res = tune(lambda r: at(r, first_pass), grid)
            if tuning == "rolling":
                path = res.path
                res = at(res.rho, "rolling")
                res.path = {**res.path, "rho_grid": path["rho_grid"], "rho_criterion": path["rho_criterion"]}
            info["rho_criterion"] = f"{first_pass.upper()} on a grid of 41 in [{lo_b:g}, {hi_b:g}]"
            for end, bound in (("lower", lo_b), ("upper", hi_b)):
                if abs(res.rho - bound) < _AT_BOUND:
                    info["rho_note"] = f"rho is at the {end} end of its search range [{lo_b:g}, {hi_b:g}]"
        kind = "lasso" if self.method in SPARSE else self.penalty
        info["penalty"] = {"kind": kind, "alpha": res.alpha, "l1_ratio": l1, "df": res.df, "tuning": tuning if self.alpha is None else "given",
                           "criterion": res.criterion, "nonzero": int(np.sum((res.beta != 0) & (w > 0))), "penalised_terms": int(np.sum(w > 0)),
                           "standardize": self.standardize, "path": res.path}
        k = len(res.beta)
        return _GLS(res.beta, np.full((k, k), np.nan), res.y, res.rho, res.loglike, res.rss, res.sigma2, res.wrss)

    def _regression(self, y_low: np.ndarray, X: np.ndarray, C: np.ndarray, n: int, sd: np.ndarray | None, info: dict[str, Any]) -> _GLS:
        def fit_at(SC: np.ndarray, r: float) -> _GLS:
            return _gls(y_low, X, C, SC, r) if sd is None else _gls_soft(y_low, X, C, SC, r, sd**2)

        def litterman_sc(n: int, r: float) -> np.ndarray:  # Sigma C' = M (M' C'): n^2 m, no n-by-n product or inverse
            M = _litterman_factor(n, r)
            return M @ (M.T @ C.T)

        def ar1_sc(n: int, r: float) -> np.ndarray:
            return _ar1_cov(n, r) @ C.T

        if self.penalised:
            return self._penalised_fit(y_low, X, C, n, info, ar1_sc, litterman_sc)
        if self.engine == "state-space":
            info["engine"] = "state space (Kalman filter and smoother, exact diffuse coefficients; Proietti 2006)"
            if self.method == "fernandez":
                return _gls_state_space(y_low, X, C, "fernandez", 1.0)
            if self.rho is not None:
                return _gls_state_space(y_low, X, C, "chow-lin", self.rho)
            return self._search_rho(lambda r: -_gls_state_space(y_low, X, C, "chow-lin", r).loglike,
                                    lambda r: _gls_state_space(y_low, X, C, "chow-lin", r), True, info)
        if self.method == "fernandez":
            return fit_at(_rw_cov(n) @ C.T, 1.0)
        cov_of = ar1_sc if self.method.startswith("chow-lin") else litterman_sc
        if self.rho is not None:
            return fit_at(cov_of(n, self.rho), self.rho)
        ml = not self.method.endswith("minrss")

        def objective(r: float) -> float:
            res = fit_at(cov_of(n, r), r)
            if ml:
                return -res.loglike
            # minimum RSS: the GLS-weighted sum of squares u'V^-1 u, as tempdisagg computes it. Chow-Lin's V is from the
            # AR(1) correlation matrix (tempdisagg's "ecotrim" variant); _ar1_cov is the covariance, (1 - r^2) times
            # larger, so the weighted sum of squares is divided by (1 - r^2). Litterman's covariance is used as it is.
            return res.wrss / (1 - r * r) if cov_of is ar1_sc else res.wrss

        return self._search_rho(objective, lambda r: fit_at(cov_of(n, r), r), ml, info)

    def _search_rho(self, objective: Any, fit: Any, ml: bool, info: dict[str, Any]) -> _GLS:
        """Rho by the criterion: a grid of 41 in ``rho_bounds``, then Brent's method between the best's neighbours."""
        lo_b, hi_b = self.rho_bounds
        grid = np.linspace(lo_b, hi_b, 41)
        best = grid[int(np.argmin([objective(r) for r in grid]))]
        step = (hi_b - lo_b) / 40
        found = optimize.minimize_scalar(objective, bounds=(max(lo_b, best - step), min(hi_b, best + step)), method="bounded",
                                         options={"xatol": 1e-6})
        r = float(found.x)
        info["rho_criterion"] = "maximum likelihood" if ml else "minimum weighted residual sum of squares"
        for end, bound in (("lower", lo_b), ("upper", hi_b)):
            if abs(r - bound) < _AT_BOUND:
                info["rho_note"] = (f"rho is at the {end} end of its search range [{lo_b:g}, {hi_b:g}]"
                                    + ("; rho_bounds=(-0.999, 0.999) allows negative values" if end == "lower" and lo_b >= 0 else ""))
        return fit(r)


@dataclass(frozen=True, eq=False)
class FittedDisaggregation:
    spec: TemporalDisaggregation
    series: pd.Series  # the high-frequency series
    names: list[str]
    params: np.ndarray
    cov: np.ndarray
    rho: float
    low_index: pd.Index  # the low-frequency periods (or an aggregation matrix's row names) used
    low_values: np.ndarray
    C: np.ndarray = field(repr=False)
    info: dict[str, Any] = field(default_factory=dict)
    provenance: Any = None  # data vintages, sample, method, fingerprint

    # -- uncertainty -------------------------------------------------------------------------------------------------

    def _sigma(self) -> np.ndarray:
        """The regression methods' residual covariance Sigma over the fitted periods (up to its scale)."""
        n, method = len(self.series), self.spec.method
        if method == "fernandez":
            return _rw_cov(n)
        if method.startswith("chow-lin") or method in SPARSE:
            return _ar1_cov(n, self.rho)
        return _litterman_cov(n, self.rho)

    def _error_covariance(self, parameters: bool) -> tuple[np.ndarray, float, int]:
        """The covariance of the series' error given the low-frequency data, the residual variance used and its degrees
        of freedom. Without ``parameters`` the coefficients (or the bias) are taken as known; with them, their
        estimation error is added (Chow and Lin 1971). Rho is taken as known either way."""
        method = self.spec.method
        if method.startswith("denton"):
            raise NotSupportedError("Denton is a smoothing rule, not a statistical model: it has no error covariance, so no "
                                    "intervals or draws. Use chow-lin, fernandez or litterman (an indicator regression with a "
                                    "residual model) or cholette-dagum (an indicator with an AR(1) error)")
        C, Y = self.C, self.low_values
        n, m = len(self.series), len(Y)
        if method == "cholette-dagum":
            s = np.asarray(self.info["indicator"], dtype=float)
            scale = np.abs(s) ** self.spec.lambda_
            i = np.arange(n)
            V = scale[:, None] * (self.rho ** np.abs(i[:, None] - i[None, :])) * scale[None, :]
            VC = V @ C.T
            M = C @ VC
            kind = self.info.get("bias", "none")
            estimated = kind in ("multiplicative", "additive")
            df = m - (1 if estimated else 0)
            if df < 1:
                raise SpecificationError("the error's variance is estimated from the benchmarks' discrepancies: "
                                         "Cholette-Dagum needs two or more benchmarks for it (one more than the bias uses)")
            r = Y - C @ np.asarray(self.info["preliminary"], dtype=float)
            sigma2 = float(r @ linalg.solve(M, r, assume_a="pos")) / df
            T = np.eye(n) - VC @ linalg.solve(M, C, assume_a="pos")
            if parameters and estimated:  # the bias estimated as a ratio of sums: its error moves the whole path
                direction = s if kind == "multiplicative" else np.ones(n)
                weights = C.sum(axis=0)
                T = T @ (np.eye(n) - np.outer(direction, weights) / float(weights @ direction))
            cov = sigma2 * (T @ V @ T.T)
            return (cov + cov.T) / 2, sigma2, df
        if parameters and "penalty" in self.info:
            raise NotSupportedError("a penalised fit's coefficients have no standard errors (inference after selection and "
                                    "shrinkage is not available): use parameters=False, which takes them as known")
        X = np.asarray(self.info["indicators"], dtype=float)
        S = self._sigma()
        sd = self.info.get("soft")
        k = X.shape[1]
        if sd is None:
            V = C @ S @ C.T
            u = Y - C @ X @ self.params
            df = max(m - (int(round(self.info["penalty"]["df"])) if "penalty" in self.info else k), 1)
            sigma2 = float(u @ linalg.solve(V, u, assume_a="pos")) / df
            W = sigma2 * S
            Vw = sigma2 * V
        else:
            sigma2, df = float(self.info["sigma2"]), m - k
            W = sigma2 * S
            Vw = C @ W @ C.T + np.diag(np.asarray(sd, dtype=float) ** 2)
        WC = W @ C.T
        K = WC @ linalg.inv(Vw)
        cov = W - K @ WC.T
        if parameters and k:
            G = X - K @ (C @ X)
            cov = cov + G @ self.cov @ G.T
        return (cov + cov.T) / 2, sigma2, df

    def covariance(self, parameters: bool = False) -> pd.DataFrame:
        """The covariance of the disaggregated series' error, given the low-frequency data, by period: zero in the
        directions the data pin down (a quarter's values may each be uncertain while their annual sum is not), larger
        when extrapolating. ``parameters``: add the coefficients' (or Cholette-Dagum's bias's) estimation error.
        Rho is taken as known. Regression methods and Cholette-Dagum only (Denton has no model)."""
        cov, _, _ = self._error_covariance(parameters)
        idx = [str(p) for p in self.series.index]
        return pd.DataFrame(cov, index=idx, columns=idx)

    def _estimated_variance(self) -> bool:
        """Whether the residual variance is estimated from the low-frequency residuals with a degrees-of-freedom
        correction (exact constraints, Cholette-Dagum): then parameter uncertainty includes its own, a t distribution."""
        return self.info.get("soft") is None or self.spec.method == "cholette-dagum"

    def intervals(self, coverage: float = 0.9, parameters: bool = False) -> pd.DataFrame:
        """The series with ``lower`` and ``upper`` bounds (two-sided, ``coverage``) and the error's standard deviation,
        by period. Without ``parameters`` the estimates are taken as known (normal bounds). With them, the coefficients'
        (or the bias's) estimation error is added and, where the residual variance is estimated from the low-frequency
        residuals, its own: t bounds with their degrees of freedom. The frame's ``attrs`` say which. Rho is taken as
        known either way, so with few low-frequency values the bands are still somewhat too narrow."""
        from scipy import stats

        if not 0 < coverage < 1:
            raise SpecificationError(f"coverage is between 0 and 1, not {coverage!r}")
        cov, sigma2, df = self._error_covariance(parameters)
        sd = np.sqrt(np.clip(np.diag(cov), 0.0, None))
        t = parameters and self._estimated_variance()
        z = float(stats.t.ppf(0.5 + coverage / 2, df) if t else stats.norm.ppf(0.5 + coverage / 2))
        y = self.series.to_numpy()
        out = pd.DataFrame({"series": y, "lower": y - z * sd, "upper": y + z * sd, "sd": sd}, index=self.series.index)
        out.attrs.update(coverage=coverage, parameters=parameters, distribution=f"t({df})" if t else "normal", sigma2=sigma2,
                         df=df, rho_fixed=True)
        return out

    def draws(self, draws: int = 1000, parameters: bool = False, seed: int | None = 0) -> Any:
        """``draws`` simulated paths of the series given the low-frequency data, as a ``Paths``: each meets the
        low-frequency values exactly (unless they are soft). ``parameters``: the coefficients (or the bias) drawn too,
        and an estimated residual variance (each path scaled by an inverse chi-squared draw: multivariate t, matching
        ``intervals(parameters=True)``). Rho is held at its estimate. With ``engine='state-space'`` the paths come from
        Durbin and Koopman's (2002) simulation smoother (the coefficients drawn from their distribution first), which
        needs no high-frequency covariance matrix: the same distribution."""
        from ._capture import replace_seed
        from ._conditional import _factor, onto
        from ._random import generator
        from .paths import Paths

        if int(draws) < 1:
            raise SpecificationError(f"draws is a positive number, not {draws!r}")
        rng = generator(seed)
        y = self.series.to_numpy()
        if self.spec.engine == "state-space":
            deviations, sigma2, df = self._smoother_deviations(int(draws), parameters, rng)
        else:
            cov, sigma2, df = self._error_covariance(parameters)
            deviations = rng.standard_normal((int(draws), len(y))) @ _factor(cov).T
        soft = self.info.get("soft")
        hard = np.ones(len(self.low_values), bool) if soft is None else np.asarray(soft) == 0
        deviations = onto(deviations, self.C[hard])
        drawn: tuple[str, ...] = ()
        if parameters:
            if self.spec.method != "cholette-dagum":
                drawn = ("coefficients",)
            elif self.info.get("bias") != "none":
                drawn = ("bias",)
            if self._estimated_variance():
                deviations = deviations * np.sqrt(df / rng.chisquare(df, size=(int(draws), 1)))
                drawn = (*drawn, "residual variance")
        values = y + deviations
        notes = (f"Rho held at {self.rho:.4g}; residual variance {sigma2:.4g} ({df} degrees of freedom)",)
        name = str(self.series.name)
        return Paths(values, (name,), pd.PeriodIndex(self.series.index), y, seed, drawn, f"TemporalDisaggregation ({self.spec.method})",
                     self.C[hard], self.low_values[hard], notes, replace_seed(self.provenance, seed),
                     tuple(self.indicator_record()["indicators"]))

    def _smoother_deviations(self, draws: int, parameters: bool, rng: np.random.Generator) -> tuple[np.ndarray, float, int]:
        """The simulation smoother's draws less the series, scaled by the residual variance (unit in the system)."""
        from .statespace_tv import disaggregation_data, disaggregation_outputs, disaggregation_system

        X = np.asarray(self.info["indicators"], dtype=float)
        system = disaggregation_system(X, self.C, self.spec.method, self.rho)
        y = disaggregation_data(self.C, self.low_values)
        wrss, m = system.generalised_rss(y)
        df = max(m - X.shape[1], 1)
        sigma2 = wrss / df
        sims = system.simulation_smoother(y, draws, rng, disaggregation_outputs(X), draw_delta=parameters)[:, :, 0]
        return np.sqrt(sigma2) * (sims - self.series.to_numpy()), sigma2, df

    @property
    def check(self) -> float:
        """Largest gap between the low-frequency data and the disaggregated series aggregated (zero, unless soft)."""
        return float(np.max(np.abs(self.C @ self.series.to_numpy()[: self.C.shape[1]] - self.low_values)))

    @property
    def conversion(self) -> str | None:
        """How the low-frequency data aggregate the series (sum, average, first, last): as given, or resolved from
        the target's measure; None when an aggregation matrix was given instead."""
        return self.info.get("conversion", self.spec.conversion)

    @property
    def status(self) -> pd.Series:
        """Each high-frequency period's status: ``benchmarked`` (in a low-frequency period whose value it meets),
        ``extrapolated`` (after the last), ``backcast`` (before the first) or ``interpolated`` (between two, in a
        period with no low-frequency value)."""
        covered = np.asarray(self.info.get("covered", np.ones(len(self.series), bool)))
        out = np.where(covered, "benchmarked", "interpolated").astype(object)
        if covered.any():
            first, last = np.flatnonzero(covered)[[0, -1]]
            out[:first], out[last + 1 :] = "backcast", "extrapolated"
        return pd.Series(out, index=self.series.index, name="status")

    @property
    def preliminary(self) -> pd.Series:
        """The series before it is made to meet the low-frequency data: for the regression methods the indicators
        times their coefficients (the GLS fit), for Denton the indicator (or the constant), for Cholette-Dagum the
        bias-corrected indicator. ``adjustment`` is the rest."""
        values = self.info.get("preliminary")
        if values is None:
            raise NotSupportedError("this fit has no preliminary series (refit it with this version of pymetrix)")
        return pd.Series(np.asarray(values, float), index=self.series.index, name="preliminary")

    @property
    def adjustment(self) -> pd.Series:
        """The disaggregated series less the preliminary one: the distributed low-frequency residual for the
        regression methods, the benchmarking adjustment for Denton and Cholette-Dagum."""
        return (self.series - self.preliminary).rename("adjustment")

    def contributions(self) -> pd.DataFrame:
        """The series in parts that add up to it, a column each: for the regression methods each indicator term times
        its coefficient (``const`` included) and the ``adjustment`` (the distributed low-frequency residual); for
        Denton and Cholette-Dagum the ``preliminary`` series and the ``adjustment``."""
        X = self.info.get("indicators")
        if X is not None and len(self.names):
            parts = {name: np.asarray(X, float)[:, j] * self.params[j] for j, name in enumerate(self.names)}
        else:
            parts = {"preliminary": self.preliminary.to_numpy()}
        parts["adjustment"] = self.adjustment.to_numpy()
        return pd.DataFrame(parts, index=self.series.index)

    def diagnostics(self) -> Table:
        """Each low-frequency value against the preliminary series aggregated: their difference (what the method
        distributes), its share of the value, their ratio (for Denton, the benchmark-to-indicator ratio) and the gap
        left after (zero, unless soft constraints let the series miss); with the periods' status in the notes."""
        aggregated = self.C @ self.preliminary.to_numpy()
        difference = self.low_values - aggregated
        with np.errstate(divide="ignore", invalid="ignore"):
            share = np.where(self.low_values != 0, 100 * difference / self.low_values, np.nan)
            ratio = np.where(aggregated != 0, self.low_values / aggregated, np.nan)
        gaps = self.gaps.to_numpy()
        rows = [[v, a, d, s, r, g] for v, a, d, s, r, g in zip(self.low_values, aggregated, difference, share, ratio, gaps)]
        counts = self.status.value_counts()
        notes = ["Preliminary: " + ("the indicators times their coefficients" if len(self.names)
                                    else "the bias-corrected indicator" if self.spec.method == "cholette-dagum"
                                    else "the indicator (or the constant)"),
                 "High-frequency periods: " + ", ".join(f"{counts[k]} {k}" for k in ("backcast", "benchmarked", "interpolated",
                                                                                     "extrapolated") if k in counts)]
        if len(difference) > 1 and np.std(difference) > 0:
            r1 = float(np.corrcoef(difference[:-1], difference[1:])[0, 1])
            notes.append(f"First-order autocorrelation of the differences: {r1:.3f}")
        return Table(["value", "preliminary, aggregated", "difference", "difference (% of value)", "ratio", "gap after"], rows,
                     index=[str(i) for i in self.low_index], index_name="period",
                     title=f"Temporal disaggregation diagnostics: {self.spec.formula}", notes=notes)

    def indicator_record(self) -> dict[str, Any]:
        """What the series was built from, machine-readable (``to_dataset`` keeps it in the series' ``Variable.extra``
        as ``"disaggregation"``, where ``indicator_overlap`` and ``Equation.fit`` read it): the target and its
        benchmarks, the method, the indicator series, and each term's series, lags and whether it transforms them."""
        from .estimation.equation import Equation
        from .expr.nodes import Name

        eq = Equation(self.spec.formula)
        terms = []
        for t in eq.terms:
            refs = sorted(t.expr.refs(), key=lambda r: (r.id, -r.lag))
            terms.append({"term": t.label, "series": sorted({r.id for r in refs}), "lags": sorted({-r.lag for r in refs}),
                          "transformed": not isinstance(t.expr, Name)})
        target = eq.require_dependent()
        return {"target": target, "benchmarks": f"{target} ({len(self.low_values)} low-frequency values, "
                                                 f"{self.low_index[0]} to {self.low_index[-1]})",
                "method": self.spec.method, "formula": self.spec.formula,
                "indicators": sorted({s for t in terms for s in t["series"]}), "terms": terms,
                "conversion": self.conversion, "rho": None if not np.isfinite(self.rho) else float(self.rho)}

    def _derived_from(self) -> str:
        record = self.indicator_record()
        using = ", ".join(t["term"] for t in record["terms"]) or "no indicator"
        return f"temporal disaggregation of {record['target']} ({record['method']}) with {using}"

    def to_dataset(self, high: Dataset, name: str | None = None, *, flags: bool = True, metadata: bool = True) -> Dataset:
        """``high`` with the disaggregated series (as ``name``, by default the target's) over the fitted periods;
        the other periods keep the values ``high`` has. ``flags``: the periods written are flagged in
        ``Dataset.flags``: ``estimated``, or ``forecast`` after the last low-frequency value (``status`` says which).
        ``metadata``: the series' empty label, description, units, scale and measure are taken from the low-frequency
        series'. The series' ``derived_from`` says how it was made, and its ``extra["disaggregation"]`` lists the
        indicators, their lags and transformations (``indicator_record``), so that a regression on it can be checked
        for indicator overlap (``indicator_overlap``)."""
        from dataclasses import replace

        from .data import Dataset
        from .metadata import Status

        target = name or str(self.series.name)
        span = (self.series.index[0], self.series.index[-1])
        out = high.with_series(within=span, **{target: self.series})
        variables = dict(out.variables)
        source = self.info.get("target_variable")
        if metadata and source is not None:
            v = variables[target]
            variables[target] = replace(v, **{k: getattr(source, k) for k in ("label", "description", "units", "scale", "measure")
                                             if not getattr(v, k) and getattr(source, k)})
        v = variables[target]
        variables[target] = replace(v, derived_from=self._derived_from(), extra={**dict(v.extra or {}), "disaggregation": self.indicator_record()})
        frame_flags = out.flags
        if flags:
            frame_flags = out.flags.copy() if out.flags is not None else pd.DataFrame(index=out.frame.index)
            if target not in frame_flags.columns:
                frame_flags[target] = pd.Series(None, index=out.frame.index, dtype=object)
            marks = self.status.map(lambda s: Status.FORECAST.value if s == "extrapolated" else Status.ESTIMATED.value)
            where = out.frame.index.get_indexer(self.series.index)
            frame_flags.loc[out.frame.index[where[where >= 0]], target] = marks.to_numpy()[where >= 0]
        return Dataset(out.frame, out.axes, variables, frame_flags, out.meta)

    @property
    def gaps(self) -> pd.Series:
        """The low-frequency data minus the disaggregated series aggregated, by period (zero, unless soft)."""
        return pd.Series(self.low_values - self.C @ self.series.to_numpy()[: self.C.shape[1]], index=self.low_index, name="gap")

    def summary(self) -> Table:
        from scipy import stats as sps

        se = np.sqrt(np.diag(self.cov)) if self.cov.size else np.zeros(0)
        rows = [[b, s, b / s, 2 * sps.t.sf(abs(b / s), max(len(self.low_values) - len(self.params), 1))]
                for b, s in zip(self.params, se)]
        s = self.spec
        if "aggregation" in self.info:
            conversion = self.info["aggregation"]
        else:
            reason = self.info.get("conversion_reason")
            conversion = f"conversion: {self.conversion}" + (f" ({reason})" if reason else "")
        notes = [f"Method: {s.method}; {conversion}; {len(self.low_values)} low-frequency periods "
                 f"({self.low_index[0]} to {self.low_index[-1]}), {len(self.series)} high-frequency ({self.series.index[0]} to {self.series.index[-1]})"]
        if "differences" in self.info:
            notes.append(f"Denton in {self.info['differences']}")
        if "engine" in self.info:
            notes.append(f"Engine: {self.info['engine']}")
        if s.method == "cholette-dagum":
            form = {1.0: "proportional", 0.0: "additive"}.get(s.lambda_, f"error sd proportional to |indicator|^{s.lambda_:g}")
            kind, b = self.info["bias"], self.info["bias_value"]
            bias = {"multiplicative": f"multiplicative bias {b:.6g} (benchmarks / indicator)",
                    "additive": f"additive bias {b:.6g} per period", "none": "no bias correction"}[kind]
            notes.append(f"Cholette-Dagum, {form} (lambda {s.lambda_:g}), AR(1) error; {bias}")
        if "penalty" in self.info:
            p = self.info["penalty"]
            what = {"lasso": "lasso", "ridge": "ridge", "elastic-net": f"elastic net (l1_ratio {p['l1_ratio']:g})"}[p["kind"]]
            if s.method in SPARSE:
                what = ("sparse Chow-Lin (Mosley, Eckley and Gibberd 2022): lasso path refitted by least squares"
                        + (", adaptive" if s.method.endswith("adaptive") else ""))
            how = "given" if p["tuning"] == "given" else {"bic": "by BIC", "aic": "by AIC", "rolling": "by rolling one-step validation of the "
                                                         "low-frequency values"}[p["tuning"]]
            notes.append(f"Penalised GLS: {what} on the whitened regression, alpha {p['alpha']:.4g} ({how}); {p['nonzero']} of "
                         f"{p['penalised_terms']} penalised terms kept, {p['df']:.2f} degrees of freedom")
            notes.append("No standard errors after selection and shrinkage; judge the method by pseudo_disaggregation, not its annual fit")
        if np.isfinite(self.rho):
            notes.append(f"rho = {self.rho:.4f}" + (f" ({self.info['rho_criterion']})" if "rho_criterion" in self.info else ""))
        if "rho_note" in self.info:
            notes.append(f"Note: {self.info['rho_note']}")
        if "small_sample" in self.info:
            notes.append(f"Note: {self.info['small_sample']}")
        if "soft" in self.info:
            sd = self.info["soft"]
            z = np.abs(self.gaps.to_numpy()[sd > 0] / sd[sd > 0])
            notes.append(f"Soft constraints ({int((sd > 0).sum())} of {len(sd)}): the series misses the low-frequency data by at most "
                         f"{self.check:.3g}, {z.max():.2f} standard deviations")
        else:
            notes.append(f"The series meets the low-frequency data to within {self.check:.2e}")
        return Table(["coef", "std err", "t", "p>|t|"], rows, index=self.names, title=f"Temporal disaggregation: {s.formula}", notes=notes)

    def plot(self) -> Any:
        """The disaggregated series, with the low-frequency data spread evenly over each period for comparison."""
        from .figures import Figure, Line, Panel

        layers = [Line(self.series, "disaggregated")]
        if self.conversion in ("sum", "average") and "aggregation" not in self.info:
            per_period = self.C.astype(bool).sum(axis=1)
            level = self.low_values / per_period if self.conversion == "sum" else self.low_values
            even = pd.Series(np.nan, index=self.series.index)
            for i, row in enumerate(self.C.astype(bool)):
                even.iloc[np.flatnonzero(row)] = level[i]
            layers.append(Line(even.dropna(), "low-frequency, spread evenly", style="--"))
        return Figure((Panel(tuple(layers), title=str(self.series.name or "")),))

    plot_kinds: ClassVar[Mapping[str, str]] = {"series": "plot"}  # the charts plot_data gives the numbers of

    def plot_data(self, kind: str | None = None, **options: Any) -> Any:
        """The chart's numbers as drawn, unrounded (``pymetrix.plot_data``): the disaggregated series and the
        low-frequency values spread evenly over their periods."""
        from .chart_data import plot_data

        return plot_data(self, kind, **options)

    def _plot_meta(self, kind: str, **_: Any) -> dict[str, Any]:
        spread = ("each low-frequency value divided by its number of periods" if self.conversion == "sum" else
                  "each low-frequency value repeated in its periods")
        return {"roles": {"disaggregated": "disaggregated", "low-frequency, spread evenly": "low-frequency"},
                "transformations": {"low-frequency, spread evenly": spread}}

    def __repr__(self) -> str:
        return f"<FittedDisaggregation {self.spec.formula}, {self.spec.method}: {len(self.series)} periods>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()
