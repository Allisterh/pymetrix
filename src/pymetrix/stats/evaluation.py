"""Evaluating and comparing forecasts: efficiency, encompassing, predictive ability, nested models, interval coverage,
and comparisons of many forecasts.

    mincer_zarnowitz(actual, forecast, horizon=4)       # efficiency: actual = a + b forecast, a = 0 and b = 1
    encompassing(actual, f1, f2, horizon=4)              # does f2 add anything to f1? (Harvey, Leybourne, Newbold)
    giacomini_white(loss1, loss2, horizon=1)             # conditional predictive ability
    clark_west(actual, small, large, horizon=1)          # nested models: does the larger one forecast better?
    christoffersen(hits, coverage=0.9)                   # interval forecasts: right coverage, hits independent
    kupiec(hits, level=0.05)                             # a quantile's hit rate (value at risk, growth at risk)
    dynamic_quantile(hits, quantile, level=0.05)         # hits unpredictable from their past and the quantile (Engle-Manganelli)
    spa(benchmark_losses, {"a": la, "b": lb})            # does any model beat the benchmark? (Hansen; White's Reality Check)
    model_confidence_set({"a": la, "b": lb, "c": lc})    # the set of best models (Hansen, Lunde, Nason)
    stepm(benchmark_losses, {"a": la, "b": lb})          # which models beat the benchmark? (Romano-Wolf)
    linlin_loss(errors, tau=0.7); linex_loss(errors, a=1.0)   # asymmetric losses
    binary_scores(probabilities, outcomes)               # Brier, log score, ROC area, Kuipers
    murphy_decomposition(probabilities, outcomes)        # Brier = reliability - resolution + uncertainty
    pesaran_timmermann(actual, forecast)                 # directional accuracy

How well an indicator or a model's probability signals an event (a crisis, a recession) - classification tables,
thresholds, usefulness, AUROC inference and event windows - is in ``pymetrix.stats.signals``.

Series are aligned on their index (missing values dropped); arrays must have the same length. ``horizon`` is the
forecast horizon h: h-step errors are correlated up to lag h - 1 even for an optimal forecast, so standard
errors allow for that (Newey-West, h - 1 lags, unless stated). These are the tests of Elliott and Timmermann
(2016), chapters 2, 12 and 15 to 18; ``Backtest`` gives them for backtests (``efficiency``, ``encompasses``, ``compare``,
``interval_test``), and ``spa`` and ``model_confidence_set`` take backtests too. The last two use the arch
package's bootstrap implementations (stationary bootstrap).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from pymetrix._lazy import stats as sps

from .._api import api, renamed_arguments
from ..errors import SpecificationError
from .base import TestResult
from .._maturity import maturity
from .._positional import positional

__all__ = ["binary_log_score", "binary_scores", "brier_score", "christoffersen", "clark_west", "dynamic_quantile", "encompassing", "giacomini_white",
           "kuipers_score", "kupiec",
           "linex_loss", "linlin_loss", "mincer_zarnowitz", "model_confidence_set", "murphy_decomposition", "pesaran_timmermann", "roc_auc",
           "roc_curve", "spa", "stepm"]


def _aligned(*series: Any) -> list[np.ndarray]:
    """Arrays of the same length: pandas objects aligned on their index, then rows with any missing value dropped."""
    return _dated(*series)[0]


def _dated(*series: Any) -> tuple[list[np.ndarray], np.ndarray | None]:
    """``_aligned``'s arrays, with each row's calendar period counted from the first (``calendar_positions``) when the
    series are indexed by periods: the HAC lags of the tests then count calendar periods, as everywhere in pymetrix, so
    the forecasts either side of a missing target are not taken as adjacent. Dated rows come in calendar order; arrays
    and other indexes give None (rows are then taken as consecutive)."""
    from .._calendar import calendar_positions

    if all(isinstance(s, pd.Series) for s in series):
        frame = pd.concat(list(series), axis=1, join="inner").dropna()
        positions = calendar_positions(frame.index)
        if positions is not None:
            order = np.argsort(positions, kind="stable")
            frame, positions = frame.iloc[order], positions[order]
        return [frame.iloc[:, i].to_numpy(float) for i in range(len(series))], positions
    arrays = [np.asarray(s, float).ravel() for s in series]
    if len({len(a) for a in arrays}) != 1:
        raise SpecificationError("give series of the same length")
    keep = np.all(np.isfinite(np.column_stack(arrays)), axis=1)
    return [a[keep] for a in arrays], None


def check_horizon(horizon: Any, n: int | None = None, what: str = "the test") -> int:
    """The forecast horizon h as a whole number of periods, 1 or more and (given the forecasts ``n``) fewer than them:
    h-step errors are correlated to lag h - 1, which n forecasts cannot estimate when h >= n (and the Harvey,
    Leybourne and Newbold correction is undefined)."""
    if isinstance(horizon, (bool, np.bool_)) or not isinstance(horizon, (int, float, np.integer, np.floating)):
        raise SpecificationError(f"the horizon must be a whole number of periods, 1 or more; not {horizon!r}")
    try:
        h = int(horizon)
        whole = float(horizon) == h
    except (TypeError, ValueError, OverflowError):
        whole = False
    if not whole:
        raise SpecificationError(f"the horizon must be a whole number of periods, 1 or more; not {horizon!r}")
    if h < 1:
        raise SpecificationError(f"the horizon must be 1 or more: got horizon {h}" + (f", with {n} forecasts" if n is not None else ""))
    if n is not None and h >= n:
        raise SpecificationError(f"horizon {h} needs more forecasts than that: {what} has {n} forecast{'s' if n != 1 else ''} "
                                 f"(it needs 1 <= horizon < forecasts, so at least {h + 1})")
    return h


def newey_west(u: np.ndarray, lags: int, positions: np.ndarray | None = None) -> np.ndarray:
    """Newey-West (Bartlett) long-run covariance of the rows of ``u`` (n x k, or a vector), with ``lags`` lags.
    ``u`` is used as given: centre it first when estimating the variance of a mean. ``positions`` (each row's calendar
    period) pair rows by calendar distance, so a gap is not taken as adjacency (``bartlett_meat``); without them,
    rows are consecutive."""
    from ..estimation.covariance import bartlett_meat

    u = np.asarray(u, float)
    u = u[:, None] if u.ndim == 1 else u
    return bartlett_meat(u.copy(), int(lags), positions) / len(u)


def _truncated_lrv(u: np.ndarray, h: int, positions: np.ndarray | None) -> float:
    """sum_{|k| < h} gamma_k (equal weights, Diebold and Mariano), gamma_k over the pairs of rows k calendar periods apart
    (``positions``, in calendar order; rows k apart without them), each divided by the n rows."""
    n = len(u)
    lrv = float(u @ u)
    if positions is None:
        lrv += 2 * sum(float(u[k:] @ u[:-k]) for k in range(1, h))
    else:
        pos = np.asarray(positions)
        for k in range(1, h):
            at = np.searchsorted(pos, pos + k)
            hit = at < n
            hit[hit] = pos[at[hit]] == pos[hit] + k
            lrv += 2 * float(u[at[hit]] @ u[hit])
    return lrv / n


IDENTICAL_LOSSES = "the forecasts' losses are identical: there is nothing to test, so the statistic is undefined (NaN) and the p-value 1"


def constant_differential_note(mean: float) -> str:
    """The note of a loss differential that is the same non-zero value at every target."""
    return (f"the loss differential is {mean:.6g} at every target, so its estimated variance is zero: the statistic is "
            f"{'+' if mean > 0 else '-'}infinite (the sign of the mean difference) and the p-value 0, as one forecast's loss "
            "is lower by the same amount every time. No reference distribution applies to so degenerate a sample: read the "
            "mean difference")


def _degenerate(d: np.ndarray) -> str | None:
    """"identical" when the loss differential is zero throughout, "constant" when it is the same non-zero value at every
    target (up to rounding), else None."""
    if not len(d) or np.all(d == 0):
        return "identical"
    scale = float(np.max(np.abs(d)))
    return "constant" if float(np.max(np.abs(d - d.mean()))) <= 1e-12 * scale else None


def differential_notes(d: np.ndarray) -> dict[str, str]:
    """The note a degenerate loss differential's result carries (empty otherwise)."""
    kind = _degenerate(np.asarray(d, float))
    if kind == "identical":
        return {"note": IDENTICAL_LOSSES}
    if kind == "constant":
        return {"note": constant_differential_note(float(np.mean(d)))}
    return {}


def mean_differential_test(d: np.ndarray, horizon: int = 1, small_sample: bool = True, positions: np.ndarray | None = None
                           ) -> tuple[float, float | None, float]:
    """The Diebold-Mariano statistic for E[d] = 0, with its degrees of freedom (None: normal) and two-sided p-value.

    The variance of the mean allows for MA(h - 1) correlation (equal weights to lag h - 1, as Diebold and Mariano);
    ``small_sample`` applies the Harvey, Leybourne and Newbold (1997) correction and Student-t p-values. ``positions``
    (each forecast's target period counted from the first, in calendar order): the autocovariances use only the pairs
    of targets 1 to h - 1 calendar periods apart, so forecasts either side of a missing target are not taken as
    adjacent; n, in the mean and in the correction, is the number of forecasts there are. The horizon must be a whole
    number from 1 to n - 1.

    A differential that is zero throughout gives the statistic NaN and p-value 1 (``IDENTICAL_LOSSES``); one that is
    the same non-zero value at every target has zero estimated variance and gives +-infinity (the sign of its mean)
    with p-value 0 (``constant_differential_note``)."""
    d = np.asarray(d, float)
    n = len(d)
    h = check_horizon(horizon, n, "the comparison")
    df = n - 1 if small_sample else None
    kind = _degenerate(d)
    if kind == "identical":
        return float("nan"), df, 1.0
    if kind == "constant":
        return float(np.sign(d.mean()) * np.inf), df, 0.0
    u = d - d.mean()
    lrv = _truncated_lrv(u, h, positions)
    if lrv <= 0:
        lrv = u @ u / n  # the truncated estimate can be negative in small samples
    stat = float(d.mean() / np.sqrt(lrv / n))
    if small_sample:
        stat *= float(np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n))
        return stat, n - 1, float(2 * sps.t.sf(abs(stat), n - 1))
    return stat, None, float(2 * sps.norm.sf(abs(stat)))


def calendar_note(positions: np.ndarray | None) -> dict[str, str]:
    """A test's note that its lags count calendar periods across a gap in the targets (empty without a gap)."""
    from .._calendar import has_calendar_gap

    return {"lags": "in calendar periods: forecasts either side of a missing target are not paired"} if has_calendar_gap(positions) else {}


def mincer_zarnowitz(actual: Any, forecast: Any, horizon: int = 1) -> TestResult:
    """Mincer-Zarnowitz efficiency test: regress the outcome on a constant and the forecast, and test a = 0, b = 1
    (Wald, chi-squared with 2 degrees of freedom; Newey-West standard errors with h - 1 lags, in calendar periods
    for series indexed by periods).

    An efficient forecast under squared loss is unbiased (a = 0) and moves one for one with the outcome (b = 1):
    b < 1 means the forecasts vary too much."""
    (y, f), positions = _dated(actual, forecast)
    n = len(y)
    if n < 5:
        raise SpecificationError("the Mincer-Zarnowitz test needs at least five forecasts")
    h = check_horizon(horizon, n, "the Mincer-Zarnowitz test")
    X = np.column_stack([np.ones(n), f])
    xtx = X.T @ X / n
    b = np.linalg.solve(xtx, X.T @ y / n)
    e = y - X @ b
    bread = np.linalg.inv(xtx)
    V = bread @ newey_west(X * e[:, None], h - 1, positions) @ bread / n
    diff = b - np.array([0.0, 1.0])
    stat = float(diff @ np.linalg.solve(V, diff))
    se = np.sqrt(np.diag(V))
    return TestResult("Mincer-Zarnowitz", "the forecasts are efficient (intercept 0, slope 1)", stat, 2, float(sps.chi2.sf(stat, 2)), "chi2",
                      details={"intercept": float(b[0]), "intercept se": float(se[0]), "slope": float(b[1]), "slope se": float(se[1]),
                               "observations": n, "horizon": h, **calendar_note(positions)})


def encompassing(actual: Any, forecast1: Any, forecast2: Any, horizon: int = 1, small_sample: bool = True) -> TestResult:
    """Forecast encompassing (Harvey, Leybourne and Newbold 1998): does forecast 1 encompass forecast 2, so that
    combining them would not improve on forecast 1?

    The statistic is the Diebold-Mariano test of E[(e1 - e2) e1] = 0, one-sided: a large positive value means
    forecast 2 holds information forecast 1 lacks. Lags count calendar periods for series indexed by periods."""
    (y, f1, f2), positions = _dated(actual, forecast1, forecast2)
    if len(y) < 5:
        raise SpecificationError("the encompassing test needs at least five forecasts")
    e1, e2 = y - f1, y - f2
    moment = (e1 - e2) * e1
    stat, df, p2 = mean_differential_test(moment, horizon, small_sample, positions)
    p = p2 if np.isnan(stat) else float(sps.t.sf(stat, df) if df is not None else sps.norm.sf(stat))
    return TestResult("Encompassing (HLN)", "forecast 1 encompasses forecast 2", stat, df, p, "t" if df is not None else "normal",
                      details={"observations": len(y), "horizon": int(horizon), "one-sided": "yes",
                               "combination weight on forecast 2": float(np.sum(moment) / np.sum((e1 - e2) ** 2)) if np.any(e1 != e2) else 0.0,
                               **calendar_note(positions), **differential_notes(moment)})


def giacomini_white(loss1: Any, loss2: Any, horizon: int = 1, conditional: bool = True) -> TestResult:
    """Giacomini-White (2006) test of equal conditional predictive ability, from the losses of two forecasts.

    With ``conditional`` the instruments are a constant and the loss differential when the forecast was made
    (h periods before), so the test asks whether past relative performance predicts future relative performance;
    otherwise only the constant (an unconditional test, like Diebold-Mariano). The statistic is
    n Zbar' Omega^-1 Zbar, chi-squared with as many degrees of freedom as instruments; Omega is the outer product
    of Z for one-step forecasts and Newey-West with h - 1 lags beyond. For losses indexed by periods, "h periods
    before" and the lags count calendar periods: a target whose differential h periods earlier is missing has no
    instrument and is left out. The sign says which forecast loses less: see ``details``."""
    (l1, l2), positions = _dated(loss1, loss2)
    d = l1 - l2
    h = check_horizon(horizon, len(d), "the Giacomini-White test")
    kept = positions
    if conditional:
        if len(d) <= h + 4:
            raise SpecificationError("the Giacomini-White test needs more forecasts than the horizon plus four")
        if positions is None:
            Z = np.column_stack([np.ones(len(d) - h), d[:-h]])
            target = d[h:]
        else:  # the differential h calendar periods before each target
            at = np.searchsorted(positions, positions - h)
            hit = at < len(positions)
            hit[hit] = positions[at[hit]] == positions[hit] - h
            Z = np.column_stack([np.ones(int(hit.sum())), d[at[hit]]])
            target, kept = d[hit], positions[hit]
            if len(target) < 5:
                raise SpecificationError(f"the Giacomini-White test needs at least five targets whose loss differential {h} "
                                         f"period{'s' if h > 1 else ''} before is known; these losses have {len(target)}")
    else:
        Z, target = np.ones((len(d), 1)), d
    zd = Z * target[:, None]
    n, q = zd.shape
    zbar = zd.mean(axis=0)
    notes = differential_notes(d)
    kind = _degenerate(d)
    if kind == "identical":
        stat, p = float("nan"), 1.0
    elif kind == "constant":
        stat, p = float("inf"), 0.0  # Omega is singular (Z d is collinear): the same degenerate answer as Diebold-Mariano
    else:
        omega = zd.T @ zd / n if h == 1 else newey_west(zd, h - 1, kept)
        stat = float(n * zbar @ np.linalg.solve(omega, zbar))
        p = float(sps.chi2.sf(stat, q))
    return TestResult("Giacomini-White" + (" (conditional)" if conditional else " (unconditional)"),
                      "the two forecasts have equal predictive ability" + (" given the information when they were made" if conditional else ""),
                      stat, q, p, "chi2",
                      details={"mean loss differential (1 - 2)": float(d.mean()), "better forecast": "1" if d.mean() < 0 else "2" if d.mean() > 0 else "neither",
                               "observations": n, "horizon": h, **calendar_note(positions), **notes})


def clark_west(actual: Any, small: Any, large: Any, horizon: int = 1) -> TestResult:
    """Clark-West (2007) test for nested models: does the larger model forecast better than the smaller one it nests?

    The MSPE difference is adjusted for the noise the larger model's extra parameters add under the null:
    f = e_small^2 - (e_large^2 - (small - large)^2); t = mean(f) / se (Newey-West, h - 1 lags, in calendar periods for
    series indexed by periods), one-sided against the larger model forecasting better, with normal p-values.
    Diebold-Mariano is undersized for nested models. An adjusted difference that is the same non-zero value at every
    target has no variance: the statistic is then +-infinity; zero throughout gives NaN and p-value 1. A note says so."""
    (y, fs, fl), positions = _dated(actual, small, large)
    n = len(y)
    if n < 5:
        raise SpecificationError("the Clark-West test needs at least five forecasts")
    h = check_horizon(horizon, n, "the Clark-West test")
    adj = (y - fs) ** 2 - ((y - fl) ** 2 - (fs - fl) ** 2)
    kind = _degenerate(adj)
    if kind == "identical":
        stat = float("nan")
    elif kind == "constant":
        stat = float(np.sign(adj.mean()) * np.inf)
    else:
        var = float(newey_west(adj - adj.mean(), h - 1, positions)[0, 0])
        stat = float(adj.mean() / np.sqrt(var / n)) if var > 0 else float(np.sign(adj.mean()) * np.inf)
    p = 1.0 if np.isnan(stat) else float(sps.norm.sf(stat))
    return TestResult("Clark-West", "the larger model forecasts no better than the smaller model it nests", stat, None, p, "normal",
                      details={"MSPE small": float(np.mean((y - fs) ** 2)), "MSPE large": float(np.mean((y - fl) ** 2)),
                               "adjusted difference": float(adj.mean()), "observations": n, "horizon": h, "one-sided": "yes",
                               **calendar_note(positions), **differential_notes(adj)})


def _xlogy(x: float, y: float) -> float:
    return 0.0 if x == 0 else x * np.log(y)


def christoffersen(hits: Any, coverage: float = 0.9) -> TestResult:
    """Christoffersen (1998) test of interval forecasts, from the hits (1 when the outcome fell outside the interval).

    Conditional coverage (chi-squared, 2 degrees of freedom) is the sum of unconditional coverage (Kupiec: the
    share of misses is 1 - coverage) and independence (a miss today does not make a miss tomorrow more likely,
    a first-order Markov chain); both parts are in ``details``. Independence is for one-step forecasts."""
    from .._api import check_coverage

    check_coverage(coverage)
    (h,) = _aligned(hits)
    h = h.astype(int)
    if not set(np.unique(h)) <= {0, 1}:
        raise SpecificationError("hits must be 0 (inside the interval) or 1 (outside)")
    n = len(h)
    if n < 6:
        raise SpecificationError("the Christoffersen test needs at least six forecasts")
    p, n1 = 1 - coverage, int(h.sum())
    n0, pi = n - n1, n1 / n
    lr_uc = -2 * (_xlogy(n0, 1 - p) + _xlogy(n1, p) - _xlogy(n0, 1 - pi) - _xlogy(n1, pi))
    prev, cur = h[:-1], h[1:]
    n00, n01 = int(np.sum((prev == 0) & (cur == 0))), int(np.sum((prev == 0) & (cur == 1)))
    n10, n11 = int(np.sum((prev == 1) & (cur == 0))), int(np.sum((prev == 1) & (cur == 1)))
    pi01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    pi2 = (n01 + n11) / (n - 1)
    lr_ind = -2 * (_xlogy(n00 + n10, 1 - pi2) + _xlogy(n01 + n11, pi2)
                   - _xlogy(n00, 1 - pi01) - _xlogy(n01, pi01) - _xlogy(n10, 1 - pi11) - _xlogy(n11, pi11))
    lr_uc, lr_ind = max(float(lr_uc), 0.0), max(float(lr_ind), 0.0)
    stat = lr_uc + lr_ind
    return TestResult("Christoffersen", f"the {coverage:.0%} intervals have the right coverage and their misses are independent", stat, 2,
                      float(sps.chi2.sf(stat, 2)), "chi2",
                      details={"misses": n1, "observations": n, "miss rate": pi, "expected miss rate": p,
                               "coverage (Kupiec) statistic": lr_uc, "coverage p-value": float(sps.chi2.sf(lr_uc, 1)),
                               "independence statistic": lr_ind, "independence p-value": float(sps.chi2.sf(lr_ind, 1))})


def _hits(hits: Any, level: float, what: str, at_least: int) -> np.ndarray:
    if not 0 < float(level) < 1:
        raise SpecificationError(f"level is the quantile's probability, between 0 and 1; got {level}")
    (h,) = _aligned(hits)
    if not set(np.unique(h)) <= {0, 1}:
        raise SpecificationError("hits must be 0 (the outcome at or above the quantile) or 1 (below it)")
    if len(h) < at_least:
        raise SpecificationError(f"{what} needs at least {at_least} forecasts")
    return h.astype(float)


def kupiec(hits: Any, level: float = 0.05) -> TestResult:
    """Kupiec's (1995) proportion-of-failures test: is the share of hits (1 when the outcome fell below the forecast
    ``level`` quantile: a value-at-risk violation, growth below growth at risk) equal to ``level``? A likelihood ratio,
    chi-squared with 1 degree of freedom. For an upper quantile, give hits above it and its tail probability."""
    h = _hits(hits, level, "Kupiec's test", 2)
    n, x = len(h), int(h.sum())
    lr = max(-2 * (_xlogy(n - x, 1 - level) + _xlogy(x, level) - _xlogy(n - x, 1 - x / n) - _xlogy(x, x / n)), 0.0) + 0.0  # never -0.0
    return TestResult("Kupiec", f"the share of hits is {level:g}", float(lr), 1, float(sps.chi2.sf(lr, 1)), "chi2",
                      details={"hits": x, "observations": n, "hit rate": x / n, "expected hit rate": float(level)})


def dynamic_quantile(hits: Any, quantile: Any, level: float = 0.05, lags: int = 4) -> TestResult:
    """Engle and Manganelli's (2004) dynamic quantile test: the demeaned hits, hit_t - ``level``, regressed on a constant,
    ``lags`` of themselves and the forecast ``quantile``, have every coefficient zero when the quantile forecasts are
    right (the hits are unpredictable). DQ = b'X'X b / (level (1 - level)), chi-squared with as many degrees of freedom
    as regressors. Hits and quantiles are aligned on their index (or positions). The lagged hits are the rows before:
    with series indexed by periods, a missing period between them is warned about, since the lags then join periods
    that are not adjacent (the test has no calendar version: fill or drop the gap first)."""
    (h, q), positions = _dated(hits, quantile)
    gaps = int(np.sum(np.diff(positions) > 1)) if positions is not None else 0
    if gaps:
        import warnings

        warnings.warn(f"the dynamic quantile test: the hits have {gaps} gap{'s' if gaps > 1 else ''} in their periods, and its lags "
                      "take the rows either side of a gap as adjacent", UserWarning, stacklevel=2)
    h = _hits(h, level, "the dynamic quantile test", lags + 6)
    lags = int(lags)
    if lags < 0:
        raise SpecificationError("lags is 0 or more")
    hit = h - level
    rows = np.arange(lags, len(hit))
    X = np.column_stack([np.ones(len(rows))] + [hit[rows - j] for j in range(1, lags + 1)] + [np.asarray(q, float)[rows]])
    y = hit[rows]
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    dq = float(b @ X.T @ X @ b / (level * (1 - level)))
    k = X.shape[1]
    return TestResult("Dynamic quantile", "the hits are independent of their past and of the quantile (the quantile is correct)",
                      dq, k, float(sps.chi2.sf(dq, k)), "chi2", details={"lags": lags, "observations": len(rows), "hits": int(h.sum()),
                                                                        **({"calendar gaps": gaps} if gaps else {})})


def _loss_frame(losses: Mapping[str, Any]) -> pd.DataFrame:
    names = list(losses)
    columns = _aligned(*[losses[k] for k in names])
    return pd.DataFrame(dict(zip(names, columns)))


def _bootstrap_provenance(test: str, losses: pd.DataFrame, settings: Mapping[str, Any], seed: int, record: Any) -> Any:
    """Where a bootstrap comparison of losses comes from: the loss series, the test's settings and seed, and what arch
    was given and said."""
    from .._capture import fingerprint
    from .._version import __version__
    from ..adapters.base import with_backend
    from ..metadata import Provenance

    index = losses.index
    sample = (str(index[0]), str(index[-1])) if len(index) and not isinstance(index, pd.RangeIndex) else None
    prov = Provenance(data_vintages={}, spec={"losses": [str(c) for c in losses.columns]}, method={"test": test, "settings": dict(settings)},
                      sample=sample, nobs=len(losses), dropped=0, seed=seed, package_version=__version__,
                      data_fingerprint=fingerprint(losses))
    return with_backend(prov, record)


def _computed_by(record: Any) -> str:
    return f"Computed by {record.label} ({record.wraps})."


def _block(n: int, block: int | None, horizon: int) -> int:
    return int(block) if block else max(int(horizon), int(round(n ** (1 / 3))))


@maturity("beta")
@renamed_arguments(reps="draws")
@positional()
def spa(benchmark: Any, models: Mapping[str, Any], horizon: int = 1, draws: int = 1000, block: int | None = None, seed: int = 0) -> TestResult:
    """Hansen's (2005) test for superior predictive ability: does any of ``models`` have lower expected loss than
    the ``benchmark``? From the losses (one series per model), with the stationary bootstrap (arch's ``SPA``).

    ``details`` give the consistent p-value (the test), the lower and upper bounds (the upper is White's 2000
    Reality Check), and the model with the lowest average loss. ``block`` is the mean block length (default the
    larger of the horizon and n^(1/3))."""
    from ..adapters import require

    SPA = require("arch.bootstrap").SPA
    if not models:
        raise SpecificationError("give at least one model to compare with the benchmark")
    frame = _loss_frame({"__benchmark__": benchmark, **dict(models)})
    bench, rest = frame.pop("__benchmark__"), frame
    n = len(rest)
    size = _block(n, block, horizon)
    from ..adapters import arch as arch_adapter

    with arch_adapter.ADAPTER.run(arch_adapter.SPA) as run:
        test = run.call("model", SPA, bench.to_numpy(), rest.to_numpy(), block_size=size, reps=draws, seed=seed)
        run.call("fit", test.compute)
        pv = test.pvalues
    prov = _bootstrap_provenance("spa", frame.assign(benchmark=bench), {"horizon": horizon, "reps": draws, "block": size}, seed, run.record)
    d = bench.to_numpy()[:, None] - rest.to_numpy()  # positive: the model loses less than the benchmark
    sd = np.sqrt(np.array([newey_west(d[:, k] - d[:, k].mean(), size - 1)[0, 0] for k in range(d.shape[1])]) / n)
    tstats = np.where(sd > 0, d.mean(axis=0) / np.where(sd > 0, sd, 1), 0.0)
    best = rest.columns[int(np.argmin(rest.mean().to_numpy()))]
    return TestResult("Superior predictive ability (Hansen)", "no model is better than the benchmark", float(max(tstats.max(), 0.0)), None,
                      float(pv["consistent"]), "bootstrap",
                      details={"p-value, lower": float(pv["lower"]), "p-value, upper (Reality Check)": float(pv["upper"]),
                               "models": len(rest.columns), "lowest average loss": str(best), "observations": n,
                               "block length": size, "replications": draws}, provenance=prov)


@maturity("beta")
@renamed_arguments(reps="draws")
@positional()
def model_confidence_set(losses: Mapping[str, Any], alpha: float = 0.1, horizon: int = 1, draws: int = 1000, block: int | None = None,
                         seed: int = 0) -> Any:
    """The model confidence set of Hansen, Lunde and Nason (2011): the models that contain the best one with
    probability 1 - ``alpha``, from their losses (one series per model), with the stationary bootstrap (arch's
    ``MCS``, range statistic). A table: each model's average loss, its MCS p-value, and whether it is in the set."""
    from ..adapters import require
    from ..output import Table

    MCS = require("arch.bootstrap").MCS
    frame = _loss_frame(dict(losses))
    if frame.shape[1] < 2:
        raise SpecificationError("give at least two models")
    n = len(frame)
    size = _block(n, block, horizon)
    from ..adapters import arch as arch_adapter

    with arch_adapter.ADAPTER.run(arch_adapter.MCS) as run:
        mcs = run.call("model", MCS, frame, size=alpha, reps=draws, block_size=size, method="R", seed=seed)
        run.call("fit", mcs.compute)
        pv = mcs.pvalues.iloc[:, 0]
        included = set(mcs.included)
    order = frame.mean().sort_values().index
    rows = [[float(frame[m].mean()), float(pv[m]), "yes" if m in included else "no"] for m in order]
    return Table(["average loss", "MCS p-value", f"in the {1 - alpha:.0%} set"], rows, index=[str(m) for m in order],
                 title="Model confidence set (Hansen, Lunde and Nason)",
                 notes=(f"{len(included)} of {frame.shape[1]} models in the set; {n} forecasts, stationary bootstrap with mean block "
                        f"length {size} and {draws} replications.", _computed_by(run.record)))


@renamed_arguments(reps="draws")
def stepm(benchmark: Any, models: Mapping[str, Any], alpha: float = 0.05, horizon: int = 1, draws: int = 1000, block: int | None = None,
          seed: int = 0) -> Any:
    """Romano and Wolf's (2005) stepwise multiple test (StepM): which of ``models`` have lower expected loss than the
    ``benchmark``, controlling the familywise error rate at ``alpha``? From the losses, with the stationary bootstrap
    (arch's ``StepM``). A table: each model's average loss less the benchmark's, and whether it is superior."""
    from ..adapters import require
    from ..output import Table

    StepM = require("arch.bootstrap").StepM
    if not models:
        raise SpecificationError("give at least one model to compare with the benchmark")
    frame = _loss_frame({"__benchmark__": benchmark, **dict(models)})
    bench = frame.pop("__benchmark__")
    n = len(frame)
    size = _block(n, block, horizon)
    from ..adapters import arch as arch_adapter

    with arch_adapter.ADAPTER.run(arch_adapter.STEPM) as run:
        test = run.call("model", StepM, bench.to_numpy(), frame, size=alpha, block_size=size, reps=draws, seed=seed)
        run.call("fit", test.compute)
        superior = {str(m) for m in test.superior_models}
    diff = frame.sub(bench, axis=0).mean().sort_values()
    rows = [[float(diff[m]), "yes" if str(m) in superior else "no"] for m in diff.index]
    return Table(["average loss less the benchmark's", "superior"], rows, index=[str(m) for m in diff.index],
                 title="Superior models (Romano-Wolf StepM)",
                 notes=(f"{len(superior)} of {frame.shape[1]} models beat the benchmark, familywise error rate {alpha:.0%}; {n} forecasts, "
                        f"stationary bootstrap with mean block length {size} and {draws} replications.", _computed_by(run.record)))


# ---------------------------------------------------------------------------------------------
# asymmetric losses (Elliott and Timmermann, chapter 2)


def linlin_loss(errors: Any, tau: float = 0.5) -> np.ndarray:
    """Lin-lin (check, or pinball) loss of errors e = outcome - forecast: tau e when e >= 0, (tau - 1) e otherwise.
    tau > 0.5 makes under-forecasts costlier; the optimal forecast is the tau quantile. tau = 0.5 is half the absolute error."""
    if not 0 < tau < 1:
        raise SpecificationError("tau must be between 0 and 1")
    e = np.asarray(errors, float)
    return np.where(e >= 0, tau * e, (tau - 1) * e)


def linex_loss(errors: Any, a: float = 1.0) -> np.ndarray:
    """Linex loss (Varian 1975) of errors e = outcome - forecast: exp(a e) - a e - 1. With a > 0 under-forecasts
    (positive errors) cost exponentially and over-forecasts about linearly; a < 0 the reverse; near a = 0 it is
    a^2 e^2 / 2. For a normal forecast the optimal forecast is the mean plus a sd^2 / 2."""
    if a == 0:
        raise SpecificationError("the linex parameter a must not be zero (use squared loss)")
    e = np.asarray(errors, float)
    return np.exp(a * e) - a * e - 1


# ---------------------------------------------------------------------------------------------
# binary and directional forecasts (Elliott and Timmermann, chapter 12)


def _binary(probabilities: Any, outcomes: Any) -> tuple[np.ndarray, np.ndarray]:
    p, y = _aligned(probabilities, outcomes)
    if np.any((p < 0) | (p > 1)):
        raise SpecificationError("probability forecasts must be between 0 and 1")
    if not set(np.unique(y)) <= {0.0, 1.0}:
        raise SpecificationError("outcomes must be 0 or 1")
    return p, y


def brier_score(probabilities: Any, outcomes: Any) -> float:
    """The Brier score: the mean squared difference between the forecast probability and the 0/1 outcome (lower is better)."""
    p, y = _binary(probabilities, outcomes)
    return float(np.mean((p - y) ** 2))


def binary_log_score(probabilities: Any, outcomes: Any) -> float:
    """The average log probability given to what happened (higher is better; minus infinity for a certain miss)."""
    p, y = _binary(probabilities, outcomes)
    with np.errstate(divide="ignore"):
        return float(np.mean(np.log(np.where(y == 1, p, 1 - p))))


def roc_auc(probabilities: Any, outcomes: Any) -> float:
    """The area under the ROC curve: the probability that an event got a higher forecast than a non-event (ties
    count half); 0.5 is no skill, 1 perfect discrimination. The Mann-Whitney statistic over n1 n0."""
    p, y = _binary(probabilities, outcomes)
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        raise SpecificationError("the ROC curve needs both events and non-events")
    ranks = sps.rankdata(np.concatenate([pos, neg]))
    u = ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2
    return float(u / (len(pos) * len(neg)))


def roc_curve(probabilities: Any, outcomes: Any) -> pd.DataFrame:
    """The ROC curve: for each threshold (the distinct forecasts, highest first), the false and true positive rates
    of forecasting an event when the probability is at or above it."""
    p, y = _binary(probabilities, outcomes)
    if not np.any(y == 1) or not np.any(y == 0):
        raise SpecificationError("the ROC curve needs both events and non-events")
    thresholds = np.unique(p)[::-1]
    tpr = [float(np.mean(p[y == 1] >= t)) for t in thresholds]
    fpr = [float(np.mean(p[y == 0] >= t)) for t in thresholds]
    return pd.DataFrame({"threshold": np.concatenate([[np.inf], thresholds]), "false positive rate": [0.0, *fpr],
                         "true positive rate": [0.0, *tpr]})


def _probability_bins(p: np.ndarray, bins: int) -> np.ndarray:
    """Each probability's bin of ``bins`` equal-width bins of 0 to 1, each including its lower edge (the last also 1).
    The edges are k / bins, so that a forecast of exactly 0.3 falls in the bin 0.3-0.4 as 0.1 falls in 0.1-0.2."""
    edges = np.arange(1, bins) / bins
    return np.clip(np.digitize(p, edges), 0, bins - 1)


def murphy_decomposition(probabilities: Any, outcomes: Any, bins: int | None = None) -> dict[str, float]:
    """Murphy's (1973) decomposition of the Brier score: reliability (the squared gap between each group's forecast and
    its share of events, weighted by its size; lower is better), less resolution (how far the groups' shares of events
    lie from the overall share; higher is better), plus uncertainty (the overall share times one less it, which no
    forecast changes). The forecasts are grouped by their distinct values, when the identity Brier = reliability -
    resolution + uncertainty holds exactly; with ``bins``, into that many equal-width bins of probability, each
    represented by its mean forecast, when it holds up to the spread of the forecasts within the bins (``within``,
    the difference)."""
    p, y = _binary(probabilities, outcomes)
    if len(y) == 0:
        raise SpecificationError("no forecasts to decompose")
    if bins is None:
        _, group = np.unique(p, return_inverse=True)
    else:
        if int(bins) < 1:
            raise SpecificationError("bins must be 1 or more")
        group = _probability_bins(p, int(bins))
    base = float(y.mean())
    reliability = resolution = 0.0
    for g in np.unique(group):
        inside = group == g
        share, mean_p = float(y[inside].mean()), float(p[inside].mean())
        reliability += inside.sum() * (mean_p - share) ** 2
        resolution += inside.sum() * (share - base) ** 2
    n = len(y)
    brier = float(np.mean((p - y) ** 2))
    out = {"Brier": brier, "reliability": float(reliability / n), "resolution": float(resolution / n), "uncertainty": base * (1 - base)}
    out["within"] = brier - (out["reliability"] - out["resolution"] + out["uncertainty"])
    return out


def kuipers_score(forecast_events: Any, outcomes: Any) -> float:
    """The Kuipers (Hanssen-Kuipers) score of 0/1 event forecasts: the hit rate less the false-alarm rate (0 is no skill, 1 perfect)."""
    f, y = _binary(forecast_events, outcomes)
    if not set(np.unique(f)) <= {0.0, 1.0}:
        raise SpecificationError("event forecasts must be 0 or 1 (threshold the probabilities first)")
    if not np.any(y == 1) or not np.any(y == 0):
        raise SpecificationError("the Kuipers score needs both events and non-events")
    return float(np.mean(f[y == 1]) - np.mean(f[y == 0]))


@maturity("beta")
@api("pymetrix:binary_scores")
def binary_scores(probabilities: Any, outcomes: Any, threshold: float = 0.5, data: Any = None) -> Any:
    """Probability forecasts of a 0/1 outcome at a glance: Brier score (and the base rate's), log score, ROC area,
    and the hit rate, false-alarm rate and Kuipers score of forecasting an event when the probability is at least
    ``threshold``. With ``data`` (a dataset), ``probabilities`` and ``outcomes`` name its series, over its active sample."""
    from ..output import Table

    if data is not None:
        frame = data.in_sample()
        missing = [n for n in (probabilities, outcomes) if not isinstance(n, str) or n not in frame.columns]
        if missing:
            raise SpecificationError(f"with data, name its series: {', '.join(map(str, missing))} not found")
        probabilities, outcomes = frame[probabilities], frame[outcomes]
    p, y = _binary(probabilities, outcomes)
    events = (p >= threshold).astype(float)
    both = bool(np.any(y == 1) and np.any(y == 0))
    nan = float("nan")
    rows = [["observations", len(y)], ["share of events", float(y.mean())], ["Brier score", brier_score(p, y)],
            ["Brier score of the base rate", float(np.mean((y.mean() - y) ** 2))], ["log score", binary_log_score(p, y)],
            ["ROC area", roc_auc(p, y) if both else nan],
            ["hit rate", float(np.mean(events[y == 1])) if np.any(y == 1) else nan],
            ["false-alarm rate", float(np.mean(events[y == 0])) if np.any(y == 0) else nan],
            ["Kuipers score", kuipers_score(events, y) if both else nan]]
    return Table(["", "value"], rows, title="Probability forecast scores",
                 notes=(f"Events are forecast when the probability is at least {threshold:g}. Brier: lower is better (compare it with the "
                        "base rate's); log score and ROC area: higher is better (0.5 is no skill for the ROC area).",))


def pesaran_timmermann(actual: Any, forecast: Any) -> TestResult:
    """Pesaran and Timmermann's (1992) test of directional accuracy: do the forecasts get the sign of the outcome
    right more often than independent guesses with the same frequencies would? Standard normal, one-sided."""
    y, f = _aligned(actual, forecast)
    n = len(y)
    if n < 10:
        raise SpecificationError("the Pesaran-Timmermann test needs at least ten forecasts")
    up_y, up_f = (y > 0).astype(float), (f > 0).astype(float)
    p_hat = float(np.mean(up_y == up_f))
    py, pf = float(up_y.mean()), float(up_f.mean())
    p_star = py * pf + (1 - py) * (1 - pf)
    v_hat = p_star * (1 - p_star) / n
    v_star = (2 * py - 1) ** 2 * pf * (1 - pf) / n + (2 * pf - 1) ** 2 * py * (1 - py) / n + 4 * py * pf * (1 - py) * (1 - pf) / n**2
    if py in (0.0, 1.0) or pf in (0.0, 1.0) or v_hat - v_star <= 0:
        raise SpecificationError("the outcomes or the forecasts all have the same sign: the test is not defined")
    stat = float((p_hat - p_star) / np.sqrt(v_hat - v_star))
    return TestResult("Pesaran-Timmermann", "the forecasts' signs are independent of the outcomes' (no directional skill)", stat, None,
                      float(sps.norm.sf(stat)), "normal",
                      details={"share of signs right": p_hat, "expected under independence": p_star, "observations": n, "one-sided": "yes"})
