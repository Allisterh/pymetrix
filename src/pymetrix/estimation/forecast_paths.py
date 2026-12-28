"""Predictions and forecasts from a fitted equation beyond its own regressors: ``C()`` dummies and ``fe()`` effects
rebuilt for new rows from the levels the fit saw, and dynamic forecasts' standard errors.

**Levels.** At estimation (``Equation.fit``) a fit with ``C()`` or ``fe()`` terms keeps each one's levels
(``extra["levels"]``) and, for ``fe()``, the estimated effects (``extra["fixed_effects"]``: a Series by level for
each). The effects are recovered from the fit: the fitted values less the regressors' part, on the estimation sample,
split among several ``fe()`` terms by alternating projections (backfitting), the same absorption as the estimate's.
With several, each but the first is centred on zero (only their sum is identified). New rows' dummies come from
the levels kept: a ``C()`` level the fit did not see is an error naming it; an ``fe()`` level gives a missing value
(``unseen="nan"``) or an error (``unseen="raise"``).

**Dynamic forecasts.** Where the equation is linear in the target's lags (the left-hand side the target itself,
each term with it a plain lag ``y[-k]``), the forecast path is computed here, with its derivative in each
coefficient: the forecast error variance h periods ahead is ``s^2 (psi_0^2 + ... + psi_{h-1}^2)``, ``psi`` the
moving-average weights of the lag polynomial (the companion form's recursion) (a weighted fit: each step's shock
with its own period's variance ``s^2 / w_t``, ``psi_{h-j}^2 s^2 / w_j`` summed), plus ``g_h' V g_h`` for the
coefficients (the delta method: ``g_h`` the derivative of the h-step forecast, which carries through the lags).
Otherwise the equation is simulated as a one-equation model (``Model.solve(draws=...)``; a weighted fit's errors with
each period's own sd ``s / sqrt(w_t)``, the weights needed in every forecast period as above).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..errors import SpecificationError
from ..expr import Name, evaluate
from .design import as_series, levels_in_order

if TYPE_CHECKING:
    from ..data import Dataset
    from .fitted import FittedEquation


def _unique(values: pd.Series) -> list[Any]:
    return levels_in_order(values)


def store_levels(fit: Any, data: Dataset) -> None:
    """Keep the levels of a fit's ``C()`` and ``fe()`` terms, and its fixed effects, in ``fit.extra`` (at estimation)."""
    from .families import Gaussian
    from .fitted import FittedEquation, _Extra

    eq = getattr(fit, "equation", None)
    if not isinstance(fit, FittedEquation) or eq.form != "linear" or not (eq.categoricals or eq.fixed_effects):
        return
    rows = fit.design.index if fit.design is not None else (fit.resid.index if fit.resid is not None else None)
    if rows is None or not rows.isin(data.frame.index).all():
        return
    extra = dict(fit.extra)
    extra["levels"] = {name: _unique(data.values_of(name).reindex(rows)) for name in (*eq.categoricals, *eq.fixed_effects)}
    object.__setattr__(fit, "extra", _Extra(extra, fit))
    if not eq.fixed_effects or fit.fitted is None or not isinstance(eq.family, Gaussian):
        return
    used = fit.fitted.index
    mask = data.frame.index.isin(used)
    part = fit._over(data, evaluate(fit._rhs(), data.lagged, fit.params.as_dict()))
    dummies, _ = effects(fit, data, mask, fixed=False)
    for name, column in dummies.items():
        part = part + fit.params.as_dict()[name] * column
    p = (fit.fitted - part.reindex(used)).to_numpy(float)
    codes, levels = zip(*(pd.factorize(data.values_of(f).reindex(used), sort=False) for f in eq.fixed_effects))
    alpha = _backfit(p, list(codes))
    extra["fixed_effects"] = {f: pd.Series(a, index=pd.Index(lv), name=f) for f, a, lv in zip(eq.fixed_effects, alpha, levels)}
    object.__setattr__(fit, "extra", _Extra(extra, fit))


def _backfit(p: np.ndarray, codes: list[np.ndarray], tol: float = 1e-12, max_iter: int = 10_000) -> list[np.ndarray]:
    """Effects ``a_k`` by level with ``p = a_1[c_1] + ... + a_K[c_K]`` (``p`` lies in their span): alternating
    projections, each but the first then centred on zero."""
    counts = [np.bincount(c) for c in codes]
    alpha = [np.zeros(len(n)) for n in counts]
    scale = 1.0 + float(np.abs(p).max()) if len(p) else 1.0
    for _ in range(max_iter if len(codes) > 1 else 1):
        largest = 0.0
        for k, c in enumerate(codes):
            rest = p - sum(alpha[j][codes[j]] for j in range(len(codes)) if j != k)
            new = np.bincount(c, weights=rest) / counts[k]
            largest = max(largest, float(np.abs(new - alpha[k]).max()))
            alpha[k] = new
        if largest < tol * scale:
            break
    for k in range(1, len(alpha)):
        shift = float(np.mean(alpha[k]))
        alpha[k] = alpha[k] - shift
        alpha[0] = alpha[0] + shift
    return alpha


def effects(fit: FittedEquation, data: Dataset, rows: np.ndarray, unseen: str = "nan",
            fixed: bool = True) -> tuple[dict[str, pd.Series], pd.Series | None]:
    """``C()`` dummies by coefficient name and the sum of the ``fe()`` effects over ``data``'s rows (see the module
    docstring); unseen levels are looked for in ``rows`` only."""
    eq = fit.equation
    if not (eq.categoricals or eq.fixed_effects):
        return {}, None
    if unseen not in ("nan", "raise"):
        raise SpecificationError("unseen must be 'nan' or 'raise'")
    levels = fit.extra.get("levels")
    if levels is None:
        raise SpecificationError("this fit did not keep the levels of its C() and fe() terms (it was estimated by an "
                                 "earlier pymetrix or built directly): estimate the equation again to predict from it")
    from .design import dummies as make_dummies

    rows = np.asarray(rows, dtype=bool)
    names = set(fit.params.names)
    out: dict[str, pd.Series] = {}
    for name in eq.categoricals:
        values = data.values_of(name)
        known = list(levels[name])
        new = values[rows]
        bad = _unique(new[new.notna() & ~new.isin(known)])
        if bad:
            raise SpecificationError(f"C({name}) has level{'s' if len(bad) > 1 else ''} {', '.join(map(str, bad))} that the "
                                     f"fit did not see (it saw {', '.join(map(str, known))}): no coefficient to predict with")
        made = make_dummies(values, name, drop_first=False)
        prefix = "seasonal[" if name == "seasonal()" else f"C({name})["
        zero = pd.Series(0.0, index=data.frame.index).where(values.notna())
        for coef in fit.params.names:
            if coef.startswith(prefix):
                out[coef] = made.get(coef, zero)
        out.update({k: v for k, v in made.items() if k in names and k not in out})
    if not (fixed and eq.fixed_effects):
        return out, None
    stored = fit.extra.get("fixed_effects")
    if stored is None:
        raise SpecificationError("this fit did not keep its estimated fixed effects: estimate the equation again to "
                                 "predict from it")
    total = pd.Series(0.0, index=data.frame.index)
    for name in eq.fixed_effects:
        values = data.values_of(name)
        effect = values.map(stored[name]).astype(float)
        new = values[rows]
        missing = _unique(new[new.notna() & ~new.isin(stored[name].index)])
        if missing and unseen == "raise":
            raise SpecificationError(f"fe({name}) has level{'s' if len(missing) > 1 else ''} {', '.join(map(str, missing))} "
                                     "that the fit did not see: no fixed effect to predict with (unseen='nan' leaves "
                                     "those rows missing)")
        total = total + effect
    return out, total


# dynamic forecasts


def ar_lags(fit: FittedEquation) -> dict[int, str] | None:
    """``{k: coefficient}`` of the target's lags when the equation is linear in them (the left-hand side the target
    itself, each term with the target a plain lag), else None."""
    eq = fit.equation
    if eq.form != "linear" or not isinstance(eq.lhs, Name) or eq.lhs.lag != 0:
        return None
    target = eq.lhs.id
    lags: dict[int, str] = {}
    for term in eq.terms:
        if target not in term.expr.variables():
            continue
        if not (isinstance(term.expr, Name) and term.expr.lag < 0) or -term.expr.lag in lags:
            return None
        lags[-term.expr.lag] = term.label
    return lags


def _covering(data: Dataset, span: Any) -> Dataset:
    """A single time series extended (with missing values) to cover ``span``, as the model solver extends it."""
    from ..data import Dataset
    from ..data.sample import as_span

    span = as_span(span)
    if data.kind != "time_series" or not isinstance(span, tuple) or span[0] is None or span[1] is None:
        return data
    idx = data.frame.index
    from .._calendar import span_end
    start, end = pd.Period(str(span[0]), freq=idx.freq), span_end(span[1], idx.freq)
    if start >= idx.min() and end <= idx.max():
        return data
    full = pd.period_range(min(idx.min(), start), max(idx.max(), end), freq=idx.freq, name=idx.name)
    return Dataset(data.frame.reindex(full), data.axes, data.variables, meta=data.meta)


def _analytic_problem(fit: FittedEquation, data: Dataset, mask: np.ndarray) -> str | None:
    """Why the analytic route cannot be taken, or None."""
    if ar_lags(fit) is None:
        return ("analytic standard errors need an equation linear in the target's lags (the left-hand side the target "
                "itself, its lags as plain terms such as y[-1])")
    if data.kind != "time_series":
        return "analytic standard errors of dynamic forecasts need a single time series"
    pos = np.flatnonzero(mask)
    if len(pos) == 0:
        return "the forecast span has no periods in the data"
    if np.any(np.diff(pos) != 1):
        return "the forecast span must be a run of consecutive periods"
    return None


def linear_path(fit: FittedEquation, data: Dataset, span: Any, unseen: str = "nan",
                coefficients: bool = True) -> tuple[pd.Series, pd.Series]:
    """The dynamic forecast of an equation linear in the target's lags, and its standard error (see the module
    docstring)."""
    data = _covering(data, span)
    mask = data.sample_mask(span)
    problem = _analytic_problem(fit, data, mask)
    if problem:
        raise SpecificationError(problem)
    eq = fit.equation
    lags = ar_lags(fit) or {}
    index = data.frame.index
    pos = np.flatnonzero(mask)
    values = fit.params.as_dict()
    names = list(fit.params.names)
    beta = np.array([values[n] for n in names], dtype=float)
    dummies, fixed = effects(fit, data, mask, unseen)
    lag_terms = set(lags.values())
    cols: dict[str, np.ndarray] = {}
    if eq.intercept:
        cols["const"] = np.ones(len(index))
    for term in eq.terms:
        if term.label not in lag_terms:
            cols[term.label] = as_series(evaluate(term.expr, data.lagged), index).to_numpy(float)
    cols.update({k: v.to_numpy(float) for k, v in dummies.items()})
    offset = fixed.to_numpy(float) if fixed is not None else np.zeros(len(index))
    where = {n: j for j, n in enumerate(names)}
    y = data[eq.lhs.id].to_numpy(float).copy()
    h = len(pos)
    X = np.zeros((h, len(names)))
    G = np.zeros((h, len(names)))
    phi = {k: values[c] for k, c in lags.items()}
    for i, t in enumerate(pos):
        for n, c in cols.items():
            X[i, where[n]] = c[t]
        for k, c in lags.items():
            X[i, where[c]] = y[t - k] if t - k >= 0 else np.nan
        y[t] = X[i] @ beta + offset[t]
        G[i] = X[i] + sum((phi[k] * G[i - k] for k in lags if i - k >= 0), np.zeros(len(names)))
    psi = np.zeros(h)
    psi[0] = 1.0
    for j in range(1, h):
        psi[j] = sum(phi[k] * psi[j - k] for k in lags if k <= j)
    from .fitted import forecast_weights

    s2 = fit.stats.get("se_regression", 0.0) ** 2
    w = forecast_weights(fit, data, mask)
    if w is None:
        var = s2 * np.cumsum(psi**2)
    else:  # each period's shock has its own variance s^2 / w_t: sum of psi_{i-j}^2 s^2 / w_j over the steps so far
        shock = s2 / w
        var = np.array([float(np.sum(psi[i::-1] ** 2 * shock[: i + 1])) for i in range(h)])
    if coefficients and fit.params.cov is not None:
        from .._identification import holding

        var = var + np.einsum("ij,jk,ik->i", G, holding(fit.params.cov), G)  # not identified: held at the estimate
    periods = index[pos]
    return pd.Series(y[pos], index=periods, name="forecast"), pd.Series(np.sqrt(var), index=periods, name="se")


SIMULATED_POINT_NOTE = ("The forecast is the deterministic path, every future shock zero, not the mean of the simulated "
                        "paths: with a transformed left-hand side such as log(y) it is about the median of the level "
                        "(exactly so without lags of the target), below its mean. The mean column is the simulated "
                        "paths' mean; se and the interval are from the same paths.")


def held_note(names: Any) -> str:
    """What a forecast says of coefficients the fit could not identify (no standard error): held at their estimates."""
    return (f"{', '.join(names)} held at their estimates: the fit could not identify them (no standard error), so their "
            "uncertainty is left out of the forecast's")


NO_COVARIANCE_NOTE = ("not drawn: the fit has no coefficient covariance (a shrinkage fit such as Lasso, Ridge or "
                      "ElasticNet has no standard errors), so parameter uncertainty is left out: the forecast's spread "
                      "is the shocks' alone")


def dynamic_forecast(fit: FittedEquation, data: Dataset, span: Any, alpha: float, z: float, uncertainty: str,
                     draws: int | None, seed: int | None, errors: str, coefficients: bool,
                     unseen: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """A dynamic forecast's frame (forecast, se, lower, upper; simulated: and mean) and what it is (for the forecast's
    ``meta.extra``): analytic where the equation is linear in the target's lags, else from a stochastic simulation
    (``FittedEquation.forecast`` documents the options). A simulated forecast's point is the deterministic
    (zero-shock) path, unchanged; the simulated paths' mean is its own column."""
    from .._lineage import SHOCKS_AND_PARAMETERS, SHOCKS_ONLY

    uses_cov = bool(coefficients) and fit.params.cov is not None
    eq = fit.equation
    effects_in = bool(eq.categoricals or eq.fixed_effects)
    covered = _covering(data, span)
    problem = _analytic_problem(fit, covered, covered.sample_mask(span))
    if uncertainty == "analytic" and problem:
        raise SpecificationError(problem)
    if uncertainty != "simulation" and problem is None:
        point, se = linear_path(fit, data, span, unseen, coefficients)
        if not effects_in:  # the model solver's path, as before (the same numbers)
            point = fit.predict(data, span, dynamic=True).reindex(point.index)
        about = {"point": "mean", "intervals": "analytic",
                 "uncertainty": SHOCKS_AND_PARAMETERS if uses_cov else SHOCKS_ONLY}
        if coefficients and not uses_cov:
            about["coefficients"] = NO_COVARIANCE_NOTE
        from .._identification import held

        held_out = held(fit.params.cov) if uses_cov else None
        if held_out:
            about["coefficients"] = held_note([fit.params.names[i] for i in held_out])
        return pd.DataFrame({"forecast": point, "se": se, "lower": point - z * se, "upper": point + z * se}), about
    if effects_in:
        raise SpecificationError("a dynamic forecast of an equation with C() or fe() terms needs it linear in the "
                                 "target's lags (its standard errors are then analytic): " + (problem or "simulation "
                                 "is not available for it"))
    if errors not in ("normal", "bootstrap"):
        raise SpecificationError("errors must be 'normal' or 'bootstrap'")
    from ..models import Model

    target = eq.require_dependent()
    n = int(draws or 1000)
    # a fit without a coefficient covariance (a shrinkage fit: Lasso, Ridge, ElasticNet) has nothing to draw its
    # coefficients from: its paths carry the shocks alone, and the forecast's meta says so
    solution = Model([fit]).solve(data, span=span, draws=n, seed=seed, errors=errors, coefficients=uses_cov)
    point = solution[target][solution.sample_mask(span)]
    paths = solution.simulation[target]
    paths.index = point.index if len(paths.index) == len(point.index) else paths.index
    paths = paths.reindex(point.index).to_numpy(float)
    about = {"point": "deterministic (zero-shock) path", "intervals": "simulation quantiles", "draws": n, "seed": seed,
             "errors": errors, "uncertainty": SHOCKS_AND_PARAMETERS if uses_cov else SHOCKS_ONLY,
             "mean": "mean of the simulated paths", "point_note": SIMULATED_POINT_NOTE}
    if coefficients and not uses_cov:
        about["coefficients"] = NO_COVARIANCE_NOTE
    return pd.DataFrame({"forecast": point, "se": np.nanstd(paths, axis=1, ddof=1),
                         "lower": np.nanquantile(paths, alpha / 2, axis=1),
                         "upper": np.nanquantile(paths, 1 - alpha / 2, axis=1),
                         "mean": np.nanmean(paths, axis=1)}, index=point.index), about
