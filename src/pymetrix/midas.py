"""MIDAS: regressions of a low-frequency series on high-frequency indicators (Ghysels, Santa-Clara and Valkanov).

    m = MIDAS("gdp ~ ip", lags=12, weights="exp_almon").fit(quarterly, monthly)
    m.weights["ip"]                      # the estimated lag weights, month by month
    m.nowcast(quarterly, monthly)        # GDP for every quarter the indicator covers, the current one included
    m.nowcast_density(quarterly, monthly)    # the same with standard errors, 90% intervals and density scores
    MIDAS("gdp ~ ip", lags=12, high_lag=1)   # a nowcast made one month before the quarter's data are complete

Each indicator enters through ``lags`` of its own high-frequency values, ending at the last
high-frequency period of the low-frequency period (less ``high_lag``), combined by a lag
polynomial with few parameters: exponential Almon (two parameters) or normalised Beta (two),
so that twelve monthly lags cost three coefficients, not twelve. ``unrestricted`` (U-MIDAS)
estimates every lag by least squares instead, which works when the frequency gap is small.
``ar`` adds lags of the dependent variable. The parametric forms are estimated by nonlinear
least squares.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np
import pandas as pd
from scipy import optimize

from pymetrix._lazy import stats as sps

from ._api import api, renamed_arguments
from .errors import NotFoundError, SpecificationError
from .output import Table
from ._positional import positional

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["MIDAS", "FittedMIDAS"]

Weights = Literal["exp_almon", "beta", "unrestricted"]


UNIDENTIFIED = 1e-6  # a direction of the column-scaled Jacobian whose singular value is below this share of the largest


def _unidentified(J: np.ndarray) -> list[int]:
    """The parameters (column positions) that move in a direction the fit cannot identify: a singular value of the
    Jacobian, its columns scaled to unit length, below ``UNIDENTIFIED`` times the largest. Such a direction changes the
    fitted values by nothing measurable (lag weights at a boundary, where the weights' parameters can move together),
    and ``pinv`` would give it zero variance rather than none: these parameters' standard errors are not reported."""
    norms = np.linalg.norm(J, axis=0)
    if J.size == 0 or not np.all(np.isfinite(J)) or not np.all(norms > 0):
        return []
    _, sv, vt = np.linalg.svd(J / norms, full_matrices=False)
    null = vt[sv < UNIDENTIFIED * sv[0]]
    if not len(null):
        return []
    loading = np.abs(null).max(axis=0)
    return [int(i) for i in np.flatnonzero(loading > UNIDENTIFIED * loading.max())]


def lag_weights(kind: str, theta: Sequence[float], K: int) -> np.ndarray:
    """Normalised lag weights (summing to one), lag 0 first."""
    j = np.arange(K, dtype=float)
    if kind == "exp_almon":
        z = theta[0] * j + theta[1] * j**2
        z = z - z.max()  # numerically safe
        w = np.exp(z)
    elif kind == "beta":
        eps = 1e-8
        x = np.clip(j / max(K - 1, 1), eps, 1 - eps)
        a, b = np.exp(theta[0]), np.exp(theta[1])  # positive shapes, estimated on the log scale
        w = x ** (a - 1) * (1 - x) ** (b - 1)
    else:
        raise SpecificationError(f"unknown weights {kind!r}")
    total = w.sum()
    return w / total if total > 0 and np.isfinite(total) else np.full(K, 1.0 / K)


@positional()
@dataclass(frozen=True)
class MIDAS:
    """``formula``: the low-frequency series on one or more high-frequency indicators (``gdp ~ ip + sales``)."""
    maturity: ClassVar[str] = "beta"

    formula: str
    lags: int = 12
    weights: Weights = "exp_almon"
    ar: int = 0
    high_lag: int = 0  # high-frequency periods missing at the end of each low-frequency period (for nowcasts)
    mask: Any = None  # low-frequency periods left out of the estimation sample, e.g. {"2020Q1": "2021Q2"} (pymetrix.nowcast_masks)

    def __post_init__(self) -> None:
        from .nowcast_masks import normalise_mask

        object.__setattr__(self, "mask", normalise_mask(self.mask))
        if self.lags < 2:
            raise SpecificationError("lags must be 2 or more")
        if self.ar < 0 or self.high_lag < 0:
            raise SpecificationError("ar and high_lag must be 0 or more")

    def _parts(self) -> tuple[str, list[str], bool]:
        from .estimation import Equation

        eq = Equation(self.formula)
        names = [t.label for t in eq.terms]
        if not names or any(not t.label.isidentifier() for t in eq.terms):
            raise SpecificationError("write MIDAS indicators as series names: gdp ~ ip + sales")
        return eq.require_dependent(), names, eq.intercept

    def design(self, low: Dataset, high: Dataset, periods: pd.PeriodIndex | None = None) -> tuple[pd.PeriodIndex, dict[str, np.ndarray]]:
        """For each low-frequency period: each indicator's ``lags`` high-frequency values, latest first."""
        target, names, _ = self._parts()
        if low.kind != "time_series" or high.kind != "time_series":
            raise SpecificationError("MIDAS needs two time series datasets")
        missing = [n for n in names if n not in high.names]
        if missing:
            raise NotFoundError(f"no indicator {missing} in the high-frequency data")
        hi_index = pd.PeriodIndex(high.frame.index)
        lo = pd.PeriodIndex(low.frame.index) if periods is None else periods
        out = {}
        for name in names:
            x = high[name].astype(float)
            rows = []
            for p in lo:
                anchor = p.asfreq(hi_index.freq, how="end") - self.high_lag
                rows.append([x.get(anchor - j, np.nan) for j in range(self.lags)])
            out[name] = np.asarray(rows, dtype=float)
        return lo, out

    @api("pymetrix:midas.fit")
    def fit(self, low: Dataset, high: Dataset, span: tuple[Any, Any] | None = None) -> FittedMIDAS:
        from ._capture import capture, provenance_for

        with capture() as caught:
            fitted = self._fit(low, high, span)
        target, names, _ = self._parts()
        used = pd.concat([fitted.resid + fitted.fitted, *[high[n] for n in names]], axis=1)
        converged = fitted.provenance.converged if fitted.provenance is not None else None
        method = {"type": "MIDAS", "weights": self.weights, **({"mask": self.mask} if self.mask is not None else {})}
        prov = provenance_for(self, low, [target], fitted.resid.index, used, caught, method, converged, span=span)
        vintages = {**prov.data_vintages, **{n: high.variables[n].vintage for n in names if n in high.variables}}  # indicators too
        from .nowcast import transformations_of

        return replace(fitted, provenance=replace(prov, data_vintages=vintages), fill_model=_news_fill(high, names),
                       transformations=transformations_of([target, *names], low, high))

    def _fit(self, low: Dataset, high: Dataset, span: tuple[Any, Any] | None = None) -> FittedMIDAS:
        target, names, intercept = self._parts()
        lo, X = self.design(low, high)
        y = low[target].astype(float).reindex(lo).to_numpy()
        ylags = [pd.Series(y, index=lo).reindex(lo - p).to_numpy() for p in range(1, self.ar + 1)]  # dated lags
        ok = np.isfinite(y) & np.all([np.all(np.isfinite(X[n]), axis=1) for n in names], axis=0)
        for yl in ylags:
            ok &= np.isfinite(yl)
        ok &= np.asarray(low.sample_mask(span))  # the span, or else the low-frequency data's active sample
        if self.mask is not None:  # masked periods (the pandemic): out of the sample, their values still lags
            from .nowcast_masks import mask_ranges, masked_rows

            ok &= ~masked_rows(lo, mask_ranges(self.mask))
        if ok.sum() < 10:
            raise SpecificationError("fewer than ten complete low-frequency periods to estimate on")
        yv = y[ok]
        Xs = {n: X[n][ok] for n in names}
        L = np.column_stack([yl[ok] for yl in ylags]) if ylags else np.zeros((ok.sum(), 0))
        const = np.ones((ok.sum(), 1)) if intercept else np.zeros((ok.sum(), 0))
        if self.weights == "unrestricted":
            Z = np.column_stack([const] + [Xs[n] for n in names] + [L])
            beta, *_ = np.linalg.lstsq(Z, yv, rcond=None)
            u = yv - Z @ beta
            k = Z.shape[1]
            s2 = u @ u / (len(yv) - k)
            cov = s2 * np.linalg.inv(Z.T @ Z)
            pnames = (["const"] if intercept else []) + [f"{n}[{-j}]" for n in names for j in range(self.lags)] + [f"{target}[-{p}]" for p in range(1, self.ar + 1)]
            w = {n: pd.Series(beta[(1 if intercept else 0) + i * self.lags:(1 if intercept else 0) + (i + 1) * self.lags], index=pd.RangeIndex(self.lags, name="lag")) for i, n in enumerate(names)}
            return self._result(lo[ok], yv, u, beta, cov, pnames, w, k)
        # parametric: [const] + per indicator (slope, theta1, theta2) + ar
        def unpack(b: np.ndarray) -> tuple[float, list[tuple[float, np.ndarray]], np.ndarray]:
            c = b[0] if intercept else 0.0
            pos = 1 if intercept else 0
            parts = []
            for _ in names:
                parts.append((b[pos], b[pos + 1 : pos + 3]))
                pos += 3
            return c, parts, b[pos:]

        def fitted(b: np.ndarray) -> np.ndarray:
            c, parts, g = unpack(b)
            f = np.full(len(yv), c)
            for n, (slope, theta) in zip(names, parts):
                f = f + slope * (Xs[n] @ lag_weights(self.weights, theta, self.lags))
            return f + (L @ g if len(g) else 0.0)

        # start: flat weights (theta 0), slopes and constant by least squares on the flat aggregates
        flat = np.column_stack([const] + [Xs[n].mean(axis=1, keepdims=True) for n in names] + [L])
        b0, *_ = np.linalg.lstsq(flat, yv, rcond=None)
        start = list(b0[: 1 if intercept else 0])
        for i, _ in enumerate(names):
            start += [b0[(1 if intercept else 0) + i], 0.0, 0.0]
        start += list(b0[(1 if intercept else 0) + len(names):])
        best = None
        for theta_start in ((0.0, 0.0), (0.1, -0.01), (-0.1, -0.01)) if self.weights == "exp_almon" else ((0.0, 0.0), (0.0, 1.0), (1.0, 0.0)):
            s0 = np.array(start, dtype=float)
            pos = 1 if intercept else 0
            for _ in names:
                s0[pos + 1 : pos + 3] = theta_start
                pos += 3
            res = optimize.least_squares(lambda b: yv - fitted(b), s0, method="lm" if len(yv) > len(s0) else "trf", xtol=1e-12, ftol=1e-12, max_nfev=20000)
            if best is None or res.cost < best.cost:
                best = res
        b = best.x
        u = yv - fitted(b)
        k = len(b)
        s2 = u @ u / (len(yv) - k)
        J = best.jac
        cov = s2 * np.linalg.pinv(J.T @ J)
        pnames = (["const"] if intercept else [])
        for n in names:
            pnames += [n, f"{n}: theta1", f"{n}: theta2"]
        pnames += [f"{target}[-{p}]" for p in range(1, self.ar + 1)]
        _, parts, _ = unpack(b)
        w = {n: pd.Series(lag_weights(self.weights, theta, self.lags), index=pd.RangeIndex(self.lags, name="lag")) for n, (_, theta) in zip(names, parts)}
        hidden = _unidentified(J)
        reported = cov
        if hidden:  # pinv gives a direction the data cannot move zero variance; its parameters get none reported
            import warnings

            listed = ", ".join(pnames[i] for i in hidden)
            warnings.warn(f"{listed}: not identified, so their standard errors are not reported: the lag weights sit at a "
                          "boundary (some lags weigh about zero), where these parameters can move together without "
                          "changing the weights or the fit. The weights, the other coefficients and the nowcast intervals "
                          "are unaffected", RuntimeWarning, stacklevel=3)
            reported = cov.copy()
            reported[hidden, :] = np.nan
            reported[:, hidden] = np.nan
        fitted = self._result(lo[ok], yv, u, b, reported, pnames, w, k, converged=bool(best.success))
        return replace(fitted, prediction_cov=cov) if hidden else fitted

    def _result(self, index: pd.PeriodIndex, y: np.ndarray, u: np.ndarray, beta: np.ndarray, cov: np.ndarray, names: list[str],
                weights: dict[str, pd.Series], k: int, converged: bool | None = None) -> FittedMIDAS:
        from .estimation.params import point

        n = len(y)
        ssr = float(u @ u)
        tss = float(((y - y.mean()) ** 2).sum())
        loglike = -n / 2 * (np.log(2 * np.pi * ssr / n) + 1)
        stats = {"nobs": float(n), "k": float(k), "r2": 1 - ssr / tss, "se_regression": float(np.sqrt(ssr / (n - k))),
                 "loglike": float(loglike), "aic": float(-2 * loglike + 2 * k), "bic": float(-2 * loglike + k * np.log(n)), "df_resid": float(n - k)}
        from .metadata import Provenance

        carrier = Provenance({}, {}, {}, None, n, 0, converged=converged)  # replaced by fit(), which keeps converged
        return FittedMIDAS(self, point(names, beta, cov), weights, pd.Series(u, index=index, name="resid"),
                           pd.Series(y - u, index=index, name="fitted"), stats, carrier)


@dataclass(frozen=True, eq=False)
class FittedMIDAS:
    spec: MIDAS
    params: Any
    weights: dict[str, pd.Series]
    resid: pd.Series
    fitted: pd.Series
    stats: dict[str, float] = field(default_factory=dict)
    provenance: Any = None
    transformations: Mapping[str, str] | None = None  # how each series was made when the parameters were estimated (None: not recorded)
    fill_model: Any = None  # the AR(2) fill of the news's missing months, as estimated with the fit (a nowcast.FillModel)
    frozen: bool = False  # True after a frozen update: the news's fill is held, not re-estimated on each day's data
    prediction_cov: Any = None  # when some parameters are not identified: the covariance nowcast_density uses (pinv's)

    update_policies: ClassVar[tuple[str, ...]] = ("refit", "frozen")  # see pymetrix.nowcast.UPDATE_POLICIES

    @property
    def parameter_fingerprint(self) -> str:
        """A short hash of the estimated parameters and of the news's fill models kept with the fit: the same while they
        are held (``update``)."""
        from .nowcast import parameter_fingerprint

        params = pd.Series(self.params.as_dict() if hasattr(self.params, "as_dict") else self.params, dtype=float)
        if self.fill_model is not None:
            params = pd.concat([params, self.fill_model.params()])
        return parameter_fingerprint(params)

    def update(self, low: Dataset, high: Dataset, *, as_of: Any = None, refit: bool = False) -> FittedMIDAS:
        """This model for newer data (as known on ``as_of``, a day, when given). With ``refit=False`` (frozen
        parameters): the same fit with the news's fill held too, so its nowcasts use the estimated parameters (they
        take the data as arguments) and its news fills the indicators' missing months by the AR(2) models estimated with
        the fit, not re-estimated on each day's data as a fit does by default (``frozen`` is then True).
        ``refit=True``: a new fit of the same specification on the data. This fit is unchanged either way."""
        if refit:
            from .nowcast import updated_data

            low, high = updated_data(low, high, as_of)
            return self.spec.fit(low, high)
        if self.fill_model is None:
            raise SpecificationError("this MIDAS model keeps no fill models to hold (fitted before pymetrix kept them, or on too few "
                                     "months to estimate them): fit it again, or update with refit=True")
        from dataclasses import replace

        return self if self.frozen else replace(self, frozen=True)

    def __post_init__(self) -> None:  # params.interval on Student's t, as the summary's p-values
        from .estimation.params import PointEstimate

        if isinstance(self.params, PointEstimate) and self.stats.get("df_resid"):
            self.params.with_df(self.stats["df_resid"])

    def _inputs(self, low: Dataset, high: Dataset, through: Any) -> tuple[pd.PeriodIndex, dict[str, np.ndarray], pd.Series]:
        hi = pd.PeriodIndex(high.frame.index)
        lo_freq = pd.PeriodIndex(low.frame.index).freq
        last = pd.Period(str(through), freq=lo_freq) if through is not None else (hi[-1] + self.spec.high_lag).asfreq(lo_freq)
        periods = pd.period_range(pd.PeriodIndex(low.frame.index)[0], last, freq=lo_freq)
        _, X = self.spec.design(low, high, periods)
        target = self.spec._parts()[0]
        return periods, X, low[target].astype(float).reindex(periods)

    def _predict(self, p: dict[str, float], X: dict[str, np.ndarray], y: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        """The predictions with parameters ``p``, and which periods' target came from a prediction (no data)."""
        target, names, _ = self.spec._parts()
        out = np.full(len(y), p.get("const", 0.0))
        for n in names:
            if self.spec.weights == "unrestricted":
                coefs = np.array([p[f"{n}[{-j}]"] for j in range(self.spec.lags)])
            else:
                coefs = p[n] * lag_weights(self.spec.weights, (p[f"{n}: theta1"], p[f"{n}: theta2"]), self.spec.lags)
            out = out + X[n] @ coefs
        predicted = np.zeros(len(y), dtype=bool)
        if self.spec.ar:
            history = y.to_numpy(float).copy()
            for i in range(len(y)):  # recursive: use the data where there are data, else the nowcast
                if not np.isfinite(out[i]):
                    continue
                for lag in range(1, self.spec.ar + 1):
                    prev = history[i - lag] if i - lag >= 0 else np.nan
                    out[i] += p[f"{target}[-{lag}]"] * prev
                if not np.isfinite(history[i]):
                    history[i] = out[i]
                    predicted[i] = True
        return out, predicted

    def nowcast(self, low: Dataset, high: Dataset, through: Any = None) -> pd.Series:
        """Predictions for every low-frequency period whose indicator lags are available (to ``through``, default the
        last period the indicators reach), including periods after the low-frequency data end."""
        target = self.spec._parts()[0]
        periods, X, y = self._inputs(low, high, through)
        out, _ = self._predict(self.params.as_dict(), X, y)
        return pd.Series(out, index=periods, name=f"{target} (MIDAS)").dropna()

    @renamed_arguments(level="coverage")
    def nowcast_density(self, low: Dataset, high: Dataset, through: Any = None, coverage: float = 0.9) -> Any:
        """The nowcasts (as ``nowcast``) with forecast standard errors and a ``coverage`` interval (a ``NowcastDensity``).

        The variance is the regression's residual variance plus the coefficients' uncertainty at the period's
        indicator values: for U-MIDAS without autoregressive terms exactly least squares' prediction variance,
        s^2 (1 + z'(Z'Z)^-1 z); for the parametric weights by the delta method (the gradient of the prediction in the
        slope, the weights' parameters and the constant). With ``ar``, a period whose earlier target values are
        themselves nowcasts also carries their errors, through the autoregressive coefficients."""
        from ._api import check_coverage

        check_coverage(coverage)
        from .nowcast import NowcastDensity

        target = self.spec._parts()[0]
        periods, X, y = self._inputs(low, high, through)
        names, b = list(self.params.names), np.asarray(self.params.values, dtype=float)
        out, predicted = self._predict(dict(zip(names, b)), X, y)
        ok = np.isfinite(out)
        if self.spec.weights == "unrestricted" and not self.spec.ar:  # linear in the coefficients: the design row
            grad =np.column_stack(([np.ones(len(out))] if names[0] == "const" else []) + [X[n] for n in self.spec._parts()[1]])
        else:
            grad = np.zeros((len(out), len(b)))
            for j in range(len(b)):
                step = 1e-6 * max(1.0, abs(b[j]))
                up, down = b.copy(), b.copy()
                up[j] += step
                down[j] -= step
                grad[:, j] = (self._predict(dict(zip(names, up)), X, y)[0] - self._predict(dict(zip(names, down)), X, y)[0]) / (2 * step)
        # a parameter that is not identified has no reported variance, but the prediction moves only in directions
        # that are: pinv's covariance (kept as prediction_cov) gives those directions theirs
        cov = self.prediction_cov if self.prediction_cov is not None else self.params.cov
        cov = cov if cov is not None else np.zeros((len(b), len(b)))
        g = np.where(np.isfinite(grad), grad, 0.0)
        parameters = np.einsum("ij,jk,ik->i", g, cov, g)
        # the shocks: one a period, and through the AR terms those of earlier periods that were nowcast
        weights = np.eye(len(out))
        phi = [float(self.params[f"{target}[-{lag}]"]) for lag in range(1, self.spec.ar + 1)]
        for i in range(len(out)):
            for lag, coef in enumerate(phi, start=1):
                if i - lag >= 0 and predicted[i - lag]:
                    weights[i] += coef * weights[i - lag]
        shocks = self.stats["se_regression"] ** 2 * np.sum(weights**2, axis=1)
        se = np.sqrt(parameters + shocks)
        kind = "least squares' prediction variance" if self.spec.weights == "unrestricted" and not self.spec.ar else "delta method"
        from .nowcast import density_provenance

        source = f"residual variance and the coefficients' uncertainty ({kind})"
        return NowcastDensity(target, pd.Series(out, index=periods, name=f"{target} (MIDAS)")[ok],
                              pd.Series(se, index=periods, name="se")[ok], coverage, source, density_provenance(self, source, coverage))

    def _point(self, low: Dataset, high: Dataset, period: pd.Period) -> tuple[float, Dataset]:
        """The nowcast of ``period`` as a nowcast backtest makes it: the indicators' months still missing through the
        period's end forecast by an AR(2) (``fill_edge``; held as estimated with the fit after a frozen ``update``),
        then ``nowcast``; and the monthly data as completed."""
        from .nowcast import fill_edge

        target, names, _ = self.spec._parts()
        known = low.frame[target].last_valid_index() if target in low.names else None
        if known is not None and pd.Period(str(known), freq=period.freq) >= period:
            raise SpecificationError(f"nothing to nowcast: {target} is known through {known}")
        filled = fill_edge(high, 2, through=period.asfreq(pd.PeriodIndex(high.frame.index).freqstr, "e"), names=names,
                           fixed=self.fill_model if self.frozen else None)
        out = self.nowcast(low, filled, through=str(period))
        if period not in out.index:
            raise SpecificationError(f"the indicators do not reach {period}")
        return float(out[period]), filled

    def news(self, low: Dataset, high: Dataset, previous_low: Dataset, previous_high: Dataset, period: Any = None,
             calendar: Any = None, lags: Any = None, shapley: bool | str = False, draws: int | None = None,
             seed: int | None = None) -> Any:
        """How the figures new in ``low`` and ``high`` since ``previous_low`` and ``previous_high``, and the revisions
        between them, moved the nowcast of ``period`` (default: the low-frequency period of the latest high-frequency
        one), parameters held fixed: a ``News``, figure by figure, as ``FittedBridge.news`` makes it. The nowcast is a
        backtest's: the indicators' missing months forecast by an AR(2) first, which gives each figure its expected
        value. ``shapley``, ``draws`` and ``seed`` add the order-free split, as ``FittedBridge.news``'s."""
        from .nowcast_news import figure_news, news_result

        target, names, _ = self.spec._parts()
        freq = pd.PeriodIndex(low.frame.index).freq
        hi = pd.PeriodIndex(high.frame.index)
        last = max(high.frame[n].last_valid_index() for n in names if n in high.names and high.frame[n].notna().any())
        end = pd.Period(str(period), freq=freq) if period is not None else pd.Period(str(last), freq=hi.freq).asfreq(freq)
        used = ([target] if target in low.names else [], [n for n in names if n in high.names])
        found = figure_news(lambda lo, h: self._point(lo, h, end), (previous_low, previous_high), (low, high), used, calendar, lags,
                            shapley, draws, seed)
        return news_result(target, str(end), found, self.provenance, "MIDAS", (previous_low, previous_high), (low, high))

    def summary(self) -> Table:
        p = self.params
        z = p.values / p.se
        pv = 2 * sps.t.sf(np.abs(z), self.stats["df_resid"])
        rows = [[v, s, t, q] for v, s, t, q in zip(p.values, p.se, z, pv)]
        s = self.spec
        notes = [f"MIDAS, {s.weights} weights, {s.lags} high-frequency lags" + (f", data {s.high_lag} periods short" if s.high_lag else "")
                 + (f", {s.ar} autoregressive lags" if s.ar else ""),
                 f"Sample: {self.resid.index[0]} to {self.resid.index[-1]}, {len(self.resid)} observations",
                 f"R-squared: {self.stats['r2']:.4f}", f"S.E. of regression: {self.stats['se_regression']:.4f}",
                 f"Akaike info criterion: {self.stats['aic']:.3f}"]
        if s.mask is not None:
            from .nowcast_masks import describe_mask

            notes.append(f"Masked (left out of the sample): {describe_mask(s.mask)}")
        from ._capture import with_status

        notes = with_status(notes, getattr(self, "provenance", None))  # did not converge; warnings
        return Table(["coef", "std err", "t", "p>|t|"], rows, index=list(p.names), title=f"MIDAS: {s.formula}", notes=notes)

    def plot(self) -> Any:
        """The estimated lag weights of each indicator."""
        from .figures import Bars, Figure, Panel

        panels = [Panel((Bars(w, "weight"),), title=f"{n}: lag weights", xlabel="high-frequency lag") for n, w in self.weights.items()]
        return Figure(tuple(panels), columns=2 if len(panels) > 1 else 1)

    def __repr__(self) -> str:
        return f"<FittedMIDAS {self.spec.formula}: {self.spec.weights}, {self.spec.lags} lags>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


def _news_fill(high: Dataset, names: Sequence[str]) -> Any:
    """The AR(2) fill of the indicators the news uses (``FittedMIDAS._point``), estimated on the data fitted on; None
    when it cannot be (too few months: the news says so when it needs it)."""
    from .nowcast import FillModel

    try:
        return FillModel.estimate(high, "ar", 2, [n for n in names if n in high.names])
    except SpecificationError:
        return None
