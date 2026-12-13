"""Quantile nowcasts and growth at risk from monthly data: a quantile bridge equation (or quantile U-MIDAS) and the
skewed t fitted to its quantiles (Adrian, Boyarchenko and Giannone 2019).

    qb = QuantileBridge("gy ~ gr + pmi").fit(quarterly, monthly)        # five quantile regressions of GDP growth
    now = qb.nowcast_quantiles(quarterly, monthly.as_of("2025-02-15"))  # this quarter's quantiles and skewed t
    now.at_risk()                       # growth at risk (the 5% quantile) and expected shortfall below it
    now.density(); now.plot()           # the predictive density
    nowcast_backtest(QuantileBridge("gy ~ gr + pmi"), quarterly, monthly, "gy", ("2015Q1", "2024Q4")).quantile_scores()

**The regressions.** As in a bridge equation, the indicators' missing months at the end are forecast by an AR model
of each indicator (``fill_lags``), then each indicator enters the quarterly equation as its quarterly average
(``form="bridge"``, or ``how``: "sum", "last") or as its three months separately (``form="umidas"``, unrestricted
MIDAS with the months of the quarter: ``x_m1``, ``x_m2``, ``x_m3``). Each quantile q of the left-hand side is a
quantile regression (Koenker and Bassett) on those terms, statsmodels' QuantReg, and the predicted quantiles of a
quarter are put in increasing order where they cross (Chernozhukov, Fernandez-Val and Galichon's rearrangement).

**The density.** The predicted 5%, 25%, 75% and 95% quantiles of each quarter are matched by the four parameters of
Azzalini and Capitanio's skewed t (location, scale, shape and degrees of freedom), as ``growth_at_risk`` does
(``pymetrix.growth_at_risk.fit_skewt``). Growth at risk is the skewed t's 5% quantile, the expected shortfall its
mean below that quantile; scores against the outturn are the quantile (pinball) loss at each estimated quantile, and
the skewed t's CRPS, log score and PIT.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from ._api import api
from .errors import SpecificationError
from .growth_at_risk import MATCHED, _Z, _standard_cdf, fit_skewt, skewt_pdf, skewt_quantiles, skewt_shortfall
from .nowcast import Bridge, FittedBridge, fill_edge
from .output import Table

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["FittedQuantileBridge", "QuantileBridge", "QuantileNowcast", "pinball_loss", "skewt_cdf", "skewt_crps"]

LEVELS = (0.05, 0.25, 0.5, 0.75, 0.95)
SKEWT = ("xi", "omega", "alpha", "nu")
_TAUS = (np.arange(2000) + 0.5) / 2000  # the quantile grid for the skewed t's CRPS


# ---------------------------------------------------------------------------------------------
# scores of a skewed t and of quantiles


def skewt_cdf(x: Any, xi: float, omega: float, alpha: float, nu: float) -> np.ndarray:
    """The skewed t's distribution function (numerically, on the grid ``skewt_quantiles`` uses)."""
    return np.interp((np.asarray(x, float) - xi) / omega, _Z, _standard_cdf(alpha, nu))


def skewt_crps(y: float, xi: float, omega: float, alpha: float, nu: float) -> float:
    """The skewed t's continuous ranked probability score at ``y``: twice the pinball loss averaged over all quantile
    levels, CRPS = 2 int_0^1 rho_tau(y - Q(tau)) dtau (Gneiting and Ranjan 2011), on a grid of 2,000 levels."""
    q = skewt_quantiles(_TAUS, xi, omega, alpha, nu)
    e = float(y) - q
    return float(2 * np.mean(np.where(e >= 0, _TAUS * e, (_TAUS - 1) * e)))


def pinball_loss(y: Any, quantile: Any, tau: float) -> np.ndarray:
    """The quantile (pinball, check) loss of a ``tau`` quantile forecast: tau (y - q) above it, (1 - tau) (q - y) below."""
    from .stats.evaluation import linlin_loss

    return linlin_loss(np.asarray(y, float) - np.asarray(quantile, float), tau)


def density_columns(levels: Sequence[float]) -> list[str]:
    return [f"q{q:g}" for q in levels] + list(SKEWT)


def score_row(y: float, row: Mapping[str, float], levels: Sequence[float]) -> dict[str, float]:
    """Pinball loss at each level, the mean of them, and the skewed t's CRPS, log score and PIT, at outturn ``y``."""
    p = [float(row[k]) for k in SKEWT]
    out = {f"pinball {q:g}": float(pinball_loss(y, row[f"q{q:g}"], q)) for q in levels}
    out["pinball (mean)"] = float(np.mean([out[f"pinball {q:g}"] for q in levels]))
    out["CRPS"] = skewt_crps(y, *p)
    out["log score"] = float(np.log(max(float(skewt_pdf(y, *p)), 1e-300)))
    out["PIT"] = float(skewt_cdf(y, *p))
    return out


# ---------------------------------------------------------------------------------------------
# the specification


@dataclass(frozen=True)
class _MonthsBridge(Bridge):
    """A bridge equation whose indicators enter month by month (x_m1, x_m2, x_m3: the quarter's first, second and
    third month), unrestricted MIDAS with the quarter's months."""

    indicators: tuple[str, ...] = ()

    def _combine(self, low: Dataset, filled: Dataset) -> Dataset:
        from .data import Dataset

        freq = low.frame.index.freqstr
        index = pd.PeriodIndex(filled.frame.index)
        quarter = index.asfreq(freq)
        position = (index.month - 1) % 3 + 1
        parts = {}
        for name in self.indicators:
            values = filled.frame[name].astype(float)
            for k in (1, 2, 3):
                hit = position == k
                parts[f"{name}_m{k}"] = pd.Series(values.to_numpy()[hit], index=quarter[hit]).groupby(level=0).last()
        months = pd.DataFrame(parts)
        clash = sorted(set(months.columns) & set(low.names))
        if clash:
            raise SpecificationError(f"{', '.join(clash)} are in both datasets; rename the indicators")
        frame = pd.concat([low.frame, months], axis=1)
        frame.index.name = low.frame.index.name
        return Dataset.from_frame(frame, variables=dict(low.variables))


@dataclass(frozen=True)
class QuantileBridge:
    """Quantile regressions of a quarterly series on monthly indicators, for quantile nowcasts and growth at risk.

        QuantileBridge("gy ~ gr + pmi")                  # the quarterly averages of the indicators (a bridge)
        QuantileBridge("gy ~ gr + pmi", form="umidas")   # each month of the quarter separately (U-MIDAS)

    ``formula``: the quarterly series on the indicators (and quarterly series, lags of the left-hand side such as
    ``gy[-1]``); ``quantiles``: the quantiles estimated, which must include 0.05, 0.25, 0.75 and 0.95 (the skewed t
    is matched to them); ``form``: "bridge" (averages, or ``how``) or "umidas" (the months; indicators written as
    plain names); ``fill_lags``: the order of the AR models that complete the quarter; ``mask``: quarters left out of
    the estimation sample, as ``Bridge``'s.
    """

    formula: str
    quantiles: tuple[float, ...] = LEVELS
    form: Literal["bridge", "umidas"] = "bridge"
    how: str = "mean"
    fill_lags: int = 2
    mask: Any = None

    def __post_init__(self) -> None:
        levels = tuple(sorted(float(q) for q in self.quantiles))
        if any(not 0 < q < 1 for q in levels) or len(set(levels)) != len(levels):
            raise SpecificationError("quantiles are distinct probabilities between 0 and 1")
        if not all(m in levels for m in MATCHED):
            raise SpecificationError(f"the quantiles must include {', '.join(map(str, MATCHED))}, which the skewed t is matched to")
        object.__setattr__(self, "quantiles", levels)
        if self.form not in ("bridge", "umidas"):
            raise SpecificationError(f"form is 'bridge' or 'umidas', not {self.form!r}")

    def _bridge(self, q: float, high: Dataset) -> Bridge:
        from .estimation.quantile import Quantile

        if self.form == "bridge":
            return Bridge(self.formula, self.how, self.fill_lags, Quantile(q=q), self.mask)
        formula, indicators = self._months_formula(high)
        return _MonthsBridge(formula, self.how, self.fill_lags, Quantile(q=q), self.mask, indicators=indicators)

    def _months_formula(self, high: Dataset) -> tuple[str, tuple[str, ...]]:
        """The formula with each indicator's term replaced by its three months."""
        from .estimation import Equation

        eq = Equation(self.formula)
        terms, indicators = [], []
        for t in eq.terms:
            if t.label in high.names:
                indicators.append(t.label)
                terms.extend(f"{t.label}_m{k}" for k in (1, 2, 3))
                continue
            inside = [n for n in high.names if re.search(rf"(?<![\w.]){re.escape(n)}(?![\w])", t.label)]
            if inside:
                raise SpecificationError(f"U-MIDAS takes the indicators as plain names; {t.label!r} uses {', '.join(inside)}")
            terms.append(t.label)
        if not indicators:
            raise SpecificationError("the formula names no indicator of the monthly data")
        rhs = " + ".join(terms) + ("" if eq.intercept else " - 1")
        return f"{eq.require_dependent()} ~ {rhs}", tuple(indicators)

    @api("pymetrix:quantile_bridge.fit")
    def fit(self, low: Dataset, high: Dataset, span: Any = None) -> FittedQuantileBridge:
        """Each quantile's regression on the quarterly data and the indicators (complete quarters only)."""
        fits = {q: self._bridge(q, high).fit(low, high, span=span) for q in self.quantiles}
        return FittedQuantileBridge(self, fits)


# ---------------------------------------------------------------------------------------------
# the fit


@dataclass(frozen=True, eq=False)
class FittedQuantileBridge:
    """A quantile bridge equation estimated: one ``FittedBridge`` (quantile regression) per quantile."""

    spec: QuantileBridge
    fits: dict[float, FittedBridge] = field(repr=False)

    @property
    def variable(self) -> str:
        return next(iter(self.fits.values()))._label()

    @property
    def params(self) -> pd.DataFrame:
        """The coefficients: rows the terms, columns the quantiles."""
        return pd.DataFrame({q: pd.Series(f.params.values, index=list(f.params.names)) for q, f in self.fits.items()})

    @property
    def provenance(self) -> Any:
        return self.fits[0.5].provenance if 0.5 in self.fits else next(iter(self.fits.values())).provenance

    @api("pymetrix:fitted_quantile_bridge.nowcast_quantiles")
    def nowcast_quantiles(self, low: Dataset, high: Dataset, through: Any = None) -> QuantileNowcast:
        """Each quarter after the target's last figure through the indicators' latest quarter (or ``through``): its
        predicted quantiles (rearranged where they cross) and the skewed t matched to them."""
        predicted = pd.DataFrame({q: f.nowcast(low, high, through) for q, f in self.fits.items()})
        values = np.sort(predicted.to_numpy(float), axis=1)
        frame = pd.DataFrame(values, index=predicted.index, columns=list(self.spec.quantiles))
        idx = [self.spec.quantiles.index(m) for m in MATCHED]
        params, previous = [], None
        for row in values:
            previous = fit_skewt(MATCHED, row[idx], previous)
            params.append(previous)
        skew = pd.DataFrame(params, index=frame.index, columns=list(SKEWT))
        source = (f"quantile regressions ({self.spec.form}) at {', '.join(f'{q:g}' for q in self.spec.quantiles)}; "
                  f"missing months forecast by AR({self.spec.fill_lags})")
        from .nowcast import density_provenance

        return QuantileNowcast(self.variable, frame, skew, source,
                               density_provenance(self, source, None, quantiles=list(self.spec.quantiles),
                                                  matched="a skewed t at " + ", ".join(f"{q:g}" for q in MATCHED),
                                                  nowcast=next(iter(self.fits.values()))._historical(low, high, through)[2]))

    @api("pymetrix:fitted_quantile_bridge.nowcast")
    def nowcast(self, low: Dataset, high: Dataset, through: Any = None) -> pd.Series:
        """The median nowcast (the 0.5 quantile regression if estimated, else the skewed t's median)."""
        return self.nowcast_quantiles(low, high, through).median

    def summary(self) -> Table:
        frame = self.params
        cols = [f"q={q:g}" for q in frame.columns]
        rows = frame.to_numpy(float).tolist()
        first = next(iter(self.fits.values()))
        notes = [f"Quantile regressions of {self.variable} ({'months of the quarter, U-MIDAS' if self.spec.form == 'umidas' else 'quarterly averages of the indicators'}); "
                 f"missing months forecast by AR({self.spec.fill_lags})",
                 f"{int(first.equation.stats.get('nobs', 0)) if hasattr(first.equation, 'stats') else ''} quarters; standard errors in each "
                 "quantile's fit (fits[q].summary())"]
        return Table(cols, rows, index=list(frame.index), index_name="", title=f"Quantile bridge: {self.spec.formula}", notes=notes)

    def __repr__(self) -> str:
        return f"<FittedQuantileBridge {self.spec.formula!r}, {len(self.fits)} quantiles>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


# ---------------------------------------------------------------------------------------------
# the result


@dataclass(frozen=True, eq=False)
class QuantileNowcast:
    """Quantile nowcasts of each quarter and the skewed t matched to them.

        now.predicted           # quarter by quantile
        now.at_risk()           # growth at risk (5%), expected shortfall, median
        now.density("2025Q1")   # the skewed-t density on a grid
        now.scores(outturn)     # pinball loss at each quantile, CRPS, log score and PIT, once the figure is out
    """

    variable: str
    predicted: pd.DataFrame  # period by quantile level (rearranged)
    skewt: pd.DataFrame  # period by xi, omega, alpha, nu
    source: str = ""
    provenance: Any = field(default=None, repr=False)  # the model's, with how the quantiles were made

    @property
    def levels(self) -> tuple[float, ...]:
        return tuple(float(c) for c in self.predicted.columns)

    @property
    def median(self) -> pd.Series:
        """The median: the 0.5 quantile if estimated, else the skewed t's."""
        if 0.5 in self.levels:
            return self.predicted[0.5].rename(self.variable)
        return pd.Series([skewt_quantiles([0.5], *p)[0] for p in self.skewt.to_numpy()], index=self.skewt.index, name=self.variable)

    @property
    def knot_gap(self) -> pd.Series:
        """For each period, the largest distance between the skewed t's quantile and the fitted one at the four knots
        (0.05, 0.25, 0.75, 0.95): near zero when the four parameters match the four quantiles, as they usually do; larger
        when the quantiles have thinner tails than a normal (the degrees of freedom then reach their bound, 60)."""
        knots = list(MATCHED)
        gaps = [float(np.max(np.abs(skewt_quantiles(knots, *p) - self.predicted.loc[i, knots].to_numpy(float))))
                for i, p in zip(self.skewt.index, self.skewt.to_numpy())]
        return pd.Series(gaps, index=self.skewt.index, name="knot gap")

    def quantile(self, level: float) -> pd.Series:
        """The skewed t's ``level`` quantile for each period."""
        return pd.Series([skewt_quantiles([level], *p)[0] for p in self.skewt.to_numpy()], index=self.skewt.index, name=f"q{level:g}")

    def at_risk(self, level: float = 0.05) -> pd.DataFrame:
        """Growth at risk (the skewed t's ``level`` quantile), the expected shortfall below it and the median."""
        rows = [{"growth at risk": skewt_quantiles([level], *p)[0], "expected shortfall": skewt_shortfall(level, *p),
                 "median": skewt_quantiles([0.5], *p)[0]} for p in self.skewt.to_numpy()]
        return pd.DataFrame(rows, index=self.skewt.index)

    def density(self, period: Any = None, grid: Any = None) -> pd.Series:
        """The skewed-t density of one period (default: the last) on ``grid`` (default: 400 points over six scales)."""
        row = self.skewt.iloc[-1] if period is None else self.skewt.loc[pd.Period(str(period), freq=self.skewt.index.freq)]
        xi, omega, alpha, nu = row.to_numpy(float)
        x = np.linspace(xi - 6 * omega, xi + 6 * omega, 400) if grid is None else np.asarray(grid, float)
        return pd.Series(skewt_pdf(x, xi, omega, alpha, nu), index=pd.Index(x, name=self.variable), name="density")

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        """The quantiles, the skewed t's parameters, growth at risk and expected shortfall by period."""
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        q = self.predicted.copy()
        q.columns = [f"q{c:g}" for c in q.columns]
        return pd.concat([q, self.skewt, self.at_risk()[["growth at risk", "expected shortfall"]]], axis=1)

    def _outturn(self, outturn: Any) -> pd.Series:
        if isinstance(outturn, Mapping) and not isinstance(outturn, pd.Series):
            outturn = pd.Series(dict(outturn))
        if not isinstance(outturn, pd.Series):
            if len(self.predicted) != 1:
                raise SpecificationError("give the outturns as a Series by period: this nowcast has several periods")
            outturn = pd.Series([float(outturn)], index=self.predicted.index)
        index = self.predicted.index
        if isinstance(index, pd.PeriodIndex) and not isinstance(outturn.index, pd.PeriodIndex):
            outturn = outturn.set_axis(pd.PeriodIndex([pd.Period(str(i), freq=index.freq) for i in outturn.index]))
        y = outturn.astype(float).reindex(index).dropna()
        if y.empty:
            raise SpecificationError(f"no outturn for any period nowcast ({', '.join(map(str, index))})")
        return y

    def scores(self, outturn: Any) -> pd.DataFrame:
        """For each period with an outturn: the pinball loss at each quantile and their mean, and the skewed t's CRPS,
        log score and PIT."""
        y = self._outturn(outturn)
        frame = self.to_frame()
        rows = {p: {"outturn": float(v), **score_row(float(v), frame.loc[p], self.levels)} for p, v in y.items()}
        return pd.DataFrame.from_dict(rows, orient="index")

    def summary(self) -> Table:
        frame = self.to_frame()
        frame.index = frame.index.astype(str)
        return Table.from_frame(frame, title=f"Quantile nowcast of {self.variable}",
                                notes=[f"Skewed t (Azzalini and Capitanio) matched to the {', '.join(f'{q:g}' for q in MATCHED)} quantiles; "
                                       "growth at risk is its 5% quantile, expected shortfall its mean below it"]
                                + ([self.source] if self.source else []))

    def plot(self) -> Any:
        """The latest period's density, with a line at growth at risk (5%)."""
        from .figures import Figure, Line, Panel, Rule

        d = self.density()
        risk = float(self.at_risk().iloc[-1]["growth at risk"])
        layers = (Line(d, f"{self.skewt.index[-1]}"), Rule(risk, style="--", vertical=True))
        return Figure((Panel(layers, title=f"Nowcast density of {self.variable}, {self.skewt.index[-1]} (dashed: growth at risk, 5%)",
                             xlabel=self.variable),))

    def __repr__(self) -> str:
        return f"<QuantileNowcast {self.variable}: {len(self.predicted)} period(s), {len(self.levels)} quantiles>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()
