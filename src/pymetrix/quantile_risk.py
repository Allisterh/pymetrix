"""Any variable at risk: quantile projections of a future outcome on today's conditions, the predictive distribution
fitted to each period's quantiles, and the tail measures it gives (Adrian, Boyarchenko and Giannone 2019; López-Salido
and Loria 2020; Adrian, Grinberg, Liang and Malik 2018).

    gar = at_risk(data, "dlog(gdp)*400", ["nfci", "dlog(gdp)*400"], horizons=(1, 4))       # growth at risk
    gar.summary()                    # each horizon's quantile regressions: how conditions move each quantile
    gar.quantiles(4)                 # by period: the predicted 5%, 25%, 50%, 75% and 95% quantiles, four quarters out
    gar.at_risk(4); gar.plot()       # growth at risk (the 5% quantile) and expected shortfall, from the skewed t
    gar.risk(4)                      # both tails: at-risk quantiles, shortfall, longrise, downside and upside entropy
    gar.term_structure()             # the 5% quantile by horizon and period
    iar = at_risk(data, "pch(cpi, 4)", ["infl_lag4", "infl_lte", "gz"], horizons=(4,), tail="both",
                  restrictions="infl_lag4 + infl_lte = 1", bounds={"infl_lag4": (0, 1), "infl_lte": (0, 1)})
    iar.probability(4, below=1.0, above=3.0)          # P(inflation below 1%), P(above 3%), by period
    gar.backtest(data, ("2000Q1", "2019Q4"))          # out of sample, with each forecast's predictive distribution
    gar.scenario(shift={"nfci": 1.0}).change()        # conditions moved at the latest period: the tail less the baseline's

**Quantile projections.** For each horizon h and quantile q, the target, by ``future``: the outcome averaged over the
next h periods, (y_(t+1) + ... + y_(t+h)) / h ("average", Adrian, Boyarchenko and Giannone's); its value h periods
ahead ("point"); or its change, y_(t+h) - y_t ("change"), is regressed on the ``regressors`` at t by quantile
regression (Koenker and Bassett). Periods count on the calendar, so a target spanning a missing period is missing. The
predicted quantiles of each period are put in increasing order where they cross (Chernozhukov, Fernández-Val and
Galichon's rearrangement). ``restrictions`` and ``bounds`` hold linear equalities and boxes on the coefficients at
every quantile and horizon (Koenker and Ng 2005, as López-Salido and Loria impose them), by the exact linear programme.

**The predictive distribution.** Each period's predicted quantiles at the ``matched`` levels (by default every
estimated level but the median: 5%, 25%, 75% and 95% for Adrian, Boyarchenko and Giannone's set; 10%, 25%, 75% and 90%
for the IMF country tool's) are matched by least squares by the distribution ``fit``: Azzalini and Capitanio's skewed t
(location, scale, shape and degrees of freedom; the default), the skew normal, the normal, or the quantiles joined by a
monotone cubic with normal tails ("interpolated"). ``mode`` holds the distribution's mode at a value (a central
forecast) for chosen periods, as the IMF's country tool can.

**Tail measures** (``risk``), from each period's distribution, with the risk level p (5% by default): the lower and
upper at-risk quantiles Q(p) and Q(1 - p); expected shortfall, the mean below Q(p), and expected longrise, the mean
above Q(1 - p); downside and upside relative entropy, -int (log g - log f) f over the values below (above) the median
of g, where f is the period's distribution and g the unconditional one (the same fit to the target's quantiles with a
constant alone). ``probability`` gives the chance of falling below or rising above a threshold; ``moments`` the mean,
standard deviation, skewness and kurtosis; ``term_structure`` any measure by horizon. ``tail`` (lower, upper or both)
only sets which side ``at_risk`` and the figure show: the whole distribution is always kept.

**Bands.** ``bootstrap=Bootstrap("block", draws=999)`` (or ``"block"``) re-estimates every quantile regression on
moving blocks of the sample's rows, max(4, h) periods long unless ``block_length`` says otherwise (the overlapping
targets of h > 1 are correlated up to h - 1 periods); ``bands`` gives the predicted quantiles' bands, ``summary`` the
coefficients', and ``risk_bands`` the tail measures' for one period. ``bayes=True`` (or a ``BayesQuantile`` for its
draws, burn-in, chains, prior and seed) estimates each quantile regression as a Bayesian quantile regression instead
(the asymmetric Laplace likelihood, Kozumi and Kobayashi's Gibbs sampler): the coefficients are the posterior means and
the same bands come from the posterior draws, Bayesian under that working likelihood rather than a bootstrap.

**Panels** (a ``Dataset`` of kind "panel": countries by quarter, say), as Adrian, Grinberg, Liang and Malik (2018):
the coefficients are common, and each entity has its own intercept at each quantile, its fixed effect.
``fixed_effects="dummies"`` (the default) solves one linear programme with a dummy per entity (Koenker 2004 with no
penalty), so the effects differ by quantile: countries differ in tail risk as well as in mean. ``penalty`` > 0 adds
Koenker's L1 penalty, ``penalty * sum_i |a_i|``, shrinking the effects towards a common intercept (for panels short in
time). ``fixed_effects="canay"`` is Canay's (2011) two-step: each entity's effect from the within (mean) regression,
subtracted before a pooled quantile regression; it assumes the effects shift location alone, the same at every
quantile. The measures, quantiles, densities and bands are each entity's: ``entity=`` on each method (the first
entity by default), ``entity(name)`` for one entity's whole result, ``by_entity`` for a measure across entities, and
``fixed_effects(h)`` for the effects. The block bootstrap draws the same blocks of periods for every entity, keeping
the cross-section's correlation (Adrian, Grinberg, Liang and Malik's scheme).
"""

from __future__ import annotations

import bisect
import functools
import inspect
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from ._api import api
from ._calendar import calendar_grid
from .errors import SpecificationError
from .output import Table
from .stats.predictive import MATCHED, Predictive
from ._maturity import maturity

if TYPE_CHECKING:
    from .bootstrap import Bootstrap
    from .data import Dataset
    from .figures import Figure
    from .forecasting import Backtest

__all__ = ["AtRisk", "AtRiskBootstrap", "TailCalibration", "at_risk", "suggested_tail", "tail_calibration"]

FUTURES = ("average", "point", "change")
TAILS = ("lower", "upper", "both")
FITS = ("skewt", "skewnormal", "normal", "interpolated")
_NPARAMS = {"skewt": 4, "skewnormal": 3, "normal": 2, "interpolated": 4}
MEASURES = ("lower at risk", "expected shortfall", "upper at risk", "expected longrise", "median", "mean", "sd", "skewness",
            "kurtosis", "downside entropy", "upside entropy")
MIN_FORECASTS = 20  # fewer scored forecasts than this: too few to judge a tail's calibration (see tail_calibration)
_FIT_FLAG = 0.1  # the Fit view flags a period whose fitted quantiles miss by more than this share of its interquartile range


def suggested_tail(outcome: str) -> str:
    """The tail the At risk dialog suggests for an outcome, from its name: "both" for inflation and prices, "upper" for
    unemployment, "lower" otherwise (growth, credit, house prices, capital flows). Only a suggestion: a name can mislead."""
    import re

    text = outcome.lower()
    if re.search(r"infl|cpi|pce|hicp|deflator|price|prices|\bp\b", text) and not re.search(r"house|home|property|rppi|hpi", text):
        return "both"
    if re.search(r"unemp|urate|\bur\b|jobless", text):
        return "upper"
    return "lower"


def _future(y: pd.Series, h: int, future: str) -> pd.Series:
    """The target at each t for horizon h, counting calendar periods (a period absent is a gap)."""
    periods = pd.PeriodIndex(y.index)
    cal = y.reindex(calendar_grid(periods))
    if future == "average":
        out = sum(cal.shift(-k) for k in range(1, h + 1)) / h
    elif future == "point":
        out = cal.shift(-h)
    else:
        out = cal.shift(-h) - cal
    return out.reindex(y.index)


def _future_panel(y: pd.Series, h: int, future: str) -> pd.Series:
    """``_future`` within each entity of a series indexed by (entity, period)."""
    level = y.index.names[0]
    parts = {e: _future(s.droplevel(0), h, future) for e, s in y.groupby(level=level, sort=False)}
    out = pd.concat(parts, names=list(y.index.names))
    return out.reindex(y.index)


def _safe_names(regressors: Sequence[str]) -> list[str]:
    """The coefficient name of each regressor: itself when it is a plain name (so restrictions and bounds can use it),
    else x0, x1, ... by position."""
    out: list[str] = []
    plain = {r for r in regressors if r.isidentifier()}
    for i, r in enumerate(regressors):
        if r.isidentifier() and r not in ("future", "const") and r not in out:
            name = r
        else:
            name = f"x{i}"
            while name in out or name in plain:  # never a plain regressor's name (a series called x1)
                name += "_"
        out.append(name)
    return out


@dataclass(frozen=True, eq=False)
class _Coefficients:
    """A panel fit's coefficients, named as a FittedEquation's: the common ones, then each entity's intercept."""

    names: tuple[str, ...]
    values: np.ndarray


@dataclass(frozen=True, eq=False)
class _PanelFit:
    """One panel quantile regression of an at-risk model: its coefficients (common, then the effects), each entity's
    intercept, the check loss minimised and the rows used."""

    params: _Coefficients
    effects: pd.Series
    objective: float
    rows: pd.Index = field(repr=False)
    quantile: float = 0.5


def _per_entity(method: Callable[..., Any]) -> Callable[..., Any]:
    """A method of one entity's result: on a panel, ``entity=`` picks the entity (the first by default)."""

    @functools.wraps(method)
    def wrapper(self: AtRisk, *args: Any, entity: Any = None, **kwargs: Any) -> Any:
        if self.entities:
            return getattr(self.entity(entity), method.__name__)(*args, **kwargs)
        if entity is not None:
            raise SpecificationError("entity= is for an at-risk model of a panel; this one is of a time series")
        return method(self, *args, **kwargs)

    sig = inspect.signature(method)
    wrapper.__signature__ = sig.replace(parameters=[*sig.parameters.values(),  # type: ignore[attr-defined]
                                                    inspect.Parameter("entity", inspect.Parameter.KEYWORD_ONLY, default=None)])
    return wrapper


@dataclass(frozen=True, eq=False)
class AtRiskBootstrap:
    """Bootstrap draws of an at-risk model's quantile regressions: for each horizon, an array of draws x levels x
    coefficients; the regressors at each period (to rebuild the quantiles); and what the bootstrap did."""

    draws: dict[int, np.ndarray] = field(repr=False)
    design: dict[int, pd.DataFrame] = field(repr=False)  # horizon -> the regressors (with the constant) at each period predicted
    report: Any = None  # BootstrapReport
    coverage: float = 0.9
    source: str = "bootstrap"  # or "posterior": a Bayesian fit's posterior draws

    def __repr__(self) -> str:
        n = next(iter(self.draws.values())).shape[0] if self.draws else 0
        return f"<AtRiskBootstrap {n} draws, horizons {tuple(self.draws)}>"


@dataclass(frozen=True, eq=False)
class AtRisk:
    """Quantile projections of a future outcome, the predictive distribution fitted to each period's quantiles, and its
    tail measures (see ``pymetrix.quantile_risk``)."""

    dependent: str
    regressors: tuple[str, ...]
    horizons: tuple[int, ...]
    levels: tuple[float, ...]
    fits: dict[tuple[int, float], Any] = field(repr=False)  # (horizon, quantile) -> FittedEquation
    predicted: dict[int, pd.DataFrame] = field(repr=False)  # horizon -> period by quantile (rearranged)
    parameters: dict[int, pd.DataFrame] = field(repr=False)  # horizon -> period by the fitted distribution's parameters
    future: str = "average"
    tail: str = "lower"
    fit: str = "skewt"
    matched: tuple[float, ...] = MATCHED
    unconditional: dict[int, Predictive] = field(default_factory=dict, repr=False)  # horizon -> the fit with a constant alone
    modes: dict[str, dict[int, float]] = field(default_factory=dict, repr=False)  # period -> horizon -> the mode held
    restrictions: tuple[str, ...] = ()
    bounds: dict[str, tuple[Any, Any]] | None = None
    bootstrap: AtRiskBootstrap | None = field(default=None, repr=False)
    provenance: Any = field(default=None, repr=False)  # data, sample (every horizon's rows) and method
    entities: tuple[Any, ...] = ()  # a panel's entities (empty for a time series, and for one entity's result)
    effects_method: str | None = None  # a panel's fixed effects: "dummies" or "canay"
    penalty: float = 0.0  # Koenker's penalty on the dummies' coefficients
    entity_name: Any = None  # the entity of one entity's result (``entity``)
    design: pd.DataFrame | None = field(default=None, repr=False)  # the regressors at each predicted period (``contributions``)
    _cache: dict[Any, Any] = field(default_factory=dict, repr=False)

    stage = "forecast"
    plot_kinds: ClassVar[Mapping[str, str]] = {"distribution": "plot", "term_structure": "plot_term_structure"}

    # -- the distribution

    @property
    def label(self) -> str:
        """What the result measures, in words: "growth at risk" style, from the outcome and tail."""
        side = {"lower": "lower tail", "upper": "upper tail", "both": "both tails"}[self.tail]
        who = f", {self.entity_name}" if self.entity_name is not None else ""
        return f"{self.dependent} at risk ({side}{who})"

    # -- panels

    def entity(self, name: Any = None) -> AtRisk:
        """One entity's result from an at-risk model of a panel (the first entity by default): its quantiles,
        distributions, measures and bands, from the common coefficients and its own effects."""
        if not self.entities:
            raise SpecificationError("entity() is for an at-risk model of a panel; this one is of a time series")
        key = self.entities[0] if name is None else name
        if key not in self.entities:
            matches = [e for e in self.entities if str(e) == str(name)]
            if not matches:
                raise SpecificationError(f"no entity {name!r}; entities: {', '.join(map(str, self.entities))}")
            key = matches[0]
        cached = self._cache.get(("entity", key))
        if cached is not None:
            return cached
        boot = self.bootstrap
        if boot is not None:
            boot = replace(boot, design={h: d.xs(key, level=0) for h, d in boot.design.items()})
        view = replace(self, predicted={h: d.xs(key, level=0) for h, d in self.predicted.items()},
                       parameters={h: d.xs(key, level=0) for h, d in self.parameters.items()},
                       unconditional={h: self.unconditional[(key, h)] for h in self.horizons}, bootstrap=boot, entities=(),
                       entity_name=key, design=None if self.design is None else self.design.xs(key, level=0), _cache={})
        self._cache[("entity", key)] = view
        return view

    def fixed_effects(self, horizon: int | None = None) -> pd.DataFrame:
        """A panel's fixed effects at ``horizon`` (default: the longest): each entity's intercept by quantile."""
        if not self.entities and self.effects_method is None:
            raise SpecificationError("fixed effects are estimated for an at-risk model of a panel; this one is of a time series")
        h = self._h(horizon)
        out = pd.DataFrame({q: self.fits[(h, q)].effects for q in self.levels})
        out.columns.name = "quantile"
        return out

    def by_entity(self, horizon: int | None = None, measure: str = "at risk", level: float = 0.05) -> pd.DataFrame:
        """A measure (any of ``risk``'s or ``moments``' columns; "at risk": the tail's quantile) of every entity, by
        period: a column per entity."""
        if not self.entities:
            raise SpecificationError("by_entity is for an at-risk model of a panel; this one is of a time series")
        h = self._h(horizon)
        out = pd.concat({e: self.entity(e)._measure(h, measure, level) for e in self.entities}, axis=1)
        out.columns.name = "entity"
        return out

    def _h(self, horizon: int | None) -> int:
        h = self.horizons[-1] if horizon is None else int(horizon)
        if h not in self.horizons:
            raise SpecificationError(f"horizon {h} was not estimated; horizons: {', '.join(map(str, self.horizons))}")
        return h

    def _period(self, frame: pd.DataFrame, period: Any) -> Any:
        if period is None:
            return frame.index[-1]
        p = pd.Period(str(period), freq=frame.index.freq)
        if p not in frame.index:
            raise SpecificationError(f"{p} has no prediction (its regressors are missing); the periods are {frame.index[0]} to {frame.index[-1]}")
        return p

    @_per_entity
    def quantiles(self, horizon: int | None = None) -> pd.DataFrame:
        """The predicted quantiles by period (rearranged where they cross)."""
        return self.predicted[self._h(horizon)]

    def _predictive_row(self, h: int, i: int) -> Predictive:
        if self.fit == "interpolated":
            row = self.predicted[h].iloc[i]
            return Predictive("interpolated", (), tuple(self.levels), tuple(row.to_numpy(float)))
        return Predictive(self.fit, tuple(self.parameters[h].iloc[i].to_numpy(float)))

    @_per_entity
    def predictive(self, period: Any = None, horizon: int | None = None) -> Predictive:
        """The fitted predictive distribution of one period (default: the last) at ``horizon`` (default: the longest)."""
        h = self._h(horizon)
        p = self._period(self.predicted[h], period)
        return self._predictive_row(h, int(self.predicted[h].index.get_loc(p)))

    @_per_entity
    def predictives(self, horizon: int | None = None) -> pd.Series:
        """Every period's predictive distribution at ``horizon``."""
        h = self._h(horizon)
        return pd.Series([self._predictive_row(h, i) for i in range(len(self.predicted[h]))], index=self.predicted[h].index, name=h)

    @_per_entity
    def density(self, period: Any = None, horizon: int | None = None, grid: Any = None) -> pd.Series:
        """The fitted density for one period (default: the last), on ``grid`` (default: 400 points over its 0.1%-99.9% range)."""
        p = self.predictive(period, horizon)
        if grid is None:
            lo, hi = p.quantile(0.001), p.quantile(0.999)
            pad = 0.1 * (hi - lo)
            grid = np.linspace(lo - pad, hi + pad, 400)
        x = np.asarray(grid, float)
        return pd.Series(p.pdf(x), index=pd.Index(x, name=self.dependent), name="density")

    # -- measures

    def _measure(self, h: int, name: str, level: float) -> pd.Series:
        key = (h, name, float(level))
        if key in self._cache:
            return self._cache[key]
        dists = self.predictives(h)
        if name == "lower at risk":
            values = [d.quantile(level) for d in dists]
        elif name == "upper at risk":
            values = [d.quantile(1 - level) for d in dists]
        elif name == "median":
            values = [d.quantile(0.5) for d in dists]
        elif name == "expected shortfall":
            values = [d.shortfall(level) for d in dists]
        elif name == "expected longrise":
            values = [d.longrise(level) for d in dists]
        elif name in ("mean", "sd", "skewness", "kurtosis"):
            values = [d.moments()[name] for d in dists]
        elif name in ("downside entropy", "upside entropy"):
            g = self.unconditional[h]
            values = [_entropy(d, g, name.startswith("down")) for d in dists]
        elif name == "at risk":
            return self._measure(h, "upper at risk" if self.tail == "upper" else "lower at risk", level)
        else:
            raise SpecificationError(f"the measures are {', '.join(MEASURES)} (or 'at risk', the tail's quantile); got {name!r}")
        out = pd.Series(np.asarray(values, float), index=dists.index, name=name)
        self._cache[key] = out
        return out

    @_per_entity
    def risk(self, horizon: int | None = None, level: float = 0.05) -> pd.DataFrame:
        """Both tails by period: the median, the lower at-risk quantile (``level``) and the expected shortfall below it,
        the upper at-risk quantile (1 - ``level``) and the expected longrise above it, and the downside and upside
        relative entropy against the unconditional distribution."""
        h = self._h(horizon)
        names = ("median", "lower at risk", "expected shortfall", "upper at risk", "expected longrise", "downside entropy", "upside entropy")
        return pd.concat([self._measure(h, n, level) for n in names], axis=1)

    @_per_entity
    def at_risk(self, horizon: int | None = None, level: float = 0.05) -> pd.DataFrame:
        """The tail's measures by period: for the lower tail, the at-risk quantile (``level``), the expected shortfall
        below it and the median; for the upper, the 1 - ``level`` quantile, the expected longrise above it and the
        median; for both, all five."""
        h = self._h(horizon)
        if self.tail == "both":
            return pd.concat([self._measure(h, n, level) for n in ("lower at risk", "expected shortfall", "upper at risk",
                                                                    "expected longrise", "median")], axis=1)
        names = (("lower at risk", "expected shortfall") if self.tail == "lower" else ("upper at risk", "expected longrise"))
        out = pd.concat([self._measure(h, n, level) for n in (*names, "median")], axis=1)
        return out.rename(columns={names[0]: "at risk"})

    @_per_entity
    def probability(self, horizon: int | None = None, below: float | None = None, above: float | None = None) -> pd.DataFrame:
        """By period, the predictive probability that the target falls below ``below`` and rises above ``above``
        (López-Salido and Loria's downside and upside risks)."""
        if below is None and above is None:
            raise SpecificationError("give below=, above= or both: the thresholds whose probabilities are wanted")
        dists = self.predictives(horizon)
        cols = {}
        if below is not None:
            cols[f"P(< {below:g})"] = [d.cdf(float(below)) for d in dists]
        if above is not None:
            cols[f"P(> {above:g})"] = [1 - d.cdf(float(above)) for d in dists]
        return pd.DataFrame(cols, index=dists.index)

    @_per_entity
    def moments(self, horizon: int | None = None) -> pd.DataFrame:
        """The fitted distribution's mean, standard deviation, skewness and kurtosis (3 for a normal) by period."""
        h = self._h(horizon)
        return pd.concat([self._measure(h, n, 0.05) for n in ("mean", "sd", "skewness", "kurtosis")], axis=1)

    @_per_entity
    def term_structure(self, measure: str = "at risk", level: float = 0.05, period: Any = None) -> pd.DataFrame | pd.Series:
        """A measure (any of ``risk``'s or ``moments``' columns; "at risk": the tail's quantile) by period and horizon:
        a frame with a column for each horizon, or, for one ``period``, a series by horizon."""
        frame = pd.concat({h: self._measure(h, measure, level) for h in self.horizons}, axis=1)
        frame.columns.name = "horizon"
        if period is None:
            return frame
        return frame.loc[self._period(frame, period)].rename(f"{measure}, {period}")

    @_per_entity
    def knot_gap(self, horizon: int | None = None) -> pd.DataFrame:
        """For each period, the largest distance between the fitted distribution's quantile and the predicted one at the
        matched levels; ``flagged`` where it exceeds a tenth of the period's interquartile range (the fit misses)."""
        h = self._h(horizon)
        knots = list(self.matched)
        dists = self.predictives(h)
        pred = self.predicted[h]
        gaps = [float(np.max(np.abs(np.asarray(d.quantile(knots)) - pred.iloc[i][knots].to_numpy(float)))) for i, d in enumerate(dists)]
        iqr = [float(d.quantile(0.75) - d.quantile(0.25)) for d in dists]
        out = pd.DataFrame({"knot gap": gaps, "interquartile range": iqr}, index=pred.index)
        out["flagged"] = out["knot gap"] > _FIT_FLAG * out["interquartile range"]
        return out

    # -- bands

    def _need_bootstrap(self) -> AtRiskBootstrap:
        if self.bootstrap is None:
            raise SpecificationError("no bootstrap was run: give at_risk(..., bootstrap=Bootstrap('block', draws=999)) for bands "
                                     "(or bayes=True for posterior bands)")
        return self.bootstrap

    def _draw_quantiles(self, h: int) -> np.ndarray:
        """Each draw's predicted quantiles: draws x periods x levels, rearranged."""
        b = self._need_bootstrap()
        Z = b.design[h].to_numpy(float)
        return np.sort(np.einsum("pk,dlk->dpl", Z, b.draws[h]), axis=2)

    @_per_entity
    def bands(self, horizon: int | None = None, coverage: float | None = None) -> pd.DataFrame:
        """The predicted quantiles' bootstrap bands (percentile, ``coverage``, 90% by default) by period: columns
        (level, "lower" or "upper")."""
        h = self._h(horizon)
        cov = self._need_bootstrap().coverage if coverage is None else float(coverage)
        sims = self._draw_quantiles(h)
        lo, hi = np.nanquantile(sims, [(1 - cov) / 2, (1 + cov) / 2], axis=0)
        cols = pd.MultiIndex.from_product([list(self.levels), ["lower", "upper"]], names=["quantile", "band"])
        out = np.empty((sims.shape[1], 2 * len(self.levels)))
        out[:, 0::2], out[:, 1::2] = lo, hi
        return pd.DataFrame(out, index=self.predicted[h].index, columns=cols)

    def coefficient_bands(self, coverage: float | None = None) -> pd.DataFrame:
        """Each coefficient's estimate and bootstrap band by horizon and quantile."""
        b = self._need_bootstrap()
        cov = b.coverage if coverage is None else float(coverage)
        rows = []
        for h in self.horizons:
            lo, hi = np.nanquantile(b.draws[h], [(1 - cov) / 2, (1 + cov) / 2], axis=0)
            for i, q in enumerate(self.levels):
                fit = self.fits[(h, q)]
                for j, name in enumerate(self._shown_names()):
                    rows.append({"horizon": h, "quantile": q, "coefficient": name, "estimate": float(fit.params.values[j]),
                                 "lower": float(lo[i, j]), "upper": float(hi[i, j])})
        return pd.DataFrame(rows).set_index(["horizon", "quantile", "coefficient"])

    @_per_entity
    def risk_bands(self, horizon: int | None = None, period: Any = None, level: float = 0.05, coverage: float | None = None) -> pd.DataFrame:
        """The tail measures of one period (default: the last) with their bootstrap bands: the distribution refitted to
        each draw's quantiles (slow: one fit per draw)."""
        h = self._h(horizon)
        b = self._need_bootstrap()
        cov = b.coverage if coverage is None else float(coverage)
        p = self._period(self.predicted[h], period)
        i = int(self.predicted[h].index.get_loc(p))
        sims = self._draw_quantiles(h)[:, i, :]
        sims = sims[~np.isnan(sims).any(axis=1)]  # a panel draw without this entity's periods has no effect for it
        point = self._predictive_row(h, i)
        idx = [self.levels.index(m) for m in self.matched]
        names = ("lower at risk", "expected shortfall", "upper at risk", "expected longrise", "median")
        values = np.empty((len(sims), len(names)))
        start = point.params if self.fit != "interpolated" else None
        held = (self.modes.get(str(p)) or {}).get(h)  # each draw holds the mode the estimate holds
        for d, row in enumerate(sims):
            dist = (Predictive("interpolated", (), self.levels, tuple(row)) if self.fit == "interpolated"
                    else Predictive.fit(self.matched, row[idx], self.fit, start=start, mode=held))
            values[d] = [dist.quantile(level), dist.shortfall(level), dist.quantile(1 - level), dist.longrise(level), dist.quantile(0.5)]
        lo, hi = np.quantile(values, [(1 - cov) / 2, (1 + cov) / 2], axis=0)
        est = [point.quantile(level), point.shortfall(level), point.quantile(1 - level), point.longrise(level), point.quantile(0.5)]
        return pd.DataFrame({"estimate": est, "lower": lo, "upper": hi}, index=pd.Index(names, name=f"{p}, h={h}"))

    @_per_entity
    def contributions(self, horizon: int | None = None, quantile: float | None = None, centred: bool = False) -> pd.DataFrame:
        """What drives a predicted quantile (default: the tail's outermost level) at ``horizon``, period by period: each
        regressor's coefficient times its value, beta_j(q) x_j,t, beside the intercept (on a panel, the entity's
        effect); the columns sum to "quantile", the regression's prediction before rearrangement. ``centred`` measures
        each regressor from its mean over the periods shown, the intercept then holding the quantile at average
        conditions: the IMF's bars of which partition moves the tail."""
        h = self._h(horizon)
        q = (self.levels[-1] if self.tail == "upper" else self.levels[0]) if quantile is None else float(quantile)
        if q not in self.levels:
            raise SpecificationError(f"the {q:g} quantile was not estimated; quantiles: {', '.join(f'{v:g}' for v in self.levels)}")
        if self.design is None:
            raise SpecificationError("this result has no regressor values (it predates contributions): estimate it again")
        fit = self.fits[(h, q)]
        X = self.design.reindex(self.predicted[h].index)
        k = len(self.regressors)
        b = np.asarray(fit.params.values, float)
        if self.entity_name is not None:  # one entity of a panel: the common slopes and its effect
            first, slopes, label = float(fit.effects[self.entity_name]), b[:k], "effect"
        else:
            first, slopes, label = float(b[0]), b[1:k + 1], "constant"
        parts = X.to_numpy(float) * slopes
        if centred:
            means = np.nanmean(parts, axis=0)
            parts, first = parts - means, first + float(means.sum())
        out = pd.DataFrame(parts, index=X.index, columns=list(self.regressors))
        out.insert(0, "average conditions" if centred else label, first)
        out["quantile"] = out.sum(axis=1)
        out.columns.name = f"{q:g} quantile, h={h}"
        return out

    @_per_entity
    def plot_contributions(self, horizon: int | None = None, quantile: float | None = None) -> Figure:
        """Each regressor's contribution to the tail quantile, measured from its mean (stacked bars), and the quantile's
        distance from its value at average conditions (the line)."""
        from .figures import Bars, Figure, Line, Panel, Rule

        c = self.contributions(horizon, quantile, centred=True)
        base = c.iloc[:, 0]
        layers: list[Any] = [Bars(c[r], r, stacked=True) for r in self.regressors]
        layers += [Line(c["quantile"] - base, "quantile minus average conditions"), Rule(0.0)]
        who = f" ({self.entity_name})" if self.entity_name is not None else ""
        return Figure((Panel(tuple(layers), title=f"What moves the {c.columns.name.split(',')[0]} of {self.dependent}{who}, "
                                                  f"{c.columns.name.split('h=')[-1]} periods ahead"),))

    # -- tables and figures

    def _shown_names(self) -> list[str]:
        names = list(next(iter(self.fits.values())).params.names)
        safe = _safe_names(self.regressors)
        back = dict(zip(safe, self.regressors))
        return [back.get(n, n) for n in names]

    def summary(self) -> Table:
        cols, rows = [], []
        for h in self.horizons:
            for q in self.levels:
                cols.append(f"h={h} q={q:g}")
        names = self._shown_names()
        if self.effects_method is not None:
            names = names[: len(self.regressors)]
        for i in range(len(names)):
            rows.append([float(self.fits[(h, q)].params.values[i]) for h in self.horizons for q in self.levels])
        target = {"average": "averaged over the next h periods", "point": "h periods ahead", "change": "changed over the next h periods"}[self.future]
        notes = [f"Quantile regressions of {self.dependent} {target} on {', '.join(self.regressors)} at t; "
                 f"the predictive distribution: {_FIT_WORDS[self.fit]} matched to the {', '.join(f'{q:g}' for q in self.matched)} quantiles."]
        if self.effects_method is not None:
            how = ("Canay's two-step: each entity's mean effect removed, then a pooled quantile regression"
                   if self.effects_method == "canay" else
                   (f"a dummy per entity, with Koenker's penalty {self.penalty:g} on their coefficients" if self.penalty
                    else "a dummy per entity (one linear programme)"))
            n = len(self.entities) if self.entities else "its"
            notes.append(f"Panel of {n} entities, common coefficients; fixed effects by {how}: fixed_effects(h) gives them.")
        if self.restrictions or self.bounds:
            held = [*self.restrictions, *(f"{lo} <= {n} <= {hi}" for n, (lo, hi) in (self.bounds or {}).items())]
            notes.append(f"Constrained at every quantile and horizon: {'; '.join(held)} (exact linear programme).")
        if self.bootstrap is not None:
            b = self.bootstrap
            cb = self.coefficient_bands()
            for i, n in enumerate(names):
                rows.append([f"[{cb.loc[(h, q, n), 'lower']:.3g}, {cb.loc[(h, q, n), 'upper']:.3g}]" for h in self.horizons for q in self.levels])
            names = names + [f"{n} ({b.coverage:.0%} band)" for n in names]
            notes.append(b.report.line if b.report is not None else
                         f"Posterior bands: {next(iter(b.draws.values())).shape[0]} draws of the Bayesian quantile regressions "
                         "(asymmetric Laplace working likelihood)." if b.source == "posterior" else "Bootstrap bands.")
        elif self.effects_method is not None:
            notes.append("A panel's quantile regressions have no standard errors here: a block bootstrap (bootstrap=), drawing "
                         "the same periods for every entity, gives bands.")
        else:
            notes.append("Robust (kernel) standard errors are in each fit; for h > 1 the overlapping targets make them too narrow: "
                         "a block bootstrap (bootstrap=) gives honest bands.")
        title = f"At risk: quantile projections of {self.dependent}" + (", panel" if self.effects_method else "")
        return Table(cols, rows, index=names, index_name="", title=title, notes=tuple(notes))

    def plot(self, entity: Any = None) -> Figure:
        """The longest horizon's predicted quantiles with the at-risk quantile, and the latest density; for a panel, one
        entity's (``entity``), or, with no entity given, every entity's at-risk quantile (the first twelve)."""
        from .figures import Band, Figure, Line, Panel

        if self.entities:
            if entity is not None:
                return self.entity(entity).plot()
            h = self._h(None)
            frame = self.by_entity(h)
            lines = tuple(Line(frame[e].dropna(), str(e)) for e in list(frame.columns)[:12])
            side = "upper" if self.tail == "upper" else "lower"
            return Figure((Panel(lines, title=f"{self.dependent} at risk ({side} 5% quantile), {h} periods ahead, by entity"),))
        if entity is not None:
            raise SpecificationError("entity= is for an at-risk model of a panel; this one is of a time series")
        h = self._h(None)
        q = self.quantiles(h)
        layers: list[Any] = [Band(q[self.levels[0]], q[self.levels[-1]], f"{self.levels[0]:.0%}-{self.levels[-1]:.0%}"),
                             Line(q[0.5] if 0.5 in q else self._measure(h, "median", 0.05), "median")]
        if self.tail in ("lower", "both"):
            layers.append(Line(self._measure(h, "lower at risk", 0.05), "lower at risk (5%)"))
        if self.tail in ("upper", "both"):
            layers.append(Line(self._measure(h, "upper at risk", 0.05), "upper at risk (95%)"))
        who = f" ({self.entity_name})" if self.entity_name is not None else ""
        first = Panel(tuple(layers), title=f"Predicted distribution of {self.dependent}{who}, {h} periods ahead")
        d = self.density(horizon=h)
        second = Panel((Line(d, f"{self.predicted[h].index[-1]}"),), title="The latest predictive density", xlabel=self.dependent)
        return Figure((first, second))

    @_per_entity
    def plot_term_structure(self, measure: str = "at risk", level: float = 0.05) -> Figure:
        """The measure by horizon at the latest period."""
        from .figures import Figure, Line, Panel

        s = self.term_structure(measure, level, period=str(self.predicted[self.horizons[-1]].index[-1]))
        s.index = pd.Index(list(s.index), name="horizon")
        return Figure((Panel((Line(s.astype(float), measure),), title=f"Term structure: {measure}, {s.name.split(', ')[-1]}", xlabel="horizon"),))

    def plot_data(self, kind: str | None = None, **options: Any) -> Any:
        """The numbers a chart draws, unrounded (``pymetrix.plot_data``): ``"distribution"`` (``plot``: the outer
        quantiles' band, the median, the at-risk quantiles and the latest density) or ``"term_structure"``
        (``measure=``, ``level=``). Each quantile's level is in ``series["quantile"]``."""
        from .chart_data import plot_data

        return plot_data(self, kind, **options)

    def _plot_meta(self, kind: str, measure: str = "at risk", level: float = 0.05, **_: Any) -> dict[str, Any]:
        from .chart_data import units_of

        units = units_of(self.provenance, self.dependent)
        h = self._h(None)
        target = {"average": f"{self.dependent} averaged over the next {{h}} periods", "point": f"{self.dependent} {{h}} periods ahead",
                  "change": f"the change in {self.dependent} over the next {{h}} periods"}[self.future]
        if kind == "term_structure":
            return {"units": units, "roles": {measure: measure}, "transformations": f"{measure} ({level:g}) of " + target.format(h="h")}
        band = f"{self.levels[0]:.0%}-{self.levels[-1]:.0%}"
        density = str(self.predicted[h].index[-1])
        return {"units": {density: "density", "*": units},
                "roles": {"median": "median", "lower at risk (5%)": "at risk", "upper at risk (95%)": "at risk", density: "density"},
                "quantiles": {f"{band} lower": self.levels[0], f"{band} upper": self.levels[-1], "median": 0.5,
                              "lower at risk (5%)": 0.05, "upper at risk (95%)": 0.95},
                "transformations": {density: f"predictive density ({self.fit}) of " + target.format(h=h),
                                    "*": "predicted quantiles of " + target.format(h=h)}}

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        if self.entities:
            return self.by_entity()
        return self.at_risk()

    def __repr__(self) -> str:
        panel = f", panel of {len(self.entities)} ({self.effects_method})" if self.entities else ""
        who = f", {self.entity_name}" if self.entity_name is not None else ""
        return f"<AtRisk {self.dependent}{who}, {self.tail} tail, horizons {self.horizons}, {self.fit}{panel}>"

    # -- scenarios

    @api("pymetrix:at_risk.scenario")
    @_per_entity
    def scenario(self, shift: Mapping[str, Any] | None = None, scale: Mapping[str, Any] | None = None,
                 set: Mapping[str, Any] | None = None, period: Any = None, horizons: Sequence[int] | None = None,  # noqa: A002
                 mode: Any = None, draws: int | None = None, covariance: Any = None, seed: int = 0, below: float | None = 0.0,
                 above: float | None = None, name: str = "scenario") -> Any:
        """The predictive distributions at ``period`` (default: the latest) with the conditions moved and the
        coefficients held: each regressor becomes (``set`` or its value) * (1 + ``scale``) + ``shift`` (``scale`` is
        the IMF tool's X(1 + s)); ``covariance`` and ``draws`` add correlated shocks, pooled as a mixture; ``mode``
        holds the refitted distribution's mode. Returns a ``ScenarioDensity``: its ``risk``, ``change`` (less the
        baseline), ``probability`` and ``plot``. See ``pymetrix.risk_scenarios``."""
        from .risk_scenarios import run_scenario

        return run_scenario(self, name, shift, scale, set, period, horizons, mode, draws, covariance, seed, below, above)

    @api("pymetrix:at_risk.scenarios")
    def scenarios(self, scenarios: Mapping[str, Mapping[str, Any]], baseline: str | None = None, entity: Any = None, **common: Any) -> Any:
        """Several scenarios at once ({name: {"shift": {...}, ...}}), ``common`` arguments (period, horizons, draws,
        covariance, below, ...) applying to each, into a ``ScenarioSet`` compared with a scenario named "baseline" (the
        conditions as they are, added when none is given): ``impact``, ``deviations``, ``plot_densities`` and the
        policy brief read it. On a panel, ``entity`` picks the entity (the first by default)."""
        from .risk_scenarios import run_scenarios

        if self.entities:
            return self.entity(entity).scenarios(scenarios, baseline, **common)
        if entity is not None:
            raise SpecificationError("entity= is for an at-risk model of a panel; this one is of a time series")
        return run_scenarios(self, scenarios, baseline, **common)

    # -- calibration

    @api("pymetrix:at_risk.calibration")
    def calibration(self, horizon: int | None = None, level: float = 0.05, tail: str | None = None,
                    backtest: Backtest | None = None, *, fit_tolerance: float = _FIT_FLAG, coverage: float = 0.95,
                    min_forecasts: int = MIN_FORECASTS) -> TailCalibration:
        """How often the outcome fell beyond the ``tail``'s at-risk quantile at ``horizon`` (default: the longest):
        below the ``level`` quantile for the lower tail, above the 1 - ``level`` quantile for the upper (``tail`` None:
        this model's own tail, the lower one for "both"). Out of sample from ``backtest`` (this model's ``backtest``),
        or, without one, in sample: the predicted quantiles of the periods estimated on against their own targets, which
        quantile regression fits to about ``level`` by construction, so read them as a check of the fit, not of the
        forecasts. ``fit_tolerance`` (a share of the interquartile range), ``coverage`` (of the hit rate's interval) and
        ``min_forecasts`` (the fewest scored forecasts to judge calibration on) are ``tail_calibration``'s; see it for
        what the result holds."""
        h = self._h(horizon)
        side = _side(tail if tail is not None else self.tail)
        target = _target_words(self.dependent, self.future, h)
        if backtest is not None:
            return tail_calibration(backtest, h, level, side, variable=self.dependent, target=target,
                                    fit_tolerance=fit_tolerance, coverage=coverage, min_forecasts=min_forecasts)
        if self.entities:
            raise SpecificationError("in-sample calibration is of one entity's model: calibration(...) on entity(name)")
        rows = self.fits[(h, self.levels[0])].resid.index
        y = (self.fits[(h, self.levels[0])].fitted + self.fits[(h, self.levels[0])].resid).reindex(rows)
        raw = np.column_stack([self.fits[(h, q)].fitted.reindex(rows).to_numpy(float) for q in self.levels])
        pred = self.predicted[h].reindex(pd.PeriodIndex([pd.Period(str(r), freq=self.predicted[h].index.freq) for r in rows]))
        gaps = self.knot_gap(h).reindex(pred.index) if self.fit != "interpolated" else None
        index = pred.index
        errors = pd.DataFrame({"origin": [str(p) for p in index], "target": [str(p + h) for p in index], "horizon": h,
                               "variable": self.dependent, "actual": y.to_numpy(float)})
        for j, q in enumerate(self.levels):
            errors[f"q{q:g}"] = pred[q].to_numpy(float)
        errors["crossed"] = (np.diff(raw, axis=1) < 0).any(axis=1)
        if gaps is not None:
            errors["knot gap"], errors["interquartile range"] = gaps["knot gap"].to_numpy(float), gaps["interquartile range"].to_numpy(float)
        errors["predictive"] = [self._predictive_row(h, self.predicted[h].index.get_loc(p)) for p in index]
        errors["effective sample"] = len(index)
        from .forecasting import Backtest

        inside = Backtest(errors, f"at risk in sample: {self.dependent}", self.provenance)
        return tail_calibration(inside, h, level, side, variable=self.dependent, target=target, source="in sample",
                                fit_tolerance=fit_tolerance, coverage=coverage, min_forecasts=min_forecasts)

    # -- out of sample

    @api("pymetrix:at_risk.backtest")
    def backtest(self, data: Dataset, origins: Any, window: int | None = None, horizons: Sequence[int] | None = None,
                 label: str = "", *, min_obs: int | None = None, vintages: Any = None, outcomes: Any = None) -> Backtest:
        """Pseudo out-of-sample forecasts: at each origin from ``origins[0]`` to ``origins[1]``, every quantile regression
        is re-estimated on the targets known by then (expanding, or the last ``window`` of them), and the distribution
        fitted to the origin's predicted quantiles is scored against what happened (its CRPS, log score and PIT). The
        forecast is the distribution's median. Returns a ``Backtest``: its ``density_accuracy``, ``pit``, ``berkowitz``,
        ``losses("crps")`` and comparisons apply, and its rows keep each forecast's ``predictive`` distribution and its
        quantiles, from which tail coverage follows (the 5% quantile's hits are the PITs below 0.05).

        Each row keeps the target's definition (``future``: point, average or change), the outcome it is scored against
        (``outcome``) and the number of targets the origin's regressions were estimated on (``effective sample``).
        ``min_obs``: the fewest known targets an origin's regressions are estimated on (None: the number of
        coefficients plus 5, as before). An origin with fewer, or without its regressors, makes no forecast; it is
        listed in the result's ``exclusions`` with the reason ("too little history", with the targets available and
        required, or "regressors missing") and counted in the provenance's dropped rows, so that no forecast is a
        silent gap.

        ``vintages``: the outcome's vintages (a ``VintageTable`` of the model's dependent variable as it is modelled,
        or a mapping of it to one), and ``outcomes`` the release each target is computed from, as in
        ``ForecastStore.errors``: ``"first"``, ``"latest"`` (the default with vintages) or a fixed maturity ``k``. The
        forecasts are the same whichever is chosen (the regressions are estimated on ``data``); only the outcome they
        are scored against changes. A target whose chosen release is not in the vintages has no outcome: it is left
        unscored and said so, never scored against a later release."""
        if self.entities or self.effects_method is not None:
            raise SpecificationError("the backtest is of an at-risk model of a time series; for a panel, backtest one "
                                     "entity's series with at_risk on it alone")
        return _backtest(self, data, origins, window, horizons, label, min_obs=min_obs, vintages=vintages, outcomes=outcomes)

    @api("pymetrix:at_risk.benchmark")
    def benchmark(self, data: Dataset, origins: Any, kind: str = "garch", horizons: Sequence[int] | None = None,
                  window: int | None = None, draws: int | None = None, seed: int = 0, label: str = "", **options: Any) -> Backtest:
        """The same target, predictors and horizons forecast by a benchmark model, backtested as ``backtest`` does (the
        origins, an expanding or rolling ``window``), each forecast's predictive distribution kept (``Empirical``) and
        scored: compare the two with ``backtest(...).compare(benchmark, variable, horizon, loss="quantile", tau=0.05)``
        (the tail), ``loss="crps"`` or ``density_accuracy``.

        ``kind``: ``"garch"``, the location-scale regression of the target on the predictors with GARCH errors
        (``arch``, ``garch``, ``asym`` GJR terms, ``dist`` "skewt" (Hansen's), "t", "normal" or "ged"; ``draws`` 2,000
        simulated errors), ``"bvar-sv"``, a VAR in the target variable and the predictors with stochastic volatility
        (``lags``, 2; ``draws`` 1,000 kept and ``burn`` 500 Gibbs sweeps; ``per_draw`` paths each; the prior's
        ``tightness``, ``decay``, ``own_mean``, ``kw``), whose predictive distribution comes from simulated paths, or
        ``"historical"``, the expanding (or rolling) empirical quantiles of the target's own known past, no predictors
        (``min_obs``, ``vintages`` and ``outcomes`` as ``backtest``'s): the unconditional reading to compare the
        conditional tail with by ``calibration(h, backtest=...)``. See ``pymetrix.risk_benchmarks``."""
        from .risk_benchmarks import benchmark

        return benchmark(self, data, origins, kind, horizons, window, draws, seed, label, **options)


_FIT_WORDS = {"skewt": "Azzalini and Capitanio's skewed t", "skewnormal": "the skew normal", "normal": "the normal",
              "interpolated": "a monotone cubic through the quantiles, with normal tails"}


def _scalar_density(d: Predictive) -> Callable[[float], float]:
    """``d``'s density at one point, its constants worked out once: quadrature calls it thousands of times, and
    ``Predictive.pdf`` converts arrays and picks the kind at each call."""
    from scipy.special import gammaln, ndtr, stdtr

    root = math.sqrt(2 * math.pi)
    if d.kind == "normal":
        mean, sd = d.params
        return lambda y: math.exp(-0.5 * ((y - mean) / sd) ** 2) / (sd * root)
    if d.kind == "skewnormal":
        xi, omega, alpha = d.params
        scale = 2 / omega / root

        def skewnormal(y: float) -> float:
            z = (y - xi) / omega
            return scale * math.exp(-0.5 * z * z) * float(ndtr(alpha * z))

        return skewnormal
    if d.kind == "skewt":
        xi, omega, alpha, nu = d.params
        const = float(gammaln((nu + 1) / 2) - gammaln(nu / 2)) - 0.5 * math.log(nu * math.pi)
        scale, power = 2 / omega, (nu + 1) / 2

        def skewt(y: float) -> float:
            z = (y - xi) / omega
            t = alpha * z * math.sqrt((nu + 1) / (nu + z * z))
            return scale * math.exp(const - power * math.log1p(z * z / nu)) * float(stdtr(nu + 1, t))

        return skewt
    from .stats.predictive import _pchip

    (m0, s0), (m1, s1) = d._tails()
    q0, q1 = d.values[0], d.values[-1]
    _, slope, grid, at = _pchip(tuple(d.levels), tuple(d.values))
    knots, pieces = slope.x.tolist(), slope.c.T.tolist()  # the quantile function's slope: a polynomial on each piece

    def interpolated(y: float) -> float:
        if y < q0:
            return math.exp(-0.5 * ((y - m0) / s0) ** 2) / (s0 * root)
        if y > q1:
            return math.exp(-0.5 * ((y - m1) / s1) ** 2) / (s1 * root)
        tau = float(np.interp(y, at, grid))
        i = min(max(bisect.bisect_right(knots, tau) - 1, 0), len(pieces) - 1)
        dx, value = tau - knots[i], 0.0
        for c in pieces[i]:
            value = value * dx + c
        return 1.0 / max(value, 1e-300)

    return interpolated


def _entropy(f: Predictive, g: Predictive, downside: bool) -> float:
    """-int (log g - log f) f over the values below (above) the median of g."""
    from scipy import integrate

    m = g.quantile(0.5)
    f_pdf, g_pdf = _scalar_density(f), _scalar_density(g)

    def integrand(y: float) -> float:
        fy = max(f_pdf(y), 1e-300)
        gy = max(g_pdf(y), 1e-300)
        return (math.log(gy) - math.log(fy)) * fy

    lo, hi = f.quantile(1e-10), f.quantile(1 - 1e-10)
    a, b = (min(lo, m), m) if downside else (m, max(hi, m))
    if a >= b:
        return 0.0
    # the interpolated fit's density has kinks at its quantiles (where the spline meets the normal tails): break the
    # integral there, which quad otherwise searches for at length (a minute for 80 periods, with warnings)
    knots = sorted({float(v) for d in (f, g) if d.kind == "interpolated" for v in d.values if a < v < b})
    return float(-integrate.quad(integrand, a, b, limit=200, points=knots or None)[0])


def _fit_distribution(levels: tuple[float, ...], matched: tuple[float, ...], rows: np.ndarray, fit: str,
                      modes: Mapping[int, float]) -> tuple[np.ndarray, list[str]]:
    """Each row's distribution parameters (rows x parameters), warm-started from the row before."""
    idx = [levels.index(m) for m in matched]
    params, previous = [], None
    names: list[str] = []
    for i, row in enumerate(rows):
        if fit == "interpolated":
            continue
        dist = Predictive.fit(matched, row[idx], fit, start=previous, mode=modes.get(i))
        previous = None if i in modes else dist.params
        params.append(dist.params)
        names = list(dist.names)
    if fit == "interpolated":
        return np.empty((len(rows), 0)), names
    return np.asarray(params, float), names


def _mode_rows(mode: Any, index: pd.PeriodIndex, h: int) -> dict[int, float]:
    """The rows whose mode is held at horizon h: ``mode`` maps a period (or "latest") to a value, or to {horizon: value}."""
    if mode is None:
        return {}
    if not isinstance(mode, Mapping):
        raise SpecificationError("mode is a mapping of period (or 'latest') to the mode's value, or to {horizon: value}")
    out = {}
    for key, value in mode.items():
        p = index[-1] if str(key) == "latest" else pd.Period(str(key), freq=index.freq)
        if p not in index:
            raise SpecificationError(f"mode is given for {p}, which has no prediction")
        if isinstance(value, Mapping):
            if h not in {int(k) for k in value}:
                continue
            value = {int(k): v for k, v in value.items()}[h]
        out[int(index.get_loc(p))] = float(value)
    return out


@maturity("beta")
@api("pymetrix:at_risk")
def at_risk(data: Dataset, outcome: str, regressors: Sequence[str], horizons: Sequence[int] = (1, 4),
            quantiles: Sequence[float] = (0.05, 0.25, 0.5, 0.75, 0.95), future: str = "average", tail: str = "lower",
            fit: str = "skewt", matched: Sequence[float] | None = None, restrictions: str | Sequence[str] = (),
            bounds: Mapping[str, tuple[Any, Any]] | None = None, mode: Any = None, bootstrap: Bootstrap | str | None = None,
            span: Any = None, fixed_effects: str = "dummies", penalty: float = 0.0, workers: int = 1, bayes: Any = None) -> AtRisk:
    """Quantile projections of ``outcome`` (its average over each horizon, its value h ahead, or its change: ``future``)
    on ``regressors`` at t, and the distribution ``fit`` matched to each period's predicted quantiles at ``matched``
    (default: every level but the median); ``tail`` lower, upper or both sets which side ``at_risk`` and the figure show.
    ``restrictions`` (e.g. "a + b = 1") and ``bounds`` ({name: (lower, upper)}) constrain the coefficients, which are
    named by the regressors (x0, x1, ... for one that is an expression). ``mode`` holds the distribution's mode for
    chosen periods ({period or "latest": value}). ``bootstrap`` ("block", or a ``Bootstrap``; 999 draws by default) adds
    bands. On a panel, the coefficients are common and each entity has its own intercept at each quantile:
    ``fixed_effects`` "dummies" (one dummy per entity; ``penalty`` > 0 shrinks them, Koenker 2004) or "canay" (Canay's
    two-step); ``workers`` > 1 fits the horizons' (on a panel, each entity's) distributions in that many processes (the
    same numbers). ``bayes`` (True, or a ``BayesQuantile`` whose settings are used at every level) estimates the
    quantile regressions by Bayesian quantile regression, and the bands come from the posterior draws. See ``pymetrix.quantile_risk``."""
    from ._capture import fit_provenance, names_in
    from .data import Dataset as _D
    from .estimation import Equation
    from .estimation.quantile import Quantile

    regressors = [regressors] if isinstance(regressors, str) else list(regressors)
    if not regressors:
        raise SpecificationError("give at least one regressor: the conditions at t that move the quantiles")
    horizons = tuple(dict.fromkeys(int(h) for h in horizons))
    levels = tuple(sorted({float(q) for q in quantiles}))
    if future not in FUTURES:
        raise SpecificationError(f"future is one of {', '.join(FUTURES)}; got {future!r}")
    if tail not in TAILS:
        raise SpecificationError(f"tail is one of {', '.join(TAILS)}; got {tail!r}")
    if fit not in FITS:
        raise SpecificationError(f"fit is one of {', '.join(FITS)}; got {fit!r}")
    if not levels or min(levels) <= 0 or max(levels) >= 1:
        raise SpecificationError("the quantiles are between 0 and 1")
    matched = tuple(sorted(float(m) for m in matched)) if matched is not None else tuple(q for q in levels if q != 0.5)
    if fit == "interpolated":
        matched = levels
    missing = [m for m in matched if m not in levels]
    if missing:
        raise SpecificationError(f"the matched levels {', '.join(f'{m:g}' for m in missing)} are not among the quantiles estimated")
    need = _NPARAMS[fit] - (1 if mode is not None and fit != "interpolated" else 0)
    if len(matched) < need:
        raise SpecificationError(f"{_FIT_WORDS[fit]} needs at least {need} matched quantiles; got {len(matched)}"
                                 + (" (the median is left out by default: give matched=)" if 0.5 in levels else ""))
    if data.time_axis is None or data.kind not in ("time_series", "panel"):
        raise SpecificationError("at_risk needs time series, or a panel of entities over time")
    panel = data.kind == "panel"
    from .estimation.quantile import PANEL_EFFECTS

    if fixed_effects not in PANEL_EFFECTS:
        raise SpecificationError(f"fixed_effects is one of {', '.join(PANEL_EFFECTS)}; got {fixed_effects!r}")
    penalty = float(penalty or 0.0)
    if penalty < 0:
        raise SpecificationError("penalty is 0 or more")
    if not panel and (penalty or fixed_effects != "dummies"):
        raise SpecificationError("fixed_effects and penalty are for a panel; the data are a time series")
    if panel and penalty and fixed_effects == "canay":
        raise SpecificationError("penalty shrinks the dummies' coefficients; Canay's two-step has no dummies")
    if panel and mode is not None:
        raise SpecificationError("mode= is for an at-risk model of a time series")
    if not horizons or min(horizons) < 1:
        raise SpecificationError("horizons are at least 1 period")
    restrictions = (restrictions,) if isinstance(restrictions, str) else tuple(restrictions or ())
    bounds = {str(k): (v[0], v[1]) for k, v in dict(bounds).items()} if bounds else None
    safe = _safe_names(regressors)
    if bounds and panel and "const" in bounds:
        raise SpecificationError("on a panel the intercepts are the fixed effects: bounds are for the common coefficients")
    if bounds:
        unknown = [k for k in bounds if k not in safe and k != "const"]
        if unknown:
            raise SpecificationError(f"bounds name {', '.join(unknown)}, which are not coefficients; they are const, {', '.join(safe)}")
    exact = bool(restrictions or bounds)
    template = _bayes_template(bayes)
    if template is not None and (panel or exact or bootstrap is not None):
        raise SpecificationError("bayes= is for an at-risk model of a time series without restrictions, bounds or a bootstrap "
                                 "(its bands come from the posterior)")
    if panel:
        return _panel_at_risk(data, outcome, regressors, safe, horizons, levels, future, tail, fit, matched, restrictions,
                              bounds, bootstrap, span, fixed_effects, penalty, workers)
    method_args = {"restrictions": restrictions, "bounds": bounds, "solver": "highs"} if exact else {}

    y = data.eval(outcome)
    X = pd.DataFrame({s: data.eval(p) for s, p in zip(safe, regressors)})
    full = X.dropna()
    Z = np.column_stack([np.ones(len(full)), full.to_numpy(float)])
    fits, predicted, params, uncond, modes_used = {}, {}, {}, {}, {}
    jobs: list[tuple[Any, tuple[Any, ...]]] = []  # each horizon's distributions: one chain, warm-started along the periods
    for h in horizons:
        ahead = _future(y, h, future)
        frame = pd.concat([ahead.rename("future"), X], axis=1)
        work = _D.from_frame(frame.dropna())
        eq = Equation(f"future ~ {' + '.join(safe)}")
        pred = {}
        for q in levels:
            f = eq.fit(work, span=span, method=Quantile(q=q, **method_args) if template is None else replace(template, q=q))
            fits[(h, q)] = f
            pred[q] = Z @ f.params.values
        P = np.sort(np.column_stack([pred[q] for q in levels]), axis=1)
        predicted[h] = pd.DataFrame(P, index=full.index, columns=list(levels))
        rows_mode = _mode_rows(mode, pd.PeriodIndex(full.index), h)
        for i, v in rows_mode.items():
            modes_used.setdefault(str(full.index[i]), {})[h] = v
        jobs.append((_fit_distribution, (levels, matched, P, fit, rows_mode)))
        # the unconditional distribution: the same fit to the target's quantiles with a constant alone (its sample quantiles)
        from .estimation.quantile import quantile_lp

        target_rows = fits[(h, levels[0])].resid.index
        yt = ahead.reindex(target_rows).to_numpy(float)
        uq = np.sort([quantile_lp(yt, np.ones((len(yt), 1)), q)[0][0] for q in levels])
        idx = [levels.index(m) for m in matched]
        uncond[h] = (Predictive("interpolated", (), levels, tuple(uq)) if fit == "interpolated"
                     else Predictive.fit(matched, uq[idx], fit))

    fitted = None
    # the horizons' chains are independent: the same numbers either way (the normal and interpolated fits take no time)
    if workers and int(workers) > 1 and len(jobs) > 1 and fit in ("skewt", "skewnormal"):
        from ._processes import run_in_pool

        fitted = run_in_pool(jobs, int(workers), what="distribution fit")
    if fitted is None:
        fitted = [func(*args) for func, args in jobs]
    for h, (values, names) in zip(horizons, fitted):
        params[h] = pd.DataFrame(values, index=full.index, columns=names or None)

    boot = None
    if bootstrap is not None:
        boot = _bootstrap(fits, levels, horizons, full, safe, exact, bootstrap)
    elif template is not None:
        boot = _posterior(fits, levels, horizons, full)
    used = pd.Index([])
    samples = {}
    for h in horizons:
        rows = fits[(h, levels[0])].resid.index
        used = used.union(rows)
        samples[str(h)] = f"{rows[0]} to {rows[-1]}" if len(rows) else "none"
    method = {"type": "at risk: quantile projections and fitted predictive distributions",
              "target": {"average": "the outcome averaged over the next h periods", "point": "the outcome h periods ahead",
                         "change": "the outcome's change over the next h periods"}[future],
              "projections": "quantile regressions at each horizon" + (" (exact linear programme, constrained)" if exact else
                                                                        " (Bayesian: asymmetric Laplace, Gibbs sampler; posterior means)" if template is not None
                                                                        else " (statsmodels QuantReg)"),
              "distribution": f"{_FIT_WORDS[fit]} matched to the {', '.join(f'{q:g}' for q in matched)} quantiles",
              "tail": tail, "samples by horizon": samples}
    if modes_used:
        method["modes held"] = modes_used
    if boot is not None and boot.report is not None:
        method["bootstrap"] = boot.report.to_dict()
    spec = {"type": "at risk", "outcome": outcome, "regressors": regressors, "horizons": list(horizons), "quantiles": list(levels),
            "future": future, "tail": tail, "fit": fit, "matched": list(matched)}
    if template is not None:
        spec["bayes"] = {"draws": template.draws, "burn": template.burn, "chains": template.chains, "prior_sd": template.prior_sd,
                         "seed": template.seed}
    if restrictions:
        spec["restrictions"] = list(restrictions)
    if bounds:
        spec["bounds"] = {k: list(v) for k, v in bounds.items()}
    prov = fit_provenance(spec, data, names_in(data, outcome, *regressors), used, method, span=span,
                          seed=boot.report.seed if boot is not None and boot.report is not None else template.seed if template is not None else None,
                          wraps="pymetrix.at_risk")
    return AtRisk(outcome, tuple(regressors), horizons, levels, fits, predicted, params, future, tail, fit, matched, uncond,
                  modes_used, restrictions, bounds, boot, prov, design=full)


def _panel_at_risk(data: Dataset, outcome: str, regressors: list[str], safe: list[str], horizons: tuple[int, ...],
                   levels: tuple[float, ...], future: str, tail: str, fit: str, matched: tuple[float, ...],
                   restrictions: tuple[str, ...], bounds: dict[str, tuple[Any, Any]] | None, bootstrap: Any, span: Any,
                   fixed_effects: str, penalty: float, workers: int = 1) -> AtRisk:
    """``at_risk`` on a panel: common coefficients and each entity's intercept at each quantile."""
    from ._capture import fit_provenance, names_in
    from .estimation.quantile import canay_effects, panel_quantile_lp, quantile_lp
    from .estimation.restrictions import linear_restrictions
    from .progress import check, report

    keep = pd.Series(data.sample_mask(span), index=data.frame.index) if span is not None else None
    y = data.eval(outcome)
    X = pd.DataFrame({s: data.eval(r) for s, r in zip(safe, regressors)})
    order = [data.entity_axes[0].name, data.time_axis.name]  # type: ignore[union-attr]
    if list(X.index.names) != order:
        y, X = y.reorder_levels(order).sort_index(), X.reorder_levels(order).sort_index()
        if keep is not None:
            keep = keep.reorder_levels(order).sort_index()
    full = X.dropna()
    entities = tuple(dict.fromkeys(full.index.get_level_values(0)))
    if len(entities) < 2:
        raise SpecificationError("a panel at-risk model needs at least two entities with the regressors observed")
    code = {e: i for i, e in enumerate(entities)}
    N, k = len(entities), len(safe)
    R = r = None
    if restrictions:
        R, r, _ = linear_restrictions(list(restrictions), safe)
    box = [(bounds or {}).get(n, (None, None)) for n in safe]
    box_or_none = box if bounds else None
    fits: dict[tuple[int, float], _PanelFit] = {}
    predicted, params, uncond = {}, {}, {}
    names: list[str] = []
    chunks: list[np.ndarray] = []
    g_full = np.array([code[e] for e in full.index.get_level_values(0)])
    X_full = full.to_numpy(float)
    problems = []
    for h in horizons:
        ahead = _future_panel(y, h, future)
        frame = pd.concat([ahead.rename("future"), X], axis=1).dropna()
        if keep is not None:
            frame = frame[keep.reindex(frame.index).fillna(False).to_numpy(bool)]
        frame = frame[frame.index.get_level_values(0).isin(entities)]
        counts = frame.groupby(level=0, sort=False).size()
        short = [str(e) for e in entities if counts.get(e, 0) < k + 3]
        if short:
            raise SpecificationError(f"at horizon {h}, {', '.join(short)} {'has' if len(short) == 1 else 'have'} too few targets "
                                     f"(at least {k + 3}) to estimate {'its' if len(short) == 1 else 'their'} fixed effects")
        g = np.array([code[e] for e in frame.index.get_level_values(0)])
        Xe, ye = frame[safe].to_numpy(float), frame["future"].to_numpy(float)
        shift = canay_effects(ye, Xe, g) if fixed_effects == "canay" else None
        pred = []
        for q in levels:
            b, a, obj = panel_quantile_lp(ye, Xe, g, q, fixed_effects, penalty, R, r, box_or_none, shift=shift, n_groups=N)
            fits[(h, q)] = _PanelFit(_Coefficients((*safe, *(f"effect: {e}" for e in entities)), np.r_[b, a]),
                                     pd.Series(a, index=pd.Index(entities, name=order[0]), name=q), obj, frame.index, q)
            pred.append(X_full @ b + a[g_full])
        P = np.sort(np.column_stack(pred), axis=1)
        predicted[h] = pd.DataFrame(P, index=full.index, columns=list(levels))
        chunks.append(P)
        idx = [levels.index(m) for m in matched]
        for e in entities:  # each entity's unconditional distribution: its targets' quantiles
            ye_e = ye[g == code[e]]
            uq = np.sort([quantile_lp(ye_e, np.ones((len(ye_e), 1)), q)[0][0] for q in levels])
            uncond[(e, h)] = (Predictive("interpolated", (), levels, tuple(uq)) if fit == "interpolated"
                              else Predictive.fit(matched, uq[idx], fit))
        times = pd.factorize(frame.index.get_level_values(1), sort=True)[0]
        problems.append((ye, Xe, g, times, max(4, h)))

    # each entity's distributions, warm-started along its own periods: one chain per horizon and entity
    rows_of = {e: np.flatnonzero(g_full == code[e]) for e in entities}
    jobs = [(_fit_distribution, (levels, matched, P[rows_of[e]], fit, {})) for P in chunks for e in entities]
    fitted = None
    if workers and int(workers) > 1 and len(jobs) > 1:
        from ._processes import run_in_pool

        fitted = run_in_pool(jobs, int(workers), what="distribution fit")
    if fitted is None:
        fitted = []
        for i, (func, args) in enumerate(jobs):
            report(i / len(jobs), f"fitting the distributions: chain {i + 1} of {len(jobs)}")
            fitted.append(func(*args))
            check()
    for j, h in enumerate(horizons):
        part = fitted[j * N:(j + 1) * N]
        names = next((n for _, n in part if n), [])
        params[h] = pd.DataFrame(np.vstack([v for v, _ in part]), index=full.index, columns=names or None)

    boot = None
    if bootstrap is not None:
        boot = _panel_bootstrap(problems, levels, horizons, full, safe, entities, g_full, fixed_effects, penalty, R, r,
                                box_or_none, bootstrap)
    used = pd.Index([])
    samples = {}
    for h in horizons:
        rows = fits[(h, levels[0])].rows
        used = used.union(rows)
        periods = rows.get_level_values(1)
        samples[str(h)] = f"{periods.min()} to {periods.max()}, {len(rows)} rows" if len(rows) else "none"
    how = {"dummies": "a dummy per entity in one linear programme (Koenker 2004" + (f", L1 penalty {penalty:g})" if penalty else ", no penalty)"),
           "canay": "Canay's (2011) two-step: within-regression effects removed, then pooled quantile regressions"}[fixed_effects]
    method = {"type": "at risk on a panel: quantile projections with fixed effects and fitted predictive distributions",
              "target": {"average": "the outcome averaged over the next h periods", "point": "the outcome h periods ahead",
                         "change": "the outcome's change over the next h periods"}[future],
              "projections": "panel quantile regressions at each horizon, common coefficients (exact linear programme, HiGHS)",
              "fixed effects": how, "entities": [str(e) for e in entities],
              "distribution": f"{_FIT_WORDS[fit]} matched to the {', '.join(f'{q:g}' for q in matched)} quantiles",
              "tail": tail, "samples by horizon": samples}
    if fixed_effects == "canay":
        method["assumes"] = "the fixed effects shift location alone: the same at every quantile"
    if boot is not None and boot.report is not None:
        method["bootstrap"] = boot.report.to_dict()
    spec = {"type": "at risk", "outcome": outcome, "regressors": regressors, "horizons": list(horizons), "quantiles": list(levels),
            "future": future, "tail": tail, "fit": fit, "matched": list(matched), "fixed_effects": fixed_effects}
    if penalty:
        spec["penalty"] = penalty
    if restrictions:
        spec["restrictions"] = list(restrictions)
    if bounds:
        spec["bounds"] = {k: list(v) for k, v in bounds.items()}
    prov = fit_provenance(spec, data, names_in(data, outcome, *regressors), used, method, span=span,
                          seed=boot.report.seed if boot is not None and boot.report is not None else None, wraps="pymetrix.at_risk")
    return AtRisk(outcome, tuple(regressors), horizons, levels, fits, predicted, params, future, tail, fit, matched, uncond,
                  {}, restrictions, bounds, boot, prov, entities, fixed_effects, penalty, design=full)


def _panel_bootstrap(problems: list[tuple[Any, ...]], levels: tuple[float, ...], horizons: tuple[int, ...], full: pd.DataFrame,
                     safe: list[str], entities: tuple[Any, ...], g_full: np.ndarray, fixed_effects: str, penalty: float,
                     R: Any, r: Any, box: Any, bootstrap: Any) -> AtRiskBootstrap:
    """The block bootstrap of a panel: the same blocks of periods for every entity."""
    from .bootstrap import QuantileProblem, quantile_draws, resolve

    setting = resolve(bootstrap, 999, 0, "block")
    if setting is None:
        raise SpecificationError("the bootstrap needs at least one draw")
    N = len(entities)
    qp = [QuantileProblem(ye, Xe, levels, True, R, r, tuple(box) if box is not None else None, block_length=L,
                          groups=g, times=times, fixed_effects=fixed_effects, penalty=penalty, n_groups=N)
          for ye, Xe, g, times, L in problems]
    kept, report = quantile_draws(qp, setting)
    draws = {h: np.stack([kd[j] for kd in kept]) for j, h in enumerate(horizons)}
    cols = [*safe, *(f"effect: {e}" for e in entities)]
    Z = np.column_stack([full.to_numpy(float), np.eye(N)[g_full]])
    design = {h: pd.DataFrame(Z, index=full.index, columns=cols) for h in horizons}
    return AtRiskBootstrap(draws, design, report, 0.9)


def _bayes_template(bayes: Any) -> Any:
    """The ``BayesQuantile`` whose settings every level's fit uses: None for no Bayesian fit."""
    from .estimation.bayes_quantile import BayesQuantile

    if bayes is None or bayes is False:
        return None
    if bayes is True:
        return BayesQuantile()
    if isinstance(bayes, BayesQuantile):
        return bayes
    raise SpecificationError(f"bayes is True or a BayesQuantile; got {bayes!r}")


def _posterior(fits: Mapping[tuple[int, float], Any], levels: tuple[float, ...], horizons: tuple[int, ...],
               full: pd.DataFrame) -> AtRiskBootstrap:
    """The posterior draws of each horizon's quantile regressions, as a bootstrap's draws are kept (draws x levels x
    coefficients), so the bands follow from them alike: at most 1,000, evenly spaced through the chains (``risk_bands``
    fits a distribution to each). The levels' posteriors are separate: draw d of one level is paired with draw d of the
    others."""
    draws, design = {}, {}
    for h in horizons:
        names = list(fits[(h, levels[0])].params.names)
        every = np.stack([fits[(h, q)].draws[names].to_numpy(float) for q in levels], axis=1)
        keep = np.unique(np.linspace(0, len(every) - 1, min(len(every), 1000)).round().astype(int))  # risk_bands fits each
        draws[h] = every[keep]
        design[h] = pd.DataFrame(np.column_stack([np.ones(len(full)), full.to_numpy(float)]), index=full.index, columns=names)
    return AtRiskBootstrap(draws, design, None, 0.9, source="posterior")


def _bootstrap(fits: Mapping[tuple[int, float], Any], levels: tuple[float, ...], horizons: tuple[int, ...], full: pd.DataFrame,
               safe: Sequence[str], exact: bool, bootstrap: Any) -> AtRiskBootstrap:
    from .bootstrap import QuantileProblem, quantile_draws, resolve
    from .estimation.restrictions import linear_restrictions

    setting = resolve(bootstrap, 999, 0, "block")
    if setting is None:
        raise SpecificationError("the bootstrap needs at least one draw")
    first = fits[(horizons[0], levels[0])]
    names = list(first.params.names)
    R = r = None
    box = None
    if exact:
        method = first.method
        if method.restrictions:
            R, r, _ = linear_restrictions(list(method.restrictions), names)
        box = tuple((method.bounds or {}).get(n, (None, None)) for n in names)
    problems, design = [], {}
    for h in horizons:
        f = fits[(h, levels[0])]
        Xh = f.design.to_numpy(float)
        yh = (f.fitted + f.resid).to_numpy(float)
        problems.append(QuantileProblem(yh, Xh, levels, exact, R, r, box, block_length=max(4, h)))
        design[h] = pd.DataFrame(np.column_stack([np.ones(len(full)), full.to_numpy(float)]), index=full.index, columns=names)
    kept, report = quantile_draws(problems, setting)
    draws = {h: np.stack([k[j] for k in kept]) for j, h in enumerate(horizons)}
    return AtRiskBootstrap(draws, design, report, 0.9)


def _min_obs(min_obs: int | None, default: int, least: int) -> int:
    """The fewest known targets an origin is estimated on: ``default`` when None, never below ``least``."""
    if min_obs is None:
        return default
    if isinstance(min_obs, bool) or int(min_obs) != min_obs or int(min_obs) < least:
        raise SpecificationError(f"min_obs is a whole number, at least {least} (one more than the coefficients estimated); "
                                 f"got {min_obs!r}")
    return int(min_obs)


def _outcome_targets(dependent: str, future: str, hs: Sequence[int], futures: Mapping[int, pd.Series], vintages: Any,
                     outcomes: Any, freq: Any) -> dict[str, Any]:
    """What a backtest's targets are scored against: the targets computed from ``data`` (no ``vintages``), or from each
    period's chosen release of the outcome's vintages (``forecasting._outcome_choice``), never another release."""
    if vintages is None:
        if outcomes is not None:
            raise SpecificationError("choose a release (outcomes=) only with the outcome's vintages: give vintages= (a "
                                     "VintageTable of the dependent variable, or a mapping of it to one)")
        return {"actual": dict(futures), "text": "data as given", "missing": "no outcome yet", "record": None, "dates": None}
    from .forecasting import _outcome_choice

    chosen = _outcome_choice(dependent, vintages, outcomes)
    values = chosen["values"]
    index = pd.PeriodIndex(values.index)
    if index.freqstr != pd.PeriodIndex([], freq=freq).freqstr:
        raise SpecificationError(f"the vintages of {dependent} are by {index.freqstr}, the data by {freq}")
    values = pd.Series(values.to_numpy(float), index=index)
    return {"actual": {h: _future(values, h, future) for h in hs}, "text": chosen["text"], "missing": chosen["missing"],
            "record": chosen["record"], "dates": chosen["dates"]}


def _exclusion_rows(exclusions: list[dict[str, Any]], waiting: pd.DataFrame, missing: str) -> dict[str, Any] | None:
    """The provenance's dropped rows: origins that made no forecast and forecasts with no outcome, each with its reason."""
    rows = [[f"origin {x['origin']}, h={x['horizon']}", x["reason"]] for x in exclusions]
    rows += [[f"{r.variable} at {r.target} from {r.origin}", missing] for r in waiting.itertuples()]
    if not rows:
        return None
    by_reason: dict[str, int] = {}
    for _, why in rows:
        by_reason[why] = by_reason.get(why, 0) + 1
    out: dict[str, Any] = {"by_reason": by_reason, "rows": rows[:50]}
    if len(rows) > 50:
        out["more"] = len(rows) - 50
    return out


def _backtest(model: AtRisk, data: Dataset, origins: Any, window: int | None, horizons: Sequence[int] | None, label: str,
              *, min_obs: int | None = None, vintages: Any = None, outcomes: Any = None) -> Backtest:
    """See ``AtRisk.backtest``."""
    from ._capture import data_fingerprint
    from ._version import __version__
    from .estimation.quantile import quantile_lp
    from .estimation.restrictions import linear_restrictions
    from .forecasting import Backtest, _density_row
    from .metadata import Provenance
    from .progress import check, report

    hs = tuple(int(h) for h in (horizons or model.horizons))
    if not isinstance(origins, (tuple, list)) or len(origins) != 2:
        raise SpecificationError("origins is (first, last): the periods the forecasts are made from")
    y = data.eval(model.dependent)
    safe = _safe_names(model.regressors)
    X = pd.DataFrame({s: data.eval(p) for s, p in zip(safe, model.regressors)})
    index = pd.PeriodIndex(X.index)
    first, last = (pd.Period(str(o), freq=index.freq) for o in origins)
    points = [p for p in index if first <= p <= last]
    if not points:
        raise SpecificationError(f"no period of the data lies between {first} and {last}")
    if window is not None and int(window) < 10:
        raise SpecificationError("a rolling window is at least 10 periods")
    names = ["const", *safe]
    need = _min_obs(min_obs, len(names) + 5, len(names) + 1)
    exact = bool(model.restrictions or model.bounds)
    R = r = box = None
    if exact:
        if model.restrictions:
            R, r, _ = linear_restrictions(list(model.restrictions), names)
        box = [(model.bounds or {}).get(n, (None, None)) for n in names]
    import warnings

    from statsmodels.regression.quantile_regression import QuantReg

    idx = [model.levels.index(m) for m in model.matched]
    rows, samples, exclusions = [], {}, []
    futures = {h: _future(y, h, model.future) for h in hs}
    scored = _outcome_targets(model.dependent, model.future, hs, futures, vintages, outcomes, index.freq)
    first_fit = model.fits[(model.horizons[0], model.levels[0])]
    bayes = first_fit.method if getattr(first_fit.method, "kind", "") == "bayes" else None
    if bayes is not None:
        from ._random import generator
        from .estimation.bayes_quantile import ald_gibbs

        rng = generator(bayes.seed)
    total = len(points) * len(hs)
    k = 0
    for o in points:
        if o not in X.index or X.loc[o].isna().any():
            exclusions += [{"origin": str(o), "horizon": h, "reason": "regressors missing", "available": None,
                            "required": need} for h in hs]
            continue
        x0 = np.r_[1.0, X.loc[o].to_numpy(float)]
        for h in hs:
            report(k / total, f"origin {o}, horizon {h}")
            k += 1
            frame = pd.concat([futures[h].rename("future"), X], axis=1).dropna()
            known = frame.index <= o - h  # the targets of t end at t + h: known at the origin
            frame = frame[known]
            if window is not None:
                frame = frame.iloc[-int(window):]
            if len(frame) < need:
                exclusions.append({"origin": str(o), "horizon": h, "reason": "too little history", "available": len(frame),
                                   "required": need})
                continue
            Xe = np.column_stack([np.ones(len(frame)), frame[safe].to_numpy(float)])
            ye = frame["future"].to_numpy(float)
            qs = []
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for q in model.levels:
                    if bayes is not None:  # the posterior mean, one chain
                        beta = ald_gibbs(ye, Xe, q, bayes.draws, bayes.burn, rng, B0=bayes.prior_sd**2 * np.eye(Xe.shape[1]))[0].mean(axis=0)
                    else:
                        beta = quantile_lp(ye, Xe, q, R, r, box)[0] if exact else np.asarray(QuantReg(ye, Xe).fit(q=q).params, float)
                    qs.append(float(x0 @ beta))
            crossed = bool(np.any(np.diff(qs) < 0))  # the regressions' quantiles crossed: rearranged below
            qs = np.sort(qs)
            dist = (Predictive("interpolated", (), model.levels, tuple(qs)) if model.fit == "interpolated"
                    else Predictive.fit(model.matched, qs[idx], model.fit))
            target = o + h
            outcome = scored["actual"][h]
            actual = float(outcome.get(o, np.nan)) if o in outcome.index else np.nan
            median = dist.quantile(0.5)
            sd = dist.moments()["sd"]
            row = {"origin": str(o), "target": target, "horizon": h, "variable": model.dependent, "forecast": median,
                   "actual": actual, "error": actual - median, "sd": sd}
            row.update(_density_row(actual, median, sd, None, dist))
            row.update({f"q{q:g}": v for q, v in zip(model.levels, qs)})
            row["crossed"] = crossed
            if model.fit != "interpolated":  # how far the fitted distribution misses the quantiles it was matched to
                row["knot gap"] = float(np.max(np.abs(np.asarray(dist.quantile(list(model.matched))) - qs[idx])))
                row["interquartile range"] = float(dist.quantile(0.75) - dist.quantile(0.25))
            row["predictive"] = dist
            row.update({"future": model.future, "outcome": scored["text"], "effective sample": len(frame)})
            rows.append(row)
            samples[f"{o}, h={h}"] = (str(frame.index[0]), str(frame.index[-1]), len(frame))
        check()
    if not rows:
        most = max((x["available"] or 0 for x in exclusions), default=0)
        raise SpecificationError(f"no origin had enough known targets to re-estimate on: {need} needed (min_obs), "
                                 f"at most {most} known")
    errors = pd.DataFrame(rows)
    waiting = errors[errors["actual"].isna()]
    spec = {"what": "AtRisk", "origins": [str(points[0]), str(points[-1])], "horizon": max(hs), "real time": False,
            "target": _target_words(model.dependent, model.future, None),
            "window": f"rolling, {int(window)} periods" if window else "expanding", "future": model.future,
            "distribution": model.fit, "forecast": "the predictive distribution's median",
            "outturn": f"the target ({model.future}) computed from the data given" if vintages is None else
                       f"the target ({model.future}) computed from the {scored['text']} of the vintages of {model.dependent}",
            "estimation samples": samples, "min_obs": need, "exclusions": exclusions}
    if vintages is not None:
        spec["outcomes"] = scored["text"]
    prov = Provenance(data_vintages={}, spec=spec, method={"type": "pseudo out-of-sample backtest of an at-risk model",
                                                           "re-estimates": "every quantile regression at each origin and horizon"
                                                                           + (" (Bayesian: the posterior mean of one chain)" if bayes is not None else "")},
                      sample=(str(points[0]), str(points[-1])), nobs=len(errors) - len(waiting), dropped=len(waiting) + len(exclusions),
                      package_version=__version__, data_fingerprint=data_fingerprint(data, []),
                      dropped_rows=_exclusion_rows(exclusions, waiting, scored["missing"]),
                      vintage_request={"outcomes": scored["record"]} if scored["record"] is not None else None)
    return Backtest(errors, label or f"at risk: {model.dependent}", prov)


# -- tail calibration --------------------------------------------------------------------------------------------------


def _check_min_forecasts(min_forecasts: Any) -> int:
    if isinstance(min_forecasts, bool) or int(min_forecasts) != min_forecasts or int(min_forecasts) < 1:
        raise SpecificationError(f"min_forecasts is a whole number, 1 or more; got {min_forecasts!r}")
    return int(min_forecasts)


def _evidence(n: int, min_forecasts: int) -> str:
    """"sufficient" when ``n`` scored forecasts are enough to judge a tail's calibration, else "insufficient"."""
    return "sufficient" if int(n) >= int(min_forecasts) else "insufficient"


def _exact_interval(hits: int, n: int, coverage: float) -> tuple[float, float]:
    """Clopper and Pearson's exact interval of a binomial share (``scipy.stats.binomtest``)."""
    from scipy.stats import binomtest

    ci = binomtest(int(hits), int(n)).proportion_ci(confidence_level=float(coverage), method="exact")
    return float(ci.low), float(ci.high)


def _interval_z(coverage: float) -> float:
    """The normal quantile of a two-sided interval of ``coverage``: 1.96, the conventional value, for 95%."""
    if coverage == 0.95:
        return 1.96
    from scipy import stats

    return float(stats.norm.ppf(0.5 + coverage / 2))


def _side(tail: str) -> str:
    if tail not in TAILS:
        raise SpecificationError(f"tail is one of {', '.join(TAILS)}; got {tail!r}")
    return "upper" if tail == "upper" else "lower"


def _target_words(dependent: str, future: str, h: int | None) -> str:
    n = "h" if h is None else str(h)
    return {"average": f"{dependent} averaged over the next {n} periods (average)", "point": f"{dependent} {n} periods ahead (point)",
            "change": f"the change in {dependent} over the next {n} periods (change)"}[future]


@dataclass(frozen=True, eq=False)
class TailCalibration:
    """Whether a tail quantile forecast is calibrated: ``rows`` (each forecast's origin, target period, outcome,
    quantile, ``hit``, quantile loss, whether the regressions' quantiles ``crossed`` and were rearranged, and whether
    the fitted distribution missed its quantiles, ``fit flagged``, its horizon and ``effective sample``), ``stats`` (the
    hits, hit rate and its overlap-aware interval, Kupiec's test, the mean quantile loss, counts of crossings, flagged
    fits and origins ``excluded`` for too little evidence, the smallest and largest effective sample) and ``target``
    (what was forecast: the variable, the target's definition, horizon, tail, level, quantile, where the outcome came
    from and its vintage). Colour bands, thresholds and overrides are the client's (see ``tail_calibration``)."""

    rows: pd.DataFrame
    stats: dict[str, Any]
    target: dict[str, Any]
    provenance: Any = None

    plot_kinds: ClassVar[Mapping[str, str]] = {"calibration": "plot"}

    def summary(self) -> Table:
        t = self.target
        notes = [f"Target: {t['definition']}; horizon {t['horizon']}; outcome: {t['outcome']}",
                 f"A hit: the outcome {'below' if t['tail'] == 'lower' else 'above'} the {t['quantile']:g} quantile "
                 f"({t['quantile from']}); expected rate {t['level']:g}",
                 (f"Interval ({self.stats.get('interval coverage', 0.95):.0%}): Clopper and Pearson's exact binomial interval "
                  "(the hits taken as independent), since the normal one is not valid here; Kupiec's test takes the hits as independent"
                  if str(self.stats.get("interval", "")).startswith("Clopper") else
                  f"Interval ({self.stats.get('interval coverage', 0.95):.0%}): the hit rate plus and minus "
                  f"{self.stats.get('interval z', 1.96):.4g} Newey-West standard errors with {self.stats['overlap lags']} lag(s) "
                  "(forecasts h periods ahead overlap); Kupiec's test takes the hits as independent")]
        if self.stats.get("evidence") == "insufficient":
            notes.insert(0, f"Too few forecasts to judge calibration, not a pass: {self.stats['observations']} scored, fewer than "
                            f"{self.stats['min forecasts']} (min_forecasts); Kupiec's test is shown but has little power")
        if self.stats.get("excluded"):
            notes.append(f"{self.stats['excluded']} origin(s) made no forecast at this horizon ("
                         + ", ".join(f"{k}: {v}" for k, v in self.target.get("exclusions", {}).items())
                         + "): too little evidence, not a low-risk reading")
        if self.stats.get("smallest effective sample") is not None:
            notes.append(f"Effective estimation sample: {self.stats['smallest effective sample']} to "
                         f"{self.stats['largest effective sample']} targets")
        if self.stats["crossed"]:
            notes.append(f"{self.stats['crossed']} forecast(s) had crossing quantiles, put in order (rearranged)")
        if self.stats["fit flagged"]:
            notes.append(f"{self.stats['fit flagged']} forecast(s) whose fitted distribution misses its quantiles by more than "
                         f"{self.stats.get('fit tolerance', _FIT_FLAG):.0%} of the interquartile range")
        keys = ["evidence", "observations", "hits", "hit rate", "expected rate", "hit rate lower", "hit rate upper", "Kupiec statistic",
                "Kupiec p-value", "mean quantile loss", "crossed", "fit flagged"]
        keys = [k for k in keys if k in self.stats]
        return Table(["value"], [[self.stats[k]] for k in keys], keys, title=f"Tail calibration: {t['variable']}, {t['source']}",
                     notes=notes, index_name="")

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        """Each forecast's row (``rows``); ``view``: a view by its title, as the window shows it."""
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        return self.rows.copy()

    def plot(self) -> Figure:
        """The outcome and the tail quantile by target period, and the hits so far against those expected."""
        from .figures import Figure, Line, Panel

        r = self.rows
        index = pd.PeriodIndex([pd.Period(str(t)) for t in r["target"]])
        top = Panel((Line(pd.Series(r["actual"].to_numpy(float), index=index), "outcome"),
                     Line(pd.Series(r["quantile"].to_numpy(float), index=index), f"{self.target['quantile']:g} quantile", style="--")),
                    title=self.target["definition"])
        bottom = Panel((Line(pd.Series(r["hit"].cumsum().to_numpy(float), index=index), "hits", step=True),
                        Line(pd.Series(self.target["level"] * np.arange(1, len(r) + 1), index=index), "expected", style=":")),
                       title="Hits so far")
        return Figure((top, bottom), title=f"Tail calibration: {self.target['variable']}")

    def plot_data(self, kind: str | None = None, **options: Any) -> Any:
        """The numbers ``plot`` draws (``pymetrix.plot_data``): the outcome, the quantile, the hits so far and those expected."""
        from .chart_data import plot_data

        return plot_data(self, kind, **options)

    def _plot_meta(self, kind: str, **_: Any) -> dict[str, Any]:
        return {"roles": {"outcome": "actual", "hits": "count", "expected": "count"}, "transformations": self.target["definition"]}

    def __repr__(self) -> str:
        return (f"<TailCalibration {self.target['variable']}, {self.target['tail']} tail at {self.target['level']:g}: "
                f"{self.stats['hits']} hits in {self.stats['observations']}>")

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


def tail_calibration(backtest: Backtest, horizon: int, level: float = 0.05, tail: str = "lower", variable: str | None = None,
                     target: str | None = None, source: str = "out of sample", *, fit_tolerance: float = _FIT_FLAG,
                     coverage: float = 0.95, min_forecasts: int = MIN_FORECASTS) -> TailCalibration:
    """The calibration of a backtest's tail quantile forecasts at ``horizon``: for the lower tail, a hit is an outcome
    below the ``level`` quantile; for the upper tail, above the 1 - ``level`` quantile (so the expected hit rate is
    ``level`` either way). The quantile is the backtest's own column (``q0.05``) where it has one, else each row's
    ``predictive`` distribution's. Each row's quantile loss is (tau - 1{y < q})(y - q) at tau the quantile's level.

    The hit rate's interval (``coverage``, 95% by default, which uses the conventional 1.96) is plus and minus the
    normal quantile times the standard error from a Newey-West variance with h - 1 lags in calendar periods, since
    forecasts h periods ahead overlap; Kupiec's test (``stats.evaluation.kupiec``) takes the hits as independent. Rows
    whose quantiles ``crossed`` (were rearranged) and whose fitted distribution missed the quantiles it was matched to
    by more than ``fit_tolerance`` of its interquartile range (a tenth by default; ``fit flagged``) are counted, not
    dropped. Forecasts without an outcome yet are left out and counted (``waiting``). Each row keeps its horizon, its
    ``effective sample`` (the targets its model was estimated on) and, where the backtest says, the target's
    definition (``future``) and the release it was scored against (``outcome``); origins the backtest left out for
    too little history or missing regressors are counted (``excluded``) by reason in ``target["exclusions"]``, so too
    little evidence is not read as a low-risk reading. Thresholds and colour bands for flagging are the client's.

    **Too few forecasts.** With fewer than ``min_forecasts`` scored forecasts (20 by default: below it a 5% tail expects
    less than one hit, and a calibrated forecast has no hits at all 38% of the time at 19) ``stats["evidence"]`` is
    "insufficient" and the summary says so: too few forecasts to judge calibration, not a pass. Kupiec's statistic
    and p-value are still given. The hit rate's interval is then, and whenever the hits are 0 or all of them (where the
    normal interval collapses to a point), Clopper and Pearson's exact binomial interval at ``coverage``, which takes
    the hits as independent; otherwise the Newey-West one. ``stats["interval"]`` says which is shown."""
    from ._version import __version__
    from .metadata import Provenance
    from .stats.evaluation import kupiec, newey_west

    side = _side(tail)
    if not 0 < float(coverage) < 1:
        raise SpecificationError(f"coverage is the interval's probability, between 0 and 1; got {coverage}")
    if not float(fit_tolerance) >= 0:
        raise SpecificationError(f"fit_tolerance is a share of the interquartile range, 0 or more; got {fit_tolerance}")
    z = _interval_z(float(coverage))
    least = _check_min_forecasts(min_forecasts)
    if not 0 < float(level) < 0.5:
        raise SpecificationError(f"level is the tail's probability, between 0 and 0.5; got {level}")
    h = int(horizon)
    e = backtest.errors
    if variable is not None:
        e = e[e["variable"] == variable]
    e = e[e["horizon"] == h]
    if e.empty:
        raise SpecificationError(f"no forecasts at horizon {h}" + (f" of {variable}" if variable else "") + " in the backtest")
    variable = variable or str(e["variable"].iloc[0])
    tau = float(level) if side == "lower" else 1.0 - float(level)
    column = f"q{tau:g}"
    if column in e.columns:
        quantile, how = e[column].astype(float).to_numpy(), "the estimated quantile"
    elif "predictive" in e.columns:
        quantile, how = np.array([float(d.quantile(tau)) for d in e["predictive"]]), "the fitted predictive distribution"
    else:
        raise SpecificationError(f"the backtest has no {tau:g} quantile ({column}) and no predictive distributions")
    actual = e["actual"].astype(float).to_numpy()
    known = np.isfinite(actual)
    if known.sum() < 2:
        raise SpecificationError("fewer than two forecasts have an outcome to score")
    hit = (actual < quantile) if side == "lower" else (actual > quantile)
    loss = (tau - (actual < quantile)) * (actual - quantile)
    rows = pd.DataFrame({"origin": e["origin"].astype(str).to_numpy(), "target": e["target"].astype(str).to_numpy(), "actual": actual,
                         "quantile": quantile, "hit": hit.astype(int), "quantile loss": loss,
                         "crossed": e["crossed"].astype(bool).to_numpy() if "crossed" in e else False})
    if "knot gap" in e.columns:
        rows["fit flagged"] = (e["knot gap"].astype(float) > float(fit_tolerance) * e["interquartile range"].astype(float)).to_numpy()
    else:
        rows["fit flagged"] = False
    rows["horizon"] = h
    rows["effective sample"] = e["effective sample"].to_numpy(float) if "effective sample" in e.columns else np.nan
    for c in ("future", "outcome"):
        if c in e.columns:
            rows[c] = e[c].astype(str).to_numpy()
    waiting = int((~known).sum())
    rows = rows[known].reset_index(drop=True)
    n, x = len(rows), int(rows["hit"].sum())
    rate = x / n
    lags = max(h - 1, 0)
    try:
        index = pd.PeriodIndex([pd.Period(str(o)) for o in rows["origin"]])
        positions = np.asarray((index - index[0]).map(lambda d: d.n), dtype=float)
    except (ValueError, TypeError, AttributeError):
        positions = None
    var = float(np.asarray(newey_west(rows["hit"].to_numpy(float) - rate, lags, positions)).ravel()[0])
    se = float(np.sqrt(max(var, 0.0) / n))
    test = kupiec(rows["hit"].to_numpy(int), float(level))
    evidence = _evidence(n, least)
    if evidence == "insufficient" or x in (0, n):
        lower, upper = _exact_interval(x, n, float(coverage))
        interval = "Clopper-Pearson exact (hits taken as independent)"
    else:
        lower, upper = max(rate - z * se, 0.0), min(rate + z * se, 1.0)
        interval = f"Newey-West, {lags} lag(s)"
    stats = {"observations": n, "hits": x, "hit rate": rate, "expected rate": float(level), "hit rate se": se,
             "hit rate lower": lower, "hit rate upper": upper, "overlap lags": lags,
             "Kupiec statistic": float(test.statistic), "Kupiec p-value": float(test.p_value),
             "mean quantile loss": float(rows["quantile loss"].mean()), "crossed": int(rows["crossed"].sum()),
             "fit flagged": int(rows["fit flagged"].sum()), "waiting": waiting}
    spec = dict(getattr(backtest.provenance, "spec", None) or {})
    left = [x for x in spec.get("exclusions") or [] if int(x["horizon"]) == h]
    reasons: dict[str, int] = {}
    for x in left:
        reasons[x["reason"]] = reasons.get(x["reason"], 0) + 1
    n_used = rows["effective sample"].to_numpy(float)
    has_n = bool(np.isfinite(n_used).any())
    stats = {**stats, "excluded": len(left), "smallest effective sample": int(np.nanmin(n_used)) if has_n else None,
             "largest effective sample": int(np.nanmax(n_used)) if has_n else None,
             "interval coverage": float(coverage), "interval z": z, "fit tolerance": float(fit_tolerance),
             "interval": interval, "evidence": evidence, "min forecasts": least}
    outcome = spec.get("outturn") or ("the targets of the data estimated on" if source == "in sample" else "the outcomes in the backtest")
    vintages = dict(getattr(backtest.provenance, "data_vintages", None) or {})
    target_info = {"variable": variable, "definition": target or str(spec.get("target") or variable), "horizon": h, "tail": side,
                   "level": float(level), "quantile": tau, "quantile from": how, "source": source, "outcome": outcome,
                   "outcome vintages": vintages, "outcome release": str(spec.get("outcomes") or "data as given"),
                   "future": spec.get("future"), "exclusions": reasons,
                   "origins": f"{rows['origin'].iloc[0]} to {rows['origin'].iloc[-1]}"}
    prov = Provenance(data_vintages=vintages, spec={"tail calibration": target_info},
                      method={"type": "tail calibration: hits, quantile loss, Kupiec, Newey-West interval of the hit rate",
                              "backtest": backtest.label},
                      sample=(rows["origin"].iloc[0], rows["origin"].iloc[-1]), nobs=n, dropped=waiting, package_version=__version__,
                      data_fingerprint=getattr(backtest.provenance, "data_fingerprint", None))
    return TailCalibration(rows, stats, target_info, prov)
