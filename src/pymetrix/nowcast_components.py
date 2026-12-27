"""Component bridges (GDPNow style): an aggregate such as GDP nowcast bottom-up from its expenditure components.

    q = Dataset.example("sample_macro").with_series(gc="400*dlog(c)", gi="400*dlog(i)", gg="400*dlog(g)", gy="400*dlog(y)")
    m = Dataset.example("sample_monthly").with_series(gr="1200*dlog(retail)", gip="1200*dlog(ip)", gemp="1200*dlog(emp)")
    cb = ComponentBridge({"gc": Bridge("gc ~ gr + gemp"), "gi": Bridge("gi ~ gip + pmi"), "gg": Bridge("gg ~ gemp")},
                         levels={"gc": "c", "gi": "i", "gg": "g"}, name="gy").fit(q, m)
    now = cb.nowcast_components(q, m.as_of("2025-02-15"))
    now.summary()            # each component's nowcast, share and contribution; the aggregate and its interval
    now.plot()               # the contributions as stacked bars, the aggregate as a line
    nowcast_backtest(cb, q, m, "gy", ("2020Q1", "2024Q4"))       # the aggregate (and each component) scored by day
    nowcast_tracking(cb, q, m, "gy", "2024Q4").contributions()   # each day's change by component

Each component (consumption, investment, government, exports, imports, inventories...) has its own model on its
own monthly indicators: a ``Bridge``, ``MIDAS``, ``DynamicFactor``, ``QuantileBridge`` or ``TargetedPredictors``
specification (or a fitted one, whose specification is used), keyed by the component's quarterly growth series in
the quarterly data. Each is fitted and nowcast exactly as it would be alone; the aggregate is then built from the
components' growth rates the way the national accounts build it.

**Growth rates.** Each component's series is a growth rate ``x = scale * f(q_t / q_{t-1})`` of its real level ``q``:
``growth="log"`` takes ``f = log`` (``400*dlog(c)``, the default with ``scale=400``), ``growth="percent"`` takes
``f(r) = r - 1`` (``400*(c/c[-1] - 1)``). The aggregate is reported in the same form.

**Nominal shares** (``aggregation="shares"``). With ``s_i`` component i's share of the components' nominal total in
the previous quarter (``levels``: each component's nominal level series),

    x_agg = sum_i s_i x_i,        contribution_i = s_i x_i.

For simple growth rates (``growth="percent"``) this is exactly the growth of a chained Laspeyres quantity index (each
quarter at the previous quarter's prices). For log growth it is an approximation: the exact Laspeyres log growth is
``scale * log(sum_i s_i exp(x_i / scale))``, which exceeds the weighted sum by about ``(1 / 2 scale) * sum_i s_i
(x_i - x_agg)^2`` (the shares' variance of the components' growth): 0.005 percentage points of annualised growth when
two equal components grow 4 points apart (scale 400), and the chained aggregation without deflators gives the exact
value.

**Chained contributions** (``aggregation="chained"``). The BEA chains a Fisher quantity index and splits its growth
into components' contributions (the formula of the NIPA tables' "contributions to percent change"). With component
i's previous-quarter nominal level ``V_i`` (its price normalised to 1), quantity relative ``r_i = q_{i,t} / q_{i,t-1}``
and price relative ``p_i = P_{i,t} / P_{i,t-1}`` (``deflators``; 1 without them):

    L = sum V_i r_i / sum V_i,    Paasche = sum V_i p_i r_i / sum V_i p_i,    Q = sqrt(L * Paasche)      (Fisher)
    P = sqrt((sum V_i p_i / sum V_i) (sum V_i p_i r_i / sum V_i r_i))                                    (Fisher prices)
    C_i = (p_i / P + 1) V_i (r_i - 1) / sum_j (p_j / P + 1) V_j

The ``C_i`` add up to ``Q - 1`` exactly (Reinsdorf, Diewert and Ehemann 2002; the BEA's formula). The aggregate is
``scale * f(Q)``; the contributions are ``scale * C_i`` for simple growth, and ``C_i`` scaled by ``x_agg / (Q - 1)``
for log growth, so they still add up to the aggregate exactly. With constant relative prices (no deflators, or all
components' prices moving together) ``P`` is their common change, ``Q`` is the Laspeyres index and ``C_i = s_i (r_i -
1)``: chained and nominal-share aggregation then agree exactly for simple growth. Otherwise the Laspeyres growth
differs from the Fisher by about half the share-weighted covariance of the components' quantity and price relatives
(Bortkiewicz), a few hundredths of a point a quarter for GDP's main components.

**What is approximate.** The aggregate is the Fisher index of the components given, not of the hundreds of detailed
series the BEA chains (Fisher indexes are not consistent in aggregation: the difference is second order); the
components must exhaust the aggregate, as the expenditure components of GDP do (give imports a negative level: their
growth then enters with a negative share), and change in inventories, which can change sign, is better given as a
contribution of its own model than as a growth rate. A quarter whose previous quarter's levels are not yet published
uses the levels rolled forward by the components' nowcasts (and their deflators' last known quarterly change); a
deflator not yet published for the quarter nowcast repeats its last known quarterly change.

**Bands.** Each component's ``nowcast_density`` gives its standard error (a quantile bridge's from its 5% and 95%
quantiles); the aggregate's variance is ``g' D R D g``, with ``g`` the aggregate's derivatives with respect to the
components' growth (the shares, for nominal-share aggregation), ``D`` the components' standard errors and ``R`` their
correlation: assumed (``correlation=0.3``, the same for every pair, or a matrix), or estimated (``"residuals"``, the
default: the correlation of the component models' in-sample errors over the quarters they share; or from a
``NowcastBacktest`` of a component bridge, or a frame of historical errors with a column per component). Components
already published have no error. The uncertainty of rolled-forward shares is left out (second order).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ._api import api
from .errors import SpecificationError
from .output import Table
from typing import ClassVar
from ._positional import positional

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["AGGREGATIONS", "ComponentBridge", "ComponentBridgeError", "ComponentNowcast", "FittedComponentBridge", "GROWTH_FORMS",
           "chained_contributions", "share_contributions"]

AGGREGATIONS = ("shares", "chained")
GROWTH_FORMS = ("log", "percent")
COMPONENT_COLUMN = "component: "  # columns of a component bridge's nowcasts in a backtest: "component: gc"


class ComponentBridgeError(SpecificationError):  # so a PyMetrixError and a ValueError, as before
    """A component bridge that cannot be fitted or aggregated as asked (a component without data, no levels)."""


# ---------------------------------------------------------------------------------------------
# the aggregation


def _relative(x: Any, growth: str, scale: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.exp(x / scale) if growth == "log" else 1.0 + x / scale


def _rate(r: Any, growth: str, scale: float) -> Any:
    return scale * np.log(r) if growth == "log" else scale * (np.asarray(r, dtype=float) - 1.0)


def share_contributions(x: Any, levels: Any) -> tuple[float, np.ndarray]:
    """Nominal-share aggregation: the aggregate ``sum_i s_i x_i`` and the contributions ``s_i x_i``, with ``s_i``
    each component's share of the previous quarter's nominal ``levels``."""
    x, v = np.asarray(x, dtype=float), np.asarray(levels, dtype=float)
    if v.sum() == 0:
        raise ComponentBridgeError("the components' nominal levels add up to zero: no shares")
    parts = v / v.sum() * x
    return float(parts.sum()), parts


def chained_contributions(x: Any, levels: Any, prices: Any = None, growth: str = "log", scale: float = 400.0) -> tuple[float, np.ndarray]:
    """Chained (Fisher) aggregation: the aggregate's growth and each component's contribution to it, by the BEA's
    additive decomposition of a Fisher quantity index (see the module's docstring). ``x``: the components' growth
    rates (``growth``, ``scale``); ``levels``: their nominal levels in the previous quarter; ``prices``: their price
    relatives (this quarter's deflator over the last; 1 if None). The contributions add up to the aggregate exactly.
    The decomposition is ``pymetrix.indexnumbers.fisher_contributions``, scaled to the growth form."""
    from .errors import DataError
    from .indexnumbers import fisher_contributions

    try:
        Q, share = fisher_contributions(levels, _relative(x, growth, scale), prices)
    except DataError:
        raise ComponentBridgeError("chained aggregation needs a positive nominal total, before and after (give imports a negative "
                                   "level, but the total must stay positive)") from None
    total = float(_rate(Q, growth, scale))
    if growth == "percent" or abs(Q - 1.0) < 1e-14:
        return total, scale * share
    return total, share * (total / (Q - 1.0))


@dataclass(frozen=True)
class _State:
    """What weights a quarter's components: their nominal levels in the quarter before, and their price relatives."""

    levels: np.ndarray
    prices: np.ndarray | None
    rolled: tuple[str, ...] = ()  # components whose previous level was rolled forward by nowcasts


def _aggregate(spec: ComponentBridge, x: np.ndarray, state: _State) -> tuple[float, np.ndarray]:
    if spec.aggregation == "shares":
        return share_contributions(x, state.levels)
    return chained_contributions(x, state.levels, state.prices, spec.growth, spec.scale)


def _gradient(spec: ComponentBridge, x: np.ndarray, state: _State) -> np.ndarray:
    """The aggregate's derivatives with respect to each component's growth (the shares, for nominal shares)."""
    if spec.aggregation == "shares":
        return state.levels / state.levels.sum()
    out = np.zeros(len(x))
    for j in range(len(x)):
        step = 1e-5 * max(1.0, abs(x[j]))
        up, down = x.copy(), x.copy()
        up[j] += step
        down[j] -= step
        out[j] = (_aggregate(spec, up, state)[0] - _aggregate(spec, down, state)[0]) / (2 * step)
    return out


def _states(spec: ComponentBridge, low: Dataset, values: pd.DataFrame, which: Any = None) -> dict[pd.Period, _State]:
    """The state of each quarter in ``values`` (quarters by component: the growth used, figure or nowcast): previous
    levels from the data where published, else rolled forward by the growth (and the price relative); price relatives
    from the deflators where published, else their last known quarterly change."""
    names = list(spec.components)
    level = low.frame[[spec.levels[c] for c in names]].astype(float).set_axis(names, axis=1)
    deflator = (low.frame[[spec.deflators[c] for c in names]].astype(float).set_axis(names, axis=1) if spec.deflators else None)
    growth = low.frame[names].astype(float)
    cache: dict[tuple[str, pd.Period], float] = {}

    def x_of(c: str, t: pd.Period) -> float:
        if t in values.index and np.isfinite(values.at[t, c]):
            return float(values.at[t, c])
        return float(growth[c].get(t, np.nan))

    def price(c: str, t: pd.Period, depth: int = 0) -> float:
        if deflator is None:
            return 1.0
        now, before = deflator[c].get(t, np.nan), deflator[c].get(t - 1, np.nan)
        if np.isfinite(now) and np.isfinite(before) and before != 0:
            return float(now / before)
        if depth > 400 or t <= deflator.index[0]:
            return 1.0
        return price(c, t - 1, depth + 1)

    def level_of(c: str, t: pd.Period, rolled: set[str], depth: int = 0) -> float:
        key = (c, t)
        if key in cache:
            return cache[key]
        known = level[c].get(t, np.nan)
        if np.isfinite(known):
            return float(known)
        if depth > 40 or t <= level.index[0]:
            raise ComponentBridgeError(f"no level of {spec.levels[c]} for {t}, nor one to roll forward from")
        g = x_of(c, t)
        if not np.isfinite(g):
            raise ComponentBridgeError(f"no level of {spec.levels[c]} for {t}, and no growth of {c} to roll it forward")
        rolled.add(c)
        out = level_of(c, t - 1, rolled, depth + 1) * float(_relative(g, spec.growth, spec.scale)) * price(c, t)
        cache[key] = out
        return out

    out = {}
    for t in values.index if which is None else which:
        rolled: set[str] = set()
        v = np.array([level_of(c, t - 1, rolled) for c in names])
        p = np.array([price(c, t) for c in names]) if deflator is not None else None
        out[t] = _State(v, p, tuple(c for c in names if c in rolled))
    return out


# ---------------------------------------------------------------------------------------------
# the components' models


def _spec_of(model: Any) -> Any:
    if callable(getattr(model, "fit", None)):
        return model
    spec = getattr(model, "spec", None)
    if spec is not None and callable(getattr(spec, "fit", None)):
        return spec
    return model  # a reference to a fitted model (a dialog's): resolved when the call runs


def _model_variable(spec: Any) -> str | None:
    """The quarterly series a component's model nowcasts, where its specification says."""
    from .midas import MIDAS
    from .nowcast import Bridge
    from .nowcast_quantile import QuantileBridge
    from .nowcast_targeted import TargetedPredictors

    if isinstance(spec, (Bridge, QuantileBridge)):
        return spec.formula.split("~")[0].strip()
    if isinstance(spec, MIDAS):
        return spec._parts()[0]
    if isinstance(spec, TargetedPredictors):
        return spec.variable
    return None


def _kind(spec: Any) -> str:
    return type(spec).__name__


def _describe(spec: Any) -> str:
    from .nowcast import DynamicFactor

    if isinstance(spec, DynamicFactor):
        return f"DynamicFactor: monthly {', '.join(spec.monthly)}; quarterly {', '.join(spec.quarterly)}"
    text = getattr(spec, "formula", None)
    if text is not None:
        return f"{_kind(spec)}: {text}"
    if hasattr(spec, "variable") and hasattr(spec, "rule"):
        return f"TargetedPredictors: {spec.variable} ({spec.rule}, {spec.model})"
    return _kind(spec)


def _is_factor(fitted: Any) -> bool:
    from .nowcast import FittedDynamicFactor

    return isinstance(fitted, FittedDynamicFactor)


def _fit_one(spec: Any, low: Dataset, high: Dataset) -> Any:
    """Estimate a component's model; a dynamic factor model's estimates are then applied to the same data (``update``),
    as every later nowcast's are, so that its nowcast on these data is the one its news starts from."""
    fitted = spec.fit(low, high)
    return fitted.update(low, high) if _is_factor(fitted) else fitted


def _midas_high(fitted: Any, high: Dataset, through: pd.Period) -> Dataset:
    """MIDAS indicators completed to the end of ``through`` by AR(2) forecasts, as ``nowcast_backtest`` does."""
    from .midas import FittedMIDAS
    from .nowcast import fill_edge

    if not isinstance(fitted, FittedMIDAS):
        return high
    return fill_edge(high, 2, through=through.asfreq(pd.PeriodIndex(high.frame.index).freqstr, "e"), names=fitted.spec._parts()[1])


def _after(series: Any, low: Dataset, name: str, through: pd.Period) -> pd.Series:
    """A component's nowcasts by quarter, after its last figure, through ``through``."""
    from .nowcast_backtest import _as_quarterly

    s = _as_quarterly(series)
    if isinstance(s, pd.DataFrame):
        s = s["nowcast"]
    s = s.astype(float)
    last = low.frame[name].last_valid_index() if name in low.names else None
    keep = s.index <= through
    if last is not None:
        keep &= s.index > pd.Period(str(last), freq="Q")
    return s[keep].dropna()


def _component_nowcast(name: str, fitted: Any, low: Dataset, high: Dataset, through: pd.Period, fresh: bool = False) -> pd.Series:
    last = low.frame[name].last_valid_index()
    if last is not None and pd.Period(str(last), freq="Q") >= through:
        return pd.Series(dtype=float)
    if _is_factor(fitted):
        current = fitted if fresh else fitted.update(low, high)
        return _after(current.nowcast(name, through=str(through)), low, name, through)
    return _after(fitted.nowcast(low, _midas_high(fitted, high, through), through=str(through)), low, name, through)


def _component_density(name: str, fitted: Any, low: Dataset, high: Dataset, through: pd.Period, coverage: float) -> tuple[pd.Series, pd.Series]:
    """A component's nowcasts and their standard errors, from its model's ``nowcast_density`` (a quantile bridge's
    from its quantiles: the 5%-95% range over 2 x 1.645, else the 25%-75% range over 2 x 0.674)."""
    last = low.frame[name].last_valid_index()
    if last is not None and pd.Period(str(last), freq="Q") >= through:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    if callable(getattr(fitted, "nowcast_quantiles", None)):
        now = fitted.nowcast_quantiles(low, high, through=str(through))
        q = now.predicted
        levels = list(q.columns)
        if 0.05 in levels and 0.95 in levels:
            se = (q[0.95] - q[0.05]) / (2 * 1.6448536269514722)
        else:
            se = (q[0.75] - q[0.25]) / (2 * 0.6744897501960817)
        point = _after(now.median, low, name, through)
        return point, _after(se, low, name, through).reindex(point.index)
    if _is_factor(fitted):
        density = fitted.update(low, high).nowcast_density(name, through=str(through), coverage=coverage)
    elif callable(getattr(fitted, "nowcast_density", None)):
        density = fitted.nowcast_density(low, _midas_high(fitted, high, through), through=str(through), coverage=coverage)
    else:
        point = _component_nowcast(name, fitted, low, high, through)
        return point, pd.Series(np.nan, index=point.index)
    point = _after(density.forecast, low, name, through)
    return point, _after(density.se, low, name, through).reindex(point.index)


def _residuals(fitted: Any, name: str) -> pd.Series | None:
    """A component model's in-sample errors by quarter, where it has them."""
    from .nowcast_backtest import _as_quarterly

    inner = getattr(fitted, "model", None)
    if inner is not None and hasattr(fitted, "kept"):  # targeted predictors: the model on the kept series
        return _residuals(inner, name)
    fits = getattr(fitted, "fits", None)
    if isinstance(fits, Mapping) and fits:  # a quantile bridge: its median regression
        return _residuals(fits.get(0.5, next(iter(fits.values()))), name)
    for get in (lambda: fitted.equation.resid, lambda: fitted.resid):
        try:
            resid = get()
        except AttributeError:
            continue
        if isinstance(resid, pd.Series) and len(resid):
            return _as_quarterly(resid).astype(float)
    if _is_factor(fitted):
        try:
            frame = pd.DataFrame(fitted.result.resid)
        except Exception:  # noqa: BLE001 - statsmodels versions differ; without residuals the correlation is assumed
            return None
        if name not in frame.columns:
            return None
        s = frame[name].dropna()
        index = pd.PeriodIndex(s.index, freq="M") if not isinstance(s.index, pd.PeriodIndex) else s.index
        return pd.Series(s.to_numpy(float), index=index.asfreq("Q")).groupby(level=0).last()
    return None


def _nearest_correlation(R: np.ndarray) -> np.ndarray:
    """A correlation matrix: negative eigenvalues set to zero and the diagonal put back to one."""
    R = (R + R.T) / 2
    w, V = np.linalg.eigh(R)
    if w.min() >= -1e-12:
        return R
    R = V @ np.diag(np.clip(w, 1e-10, None)) @ V.T
    d = np.sqrt(np.diag(R))
    return R / np.outer(d, d)


def correlation_of_errors(errors: pd.DataFrame, minimum: int = 8) -> pd.DataFrame:
    """The correlation of errors by component (columns), pairwise over the periods both have; pairs with fewer than
    ``minimum`` such periods taken as uncorrelated; made positive semi-definite."""
    names = list(errors.columns)
    R = np.eye(len(names))
    for i, a in enumerate(names):
        for j in range(i + 1, len(names)):
            both = errors[[a, names[j]]].dropna()
            if len(both) >= minimum and both[a].std() > 0 and both[names[j]].std() > 0:
                R[i, j] = R[j, i] = float(np.corrcoef(both.to_numpy(float).T)[0, 1])
    return pd.DataFrame(_nearest_correlation(R), index=names, columns=names)


def _correlation(spec: ComponentBridge, fits: Mapping[str, Any]) -> tuple[pd.DataFrame, str]:
    names = list(spec.components)
    given = spec.correlation
    if isinstance(given, str):
        if given != "residuals":
            raise SpecificationError(f"correlation is 'residuals', a number, a matrix or historical errors; not {given!r}")
        resid = {c: _residuals(fits[c], c) for c in names}
        missing = [c for c, r in resid.items() if r is None]
        frame = pd.DataFrame({c: r for c, r in resid.items() if r is not None})
        R = correlation_of_errors(frame.reindex(columns=names)) if len(frame.columns) else pd.DataFrame(np.eye(len(names)), names, names)
        note = "estimated: the correlation of the component models' in-sample errors"
        if missing:
            note += f" ({', '.join(missing)} without residuals: uncorrelated)"
        return R, note
    if isinstance(given, (int, float, np.floating)) and not isinstance(given, bool):
        R = np.full((len(names), len(names)), float(given))
        np.fill_diagonal(R, 1.0)
        return pd.DataFrame(R, index=names, columns=names), f"assumed: {float(given):g} between every pair of components"
    errors = getattr(given, "component_errors", None)
    if callable(errors):  # a NowcastBacktest of a component bridge
        frame = errors()
        return correlation_of_errors(frame.reindex(columns=names)), "estimated: the correlation of the components' backtest errors"
    if isinstance(given, pd.DataFrame) and list(given.index) == list(given.columns):
        return given.reindex(index=names, columns=names).astype(float), "given"
    if isinstance(given, pd.DataFrame):
        return correlation_of_errors(given.reindex(columns=names).astype(float)), "estimated: the correlation of the historical errors given"
    R = np.asarray(given, dtype=float)
    if R.shape != (len(names), len(names)):
        raise SpecificationError(f"a correlation matrix for {len(names)} components is {len(names)} by {len(names)}; got {R.shape}")
    return pd.DataFrame(R, index=names, columns=names), "given"


# ---------------------------------------------------------------------------------------------
# the specification


@positional()
@dataclass(frozen=True)
class ComponentBridge:
    """An aggregate nowcast built from its components' nowcasts, aggregated as the national accounts do (GDPNow style).

    ``components``: for each component's quarterly growth series (in the quarterly data), its model: a ``Bridge``,
    ``MIDAS``, ``DynamicFactor``, ``QuantileBridge`` or ``TargetedPredictors`` specification, or a fitted model.
    ``levels``: each component's nominal level series (the shares' weights; the previous quarter's). ``aggregation``:
    "shares" (the shares-weighted sum of the components' growth) or "chained" (the BEA's Fisher contributions, with
    ``deflators``, each component's price index series, if given). ``growth``: "log" (``scale * dlog``) or "percent"
    (``scale * (x / x[-1] - 1)``), the form of the components' series and of the aggregate. ``correlation`` of the
    components' errors, for the bands: "residuals" (estimated from the models' in-sample errors), a number for every
    pair, a matrix, a frame of historical errors by component, or a ``NowcastBacktest`` of a component bridge.
    ``name``: the aggregate's name. See the module's docstring for the formulas and their approximation errors.
    """
    maturity: ClassVar[str] = "beta"

    components: Mapping[str, Any]
    levels: Mapping[str, str]
    aggregation: str = "shares"
    deflators: Mapping[str, str] | None = None
    growth: str = "log"
    scale: float = 400.0
    correlation: Any = "residuals"
    name: str = "aggregate"

    def __post_init__(self) -> None:
        if not isinstance(self.components, Mapping) or not self.components:
            raise SpecificationError("give the components: {component's growth series: its model}, e.g. {'gc': Bridge('gc ~ gr')}")
        object.__setattr__(self, "components", {str(k): _spec_of(v) for k, v in self.components.items()})
        if self.aggregation not in AGGREGATIONS:
            raise SpecificationError(f"aggregation is one of {', '.join(AGGREGATIONS)}; not {self.aggregation!r}")
        if self.growth not in GROWTH_FORMS:
            raise SpecificationError(f"growth is one of {', '.join(GROWTH_FORMS)}; not {self.growth!r}")
        if not float(self.scale) > 0:
            raise SpecificationError(f"scale is positive (400 for annualised quarterly percentages); not {self.scale!r}")
        names = list(self.components)
        for what, mapping in (("levels", self.levels), ("deflators", self.deflators)):
            if mapping is None:
                continue
            if not isinstance(mapping, Mapping):
                raise SpecificationError(f"{what} is a mapping from each component to a series, e.g. {{'gc': 'c'}}")
            missing = [c for c in names if c not in mapping]
            extra = [c for c in mapping if c not in names]
            if missing or extra:
                raise SpecificationError(f"give {what} for every component and no other"
                                         + (f": none for {', '.join(missing)}" if missing else "")
                                         + (f"; {', '.join(extra)} are not components" if extra else ""))
        object.__setattr__(self, "levels", {str(k): str(self.levels[k]) for k in names})
        if self.deflators is not None:
            object.__setattr__(self, "deflators", {str(k): str(self.deflators[k]) for k in names})
        for c, spec in self.components.items():
            variable = _model_variable(spec)
            if variable is not None and variable != c:
                raise SpecificationError(f"component {c}: its model nowcasts {variable}; key each model by the series it nowcasts")
            quarterly = getattr(spec, "quarterly", None)
            if quarterly is not None and getattr(spec, "monthly", None) is not None and c not in quarterly:
                raise SpecificationError(f"component {c}: the dynamic factor model's quarterly series are {', '.join(quarterly) or 'none'}; "
                                         f"add {c}")
        corr = self.correlation
        if isinstance(corr, (int, float)) and not isinstance(corr, bool):
            lowest = -1.0 / (len(names) - 1) if len(names) > 1 else -1.0
            if not lowest <= float(corr) < 1:
                raise SpecificationError(f"a common correlation between {len(names)} components is between {lowest:.3g} and 1; got {corr}")

    @property
    def names(self) -> list[str]:
        """The components, in order."""
        return list(self.components)

    def _check(self, low: Dataset) -> None:
        need = [*self.components, *self.levels.values(), *(self.deflators or {}).values()]
        missing = [n for n in dict.fromkeys(need) if n not in low.names]
        if missing:
            raise ComponentBridgeError(f"no series {', '.join(missing)} in the quarterly data")

    @api("pymetrix:component_bridge.fit")
    def fit(self, low: Dataset, high: Dataset) -> FittedComponentBridge:
        """Estimate each component's model on the quarterly ``low`` and monthly ``high`` data, and the correlation of
        their errors."""
        self._check(low)
        unresolved = [c for c, s in self.components.items() if not callable(getattr(s, "fit", None))]
        if unresolved:
            raise SpecificationError(f"the models of {', '.join(unresolved)} are not specifications with fit(low, high)")
        fits = {c: _fit_one(spec, low, high) for c, spec in self.components.items()}
        corr, note = _correlation(self, fits)
        return FittedComponentBridge(self, fits, corr, _provenance(self, low, high, fits, note), note)


def _provenance(spec: ComponentBridge, low: Dataset, high: Dataset, fits: Mapping[str, Any], note: str) -> Any:
    from ._capture import data_fingerprint
    from ._version import __version__
    from .metadata import Provenance
    from .data.sample import active_frame

    samples = [p.sample for p in (getattr(f, "provenance", None) for f in fits.values()) if p is not None and p.sample]
    converged = [p.converged for p in (getattr(f, "provenance", None) for f in fits.values()) if p is not None and p.converged is not None]
    used = [*spec.components, *spec.levels.values(), *(spec.deflators or {}).values()]
    return Provenance(
        data_vintages={n: d.variables[n].vintage for d in (low, high) for n in d.names if n in d.variables},
        spec={"type": "ComponentBridge", "name": spec.name, "aggregation": spec.aggregation, "growth": spec.growth, "scale": float(spec.scale),
              "components": {c: _describe(s) for c, s in spec.components.items()}, "levels": dict(spec.levels),
              **({"deflators": dict(spec.deflators)} if spec.deflators else {}), "correlation": note},
        method={"type": "component bridge: each component's model, aggregated by "
                + ("nominal shares" if spec.aggregation == "shares" else "chained (Fisher) contributions")},
        sample=(min(s[0] for s in samples), max(s[1] for s in samples)) if samples else None,
        nobs=int(active_frame(low, list(spec.components)).notna().all(axis=1).sum()), dropped=0, package_version=__version__,
        data_fingerprint=data_fingerprint(low, used) or "", converged=all(converged) if converged else None)


# ---------------------------------------------------------------------------------------------
# the fitted model


@dataclass(frozen=True, eq=False)
class FittedComponentBridge:
    """A component bridge estimated: each component's fitted model (``fits``) and the correlation of their errors.

        fitted.nowcast(q, m)                  # the aggregate, by quarter
        fitted.nowcast_components(q, m)       # each component's nowcast, share and contribution, with bands
        fitted.nowcast_density(q, m)          # the aggregate's density (a NowcastDensity)
    """

    spec: ComponentBridge
    fits: Mapping[str, Any] = field(repr=False)
    correlation: pd.DataFrame = field(repr=False)
    provenance: Any = None
    correlation_source: str = ""

    @property
    def names(self) -> list[str]:
        return list(self.spec.components)

    def _through(self, high: Dataset, through: Any) -> pd.Period:
        if through is not None:
            return pd.Period(str(through), freq="Q")
        ends = [high.frame[c].last_valid_index() for c in high.names if high.frame[c].notna().any()]
        if not ends:
            raise ComponentBridgeError("the monthly data are empty")
        return pd.Period(str(max(ends)), freq="M").asfreq("Q")

    def _historical(self, low: Dataset, high: Dataset, through: Any) -> tuple[Dataset, Dataset, str | None]:
        """The data a historical nowcast reads: when the quarterly data's active sample ends before the components'
        figures do, the quarterly data through its end and the months through the quarter after it (or ``through``),
        as if trimmed there (see ``pymetrix.nowcast.historical``); for a strict real-time exercise use ``as_of`` data."""
        from .nowcast import historical

        return historical(low, high, self.names, through)

    def component_nowcasts(self, low: Dataset, high: Dataset, through: Any = None) -> pd.DataFrame:
        """Each component's nowcast by quarter, from its own model exactly as alone: quarters after its last figure,
        through the quarter of the indicators' latest month (or ``through``). With quarterly data whose active sample
        ends before the figures do: the quarter after the sample's end, from the months known by its end."""
        low, high, _ = self._historical(low, high, through)
        end = self._through(high, through)
        frame = pd.DataFrame({c: _component_nowcast(c, f, low, high, end) for c, f in self.fits.items()})
        return frame.reindex(columns=self.names).sort_index()

    def _values(self, low: Dataset, model: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """The growth used for each quarter from the first nowcast on (the figure where published, else the model's
        nowcast) and whether it is a figure; quarters some component has neither are left out."""
        if model.empty:
            return model, model.astype(bool)
        quarters = pd.period_range(model.index.min(), model.index.max(), freq="Q")
        figures = low.frame[self.names].astype(float).reindex(quarters)
        published = figures.notna()
        values = figures.where(published, model.reindex(quarters))
        keep = values.notna().all(axis=1)
        return values[keep], published[keep]

    def _aggregate_frames(self, low: Dataset, values: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame, dict[pd.Period, _State]]:
        states = _states(self.spec, low, values)
        total, parts, shares = {}, {}, {}
        for t, row in values.iterrows():
            state = states[t]
            total[t], parts[t] = _aggregate(self.spec, row.to_numpy(float), state)
            shares[t] = state.levels / state.levels.sum()
        index = values.index
        aggregate = pd.Series([total[t] for t in index], index=index, name=self.spec.name, dtype=float)
        contributions = pd.DataFrame([parts[t] for t in index], index=index, columns=self.names)
        weights = pd.DataFrame([shares[t] for t in index], index=index, columns=self.names)
        return aggregate, contributions, weights, states

    @api("pymetrix:fitted_component_bridge.nowcast")
    def nowcast(self, low: Dataset, high: Dataset, through: Any = None) -> pd.Series:
        """The aggregate for each quarter after the first quarter a component's figure is missing, through the quarter
        of the indicators' latest month (or ``through``): components' figures where published, else their nowcasts.
        With quarterly data whose active sample ends before the figures do, the quarter after the sample's end."""
        low, high, _ = self._historical(low, high, through)
        values, _ = self._values(low, self.component_nowcasts(low, high, through))
        if values.empty:
            return pd.Series(dtype=float, name=self.spec.name)
        return self._aggregate_frames(low, values)[0]

    def nowcast_frame(self, low: Dataset, high: Dataset, through: Any = None) -> pd.DataFrame:
        """The aggregate (column ``nowcast``) and each component's growth used ("component: gc"...), by quarter: what
        ``nowcast_backtest`` records for a component bridge."""
        low, high, _ = self._historical(low, high, through)
        values, _ = self._values(low, self.component_nowcasts(low, high, through))
        if values.empty:
            return pd.DataFrame(columns=["nowcast", *[COMPONENT_COLUMN + c for c in self.names]], dtype=float)
        frame = values.set_axis([COMPONENT_COLUMN + c for c in self.names], axis=1)
        frame.insert(0, "nowcast", self._aggregate_frames(low, values)[0])
        return frame

    @api("pymetrix:fitted_component_bridge.nowcast_components")
    def nowcast_components(self, low: Dataset, high: Dataset, through: Any = None, coverage: float = 0.9) -> ComponentNowcast:
        """Each component's nowcast with its standard error, share and contribution, and the aggregate with its
        standard error and a ``coverage`` interval (see the module's docstring for how they are combined)."""
        from ._api import check_coverage

        check_coverage(coverage)
        low, high, note = self._historical(low, high, through)
        end = self._through(high, through)
        points, ses = {}, {}
        for c, f in self.fits.items():
            points[c], ses[c] = _component_density(c, f, low, high, end, coverage)
        model = pd.DataFrame(points).reindex(columns=self.names).sort_index()
        values, published = self._values(low, model)
        if values.empty:
            raise ComponentBridgeError(f"no quarter to nowcast through {end}: every component's figure is out, or a component's model "
                                       "gives no nowcast")
        se = pd.DataFrame(ses).reindex(index=values.index, columns=self.names).where(~published, 0.0)
        aggregate, contributions, weights, states = self._aggregate_frames(low, values)
        R = self.correlation.reindex(index=self.names, columns=self.names).to_numpy(float)
        total_se = {}
        for t in values.index:
            g = _gradient(self.spec, values.loc[t].to_numpy(float), states[t])
            d = g * se.loc[t].to_numpy(float)
            total_se[t] = float(np.sqrt(max(d @ R @ d, 0.0))) if np.all(np.isfinite(d)) else np.nan
        rolled = sorted({c for s in states.values() for c in s.rolled})
        prov = self.provenance
        if prov is not None:
            prov = replace(prov, spec={**prov.spec, "through": str(end), "coverage": float(coverage), **({"nowcast": note} if note else {})})
        return ComponentNowcast(self.spec.name, aggregate, pd.Series(total_se, name="se", dtype=float).reindex(aggregate.index), values,
                                se, weights, contributions, self.correlation, self.spec.aggregation, float(coverage), published,
                                tuple(rolled), self.correlation_source, prov)

    @api("pymetrix:fitted_component_bridge.nowcast_density")
    def nowcast_density(self, low: Dataset, high: Dataset, through: Any = None, coverage: float = 0.9) -> Any:
        """The aggregate nowcast with its standard error and a ``coverage`` interval (a ``NowcastDensity``)."""
        from ._api import check_coverage

        check_coverage(coverage)
        return self.nowcast_components(low, high, through=through, coverage=coverage).density()

    def table(self) -> pd.DataFrame:
        """Each component: its model, its level series (and deflator) and the standard deviation of its in-sample errors."""
        rows = {}
        for c, spec in self.spec.components.items():
            resid = _residuals(self.fits[c], c)
            rows[c] = {"model": _describe(spec), "level": self.spec.levels[c],
                       **({"deflator": self.spec.deflators[c]} if self.spec.deflators else {}),
                       "error sd": float(resid.std()) if resid is not None and len(resid) > 1 else np.nan}
        frame = pd.DataFrame.from_dict(rows, orient="index")
        frame.index.name = "component"
        return frame

    def summary(self) -> Table:
        how = ("nominal shares (the previous quarter's): aggregate = sum of share x growth" if self.spec.aggregation == "shares" else
               "chained (Fisher) contributions, the BEA's formula" + (", with deflators" if self.spec.deflators else ", relative prices constant"))
        notes = [f"{self.spec.name} from {len(self.names)} components; aggregated by {how}",
                 f"Growth: {'log' if self.spec.growth == 'log' else 'simple'} rates times {float(self.spec.scale):g}",
                 f"Correlation of the components' errors: {self.correlation_source}"]
        return Table.from_frame(self.table(), title=f"Component bridge: {self.spec.name}", notes=notes)

    def __repr__(self) -> str:
        return f"<FittedComponentBridge {self.spec.name}: {', '.join(self.names)} ({self.spec.aggregation})>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


# ---------------------------------------------------------------------------------------------
# the result


@dataclass(frozen=True, eq=False)
class ComponentNowcast:
    """A component bridge's nowcast: the aggregate with its band, and each component's nowcast, share and contribution.

    ``aggregate`` and ``se`` by quarter; ``components``: each component's growth used (its figure where
    ``published``, else its model's nowcast), with standard errors ``component_se`` (0 where published);
    ``weights``: the previous quarter's nominal shares; ``contributions``: each component's contribution to the
    aggregate's growth (they add up to it); ``correlation``: of the components' errors."""

    name: str
    aggregate: pd.Series
    se: pd.Series
    components: pd.DataFrame
    component_se: pd.DataFrame
    weights: pd.DataFrame
    contributions: pd.DataFrame
    correlation: pd.DataFrame
    aggregation: str = "shares"
    coverage: float = 0.9
    published: pd.DataFrame | None = None
    rolled: tuple[str, ...] = ()  # components whose previous level was rolled forward by their nowcasts
    correlation_source: str = ""
    provenance: Any = None

    def density(self) -> Any:
        """The aggregate's normal density (a ``NowcastDensity``: interval, scores against outturns)."""
        from .nowcast import NowcastDensity

        return NowcastDensity(self.name, self.aggregate.rename(self.name), self.se.rename("se"), self.coverage,
                              f"the components' standard errors combined with their correlation ({self.correlation_source})")

    def interval(self, coverage: float | None = None) -> pd.DataFrame:
        """The aggregate's central interval with probability ``coverage`` (default the nowcast's): lower and upper."""
        from ._api import check_coverage

        if coverage is not None:
            check_coverage(coverage)
        return self.density().interval(coverage)

    @property
    def discrepancy(self) -> float:
        """The largest gap between the aggregate and the sum of the contributions (zero but for rounding)."""
        return float(np.max(np.abs(self.contributions.sum(axis=1).to_numpy(float) - self.aggregate.to_numpy(float)))) if len(self.aggregate) else 0.0

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        """A row per quarter and component (and the aggregate): growth, standard error, share, contribution, and
        whether the growth is a published figure."""
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        rows = []
        band = self.interval()
        for t in self.aggregate.index:
            for c in self.components.columns:
                rows.append({"quarter": str(t), "component": c, "growth": float(self.components.at[t, c]),
                             "se": float(self.component_se.at[t, c]), "share": float(self.weights.at[t, c]),
                             "contribution": float(self.contributions.at[t, c]),
                             "published": bool(self.published.at[t, c]) if self.published is not None else False})
            rows.append({"quarter": str(t), "component": self.name, "growth": float(self.aggregate[t]), "se": float(self.se[t]),
                         "share": 1.0, "contribution": float(self.aggregate[t]), "published": False,
                         "lower": float(band.at[t, "lower"]), "upper": float(band.at[t, "upper"])})
        return pd.DataFrame(rows).set_index(["quarter", "component"])

    def summary(self) -> Table:
        pct = f"{100 * self.coverage:g}%"
        frame = self.to_frame().rename(columns={"lower": f"lower {pct}", "upper": f"upper {pct}"})
        frame["published"] = frame["published"].map({True: "yes", False: ""})
        frame.index = [f"{q} {c}" for q, c in frame.index]
        how = "nominal shares" if self.aggregation == "shares" else "chained (Fisher) contributions"
        notes = [f"{self.name}: the components' nowcasts aggregated by {how}; contributions add up to the aggregate",
                 f"Band: normal, the components' standard errors combined with their correlation ({self.correlation_source})"]
        if self.rolled:
            notes.append(f"Previous quarter's level rolled forward by the nowcast for: {', '.join(self.rolled)}")
        return Table.from_frame(frame, title=f"Component nowcast of {self.name}", notes=notes)

    def contributions_table(self) -> Table:
        frame = self.contributions.copy()
        frame[self.name] = self.aggregate
        frame.index = frame.index.astype(str)
        return Table.from_frame(frame, title=f"Contributions to {self.name}", notes=["each component's contribution to the aggregate's growth"])

    def plot(self) -> Any:
        """The contributions bar figure: each component's contribution as stacked bars, the aggregate as a line."""
        from .figures import contributions_figure

        return contributions_figure(self.contributions, self.aggregate, title=f"{self.name}: contributions by component",
                                    total_label=self.name, ylabel=self.name)

    def __repr__(self) -> str:
        last = self.aggregate.index[-1] if len(self.aggregate) else ""
        value = f" {float(self.aggregate.iloc[-1]):.4g} in {last}" if len(self.aggregate) else ""
        return f"<ComponentNowcast {self.name}:{value}, {len(self.components.columns)} components>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


# ---------------------------------------------------------------------------------------------
# tracking: each day's change by component, and within each by release

NEW_DATA_PART, REVISIONS_PART, REESTIMATION_PART = "new data", "revisions", "re-estimation"
SHARES_PART, OTHERS_PART = "shares", "other components"


@dataclass
class _Track:
    """One component's model through the tracking: its fitted model (a factor model's as updated on the last day's
    data) and the growth it gave by quarter on the last day."""

    fitted: Any
    values: pd.Series


@dataclass(frozen=True)
class _RefitsModel:
    """What ``_reestimate_text`` asks of a model: that it is re-estimated (a specification)."""

    refits: bool = True


def _values_through(name: str, fitted: Any, low: Dataset, high: Dataset, q: pd.Period) -> pd.Series:
    """A component's growth by quarter through ``q``: its figures where published, else its model's nowcasts."""
    model = _component_nowcast(name, fitted, low, high, q, fresh=_is_factor(fitted))
    figures = low.frame[name].astype(float)
    quarters = pd.period_range(min([*model.index, q]), q, freq="Q")
    out = figures.reindex(quarters)
    return out.where(out.notna(), model.reindex(quarters))


def _part_row(day: pd.Timestamp, q: pd.Period, component: str, release: str, impact: float, series: str = "",
              detail: Mapping[str, float] | None = None, scale_by: float = 1.0) -> dict[str, Any]:
    detail = detail or {}
    return {"date": day, "period": str(detail.get("period", q)), "series": series or release, "group": component,
            "observed": float(detail.get("observed", np.nan)), "expected": float(detail.get("expected", np.nan)),
            "news": float(detail.get("news", np.nan)), "weight": float(detail.get("weight", np.nan)) * scale_by,
            "impact": impact, "component": component, "release": release}


def _tracking_days(low: Dataset, variable: str, q: pd.Period, days: tuple[int, int], step: int, calendar: Any,
                   plain: Any) -> tuple[list[pd.Timestamp], list[pd.Timestamp]]:
    """The days of the grid, and those before the aggregate's figure is out."""
    from .nowcast_backtest import NowcastBacktestError, _offsets, _quarter_end

    if int(step) == 0:
        if calendar is None:
            raise SpecificationError("step=0 means the release days of a calendar: give calendar=")
        first_day, last_day = _quarter_end(q) + pd.Timedelta(days=int(days[0])), _quarter_end(q) + pd.Timedelta(days=int(days[1]))
        dates = [first_day, *[d for d in calendar.release_days(first_day, last_day) if d > first_day]]
    else:
        dates = [_quarter_end(q) + pd.Timedelta(days=d) for d in _offsets(days, int(step))]
    known = []
    for day in dates:
        last = plain(low, low, day)[0].frame[variable].last_valid_index()
        if last is not None and pd.Period(str(last), freq="Q") >= q:
            break
        known.append(day)
    if not known:
        raise NowcastBacktestError(f"{variable} for {q} is already published on the first day ({dates[0].date() if dates else ''})")
    return dates, known


def track_components(spec: ComponentBridge, low: Dataset, high: Dataset, variable: str, q: pd.Period, days: tuple[int, int], step: int,
                     groups: Mapping[str, Any] | None, reestimate: Any, lags: Mapping[str, int] | None, label: str, calendar: Any,
                     weekly: Dataset | None) -> Any:
    """``nowcast_tracking`` of a component bridge (see there): the aggregate's change on each day split by component
    (the change in its contribution), and within each component by release and part.

    A component's contribution changes because its growth for the quarter changes (the data part: its contribution
    with the new growth less that with the old, both at the old shares) or because its weight moves (the shares part:
    the previous quarter's levels published, or rolled forward by changed nowcasts). For chained aggregation the other
    components' growth also moves a component's contribution a little: where its own growth did not change, that is
    the part "other components". The data part is split as the component's growth changed: a dynamic factor model's
    news by figure (by release: ``groups`` of series, or a calendar's releases) and revisions, any other model's new
    data, re-estimation, and its own figure once published, each scaled by the data part over the change in growth
    (the share, for nominal shares). The parts add up to the change."""
    from ._capture import data_fingerprint
    from ._version import __version__
    from .metadata import Provenance
    from .nowcast_backtest import NowcastBacktestError, _calendar_text, _estimation_days, _information, _Known, _reestimate_text, _stage
    from .nowcast_tracking import NowcastTracking, _group_of

    if variable not in low.names:
        raise SpecificationError(f"no series {variable!r} in the quarterly data")
    spec._check(low)
    names = spec.names
    release_of = _group_of(groups)
    lags = dict(lags or {}) or None  # series made from others are dated by the figures they use (release_days)
    if calendar is not None:
        resolved = calendar.for_data(high).for_data(low)
        release_of = {**{s: resolved.release_of(s) for s in [*high.names, *low.names] if s in set(resolved.series)}, **release_of}
    at, plain = _Known(lags, calendar, None, weekly), _Known(lags, calendar)
    dates, known = _tracking_days(low, variable, q, days, step, calendar, plain)
    flags = _estimation_days(known, reestimate)

    def growth(tracks: Mapping[str, _Track]) -> pd.DataFrame:
        frame = pd.DataFrame({c: t.values for c, t in tracks.items()}).reindex(columns=names)
        return frame.loc[frame.index <= q].dropna(how="any")

    def state_and_x(lo: Dataset, frame: pd.DataFrame) -> tuple[_State, np.ndarray]:
        if q not in frame.index:
            raise NowcastBacktestError(f"the components' models give no nowcast of {q} on every day")
        return _states(spec, lo, frame, [q])[q], frame.loc[q].to_numpy(float)

    def figure_of(lo: Dataset, c: str) -> float:
        return float(lo.frame[c].astype(float).get(q, np.nan))

    rows, news_rows = [], []
    tracks: dict[str, _Track] = {}
    previous_key, lo_old = None, None
    value = np.nan
    for k, (day, new) in enumerate(zip(known, flags)):
        lo, hi, _ = at(low, high, day)
        key = _information(lo, hi)
        row: dict[str, Any] = {"date": day, "stage": _stage(day, q)}
        parts = dict.fromkeys(names, 0.0)
        if k == 0:
            for c, s in spec.components.items():
                f = _fit_one(s, lo, hi)
                tracks[c] = _Track(f, _values_through(c, f, lo, hi, q))
            state, x = state_and_x(lo, growth(tracks))
            value = _aggregate(spec, x, state)[0]
        elif key != previous_key or new:
            before = value
            state_old, x_old = state_and_x(lo_old, growth(tracks))
            own: dict[str, list[tuple[str, str, float, dict[str, Any]]]] = {c: [] for c in names}  # (release, series, change, detail)
            for c, s in spec.components.items():
                t = tracks[c]
                old_value = float(t.values.get(q, np.nan))
                figure = figure_of(lo, c)
                if key != previous_key:
                    if _is_factor(t.fitted):
                        updated = t.fitted.update(lo, hi)
                        values = _values_through(c, updated, lo, hi, q)
                        news = None if np.isfinite(figure) else updated.news(t.fitted, c, str(q))
                        if news is not None and not news.available:
                            # the breakdown did not add up: the component's change from the data, not split by figure
                            own[c].append((NEW_DATA_PART, "", float(values.get(q, np.nan)) - old_value, {}))
                        elif news is not None:
                            for d in news.details.itertuples(index=False):
                                own[c].append((release_of.get(d.series, d.series), d.series, float(d.impact),
                                               {"period": d.period, "observed": d.observed, "expected": d.expected, "news": d.news,
                                                "weight": d.weight}))
                            rest = float(values.get(q, np.nan)) - old_value - float(news.details["impact"].sum())
                            own[c].append((REVISIONS_PART, "", rest, {}))
                        t = _Track(updated, values)
                    else:
                        values = _values_through(c, t.fitted, lo, hi, q)
                        if not np.isfinite(figure):
                            own[c].append((NEW_DATA_PART, "", float(values.get(q, np.nan)) - old_value, {}))
                        t = _Track(t.fitted, values)
                    if np.isfinite(figure) and not np.isfinite(figure_of(lo_old, c)):
                        own[c].append((f"{c} (its figure)", c, figure - old_value, {}))
                if new and not np.isfinite(figure):
                    with_old = float(t.values.get(q, np.nan))
                    fitted = _fit_one(s, lo, hi)
                    t = _Track(fitted, _values_through(c, fitted, lo, hi, q))
                    own[c].append((REESTIMATION_PART, "", float(t.values.get(q, np.nan)) - with_old, {}))
                tracks[c] = t
            state_new, x_new = state_and_x(lo, growth(tracks))
            c_old = _aggregate(spec, x_old, state_old)[1]
            c_mid = _aggregate(spec, x_new, state_old)[1]
            total, c_new = _aggregate(spec, x_new, state_new)
            for i, c in enumerate(names):
                data_part, share_part = float(c_mid[i] - c_old[i]), float(c_new[i] - c_mid[i])
                dx = float(x_new[i] - x_old[i])
                if abs(dx) > 1e-12:
                    scale_by = data_part / dx
                    for release, series, change, detail in own[c]:
                        if change != 0 or detail:
                            news_rows.append(_part_row(day, q, c, release, change * scale_by, series, detail, scale_by))
                elif data_part != 0:
                    news_rows.append(_part_row(day, q, c, OTHERS_PART, data_part))
                if share_part != 0:
                    news_rows.append(_part_row(day, q, c, SHARES_PART, share_part))
                parts[c] = float(c_new[i] - c_old[i])
            value = total
            row["change"] = value - before
        else:
            row["change"] = 0.0
        previous_key, lo_old = key, lo
        rows.append({**row, "nowcast": value, "change": row.get("change", np.nan), **parts})
    path = pd.DataFrame(rows).set_index("date")
    path.index = pd.PeriodIndex(pd.DatetimeIndex(path.index), freq="D", name="date")
    if len(path):
        for c in names:
            path.loc[path.index[0], c] = np.nan
    columns = ["date", "period", "series", "group", "observed", "expected", "news", "weight", "impact", "component", "release"]
    news_frame = pd.DataFrame(news_rows, columns=columns)
    if len(news_frame):
        news_frame["date"] = pd.PeriodIndex(pd.DatetimeIndex(news_frame["date"]), freq="D")
    actual = float(low.frame[variable].astype(float).get(q, np.nan))
    prov = Provenance(
        data_vintages={n: d.variables[n].vintage for d in (low, high) for n in d.names if n in d.variables},
        spec={"what": "ComponentBridge", "target": variable, "quarter": str(q), "days": [int(days[0]), int(days[1])], "step": int(step),
              "reestimate": _reestimate_text(_RefitsModel(), reestimate), "components": {c: _describe(s) for c, s in spec.components.items()},
              "aggregation": spec.aggregation, "groups": {g: list(v) for g, v in (groups or {}).items()},
              "publication lags": dict(lags) if lags else "each series' release_lag",
              **({"release calendar": _calendar_text(calendar)} if calendar is not None else {}),
              **({"weekly": f"{', '.join(weekly.names)} by {weekly.frame.index.freqstr}, made monthly on each day (month to date)"}
                 if weekly is not None else {})},
        method={"type": "nowcast tracking of a component bridge: each day's change by component (its contribution), and within "
                "each by release", "estimations": int(sum(flags))},
        sample=(str(known[0].date()), str(known[-1].date())), nobs=len(path), dropped=len(dates) - len(known), package_version=__version__,
        data_fingerprint=data_fingerprint(high) or "")
    members = {c: tuple(dict.fromkeys(str(s) for s in news_frame.loc[news_frame["group"] == c, "series"])) for c in names}
    return NowcastTracking(variable, str(q), path, news_frame, actual, members, label, prov, tuple(names))
