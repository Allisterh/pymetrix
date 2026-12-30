"""Nowcast backtests by release day: pseudo-real-time evaluation of bridge equations, MIDAS and dynamic factor models.

    q = Dataset.example("sample_macro").with_series(gy="400*dlog(y)")
    m = Dataset.example("sample_monthly").with_series(gr="1200*dlog(retail)", gip="1200*dlog(ip)", gemp="1200*dlog(emp)")
    bt = nowcast_backtest(Bridge("gy ~ gr + pmi"), q, m, "gy", quarters=("2019Q1", "2024Q4"), step=14)
    bt.scores()          # RMSE and MAE by days before (-) or after (+) each quarter's end, against the benchmark
    bt.compare()         # Diebold-Mariano at each horizon, the model against the benchmark
    bt.plot()            # RMSE against the horizon
    bt.path("2024Q3")    # how that quarter's nowcast moved as the figures came out

Each target quarter is nowcast on a grid of days around its end (``days``, every ``step`` days), each time from the
data as known that day (``as_of``: every value published after its period's end plus the series' publication lag is
removed, the target's included). On each day the model is re-estimated on those data, or (``reestimate``) its
parameters are kept from the last re-estimation and only the data are new. A day before the quarter starts gives a
forecast, one inside it a nowcast, one after its end (before the figure is out) a backcast. Errors are measured
against the target in the data given (the latest release): a pseudo-real-time exercise, since values are not revised.

A ``ReleaseCalendar`` (``calendar``) dates each figure by its actual release instead of a fixed lag. With
``vintages`` (a ``VintageTable`` from ``read_vintages``, or a dict of them by series) the exercise is in real time:
on each day each of those series is as it stood that day (the latest vintage published by then), series made from
them (``derive``) are recomputed from it, and the vintage used is recorded with each nowcast. ``outturn="first"``
(or a release number) then scores the nowcasts against each quarter's first (or k-th) release instead of the
latest data.

``model`` is a specification with ``fit(low, high)`` (``Bridge``, ``MIDAS``, ``DynamicFactor``, or a fitted model,
whose specification is used), or a function ``model(low, high) -> pd.Series`` of the target by quarter, made from
the data as known that day (re-estimated each time). The fitted object of a specification is used as follows: a
dynamic factor model's ``update(low, high)`` puts the new data through fixed parameters and ``nowcast(target,
through)`` gives the quarters; any other fitted model's ``nowcast(low, high, through=...)`` does. For MIDAS the
indicators' missing months are first forecast by AR(2) models (``fill_edge``), as a bridge equation does, so every
quarter up to the next has a complete set of lags.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ._api import api
from .errors import SpecificationError
from .nowcast_components import COMPONENT_COLUMN
from .output import Table
from ._maturity import maturity

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["NowcastBacktest", "NowcastBacktestError", "nowcast_backtest"]

_REESTIMATE = ("each", "quarter", "year", "once")


def quarters_ahead(dates: Any, quarters: Any) -> np.ndarray:
    """How many quarters ahead each nowcast is, for the overlap of the errors: the target quarter less the quarter of
    the day it was made, plus 1, and at least 1 (a nowcast within its quarter or a backcast after it is 1 ahead, a
    forecast made in the quarter before 2). Errors h quarters ahead overlap with h - 1 neighbours (an MA(h - 1)), the
    lags Diebold-Mariano's variance allows for."""
    made = pd.PeriodIndex(pd.to_datetime(pd.Series(dates)).dt.to_period("Q"))
    target = pd.PeriodIndex([pd.Period(str(q), freq="Q") for q in quarters])
    ahead = np.asarray([t.ordinal - m.ordinal + 1 for t, m in zip(target, made)], dtype=int)
    return np.maximum(ahead, 1)


class NowcastBacktestError(SpecificationError):  # so a PyMetrixError and a ValueError, as before
    """A nowcast backtest that cannot be run as asked (no days to evaluate, a model that gives no nowcast)."""


# ---------------------------------------------------------------------------------------------
# models: what to fit once, and how to nowcast with it on each day's data


def _as_quarterly(values: Any) -> pd.Series | pd.DataFrame:
    if isinstance(values, pd.DataFrame):  # a nowcast with its quantiles or the series it selected: column "nowcast" and more
        index = values.index if isinstance(values.index, pd.PeriodIndex) else pd.PeriodIndex([pd.Period(str(i), freq="Q") for i in values.index])
        if index.freqstr[0] != "Q":
            index = index.asfreq("Q")
        out = values.set_axis(index)
        return out[~out.index.duplicated(keep="last")]
    series = pd.Series(values).astype(float)
    index = series.index
    if not isinstance(index, pd.PeriodIndex):
        index = pd.PeriodIndex([pd.Period(str(i), freq="Q") for i in index])
    elif index.freqstr[0] != "Q":
        index = index.asfreq("Q")
    out = pd.Series(series.to_numpy(float), index=index)
    return out[~out.index.duplicated(keep="last")]


@dataclass(frozen=True)
class _Model:
    """A model to backtest: ``spec`` (with ``fit``) or a plain ``function(low, high)``."""

    spec: Any = None
    function: Any = None
    variable: str = ""
    start: str | None = None  # a fitted model's requested first quarter (FitSpecification), kept on every day's refit

    @property
    def refits(self) -> bool:
        return self.spec is not None

    @property
    def is_factor(self) -> bool:
        from .nowcast import DynamicFactor

        return isinstance(self.spec, DynamicFactor)

    @property
    def is_midas(self) -> bool:
        from .midas import MIDAS

        return isinstance(self.spec, MIDAS)

    def fit(self, low: Dataset, high: Dataset) -> Any:
        if self.spec is None:
            return None
        if self.start is not None:  # the fit's start; the end is the last quarter of the target known on the day
            known = low.frame[self.variable].last_valid_index() if self.variable in low.names else None
            return self.spec.fit(low, high, span=(self.start, None if known is None else str(known)))
        return self.spec.fit(low, high)

    def predict(self, fitted: Any, low: Dataset, high: Dataset, through: pd.Period, fresh: bool) -> pd.Series:
        """The target by quarter, through ``through``, from ``fitted`` (fresh: just estimated on these data)."""
        if self.spec is None:
            return _as_quarterly(self.function(low, high))
        if self.is_factor:
            current = fitted if fresh else fitted.update(low, high)
            return _as_quarterly(current.nowcast(self.variable, through=str(through)))
        if self.is_midas:
            from .nowcast import fill_edge

            names = self.spec._parts()[1]
            high = fill_edge(high, 2, through=through.asfreq(pd.PeriodIndex(high.frame.index).freqstr, "e"), names=names)
        known = low.frame[self.variable].last_valid_index() if self.variable in low.names else None
        if known is not None and known >= through:
            return pd.Series(dtype=float)
        if callable(getattr(fitted, "nowcast_frame", None)):  # a component bridge: the aggregate and each component's growth
            return _as_quarterly(fitted.nowcast_frame(low, high, through=str(through)))
        if callable(getattr(fitted, "nowcast_quantiles", None)):  # quantile nowcasts: the median, each quantile, the skewed t
            from .nowcast_quantile import density_columns

            now = fitted.nowcast_quantiles(low, high, through=str(through))
            frame = now.to_frame()[density_columns(now.levels)]
            frame.insert(0, "nowcast", now.median.to_numpy(float))
            return _with_selection(_as_quarterly(frame), fitted)
        return _with_selection(_as_quarterly(fitted.nowcast(low, high, through=str(through))), fitted)


def _with_selection(values: pd.Series | pd.DataFrame, fitted: Any) -> pd.Series | pd.DataFrame:
    """The series a model with a selection step kept (``fitted.kept``, targeted predictors), beside its nowcasts."""
    kept = getattr(fitted, "kept", None)
    if kept is None:
        return values
    frame = values.to_frame("nowcast") if isinstance(values, pd.Series) else values.copy()
    frame["selected"] = ", ".join(kept)
    return frame


def _requested_start(fitted: Any, spec: Any) -> str | None:
    """The first quarter a fitted model's sample requested (its ``FitSpecification``), when its specification's
    ``fit`` takes a span: a refit on each day's data starts there too, rather than at the first quarter the data allow."""
    import inspect

    from .estimation.specification import FitSpecification

    try:
        takes_span = "span" in inspect.signature(spec.fit).parameters
    except (TypeError, ValueError):
        return None
    if not takes_span or getattr(fitted, "provenance", None) is None:
        return None
    return FitSpecification.from_fit(fitted).start


def _model(model: Any, variable: str) -> _Model:
    spec = model if callable(getattr(model, "fit", None)) else getattr(model, "spec", None)
    if spec is not None and callable(getattr(spec, "fit", None)):
        return _Model(spec=spec, variable=variable, start=None if spec is model else _requested_start(model, spec))
    if callable(model):
        return _Model(function=model, variable=variable)
    raise SpecificationError("the model is a specification with fit(low, high) (Bridge, MIDAS, DynamicFactor), a fitted model, "
                             f"or a function (low, high) -> nowcasts by quarter; not {type(model).__name__}")


@dataclass(frozen=True)
class _ARBenchmark:
    """An autoregression of the target with a constant, on its history as known that day, run forward. The lags are
    dated: the history is put on the full calendar from its first known period to its last, so a quarter left blank
    or absent is a gap, and only periods whose value and lags are all known enter the estimation (a gap never makes
    two quarters on either side of it look adjacent)."""

    variable: str
    lags: int = 1

    def __call__(self, low: Dataset, high: Dataset) -> pd.Series:
        known = low.frame[self.variable].astype(float).dropna()
        p = self.lags
        if known.empty:
            raise NowcastBacktestError(f"too few known values of {self.variable} for an AR({p}) benchmark")
        index = pd.PeriodIndex(known.index)
        y = known.reindex(pd.period_range(index[0], index[-1], freq=index.freq))
        v = y.to_numpy()
        X = np.column_stack([np.ones(len(v) - p)] + [v[p - k - 1:len(v) - k - 1] for k in range(p)]) if len(v) > p else np.empty((0, p + 1))
        target = v[p:]
        ok = np.isfinite(target) & np.isfinite(X).all(axis=1)
        if ok.sum() <= p + 1:
            raise NowcastBacktestError(f"too few pairs of known values of {self.variable} in adjacent periods for an AR({p}) benchmark")
        beta = np.linalg.lstsq(X[ok], target[ok], rcond=None)[0]
        if not np.isfinite(v[-p:]).all():
            raise NowcastBacktestError(f"the AR({p}) benchmark needs {self.variable}'s last {p} periods known; "
                                       f"{', '.join(str(q) for q, x in zip(y.index[-p:], v[-p:]) if not np.isfinite(x))} missing")
        history, out, period = list(v[-p:]), {}, y.index[-1]
        for _ in range(8):
            period = period + 1
            value = beta[0] + sum(beta[k + 1] * history[-k - 1] for k in range(p))
            out[period] = value
            history.append(value)
        return pd.Series(out)


@dataclass(frozen=True)
class _MeanBenchmark:
    """The target's mean over its history as known that day (the unconditional mean)."""

    variable: str

    def __call__(self, low: Dataset, high: Dataset) -> pd.Series:
        y = low.frame[self.variable].dropna().astype(float)
        if y.empty:
            raise NowcastBacktestError(f"no known values of {self.variable} for the mean benchmark")
        return pd.Series(float(y.mean()), index=pd.period_range(y.index[-1] + 1, periods=8, freq=y.index.freq))


def _benchmark(benchmark: Any, variable: str) -> tuple[_Model | None, str]:
    if benchmark is None or benchmark == "none":
        return None, ""
    if benchmark == "ar":
        return _Model(function=_ARBenchmark(variable), variable=variable), "AR(1)"
    if benchmark == "mean":
        return _Model(function=_MeanBenchmark(variable), variable=variable), "mean"
    if isinstance(benchmark, str):
        raise SpecificationError(f"benchmark is 'ar', 'mean', None or a model; not {benchmark!r}")
    return _model(benchmark, variable), getattr(benchmark, "label", "") or type(getattr(benchmark, "spec", benchmark)).__name__


# ---------------------------------------------------------------------------------------------
# the days


def _offsets(days: Sequence[int], step: int) -> list[int]:
    lo, hi = int(days[0]), int(days[1])
    if step < 1:
        raise SpecificationError("step is a number of days, 1 or more")
    if lo > hi:
        raise SpecificationError(f"days run from the earlier to the later: ({lo}, {hi})")
    return [k * step for k in range(math.ceil(lo / step), math.floor(hi / step) + 1)]


def _quarter_end(q: pd.Period) -> pd.Timestamp:
    return q.end_time.normalize()


def _stage(day: pd.Timestamp, q: pd.Period) -> str:
    if day < q.start_time.normalize():
        return "forecast"
    return "nowcast" if day <= _quarter_end(q) else "backcast"


def _estimation_days(dates: list[pd.Timestamp], reestimate: Any) -> list[bool]:
    """For each (sorted) day: is the model estimated there, or are the last estimate's parameters kept?"""
    flags, last = [], None
    for day in dates:
        if last is None or reestimate == "each":
            new = True
        elif reestimate == "once":
            new = False
        elif reestimate == "quarter":
            new = day.to_period("Q") != last.to_period("Q")
        elif reestimate == "year":
            new = day.year != last.year
        else:
            new = (day - last).days >= int(reestimate)
        flags.append(new)
        if new:
            last = day
    return flags


def _segments(dates: list[pd.Timestamp], flags: list[bool]) -> list[list[pd.Timestamp]]:
    out: list[list[pd.Timestamp]] = []
    for day, new in zip(dates, flags):
        if new or not out:
            out.append([])
        out[-1].append(day)
    return out


def _information(lo: Dataset, hi: Dataset) -> tuple[int, ...]:
    """What was known: the number of values of each series (``as_of`` removes the latest values, never earlier ones)."""
    return (*lo.frame.notna().sum().tolist(), *hi.frame.notna().sum().tolist())


@dataclass(frozen=True)
class _Known:
    """What was known on a day: publication lags, a release calendar, and series' vintages."""

    lags: Mapping[str, int] | None = None
    calendar: Any = None
    vintages: Mapping[str, Any] | None = None
    weekly: Any = None  # weekly or daily data, made monthly as known each day (weekly_to_monthly) and put beside high
    # each dataset's release days (nowcast._release_days), which do not depend on the day: worked out on the first day
    # and reused on the others. Keyed by the dataset's identity, which the entry keeps alive; the last few only, as
    # datasets with vintages are new on each day. Not compared, and not sent to worker processes.
    _days: dict[int, tuple[Dataset, Any]] = field(default_factory=dict, compare=False, repr=False)

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_days": {}}

    def __call__(self, low: Dataset, high: Dataset, day: pd.Timestamp) -> tuple[Dataset, Dataset, str]:
        """Both datasets as known on ``day``, and the vintages used ("" without vintages)."""
        from .nowcast import _as_of

        used = []
        if self.vintages:
            low, high = self._vintage(low, day, used), self._vintage(high, day, used)
        known = _as_of(high, day, self.lags, self.calendar, self._release_days(high))
        if self.weekly is not None:
            from .nowcast_weekly import join_monthly, weekly_to_monthly

            known = join_monthly(known, weekly_to_monthly(self.weekly, when=day, lags=self.lags, calendar=self.calendar))
        return _as_of(low, day, self.lags, self.calendar, self._release_days(low)), known, "; ".join(used)

    def _release_days(self, data: Dataset) -> Any:
        from .nowcast import _release_days

        held = self._days.get(id(data))
        if held is None or held[0] is not data:
            if len(self._days) >= 4:
                self._days.clear()
            held = self._days[id(data)] = (data, _release_days(data, self.lags, self.calendar))
        return held[1]

    def _vintage(self, data: Dataset, day: pd.Timestamp, used: list[str]) -> Dataset:
        names = [n for n in self.vintages or {} if n in data.names]
        if not names:
            return data
        from dataclasses import replace

        from .data import Dataset
        from .metadata import Vintage

        index = pd.PeriodIndex(data.frame.index)
        series, dated = {}, {}
        for name in names:
            table = self.vintages[name]
            when = table.vintage_on(day)
            values = table.as_of(day)
            values = values[~values.index.duplicated(keep="last")]
            if values.index.freqstr != index.freqstr:
                raise NowcastBacktestError(f"the vintages of {name} are by {values.index.freqstr}, the data by {index.freqstr}")
            series[name] = values.reindex(index)
            dated[name] = Vintage(when.date()) if when is not None else None
            used.append(f"{name} {when.date() if when is not None else 'none'}")
        out = data.with_series(**series)
        variables = dict(out.variables)
        for name in names:  # the same series, as published then: its publication lag and that vintage
            old = data.variables.get(name)
            if old is not None:
                variables[name] = replace(variables[name], release_lag=old.release_lag, vintage=dated[name], source=old.source,
                                          source_key=old.source_key)
        return Dataset(out.frame, out.axes, variables, out.flags, out.meta)


def _run_segment(model: _Model, low: Dataset, high: Dataset, at: _Known, days: list[pd.Timestamp],
                 through: Mapping[pd.Timestamp, pd.Period],
                 tick: Callable[[int, pd.Timestamp], Any] | None = None) -> list[tuple[pd.Timestamp, pd.Series, str, str]]:
    """Estimate on the first day's data (a specification), then nowcast on each day's: (day, nowcasts, estimated on,
    vintages used). A day on which nothing new was published gives the previous day's nowcasts again, without running
    the model. ``tick(k, day)`` before each day (here, not in another process): progress, and where Cancel stops a
    long run of days with the parameters kept."""
    out, fitted, last = [], None, None
    first = str(days[0].date())
    for k, day in enumerate(days):
        if tick is not None:
            tick(k, day)
        lo, hi, used = at(low, high, day)
        key = (_information(lo, hi), used)
        if last is not None and last[0] == key and last[1] >= through[day]:
            values = last[2]
        else:
            if k == 0 and model.refits:
                fitted = model.fit(lo, hi)
            values = model.predict(fitted, lo, hi, through[day], fresh=k == 0)
            known = lo.frame[model.variable].last_valid_index() if model.variable in lo.names else None
            if known is not None:  # only quarters not yet published that day
                values = values[values.index > pd.Period(str(known), freq="Q")]
            last = (key, through[day], values)
        out.append((day, values, first if model.refits else str(day.date()), used))
    return out


_PROCESS_START = 1.5  # seconds for a worker process to start, import pymetrix and make its first fit


def _run(model: _Model, low: Dataset, high: Dataset, known: _Known, dates: list[pd.Timestamp],
         through: Mapping[pd.Timestamp, pd.Period], reestimate: Any, workers: int,
         what: str) -> tuple[dict[pd.Timestamp, tuple[pd.Series, str, str]], str]:
    """Each day's nowcasts (and when the parameters were estimated, and the vintages used), and how they were run.

    Each run of days between two re-estimations (a segment) is independent. With ``workers``, processes kept for all
    the segments are started (``Pool``: each sent the data and the model once) while the first two segments run here,
    timed; the rest go to the processes only when that saves more than their start still costs, and run here
    otherwise (the processes are stopped). Here, progress is reported and Cancel checked on each day; in processes,
    as each segment ends."""
    import time

    from .progress import check, report

    flags = _estimation_days(dates, reestimate if model.refits else "each")
    segments = _segments(dates, flags)
    total, finished = len(dates), [0]
    how = ""

    def here(seg: list[pd.Timestamp]) -> list[tuple[pd.Timestamp, pd.Series, str, str]]:
        base = finished[0]

        def tick(k: int, day: pd.Timestamp) -> None:
            report((base + k) / total, f"{what}: {day.date()} (day {base + k + 1} of {total})")

        part = _run_segment(model, low, high, known, seg, {d: through[d] for d in seg}, tick)
        finished[0] += len(seg)
        return part

    results = []
    rest = segments
    if workers > 1 and len(segments) > 1:
        from ._processes import Pool, Unsendable

        probe = 2 if len(segments) > 2 else 1
        count = min(workers, len(segments) - probe)
        how = "run serially: too small to gain from workers"
        pool = None
        if count > 1:
            try:  # started now, the processes get ready while the first segments run here
                pool = Pool(count, (model, low, high, known), what)
            except Unsendable:
                how = "run serially: the model cannot be sent to other processes"
        try:
            rate, began = math.inf, time.perf_counter()  # seconds a day here: the faster of the first two segments
            for seg in segments[:probe]:  # (the first pays for imports made once)
                start = time.perf_counter()
                results.append(here(seg))
                rate = min(rate, (time.perf_counter() - start) / len(seg))
            rest = segments[probe:]
            saved = rate * sum(len(s) for s in rest) * (1 - 1 / count)  # by sharing the rest out
            if pool is not None and saved > max(0.0, _PROCESS_START - (time.perf_counter() - began)) + _PROCESS_START / 3:
                def progress(k: int, part: Any) -> None:  # each segment as its process ends; Cancel stops the rest
                    finished[0] += len(part)
                    report(finished[0] / total, f"{what}: {finished[0]} of {total} days done")

                parts = pool.map([(_run_segment, (seg, {d: through[d] for d in seg})) for seg in rest], progress)
                if parts is not None:
                    results += parts
                    rest = []
                    how = f"{count} worker processes"
                else:
                    how = "run serially: the model cannot be sent to other processes"
        finally:
            if pool is not None:
                pool.close()
    elif workers > 1:
        how = "run serially: one estimation, so nothing to share among workers"
    for seg in rest:
        results.append(here(seg))
    check()  # Cancel pressed during the last segment: stop before the result is made
    return {day: (values, estimated, used) for part in results for day, values, estimated, used in part}, how


# ---------------------------------------------------------------------------------------------
# the result


def _rmse(x: pd.Series) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else float("nan")


@dataclass(frozen=True, eq=False)
class NowcastBacktest:
    """Nowcasts of each target quarter made on days around its end, from the data as known on each day.

    ``nowcasts`` has a row per target quarter and day: the day, the quarter, ``days`` from the quarter's end (negative
    before it ends), the ``stage`` (forecast before the quarter starts, nowcast within it, backcast after it), the
    model's ``nowcast``, the ``benchmark``'s, the ``actual`` value (the latest data, or the release
    ``outturn`` chose), both errors (actual less
    nowcast), the day the parameters used were estimated (``estimated``) and, in a real-time backtest, the
    vintages used (``vintage``: each series and the date of its vintage)."""

    nowcasts: pd.DataFrame
    variable: str
    label: str = ""
    benchmark_label: str = ""
    provenance: Any = None
    densities: pd.DataFrame | None = None  # quantile models: each nowcast's quantiles and skewed t (rows as nowcasts)
    components: pd.DataFrame | None = None  # a component bridge: each component's growth used and its outturn (rows as nowcasts)

    def _densities(self) -> pd.DataFrame:
        if self.densities is None:
            raise NowcastBacktestError("this backtest has no densities: backtest a QuantileBridge (or a model whose fit has "
                                       "nowcast_quantiles) for quantile and density scores")
        return self.densities

    @property
    def levels(self) -> tuple[float, ...]:
        """The quantile levels of a quantile model's nowcasts (empty without densities)."""
        if self.densities is None:
            return ()
        return tuple(float(c[1:]) for c in self.densities.columns if c.startswith("q"))

    def density_table(self) -> pd.DataFrame:
        """Each nowcast's scores against the actual value: the pinball loss at each quantile and their mean, and the
        skewed t's CRPS, log score and PIT (with the date, quarter, days and stage)."""
        from .nowcast_quantile import score_row

        d = self._densities()
        rows = []
        for i, row in self.nowcasts.iterrows():
            if not np.isfinite(row["actual"]):
                continue
            below = {f"below {q:g}": float(row["actual"] <= d.loc[i, f"q{q:g}"]) for q in self.levels}
            rows.append({"date": row["date"], "quarter": row["quarter"], "days": int(row["days"]), "stage": row["stage"],
                         **score_row(float(row["actual"]), d.loc[i], self.levels), **below})
        return pd.DataFrame(rows)

    def quantile_scores(self) -> pd.DataFrame:
        """By days from the quarter's end: n, the mean pinball (quantile) loss at each quantile and their mean, and the
        share of outturns at or below each quantile (near its level when the quantiles are calibrated)."""
        table = self.density_table()
        rows = {}
        for days, g in table.groupby("days"):
            row = {"stage": g["stage"].mode().iloc[0], "n": len(g)}
            row.update({f"pinball {q:g}": float(g[f"pinball {q:g}"].mean()) for q in self.levels})
            row["pinball (mean)"] = float(g["pinball (mean)"].mean())
            row.update({f"below {q:g}": float(g[f"below {q:g}"].mean()) for q in self.levels})
            rows[int(days)] = row
        frame = pd.DataFrame.from_dict(rows, orient="index")
        frame.index.name = "days"
        return frame

    def density_scores(self) -> pd.DataFrame:
        """By days from the quarter's end: n, the mean CRPS (lower is better), mean log score (higher is better) and the
        PITs' mean and standard deviation (0.5 and 0.29 when uniform), of the skewed-t densities."""
        table = self.density_table()
        rows = {}
        for days, g in table.groupby("days"):
            rows[int(days)] = {"stage": g["stage"].mode().iloc[0], "n": len(g), "CRPS": float(g["CRPS"].mean()),
                               "log score": float(g["log score"].mean()), "mean PIT": float(g["PIT"].mean()),
                               "sd PIT": float(g["PIT"].std(ddof=0))}
        frame = pd.DataFrame.from_dict(rows, orient="index")
        frame.index.name = "days"
        return frame

    def pit(self, days: int | None = None) -> pd.Series:
        """The PITs of the skewed-t densities (every horizon, or those ``days`` from the quarter's end), by quarter and days."""
        table = self.density_table()
        if days is not None:
            table = table[table["days"] == int(days)]
        return pd.Series(table["PIT"].to_numpy(float), index=pd.MultiIndex.from_frame(table[["quarter", "days"]]), name="PIT")

    @property
    def component_names(self) -> list[str]:
        """The components of a component bridge's backtest (empty for any other model)."""
        if self.components is None:
            return []
        return [c[:-len(": nowcast")] for c in self.components.columns if c.endswith(": nowcast")]

    def _components(self) -> pd.DataFrame:
        if self.components is None:
            raise NowcastBacktestError("this backtest has no components: backtest a ComponentBridge for each component's errors")
        return self.components

    def component_errors(self) -> pd.DataFrame:
        """Each component's error (its outturn less the growth the component bridge used: its nowcast, or its figure
        where already published), by nowcast (rows as ``nowcasts``; columns the components). A
        ``ComponentBridge(correlation=backtest)`` estimates the components' error correlation from them."""
        frame = self._components()
        return pd.DataFrame({c: frame[f"{c}: actual"] - frame[f"{c}: nowcast"] for c in self.component_names}, index=frame.index)

    def component_scores(self) -> pd.DataFrame:
        """By days from the quarter's end: each component's RMSE, and the aggregate's (the ``nowcast`` column)."""
        errors = self.component_errors()
        errors[self.variable] = self.nowcasts["error"]
        errors["days"] = self.nowcasts["days"].to_numpy()
        frame = errors.dropna(subset=[self.variable]).groupby("days").agg(lambda x: _rmse(x.dropna()))
        frame.columns = [f"RMSE {c}" for c in frame.columns]
        frame.index = frame.index.astype(int)
        return frame

    def selected(self) -> pd.DataFrame:
        """The series a model with a selection step (targeted predictors) kept, by the day it was estimated."""
        if "selected" not in self.nowcasts.columns:
            raise NowcastBacktestError("this backtest's model selects no series (targeted predictors do)")
        return self.nowcasts.drop_duplicates("estimated")[["estimated", "selected"]].set_index("estimated")

    @property
    def quarters(self) -> list[str]:
        return [str(q) for q in dict.fromkeys(self.nowcasts["quarter"])]

    def _scored(self) -> pd.DataFrame:
        return self.nowcasts.dropna(subset=["error"])

    def errors(self, days: int) -> pd.Series:
        """The errors (actual less nowcast) of the nowcasts made ``days`` from their quarter's end (negative before it
        ends), by quarter; the nearest horizon the backtest has when it has not that one (``attrs["days"]`` says which,
        the later of two as near). What ``NowcastDensity.with_past_errors`` makes bands from."""
        scored = self._scored()
        if not len(scored):
            raise NowcastBacktestError("this backtest has no scored nowcasts (no outturns yet)")
        horizons = np.array(sorted({int(d) for d in scored["days"]}))
        nearest = int(horizons[np.argmin(np.abs(horizons - int(days)) - 1e-9 * horizons)])
        rows = scored[scored["days"] == nearest]
        out = pd.Series(rows["error"].to_numpy(float), index=pd.PeriodIndex(rows["quarter"].astype(str), freq="Q", name="quarter"),
                        name="error")
        out.attrs["days"] = nearest
        return out

    def scores(self) -> pd.DataFrame:
        """By days from the quarter's end: the stage, n, RMSE, MAE and mean error of the nowcasts and, with a
        benchmark, its RMSE and MAE, the ratio of RMSEs (below 1: the model is more accurate) and Diebold-Mariano's
        statistic and p-value (squared errors, Harvey-Leybourne-Newbold correction; negative favours the model). The
        test's horizon h is the quarters ahead (``quarters_ahead``: 1 for a nowcast or backcast, 2 for a forecast made
        in the quarter before, ...), the most at that number of days: consecutive quarters' errors h quarters ahead
        overlap, so the variance allows for h - 1 lags, and the correction uses the same h."""
        from .forecasting import diebold_mariano

        e = self._scored()
        rows = {}
        for d, g in e.groupby("days"):
            row = {"stage": g["stage"].mode().iloc[0], "n": len(g), "RMSE": _rmse(g["error"]), "MAE": float(g["error"].abs().mean()),
                   "mean error": float(g["error"].mean())}
            if self.benchmark_label:
                both = g.dropna(subset=["benchmark error"])
                row.update({"benchmark RMSE": _rmse(both["benchmark error"]), "benchmark MAE": float(both["benchmark error"].abs().mean()),
                            "relative RMSE": _rmse(both["error"]) / _rmse(both["benchmark error"]) if len(both) else np.nan,
                            "DM": np.nan, "DM p-value": np.nan})
                h = int(quarters_ahead(both["date"], both["quarter"]).max()) if len(both) else 1
                if len(both) >= 3 and h < len(both) and np.any(both["error"].to_numpy() != both["benchmark error"].to_numpy()):
                    test = diebold_mariano(both["error"].to_numpy(float), both["benchmark error"].to_numpy(float), horizon=h)
                    row.update({"DM": float(test.statistic), "DM p-value": float(test.p_value)})
            rows[int(d)] = row
        frame = pd.DataFrame.from_dict(rows, orient="index")
        frame.index.name = "days"
        return frame

    def accuracy(self) -> Table:
        """``scores`` as a table."""
        frame = self.scores()
        notes = [f"{self.variable}: {len(self.quarters)} quarters ({self.quarters[0]} to {self.quarters[-1]})" if self.quarters else self.variable,
                 "days: from the end of the quarter nowcast (negative: before it ends)"]
        if self.benchmark_label:
            notes.append(f"Benchmark: {self.benchmark_label}; relative RMSE below 1 favours the model; Diebold-Mariano on squared "
                         "errors (HLN), negative favours the model, with h - 1 lags for nowcasts h quarters ahead")
        if self.provenance is not None and self.provenance.spec.get("outturn"):
            notes.append(f"Scored against: {self.provenance.spec['outturn']}")
        return Table.from_frame(frame, title=f"Nowcast accuracy by horizon{': ' + self.label if self.label else ''}", notes=notes)

    def compare(self) -> Table:
        """The model against the benchmark at each horizon: Diebold-Mariano's test of equal accuracy (squared errors)."""
        frame = self.scores()
        if not self.benchmark_label:
            raise NowcastBacktestError("this backtest has no benchmark to compare with")
        cols = ["stage", "n", "RMSE", "benchmark RMSE", "relative RMSE", "DM", "DM p-value"]
        return Table.from_frame(frame[cols], title=f"Against the benchmark ({self.benchmark_label})",
                                notes=["Diebold-Mariano with the Harvey-Leybourne-Newbold correction; negative favours the model",
                                       "the errors at one horizon are one quarter apart; the test's horizon is the quarters ahead "
                                       "(1 from inside the quarter or after it, 2 from the quarter before, ...): h - 1 lags"])

    def table(self) -> pd.DataFrame:
        """The nowcasts as a quarter-by-days table (rows: quarters; columns: days from the quarter's end)."""
        return self.nowcasts.pivot_table(index="quarter", columns="days", values="nowcast", aggfunc="last")

    def path(self, quarter: Any) -> pd.Series:
        """How one quarter's nowcast moved, day by day."""
        q = pd.Period(str(quarter), freq="Q")
        rows = self.nowcasts[self.nowcasts["quarter"] == q]
        if rows.empty:
            raise NowcastBacktestError(f"no nowcasts of {q} in this backtest; it has {', '.join(self.quarters)}")
        return pd.Series(rows["nowcast"].to_numpy(float), index=pd.PeriodIndex(rows["date"], freq="D"), name=f"{self.variable} {q}")

    @api()
    def as_backtest(self) -> Any:
        """The nowcasts as a ``Backtest`` (origin: the day; horizon: days from the quarter's end), for the forecast
        evaluation tools (``compare``, ``losses``, ``combine_forecasts``). Its ``steps`` column is each nowcast's
        quarters ahead (``quarters_ahead``), which ``compare``'s tests use for the overlap of the errors, since the
        horizon counts days. A quantile model's nowcasts carry their skewed-t densities (``density`` "skewt", each a
        ``Predictive`` in the column ``predictive``) and their scores (log score, CRPS, PIT and the weighted CRPS), so
        the density tools (``density_accuracy``, ``density_calibration``, ``weighted_accuracy``, ``plot_pit``) apply."""
        from .forecasting import Backtest

        n = self.nowcasts
        errors = pd.DataFrame({"origin": n["date"].dt.strftime("%Y-%m-%d"), "target": n["quarter"], "horizon": n["days"].astype(int),
                               "variable": self.variable, "forecast": n["nowcast"], "actual": n["actual"], "error": n["error"],
                               "sd": np.nan, "steps": quarters_ahead(n["date"], n["quarter"])})
        if self.densities is not None:
            errors = errors.join(_skewt_scores(n["actual"], self._densities()))
        return Backtest(errors.reset_index(drop=True), self.label, self.provenance)

    def summary(self) -> Table:
        frame = self.scores()
        cols = [c for c in ("stage", "n", "RMSE", "MAE", "benchmark RMSE", "relative RMSE", "DM p-value") if c in frame.columns]
        notes = [f"{self.variable}: {len(self.quarters)} target quarters" + (f", {self.quarters[0]} to {self.quarters[-1]}" if self.quarters else ""),
                 f"{self.nowcasts['date'].nunique()} days on which the model nowcast, {len(self.nowcasts)} nowcasts"]
        if self.provenance is not None:
            notes.append(f"Parameters: {self.provenance.spec.get('reestimate', '')}")
            if self.provenance.spec.get("outturn"):  # first release, a later one or the latest data: say which
                notes.append(f"Scored against: {self.provenance.spec['outturn']}")
        if self.benchmark_label:
            notes.append(f"Benchmark: {self.benchmark_label}")
        if self.provenance is not None and self.provenance.spec.get("vintages"):
            notes.append("Real time: each day's vintage of " + ", ".join(self.provenance.spec["vintages"]))
        if self.provenance is not None and self.provenance.spec.get("release calendar"):
            notes.append(f"Release calendar: {self.provenance.spec['release calendar']}")
        if self.provenance is not None and (self.provenance.method or {}).get("workers"):  # workers asked: used, or why not
            notes.append(f"Workers: {self.provenance.method['workers']}")
        return Table.from_frame(frame[cols], title=f"Nowcast backtest{': ' + self.label if self.label else ''}", notes=notes)

    def plot(self) -> Any:
        """RMSE against days from the quarter's end, the model's and the benchmark's."""
        from .figures import Figure, Line, Panel, Rule

        frame = self.scores()
        layers: list[Any] = [Line(frame["RMSE"].astype(float), self.label or "model")]
        if self.benchmark_label:
            layers.append(Line(frame["benchmark RMSE"].astype(float), f"benchmark ({self.benchmark_label})", style="--"))
        layers.append(Rule(0.0, style=":", vertical=True))
        counts = sorted({int(n) for n in frame["n"]}) if "n" in frame.columns else []
        scored = (f"{counts[0]} quarters" if len(counts) == 1 else f"{counts[0]} to {counts[-1]} quarters") if counts else ""
        note = ", ".join(x for x in (f"{scored} at each horizon" if scored else "",
                                    f"{self.quarters[0]} to {self.quarters[-1]}" if self.quarters else "") if x)
        if self.benchmark_label:
            note += ("; " if note else "") + "the model and the benchmark nowcast on the same days"
        return Figure((Panel(tuple(layers), ylabel="RMSE", xlabel="days from the end of the quarter"),),
                      title=f"{self.variable}: nowcast accuracy by horizon", footnote=note[:1].upper() + note[1:] + "." if note else None)

    def __repr__(self) -> str:
        return f"<NowcastBacktest {self.label or self.variable}: {len(self.quarters)} quarters, {self.nowcasts['date'].nunique()} days>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


def _skewt_scores(actual: pd.Series, densities: pd.DataFrame) -> pd.DataFrame:
    """Each nowcast's skewed t as a ``Predictive`` (``density`` "skewt", the column ``predictive``) and its scores
    against the actual value (``forecasting._density_row``: log score, CRPS, PIT and the weighted CRPS)."""
    from .forecasting import _density_row
    from .nowcast_quantile import SKEWT
    from .stats.predictive import Predictive

    rows = {}
    for i, y in actual.items():
        p = [float(densities.loc[i, k]) for k in SKEWT]
        if not np.all(np.isfinite(p)):
            continue
        dist = Predictive("skewt", tuple(p))
        rows[i] = {**_density_row(float(y), np.nan, np.nan, None, dist), "predictive": dist}
    return pd.DataFrame.from_dict(rows, orient="index")


def _calendar_text(calendar: Any) -> str:
    return (f"{len(calendar.table)} release dates of {len(calendar.series)} series" + (f" ({calendar.source})" if calendar.source else "")
            + "; other series by their publication lag")


def _reestimate_text(model: _Model, reestimate: Any) -> str:
    if not model.refits:
        return "a function of the data as known each day"
    if reestimate == "each":
        return "re-estimated on each day"
    if reestimate == "once":
        return "estimated on the first day, kept fixed"
    if reestimate in ("quarter", "year"):
        return f"re-estimated on the first day of each {reestimate}, kept fixed in between"
    return f"re-estimated every {int(reestimate)} days or more, kept fixed in between"


def _vintages_used(labels: pd.Series) -> dict[str, list[Any]]:
    """Each series' vintages the nowcasts used (the rows' ``vintage`` labels, "gdp 2017-02-02; ..."): the first and
    last and how many, as ``spec["vintages"]`` gives those of the whole archive."""
    dates: dict[str, set[str]] = {}
    for label in labels.dropna():
        for part in str(label).split(";"):
            name, _, when = part.strip().rpartition(" ")
            if name and when and when != "none":
                dates.setdefault(name, set()).add(when)
    return {name: [min(d), max(d), len(d)] for name, d in dates.items()}


def _outturns(low: Dataset, variable: str, tables: Mapping[str, Any], outturn: Any) -> tuple[pd.Series, str]:
    """The values the nowcasts are scored against, by quarter, and how they were chosen (recorded and reported)."""
    if isinstance(outturn, str) and outturn.strip().isdigit():
        outturn = int(outturn)
    if isinstance(outturn, str) and outturn in ("latest", "first"):
        k = 1 if outturn == "first" else None
    elif isinstance(outturn, (int, np.integer)) and not isinstance(outturn, bool) and int(outturn) >= 1:
        k = int(outturn)
    else:
        raise SpecificationError(f"outturn is 'latest', 'first' or a release number (1 or more); not {outturn!r}")
    if k is None:
        return low.frame[variable].astype(float), f"the latest data ({variable} in the quarterly data)"
    values = _target_vintages(low, variable, tables).release(k)
    values = values[~values.index.duplicated(keep="last")]
    freq = pd.PeriodIndex(low.frame.index).freqstr
    if values.index.freqstr != freq:
        raise NowcastBacktestError(f"the vintages of {variable} are by {values.index.freqstr}, the data by {freq}")
    return values.astype(float), f"{'first release' if k == 1 else f'release {k}'} of {variable}, from its vintages"


def _target_vintages(low: Dataset, variable: str, tables: Mapping[str, Any]) -> Any:
    """The target's vintages: its own table, or the target recomputed in each vintage of the quarterly series it is
    made from (a derived series follows its inputs)."""
    from .vintages import VintageTable

    if variable in tables:
        return tables[variable]
    own = {n: t for n, t in tables.items() if n in low.names}
    var = low.variables.get(variable)
    if not own or var is None or getattr(var, "recipe", None) is None:
        raise SpecificationError(f"scoring against a release needs the vintages of {variable}, or of the quarterly series it is derived "
                                 "from (Dataset.derive): give them in vintages=")
    dates = sorted({d for t in own.values() for d in t.vintage_dates})
    known = _Known(vintages=own)
    frame = pd.DataFrame({d: known._vintage(low, d, []).frame[variable].astype(float) for d in dates})
    return VintageTable(variable, frame, f"recomputed from the vintages of {', '.join(own)}")


@maturity("beta")
@api("pymetrix:nowcast_backtest")
def nowcast_backtest(model: Any, low: Dataset, high: Dataset, variable: str, quarters: tuple[Any, Any], days: tuple[int, int] = (-180, 30),
                     step: int = 7, reestimate: Any = "each", benchmark: Any = "ar", lags: Mapping[str, int] | None = None,
                     workers: int = 1, label: str = "", calendar: Any = None, vintages: Any = None,
                     weekly: Dataset | None = None, outturn: Any = "latest") -> NowcastBacktest:
    """Nowcast each quarter from ``quarters[0]`` to ``quarters[1]`` on days around its end, from the data as known then.

    ``model``: a ``Bridge``, ``MIDAS`` or ``DynamicFactor`` specification (or a fitted one: its specification is
    used), any specification with ``fit(low, high)`` whose fit has ``nowcast(low, high, through=)``, or a function
    ``model(low, high) -> pd.Series`` giving the target by quarter. ``low``: the quarterly data with ``variable``;
    ``high``: the monthly indicators. Each series' publication lag (``Variable.release_lag``, or ``lags``) says when its
    values came out (``as_of``); a series made from others (``with_series``) with no lag of its own takes the longest
    lag of the series its formula names (``gy = 400*dlog(y)`` is published when ``y`` is).

    ``days``: the first and last day of the grid, in days from the end of each target quarter (-180: half a year
    before, 30: a month after); ``step``: days between nowcasts (7 weekly, 14, 30 about monthly). ``reestimate``:
    "each" day (the default), on the first day of each "quarter" or "year", "once" (on the first day), or a number of
    days; in between the parameters are kept and only the data are new. ``benchmark``: "ar" (an AR(1) of the target
    as known each day), "mean" (its mean), None, or another model. ``workers``: processes to run the re-estimations in
    (each run of days between two re-estimations goes to one; the processes are started once and sent the data once);
    a function defined in a script runs here, and so does a backtest too small to gain from them (judged by timing
    its first re-estimations): the provenance's ``method["workers"]`` says which.

    ``calendar``: a ``ReleaseCalendar``, the actual release date of each figure (series and periods it does not list
    keep their lag). ``vintages``: a ``VintageTable`` (``read_vintages``), a list of them or a dict of them by series,
    for a real-time backtest: each day uses the vintage of each of those series published by then (the column
    ``vintage`` says which), instead of the latest data; series derived from them (``derive``) are recomputed.

    ``outturn``: what the nowcasts are scored against: ``"latest"`` (the target in ``low``, the default), ``"first"``
    (each quarter's first release) or a number k (its k-th release, 1 the first), read from the vintages: the
    target's own ``VintageTable`` in ``vintages``, or, for a target derived from quarterly series with vintages
    (``derive(gy="400*dlog(y)")``), the target recomputed in each of their vintages. A quarter without that release
    is not scored.

    ``weekly``: weekly or daily series for the model, made monthly on each day from what was known then
    (``weekly_to_monthly``: complete months' means, and the month so far as ``name_mtd``) and put beside ``high``.

    Returns a ``NowcastBacktest``: the nowcasts by quarter and day, RMSE and MAE by horizon, the comparison with the
    benchmark (Diebold-Mariano at each horizon) and a figure of RMSE against the horizon."""
    from .metadata import Provenance
    from .vintages import as_tables

    if variable not in low.names:
        raise SpecificationError(f"no series {variable!r} in the quarterly data")
    if isinstance(reestimate, str) and reestimate.strip().isdigit():
        reestimate = int(reestimate)
    if not isinstance(reestimate, (int, np.integer)) and reestimate not in _REESTIMATE:
        raise SpecificationError(f"reestimate is one of {', '.join(_REESTIMATE)} or a number of days; not {reestimate!r}")
    if isinstance(reestimate, (int, np.integer)) and int(reestimate) < 1:
        raise SpecificationError("reestimate as a number of days is 1 or more")
    first, last = pd.Period(str(quarters[0]), freq="Q"), pd.Period(str(quarters[1]), freq="Q")
    if first > last:
        raise SpecificationError(f"quarters run from the earlier to the later: {first}, {last}")
    offsets = _offsets(days, int(step))
    targets = list(pd.period_range(first, last, freq="Q"))
    grid = [(q, d, _quarter_end(q) + pd.Timedelta(days=d)) for q in targets for d in offsets]
    dates = sorted({day for _, _, day in grid})
    if not dates:
        raise NowcastBacktestError("no days to nowcast on: widen days or shorten step")
    through: dict[pd.Timestamp, pd.Period] = {}
    for q, _, day in grid:
        through[day] = max(through.get(day, q), q)
    spec = _model(model, variable)
    lags = dict(lags or {}) or None  # series made from others are dated by the figures they use (release_days)
    bench, bench_label = _benchmark(benchmark, variable)
    tables = as_tables(vintages)
    unknown = [n for n in tables if n not in low.names and n not in high.names]
    if unknown:
        raise SpecificationError(f"vintages are given for {', '.join(unknown)}, which are in neither dataset")
    actual, outturn_text = _outturns(low, variable, tables, outturn)
    known = _Known(lags, calendar, tables or None, weekly)
    runs, how = _run(spec, low, high, known, dates, through, reestimate, int(workers), "nowcast")
    bench_runs = _run(bench, low, high, known, dates, through, "each", 1, "benchmark")[0] if bench is not None else {}
    rows, extras, parts = [], [], []
    for q, d, day in grid:
        values, estimated, used = runs[day]
        if q not in values.index:
            continue  # already published that day, or no nowcast of that quarter from the model
        extra = {}
        if isinstance(values, pd.DataFrame):
            extra = values.loc[q].to_dict()
            value = float(extra.pop("nowcast"))
            named = [k for k in list(extra) if str(k).startswith(COMPONENT_COLUMN)]
            if named:  # a component bridge: each component's growth used, beside its outturn
                part = {}
                for k in named:
                    c = str(k)[len(COMPONENT_COLUMN):]
                    part[f"{c}: nowcast"] = float(extra.pop(k))
                    part[f"{c}: actual"] = float(low.frame[c].astype(float).get(q, np.nan)) if c in low.names else np.nan
                parts.append(part)
        else:
            value = float(values[q])
        b = float(bench_runs[day][0].get(q, np.nan)) if bench is not None else np.nan
        a = float(actual.get(q, np.nan))
        rows.append({"date": day, "quarter": q, "days": d, "stage": _stage(day, q), "nowcast": value, "benchmark": b, "actual": a,
                     "error": a - value, "benchmark error": a - b, "estimated": estimated, "vintage": used,
                     **({"selected": extra.pop("selected")} if "selected" in extra else {})})
        extras.append(extra)
    columns = ["date", "quarter", "days", "stage", "nowcast", "benchmark", "actual", "error", "benchmark error", "estimated"]
    if tables:
        columns.append("vintage")
    if any("selected" in r for r in rows):
        columns.append("selected")
    frame = pd.DataFrame(rows, columns=columns)
    densities = pd.DataFrame(extras, index=frame.index).astype(float) if any(extras) else None
    components = pd.DataFrame(parts, index=frame.index).astype(float) if parts and len(parts) == len(frame) else None
    if frame.empty:
        raise NowcastBacktestError(f"the model gave no nowcast of {variable} for {first} to {last} on any day: is it already published "
                                   "on every day of the grid, or do the indicators not reach those quarters?")
    frame["days"] = frame["days"].astype(int)
    from ._capture import data_fingerprint
    from ._version import __version__

    what = type(spec.spec).__name__ if spec.refits else getattr(spec.function, "__name__", type(spec.function).__name__)
    prov = Provenance(
        # a series read from its vintages (tables) was used as published by each day, not as the dataset holds it now
        data_vintages={n: None if n in tables else d.variables[n].vintage for d in (low, high) for n in d.names if n in d.variables},
        spec={"what": what, "target": variable, "quarters": [str(first), str(last)], "days": [int(days[0]), int(days[1])], "step": int(step),
              "reestimate": _reestimate_text(spec, reestimate), "benchmark": bench_label or "none",
              "publication lags": dict(lags) if lags else "each series' release_lag",
              **({"release calendar": _calendar_text(calendar)} if calendar is not None else {}),
              "outturn": outturn_text,
              **({"weekly": f"{', '.join(weekly.names)} by {weekly.frame.index.freqstr}, made monthly on each day (month to date)"}
                 if weekly is not None else {}),
              **({"vintages": {n: [str(t.vintage_dates[0].date()), str(t.vintage_dates[-1].date()), len(t.vintage_dates)]
                               for n, t in tables.items() if t.vintage_dates}} if tables else {}),
              **({"vintages cached": {n: t.cached for n, t in tables.items() if getattr(t, "cached", "")}}
                 if any(getattr(t, "cached", "") for t in (tables or {}).values()) else {}),
              **({"vintages used": _vintages_used(frame["vintage"])} if "vintage" in frame.columns else {})},
        method={"type": "real-time nowcast backtest (each series' vintage as published by each day)" if tables else
                "pseudo-real-time nowcast backtest (data as known on each day, not revised)",
                "estimations": sum(_estimation_days(dates, reestimate if spec.refits else "each")),
                **({"workers": how} if how else {})},
        sample=(str(dates[0].date()), str(dates[-1].date())), nobs=int(frame["error"].notna().sum()), dropped=int(frame["error"].isna().sum()),
        package_version=__version__, data_fingerprint=data_fingerprint(low, [variable]) or "")
    return NowcastBacktest(frame, variable, label, bench_label, prov, densities, components)
