"""Weekly and daily series in a monthly nowcast: monthly means up to the ragged edge, with the month so far carried as an
indicator of its own ("weekly claims, month to date").

    claims = Dataset.read("fred://ICSA")                       # weekly, ending Saturday
    monthly_claims = weekly_to_monthly(claims, when="2025-02-15", lags={"ICSA": 5})
    monthly_claims.frame.tail(3)        # ICSA: complete months' means; ICSA_mtd: each month's weeks to the same day
    nowcast_backtest(DynamicFactor(monthly=["gr", "pmi", "ICSA", "ICSA_mtd"], quarterly=["gy"]), q, m, "gy",
                     quarters, weekly=claims)            # aggregated afresh on each day, from what was known then

statsmodels' factor model (``DynamicFactorMQ``) is monthly and quarterly only, so weekly and daily data enter it the
way many central banks put them in: as monthly series. Each series' week (or day) is dated by its last day and
belongs to the month of that day. With ``when``, only values published by then are used (``as_of``: each period's end
plus its publication lag, or a ``ReleaseCalendar``'s dates).

- ``name``: the mean (or ``how``: "sum", "last") of each complete month's values. A month is complete once the
  series' next value would fall in the month after and every observation it expects is published by ``when``: each
  value the data hold for the month (a daily series skips the days markets are closed) and, for a weekly series,
  every week of the calendar. A month still in progress, or one with a value held back, is left missing.
- ``name_mtd`` (``suffix``): month to date. If the series' latest known value is dated day D of its month, each month's
  value is the mean of its values dated on or before day D: the current month's partial mean and, for every earlier
  month, the same part of the month, so the indicator means the same thing in every month and a model can learn how
  the first weeks of a month relate to the rest. On a day when the latest month is complete, D is the date of its
  last week, and the indicator is close to (not always equal to) the monthly mean.

``partial="separate"`` (the default) gives both; ``"fill"`` puts the month-to-date mean in the monthly series for the
month in progress, and the mean of what is known for a month with a value held back, instead (no second series);
``"drop"`` gives the complete months only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from ._api import api
from .errors import SpecificationError
from ._maturity import maturity

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["weekly_to_monthly"]

_HOW = ("mean", "sum", "last")
_PARTIAL = ("separate", "fill", "drop")


def _aggregate(values: pd.Series, how: str) -> float:
    if values.empty:
        return np.nan
    if how == "mean":
        return float(values.mean())
    if how == "sum":
        return float(values.sum())
    return float(values.iloc[-1])


@maturity("beta")
@api("pymetrix:weekly_to_monthly")
def weekly_to_monthly(data: Dataset, when: Any = None, names: Sequence[str] | None = None, how: Literal["mean", "sum", "last"] = "mean",
                      partial: Literal["separate", "fill", "drop"] = "separate", lags: Mapping[str, int] | None = None,
                      calendar: Any = None, suffix: str = "_mtd") -> Dataset:
    """Weekly (or daily) series as monthly ones up to the ragged edge, as known on ``when`` (default: all the data):
    complete months' means and, with ``partial="separate"``, a month-to-date series ``name + suffix`` (see the module
    notes). ``lags`` and ``calendar`` say when each value was published, as in ``as_of``."""
    from .data import Dataset as _D
    from .metadata import Variable
    from .nowcast import _lags, _time_index, as_of

    index = _time_index(data)
    if index.freqstr[0] not in ("W", "D", "B"):
        raise SpecificationError(f"weekly_to_monthly takes weekly or daily data; these are by {index.freqstr}")
    if how not in _HOW:
        raise SpecificationError(f"how is one of {', '.join(_HOW)}, not {how!r}")
    if partial not in _PARTIAL:
        raise SpecificationError(f"partial is one of {', '.join(_PARTIAL)}, not {partial!r}")
    names = list(names) if names is not None else list(data.names)
    unknown = [n for n in names if n not in data.names]
    if unknown:
        raise SpecificationError(f"no series {', '.join(unknown)} in the data")
    known = as_of(data, when, lags, calendar) if when is not None else data
    dates = index.to_timestamp(how="end").normalize()
    months = dates.to_period("M")
    next_month = (index + 1).to_timestamp(how="end").normalize().to_period("M")  # the month of each period's successor
    lag_of = _lags(data, lags)
    columns: dict[str, pd.Series] = {}
    last_month = None
    weekly = index.freqstr[0] == "W"
    for name in names:
        series = pd.Series(known.frame[name].to_numpy(float), index=dates)
        raw = np.isfinite(data.frame[name].to_numpy(float))
        valid = np.flatnonzero(series.notna().to_numpy())
        if not len(valid):
            continue
        latest = valid[-1]
        edge = months[latest]
        complete_edge = next_month[latest] > edge
        last_month = edge if last_month is None else max(last_month, edge)
        span = pd.period_range(months[valid[0]], edge, freq="M")
        # the observations each month expects: every one the data hold for it (a daily series skips the days markets
        # are closed) and, for a weekly series, every week of the calendar from its first; a month is complete only
        # when all of them are published by ``when``, so a value held back leaves its month incomplete
        held = set(months[raw & series.isna().to_numpy()])
        if weekly:
            grid = pd.period_range(index[np.flatnonzero(raw)[0]], index[latest], freq=index.freq)
            held |= {p.end_time.normalize().to_period("M") for p in grid.difference(index[raw])}
        full, mtd = {}, {}
        day = dates[latest].day
        for m in span:
            hit = (months == m) & series.notna().to_numpy()
            values = series[hit]
            done = (m < edge or complete_edge) and m not in held
            full[m] = _aggregate(values, how) if done or partial == "fill" else np.nan  # fill: what is known of it so far
            mtd[m] = _aggregate(values[values.index.day <= day], how)
        full_s, mtd_s = pd.Series(full, dtype=float), pd.Series(mtd, dtype=float)
        if partial == "fill" and not complete_edge:
            full_s[edge] = mtd_s[edge]
        columns[name] = full_s
        if partial == "separate":
            columns[f"{name}{suffix}"] = mtd_s
    if not columns:
        raise SpecificationError("no values known" + (f" on {pd.Timestamp(when).date()}" if when is not None else ""))
    frame = pd.DataFrame(columns)
    frame = frame.reindex(pd.period_range(frame.index.min(), frame.index.max(), freq="M", name="time"))
    clash = [c for c in frame.columns if c.endswith(suffix) and c[: -len(suffix)] not in names and c in data.names]
    if clash:
        raise SpecificationError(f"{', '.join(clash)} would be both a series and a month-to-date series; choose another suffix")
    variables = {}
    for col in frame.columns:
        base = col[: -len(suffix)] if partial == "separate" and col.endswith(suffix) and col[: -len(suffix)] in names else col
        old = data.variables.get(base)
        kind = "month to date" if base != col else "monthly"
        variables[col] = Variable(col, label=f"{(old.label if old is not None and old.label else base)} ({kind}, {how} of {index.freqstr})",
                                  release_lag=lag_of.get(base))
    return _D.from_frame(frame, variables=variables)


def join_monthly(high: Dataset, extra: Dataset) -> Dataset:
    """Monthly data and monthly series made from weekly ones, side by side over both datasets' months."""
    from .data import Dataset as _D

    clash = sorted(set(high.names) & set(extra.names))
    if clash:
        raise SpecificationError(f"{', '.join(clash)} are both monthly series and made from the weekly data; rename one")
    index = pd.PeriodIndex(high.frame.index)
    other = extra.frame.copy()
    other.index = pd.PeriodIndex(other.index).asfreq(index.freqstr)
    frame = pd.concat([high.frame, other], axis=1)
    frame.index.name = high.frame.index.name
    return _D.from_frame(frame, variables={**high.variables, **extra.variables})
