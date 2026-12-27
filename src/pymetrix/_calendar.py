"""The calendar rules, in one place: anything dated counts calendar periods, not rows. A period whose row is absent is
the same gap as one present but blank, so a difference, change, lag, window or HAC autocovariance never joins the
periods on either side of it. Undated rows (no ``PeriodIndex``, or a panel where a function says so) are left as they
are: there, rows are all there is to count.

The pieces, from the index outwards:

- the calendar of an index: ``calendar_grid`` (every period from the first to the last), ``full_calendar`` (the same
  for an index that can be put on it: one row per period), ``missing_periods``, ``calendar_in`` (the calendar in another frequency) and ``date_frequency`` (a ``DatetimeIndex``'s regular step);
- data on the calendar: ``put_on_calendar``, ``on_calendar`` (an operation done on the calendar, the result back on
  the data's rows) and ``dated_lag``;
- positions for code that works on arrays: ``calendar_positions``, ``calendar_span``, ``has_calendar_gap``,
  ``calendar_trend`` and ``calendar_lags``;
- rolling windows of calendar periods: ``periods_spanned``, ``window_bounds`` and ``window_ends``;
- trading days (daily data on weekdays only, business days, listed holidays): ``weekdays_only``, ``holiday_dates``,
  ``trading_calendar``, ``on_trading_calendar`` and ``next_trading_days``;
- reading a period: ``as_period``.

Choosing the rows a fit can use (none blank) and what was known on a date (``nowcast.as_of``,
``release_calendar``) are separate operations and live with their code; they use these rules to count periods.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from .errors import SpecificationError

# -- the calendar of an index -------------------------------------------------------------------------------------------


def date_frequency(index: pd.DatetimeIndex) -> Any:
    """The step of a ``DatetimeIndex``'s dates: its own frequency, else the one its first three dates imply; None for
    fewer than three dates without a frequency, or dates at no regular step."""
    return index.freq or (pd.infer_freq(index[:3]) if len(index) >= 3 else None)


def calendar_grid(index: pd.Index, dates: bool = False, named: bool = True) -> pd.Index | None:
    """Every period from the first of ``index`` to the last, once each: for a non-empty ``PeriodIndex`` (a period
    repeated, as a panel's time level repeats them, is one period of the calendar); with ``dates`` also a
    ``DatetimeIndex`` with a step (``date_frequency``); None for anything else (undated rows). The grid carries the
    index's name unless ``named`` is False (callers whose results have always had an unnamed index)."""
    name = index.name if named else None
    if isinstance(index, pd.PeriodIndex):
        if not len(index):
            return None
        return pd.period_range(index.min(), index.max(), freq=index.freq, name=name)
    if dates and isinstance(index, pd.DatetimeIndex) and (freq := date_frequency(index)):
        try:
            return pd.date_range(index.min(), index.max(), freq=freq, name=name)
        except (TypeError, ValueError):  # a step pandas cannot lay out: no calendar
            return None
    return None


def full_calendar(index: pd.Index) -> pd.PeriodIndex | None:
    """The calendar a dated series is put on (``calendar_grid``): for a non-empty ``PeriodIndex`` with each period
    once; None otherwise (undated rows, or a period given twice: which of its rows is the period is not known)."""
    if not isinstance(index, pd.PeriodIndex) or not len(index) or not index.is_unique:
        return None
    return calendar_grid(index)


def missing_periods(index: pd.Index, dates: bool = False) -> pd.Index:
    """The periods between the first of ``index`` and the last that it does not have (none for undated rows, and for
    a ``DatetimeIndex`` without a step). A panel's time level gives the periods missing for every unit."""
    grid = calendar_grid(index, dates=dates)
    return pd.Index([]) if grid is None else grid.difference(index)


def calendar_in(index: pd.Index, freq: Any) -> pd.PeriodIndex:
    """Every period of ``freq`` from the one holding the first row's period to the one holding the last's: a series'
    calendar in the frequency of the table it is put on (its rows in time order)."""
    own = pd.PeriodIndex(index)
    return pd.period_range(own[0].asfreq(freq, how="start"), own[-1].asfreq(freq, how="end"), freq=freq)


# -- data on the calendar -----------------------------------------------------------------------------------------------


def put_on_calendar(x: Any) -> Any:
    """``x`` (a Series or DataFrame) on every period of its calendar from its first to its last (``full_calendar``),
    in time order: a period omitted from the index becomes a blank row, so code that counts rows as periods sees an
    omitted period exactly as a blank one. ``x`` as it is when it is already there, or has no calendar."""
    grid = full_calendar(x.index)
    return x if grid is None or grid.equals(x.index) else x.reindex(grid)


def on_calendar(x: Any, fn: Callable[[Any], Any]) -> Any:
    """``fn`` (a ``diff``, ``pct_change``, ``shift``...) applied to ``x`` (a Series or DataFrame) put on every period of
    its calendar from its first to its last, then returned on ``x``'s own index. Anything not on a unique
    ``PeriodIndex`` (a panel, undated rows) is passed to ``fn`` as it is."""
    grid = full_calendar(x.index)
    if grid is None or grid.equals(x.index):
        return fn(x)
    return fn(x.reindex(grid)).reindex(x.index)


def dated_lag(x: pd.Series, k: int) -> pd.Series:
    """``x`` lagged ``k`` calendar periods (its value ``k`` periods before each row's), on ``x``'s index."""
    return on_calendar(x, lambda s: s.shift(k))


# -- positions, for code that works on arrays ---------------------------------------------------------------------------


def calendar_positions(index: Any) -> np.ndarray | None:
    """Each row's period, counted from the first, for HAC lags in calendar periods: from a ``PeriodIndex`` (or a
    one-level index of periods), else None (lags are then counted in rows). Duplicated periods give None."""
    if index is None:
        return None
    if isinstance(index, pd.MultiIndex):
        if index.nlevels != 1:
            return None
        index = index.get_level_values(0)
    if not isinstance(index, pd.PeriodIndex) or len(index) == 0 or index.hasnans:
        return None
    ordinals = np.asarray(index.asi8, dtype=np.int64)
    if len(np.unique(ordinals)) != len(ordinals):
        return None
    return ordinals - ordinals.min()


def calendar_span(n: int, positions: np.ndarray | None) -> int:
    """The number of calendar periods the sample covers, first to last (its rows ``n`` without positions)."""
    if positions is None or len(positions) == 0:
        return n
    return int(positions.max() - positions.min()) + 1


def has_calendar_gap(positions: np.ndarray | None) -> bool:
    """Whether rows at ``positions`` (``calendar_positions``) leave out a period between their first and last."""
    return positions is not None and len(positions) > 1 and bool(np.any(np.diff(np.sort(positions)) != 1))


def calendar_trend(index: pd.Index) -> np.ndarray:
    """Each row's period counted from the first row's (a linear trend in calendar periods, so a gap is a step of more
    than one), or the row number for rows without a ``PeriodIndex``."""
    if isinstance(index, pd.PeriodIndex) and len(index):
        ordinals = np.asarray(index.asi8, dtype=np.int64)
        return (ordinals - ordinals[0]).astype(float)
    return np.arange(len(index), dtype=float)


def calendar_lags(x: np.ndarray, index: pd.Index | None, lags: int) -> np.ndarray:
    """``x`` at each row's period less 1, ..., ``lags`` periods (n x lags), NaN where that period has no row: before
    the start, or across a gap (an omitted or blank period, or rows left out). ``index``: the rows' periods, one per
    value of ``x`` (``calendar_positions``); without them (undated, or not one per value), or without a gap, the rows
    before."""
    n = len(x)
    out = np.full((n, lags), np.nan)
    positions = calendar_positions(index) if index is not None and len(index) == n else None
    if positions is None or np.all(np.diff(positions) == 1):
        for k in range(1, lags + 1):
            if k < n:
                out[k:, k - 1] = x[: n - k]
        return out
    at = {int(p): i for i, p in enumerate(positions)}
    for i, p in enumerate(positions):
        for k in range(1, lags + 1):
            j = at.get(int(p) - k)
            if j is not None:
                out[i, k - 1] = x[j]
    return out


# -- rolling windows of calendar periods --------------------------------------------------------------------------------


def periods_spanned(periods: pd.PeriodIndex) -> int:
    """The number of calendar periods from the first of ``periods`` (in time order) to the last; 0 for none."""
    return (periods[-1] - periods[0]).n + 1 if len(periods) else 0


def window_bounds(end: pd.Period, window: int) -> tuple[pd.Period, pd.Period]:
    """The first and last period of the rolling window of ``window`` calendar periods ending at ``end``. The bounds are
    the calendar's: a period missing from the data leaves the window with fewer observations, and the window does not
    reach further back to make up the count (a 12-quarter window keeps its bounds with 11 usable quarters)."""
    return end - (window - 1), end


def window_ends(periods: pd.PeriodIndex, window: int) -> pd.PeriodIndex:
    """The periods of the sample (in time order) at which a window of ``window`` calendar periods ends inside it."""
    return periods[periods >= periods[0] + (window - 1)]


# -- trading days -------------------------------------------------------------------------------------------------------


# public as pymetrix.extension.weekdays_only (supported: keep its parameters)
def weekdays_only(index: pd.Index) -> bool:
    """Whether ``index`` is daily (``D``) periods with no Saturday or Sunday: data observed on weekdays, whose trading
    days are the weekdays (a weekend is not a gap)."""
    return isinstance(index, pd.PeriodIndex) and index.freqstr == "D" and not (index.day_of_week >= 5).any()


# public as pymetrix.extension.holiday_dates (supported: keep its parameters)
def holiday_dates(holidays: Any, start: Any = None, end: Any = None) -> tuple[str, ...]:
    """The exchange holidays as ISO dates (sorted, unique), from ``start`` to ``end`` when given: ``holidays`` a list
    of dates, a string of dates separated by commas, semicolons or spaces, a pandas ``AbstractHolidayCalendar`` (its
    holidays from ``start`` to ``end``) or a ``CustomBusinessDay`` (its holidays; its week must be Monday to Friday)."""
    if holidays is None or (isinstance(holidays, str) and not holidays.strip()):
        return ()
    from pandas.tseries.holiday import AbstractHolidayCalendar
    from pandas.tseries.offsets import CustomBusinessDay

    lo = pd.Timestamp(str(start)).normalize() if start is not None else None
    hi = pd.Timestamp(str(end)).normalize() if end is not None else None
    if isinstance(holidays, CustomBusinessDay):
        if holidays.weekmask != "Mon Tue Wed Thu Fri":
            raise SpecificationError(f"holidays: a CustomBusinessDay's week must be Monday to Friday, not {holidays.weekmask!r}")
        dates = pd.DatetimeIndex(list(holidays.holidays))
    elif isinstance(holidays, AbstractHolidayCalendar):
        if lo is None or hi is None:
            raise SpecificationError("holidays: a holiday calendar needs the span of dates to list")
        dates = holidays.holidays(lo, hi)
    else:
        items = [x for x in holidays.replace(";", ",").replace(",", " ").split()] if isinstance(holidays, str) else list(holidays)
        try:
            dates = pd.DatetimeIndex([pd.Timestamp(str(x)) for x in items])
        except (ValueError, TypeError) as exc:
            raise SpecificationError(f"holidays are dates (e.g. 2024-12-25, 2025-01-01): {exc}") from None
    dates = dates.normalize()
    if lo is not None:
        dates = dates[dates >= lo]
    if hi is not None:
        dates = dates[dates <= hi]
    return tuple(sorted({d.strftime("%Y-%m-%d") for d in dates}))


def _days(index: pd.PeriodIndex) -> pd.DatetimeIndex:
    return index.to_timestamp().normalize()


# public as pymetrix.extension.trading_calendar (supported: keep its parameters)
def trading_calendar(index: pd.Index, holidays: Sequence[str] = ()) -> pd.Index | None:
    """Every trading day from the first in ``index`` to the last; None without dates. Trading days are the weekdays for
    daily data observed on weekdays only (``weekdays_only``: a weekend is not a gap), every day of a business-day or
    other daily index, and the index's own periods for any other frequency. ``holidays``: ISO dates
    (``holiday_dates``), left out unless ``index`` has them (a listed day with data trades); they are for daily data."""
    if not isinstance(index, pd.PeriodIndex) or not len(index):
        return None
    if weekdays_only(index):
        days = pd.period_range(index.min(), index.max(), freq="D", name=index.name)
        days = days[days.day_of_week < 5]
    elif index.freqstr in ("B", "D"):
        days = pd.period_range(index.min(), index.max(), freq=index.freq, name=index.name)
    else:
        if holidays:
            raise SpecificationError(f"holidays are for daily data; this index is {index.freqstr}")
        return pd.period_range(index.min(), index.max(), freq=index.freq, name=index.name)
    if holidays:
        closed = _days(days).isin(pd.DatetimeIndex(list(holidays))) & ~days.isin(index)  # a listed day with data trades
        days = days[~closed]
    return days


# public as pymetrix.extension.on_trading_calendar (supported: keep its parameters)
def on_trading_calendar(x: pd.Series, holidays: Sequence[str] = ()) -> pd.Series:
    """``x``'s values on its trading calendar (``trading_calendar``): a missing trading day (omitted or blank) becomes
    a blank; a listed holiday without data is not a day. Undated values are returned without their blanks."""
    observed = x.dropna()
    calendar = trading_calendar(observed.index, holidays)
    return observed if calendar is None else observed.reindex(calendar)


# public as pymetrix.extension.next_trading_days (supported: keep its parameters)
def next_trading_days(last: Any, horizon: int, observed: pd.Index, holidays: Sequence[str] = ()) -> pd.Index:
    """The ``horizon`` trading days after ``last``, on the calendar of the ``observed`` days (weekdays only when they
    are, ``weekdays_only``), skipping ``holidays``; positions 1..horizon when ``last`` is not a period."""
    if not isinstance(last, pd.Period):
        return pd.RangeIndex(1, horizon + 1)
    weekdays = last.freqstr == "D" and not (pd.PeriodIndex(observed).day_of_week >= 5).any()
    if not holidays and not weekdays:
        return pd.period_range(last + 1, periods=horizon, freq=last.freq)
    closed = pd.DatetimeIndex(list(holidays))
    span = 2 * horizon + 7
    while True:
        days = pd.period_range(last + 1, periods=span, freq=last.freq)
        if weekdays:
            days = days[days.day_of_week < 5]
        days = days[~_days(days).isin(closed)]
        if len(days) >= horizon:
            return days[:horizon]
        span *= 2


# -- reading a period ---------------------------------------------------------------------------------------------------


def as_period(value: Any, freq: Any = None) -> pd.Period:
    """``value`` as a Period of ``freq``: a Period as it is (in ``freq``), else read from its text. A year before 1000
    written short ("1Q1", as pandas before 2.3 writes Dynare's first year) is read as the year it is ("0001Q1"), which
    those versions cannot parse."""
    import re

    if isinstance(value, pd.Period):
        return value.asfreq(freq) if freq is not None else value
    text = str(value).strip()
    short = re.fullmatch(r"(\d{1,3})([QqMm])(\d{1,2})", text)
    if short:
        year, kind, n = int(short.group(1)), short.group(2).upper(), int(short.group(3))
        text = f"{year:04d}Q{n}" if kind == "Q" else f"{year:04d}-{n:02d}"
    return pd.Period(text, freq=freq)


def span_end(value: Any, freq: Any) -> pd.Period:
    """The last period of ``freq`` that ``value``, the end of a span, covers. An end written coarser than ``freq`` is
    its last period: ``"2002"`` on quarterly data is 2002Q4, on monthly data 2002-12; ``"2002Q1"`` on monthly data is
    2002-03. An end written at ``freq`` or finer, or a Period, is read as ``as_period`` reads it (a Period in its last
    period of ``freq``, as ``Period.asfreq`` gives it)."""
    if isinstance(value, pd.Period) or freq is None:
        return as_period(value, freq)
    text = str(value).strip()
    try:
        own = pd.Period(text)
    except (ValueError, TypeError):
        return as_period(value, freq)
    try:
        step = pd.Period(own.start_time, freq=freq)
    except (ValueError, TypeError):
        return as_period(value, freq)
    if (step.end_time - step.start_time) < (own.end_time - own.start_time):  # the data's periods are shorter
        return own.asfreq(freq, how="end")
    return as_period(value, freq)
