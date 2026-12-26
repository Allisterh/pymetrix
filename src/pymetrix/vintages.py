"""Real-time data: every vintage of a series, and how its figures were revised.

    gdp = read_vintages("GDPC1")                         # every ALFRED vintage (needs a FRED API key)
    gdp = read_vintages("GDPC1", vintages=["2020-01-30", "2021-07-29"])   # the data as they stood on those days
    tables = read_vintages(["GDPC1", "PAYEMS"])          # several series in one call: {"gdpc1": ..., "payems": ...}
    rgdp = read_vintages("philly://ROUTPUT")             # the Philadelphia Fed's real-time data set (no key)
    ea = read_vintages("ecb-rtd://Q.S0.S.G_GDPM_TO_C.E") # the ECB's Real-Time Database: euro area real GDP (no key)
    de = read_vintages("bbk-rt://Q.DE.Y.A.AG1.CA010.A.I") # the Bundesbank's real-time data: German real GDP (no key)
    us = read_vintages("oecd-rev://USA.Q.B1GQ_Q")         # the OECD's revisions database: monthly editions (no key)
    uk = read_vintages("ons-rt://ABMI")                   # the ONS's revisions triangle: UK quarterly GDP growth (no key)
    ca = read_vintages("boc-rt://GDP")                    # the Bank of Canada's real-time data: Canada's real GDP (no key)
    sc = read_vintages("statcan-rt://GDP")                # Statistics Canada's GDP vintages: every release since 2012 (no key)
    read_vintages("GDPC1", refresh=True)                 # ask ALFRED again rather than use the cached copy (cache=False: no cache)
    vintage_cache_info()                                 # what is kept: series, window, when fetched, size
    clear_vintage_cache(older_than=30)                   # forget copies fetched over 30 days ago (series=: one series')
    configure_vintage_cache(max_mb=200)                  # keep the cache under 200 MB, the oldest copies going first
    gdp.values                                           # rows: reference periods; columns: vintage dates
    gdp.as_of("2020-02-15")                              # the series as it stood that day
    gdp.first_release(), gdp.latest(), gdp.triangle()    # first estimates, latest, each release by number
    revision_analysis(gdp.transform("400*dlog"))         # revisions by release, news against noise (Mankiw-Shapiro)
    nowcast_backtest(..., vintages={"y": gdp})           # real-time evaluation: each day's vintage

A vintage table holds what was published when: its columns are the days the series was published or revised (ALFRED's
vintage dates), each the series as it stood from that day. A figure's first release is its value in the first vintage
that has it; its k-th release is its value in the k-th vintage that has it; its latest, the value in the last vintage.

ALFRED (the St. Louis Fed's archive of FRED data) is read through FRED's web service, ``fred/series/observations``
with ``realtime_start``, ``realtime_end`` and ``output_type=1`` (each value with the period of real time it held),
which needs an API key (free from FRED): ``FRED_API_KEY`` in the environment or ``pymetrix.connectors.set_api_key``.
The key is never kept in results, provenance or messages. Reading one vintage (``fred://GDPC1?vintage=...``) needs
none.

What ALFRED returns is kept on disk, in ``~/.pymetrix/cache/alfred`` (or under ``$PYMETRIX_HOME``), so the same request
is not sent again: a copy of every vintage (or of vintages up to a day not yet past when it was fetched) for a day
(``CACHE_DAYS``), since a new release adds a vintage; a copy of vintages all in the past for good, since ALFRED does
not change them. ``refresh=True`` asks ALFRED again and replaces the copy; ``cache=False`` neither reads nor writes it
(``pymetrix.connectors.configure_cache(enabled=False)`` turns it off for the session). Only ALFRED's observations and
the request without its key are kept: never the key. A table read from a copy says so (``cached``: when the copy was
fetched), as does the provenance of what is made from it (a revision analysis, a real-time backtest).
``vintage_cache_info()`` lists the copies kept, ``clear_vintage_cache`` forgets them (all, one series', or those
fetched before a given age) and ``configure_vintage_cache(max_mb=)`` sets a size limit for the session, kept by
removing the copies fetched longest ago whenever a new one is written (no limit unless one is set). Several series are read one after another,
with a pause between requests (``PAUSE`` seconds) to stay well inside FRED's limit of 120 requests a minute.

The Philadelphia Fed's Real-Time Data Set for Macroeconomists (RTDSM; ``pymetrix.ext.philly``) is read by giving an
address rather than a FRED ID: ``read_vintages("philly://ROUTPUT")`` gives every quarterly vintage of real output,
``"philly://RUC?vintages=monthly"`` every monthly vintage of the unemployment rate, as the same ``VintageTable``. The
Bank's workbooks name each vintage by its quarter or month (ROUTPUT65Q4, EMPLOY98M11); the table's columns are the
days those vintages stand for, the 15th of the quarter's middle month or of the month (1965Q4: 15 November 1965;
1998M11: 15 November 1998), as the RTDSM's documentation dates them. No key is needed; the workbook is kept in the
same cache, by the same rules, and its units and the Bank's terms are kept with the table (``units``, ``license``).

The ECB's Real-Time Database for the euro area (RTD; ``pymetrix.ext.ecb_rtd``) is read the same way, by an address:
``read_vintages("ecb-rtd://Q.S0.S.G_GDPM_TO_C.E")`` gives every vintage of euro area real GDP since January 2001, a
series named by its key in the ECB's RTD dataflow. The ECB's data service gives every version of each observation, with
the time it was published and the time it was deleted; the table's columns are the days of those publications. No key
is needed; the ECB sends the whole history in one answer (up to a minute for a long series: a request is given up
after 60 seconds, so try again if it times out), kept in the same cache
for a day, with the series' units and the ECB's terms (``units``, ``license``).

The Deutsche Bundesbank's real-time data for Germany (its dataflow BBKRT; ``pymetrix.ext.bbk_rt``) is read the same
way: ``read_vintages("bbk-rt://Q.DE.Y.A.AG1.CA010.A.I")`` gives every vintage of German real GDP since 2005 (from 1995
for other series), a series named by its key in BBKRT without the release. Each vintage is a series of its own there,
named by the day it was published; the table's columns are those days, each the series exactly as published then (the
early vintages cover a few recent years only, and the index base changes with the vintages). A release whose day the
Bundesbank did not record is dated the first of the next month. No key is needed; the answer is kept in the same cache
for a day, with the latest vintage's units and the Bundesbank's terms (``units``, ``license``).

The OECD's revisions database (short-term economic statistics revisions; ``pymetrix.ext.oecd_rev``) is read by an
address too: ``read_vintages("oecd-rev://USA.Q.B1GQ_Q")`` gives every monthly edition since February 1999 of US real
GDP, a series named by its key without the edition (area, frequency, measure; the unit and activity where a measure
has several). Each edition is a whole snapshot; the OECD names it by its month only, so its column is the last day of
that month, the first day it is sure to have been out (this month's, read before the month ends: the day it was read).
No key is needed; every edition comes in one answer, kept in the same cache for a day with the units and the OECD's terms.

The ONS's revisions triangles (``pymetrix.ext.ons_rt``) are read by name: ``read_vintages("ons-rt://ABMI")``
gives quarterly GDP growth as published every month since 1992 (``ABMI_ANNUAL``, ``MGDP``, ``IOP``,
``UNEMPLOYMENT_RATE``, ``AWE_TOTAL`` and the others in ``ons_rt.TRIANGLES``). The latest edition's workbook holds every vintage, a row each, named by the month it was
published and dated that month's last day (the latest, read before its month ends: the day it was read). No key is
needed; the workbook's vintages are kept in the same cache for a day, with the edition read and the ONS's terms.

The Bank of Canada's real-time data (``pymetrix.ext.boc_rt``) are the historical data kept with each of its staff's
quarterly projections, published with a five-year lag: ``read_vintages("boc-rt://GDP")`` gives Canada's real GDP as
the staff had it each quarter since 1986 (``PCPI``, ``URATE`` and the others in ``boc_rt.VARIABLES``). A projection's
periods before its quarter are its vintage (the forecasts are left out), dated the quarter's last day. No key is
needed; the answer is kept in the same cache for a day, with the Bank's terms.

Statistics Canada's GDP vintages (``pymetrix.ext.statcan_rt``) are its tables of every release: ``read_vintages(
"statcan-rt://GDP")`` gives real GDP, expenditure-based, as released each quarter since 30 November 2012, a column per
release dated the day it came out (``GDP_MONTHLY``, monthly GDP by industry since March 2015, and the others in
``statcan_rt.SERIES``; any series of the three tables by its table and coordinate, ``statcan-rt://36100431/1.1.1.10``).
No key is needed; the answer is kept in the same cache for a day, with the units and StatCan's licence.

Revision analysis follows Mankiw and Shapiro (1986) and Aruoba (2008): with ``r = final - first`` the revision,
"news" says the first release is an efficient forecast of the final value, so ``r`` is unrelated to the first release
(``r = a + b*first + e``, a = b = 0); "noise" says the first release is the final value measured with error, so ``r``
is unrelated to the final value (``r = a + b*final + e``, a = b = 0). Each is tested by OLS with an F test.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ._api import api
from .errors import DataError, NotFoundError, SpecificationError
from .output import Table
from ._maturity import maturity

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["RevisionAnalysis", "VintageError", "VintageTable", "clear_vintage_cache", "configure_vintage_cache", "read_vintages",
           "revision_analysis", "vintage_cache_dir", "vintage_cache_info"]

ALFRED_API = "https://api.stlouisfed.org/fred/series/observations"
EARLIEST, LATEST = "1776-07-04", "9999-12-31"  # ALFRED's whole real-time range
PAGE = 100000  # FRED's largest page of observations
CACHE_DAYS = 1.0  # how long a cached copy that a new vintage could change is used (days)
_LIMIT: dict[str, float | None] = {"max_mb": None}  # the cache's size limit for the session (configure_vintage_cache)
PAUSE = 0.5  # seconds between requests to FRED when reading several series (its limit: 120 a minute)


class VintageError(DataError):  # so a PyMetrixError and a ValueError, as before
    """Vintages that cannot be read or used as asked (no API key, no vintage before a day, a table of another series)."""


def _day(when: Any) -> pd.Timestamp:
    try:
        return pd.Timestamp(str(when)).normalize()
    except (ValueError, TypeError):  # pandas' DateParseError is a ValueError
        raise SpecificationError(f"{when!r} is not a day (e.g. 2024-03-31)") from None


_ADDRESS_SCHEMES = ("ecb-rtd://", "bbk-rt://", "oecd-rev://", "ons-rt://", "boc-rt://", "statcan-rt://")


def _address_options(source: str, vintages: Sequence[Any] | None, start: Any, end: Any) -> tuple[Any, Any, Any]:
    """``?vintage=``, ``?start=`` and ``?end=`` in a vintage address, as ``Dataset.read`` reads them, taken as the
    arguments of the same names (a vintage is the one day of ``vintages``); given both ways, they must agree."""
    query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(source).query))
    given = {"vintages": vintages, "start": start, "end": end}
    found = {"vintages": [query["vintage"]] if query.get("vintage") not in (None, "", "latest") else None,
             "start": query.get("start") or None, "end": query.get("end") or None}
    for name, value in found.items():
        if value is None:
            continue
        if given[name] is not None:
            same = ([_day(v) for v in given[name]] == [_day(v) for v in value]) if name == "vintages" else str(given[name]) == str(value)
            if not same:
                raise SpecificationError(f"{source}: {name} is given in the address and as an argument, differently")
        given[name] = value
    for v in given["vintages"] or ():
        _day(v)  # a day, or a SpecificationError that says so
    return given["vintages"], given["start"], given["end"]


@dataclass(frozen=True, eq=False)
class VintageTable:
    """A series' vintages: ``values`` has a row per reference period (a period index) and a column per vintage date
    (the day that vintage was published), each column the series as it stood from that day to the next vintage.
    ``source`` says where it came from; ``retrieved`` when."""

    variable: str
    values: pd.DataFrame
    source: str = ""
    retrieved: str = ""  # when the vintages were fetched (from ALFRED: the request's time, also for a cached copy)
    cached: str = ""  # set when read from a cached copy: where, and when that copy was fetched
    units: str = ""  # the series' units, where the provider gives them (the RTDSM's documentation)
    license: str = ""  # the provider's terms of use and the attribution it asks for

    def __post_init__(self) -> None:
        frame = self.values.copy()
        if not isinstance(frame.index, pd.PeriodIndex):
            frame.index = pd.PeriodIndex([pd.Period(str(p)) for p in frame.index])
        frame.columns = pd.DatetimeIndex(pd.to_datetime([str(c) for c in frame.columns])).normalize()
        frame = frame.astype(float).sort_index().sort_index(axis=1)
        frame = frame.loc[:, ~frame.columns.duplicated(keep="last")]
        frame.index.name, frame.columns.name = "period", "vintage"
        object.__setattr__(self, "values", frame)

    @classmethod
    def from_datasets(cls, vintages: Mapping[Any, Dataset], variable: str, source: str = "datasets") -> VintageTable:
        """From datasets of the same series as published on several days: {vintage date: dataset}."""
        columns = {}
        for when, data in vintages.items():
            if variable not in data.names:
                raise VintageError(f"the vintage of {when} has no series {variable!r}")
            columns[_day(when)] = data.frame[variable].astype(float)
        return cls(variable, pd.DataFrame(columns), source)

    # -- a copy of it, as a project keeps one -----------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready, every value exact (missing as None): what a project keeps of a vintage read
        (``VintageTable.from_dict`` reads it back)."""
        frame = self.values
        return {"variable": self.variable, "source": self.source, "retrieved": self.retrieved, "cached": self.cached,
                "units": self.units, "license": self.license, "freq": frame.index.freqstr,
                "periods": [str(p) for p in frame.index], "vintages": [c.strftime("%Y-%m-%d") for c in frame.columns],
                "values": [[None if v != v else float(v) for v in row] for row in frame.to_numpy(float)]}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> VintageTable:
        frame = pd.DataFrame([[np.nan if v is None else float(v) for v in row] for row in d["values"]],
                             index=pd.PeriodIndex([pd.Period(p, freq=d["freq"]) for p in d["periods"]]),
                             columns=pd.DatetimeIndex(pd.to_datetime(d["vintages"])), dtype=float)
        return cls(str(d["variable"]), frame, **{k: str(d.get(k) or "") for k in ("source", "retrieved", "cached", "units", "license")})

    def write(self, path: str | Path) -> Path:
        """Write the table to ``path`` as JSON, every value exact (the copy a project keeps of a vintage read, and a
        script exported with its inputs reads with ``VintageTable.read``). Returns the path."""
        path = Path(path)
        path.write_bytes(json.dumps({"format": 1, "table": self.to_dict()}, sort_keys=True).encode("utf-8"))
        return path

    @classmethod
    def read(cls, path: str | Path) -> VintageTable:
        """A table written by ``VintageTable.write``: the vintages exactly as they were, with their source and when
        they were retrieved, without asking the real-time database."""
        content = json.loads(Path(path).read_bytes())
        return cls.from_dict(content.get("table", content))

    # -- the vintages ----------------------------------------------------------------------------------------------

    @property
    def vintage_dates(self) -> list[pd.Timestamp]:
        return list(self.values.columns)

    @property
    def periods(self) -> pd.PeriodIndex:
        return pd.PeriodIndex(self.values.index)

    def vintage_on(self, when: Any) -> pd.Timestamp | None:
        """The date of the vintage in force on ``when`` (the latest published on or before it); None if none was."""
        day = _day(when)
        dates = [d for d in self.values.columns if d <= day]
        return dates[-1] if dates else None

    def as_of(self, when: Any) -> pd.Series:
        """The series as it stood on ``when``: the latest vintage published on or before that day (all missing if none
        was)."""
        used = self.vintage_on(when)
        if used is None:
            return pd.Series(np.nan, index=self.values.index, name=self.variable)
        return self.values[used].rename(self.variable)

    def release(self, k: int) -> pd.Series:
        """Each period's ``k``-th release (1: the first): its value in the k-th vintage that has a value for it."""
        if int(k) < 1:
            raise SpecificationError("releases are numbered from 1 (the first)")
        return self.triangle(int(k)).get(int(k), pd.Series(np.nan, index=self.values.index)).rename(f"release {int(k)}")

    def first_release(self) -> pd.Series:
        """Each period's first published value."""
        return self.release(1).rename("first release")

    def first_release_dates(self) -> pd.Series:
        """The day each period's first value was published (the first vintage that has it)."""
        has = self.values.notna().to_numpy()
        dates = np.array(self.values.columns, dtype="datetime64[ns]")
        out = [dates[np.argmax(row)] if row.any() else np.datetime64("NaT", "ns") for row in has]
        return pd.Series(pd.DatetimeIndex(out), index=self.values.index, name="first release date")

    def latest(self) -> pd.Series:
        """Each period's value in the latest vintage that has it."""
        return self.values.ffill(axis=1).iloc[:, -1].rename("latest") if self.values.shape[1] else pd.Series(dtype=float)

    def triangle(self, releases: int | None = None) -> pd.DataFrame:
        """The revision triangle: a row per period, a column per release number (1: first, 2: second...), each the
        period's value in that vintage that has it. ``releases``: the most to keep."""
        values = self.values.to_numpy(float)
        rows = []
        for row in values:
            seen = row[np.isfinite(row)]
            rows.append(seen[:releases] if releases else seen)
        width = max((len(r) for r in rows), default=0)
        out = np.full((len(rows), width), np.nan)
        for i, r in enumerate(rows):
            out[i, :len(r)] = r
        return pd.DataFrame(out, index=self.values.index, columns=pd.Index(range(1, width + 1), name="release"))

    def revisions(self, final: Any = "latest") -> pd.Series:
        """Each period's total revision: its ``final`` value (``"latest"``, or a release number) less its first release."""
        last = self.latest() if final == "latest" else self.release(int(final))
        return (last - self.first_release()).rename("revision")

    def transform(self, how: str, scale: float | None = None) -> VintageTable:
        """Each vintage transformed alike, within the vintage: ``"dlog"`` (log difference), ``"pch"`` (percent change),
        ``"d"`` (difference), or ``"400*dlog"``-style with a factor in front; ``scale`` multiplies the result."""
        factor, _, kind = how.replace(" ", "").rpartition("*")
        factor_value = float(factor) if factor else 1.0
        from ._calendar import on_calendar

        v = self.values
        if kind == "dlog":
            out = on_calendar(np.log(v), lambda f: f.diff())  # on the calendar: a reference period absent is a gap
        elif kind == "pch":
            out = 100 * on_calendar(v, lambda f: f.pct_change(fill_method=None))
        elif kind == "d":
            out = on_calendar(v, lambda f: f.diff())
        else:
            raise SpecificationError(f"transform is dlog, pch or d (with a factor, e.g. 400*dlog), not {how!r}")
        out = out * factor_value * (scale if scale is not None else 1.0)
        return VintageTable(self.variable, out, f"{self.source}; {how}" if self.source else how, self.retrieved, self.cached,
                            f"{how} of {self.units}" if self.units else "", self.license)

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        """The vintages (rows: periods; columns: vintage dates as text), or the table of the window's ``view``."""
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        frame = self.values.copy()
        frame.columns = [str(c.date()) for c in frame.columns]
        frame.index = frame.index.astype(str)
        return frame

    def to_dataset(self, when: Any = None) -> Dataset:
        """The series as a dataset: as of ``when`` (default: the latest vintage), then recorded as a historical
        vintage (``meta.vintage``)."""
        from .data import Dataset
        from .metadata import Variable, Vintage

        used = self.vintage_on(when) if when is not None else (self.values.columns[-1] if self.values.shape[1] else None)
        if used is None:
            raise VintageError(f"no vintage of {self.variable} was published by {when}")
        series = self.values[used].rename(self.variable)
        frame = series.to_frame()
        frame.index.name = "time"
        var = Variable(self.variable, units=self.units, source=self.source, vintage=Vintage(used.date()))
        data = Dataset.from_frame(frame, variables={self.variable: var})
        if self.license:
            from dataclasses import replace as _replace

            data = Dataset(data.frame, data.axes, data.variables, data.flags, _replace(data.meta, license=self.license))
        if when is None:
            return data
        from dataclasses import replace

        # a historical vintage: the series as published by that day, which the overview and results' provenance show
        request = {"policy": "as_of", "date": str(_day(when).date()), "vintages": {self.variable: str(used.date())}}
        return Dataset(data.frame, data.axes, data.variables, data.flags, replace(data.meta, vintage=request))

    def summary(self) -> Table:
        first = self.first_release_dates()
        periods = self.values.index
        notes = [f"{self.variable}: {len(periods)} periods ({periods[0]} to {periods[-1]}), {self.values.shape[1]} vintages "
                 f"({self.vintage_dates[0].date()} to {self.vintage_dates[-1].date()})" if len(periods) and self.values.shape[1] else self.variable]
        if self.source:
            notes.append(f"Source: {self.source}")
        if self.units:
            notes.append(f"Units: {self.units}")
        if self.license:
            notes.append(f"Terms: {self.license}")
        tail = self.triangle(4).tail(8)
        frame = pd.concat([tail, self.latest().reindex(tail.index).rename("latest"),
                           first.reindex(tail.index).dt.strftime("%Y-%m-%d").rename("first published")], axis=1)
        frame.columns = [f"release {c}" if isinstance(c, (int, np.integer)) else c for c in frame.columns]
        frame.index = frame.index.astype(str)
        return Table.from_frame(frame, title=f"Vintages of {self.variable} (latest periods)", notes=notes)

    def plot(self, periods: int = 24) -> Any:
        """The revision triangle of the last ``periods`` periods: each release less the first, by release number."""
        from .figures import Figure, Heatmap, Panel

        tri = self.triangle().tail(int(periods))
        revised = tri.sub(tri[1], axis=0) if 1 in tri.columns else tri
        revised.index = revised.index.astype(str)
        revised.columns = [str(c) for c in revised.columns]
        return Figure((Panel((Heatmap(revised, label="revision from the first release"),), xlabel="release",
                             ylabel="period"),), title=f"{self.variable}: revisions by release")

    def __repr__(self) -> str:
        return f"<VintageTable {self.variable}: {self.values.shape[0]} periods, {self.values.shape[1]} vintages>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


# ---------------------------------------------------------------------------------------------------------------------
# ALFRED


def _alfred_key(api_key: str | None, what: str = "reading ALFRED's vintages") -> str:
    from .connectors import api_key as stored

    key = api_key or stored("fred")
    if not key:
        raise VintageError(f"{what} needs a FRED API key (free, from fred.stlouisfed.org/docs/api/api_key.html): set "
                           "FRED_API_KEY in the environment or call pymetrix.connectors.set_api_key('fred', ...) before running "
                           "(a key given as api_key= is used for that call only, and never kept in the session's history, "
                           "script or project). Reading one vintage (fred://GDPC1?vintage=2020-01-30) uses the key too; without one it tries ALFRED's "
                           "public download.")
    return key


def _fetch(url: str, service: str = "ALFRED") -> dict[str, Any]:
    from .connectors import _redact_secrets, _url_secrets
    from .ext import connectors as transport

    hidden = _url_secrets(url)  # the key: never in an error, whatever the provider's message echoes
    try:
        payload = json.loads(transport._get(url))  # looked up when called: tests answer from recorded responses
    except ConnectionError as exc:
        raise VintageError(_redact_secrets(f"{service} could not be read: {exc}", values=hidden)) from None
    if "error_message" in payload:
        raise VintageError(_redact_secrets(f"FRED: {payload['error_message']}", values=hidden))
    return payload


def vintage_cache_dir() -> Path:
    """Where ALFRED's answers are kept: ``cache/alfred`` in ``~/.pymetrix`` (or ``$PYMETRIX_HOME``)."""
    from .connectors import cache_dir

    return cache_dir().parent / "alfred"


def _cache_path(sid: str, window: tuple[str, str]) -> Path:
    digest = hashlib.sha256(f"{sid}|{window[0]}|{window[1]}".encode()).hexdigest()[:16]
    return vintage_cache_dir() / f"{re.sub(r'[^A-Z0-9]+', '_', sid)}-{digest}.json"


def _cache_on(cache: bool) -> bool:
    from .connectors import _ENABLED

    return bool(cache) and bool(_ENABLED["on"])


def _from_cache(sid: str, window: tuple[str, str], request: str) -> tuple[list[dict[str, Any]], str] | None:
    """The observations of a cached copy still to be used, and when it was fetched; None to ask ALFRED."""
    path = _cache_path(sid, window)
    try:
        entry = json.loads(path.read_text(encoding="utf-8"))
        if entry.get("request") != request:
            return None
        fetched = datetime.fromisoformat(str(entry["fetched"]))
        rows = list(entry["observations"])
    except (OSError, ValueError, KeyError, TypeError):
        return None  # none, or unreadable: ask again
    final = window[1] != LATEST and pd.Timestamp(window[1]) < pd.Timestamp(fetched.date())  # vintages all past when fetched
    if not final and (datetime.now() - fetched).total_seconds() > CACHE_DAYS * 86400:
        return None
    return rows, fetched.isoformat(timespec="seconds")


def _cache_extra(sid: str, window: tuple[str, str]) -> dict[str, Any]:
    """What else a cached copy keeps (``_to_cache``'s ``extra``), {} if nothing."""
    try:
        return dict(json.loads(_cache_path(sid, window).read_text(encoding="utf-8")).get("extra") or {})
    except (OSError, ValueError, TypeError, AttributeError):
        return {}


def _to_cache(sid: str, window: tuple[str, str], request: str, rows: list[dict[str, Any]], fetched: str, key: str,
              series: str | None = None, extra: Mapping[str, Any] | None = None) -> None:
    """Keep ALFRED's observations and the request without its key (an answer that echoed the key has it taken out).
    ``series`` is the name listed (default ``sid``: a FRED ID; an RTDSM address for the Philadelphia Fed's); ``extra``,
    what else the copy keeps (``_cache_extra`` reads it: the ECB's units)."""
    from .connectors import _known_secrets

    entry = {"series": series or sid, "request": request, "fetched": fetched, "observations": rows}
    if extra:
        entry["extra"] = dict(extra)
    text = json.dumps(entry)
    for value in _known_secrets([key] if key else []):
        text = text.replace(value, "***")
    path = _cache_path(sid, window)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        return  # a cache that cannot be written is only slower
    if _LIMIT["max_mb"] is not None:
        _prune(float(_LIMIT["max_mb"]), keep=path)


def _entries() -> list[dict[str, Any]]:
    """Each copy kept: its series, window, when it was fetched, size and file (unreadable copies too, as such)."""
    folder = vintage_cache_dir()
    out: list[dict[str, Any]] = []
    for path in sorted(folder.glob("*.json")) if folder.is_dir() else []:
        try:
            size = path.stat().st_size
        except OSError:
            continue
        row: dict[str, Any] = {"series": "", "realtime_start": "", "realtime_end": "", "fetched": pd.NaT, "final": False,
                               "observations": 0, "bytes": size, "file": str(path)}
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
            parts = urllib.parse.urlsplit(str(entry.get("request", "")))
            query = dict(urllib.parse.parse_qsl(parts.query)) | dict(urllib.parse.parse_qsl(parts.fragment))
            fetched = pd.Timestamp(datetime.fromisoformat(str(entry["fetched"])))
            end = query.get("realtime_end", "")
            row |= {"series": str(entry.get("series", "")), "realtime_start": query.get("realtime_start", ""), "realtime_end": end,
                    "fetched": fetched, "observations": len(entry.get("observations") or []),
                    "final": bool(end) and end != LATEST and pd.Timestamp(end) < fetched.normalize()}
        except (OSError, ValueError, KeyError, TypeError):
            pass  # unreadable: listed with what is known (its file and size), and cleared like any other
        out.append(row)
    return out


@api("pymetrix:vintage_cache_info")
def vintage_cache_info() -> pd.DataFrame:
    """The copies of ALFRED's answers kept on disk (``vintage_cache_dir()``), one row each: the series, the window of
    real time asked for (``realtime_start``, ``realtime_end``), when the copy was fetched, whether it is ``final`` (its
    vintages all past when fetched: used for good), how many observations it holds, its size in bytes and its file.
    ``attrs["bytes"]`` is the total, ``attrs["max_mb"]`` the size limit (None: none)."""
    rows = _entries()
    frame = pd.DataFrame(rows, columns=["series", "realtime_start", "realtime_end", "fetched", "final", "observations", "bytes", "file"])
    frame.attrs |= {"folder": str(vintage_cache_dir()), "bytes": int(frame["bytes"].sum()) if len(frame) else 0,
                    "max_mb": _LIMIT["max_mb"]}
    return frame


@api("pymetrix:clear_vintage_cache")
def clear_vintage_cache(older_than: Any = None, series: str | Sequence[str] | None = None) -> int:
    """Forget copies of ALFRED's answers: all of them, or only those of ``series`` (FRED IDs, e.g. "GDPC1") and/or
    fetched more than ``older_than`` ago (days, or a ``pandas.Timedelta`` or text such as "12h"); returns how many
    went. The next ``read_vintages`` of a series whose copy went asks ALFRED again."""
    cutoff = None
    if older_than is not None:
        age = pd.Timedelta(days=float(older_than)) if isinstance(older_than, (int, float)) else pd.Timedelta(older_than)
        if age < pd.Timedelta(0):
            raise SpecificationError("older_than must not be negative")
        cutoff = pd.Timestamp(datetime.now()) - age
    wanted = None if series is None else {str(s).strip().upper() for s in ([series] if isinstance(series, str) else series)}
    gone = 0
    for row in _entries():
        if wanted is not None and row["series"].upper() not in wanted:
            continue
        if cutoff is not None and pd.notna(row["fetched"]) and row["fetched"] >= cutoff:
            continue
        try:
            Path(row["file"]).unlink()
            gone += 1
        except OSError:
            pass
    return gone


@api("pymetrix:configure_vintage_cache")
def configure_vintage_cache(max_mb: float | None = None) -> dict[str, Any]:
    """Set the size limit of the cache of ALFRED's answers for the session (``max_mb``, megabytes; None: no limit, as
    at the start). Over it, the copies fetched longest ago are removed, now and whenever a new copy is written (never
    the one just written). Returns the settings: the limit, the folder and the size kept now."""
    if max_mb is not None and float(max_mb) <= 0:
        raise SpecificationError("max_mb must be positive (None: no limit)")
    _LIMIT["max_mb"] = None if max_mb is None else float(max_mb)
    if _LIMIT["max_mb"] is not None:
        _prune(float(_LIMIT["max_mb"]))
    return {"max_mb": _LIMIT["max_mb"], "folder": str(vintage_cache_dir()), "bytes": sum(r["bytes"] for r in _entries())}


def _prune(max_mb: float, keep: Path | None = None) -> int:
    """Remove the copies fetched longest ago (unreadable ones first) until the cache is within ``max_mb``."""
    rows = _entries()
    total, limit = sum(r["bytes"] for r in rows), max_mb * 1024 * 1024
    rows.sort(key=lambda r: (pd.notna(r["fetched"]), r["fetched"] if pd.notna(r["fetched"]) else pd.Timestamp.min, r["file"]))
    gone = 0
    for row in rows:
        if total <= limit:
            break
        if keep is not None and Path(row["file"]) == keep:
            continue
        try:
            Path(row["file"]).unlink()
        except OSError:
            continue
        total -= row["bytes"]
        gone += 1
    return gone


def _observations(sid: str, window: tuple[str, str], key: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    offset = 0
    while True:
        query = {"series_id": sid, "realtime_start": window[0], "realtime_end": window[1], "output_type": 1, "file_type": "json",
                 "limit": PAGE, "offset": offset, "api_key": key}
        payload = _fetch(f"{ALFRED_API}?{urllib.parse.urlencode(query)}")
        found = payload.get("observations", [])
        rows += found
        offset += len(found)
        if not found or offset >= int(payload.get("count", offset)):
            break
    return rows


@maturity("beta")
@api("pymetrix:read_vintages", secrets=("api_key",))
def read_vintages(series: str | Sequence[str], vintages: Sequence[Any] | None = None, start: Any = None, end: Any = None,
                  api_key: str | None = None, cache: bool = True, refresh: bool = False) -> Any:
    """Every ALFRED vintage of FRED series ``series`` (e.g. "GDPC1"), or the data as they stood on each day of
    ``vintages``: a ``VintageTable`` with a row per period and a column per vintage date. ``start`` and ``end``
    (periods) keep the periods between them. A list of series reads each in turn (a pause between requests) and gives
    {name: VintageTable}, each named as ``fred://`` names it (gdpc1). Needs a FRED API key (``FRED_API_KEY``,
    ``set_api_key``, or ``api_key``, which is used for the request only and never kept: the recorded step, its Python
    and the project leave it out, so a replay uses ``FRED_API_KEY`` or ``set_api_key``).

    ALFRED's answers are kept on disk (``vintage_cache_dir()``; never the key): a copy that a new vintage could change
    is used for a day, one of past vintages for good. ``refresh`` asks ALFRED again; ``cache=False`` uses no copy and
    keeps none. A table read from a copy says so (``cached``), and when it was fetched (``retrieved``).

    An address ``philly://VARIABLE`` (e.g. "philly://ROUTPUT"; ``?vintages=monthly`` for the monthly vintages) reads
    the Philadelphia Fed's Real-Time Data Set for Macroeconomists instead, with no key: the same table, its columns
    the days the vintages stand for (the 15th of a quarterly vintage's middle month, of a monthly vintage's month),
    named as ``philly://`` names it (routput), with the RTDSM's units and the Bank's terms (``units``, ``license``).
    An address ``ecb-rtd://KEY`` (e.g. "ecb-rtd://Q.S0.S.G_GDPM_TO_C.E") reads the ECB's Real-Time Database for the
    euro area, with no key: every vintage since 2001, its columns the days the ECB published them, named by the key
    (q_s0_s_g_gdpm_to_c_e), with the ECB's units and terms. An address ``bbk-rt://KEY`` (e.g.
    "bbk-rt://Q.DE.Y.A.AG1.CA010.A.I") reads the Deutsche Bundesbank's real-time data for Germany (its dataflow BBKRT),
    with no key: each vintage as the Bundesbank published it, dated that day (the first of the next month where it
    gives no day), named by the key (q_de_y_a_ag1_ca010_a_i), with the latest vintage's units and the Bundesbank's
    terms. An address ``oecd-rev://KEY`` (e.g. "oecd-rev://USA.Q.B1GQ_Q") reads the OECD's revisions database, with no key: every monthly edition since 1999,
    each dated the last day of its month, named by the key (usa_q_b1gq_q). An address ``ons-rt://NAME`` (ABMI,
    MGDP, IOP, CA_BALANCE, ... as in ``ons_rt.TRIANGLES``) reads the ONS's revisions triangles, with no key: each vintage dated the last day
    of the month it was published, named as the triangle (abmi). An address ``boc-rt://CODE`` (GDP, PCPI, URATE, ... as in
    ``boc_rt.VARIABLES``) reads the Bank of Canada's real-time data, with no key: the history kept with each of its
    staff's quarterly projections, dated the quarter's last day, named as the variable (gdp). An address ``statcan-rt://NAME``
    (GDP, GDP_MONTHLY, ... as in ``statcan_rt.SERIES``, or a table and coordinate, 36100431/1.1.1.30) reads
    Statistics Canada's GDP vintages, with no key: every release since 2012 (monthly GDP: 2015), dated the day it was
    released, named as given (gdp). A list may mix FRED IDs and addresses."""
    if not isinstance(series, str):
        ids = [str(s) for s in series]
        if not ids:
            raise SpecificationError("give FRED series IDs, e.g. ['GDPC1', 'PAYEMS']")
        out: dict[str, VintageTable] = {}
        asked = False
        for sid in ids:
            if asked and PAUSE > 0:
                time.sleep(PAUSE)  # polite: FRED allows 120 requests a minute
            table, asked = _read_one(sid, vintages, start, end, api_key, cache, refresh)
            if table.variable in out:
                raise SpecificationError(f"{sid} is given twice")
            out[table.variable] = table
        return out
    return _read_one(series, vintages, start, end, api_key, cache, refresh)[0]


def _read_boc_rt(source: str, vintages: Sequence[Any] | None, start: Any, end: Any, cache: bool,
                 refresh: bool) -> tuple[VintageTable, bool]:
    """One variable's vintages in the Bank of Canada's staff projections (``boc-rt://GDP``), and whether the Bank was
    asked (not a cached copy).

    The Bank gives every projection in one answer, so their historical data (vintage, period, value) are cached as
    ALFRED's answers are, for a day; the vintages chosen (``vintages``) are taken from them, each the projection in
    force on that day (a projection dated its quarter's last day)."""
    from .ext import boc_rt
    from .ext.connectors import _ident

    code, _query = boc_rt.address(source)
    canonical = f"boc-rt://{code}"
    window = (EARLIEST, LATEST)  # every vintage: the Bank answers with all of them
    url = boc_rt.GROUP.format(code=code.lower())
    cache_key = canonical.upper()
    use = _cache_on(cache)
    found = _from_cache(cache_key, window, url) if use and not refresh else None
    if found is not None:
        rows, fetched = found
        cached = f"a cached copy of the Bank of Canada's answer (fetched {fetched}; {_cache_path(cache_key, window).name})"
        asked = False
    else:
        try:
            content = boc_rt.download(url)
        except ConnectionError as exc:
            raise VintageError(f"the Bank of Canada's staff projections could not be read for {code}: {exc}") from None
        try:
            rows = boc_rt.parse_projections(content, code)
        except NotFoundError as exc:
            raise VintageError(str(exc)) from None
        fetched, cached, asked = datetime.now().isoformat(timespec="seconds"), "", True
        if use and rows:
            _to_cache(cache_key, window, url, rows, fetched, "", series=canonical)
    try:
        values = boc_rt.projections_table(rows, code)
    except Exception as exc:  # noqa: BLE001 - no vintages: said as a VintageError, as for ALFRED
        raise VintageError(str(exc)) from None
    quarters = sorted({str(r["vintage"]) for r in rows}, key=lambda q: pd.Period(q, freq="Q"))
    chosen = sorted({_day(v) for v in vintages}) if vintages else []
    if chosen:  # each day: the projection then in force (all missing before the first)
        cols = {}
        for day in chosen:
            live = [c for c in values.columns if c <= day]
            cols[day] = values[live[-1]] if live else pd.Series(np.nan, index=values.index)
        values = pd.DataFrame(cols)
    if start is not None or end is not None:
        periods = values.index
        lo = pd.Period(str(start), freq=periods.freq) if start is not None else periods[0]
        from ._calendar import span_end
        hi = span_end(end, periods.freq) if end is not None else periods[-1]
        values = values.loc[(values.index >= lo) & (values.index <= hi)]
    which = (f"projections in force on {', '.join(str(c.date()) for c in chosen)}" if chosen else
             f"every projection, {quarters[0]} to {quarters[-1]}")
    note = (f"{boc_rt.SOURCE}: {code} ({which}; each projection's history, its forecasts left out, dated its "
            f"quarter's last day)")
    return VintageTable(_ident(code), values, note, fetched, cached, boc_rt.VARIABLES[code].units, boc_rt.TERMS), asked


def _read_statcan_rt(source: str, vintages: Sequence[Any] | None, start: Any, end: Any, cache: bool,
                     refresh: bool) -> tuple[VintageTable, bool]:
    """One series' releases in Statistics Canada's GDP vintage tables (``statcan-rt://GDP``), and whether StatCan was
    asked (not a cached copy).

    StatCan gives every release in one answer (after the table's description), so the observations (release, period,
    value) are cached as ALFRED's answers are, for a day, with the frequency, units and label; the vintages chosen
    (``vintages``) are taken from them, each the release in force on that day."""
    from .ext import statcan_rt

    table, coordinate, name, _query = statcan_rt.address(source)
    canonical = f"statcan-rt://{name}"
    window = (EARLIEST, LATEST)  # every release: StatCan answers with all of them
    url = f"{statcan_rt.DATA}?productId={table}&coordinate={coordinate}"
    cache_key = canonical.upper()
    use = _cache_on(cache)
    found = _from_cache(cache_key, window, url) if use and not refresh else None
    if found is not None:
        rows, fetched = found
        cached = f"a cached copy of Statistics Canada's answer (fetched {fetched}; {_cache_path(cache_key, window).name})"
        asked, info = False, {k: str(v) for k, v in _cache_extra(cache_key, window).items()}
    else:
        try:
            rows, described, scale = statcan_rt.read(table, coordinate)
        except ConnectionError as exc:
            raise VintageError(f"Statistics Canada's GDP vintages could not be read for {name}: {exc}") from None
        except NotFoundError as exc:
            raise VintageError(str(exc)) from None
        info = {"freq": described["freq"], "units": statcan_rt.units(described, scale),
                "label": statcan_rt.label(name, described)}
        fetched, cached, asked = datetime.now().isoformat(timespec="seconds"), "", True
        if use and rows:
            _to_cache(cache_key, window, url, rows, fetched, "", series=canonical, extra=info)
    try:
        values = statcan_rt.releases_table(rows, info["freq"])
    except Exception as exc:  # noqa: BLE001 - no vintages: said as a VintageError, as for ALFRED
        raise VintageError(str(exc)) from None
    days = list(values.columns)
    chosen = sorted({_day(v) for v in vintages}) if vintages else []
    if chosen:  # each day: the release then in force (all missing before the first)
        cols = {}
        for day in chosen:
            live = [c for c in values.columns if c <= day]
            cols[day] = values[live[-1]] if live else pd.Series(np.nan, index=values.index)
        values = pd.DataFrame(cols)
    if start is not None or end is not None:
        periods = values.index
        lo = pd.Period(str(start), freq=periods.freq) if start is not None else periods[0]
        from ._calendar import span_end
        hi = span_end(end, periods.freq) if end is not None else periods[-1]
        values = values.loc[(values.index >= lo) & (values.index <= hi)]
    which = (f"releases in force on {', '.join(str(c.date()) for c in chosen)}" if chosen else
             f"every release, {days[0].date()} to {days[-1].date()}")
    note = f"{statcan_rt.SOURCE}, table {table}, coordinate {coordinate}: {info.get('label', name)} ({which})"
    return VintageTable(statcan_rt.ident(name), values, note, fetched, cached, info.get("units", ""), statcan_rt.TERMS), asked


def _read_one(series: str, vintages: Sequence[Any] | None, start: Any, end: Any, api_key: str | None, cache: bool,
              refresh: bool) -> tuple[VintageTable, bool]:
    """One series' vintages, and whether ALFRED was asked (not a cached copy)."""
    if str(series).strip().lower().startswith(_ADDRESS_SCHEMES):
        vintages, start, end = _address_options(str(series).strip(), vintages, start, end)
    if str(series).strip().lower().startswith("philly://"):
        return _read_philly(str(series).strip(), vintages, start, end, cache, refresh)
    if str(series).strip().lower().startswith("ecb-rtd://"):
        return _read_ecb_rtd(str(series).strip(), vintages, start, end, cache, refresh)
    if str(series).strip().lower().startswith("bbk-rt://"):
        return _read_bbk_rt(str(series).strip(), vintages, start, end, cache, refresh)
    if str(series).strip().lower().startswith("oecd-rev://"):
        return _read_oecd_rev(str(series).strip(), vintages, start, end, cache, refresh)
    if str(series).strip().lower().startswith("ons-rt://"):
        return _read_ons_rt(str(series).strip(), vintages, start, end, cache, refresh)
    if str(series).strip().lower().startswith("boc-rt://"):
        return _read_boc_rt(str(series).strip(), vintages, start, end, cache, refresh)
    if str(series).strip().lower().startswith("statcan-rt://"):
        return _read_statcan_rt(str(series).strip(), vintages, start, end, cache, refresh)
    from .connectors import redact
    from .ext.connectors import _from_dates, _ident

    sid = str(series).strip().upper()
    if not sid:
        raise SpecificationError("give a FRED series ID, e.g. GDPC1")
    key = _alfred_key(api_key)
    chosen = sorted({_day(v) for v in vintages}) if vintages else []
    window = (str(chosen[0].date()), str(chosen[-1].date())) if chosen else (EARLIEST, LATEST)
    request = redact(f"{ALFRED_API}?{urllib.parse.urlencode({'series_id': sid, 'realtime_start': window[0], 'realtime_end': window[1], 'output_type': 1})}")
    use = _cache_on(cache)
    found = _from_cache(sid, window, request) if use and not refresh else None
    if found is not None:
        rows, fetched = found
        cached = f"a cached copy of ALFRED's answer (fetched {fetched}; {_cache_path(sid, window).name})"
        asked = False
    else:
        rows = _observations(sid, window, key)
        fetched, cached, asked = datetime.now().isoformat(timespec="seconds"), "", True
        if use and rows:
            _to_cache(sid, window, request, rows, fetched, key)
    if not rows:
        raise VintageError(f"ALFRED returned no observations of {sid}")
    obs = pd.DataFrame(rows)
    obs["value"] = pd.to_numeric(obs["value"].replace(".", np.nan), errors="coerce")
    dates = pd.DatetimeIndex(pd.to_datetime(sorted(set(obs["date"]))))
    periods = _from_dates(dates)
    period_of = dict(zip(dates.strftime("%Y-%m-%d"), periods))
    starts = pd.to_datetime(obs["realtime_start"])
    ends = pd.to_datetime(obs["realtime_end"].replace(LATEST, "2262-04-11"))
    columns = chosen or sorted(set(starts))
    table = pd.DataFrame(np.nan, index=periods, columns=pd.DatetimeIndex(columns))
    values = np.full(table.shape, np.nan)
    row = {p: i for i, p in enumerate(periods)}
    cols = np.array(table.columns, dtype="datetime64[ns]")
    for d, s, e, v in zip(obs["date"], starts, ends, obs["value"]):
        live = (cols >= np.datetime64(s)) & (cols <= np.datetime64(e))
        values[row[period_of[str(d)[:10]]], live] = v
    frame = pd.DataFrame(values, index=periods, columns=table.columns)
    if start is not None or end is not None:
        lo = pd.Period(str(start), freq=periods.freq) if start is not None else periods[0]
        from ._calendar import span_end
        hi = span_end(end, periods.freq) if end is not None else periods[-1]
        frame = frame.loc[(frame.index >= lo) & (frame.index <= hi)]
    note = f"ALFRED, Federal Reserve Bank of St. Louis: {sid}" + (f", vintages of {', '.join(str(c.date()) for c in chosen)}" if chosen else ", every vintage")
    return VintageTable(_ident(sid), frame, note, fetched, cached), asked


# ---------------------------------------------------------------------------------------------------------------------
# the Philadelphia Fed's Real-Time Data Set for Macroeconomists


def _read_philly(source: str, vintages: Sequence[Any] | None, start: Any, end: Any, cache: bool,
                 refresh: bool) -> tuple[VintageTable, bool]:
    """One RTDSM variable's vintages (``philly://ROUTPUT``), and whether the Bank was asked (not a cached copy).

    The workbook is cached as ALFRED's answers are: as observations (period, vintage, value; the missing left out)
    with the window of real time they cover. Every vintage: a copy used for a day. Chosen days: the vintages in force
    on some day between the first and the last, a copy used for good once that last day was past when fetched."""
    from .ext import philly
    from .ext.connectors import _ident

    variable, query = philly.address(source)
    by = philly.vintage_frequency(query.get("vintages"))
    data_freq = philly.data_frequency(variable, query.get("data"))
    url = philly.workbook_url(variable, by, data_freq)
    params = {**({"vintages": "monthly"} if by == "M" else {}), **({"data": query["data"]} if query.get("data") else {})}
    canonical = f"philly://{variable}" + (f"?{urllib.parse.urlencode(params)}" if params else "")  # as listed in the cache
    chosen = sorted({_day(v) for v in vintages}) if vintages else []
    window = (str(chosen[0].date()), str(chosen[-1].date())) if chosen else (EARLIEST, LATEST)
    request = f"{url}#{urllib.parse.urlencode({'realtime_start': window[0], 'realtime_end': window[1]})}"
    key = canonical.upper()
    use = _cache_on(cache)
    found = _from_cache(key, window, request) if use and not refresh else None
    if found is not None:
        rows, fetched = found
        cached = f"a cached copy of the Philadelphia Fed's workbook (fetched {fetched}; {_cache_path(key, window).name})"
        asked = False
        wide = pd.DataFrame(rows)
        labels = sorted(set(wide["vintage"]), key=philly.vintage_date) if len(wide) else []
        frame = wide.pivot(index="period", columns="vintage", values="value").astype(float)
        frame.index = pd.PeriodIndex([pd.Period(str(p)) for p in frame.index])
        frame = frame.sort_index()[labels]
    else:
        try:
            content = philly.download(url)
        except ConnectionError as exc:
            raise VintageError(f"the Philadelphia Fed's workbook of {variable} could not be read: {exc}") from None
        frame = philly.parse_workbook(content, variable)
        fetched, cached, asked = datetime.now().isoformat(timespec="seconds"), "", True
        if chosen:  # the vintages in force on some day of the window: the one at its start, and those dated within it
            dates = [philly.vintage_date(c) for c in frame.columns]
            first = max((i for i, d in enumerate(dates) if d <= chosen[0]), default=0)
            frame = frame[[c for i, (c, d) in enumerate(zip(frame.columns, dates)) if i >= first and d <= chosen[-1]]]
        if use and frame.size:
            grid = frame.to_numpy(float)
            rows = [{"period": str(p), "vintage": str(v), "value": float(grid[i, j])}
                    for i, p in enumerate(frame.index) for j, v in enumerate(frame.columns) if np.isfinite(grid[i, j])]
            # a period no vintage of the window has a value for: kept once, as missing, so the copy has every period
            rows += [{"period": str(p), "vintage": str(frame.columns[0]), "value": None}
                     for i, p in enumerate(frame.index) if not np.isfinite(grid[i]).any()]
            _to_cache(key, window, request, rows, fetched, "", series=canonical)
    if not frame.shape[1]:
        raise VintageError(f"the Philadelphia Fed's workbook holds no vintage of {variable}" + (" by then" if chosen else ""))
    days = pd.DatetimeIndex([philly.vintage_date(c) for c in frame.columns])
    values = pd.DataFrame(frame.to_numpy(float), index=frame.index, columns=days)
    labels = list(frame.columns)
    if chosen:  # each day: the vintage then in force (all missing before the first)
        cols = {}
        for day in chosen:
            live = [i for i, d in enumerate(days) if d <= day]
            cols[day] = values.iloc[:, live[-1]] if live else pd.Series(np.nan, index=values.index)
        values = pd.DataFrame(cols)
    if start is not None or end is not None:
        periods = values.index
        lo = pd.Period(str(start), freq=periods.freq) if start is not None else periods[0]
        from ._calendar import span_end
        hi = span_end(end, periods.freq) if end is not None else periods[-1]
        values = values.loc[(values.index >= lo) & (values.index <= hi)]
    kind = "monthly" if by == "M" else "quarterly"
    which = (f"vintages in force on {', '.join(str(c.date()) for c in chosen)}" if chosen else
             f"every {kind} vintage, {labels[0]} to {labels[-1]}")
    dated = "the 15th of its month" if by == "M" else "the 15th of its quarter's middle month"
    note = f"{philly.SOURCE}: {variable} ({which}; each vintage dated {dated})"
    info = philly.VARIABLES.get(variable)
    return VintageTable(_ident(variable), values, note, fetched, cached, info[1] if info else "", philly.TERMS), asked


# ---------------------------------------------------------------------------------------------------------------------
# the ECB's Real-Time Database for the euro area


def _read_ecb_rtd(source: str, vintages: Sequence[Any] | None, start: Any, end: Any, cache: bool,
                  refresh: bool) -> tuple[VintageTable, bool]:
    """One RTD series' vintages (``ecb-rtd://Q.S0.S.G_GDPM_TO_C.E``), and whether the ECB was asked (not a cached copy).

    The ECB gives a series' whole history in one answer, so its publications (day, period, value) are cached as
    ALFRED's answers are, for a day; the vintages chosen (``vintages``) are taken from them, each the one in force on
    that day."""
    from .ext import ecb_rtd
    from .ext.connectors import _ident

    key, _query = ecb_rtd.address(source)
    canonical = f"ecb-rtd://{key}"
    window = (EARLIEST, LATEST)  # the whole history: the ECB answers with every version of every observation
    url = ecb_rtd.HISTORY.format(key=key)
    cache_key = canonical.upper()
    use = _cache_on(cache)
    found = _from_cache(cache_key, window, url) if use and not refresh else None
    if found is not None:
        events, fetched = found
        cached = f"a cached copy of the ECB's answer (fetched {fetched}; {_cache_path(cache_key, window).name})"
        asked, units = False, str(_cache_extra(cache_key, window).get("units", ""))
        if not units:  # the description failed when the copy was made (it is {} offline): ask again
            units = ecb_rtd.describe(key).get("units", "")
    else:
        try:
            content = ecb_rtd.download_series(key)
        except ConnectionError as exc:
            raise VintageError(f"the ECB's Real-Time Database could not be read for {key}: {exc}") from None
        events = ecb_rtd.history_events(content, key)
        fetched, cached, asked = datetime.now().isoformat(timespec="seconds"), "", True
        units = ecb_rtd.describe(key).get("units", "")
        if use and events:
            _to_cache(cache_key, window, url, events, fetched, "", series=canonical, extra={"units": units})
    try:
        values = ecb_rtd.history_table(events, key)
    except Exception as exc:  # noqa: BLE001 - no vintages: said as a VintageError, as for ALFRED
        raise VintageError(str(exc)) from None
    chosen = sorted({_day(v) for v in vintages}) if vintages else []
    if chosen:  # each day: the vintage then in force (all missing before the first)
        cols = {}
        for day in chosen:
            live = [c for c in values.columns if c <= day]
            cols[day] = values[live[-1]] if live else pd.Series(np.nan, index=values.index)
        values = pd.DataFrame(cols)
    if start is not None or end is not None:
        periods = values.index
        lo = pd.Period(str(start), freq=periods.freq) if start is not None else periods[0]
        from ._calendar import span_end
        hi = span_end(end, periods.freq) if end is not None else periods[-1]
        values = values.loc[(values.index >= lo) & (values.index <= hi)]
    days = sorted({str(e["day"]) for e in events})
    which = (f"vintages in force on {', '.join(str(c.date()) for c in chosen)}" if chosen else
             f"every vintage, {days[0]} to {days[-1]}")
    note = f"{ecb_rtd.SOURCE}: {key} ({which}; each vintage dated the day the ECB published it)"
    return VintageTable(_ident(key), values, note, fetched, cached, units, ecb_rtd.TERMS), asked


# the Deutsche Bundesbank's real-time data for Germany


def _read_bbk_rt(source: str, vintages: Sequence[Any] | None, start: Any, end: Any, cache: bool,
                 refresh: bool) -> tuple[VintageTable, bool]:
    """One BBKRT series' vintages (``bbk-rt://Q.DE.Y.A.AG1.CA010.A.I``), and whether the Bundesbank was asked (not a
    cached copy).

    The Bundesbank gives every vintage of a series in one answer; its vintages (each the series as published that day)
    are cached as ALFRED's answers are, for a day; the vintages chosen (``vintages``) are taken from them, each the one
    in force on that day. The table's units are the latest vintage's; the source says when they changed."""
    from .ext import bbk_rt
    from .ext.connectors import _ident

    key, _query = bbk_rt.address(source)
    canonical = f"bbk-rt://{key}"
    window = (EARLIEST, LATEST)  # every vintage: the Bundesbank answers them all for a key without the release
    url = bbk_rt.HISTORY.format(key=key)
    cache_key = canonical.upper()
    use = _cache_on(cache)
    found = _from_cache(cache_key, window, url) if use and not refresh else None
    if found is not None:
        releases, fetched = found
        cached = f"a cached copy of the Bundesbank's answer (fetched {fetched}; {_cache_path(cache_key, window).name})"
        asked = False
    else:
        try:
            content = bbk_rt.download(url)
        except ConnectionError as exc:
            raise VintageError(f"the Bundesbank's real-time data could not be read for {key}: {exc}") from None
        releases = bbk_rt.history_releases(content, key)
        fetched, cached, asked = datetime.now().isoformat(timespec="seconds"), "", True
        if use and releases:
            _to_cache(cache_key, window, url, releases, fetched, "", series=canonical)
    try:
        values = bbk_rt.history_table(releases, key)
    except Exception as exc:  # noqa: BLE001 - no vintages: said as a VintageError, as for ALFRED
        raise VintageError(str(exc)) from None
    chosen = sorted({_day(v) for v in vintages}) if vintages else []
    if chosen:  # each day: the vintage then in force (all missing before the first)
        cols = {}
        for day in chosen:
            live = [c for c in values.columns if c <= day]
            cols[day] = values[live[-1]] if live else pd.Series(np.nan, index=values.index)
        values = pd.DataFrame(cols)
    if start is not None or end is not None:
        periods = values.index
        lo = pd.Period(str(start), freq=periods.freq) if start is not None else periods[0]
        from ._calendar import span_end
        hi = span_end(end, periods.freq) if end is not None else periods[-1]
        values = values.loc[(values.index >= lo) & (values.index <= hi)]
    days = sorted(str(r["day"]) for r in releases)
    which = (f"vintages in force on {', '.join(str(c.date()) for c in chosen)}" if chosen else
             f"every vintage, {days[0]} to {days[-1]}")
    changes = bbk_rt.unit_changes(releases)
    units = changes[-1][0] if changes else ""
    based = ("; units by vintage: " + ", ".join(f"{u or 'none given'} from {d}" for u, d in changes)) if len(changes) > 1 else ""
    note = (f"{bbk_rt.SOURCE}: {key} ({which}; each vintage dated the day the Bundesbank published it, the first of the "
            f"next month where it gives no day{based})")
    return VintageTable(_ident(key), values, note, fetched, cached, units, bbk_rt.TERMS), asked


# ---------------------------------------------------------------------------------------------------------------------
# the OECD's revisions database (short-term economic statistics revisions)


def _read_oecd_rev(source: str, vintages: Sequence[Any] | None, start: Any, end: Any, cache: bool,
                   refresh: bool) -> tuple[VintageTable, bool]:
    """One series' editions in the OECD's revisions database (``oecd-rev://USA.Q.B1GQ_Q``), and whether the OECD was
    asked (not a cached copy).

    The OECD gives every edition in one answer, so its observations (edition, period, value) are cached as ALFRED's
    answers are, for a day; the vintages chosen (``vintages``) are taken from them, each the edition in force on that
    day (an edition dated the last day of its month)."""
    from .ext import oecd_rev
    from .ext.connectors import _ident

    key, _query = oecd_rev.address(source)
    canonical = f"oecd-rev://{oecd_rev.short(key)}"
    window = (EARLIEST, LATEST)  # every edition: the OECD answers with all of them
    url = oecd_rev.DATA.format(key=key)
    cache_key = canonical.upper()
    use = _cache_on(cache)
    found = _from_cache(cache_key, window, url) if use and not refresh else None
    if found is not None:
        rows, fetched = found
        cached = f"a cached copy of the OECD's answer (fetched {fetched}; {_cache_path(cache_key, window).name})"
        asked, info = False, {k: str(v) for k, v in _cache_extra(cache_key, window).items()}
    else:
        try:
            content = oecd_rev.download_series(key)
        except ConnectionError as exc:
            raise VintageError(f"the OECD's revisions database could not be read for {oecd_rev.short(key)}: {exc}") from None
        rows, info = oecd_rev.parse_editions(content, key)
        fetched, cached, asked = datetime.now().isoformat(timespec="seconds"), "", True
        if use and rows:
            _to_cache(cache_key, window, url, rows, fetched, "", series=canonical, extra=info)
    try:
        values = oecd_rev.editions_table(rows, key, fetched=fetched)
    except Exception as exc:  # noqa: BLE001 - no vintages: said as a VintageError, as for ALFRED
        raise VintageError(str(exc)) from None
    editions = sorted({str(r["edition"]) for r in rows})
    chosen = sorted({_day(v) for v in vintages}) if vintages else []
    if chosen:  # each day: the edition then in force (all missing before the first)
        cols = {}
        for day in chosen:
            live = [c for c in values.columns if c <= day]
            cols[day] = values[live[-1]] if live else pd.Series(np.nan, index=values.index)
        values = pd.DataFrame(cols)
    if start is not None or end is not None:
        periods = values.index
        lo = pd.Period(str(start), freq=periods.freq) if start is not None else periods[0]
        from ._calendar import span_end
        hi = span_end(end, periods.freq) if end is not None else periods[-1]
        values = values.loc[(values.index >= lo) & (values.index <= hi)]
    which = (f"editions in force on {', '.join(str(c.date()) for c in chosen)}" if chosen else
             f"every edition, {editions[0]} to {editions[-1]}")
    note = f"{oecd_rev.SOURCE}: {info.get('key', key)} ({which}; each edition dated the last day of its month, or the day it was read if sooner)"
    return VintageTable(_ident(oecd_rev.short(key)), values, note, fetched, cached, oecd_rev.units(info), oecd_rev.TERMS), asked


# ---------------------------------------------------------------------------------------------------------------------
# the ONS's revisions triangles for UK GDP


def _read_ons_rt(source: str, vintages: Sequence[Any] | None, start: Any, end: Any, cache: bool,
                 refresh: bool) -> tuple[VintageTable, bool]:
    """One of the ONS's revisions triangles (``ons-rt://ABMI``), and whether the ONS was asked (not a cached copy).

    The latest edition's workbook holds every vintage, so its observations (vintage month, period, value) are cached
    as ALFRED's answers are, for a day; the vintages chosen (``vintages``) are taken from them, each the one in force on
    that day (a vintage dated the last day of the month it was published)."""
    from .ext import ons_rt
    from .ext.connectors import _ident

    name, _query = ons_rt.address(source)
    canonical = f"ons-rt://{name}"
    window = (EARLIEST, LATEST)  # every vintage: the latest edition holds them all
    cache_key = canonical.upper()
    use = _cache_on(cache)
    request = ons_rt.PAGE.format(dataset=ons_rt.TRIANGLES[name].dataset)
    found = _from_cache(cache_key, window, request) if use and not refresh else None
    if found is not None:
        rows, fetched = found
        cached = f"a cached copy of the ONS's workbook (fetched {fetched}; {_cache_path(cache_key, window).name})"
        asked, edition = False, {k: str(v) for k, v in _cache_extra(cache_key, window).items()}
    else:
        try:
            edition = ons_rt.latest_edition(name)
            rows = ons_rt.parse_triangle(ons_rt.edition_file(edition["url"], fresh=refresh), name)
        except ConnectionError as exc:
            raise VintageError(f"the ONS's revisions triangles could not be read for {name}: {exc}") from None
        fetched, cached, asked = datetime.now().isoformat(timespec="seconds"), "", True
        if use and rows:
            _to_cache(cache_key, window, request, rows, fetched, "", series=canonical, extra=edition)
    try:
        values = ons_rt.triangle_table(rows, name, fetched=fetched)
    except Exception as exc:  # noqa: BLE001 - no vintages: said as a VintageError, as for ALFRED
        raise VintageError(str(exc)) from None
    months = sorted({str(r["vintage"]) for r in rows})
    chosen = sorted({_day(v) for v in vintages}) if vintages else []
    if chosen:  # each day: the vintage then in force (all missing before the first)
        cols = {}
        for day in chosen:
            live = [c for c in values.columns if c <= day]
            cols[day] = values[live[-1]] if live else pd.Series(np.nan, index=values.index)
        values = pd.DataFrame(cols)
    if start is not None or end is not None:
        periods = values.index
        lo = pd.Period(str(start), freq=periods.freq) if start is not None else periods[0]
        from ._calendar import span_end
        hi = span_end(end, periods.freq) if end is not None else periods[-1]
        values = values.loc[(values.index >= lo) & (values.index <= hi)]
    which = (f"vintages in force on {', '.join(str(c.date()) for c in chosen)}" if chosen else
             f"every vintage, published {months[0]} to {months[-1]}")
    note = (f"{ons_rt.SOURCE}: {name}, edition {edition.get('edition', '')} ({which}; each vintage dated the last day "
            "of the month it was published, or the day it was read if sooner)")
    tri = ons_rt.TRIANGLES[name]
    return VintageTable(_ident(name), values, note, fetched, cached, tri.units, ons_rt.TERMS), asked


# ---------------------------------------------------------------------------------------------------------------------
# revision analysis


def _ols(y: np.ndarray, x: np.ndarray) -> dict[str, float]:
    """OLS of y on a constant and x, and the F test that both coefficients are zero."""
    from scipy import stats

    X = np.column_stack([np.ones(len(x)), x])
    n, k = X.shape
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    u = y - X @ beta
    s2 = float(u @ u) / (n - k)
    cov = s2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    F = float(beta @ np.linalg.solve(cov, beta)) / k
    return {"n": float(n), "constant": float(beta[0]), "constant se": float(se[0]), "slope": float(beta[1]), "slope se": float(se[1]),
            "F": F, "p-value": float(stats.f.sf(F, k, n - k))}


@dataclass(frozen=True, eq=False)
class RevisionAnalysis:
    """How a series' figures were revised: ``by_release`` (from the first release to each later one and to the final
    value: n, mean, standard deviation, mean absolute revision, the noise-to-signal ratio and the t statistic of the
    mean), and ``tests`` (Mankiw and Shapiro's news and noise regressions of the total revision)."""

    variable: str
    by_release: pd.DataFrame
    tests: pd.DataFrame
    revisions: pd.DataFrame  # by period: first release, final value and the revision
    vintages: VintageTable
    final: str = "latest"
    provenance: Any = field(default=None, repr=False)  # the vintages (source, dates, fingerprint), the periods compared and the method (pymetrix.metadata.Provenance)

    def summary(self) -> Table:
        frame = self.by_release.copy()
        frame.index = [str(i) for i in frame.index]
        notes = [f"{self.variable}: revisions from the first release; final value: {self.final}",
                 "noise/signal: the standard deviation of the revision over that of the final value"]
        news, noise = self.tests.loc["news"], self.tests.loc["noise"]
        notes.append(f"News (revision unrelated to the first release): F = {news['F']:.3f}, p = {news['p-value']:.4f}; "
                     f"noise (revision unrelated to the final value): F = {noise['F']:.3f}, p = {noise['p-value']:.4f}")
        return Table.from_frame(frame, title=f"Revisions: {self.variable}", notes=notes)

    def tests_table(self) -> Table:
        return Table.from_frame(self.tests, title="News or noise (Mankiw and Shapiro 1986)",
                                notes=["revision = constant + slope x (first release: news; final value: noise); F tests both are zero",
                                       "rejecting news: the first release could have been improved on with what was known; rejecting noise: "
                                       "the revisions are correlated with the final value"])

    def plot(self) -> Any:
        """The first release against the final value, and the revision triangle."""
        from .figures import Figure, Line, Panel

        r = self.revisions
        index = pd.PeriodIndex(r.index)
        first = Panel((Line(pd.Series(r["first release"].to_numpy(), index=index), "first release"),
                       Line(pd.Series(r["final"].to_numpy(), index=index), f"final ({self.final})", style="--")),
                      title=f"{self.variable}: first release and final")
        return Figure((first, *self.vintages.plot().panels), title=f"Revisions of {self.variable}")

    def __repr__(self) -> str:
        return f"<RevisionAnalysis {self.variable}: {len(self.revisions)} periods>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


@maturity("beta")
@api("pymetrix:revision_analysis")
def revision_analysis(vintages: VintageTable, releases: int = 4, final: Any = "latest", periods: tuple[Any, Any] | None = None) -> RevisionAnalysis:
    """Revisions of a series from its vintages: from the first release to releases 2 ... ``releases`` and to the
    ``final`` value ("latest" or a release number), over the periods between ``periods`` (first, last); and Mankiw
    and Shapiro's news and noise regressions of the total revision (first release to final)."""
    if isinstance(vintages, Mapping) and len(vintages) == 1:  # an archive of one series (read_vintage_file)
        vintages = next(iter(vintages.values()))
    if not isinstance(vintages, VintageTable):
        raise SpecificationError(f"give a VintageTable (read_vintages, or one series of read_vintage_file), not {type(vintages).__name__}")
    tri = vintages.triangle()
    last = vintages.latest() if final == "latest" else vintages.release(int(final))
    first = tri[1] if 1 in tri.columns else pd.Series(np.nan, index=tri.index)
    keep = pd.Series(True, index=tri.index)
    if periods is not None:
        freq = vintages.periods.freq
        lo = pd.Period(str(periods[0]), freq=freq) if periods[0] is not None else tri.index[0]
        from ._calendar import span_end
        hi = span_end(periods[1], freq) if periods[1] is not None else tri.index[-1]
        keep = (tri.index >= lo) & (tri.index <= hi)
    rows = {}
    targets = [(f"release {k}", tri[k]) for k in range(2, int(releases) + 1) if k in tri.columns] + [(f"final ({final})", last)]
    for label, later in targets:
        both = pd.concat([first, later, last], axis=1, keys=["first", "later", "last"])[keep].dropna()
        r = both["later"] - both["first"]
        n = len(r)
        sd = float(r.std(ddof=1)) if n > 1 else np.nan
        rows[label] = {"n": n, "mean": float(r.mean()) if n else np.nan, "sd": sd, "mean absolute": float(r.abs().mean()) if n else np.nan,
                       "noise/signal": sd / float(both["later"].std(ddof=1)) if n > 1 else np.nan,
                       "t (mean)": float(r.mean()) / (sd / np.sqrt(n)) if n > 1 and sd > 0 else np.nan}
    by_release = pd.DataFrame.from_dict(rows, orient="index")
    by_release.index.name = "revision to"
    both = pd.concat([first, last], axis=1, keys=["first release", "final"])[keep].dropna()
    both["revision"] = both["final"] - both["first release"]
    if len(both) < 4:
        raise VintageError(f"too few periods with a first release and a final value of {vintages.variable} ({len(both)})")
    tests = pd.DataFrame({"news": _ols(both["revision"].to_numpy(), both["first release"].to_numpy()),
                          "noise": _ols(both["revision"].to_numpy(), both["final"].to_numpy())}).T
    tests.index.name = "hypothesis"
    both.index.name = "period"
    from dataclasses import replace

    from ._capture import fingerprint, input_provenance

    dates = vintages.values.columns
    prov = input_provenance({"variable": vintages.variable, "source": vintages.source, "retrieved": vintages.retrieved,
                             **({"cached": vintages.cached} if vintages.cached else {}),
                             "vintages": [str(dates[0].date()), str(dates[-1].date()), len(dates)] if len(dates) else None,
                             "releases": int(releases), "final": str(final), "periods": [str(p) for p in periods] if periods else None},
                            {"type": "revision analysis", "tests": "news and noise regressions (Mankiw and Shapiro 1986)"},
                            wraps="pymetrix.revision_analysis")
    prov = replace(prov, data_fingerprint=fingerprint(vintages.values), nobs=len(both), sample=(str(both.index[0]), str(both.index[-1])),
                   sample_source="the periods with a first release and a final value")
    return RevisionAnalysis(vintages.variable, by_release, tests, both, vintages, str(final), prov)


def vintage_for(tables: Mapping[str, VintageTable], when: Any) -> dict[str, pd.Timestamp | None]:
    """The vintage date in force on ``when`` for each series."""
    return {name: t.vintage_on(when) for name, t in tables.items()}


def as_tables(vintages: Any) -> dict[str, VintageTable]:
    """{series: VintageTable} from one table (named by its ``variable``), a list of them (each named by its
    ``variable``), a dict of them, or an archive read from a file (``read_vintage_file``, also within a list)."""
    if vintages is None:
        return {}
    if isinstance(vintages, VintageTable):
        return {vintages.variable: vintages}
    if isinstance(vintages, (list, tuple)):
        listed: dict[str, VintageTable] = {}
        for table in vintages:
            if isinstance(table, Mapping):  # an archive read from a file (read_vintage_file): each of its tables
                for name, one in as_tables(table).items():
                    if name in listed:
                        raise SpecificationError(f"two vintage tables of {name}: give one per series")
                    listed[name] = one
                continue
            if not isinstance(table, VintageTable):
                raise SpecificationError(f"each of the vintages is a VintageTable (read_vintages), not {type(table).__name__}")
            if table.variable in listed:
                raise SpecificationError(f"two vintage tables of {table.variable}: give one per series")
            listed[table.variable] = table
        return listed
    if isinstance(vintages, Mapping):
        out = {}
        for name, table in vintages.items():
            if not isinstance(table, VintageTable):
                raise SpecificationError(f"the vintages of {name} are a VintageTable (read_vintages), not {type(table).__name__}")
            out[str(name)] = table
        return out
    raise SpecificationError(f"vintages is a VintageTable, a list of them or a dict of them by series, not {type(vintages).__name__}")
