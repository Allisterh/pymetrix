"""The Bank of Canada's real-time data, from its Staff Economic Projections database: boc-rt://.

    Dataset.read("boc-rt://GDP")                       # Canada's real GDP as the Bank's staff last had it
    Dataset.read("boc-rt://GDP?vintage=2009-03-31")    # the vintage in force that day (the projection of 2009Q1)
    read_vintages("boc-rt://PCPI")                     # every vintage of the CPI (pymetrix.vintages)

After each quarterly release of Canada's national accounts, the Bank of Canada's staff project the economy for the
Governing Council, and each projection keeps the historical data the staff had then. The Bank publishes these
projections, a year's four at a time with a five-year lag, through its Valet service: a group per variable
(``swp-gdp``), a series per projection (``SWP-GDP2009Q1``), from the early 1970s for some variables (``VARIABLES``).
A projection's observations before its quarter are historical data; those of its quarter and later are the staff's
forecasts. pymetrix keeps the historical data only: a vintage is a projection's history.

The Bank names a projection by its quarter alone; the staff prepare it around the end of that quarter, after the
national accounts are out, so its vintage is dated the quarter's last day (the projection of 2009Q1 on 2009-03-31,
holding data to 2008Q4). The values are as the staff kept them, which "might not correspond exactly to earlier data
vintages from Statistics Canada" (Champagne, Poulin-Bellisle and Sekkel, Staff Working Paper 2018-52): levels in
millions of dollars at annual rates (the real ones on each vintage's base year), indexes and deflators on each
vintage's base (1 or 100), and rates as fractions (0.056 is 5.6 percent). No key is needed. The data are the
Bank's, used under its terms of use (``TERMS``): each series' ``source`` attributes them.
"""

from __future__ import annotations

import json
import re
import urllib.parse
from datetime import datetime
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pandas as pd

from ..errors import NotFoundError, SpecificationError
from ..io.registry import Connector, register_reader
from ..metadata import Variable, Vintage

if TYPE_CHECKING:
    from ..data import Dataset

__all__ = ["GROUP", "TERMS", "VARIABLES", "address", "parse_projections", "projections_table", "read_boc_rt",
           "vintage_date"]

GROUP = "https://www.bankofcanada.ca/valet/observations/group/swp-{code}/json"
SOURCE = "Bank of Canada, Staff Economic Projections database (Valet)"
TERMS = ("Bank of Canada data, reused under the Bank's terms of use (www.bankofcanada.ca/terms): free to use and share, "
         "with the Bank named as the source, changes indicated and no endorsement implied; attribute the source: Bank of "
         "Canada, Staff Economic Projections. A staff dataset, released once a year with a five-year lag.")

_LEVEL = "millions of dollars at annual rates, seasonally adjusted"
_REAL = "millions of chained (earlier, constant) dollars of each vintage's base year, at annual rates, seasonally adjusted"
_DEFLATOR = "index, each vintage's base year = 1 (in early vintages, 100)"
_RATE = "fraction (0.05 is 5 percent)"


class Measure(NamedTuple):
    label: str
    units: str


VARIABLES = {  # the Bank's codes (its groups swp-<code>), labels as the Bank gives them
    "GDP": Measure("Real gross domestic product", _REAL),
    "GDPN": Measure("Nominal gross domestic product", _LEVEL),
    "PGDP": Measure("Implicit price deflator for GDP", _DEFLATOR),
    "GNEN": Measure("Nominal gross national expenditure", _LEVEL),
    "PGNE": Measure("Implicit price deflator for GNE", _DEFLATOR),
    "C": Measure("Personal consumption expenditures", _REAL),
    "PC": Measure("Deflator for personal consumption expenditures", _DEFLATOR),
    "I": Measure("Investment (gross fixed capital formation)", _REAL),
    "IINVT": Measure("Inventory investment", _REAL),
    "IRES": Measure("Residential investment", _REAL),
    "G": Measure("Government expenditures", _REAL),
    "X": Measure("Exports of goods and services", _REAL),
    "M": Measure("Imports of goods and services", _REAL),
    "CIRINV": Measure("Personal consumption expenditures, residential investment and investment in inventories "
                        "(CIRINV)", _REAL),
    "PCIRINV": Measure("Deflator for CIRINV", _DEFLATOR),
    "LYGAP": Measure("Output gap", "log difference of GDP from potential (0.01 is about 1 percent)"),
    "PCPI": Measure("Consumer price index", "index, each vintage's base (1 or 100)"),
    "PCPIX": Measure("Core consumer price index", "index, each vintage's base (1 or 100)"),
    "URATE": Measure("Unemployment rate", _RATE),
    "USCANPFX": Measure("U.S. / CAD nominal exchange rate", "U.S. dollars per Canadian dollar, quarterly average"),
    "R1N": Measure("Staff projection policy rate", _RATE + ", quarterly average"),
    "R20N": Measure("5-year Federal Government bonds rate", _RATE + ", quarterly average"),
}
_SERIES = re.compile(r"SWP-([A-Z0-9]+?)(\d{4})Q([1-4])")


def address(source: str) -> tuple[str, dict[str, str]]:
    """``boc-rt://GDP?vintage=2009-03-31`` -> ("GDP", {"vintage": "2009-03-31"}): one of ``VARIABLES``."""
    parts = urllib.parse.urlsplit(str(source))
    if parts.scheme.lower() != "boc-rt":
        raise SpecificationError(f"{source!r} is not a boc-rt:// address")
    code = (parts.netloc + parts.path).strip("/").strip().upper()
    if code not in VARIABLES:
        raise SpecificationError(f"give one variable of the Bank of Canada's Staff Economic Projections database, "
                                 f"e.g. boc-rt://GDP: one of {', '.join(VARIABLES)}")
    return code, dict(urllib.parse.parse_qsl(parts.query))


def download(url: str) -> bytes:
    """An answer of the Bank's Valet (through the connectors' one fetch, which tests replace with recorded files)."""
    from . import connectors as transport

    return transport._get(url)


def vintage_date(quarter: str) -> pd.Timestamp:
    """The day a projection's vintage is dated: the last day of its quarter (2009Q1 -> 2009-03-31)."""
    text = str(quarter).strip().upper()
    if not re.fullmatch(r"\d{4}Q[1-4]", text):
        raise SpecificationError(f"{quarter!r} is not a projection's quarter (e.g. 2009Q1)")
    return pd.Period(text, freq="Q").end_time.normalize()


def parse_projections(content: bytes, code: str) -> list[dict[str, Any]]:
    """Valet's answer for a variable's group as observations {"vintage", "period", "value"}: each projection's
    historical data (its periods before its quarter), its forecasts left out."""
    try:
        found = json.loads(content)
    except ValueError:
        raise SpecificationError(f"the Bank of Canada's answer for {code} is not JSON") from None
    if not isinstance(found, dict) or "observations" not in found or "seriesDetail" not in found:
        message = found.get("message", "") if isinstance(found, dict) else ""
        raise NotFoundError(f"the Bank of Canada gave no projections of {code}{': ' + message if message else ''}")
    projections: dict[str, pd.Period] = {}
    for name in found["seriesDetail"]:
        match = _SERIES.fullmatch(str(name))
        if match and match.group(1) == code:
            projections[name] = pd.Period(f"{match.group(2)}Q{match.group(3)}", freq="Q")
    rows: list[dict[str, Any]] = []
    for obs in found["observations"]:
        period = pd.Period(pd.Timestamp(obs["d"]), freq="Q")
        for name, quarter in projections.items():
            cell = obs.get(name)
            if period < quarter and isinstance(cell, dict) and cell.get("v") not in (None, ""):
                rows.append({"vintage": str(quarter), "period": str(period), "value": float(cell["v"])})
    if not rows:
        raise NotFoundError(f"the Bank of Canada's projections of {code} hold no historical data")
    return rows


def projections_table(rows: list[dict[str, Any]], code: str = "") -> pd.DataFrame:
    """A row per quarter, a column per projection (dated by ``vintage_date``), each its historical data."""
    if not rows:
        raise NotFoundError(f"the Bank of Canada's projections of {code or 'the variable'} hold no historical data")
    periods = pd.PeriodIndex(sorted({pd.Period(r["period"], freq="Q") for r in rows}), freq="Q")
    row_of = {str(p): i for i, p in enumerate(periods)}
    vintages = sorted({str(r["vintage"]) for r in rows}, key=lambda q: pd.Period(q, freq="Q"))
    col_of = {v: j for j, v in enumerate(vintages)}
    grid = np.full((len(periods), len(vintages)), np.nan)
    for r in rows:
        grid[row_of[str(r["period"])], col_of[str(r["vintage"])]] = float(r["value"])
    return pd.DataFrame(grid, index=periods, columns=pd.DatetimeIndex([vintage_date(v) for v in vintages]))


def read_boc_rt(source: str, **kw: Any) -> Dataset:
    """``boc-rt://GDP``: the Bank of Canada staff's latest published vintage of a variable; ``?vintage=2009-03-31``
    (or ``vintage=``) the vintage in force that day; ``start=`` and ``end=`` keep the periods between them."""
    from .connectors import as_day
    from .connectors import _dataset, _ident, _now

    code, query = address(source)
    asked = [v for v in (query.get("vintage"), kw.get("vintage")) if v not in (None, "", "latest")]
    if len({str(as_day(v).date()) for v in asked}) > 1:
        raise SpecificationError(f"two different vintages asked for: {asked[0]} in the address and {asked[1]} as vintage=; give one of them")
    frame = projections_table(parse_projections(download(GROUP.format(code=code.lower())), code), code)
    if asked:
        day = as_day(asked[0])
        live = [c for c in frame.columns if c <= day]
        if not live:
            raise SpecificationError(f"the Bank of Canada's first vintage of {code} is dated {frame.columns[0].date()} "
                                     f"(its quarter's last day), after {day.date()}")
        column = live[-1]
    else:
        column = frame.columns[-1]
    quarter = str(pd.Period(column, freq="Q"))
    series = frame[column].dropna()
    name = _ident(code)
    info = VARIABLES[code]
    note = f"projection of {quarter}, dated {column.date()}" + ("" if asked else ", the latest published")
    var = Variable(name, label=f"{info.label} (Canada)", units=info.units, source=f"{SOURCE}: SWP-{code}{quarter} ({note}). {TERMS}",
                   source_key=f"SWP-{code}{quarter}", vintage=Vintage(column.date(), retrieved=datetime.now()),
                   retrieved=_now(), extra={"boc_projection": quarter})
    request = {"policy": "as_of", "date": str(day.date()), "resolved": str(column.date())} if asked else None  # the day asked: a replay asks for it again
    data = _dataset(pd.DataFrame({name: series}), {name: var}, f"Bank of Canada staff projections: {code} ({quarter})",
                    vintage=request, license=TERMS)
    start, end = query.get("start") or kw.get("start"), query.get("end") or kw.get("end")
    return data.select(span=(start or None, end or None)) if start or end else data


register_reader("boc-rt", read_boc_rt, Connector("Bank of Canada real-time data (staff projections' history)",
                                                 "one variable, e.g. GDP, PCPI, URATE (vintage=2009-03-31 for one "
                                                 "vintage)", "start", "end", vintage=True))
