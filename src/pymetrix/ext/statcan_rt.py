"""Statistics Canada's GDP vintages: statcan-rt://.

    Dataset.read("statcan-rt://GDP")                          # real GDP, expenditure-based, as last released
    Dataset.read("statcan-rt://GDP?vintage=2020-06-30")       # the release in force that day (29 May 2020's)
    read_vintages("statcan-rt://GDP_MONTHLY")                 # every release of monthly GDP by industry (pymetrix.vintages)
    read_vintages("statcan-rt://36100431/1.1.1.10")           # a table and a coordinate: here, gross fixed capital formation

Statistics Canada keeps each release of GDP in three tables (``TABLES``), each with a dimension ``Release`` whose
members are the days it was released: 36-10-0431-01, the expenditure-based GDP and its components, quarterly, every
release since 30 November 2012; 36-10-0430-01, the income-based GDP, quarterly, the same releases; and
36-10-0491-01, monthly GDP at basic prices by industry, every release since 3 March 2015. A release is a whole
series as published that day, so a vintage is the series in a release, dated the day it was released.

A series is named by a short name (``SERIES``: GDP, GDP_NOMINAL, GDP_MONTHLY, ...) or by its table and its
coordinate in the table without the release (the members' numbers, in the order of the table's dimensions, as
StatCan's table viewer and ``getCubeMetadata`` give them): ``36100431/1.1.1.30`` is Canada, chained dollars,
seasonally adjusted at annual rates, GDP at market prices. The read asks StatCan's Web Data Service for the table's
description and then every release of the series in one request; no key is needed. Values in chained dollars are on
the base year of each release (2007, then 2012, then 2017), as published. The data are Statistics Canada's, under its
Open Licence (``TERMS``): each series' ``source`` attributes them.
"""

from __future__ import annotations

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

__all__ = ["SERIES", "TABLES", "TERMS", "address", "parse_releases", "read_statcan_rt", "release_date",
           "releases_table"]

WDS = "https://www150.statcan.gc.ca/t1/wds/rest"
METADATA = WDS + "/getCubeMetadata"
DATA = WDS + "/getDataFromCubePidCoordAndLatestNPeriods"
SOURCE = "Statistics Canada"
TERMS = ("Statistics Canada data, reused under the Statistics Canada Open Licence "
         "(www.statcan.gc.ca/en/terms-conditions/open-licence): reproduced accurately, with no endorsement implied; "
         "attribute the source: Statistics Canada.")
TABLES = {
    36100431: "Vintages of releases of gross domestic product, expenditure-based (quarterly)",
    36100430: "Vintages of releases of gross domestic product, income-based (quarterly)",
    36100491: "Historical (real-time) releases of gross domestic product (GDP) at basic prices, by industry, monthly",
}


class Shortcut(NamedTuple):
    table: int
    coordinate: str
    label: str


SERIES = {  # short names: a table and a coordinate without the release
    "GDP": Shortcut(36100431, "1.1.1.30", "Real GDP at market prices, expenditure-based (chained dollars, SAAR)"),
    "GDP_NOMINAL": Shortcut(36100431, "1.2.1.30", "Nominal GDP at market prices, expenditure-based (SAAR)"),
    "HOUSEHOLD_CONSUMPTION": Shortcut(36100431, "1.1.1.2", "Real household final consumption expenditure (SAAR)"),
    "GOVERNMENT_CONSUMPTION": Shortcut(36100431, "1.1.1.9", "Real general governments final consumption expenditure (SAAR)"),
    "INVESTMENT": Shortcut(36100431, "1.1.1.10", "Real gross fixed capital formation (SAAR)"),
    "BUSINESS_INVESTMENT": Shortcut(36100431, "1.1.1.11", "Real business gross fixed capital formation (SAAR)"),
    "INVENTORIES": Shortcut(36100431, "1.1.1.19", "Real investment in inventories (SAAR)"),
    "EXPORTS": Shortcut(36100431, "1.1.1.23", "Real exports of goods and services (SAAR)"),
    "IMPORTS": Shortcut(36100431, "1.1.1.26", "Real imports of goods and services (SAAR)"),
    "FINAL_DOMESTIC_DEMAND": Shortcut(36100431, "1.1.1.31", "Real final domestic demand (SAAR)"),
    "GDP_INCOME": Shortcut(36100430, "1.1.14", "Nominal GDP at market prices, income-based (SAAR)"),
    "COMPENSATION": Shortcut(36100430, "1.1.1", "Compensation of employees (SAAR)"),
    "OPERATING_SURPLUS": Shortcut(36100430, "1.1.4", "Gross operating surplus (SAAR)"),
    "GDP_MONTHLY": Shortcut(36100491, "1.1.1.1", "Real GDP at basic prices, all industries, monthly (chained dollars, SAAR)"),
    "GDP_MONTHLY_GOODS": Shortcut(36100491, "1.1.1.2", "Real GDP at basic prices, goods-producing industries, monthly (SAAR)"),
    "GDP_MONTHLY_SERVICES": Shortcut(36100491, "1.1.1.3", "Real GDP at basic prices, services-producing industries, monthly (SAAR)"),
    "INDUSTRIAL_PRODUCTION": Shortcut(36100491, "1.1.1.10", "Real GDP at basic prices, industrial production, monthly (SAAR)"),
}
_FREQ = {6: "M", 9: "Q", 12: "Y"}
_SCALE = {0: "", 3: "thousands", 6: "millions", 9: "billions"}


def address(source: str) -> tuple[int, str, str, dict[str, str]]:
    """``statcan-rt://GDP`` or ``statcan-rt://36100431/1.1.1.30`` -> (table, coordinate without the release, the
    name it is read under, the query)."""
    parts = urllib.parse.urlsplit(str(source))
    if parts.scheme.lower() != "statcan-rt":
        raise SpecificationError(f"{source!r} is not a statcan-rt:// address")
    text = (parts.netloc + parts.path).strip("/").strip()
    query = dict(urllib.parse.parse_qsl(parts.query))
    if text.upper() in SERIES:
        found = SERIES[text.upper()]
        return found.table, found.coordinate, text.upper(), query
    match = re.fullmatch(r"(\d{2}-?\d{2}-?\d{4})(?:-?01)?/(\d+(?:\.\d+)*)", text)
    if not match:
        raise SpecificationError(f"give one series of Statistics Canada's GDP vintages: a short name ({', '.join(SERIES)}) "
                                 "or a table and a coordinate without the release, e.g. statcan-rt://36100431/1.1.1.30")
    table = int(match.group(1).replace("-", ""))
    return table, match.group(2), f"{table}/{match.group(2)}", query


def post(url: str, body: Any) -> Any:
    """StatCan's Web Data Service, asked with a JSON body (tests replace this with recorded answers)."""
    from . import canada

    return canada._json(url, body)


_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
           "november", "december")


def release_date(name: str) -> pd.Timestamp:
    """The day a release member names: "November 30, 2026" -> 2026-11-30."""
    # StatCan's month names are English whatever the locale (the desktop app's Qt sets the system's, under which
    # strptime's %B reads only that language's names)
    found = re.fullmatch(r"([A-Za-z]+)\s+(\d{1,2}),\s*(\d{4})", str(name).strip())
    try:
        month = _MONTHS.index(found.group(1).lower()) + 1  # type: ignore[union-attr]
        return pd.Timestamp(int(found.group(3)), month, int(found.group(2)))  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        raise SpecificationError(f"{name!r} is not a release of Statistics Canada (a day, e.g. November 30, 2026)") from None


def describe(table: int, coordinate: str, answer: Any) -> dict[str, Any]:
    """The table's description (``getCubeMetadata``'s answer) for a coordinate: the release dimension's place, its
    releases {member: day}, the frequency, the number of periods, and the members named by the coordinate."""
    try:
        record = answer[0]
        cube = record["object"]
    except (IndexError, KeyError, TypeError):
        raise NotFoundError(f"Statistics Canada has no table {table}") from None
    if record.get("status") != "SUCCESS" or not isinstance(cube, dict):
        raise NotFoundError(f"Statistics Canada has no table {table}: {cube}")
    dims = sorted(cube.get("dimension", []), key=lambda d: int(d["dimensionPositionId"]))
    at = [i for i, d in enumerate(dims) if str(d.get("dimensionNameEn", "")).strip().lower() == "release"]
    if not at:
        raise SpecificationError(f"Statistics Canada's table {table} has no Release dimension: it holds no vintages "
                                 f"(those that do: {', '.join(str(t) for t in TABLES)})")
    codes = coordinate.split(".")
    if len(codes) != len(dims) - 1:
        names = [d["dimensionNameEn"] for i, d in enumerate(dims) if i != at[0]]
        raise SpecificationError(f"a coordinate of table {table} has {len(dims) - 1} members, one for each of "
                                 f"{', '.join(names)} (the release left out); {coordinate} has {len(codes)}")
    named, uom = [], 0
    for i, dim in enumerate(d for j, d in enumerate(dims) if j != at[0]):
        member = next((m for m in dim["member"] if int(m["memberId"]) == int(codes[i])), None)
        if member is None:
            raise SpecificationError(f"table {table}'s dimension {dim['dimensionNameEn']} has no member {codes[i]}")
        named.append(str(member["memberNameEn"]))
        uom = uom or int(member.get("memberUomCode") or 0)
    releases = {int(m["memberId"]): release_date(m["memberNameEn"]) for m in dims[at[0]]["member"]}
    uom = uom or next((int(m.get("memberUomCode") or 0) for m in dims[at[0]]["member"] if m.get("memberUomCode")), 0)
    freq = _FREQ.get(int(cube.get("frequencyCode") or 0))
    if freq is None:
        raise SpecificationError(f"table {table}'s frequency (code {cube.get('frequencyCode')}) is not one pymetrix reads")
    first, last = (pd.Period(str(cube[k])[:10], freq=freq) for k in ("cubeStartDate", "cubeEndDate"))
    return {"table": table, "coordinate": coordinate, "position": at[0], "releases": releases, "freq": freq,
            "periods": int((last - first).n) + 1, "members": named, "uom": uom, "title": str(cube.get("cubeTitleEn", ""))}


def requests(info: dict[str, Any]) -> list[dict[str, Any]]:
    """One coordinate per release, the release put in its place, every period asked for."""
    codes = info["coordinate"].split(".")
    body = []
    for member in sorted(info["releases"]):
        full = codes[: info["position"]] + [str(member)] + codes[info["position"]:]
        body.append({"productId": info["table"], "coordinate": ".".join(full + ["0"] * (10 - len(full))),
                     "latestN": info["periods"]})
    return body


def parse_releases(answer: Any, info: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
    """The Web Data Service's answer as observations {"release" (its day), "period", "value"}, and the scale (6:
    millions). A release StatCan does not have for the coordinate is left out."""
    rows: list[dict[str, Any]] = []
    scale = 0
    for record in answer if isinstance(answer, list) else []:
        obj = record.get("object") if isinstance(record, dict) else None
        if record.get("status") != "SUCCESS" or not isinstance(obj, dict):
            continue
        member = int(str(obj.get("coordinate", "")).split(".")[info["position"]])
        day = info["releases"].get(member)
        if day is None:
            continue
        for point in obj.get("vectorDataPoint") or []:
            if point.get("value") is None:
                continue
            scale = scale or int(point.get("scalarFactorCode") or 0)
            period = pd.Period(str(point["refPer"])[:10], freq=info["freq"])
            rows.append({"release": str(day.date()), "period": str(period), "value": float(point["value"])})
    if not rows:
        raise NotFoundError(f"Statistics Canada's table {info['table']} has no releases of {info['coordinate']}")
    return rows, scale


def releases_table(rows: list[dict[str, Any]], freq: str) -> pd.DataFrame:
    """A row per period, a column per release (its day), each the series as released that day."""
    periods = pd.PeriodIndex(sorted({pd.Period(r["period"], freq=freq) for r in rows}), freq=freq)
    row_of = {str(p): i for i, p in enumerate(periods)}
    days = sorted({str(r["release"]) for r in rows})
    col_of = {d: j for j, d in enumerate(days)}
    grid = np.full((len(periods), len(days)), np.nan)
    for r in rows:
        grid[row_of[str(r["period"])], col_of[str(r["release"])]] = float(r["value"])
    return pd.DataFrame(grid, index=periods, columns=pd.DatetimeIndex(days))


def units(info: dict[str, Any], scale: int) -> str:
    """The units in words: "millions of dollars"; chained dollars on each release's base year."""
    from . import canada

    unit = canada._uom(int(info.get("uom") or 0)).strip().lower()
    word = _SCALE.get(int(scale or 0), f"10^{scale}")
    text = f"{word} of {unit}" if word and unit else unit
    if "dollar" in unit and any("chained" in m.lower() for m in info.get("members", [])):
        text += " (chained, on each release's base year)"
    return text


def ident(name: str) -> str:
    """The name a series is read under: a short name in lower case (gdp), a table and coordinate spelt out
    (statcan_36100431_1_1_1_10)."""
    return name.lower() if name in SERIES else "statcan_" + re.sub(r"\W", "_", name)


def label(name: str, info: dict[str, Any]) -> str:
    return SERIES[name].label if name in SERIES else "; ".join(info.get("members", []))


def read(table: int, coordinate: str) -> tuple[list[dict[str, Any]], dict[str, Any], int]:
    """Every release of a series: its observations, the table's description and the scale (two requests)."""
    info = describe(table, coordinate, post(METADATA, [{"productId": table}]))
    rows, scale = parse_releases(post(DATA, requests(info)), info)
    return rows, info, scale


def read_statcan_rt(source: str, **kw: Any) -> Dataset:
    """``statcan-rt://GDP``: the latest release of a series of Statistics Canada's GDP vintages; ``?vintage=2020-06-30``
    (or ``vintage=``) the release in force that day; ``start=`` and ``end=`` keep the periods between them."""
    from .connectors import as_day
    from .connectors import _dataset, _now

    table, coordinate, name, query = address(source)
    asked = [v for v in (query.get("vintage"), kw.get("vintage")) if v not in (None, "", "latest")]
    if len({str(as_day(v).date()) for v in asked}) > 1:
        raise SpecificationError(f"two different vintages asked for: {asked[0]} in the address and {asked[1]} as vintage=; give one of them")
    rows, info, scale = read(table, coordinate)
    frame = releases_table(rows, info["freq"])
    if asked:
        day = as_day(asked[0])
        live = [c for c in frame.columns if c <= day]
        if not live:
            raise SpecificationError(f"Statistics Canada's first release of {name} in table {table} was on "
                                     f"{frame.columns[0].date()}, after {day.date()}")
        column = live[-1]
    else:
        column = frame.columns[-1]
    series = frame[column].dropna()
    ident_ = ident(name)
    where = f"table {table}, coordinate {coordinate}"
    note = f"release of {column.date()}" + ("" if asked else ", the latest")
    var = Variable(ident_, label=label(name, info), units=units(info, scale), source=f"{SOURCE}, {where} ({note}). {TERMS}",
                   source_key=f"{table}/{coordinate}", vintage=Vintage(column.date(), retrieved=datetime.now()),
                   retrieved=_now(), extra={"statcan_release": str(column.date())})
    request = {"policy": "as_of", "date": str(day.date()), "resolved": str(column.date())} if asked else None  # the day asked: a replay asks for it again
    data = _dataset(pd.DataFrame({ident_: series}), {ident_: var}, f"Statistics Canada GDP vintages: {name} ({column.date()})",
                    vintage=request, license=TERMS)
    start, end = query.get("start") or kw.get("start"), query.get("end") or kw.get("end")
    return data.select(span=(start or None, end or None)) if start or end else data


register_reader("statcan-rt", read_statcan_rt, Connector("Statistics Canada GDP vintages (every release since 2012)",
                                                         "a short name, e.g. GDP, GDP_MONTHLY, or a table and coordinate, "
                                                         "e.g. 36100431/1.1.1.30 (vintage=2020-06-30 for one release)",
                                                         "start", "end", vintage=True))
