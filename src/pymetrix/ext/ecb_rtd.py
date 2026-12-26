"""The ECB's Real-Time Database for the euro area (RTD): ecb-rtd://.

    Dataset.read("ecb-rtd://Q.S0.S.G_GDPM_TO_C.E")                    # euro area real GDP, the latest vintage
    Dataset.read("ecb-rtd://Q.S0.S.G_GDPM_TO_C.E?vintage=2020-01-31") # as it stood that day
    read_vintages("ecb-rtd://Q.S0.S.G_GDPM_TO_C.E")                   # every vintage (pymetrix.vintages)
    read_vintages("ecb-rtd://M.S0.N.P_C_OV.A")                        # (any of the RTD's series: its key in the ECB's RTD)

The RTD (Giannone, Henry, Lalik and Modugno 2012) keeps the euro area's main macroeconomic series as they were
published, from January 2001: national accounts, prices, labour, money and credit, surveys, and a few series for the
United States and Japan. It is the ECB's dataflow ``RTD``; a series is named by its key there, five dimensions
(frequency, area, adjustment, the RTD's concept, its denomination): ``Q.S0.S.G_GDPM_TO_C.E`` is quarterly euro area
GDP at market prices, chain-linked volumes in euro, seasonally and working-day adjusted. Data → Get data… lists the
series (SDMX, ECB, the dataflow RTD), as does ``pymetrix.connectors.browse("sdmx", "ECB")``.

The vintages come from the ECB's data service with ``includeHistory=true``, which gives every version of each
observation: a ``Replace`` row with the value and the time it was published (``VALID_FROM``), and a ``Delete`` row
with the time a value stopped being published (``VALID_TO``; euro area GDP for 1991-1994 was dropped in November 2005,
published again from April 2006 and dropped for good in June 2007, for instance). Most publications restate the whole series, but some restate only some periods, so a vintage is
built period by period: each period's value on a day is the last version published by that day, none if it was
deleted since. The vintage dates are the days of those publications (the ECB gives the time, in UTC; the day is kept).
No key is needed. The data are the ECB's, used under its terms (``TERMS``): each series' ``source`` attributes them.
"""

from __future__ import annotations

import csv
import io
import re
import urllib.parse
from datetime import datetime
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..errors import NotFoundError, SpecificationError
from ..io.registry import Connector, register_reader
from ..metadata import Adjustment, Variable, Vintage

if TYPE_CHECKING:
    from ..data import Dataset

__all__ = ["HISTORY", "TERMS", "address", "parse_history", "read_ecb_rtd"]

ROOT = "https://data-api.ecb.europa.eu/service/data/RTD"
HISTORY = ROOT + "/{key}?includeHistory=true&detail=dataonly&format=csvdata"  # every version of each observation
ATTRIBUTES = ROOT + "/{key}?detail=nodata"  # the series' title and units, without data
SOURCE = "European Central Bank, Real-Time Database (RTD)"
TERMS = ("European Central Bank statistics, reused under the ECB's copyright terms (ecb.europa.eu, Disclaimer & "
         "copyright): free use, reproduced accurately, any change stated; attribute the source: European "
         "Central Bank, Real-Time Database. Giannone, D., Henry, J., Lalik, M. and Modugno, M. (2012), An area-wide "
         "real-time database for the euro area, Review of Economics and Statistics 94(4), 1000-1013.")
_KEY = re.compile(r"[A-Z0-9_]+(\.[A-Z0-9_]+){4}")
_ADJUSTMENT = {"N": Adjustment.NSA, "S": Adjustment.SA, "Y": Adjustment.SA}  # neither; seasonally; and working-day adjusted
_MULTIPLIER = {"0": "", "3": "thousands", "6": "millions", "9": "billions", "12": "trillions"}


def address(source: str) -> tuple[str, dict[str, str]]:
    """``ecb-rtd://Q.S0.S.G_GDPM_TO_C.E?vintage=2020-01-31`` -> ("Q.S0.S.G_GDPM_TO_C.E", {"vintage": "2020-01-31"})."""
    parts = urllib.parse.urlsplit(str(source))
    if parts.scheme.lower() != "ecb-rtd":
        raise SpecificationError(f"{source!r} is not an ecb-rtd:// address")
    key = (parts.netloc + parts.path).strip("/").strip().upper()
    if key.startswith("RTD."):
        key = key[4:]  # the ECB's full series key, RTD.Q.S0.S.G_GDPM_TO_C.E
    if not _KEY.fullmatch(key):
        raise SpecificationError("give one series of the ECB's RTD by its key, five codes, e.g. ecb-rtd://Q.S0.S.G_GDPM_TO_C.E "
                                 "(several: read them one at a time)")
    return key, dict(urllib.parse.parse_qsl(parts.query))


def download(url: str) -> bytes:
    """An answer of the ECB's data service (through the connectors' one fetch, which tests replace with recorded files)."""
    from . import connectors as transport

    return transport._get(url)


def download_series(key: str) -> bytes:
    """The series' answer; an unknown series (HTTP 404) is a NotFoundError, as for bbk-rt://."""
    try:
        return download(HISTORY.format(key=key))
    except ConnectionError as exc:
        if "HTTP 404" in str(exc):
            raise NotFoundError(f"the ECB's Real-Time Database has no series {key} (e.g. ecb-rtd://Q.S0.S.G_GDPM_TO_C.E)") from None
        raise


def _day(stamp: str) -> pd.Timestamp:
    return pd.Timestamp(stamp).tz_convert(None).normalize() if pd.Timestamp(stamp).tzinfo else pd.Timestamp(stamp).normalize()


def parse_history(content: bytes, key: str = "") -> pd.DataFrame:
    """The ECB's ``includeHistory`` answer (CSV) as a table: a row per period, a column per day something was
    published (a vintage), each the series as it stood from that day. Missing where a period had no value then."""
    return history_table(history_events(content, key), key)


def history_events(content: bytes, key: str = "") -> list[dict[str, Any]]:
    """The publications in the ECB's ``includeHistory`` answer (CSV): {"day", "period", "value"}, the value None where
    that day deleted the period's value (or published none)."""
    text = content.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    needed = {"TIME_PERIOD", "OBS_VALUE", "ACTION", "VALID_FROM", "VALID_TO"}
    if not reader.fieldnames or not needed <= set(reader.fieldnames):
        raise SpecificationError(f"the ECB's answer for {key or 'the series'} is not its history (columns: "
                                 f"{', '.join(reader.fieldnames or [])})")
    events: list[dict[str, Any]] = []
    for row in reader:
        period, action = row["TIME_PERIOD"].strip(), row["ACTION"].strip().lower()
        if not period:
            continue
        if action == "delete":
            if row["VALID_TO"].strip():
                events.append({"day": str(_day(row["VALID_TO"]).date()), "period": period, "value": None})
        elif row["VALID_FROM"].strip():
            value = row["OBS_VALUE"].strip()
            events.append({"day": str(_day(row["VALID_FROM"]).date()), "period": period,
                           "value": float(value) if value not in ("", "NaN") else None})
    return events


def history_table(events: list[dict[str, Any]], key: str = "") -> pd.DataFrame:
    """The table of vintages ``history_events`` describes (see ``parse_history``)."""
    from .connectors import _period_index

    if not events:
        raise NotFoundError(f"the ECB's RTD holds no vintages of {key or 'the series'}")
    events = [(pd.Timestamp(e["day"]), str(e["period"]), np.nan if e["value"] is None else float(e["value"])) for e in events]
    labels = sorted({p for _, p, _ in events}, key=lambda p: _period_index([p])[0])
    periods = _period_index(labels)
    row_of = dict(zip(labels, range(len(labels))))
    days = sorted({d for d, _, _ in events})
    col_of = {d: j for j, d in enumerate(days)}
    grid = np.full((len(labels), len(days)), np.nan)
    stated = np.zeros(grid.shape, dtype=bool)  # whether that day published (or deleted) that period
    # a day's deletions before its publications: a period deleted and published again the same day has the new value
    for d, p, v in sorted(events, key=lambda e: (e[0], not np.isnan(e[2]))):
        grid[row_of[p], col_of[d]], stated[row_of[p], col_of[d]] = v, True
    for j in range(1, len(days)):  # carried forward: a period not restated keeps its last value (or its deletion)
        keep = ~stated[:, j]
        grid[keep, j] = grid[keep, j - 1]
    return pd.DataFrame(grid, index=periods, columns=pd.DatetimeIndex(days))


def describe(key: str) -> dict[str, str]:
    """The series' title and units, from its attributes (empty where the ECB gives none)."""
    from . import safe_xml

    try:
        root = safe_xml.fromstring(download(ATTRIBUTES.format(key=key)), "the ECB's answer")
    except (ConnectionError, ValueError, SpecificationError):
        return {}
    found = {e.attrib.get("id", ""): e.attrib.get("value", "") for e in root.iter() if e.tag.rsplit("}", 1)[-1] == "Value"}
    unit = found.get("UNIT", "")
    scale = _MULTIPLIER.get(found.get("UNIT_MULT", ""), "")
    units = f"{scale} of {unit}" if scale and unit else unit
    return {"title": found.get("TITLE", ""), "long": found.get("TITLE_COMPL", ""), "units": units}


def read_ecb_rtd(source: str, **kw: Any) -> Dataset:
    """``ecb-rtd://KEY``: the latest vintage of an RTD series; ``?vintage=2020-01-31`` (or ``vintage=``) the vintage in
    force that day; ``start=`` and ``end=`` keep the periods between them."""
    from .connectors import as_day
    from .connectors import _dataset, _ident, _now

    key, query = address(source)
    asked = [v for v in (query.get("vintage"), kw.get("vintage")) if v not in (None, "", "latest")]
    if len({str(as_day(v).date()) for v in asked}) > 1:
        raise SpecificationError(f"two different vintages asked for: {asked[0]} in the address and {asked[1]} as vintage=; give one of them")
    frame = parse_history(download_series(key), key)
    if asked:
        day = as_day(asked[0])
        live = [c for c in frame.columns if c <= day]
        if not live:
            raise SpecificationError(f"the RTD's first vintage of {key} is of {frame.columns[0].date()}, after {day.date()}")
        column = live[-1]
    else:
        column = frame.columns[-1]
    series = frame[column].dropna()
    info = describe(key)
    name = _ident(key)
    note = f"vintage of {column.date()}" + ("" if asked else ", the latest")
    var = Variable(name, label=info.get("title") or key, units=info.get("units", ""),
                   adjustment=_ADJUSTMENT.get(key.split(".")[2], Adjustment.NSA),
                   source=f"{SOURCE}: {key} ({note}). {TERMS}", source_key=key, vintage=Vintage(column.date(), retrieved=datetime.now()),
                   retrieved=_now(), extra={"rtd_vintage": str(column.date()), "description": info.get("long", "")})
    request = {"policy": "as_of", "date": str(day.date()), "resolved": str(column.date())} if asked else None  # the day asked: a replay asks for it again
    data = _dataset(pd.DataFrame({name: series}), {name: var}, f"ECB Real-Time Database: {key} ({column.date()})",
                    vintage=request, license=TERMS)
    start, end = query.get("start") or kw.get("start"), query.get("end") or kw.get("end")
    return data.select(span=(start or None, end or None)) if start or end else data


register_reader("ecb-rtd", read_ecb_rtd, Connector("ECB Real-Time Database (euro area vintages)",
                                                   "one series' key in the ECB's RTD, e.g. Q.S0.S.G_GDPM_TO_C.E "
                                                   "(vintage=2020-01-31 for one vintage)", "start", "end", vintage=True))
