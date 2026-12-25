"""The OECD's revisions database (short-term economic statistics revisions): oecd-rev://.

    Dataset.read("oecd-rev://USA.Q.B1GQ_Q")                     # US real GDP, the latest edition
    Dataset.read("oecd-rev://USA.Q.B1GQ_Q?vintage=2009-03-31")  # the edition in force that day (March 2009's)
    read_vintages("oecd-rev://DEU.M.CP")                         # every edition of German consumer prices (pymetrix.vintages)
    read_vintages("oecd-rev://JPN.Q.B1GQ_Q.XDC._T")              # (a series' full key: area, frequency, measure, unit, activity)

The OECD keeps each monthly edition of its short-term economic statistics, formerly the Main Economic Indicators (the
"MEI original release data and revisions database"), from February 1999: GDP and its expenditure components, the
GDP deflator, industrial production, retail trade, the composite leading indicator, consumer prices, unemployment,
employment, earnings, unit labour costs, M3, the current account and merchandise trade, for the OECD's members and
some others. It is the OECD's dataflow ``DSD_STES_REVISIONS@DF_STES_REVISIONS`` (agency ``OECD.SDD.STES``); a series
is named by its key there without the edition: area, frequency, measure, then the unit and economic activity, which
may be left out where the measure has one of each (``USA.Q.B1GQ_Q`` is ``USA.Q.B1GQ_Q.XDC._T``, US GDP in volume, in
dollars). ``MEASURES`` lists the measures.

Each edition (``EDITION``, a month, 200902 for February 2009) is a whole snapshot of the series as published then, so
an edition's vintage is the series in that edition, missing where the edition had no value. The OECD names an
edition by its month only; the vintage is dated the last day of that month (2009-02-28), the first day it is sure
to have been published, so a backtest never uses an edition before it was out (this month's edition, read before the
month's end, is dated the day it was read). Indexes are on the base of each
edition (``BASE_PER``), which changes over time, as a revision analysis of an index should keep in mind. No key is
needed. The data are the OECD's, used under its terms (``TERMS``): each series' ``source`` attributes them.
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
from ..metadata import Variable, Vintage

if TYPE_CHECKING:
    from ..data import Dataset

__all__ = ["DATA", "MEASURES", "TERMS", "address", "edition_date", "parse_editions", "read_oecd_rev"]

FLOW = "OECD.SDD.STES,DSD_STES_REVISIONS@DF_STES_REVISIONS,4.0"
DATA = "https://sdmx.oecd.org/public/rest/data/" + FLOW + "/{key}.?format=csvfile"  # every edition (the last dimension)
SOURCE = "OECD, Short-term economic statistics revisions (MEI original release data and revisions database)"
TERMS = ("OECD data, reused under the OECD's terms and conditions (oecd.org/termsandconditions); attribute the source: "
         "OECD, Short-term economic statistics revisions database.")
MEASURES = {  # the dataflow's code list CL_MEASURE_REV, as the OECD names them
    "B1GQ_Q": "Gross domestic product, volume",
    "P3_S1M_Q": "Final consumption expenditure of households and non profit institutions serving households, volume",
    "P3_S13_Q": "Final consumption expenditure of general government, volume",
    "P51G_Q": "Gross fixed capital formation, volume",
    "P6_Q": "Exports of goods and services, volume",
    "P7_Q": "Imports of goods and services, volume",
    "B1GQ_V": "Gross domestic product, current prices",
    "B1GQ_D": "Gross domestic product, deflator",
    "PRVM": "Production volume",
    "TOVM": "Retail trade volume",
    "LI_TR": "Composite leading indicator (CLI) trend restored",
    "LI_AA": "Composite leading indicator (CLI) amplitude adjusted",
    "RS": "Reference series (GDP) ratio to trend",
    "CP": "Consumer prices",
    "UNEMP": "Unemployment",
    "EMP": "Employment",
    "H_EARN": "Hourly earnings",
    "ULC": "Unit labour cost",
    "MABM": "M3",
    "CA": "Current account balance",
    "IM": "Merchandise imports",
    "EX": "Merchandise exports",
}
UNITS = {"XDC": "national currency", "IX": "index", "PS": "persons", "PT_PCOS": "percentage of production costs",
         "GR": "growth rate", "PT_LF": "percentage of labour force"}
ACTIVITIES = {"_T": "", "_Z": "", "BTE": "industry (except construction)", "C": "manufacturing",
              "G47": "retail trade, except of motor vehicles and motorcycles"}
_CODE = r"[A-Z0-9_]+"
_KEY = re.compile(rf"{_CODE}\.{_CODE}\.{_CODE}(\.({_CODE})?){{0,2}}")
_MULTIPLIER = {"0": "", "3": "thousands", "6": "millions", "9": "billions", "12": "trillions"}


def address(source: str) -> tuple[str, dict[str, str]]:
    """``oecd-rev://USA.Q.B1GQ_Q?vintage=2009-03-31`` -> ("USA.Q.B1GQ_Q..", {"vintage": "2009-03-31"}): the key with
    its five codes (those left out empty, for any), without the edition."""
    parts = urllib.parse.urlsplit(str(source))
    if parts.scheme.lower() != "oecd-rev":
        raise SpecificationError(f"{source!r} is not an oecd-rev:// address")
    key = (parts.netloc + parts.path).strip("/").strip().upper()
    if not _KEY.fullmatch(key):
        raise SpecificationError("give one series of the OECD's revisions database by its key: area, frequency, measure, "
                                 "and the unit and activity if the measure has several, e.g. oecd-rev://USA.Q.B1GQ_Q "
                                 "(several: read them one at a time)")
    codes = key.split(".")
    return ".".join(codes + [""] * (5 - len(codes))), dict(urllib.parse.parse_qsl(parts.query))


def short(key: str) -> str:
    """The key as written, without the empty codes at its end: USA.Q.B1GQ_Q.. -> USA.Q.B1GQ_Q."""
    return key.rstrip(".")


def download(url: str) -> bytes:
    """An answer of the OECD's data service (through the connectors' one fetch, which tests replace with recorded files)."""
    from . import connectors as transport

    return transport._get(url)


def download_series(key: str) -> bytes:
    """The series' answer; an unknown series (HTTP 404) is a NotFoundError, as for bbk-rt://."""
    try:
        return download(DATA.format(key=key))
    except ConnectionError as exc:
        if "HTTP 404" in str(exc):
            raise NotFoundError(f"the OECD's revisions database has no series {short(key)} (e.g. oecd-rev://USA.Q.B1GQ_Q)") from None
        raise


def edition_date(edition: str, fetched: Any = None) -> pd.Timestamp:
    """The day an edition's vintage is dated: the last day of its month (200902 -> 2009-02-28), or the day it was
    fetched (``fetched``) if that came first: this month's edition, out already."""
    text = str(edition).strip()
    if not re.fullmatch(r"\d{6}", text):
        raise SpecificationError(f"{edition!r} is not an edition of the OECD's revisions database (a month, e.g. 200902)")
    day = pd.Period(f"{text[:4]}-{text[4:]}", freq="M").end_time.normalize()
    return min(day, pd.Timestamp(str(fetched)).normalize()) if fetched else day


def parse_editions(content: bytes, key: str = "") -> tuple[list[dict[str, Any]], dict[str, str]]:
    """The OECD's answer (CSV) as observations {"edition", "period", "value"}, and the series' description
    ({"key", "measure", "unit", "activity", "base", "multiplier"}, from the latest edition). Several series in the
    answer (a key left without its unit where the measure has several) is an error naming them."""
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig")))
    needed = {"REF_AREA", "FREQ", "MEASURE", "UNIT_MEASURE", "ACTIVITY", "EDITION", "TIME_PERIOD", "OBS_VALUE"}
    if not reader.fieldnames or not needed <= set(reader.fieldnames):
        raise SpecificationError(f"the OECD's answer for {short(key) or 'the series'} is not its editions (columns: "
                                 f"{', '.join(reader.fieldnames or [])})")
    rows: list[dict[str, Any]] = []
    found: dict[str, dict[str, str]] = {}
    for row in reader:
        full = ".".join(row[d].strip() for d in ("REF_AREA", "FREQ", "MEASURE", "UNIT_MEASURE", "ACTIVITY"))
        edition, period = row["EDITION"].strip(), row["TIME_PERIOD"].strip()
        if not edition or not period:
            continue
        value = row["OBS_VALUE"].strip()
        rows.append({"series": full, "edition": edition, "period": period,
                     "value": float(value) if value not in ("", "NaN") else None})
        latest = found.get(full)
        if latest is None or edition >= latest["edition"]:
            found[full] = {"edition": edition, "base": (row.get("BASE_PER") or "").strip(),
                           "multiplier": (row.get("UNIT_MULT") or "").strip()}
    if not rows:
        raise NotFoundError(f"the OECD's revisions database holds no editions of {short(key) or 'the series'}")
    if len(found) > 1:
        raise SpecificationError(f"{short(key)} names {len(found)} series of the OECD's revisions database: "
                                 f"{', '.join(sorted(found))}; give one of them")
    (full, last), = found.items()
    area, _freq, measure, unit, activity = full.split(".")
    info = {"key": full, "area": area, "measure": MEASURES.get(measure, measure), "unit": unit, "activity": activity,
            "base": last["base"], "multiplier": last["multiplier"]}
    return [{k: r[k] for k in ("edition", "period", "value")} for r in rows], info


def units(info: dict[str, str]) -> str:
    """The units in words: "national currency", "index, 2015 = 100", "millions of persons"."""
    unit = UNITS.get(info.get("unit", ""), info.get("unit", ""))
    if info.get("unit") == "IX" and info.get("base"):
        unit = f"index, {info['base']} = 100"
    scale = _MULTIPLIER.get(info.get("multiplier", ""), "")
    return f"{scale} of {unit}" if scale and unit else unit


def label(info: dict[str, str]) -> str:
    """The series in words: "Gross domestic product, volume (USA)"; with its activity where that says something."""
    activity = ACTIVITIES.get(info.get("activity", ""), info.get("activity", "").lower())
    return f"{info.get('measure', '')}{', ' + activity if activity else ''} ({info.get('area', '')})"


def editions_table(rows: list[dict[str, Any]], key: str = "", fetched: Any = None) -> pd.DataFrame:
    """A row per period, a column per edition (dated by ``edition_date``; ``fetched``, when the answer was), each
    the series in that edition."""
    from .connectors import _period_index

    if not rows:
        raise NotFoundError(f"the OECD's revisions database holds no editions of {short(key) or 'the series'}")
    labels = sorted({str(r["period"]) for r in rows}, key=lambda p: _period_index([p])[0])
    periods = _period_index(labels)
    row_of = dict(zip(labels, range(len(labels))))
    editions = sorted({str(r["edition"]) for r in rows})
    col_of = {e: j for j, e in enumerate(editions)}
    grid = np.full((len(labels), len(editions)), np.nan)
    for r in rows:
        if r["value"] is not None:
            grid[row_of[str(r["period"])], col_of[str(r["edition"])]] = float(r["value"])
    return pd.DataFrame(grid, index=periods, columns=pd.DatetimeIndex([edition_date(e, fetched) for e in editions]))


def read_oecd_rev(source: str, **kw: Any) -> Dataset:
    """``oecd-rev://KEY``: the latest edition of a series of the OECD's revisions database; ``?vintage=2009-03-31``
    (or ``vintage=``) the edition in force that day; ``start=`` and ``end=`` keep the periods between them."""
    from .connectors import as_day
    from .connectors import _dataset, _ident, _now

    key, query = address(source)
    asked = [v for v in (query.get("vintage"), kw.get("vintage")) if v not in (None, "", "latest")]
    if len({str(as_day(v).date()) for v in asked}) > 1:
        raise SpecificationError(f"two different vintages asked for: {asked[0]} in the address and {asked[1]} as vintage=; give one of them")
    rows, info = parse_editions(download_series(key), key)
    frame = editions_table(rows, key, fetched=datetime.now())
    if asked:
        day = as_day(asked[0])
        live = [c for c in frame.columns if c <= day]
        if not live:
            raise SpecificationError(f"the OECD's first edition of {short(key)} is dated {frame.columns[0].date()} "
                                     f"(its month's last day), after {day.date()}")
        column = live[-1]
    else:
        column = frame.columns[-1]
    edition = column.strftime("%Y%m")
    series = frame[column].dropna()
    name = _ident(short(key))
    note = f"edition {edition}, dated {column.date()}" + ("" if asked else ", the latest")
    var = Variable(name, label=label(info), units=units(info), source=f"{SOURCE}: {info['key']} ({note}). {TERMS}",
                   source_key=info["key"], vintage=Vintage(column.date(), retrieved=datetime.now()), retrieved=_now(),
                   extra={"oecd_edition": edition, "base_period": info.get("base", "")})
    request = {"policy": "as_of", "date": str(day.date()), "resolved": str(column.date())} if asked else None  # the day asked: a replay asks for it again
    data = _dataset(pd.DataFrame({name: series}), {name: var}, f"OECD revisions database: {info['key']} (edition {edition})",
                    vintage=request, license=TERMS)
    start, end = query.get("start") or kw.get("start"), query.get("end") or kw.get("end")
    return data.select(span=(start or None, end or None)) if start or end else data


register_reader("oecd-rev", read_oecd_rev, Connector("OECD revisions database (monthly editions since 1999)",
                                                     "one series' key, area.frequency.measure, e.g. USA.Q.B1GQ_Q "
                                                     "(vintage=2009-03-31 for one edition)", "start", "end", vintage=True))
