"""The Deutsche Bundesbank's real-time data for Germany (its dataflow BBKRT): bbk-rt://.

    Dataset.read("bbk-rt://Q.DE.Y.A.AG1.CA010.A.I")                    # German real GDP, the latest vintage
    Dataset.read("bbk-rt://Q.DE.Y.A.AG1.CA010.A.I?vintage=2020-01-31") # as it stood that day
    read_vintages("bbk-rt://Q.DE.Y.A.AG1.CA010.A.I")                   # every vintage (pymetrix.vintages)
    read_vintages("bbk-rt://M.DE.Y.I.IP1.AA020.C.I")                   # (any BBKRT series: its key without the release)

The Bundesbank keeps Germany's main national accounts, short-term business, labour market and price series as they
were published, some from 1995. A series is named by its key in the dataflow BBKRT, eight codes (frequency, area,
adjustment, the account system, the indicator's category and its identifier, the price basis, the calculation basis):
``Q.DE.Y.A.AG1.CA010.A.I`` is quarterly GDP, price-adjusted (chain-linked), an index, calendar and seasonally adjusted.
The address is named as ``ecb-rtd://`` is, the agency and then its real-time dataflow: the Bundesbank's is BBKRT (BBK
and RT), so ``bbk-rt://``; BBK is also what ``sdmx://BBK/...`` calls the Bundesbank.

Each vintage is a series of its own in BBKRT: three more key dimensions name the day it was published
(``BBK_RTD_REL_YEAR``, ``BBK_RTD_REL_MONTH``, ``BBK_RTD_REL_DAY``), so ``Q.DE.Y.A.AG1.CA010.A.I.2026.09.30`` is the
release of 30 September 2026. The data service answers every vintage of a key given without them, and
``lastNVintages``, ``firstNVintages``, ``startVintage`` and ``endVintage`` (days, YYYY-MM-DD) choose some. Each
vintage is the series exactly as the Bundesbank gives it for that day; nothing is carried from one to the next, for:

- the early vintages (to about 2005) cover a moving window of recent years only (that of September 1995 has GDP from
  1992 to 1995Q2): a period outside a vintage's window is missing from it, not withdrawn;
- the index base or the currency changes with the vintages (GDP: 1991=100 to 2020=100; DEM to EUR in 1999), and a
  vintage is all on one base: the table's ``units`` are the latest vintage's, and the source says when they changed.

Before about 2000 the Bundesbank did not record the day of a release: day 40 is "exact date unknown" and 41 "exact
date unknown, first release of the month". Such a vintage is dated the first day of the next month, as the
Bundesbank's ``endVintage`` places it (``endVintage=1996-12-31`` leaves out the release of "1996-12-40",
``1997-01-01`` has it), so a vintage is never used before it was published; of two releases dated the same day, the
later one (40 after 41, a known day after both) is kept. The release as the Bundesbank codes it is kept in
``releases`` and in one vintage's ``extra``.

No key is needed. The data are the Bundesbank's, used under its terms (``TERMS``).
"""

from __future__ import annotations

import csv
import io
import re
import urllib.parse
import zipfile
from datetime import datetime
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..errors import NotFoundError, SpecificationError
from ..io.registry import Connector, register_reader
from ..metadata import Adjustment, Variable, Vintage

if TYPE_CHECKING:
    from ..data import Dataset

__all__ = ["HISTORY", "TERMS", "address", "history_releases", "history_table", "parse_history", "read_bbk_rt",
           "release_day"]

ROOT = "https://api.statistiken.bundesbank.de/rest/data/BBKRT"
HISTORY = ROOT + "/{key}"  # every vintage of the series
LATEST = ROOT + "/{key}?lastNVintages=1"
AS_OF = ROOT + "/{key}?endVintage={day}&lastNVintages=1"  # the vintage in force on a day (endVintage includes it)
FIRST = ROOT + "/{key}?firstNVintages=1"
# SDMX-CSV 1.0, with codes and English where the Bundesbank has it (as the sdmx://BBK connector asks)
HEADERS = {"Accept": "application/vnd.sdmx.data+csv;version=1.0.0", "Accept-Language": "en"}
SOURCE = "Deutsche Bundesbank, real-time data (BBKRT)"
TERMS = ("Deutsche Bundesbank terms of use (bundesbank.de); attribute the source: Deutsche Bundesbank, "
         "real-time database (BBKRT)")
_KEY = re.compile(r"[A-Z0-9_]+(\.[A-Z0-9_]+){7}")
_RELEASE = re.compile(r"(\.[0-9]{4}\.[0-9]{2}\.[0-9]{2})$")
_ADJUSTMENT = {"N": Adjustment.NSA, "S": Adjustment.SA, "Y": Adjustment.SA}  # unadjusted; seasonally; and calendar adjusted
_MULTIPLIER = {"0": "", "3": "thousands", "6": "millions", "9": "billions", "12": "trillions"}
_UNKNOWN_DAYS = {"40": 1, "41": 0}  # exact day unknown; unknown, the month's first release (the earlier of the two)
MAX_ZIP_PARTS = 1000  # the most CSV files a zipped answer may hold


def address(source: str) -> tuple[str, dict[str, str]]:
    """``bbk-rt://Q.DE.Y.A.AG1.CA010.A.I?vintage=2020-01-31`` -> ("Q.DE.Y.A.AG1.CA010.A.I", {"vintage": "2020-01-31"})."""
    parts = urllib.parse.urlsplit(str(source))
    if parts.scheme.lower() != "bbk-rt":
        raise SpecificationError(f"{source!r} is not a bbk-rt:// address")
    key = (parts.netloc + parts.path).strip("/").strip().upper()
    if key.startswith("BBKRT."):
        key = key[6:]  # the Bundesbank's full series key, BBKRT.Q.DE.Y.A.AG1.CA010.A.I
    query = dict(urllib.parse.parse_qsl(parts.query))
    if _KEY.fullmatch(_RELEASE.sub("", key)) and _RELEASE.search(key):
        y, m, d = _RELEASE.search(key).group(1).strip(".").split(".")
        try:  # the day the release is dated (day 40 or 41: the first of the next month), so the vintage reaches it
            when = str(release_day(y, m, d)[0].date())
        except SpecificationError:
            when = f"{y}-{m}-28"
        raise SpecificationError(f"{key} is one release of a series: give the series' key, eight codes, and the day as "
                                 f"vintage=, e.g. bbk-rt://{_RELEASE.sub('', key)}?vintage={when}")
    if not _KEY.fullmatch(key):
        raise SpecificationError("give one series of the Bundesbank's BBKRT by its key, eight codes, e.g. "
                                 "bbk-rt://Q.DE.Y.A.AG1.CA010.A.I (several: read them one at a time)")
    return key, query


def download(url: str) -> bytes:
    """An answer of the Bundesbank's data service (through the connectors' one fetch, which tests replace)."""
    from . import connectors as transport

    return transport._get(url, HEADERS)


def release_day(year: str, month: str, day: str) -> tuple[pd.Timestamp, int]:
    """The day a release is dated, and its rank among releases dated that day (higher: later). Day 40 or 41 (exact
    day unknown) is dated the first day of the next month, ranked before a release known to be of that day."""
    y, m = int(year), int(month)
    if day in _UNKNOWN_DAYS:
        return (pd.Timestamp(y, m, 1) + pd.offsets.MonthBegin(1)), _UNKNOWN_DAYS[day]
    try:
        return pd.Timestamp(y, m, int(day)), 2
    except ValueError:
        raise SpecificationError(f"the Bundesbank's release {year}-{month}-{day} is not a day") from None


def _units(unit: str, mult: str) -> str:
    scale = _MULTIPLIER.get(mult.strip(), "")
    return f"{scale} of {unit}" if scale and unit else unit


def _texts(content: bytes, key: str) -> list[str]:
    """The CSV text of an answer: the answer itself, or each CSV file of a zipped one (the Bundesbank's documentation
    says CSV answers of more than 200 series come zipped; it has sent BBKRT's 600 vintages of a series unzipped)."""
    if not content.startswith(b"PK"):
        return [content.decode("utf-8-sig")]
    from .connectors import download_limit

    what = f"the Bundesbank's zipped answer for {key or 'the series'}"
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            parts = [p for p in archive.infolist() if p.filename.lower().endswith(".csv")]
            if len(parts) > MAX_ZIP_PARTS:
                raise SpecificationError(f"{what} has {len(parts)} files, more than the {MAX_ZIP_PARTS} allowed: not read")
            if sum(p.file_size for p in parts) > download_limit():
                raise SpecificationError(f"{what} would unzip to more than the download limit of "
                                         f"{download_limit() / 2**20:g} MB: not read")
            return [archive.read(p).decode("utf-8-sig") for p in parts]
    except (zipfile.BadZipFile, OSError, RuntimeError) as exc:
        raise SpecificationError(f"{what} could not be unzipped ({exc})") from None


def history_releases(content: bytes, key: str = "") -> list[dict[str, Any]]:
    """The vintages in the Bundesbank's answer (SDMX-CSV, or a zip of such files), oldest first: {"release" (as the
    Bundesbank codes it, 1996-12-40), "day" (the day it is dated, 1997-01-01), "rank", "units", "periods", "values"}."""
    needed = {"BBK_RTD_REL_YEAR", "BBK_RTD_REL_MONTH", "BBK_RTD_REL_DAY", "TIME_PERIOD", "OBS_VALUE"}
    rows: list[dict[str, str]] = []
    for text in _texts(content, key):
        reader = csv.DictReader(io.StringIO(text))
        if not reader.fieldnames or not needed <= set(reader.fieldnames):
            raise SpecificationError(f"the Bundesbank's answer for {key or 'the series'} is not of its real-time data "
                                     f"(columns: {', '.join(reader.fieldnames or [])})")
        rows.extend(reader)
    found: dict[str, dict[str, Any]] = {}
    for row in rows:
        period = (row.get("TIME_PERIOD") or "").strip()
        if not period:
            continue
        y, m, d = (row[c].strip() for c in ("BBK_RTD_REL_YEAR", "BBK_RTD_REL_MONTH", "BBK_RTD_REL_DAY"))
        release = f"{y}-{m}-{d}"
        if release not in found:
            day, rank = release_day(y, m, d)
            found[release] = {"release": release, "day": str(day.date()), "rank": rank,
                              "units": _units((row.get("UNIT") or "").strip(), row.get("UNIT_MULT") or ""),
                              "periods": [], "values": []}
        value = (row.get("OBS_VALUE") or "").strip()
        found[release]["periods"].append(period)
        found[release]["values"].append(float(value) if value not in ("", "NaN") else None)
    return sorted(found.values(), key=lambda r: (r["day"], r["rank"]))


def history_table(releases: list[dict[str, Any]], key: str = "") -> pd.DataFrame:
    """The table of the vintages ``history_releases`` gives: a row per period, a column per day a vintage is dated,
    each the series exactly as that vintage has it (missing outside it). Of two vintages dated the same day, the
    later is kept."""
    from .connectors import _period_index

    if not releases:
        raise NotFoundError(f"the Bundesbank's BBKRT holds no vintages of {key or 'the series'}")
    labels = sorted({p for r in releases for p in r["periods"]}, key=lambda p: _period_index([p])[0])
    columns: dict[pd.Timestamp, pd.Series] = {}
    for r in sorted(releases, key=lambda r: (r["day"], r["rank"])):  # a later release of a day replaces an earlier
        values = [np.nan if v is None else float(v) for v in r["values"]]
        columns[pd.Timestamp(r["day"])] = pd.Series(values, index=list(r["periods"]), dtype=float)
    frame = pd.DataFrame(columns).reindex(labels)
    frame.index = _period_index(labels)
    return frame


def parse_history(content: bytes, key: str = "") -> pd.DataFrame:
    """The Bundesbank's answer (SDMX-CSV) as a table of vintages (``history_table``)."""
    return history_table(history_releases(content, key), key)


def unit_changes(releases: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """(units, the day of the first vintage in them), each time the units change from one vintage to the next."""
    out: list[tuple[str, str]] = []
    for r in sorted(releases, key=lambda r: (r["day"], r["rank"])):
        if not out or out[-1][0] != r["units"]:
            out.append((r["units"], r["day"]))
    return out


def _one(url: str, key: str) -> list[dict[str, Any]] | None:
    """The vintages of one answer, None where the Bundesbank has none (HTTP 404)."""
    try:
        return history_releases(download(url), key)
    except ConnectionError as exc:
        if "404" in str(exc):
            return None
        raise


def read_bbk_rt(source: str, **kw: Any) -> Dataset:
    """``bbk-rt://KEY``: the latest vintage of a BBKRT series; ``?vintage=2020-01-31`` (or ``vintage=``) the vintage
    in force that day; ``start=`` and ``end=`` keep the periods between them."""
    from .connectors import as_day
    from .connectors import _dataset, _ident, _now

    key, query = address(source)
    asked = [v for v in (query.get("vintage"), kw.get("vintage")) if v not in (None, "", "latest")]
    if len({str(as_day(v).date()) for v in asked}) > 1:
        raise SpecificationError(f"two different vintages asked for: {asked[0]} in the address and {asked[1]} as vintage=; give one of them")
    day = as_day(asked[0]) if asked else None
    found = _one(AS_OF.format(key=key, day=day.date()) if day is not None else LATEST.format(key=key), key)
    if found and day is not None:
        found = [r for r in found if pd.Timestamp(r["day"]) <= day]  # an unknown day after the asked one: not yet in force
    if not found:
        first = _one(FIRST.format(key=key), key) if day is not None else None
        if first:
            raise SpecificationError(f"the Bundesbank's first vintage of {key} is of {first[0]['day']} "
                                     f"(released {first[0]['release']}), after {day.date()}")
        raise NotFoundError(f"the Bundesbank's BBKRT has no series {key} (bbk-rt:// takes a series' key, eight codes)")
    release = found[-1]
    column = pd.Timestamp(release["day"])
    frame = history_table([release], key)
    series = frame[column].dropna()
    name = _ident(key)
    note = f"vintage of {column.date()}" + (f", released {release['release']}" if release["rank"] < 2 else "") + \
        ("" if asked else ", the latest")
    var = Variable(name, label=key, units=release["units"], adjustment=_ADJUSTMENT.get(key.split(".")[2], Adjustment.NSA),
                   source=f"{SOURCE}: {key} ({note}). {TERMS}", source_key=key, vintage=Vintage(column.date(), retrieved=datetime.now()),
                   retrieved=_now(), extra={"bbk_release": release["release"], "bbk_vintage": str(column.date())})
    request = {"policy": "as_of", "date": str(day.date()), "resolved": str(column.date())} if day is not None else None
    data = _dataset(pd.DataFrame({name: series}), {name: var}, f"Bundesbank real-time data: {key} ({column.date()})",
                    vintage=request, license=TERMS)
    start, end = query.get("start") or kw.get("start"), query.get("end") or kw.get("end")
    return data.select(span=(start or None, end or None)) if start or end else data


register_reader("bbk-rt", read_bbk_rt, Connector("Bundesbank real-time data (German vintages)",
                                                 "one series' key in the Bundesbank's BBKRT, e.g. Q.DE.Y.A.AG1.CA010.A.I "
                                                 "(vintage=2020-01-31 for one vintage)", "start", "end", vintage=True))
