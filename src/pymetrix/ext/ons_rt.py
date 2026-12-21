"""The ONS's revisions triangles for UK GDP: ons-rt://.

    Dataset.read("ons-rt://ABMI")                      # quarterly GDP growth, the latest vintage
    Dataset.read("ons-rt://ABMI?vintage=2008-12-31")   # as it stood that day
    read_vintages("ons-rt://ABMI")                     # every vintage since April 1992 (pymetrix.vintages)
    read_vintages("ons-rt://MGDP")                     # monthly GDP's month-on-month growth, every vintage since July 2018

The Office for National Statistics publishes, with each GDP release, revisions triangles: a series' growth rate for
every period as it was published in every month since the triangle starts. Four are read (``TRIANGLES``):

    ABMI         quarterly GDP at market prices, chained volume measures: growth on the previous quarter (since 1992)
    ABMI_ANNUAL  the same, annual: growth on the previous year (since 1994)
    MGDP         monthly GDP: growth on the previous month (since July 2018, the first monthly estimate)
    MGDP_3M      monthly GDP: growth of the latest three months on the three before

Each is a dataset on the ONS's site, published in editions (one per release); the latest edition's workbook holds
every vintage, so only it is read. Its address is found from the dataset's page (the page's JSON form, ``/data``):
the first edition it lists, then that edition's file (a zip of workbooks, or a workbook). A vintage is a row of the
triangle, named by the month it was published (``Sep-26``, ``2018 Jul``); the ONS gives no day, so the vintage is
dated the last day of that month, the first day it is sure to have been out (the latest, read before its month ends:
the day it was read), as the OECD's revisions database is. The rows that summarise the triangle (first estimate, the
estimate three years later, the latest estimate) are left out, as are the revisions sheets and the significance tests,
which a ``VintageTable`` gives (``revision_analysis``). The values are growth rates in percent, seasonally adjusted, as
published (rounded to one decimal). No key is needed. The data are the ONS's, under the Open Government Licence
(``TERMS``): each series' ``source`` attributes them.
"""

from __future__ import annotations

import io
import json
import re
import urllib.parse
import zipfile
from datetime import datetime
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pandas as pd

from ..errors import NotFoundError, SpecificationError
from ..io.registry import Connector, register_reader
from ..metadata import Adjustment, Variable, Vintage

if TYPE_CHECKING:
    from ..data import Dataset

__all__ = ["SITE", "TERMS", "TRIANGLES", "address", "parse_triangle", "read_ons_rt", "vintage_date"]

SITE = "https://www.ons.gov.uk"
PAGE = SITE + "/economy/grossdomesticproductgdp/datasets/{dataset}"
SOURCE = "Office for National Statistics, revisions triangles"
TERMS = ("Source: Office for National Statistics, licensed under the Open Government Licence v3.0 "
         "(nationalarchives.gov.uk/doc/open-government-licence/version/3); attribute the Office for National Statistics.")
MAX_ARCHIVE_PARTS = 50  # an edition's zip holds a workbook or two


class Triangle(NamedTuple):
    dataset: str  # the dataset's name on the ONS's site
    workbook: str  # a word in the name of its workbook in the edition's zip (``Quarterly``, ``(M on M)``)
    sheet: str  # the sheet of the growth rates
    label: str
    units: str
    freq: str  # the periods' frequency: Q, Y or M


TRIANGLES: dict[str, Triangle] = {
    "ABMI": Triangle("revisionstrianglesforukgdpabmi", "quarterly", "triangle",
                     "UK GDP at market prices, chained volume measures (ABMI): quarter-on-quarter growth",
                     "percent change on the previous quarter, seasonally adjusted", "Q"),
    "ABMI_ANNUAL": Triangle("revisionstrianglesforukgdpabmi", "annual", "triangle",
                            "UK GDP at market prices, chained volume measures (ABMI): year-on-year growth",
                            "percent change on the previous year", "Y"),
    "MGDP": Triangle("revisionstrianglesformonthlygdp", "(m on m)", "estimate",
                     "UK monthly GDP: month-on-month growth", "percent change on the previous month, seasonally adjusted", "M"),
    "MGDP_3M": Triangle("revisionstrianglesformonthlygdp", "(3m on 3m)", "estimate",
                        "UK monthly GDP: growth of three months on the previous three months",
                        "percent change of the latest three months on the three before, seasonally adjusted", "M"),
}
_MONTHS = {m: i for i, m in enumerate(("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), 1)}


def address(source: str) -> tuple[str, dict[str, str]]:
    """``ons-rt://ABMI?vintage=2008-12-31`` -> ("ABMI", {"vintage": "2008-12-31"})."""
    parts = urllib.parse.urlsplit(str(source))
    if parts.scheme.lower() != "ons-rt":
        raise SpecificationError(f"{source!r} is not an ons-rt:// address")
    name = (parts.netloc + parts.path).strip("/").strip().upper().replace("-", "_")
    if name not in TRIANGLES:
        raise SpecificationError(f"the ONS's revisions triangles read are {', '.join(TRIANGLES)}, not {name or 'none'} "
                                 "(e.g. ons-rt://ABMI)")
    return name, dict(urllib.parse.parse_qsl(parts.query))


def download(url: str) -> bytes:
    """An answer of the ONS's site (through the connectors' one fetch, which tests replace with recorded files)."""
    from . import connectors as transport

    return transport._get(url)


def _json(url: str, what: str) -> dict[str, Any]:
    content = download(url)  # its refusals (a project not trusted, a ValueError) are not "not JSON"
    try:
        found = json.loads(content.decode("utf-8-sig"))
    except ValueError:
        raise SpecificationError(f"the ONS's answer for {what} is not JSON ({url})") from None
    if not isinstance(found, dict):
        raise SpecificationError(f"the ONS's answer for {what} is not a page's description ({url})")
    return found


def latest_edition(name: str) -> dict[str, str]:
    """The latest edition of a triangle's dataset: {"uri", "edition", "file", "url", "released"}, from the dataset's
    page and the edition's page (their JSON forms)."""
    tri = TRIANGLES[name]
    page = PAGE.format(dataset=tri.dataset)
    editions = [e.get("uri", "") for e in _json(page + "/data", f"the dataset of {name}").get("datasets") or []
                if isinstance(e, dict) and str(e.get("uri", "")).startswith("/")]
    if not editions:
        raise NotFoundError(f"the ONS's page of {name}'s revisions triangles lists no edition ({page})")
    uri = editions[0]
    found = _json(SITE + uri + "/data", f"the latest edition of {name}")
    files = [d.get("file", "") for d in found.get("downloads") or [] if isinstance(d, dict) and d.get("file")]
    if not files:
        raise NotFoundError(f"the ONS's latest edition of {name}'s revisions triangles has no file ({SITE}{uri})")
    description = found.get("description") or {}
    return {"uri": uri, "edition": str(description.get("edition") or uri.rsplit("/", 1)[-1]), "file": files[0],
            "url": f"{SITE}/file?uri={uri}/{files[0]}", "released": str(description.get("releaseDate") or "")[:10]}


def workbook(content: bytes, name: str) -> bytes:
    """The triangle's workbook from an edition's file: the file itself if it is a workbook, otherwise the zip's
    workbook whose name has the triangle's word (``Quarterly``, ``(M on M)``)."""
    from .._archive import check_archive
    from .connectors import download_limit

    what = f"the ONS's edition of {name}"
    try:
        archive = zipfile.ZipFile(io.BytesIO(content))
    except zipfile.BadZipFile:
        raise SpecificationError(f"{what} is not a zip file or an xlsx workbook (an older .xls edition is not read)") from None
    with archive:
        names = archive.namelist()
        if "[Content_Types].xml" in names:
            return content  # a workbook already
        if len(names) > MAX_ARCHIVE_PARTS:
            raise SpecificationError(f"{what} holds {len(names)} files, more than the {MAX_ARCHIVE_PARTS} allowed: not read")
        check_archive(archive, what)
        word = TRIANGLES[name].workbook
        books = [i for i in archive.infolist() if i.filename.lower().endswith(".xlsx")
                 and word in i.filename.rsplit("/", 1)[-1].lower()]
        if len(books) != 1:
            raise SpecificationError(f"{what} holds {len(books)} workbooks named with {word!r} "
                                     f"({', '.join(names) or 'none'}), expected one")
        if books[0].file_size > download_limit():
            raise SpecificationError(f"{what}'s workbook is larger than the download limit: not read")
        return archive.read(books[0])


def vintage_label(value: Any) -> pd.Period | None:
    """The month a triangle's row was published, from its label: ``Sep-26``, ``2018 Jul``, ``Jul 2018``, or a date;
    None for a row that is not a vintage (``Latest Estimate``, ``Month 2 estimate``)."""
    if isinstance(value, datetime):
        return pd.Period(value, freq="M")
    text = str(value or "").strip().lower()
    m = re.fullmatch(r"([a-z]{3})[a-z]*[- ](\d{2}|\d{4})", text)
    if m and m.group(1) in _MONTHS:
        from .philly import _year

        return pd.Period(year=_year(m.group(2)), month=_MONTHS[m.group(1)], freq="M")
    m = re.fullmatch(r"(\d{4})[- ]([a-z]{3})[a-z]*", text)
    if m and m.group(2) in _MONTHS:
        return pd.Period(year=int(m.group(1)), month=_MONTHS[m.group(2)], freq="M")
    return None


def _period(value: Any, freq: str) -> pd.Period:
    text = re.sub(r"\s+", " ", str(value).strip())
    if freq == "Q":
        m = re.fullmatch(r"(\d{4}) ?Q([1-4])", text, re.I)
        if m:
            return pd.Period(f"{m.group(1)}Q{m.group(2)}", freq="Q")
    elif freq == "Y" and re.fullmatch(r"\d{4}", text):
        return pd.Period(text, freq="Y")
    elif freq == "M":
        month = vintage_label(text)
        if month is not None:
            return month
    raise SpecificationError(f"{value!r} is not a period of the triangle (expected {'1992 Q1' if freq == 'Q' else '1997 Feb' if freq == 'M' else '1993'})")


def _number(value: Any) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    try:
        return float(str(value).strip())
    except ValueError:
        return np.nan


def vintage_date(month: pd.Period, fetched: Any = None) -> pd.Timestamp:
    """The day a vintage is dated: the last day of the month it was published, or ``fetched`` if that came first."""
    day = month.end_time.normalize()
    return min(day, pd.Timestamp(str(fetched)).normalize()) if fetched else day


def parse_triangle(content: bytes, name: str) -> list[dict[str, Any]]:
    """A triangle's workbook (or an edition's zip) as observations {"vintage": "2008-12", "period", "value"}: one per
    published value of each vintage (a row named by a month), blanks left out."""
    from .philly import _check_workbook

    tri = TRIANGLES[name]
    book_bytes = workbook(content, name)
    _check_workbook(book_bytes, name, what=f"the ONS's workbook of {name}")
    try:
        import openpyxl
    except ImportError as exc:
        raise ImportError("Reading the ONS's revisions triangles needs openpyxl: pip install 'pymetrix[excel]'") from exc
    book = openpyxl.load_workbook(io.BytesIO(book_bytes), read_only=True, data_only=True)
    try:
        sheets = {ws.title.strip().lower(): ws for ws in book.worksheets}
        if tri.sheet not in sheets:
            raise SpecificationError(f"the ONS's workbook of {name} has no sheet {tri.sheet!r} (sheets: {', '.join(sheets)})")
        rows = list(sheets[tri.sheet].iter_rows(values_only=True))
    finally:
        book.close()
    head = next((i for i, r in enumerate(rows) if r and str(r[0] or "").strip().lower() == "relating to period"), None)
    if head is None:
        raise SpecificationError(f"the ONS's workbook of {name} has no row 'Relating to Period' naming the periods")
    columns = {j: _period(v, tri.freq) for j, v in enumerate(rows[head][1:], start=1) if v is not None and str(v).strip()}
    out: list[dict[str, Any]] = []
    for row in rows[head + 1:]:
        month = vintage_label(row[0]) if row else None
        if month is None:
            continue
        for j, period in columns.items():
            value = _number(row[j]) if j < len(row) else np.nan
            if np.isfinite(value):
                out.append({"vintage": str(month), "period": str(period), "value": value})
    if not out:
        raise NotFoundError(f"the ONS's workbook of {name} holds no vintages")
    return out


def triangle_table(rows: list[dict[str, Any]], name: str, fetched: Any = None) -> pd.DataFrame:
    """A row per period, a column per vintage (dated by ``vintage_date``), missing where a vintage had no value."""
    if not rows:
        raise NotFoundError(f"the ONS's triangle of {name} holds no vintages")
    freq = TRIANGLES[name].freq
    periods = sorted({pd.Period(str(r["period"]), freq=freq) for r in rows})
    months = sorted({pd.Period(str(r["vintage"]), freq="M") for r in rows})
    row_of = {p: i for i, p in enumerate(periods)}
    col_of = {m: j for j, m in enumerate(months)}
    grid = np.full((len(periods), len(months)), np.nan)
    for r in rows:
        grid[row_of[pd.Period(str(r["period"]), freq=freq)], col_of[pd.Period(str(r["vintage"]), freq="M")]] = float(r["value"])
    return pd.DataFrame(grid, index=pd.PeriodIndex(periods), columns=pd.DatetimeIndex([vintage_date(m, fetched) for m in months]))


def read_ons_rt(source: str, **kw: Any) -> Dataset:
    """``ons-rt://NAME``: the latest vintage of one of the ONS's GDP revisions triangles (``TRIANGLES``);
    ``?vintage=2008-12-31`` (or ``vintage=``) the vintage in force that day; ``start=`` and ``end=`` keep the periods
    between them."""
    from .connectors import _dataset, _ident, _now

    name, query = address(source)
    asked = [v for v in (query.get("vintage"), kw.get("vintage")) if v not in (None, "", "latest")]
    if len({str(pd.Timestamp(str(v)).date()) for v in asked}) > 1:
        raise SpecificationError(f"two different vintages asked for: {asked[0]} in the address and {asked[1]} as vintage=; give one of them")
    edition = latest_edition(name)
    rows = parse_triangle(download(edition["url"]), name)
    frame = triangle_table(rows, name, fetched=datetime.now())
    months = sorted({str(r["vintage"]) for r in rows})
    if asked:
        day = pd.Timestamp(str(asked[0])).normalize()
        live = [j for j, c in enumerate(frame.columns) if c <= day]
        if not live:
            raise SpecificationError(f"the ONS's first vintage of {name} is dated {frame.columns[0].date()} "
                                     f"(its month's last day), after {day.date()}")
        j = live[-1]
    else:
        j = len(frame.columns) - 1
    column = frame.columns[j]
    tri = TRIANGLES[name]
    series = frame.iloc[:, j].dropna()
    ident = _ident(name)
    note = f"vintage published in {months[j]}, dated {column.date()}" + ("" if asked else ", the latest")
    var = Variable(ident, label=tri.label, units=tri.units, adjustment=Adjustment.SA if tri.freq != "Y" else Adjustment.NSA,
                   source=f"{SOURCE}: {name} ({note}; edition {edition['edition']})", source_key=name,
                   vintage=Vintage(column.date(), retrieved=datetime.now()), retrieved=_now(),
                   extra={"ons_vintage": months[j], "ons_edition": edition["edition"]})
    request = {"policy": "as_of", "date": str(column.date())} if asked else None
    data = _dataset(pd.DataFrame({ident: series}), {ident: var}, f"ONS revisions triangle: {name} ({months[j]})",
                    vintage=request, license=TERMS)
    start, end = query.get("start") or kw.get("start"), query.get("end") or kw.get("end")
    return data.select(span=(start or None, end or None)) if start or end else data


register_reader("ons-rt", read_ons_rt, Connector("ONS revisions triangles (UK GDP vintages)",
                                                 "a triangle's name: ABMI (quarterly GDP growth), ABMI_ANNUAL, MGDP "
                                                 "(monthly GDP growth) or MGDP_3M (vintage=2008-12-31 for one vintage)",
                                                 "start", "end", vintage=True))
