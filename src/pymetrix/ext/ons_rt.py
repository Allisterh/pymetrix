"""The ONS's revisions triangles: ons-rt://.

    Dataset.read("ons-rt://ABMI")                      # UK quarterly GDP growth, the latest vintage
    Dataset.read("ons-rt://ABMI?vintage=2008-12-31")   # as it stood that day
    read_vintages("ons-rt://ABMI")                     # every vintage since 1992 (pymetrix.vintages)
    read_vintages("ons-rt://UNEMPLOYMENT_RATE")        # the unemployment rate, every vintage since 2010
    sorted(TRIANGLES)                                  # the names read

The Office for National Statistics publishes, with its main releases, revisions triangles: a series for every period
as it was published at each release since the triangle starts. ``TRIANGLES`` lists those read, by name (the ONS's
four-character series ID, its CDID, where the triangle has one):

    national accounts (quarterly)  ABMI and ABMI_ANNUAL (GDP), IHXW (GDP per head), ABMM (gross value added), YBGB
                                   (the GDP deflator), the expenditure components (ABJR, HAYO, NMRY, NPQT, CAFU, IKBK,
                                   IKBL, BQKQ, BQKO, IKBE, IKBF), the income components (DTWM, CAEQ, CAER, NHCZ, CGBX,
                                   CMVL), KG7P (business investment) and DGD8 (the household saving ratio)
    balance of payments            CA_BALANCE, CA_CREDITS, CA_DEBITS, and the same for TIG (trade in goods), TIS (trade
                                   in services), PRIMARY_INCOME and SECONDARY_INCOME
    monthly output                 MGDP and MGDP_3M (GDP), IOP and IOP_3M (production), MANUFACTURING and
                                   MANUFACTURING_3M, IOS and IOS_3M (services)
    labour market (monthly)        UNEMPLOYMENT_RATE, EMPLOYMENT_RATE, CLAIMANT_COUNT, AWE_TOTAL, AWE_REGULAR,
                                   AWE_REAL_TOTAL, AWE_REAL_REGULAR (average weekly earnings growth)
    migration                      MIGRATION_IN, MIGRATION_OUT, MIGRATION_NET (long-term international migration)

Each is a dataset on the ONS's site, published in editions (one per release); the latest edition's file holds every
vintage, so only it is read. Its address is found from the dataset's page (the page's JSON form, ``/data``): the first
edition it lists, then that edition's file (a zip of workbooks, or a workbook). Several triangles share a dataset (the
expenditure components share one zip): an edition's file fetched is kept in memory for ``REUSE_SECONDS``, so reading
them in turn asks the ONS once. A vintage is a row of the triangle, named by the month it was published (``Sep-26``,
``2018 Jul``, ``1996 June``, ``Nov 2022``, or a date); the ONS gives no day, so the vintage is dated the last day of that
month, the first day it is sure to have been out (the latest, read before its month ends: the day it was read), as the
OECD's revisions database is. The rows that summarise a triangle (first estimate, the estimate three years later, the
latest estimate) are left out, as are the revisions sheets and the significance tests, which a ``VintageTable`` gives
(``revision_analysis``). Most triangles are growth rates in percent, rounded as published; the balance of payments,
the saving ratio, the labour market's rates and counts and migration are levels (each triangle's ``units``). No key is
needed. The data are the ONS's, under the Open Government Licence (``TERMS``): each series' ``source`` attributes them.
Not read: the construction new orders triangle (its vintages are named by the quarter of the data, not the month
published), the outward mergers and acquisitions one (counts written with their revision, ``2,558 (+830)``), and those
published as .xls workbooks only (workforce jobs; unit labour costs and labour productivity, last published in 2021;
regional household income, 2015).
"""

from __future__ import annotations

import io
import json
import re
import time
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
PAGE = SITE + "{dataset}"  # a dataset's page: SITE and its path (``Triangle.dataset``)
SOURCE = "Office for National Statistics, revisions triangles"
TERMS = ("Source: Office for National Statistics, Crown copyright, licensed under the Open Government Licence v3.0 "
         "(nationalarchives.gov.uk/doc/open-government-licence/version/3); attribute the Office for National Statistics.")
MAX_ARCHIVE_PARTS = 50  # an edition's zip holds a few workbooks (the balance of payments: 15)
REUSE_SECONDS = 600  # an edition's file fetched is used again for this long (triangles that share a dataset)
_RECENT: dict[str, tuple[float, bytes]] = {}


class Triangle(NamedTuple):
    dataset: str  # the path of the dataset's page on the ONS's site
    workbook: str  # a word in the name of its workbook in the edition's zip ("" where the edition is one workbook)
    sheet: str  # the sheet of the values (its name, any case)
    label: str
    units: str
    freq: str  # the periods' frequency: Q, Y or M
    adjustment: Adjustment = Adjustment.SA


_GDP = "/economy/grossdomesticproductgdp/datasets/"
_ABMI = _GDP + "revisionstrianglesforukgdpabmi"
_MGDP = _GDP + "revisionstrianglesformonthlygdp"
_EXPENDITURE = _GDP + "revisionstrianglesforcomponentsfortheexpenditureapproachtothemeasureofukgdp"
_INCOME = _GDP + "revisionstrianglesforcomponentsfortheincomeapproachtothemeasureofukgdp"
_BOP = "/economy/nationalaccounts/balanceofpayments/datasets/balanceofpaymentsrevisiontriangles"
_IOP = "/economy/economicoutputandproductivity/output/datasets/revisionstotheindexofproduction"
_IOS = "/economy/economicoutputandproductivity/output/datasets/indexofservicesrevisionstriangles"
_LMS = "/employmentandlabourmarket/"
_AWE = _LMS + "peopleinwork/earningsandworkinghours/datasets/earn09averageweeklyearningsrevisiontriangle"
_MIGRATION = ("/peoplepopulationandcommunity/populationandmigration/internationalmigration/datasets/"
              "longterminternationalmigrationrevisiontriangles")
_QQ = "percent change on the previous quarter, seasonally adjusted"

TRIANGLES: dict[str, Triangle] = {
    "ABMI": Triangle(_ABMI, "quarterly", "triangle", "UK GDP at market prices, chained volume measures (ABMI): "
                     "quarter-on-quarter growth", _QQ, "Q"),
    "ABMI_ANNUAL": Triangle(_ABMI, "annual", "triangle", "UK GDP at market prices, chained volume measures (ABMI): "
                            "year-on-year growth", "percent change on the previous year", "Y", Adjustment.NSA),
    "MGDP": Triangle(_MGDP, "(m on m)", "estimate", "UK monthly GDP: month-on-month growth",
                     "percent change on the previous month, seasonally adjusted", "M"),
    "MGDP_3M": Triangle(_MGDP, "(3m on 3m)", "estimate", "UK monthly GDP: growth of three months on the previous three months",
                        "percent change of the latest three months on the three before, seasonally adjusted", "M"),
    "IHXW": Triangle(_GDP + "gdpperheadrevisiontrianglen3y7", "", "triangle",
                     "UK GDP per head, chained volume measures (IHXW): quarter-on-quarter growth", _QQ, "Q"),
    "ABMM": Triangle(_GDP + "revisionstrianglesforcomponentsforukgva", "", "triangle",
                     "UK gross value added at basic prices, chained volume measures (ABMM): quarter-on-quarter growth", _QQ, "Q"),
    "YBGB": Triangle(_GDP + "revisionstrianglesforukgdpdeflatorquarteronquarterayearago", "", "triangle",
                     "UK GDP implied deflator at market prices (YBGB): growth on the same quarter a year ago",
                     "percent change on the same quarter a year earlier, seasonally adjusted", "Q"),
    "KG7P": Triangle(_GDP + "revisionstogrossfixedcapitalformationandbusinessinvestment", "", "bi_triangle",
                     "UK business investment, chained volume measures (KG7P): quarter-on-quarter growth", _QQ, "Q"),
    "DGD8": Triangle("/economy/nationalaccounts/uksectoraccounts/datasets/revisionstrianglesforquarterlyhouseholdsavingratio",
                     "", "triangle", "UK household saving ratio (DGD8)", "percent of households' resources, seasonally adjusted", "Q"),
    "UNEMPLOYMENT_RATE": Triangle(_LMS + "peoplenotinwork/unemployment/datasets/unemploymentraterevisionstriangleunem04", "",
                                  "triangle", "UK unemployment rate, aged 16 and over (three months ending)",
                                  "percent of the economically active, seasonally adjusted", "M"),
    "EMPLOYMENT_RATE": Triangle(_LMS + "peopleinwork/employmentandemployeetypes/datasets/employmentraterevisionstriangleemp05",
                                "", "triangle", "UK employment rate, aged 16 to 64 (three months ending)",
                                "percent of the population aged 16 to 64, seasonally adjusted", "M"),
    # change in inventories: the ONS's sheet says quarter-on-quarter growth, but its values are the level (-4,103 in
    # 2026Q2), as in the national accounts
    "CAFU": Triangle(_EXPENDITURE, "cafu -", "triangle", "UK change in inventories, chained volume measures (CAFU)",
                     "£ million, chained volume measures, seasonally adjusted", "Q"),
    "CLAIMANT_COUNT": Triangle(_LMS + "peoplenotinwork/outofworkbenefits/datasets/claimantcountrevisionstrianglecla02", "",
                               "triangle", "UK claimant count", "thousands of people, seasonally adjusted", "M"),
}
for _cdid, _what in (("ABJR", "household final consumption expenditure"),
                     ("HAYO", "final consumption expenditure of non-profit institutions serving households"),
                     ("NMRY", "general government final consumption expenditure"), ("NPQT", "gross fixed capital formation"),
                     ("IKBK", "total exports"), ("IKBL", "total imports"),
                     ("BQKQ", "exports of goods"), ("BQKO", "imports of goods"), ("IKBE", "exports of services"),
                     ("IKBF", "imports of services")):
    TRIANGLES[_cdid] = Triangle(_EXPENDITURE, f"{_cdid.lower()} -", "triangle",
                                f"UK {_what}, chained volume measures ({_cdid}): quarter-on-quarter growth", _QQ, "Q")
for _cdid, _what in (("DTWM", "compensation of employees"), ("CAEQ", "public corporations' gross operating surplus"),
                     ("CAER", "private non-financial corporations' gross operating surplus"),
                     ("NHCZ", "financial corporations' gross operating surplus"), ("CGBX", "other income"),
                     ("CMVL", "taxes less subsidies")):
    TRIANGLES[_cdid] = Triangle(_INCOME, f"{_cdid.lower()} -", "triangle",
                                f"UK {_what}, current prices ({_cdid}): quarter-on-quarter growth", _QQ, "Q")
for _part, _what in (("CA", "current account"), ("TIG", "trade in goods"), ("TIS", "trade in services"),
                     ("PRIMARY_INCOME", "primary income"), ("SECONDARY_INCOME", "secondary income")):
    for _side in ("balance", "credits", "debits"):
        TRIANGLES[f"{_part}_{_side.upper()}"] = Triangle(_BOP, f"{_part.lower()}_{_side}.", "triangle",
                                                        f"UK balance of payments: {_what}, {_side}", "£ million, current prices", "Q")
for _name, _word, _what in (("IOP", "production - 1 month", "index of production: month-on-month growth"),
                            ("IOP_3M", "production - 3 month", "index of production: growth of three months on the three before"),
                            ("MANUFACTURING", "manufacturing - 1 month", "index of manufacturing: month-on-month growth"),
                            ("MANUFACTURING_3M", "manufacturing - 3 month",
                             "index of manufacturing: growth of three months on the three before")):
    TRIANGLES[_name] = Triangle(_IOP, _word, "triangle", f"UK {_what}",
                                "percent change" + (" of the latest three months on the three before" if _name.endswith("_3M")
                                                    else " on the previous month") + ", seasonally adjusted", "M")
TRIANGLES["IOS"] = Triangle(_IOS, "(m on m)", "triangle", "UK index of services: month-on-month growth",
                            "percent change on the previous month, seasonally adjusted", "M")
TRIANGLES["IOS_3M"] = Triangle(_IOS, "(3m on 3m)", "triangle", "UK index of services: growth of three months on the three before",
                               "percent change of the latest three months on the three before, seasonally adjusted", "M")
for _n, _name, _what in ((1, "AWE_TOTAL", "total pay (including bonuses)"), (2, "AWE_REGULAR", "regular pay (excluding bonuses)"),
                         (3, "AWE_REAL_TOTAL", "real total pay (including bonuses)"),
                         (4, "AWE_REAL_REGULAR", "real regular pay (excluding bonuses)")):
    TRIANGLES[_name] = Triangle(_AWE, "", f"{_n}. {_what.split(' (')[0]} revisions",
                                f"Great Britain average weekly earnings, {_what}: three-month average on a year earlier",
                                "percent change of the three months' average on the same three months a year earlier, "
                                "seasonally adjusted", "M")
for _side, _what in (("IN", "immigration"), ("OUT", "emigration"), ("NET", "net migration")):
    TRIANGLES[f"MIGRATION_{_side}"] = Triangle(_MIGRATION, "", f"estimate_{_side.lower()}_total",
                                               f"UK long-term international {_what}, year ending in the quarter",
                                               "people, the twelve months to the quarter's end", "Q", Adjustment.NSA)
_MONTHS = {m: i for i, m in enumerate(("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), 1)}
_HEADERS = ("relating to period", "time period row", "publication date")  # the cell naming the row of periods


def address(source: str) -> tuple[str, dict[str, str]]:
    """``ons-rt://ABMI?vintage=2008-12-31`` -> ("ABMI", {"vintage": "2008-12-31"})."""
    parts = urllib.parse.urlsplit(str(source))
    if parts.scheme.lower() != "ons-rt":
        raise SpecificationError(f"{source!r} is not an ons-rt:// address")
    name = (parts.netloc + parts.path).strip("/").strip().upper().replace("-", "_")
    if name not in TRIANGLES:
        raise SpecificationError(f"{name or 'none'} is not one of the ONS's revisions triangles read (e.g. ons-rt://ABMI; "
                                 "pymetrix.ext.ons_rt.TRIANGLES lists them)")
    return name, dict(urllib.parse.parse_qsl(parts.query))


def download(url: str) -> bytes:
    """An answer of the ONS's site (through the connectors' one fetch, which tests replace with recorded files)."""
    from . import connectors as transport

    return transport._get(url)


def edition_file(url: str, fresh: bool = False) -> bytes:
    """An edition's file, fetched once for ``REUSE_SECONDS`` (triangles of the same dataset share it); ``fresh``
    fetches it again."""
    now = time.monotonic()
    for old in [u for u, (t, _) in _RECENT.items() if now - t > REUSE_SECONDS or (fresh and u == url)]:
        del _RECENT[old]
    if url not in _RECENT:
        _RECENT[url] = (now, download(url))
    return _RECENT[url][1]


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
    workbook (.xlsx or .xlsm) whose name has the triangle's word (``Quarterly``, ``(M on M)``, ``ABJR -``)."""
    from .._archive import check_archive
    from .connectors import download_limit

    what = f"the ONS's edition of {name}"
    try:
        archive = zipfile.ZipFile(io.BytesIO(content))
    except zipfile.BadZipFile:
        raise SpecificationError(f"{what} is not a zip file or an xlsx workbook (an .xls workbook is not read)") from None
    with archive:
        names = archive.namelist()
        if "[Content_Types].xml" in names:
            return content  # a workbook already
        if len(names) > MAX_ARCHIVE_PARTS:
            raise SpecificationError(f"{what} holds {len(names)} files, more than the {MAX_ARCHIVE_PARTS} allowed: not read")
        check_archive(archive, what)
        word = TRIANGLES[name].workbook
        books = [i for i in archive.infolist() if i.filename.lower().endswith((".xlsx", ".xlsm"))
                 and word in i.filename.rsplit("/", 1)[-1].lower()]
        if len(books) != 1:
            raise SpecificationError(f"{what} holds {len(books)} workbooks named with {word!r} "
                                     f"({', '.join(names) or 'none'}), expected one")
        if books[0].file_size > download_limit():
            raise SpecificationError(f"{what}'s workbook is larger than the download limit: not read")
        return archive.read(books[0])


def _month(text: str) -> pd.Period | None:
    """A month written ``Sep-26``, ``Sep 2026``, ``2018 Jul``, ``1996 June``; None otherwise."""
    from .philly import _year

    m = re.fullmatch(r"([a-z]{3})[a-z]*[- ](\d{2}|\d{4})", text)
    if m and m.group(1) in _MONTHS:
        return pd.Period(year=_year(m.group(2)), month=_MONTHS[m.group(1)], freq="M")
    m = re.fullmatch(r"(\d{4})[- ]([a-z]{3})[a-z]*", text)
    if m and m.group(2) in _MONTHS:
        return pd.Period(year=int(m.group(1)), month=_MONTHS[m.group(2)], freq="M")
    return None


def vintage_label(value: Any) -> pd.Period | None:
    """The month a triangle's row was published, from its label: ``Sep-26``, ``2018 Jul``, ``1996 June``, ``Nov 2022``,
    or a date; None for a row that is not a vintage (``Latest Estimate``, ``Month 2 estimate``, ``PB1 estimate``)."""
    if isinstance(value, datetime):
        return pd.Period(value, freq="M")
    return _month(re.sub(r"\s+", " ", str(value or "").strip().lower()))


def _period(value: Any, freq: str) -> pd.Period:
    """A period of the triangle's header: ``1992 Q1``, ``1993``, ``1997 Feb``, ``Jan-20``, a date (a month, or the
    quarter it falls in), or ``YE Jun 21`` (the year ending June 2021: its last quarter, 2021Q2)."""
    text = re.sub(r"\s+", " ", str(value).strip())
    if isinstance(value, datetime):
        return pd.Period(value, freq=freq)
    if freq == "Q":
        m = re.fullmatch(r"(\d{4}) ?Q([1-4])", text, re.I)
        if m:
            return pd.Period(f"{m.group(1)}Q{m.group(2)}", freq="Q")
        m = re.fullmatch(r"YE (\w+ \d{2,4})(?: [PR])*", text, re.I)  # P, R: provisional, revised
        month = _month(m.group(1).lower()) if m else None
        if month is not None:
            return month.asfreq("Q")
    elif freq == "Y" and re.fullmatch(r"\d{4}", text):
        return pd.Period(text, freq="Y")
    elif freq == "M":
        month = _month(text.lower())
        if month is not None:
            return month
    raise SpecificationError(f"{value!r} is not a period of the triangle (expected "
                             f"{'1992 Q1' if freq == 'Q' else '1997 Feb' if freq == 'M' else '1993'})")


def _number(value: Any) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    try:
        return float(str(value).strip().replace(",", ""))
    except ValueError:
        return np.nan  # blank, "[x]", "-", "N/A", "#REF!"


def vintage_date(month: pd.Period, fetched: Any = None) -> pd.Timestamp:
    """The day a vintage is dated: the last day of the month it was published, or ``fetched`` if that came first."""
    day = month.end_time.normalize()
    return min(day, pd.Timestamp(str(fetched)).normalize()) if fetched else day


def _header(rows: list[tuple[Any, ...]]) -> tuple[int, int] | None:
    """The row of periods and the column of vintages' names: the last cell whose text starts as one of ``_HEADERS``
    (the business investment sheet has a summary table, then the triangle)."""
    found = None
    for i, row in enumerate(rows):
        for j, cell in enumerate(row[:3]):
            if cell is not None and str(cell).strip().lower().startswith(_HEADERS):
                found = (i, j)
                break
    return found


def parse_triangle(content: bytes, name: str) -> list[dict[str, Any]]:
    """A triangle's workbook (or an edition's zip) as observations {"vintage": "2008-12", "period", "value"}: one per
    published value of each vintage (a row named by a month), blanks and marks such as ``[x]`` left out."""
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
    head = _header(rows)
    if head is None:
        raise SpecificationError(f"the ONS's workbook of {name} has no row 'Relating to Period' naming the periods")
    at, col = head
    columns = {j: _period(v, tri.freq) for j, v in enumerate(rows[at]) if j > col and v is not None and str(v).strip()}
    out: list[dict[str, Any]] = []
    for row in rows[at + 1:]:
        month = vintage_label(row[col]) if len(row) > col else None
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
    """``ons-rt://NAME``: the latest vintage of one of the ONS's revisions triangles (``TRIANGLES``);
    ``?vintage=2008-12-31`` (or ``vintage=``) the vintage in force that day; ``start=`` and ``end=`` keep the periods
    between them."""
    from .connectors import as_day
    from .connectors import _dataset, _ident, _now

    name, query = address(source)
    asked = [v for v in (query.get("vintage"), kw.get("vintage")) if v not in (None, "", "latest")]
    if len({str(as_day(v).date()) for v in asked}) > 1:
        raise SpecificationError(f"two different vintages asked for: {asked[0]} in the address and {asked[1]} as vintage=; give one of them")
    edition = latest_edition(name)
    rows = parse_triangle(edition_file(edition["url"]), name)
    frame = triangle_table(rows, name, fetched=datetime.now())
    months = sorted({str(r["vintage"]) for r in rows})
    if asked:
        day = as_day(asked[0])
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
    var = Variable(ident, label=tri.label, units=tri.units, adjustment=tri.adjustment,
                   source=f"{SOURCE}: {name} ({note}; edition {edition['edition']}). {TERMS}", source_key=name,
                   vintage=Vintage(column.date(), retrieved=datetime.now()), retrieved=_now(),
                   extra={"ons_vintage": months[j], "ons_edition": edition["edition"]})
    request = {"policy": "as_of", "date": str(day.date()), "resolved": str(column.date())} if asked else None  # the day asked: a replay asks for it again
    data = _dataset(pd.DataFrame({ident: series}), {ident: var}, f"ONS revisions triangle: {name} ({months[j]})",
                    vintage=request, license=TERMS)
    start, end = query.get("start") or kw.get("start"), query.get("end") or kw.get("end")
    return data.select(span=(start or None, end or None)) if start or end else data


register_reader("ons-rt", read_ons_rt, Connector("ONS revisions triangles (UK vintages)",
                                                 "a triangle's name, e.g. ABMI (quarterly GDP growth), MGDP (monthly GDP), "
                                                 "UNEMPLOYMENT_RATE, CA_BALANCE (pymetrix.ext.ons_rt.TRIANGLES lists them; "
                                                 "vintage=2008-12-31 for one vintage)", "start", "end", vintage=True))
