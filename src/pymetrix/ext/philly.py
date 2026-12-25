"""The Philadelphia Fed's Real-Time Data Set for Macroeconomists (RTDSM): philly://.

    Dataset.read("philly://ROUTPUT")                          # the latest quarterly vintage of real output
    Dataset.read("philly://ROUTPUT?vintage=1998Q4")           # the vintage of 1998Q4 (dated 15 November 1998)
    Dataset.read("philly://EMPLOY?vintage=2020M4")            # a monthly vintage: payroll employment as of mid-April 2020
    Dataset.read("philly://ROUTPUT", vintage="2008-10-01")    # the vintage in force that day (2008Q3, of 15 August)
    read_vintages("philly://ROUTPUT")                         # every quarterly vintage (pymetrix.vintages)
    read_vintages("philly://RUC?vintages=monthly")            # every monthly vintage

The RTDSM (Croushore and Stark 2001) keeps, for each of its variables (ROUTPUT, NOUTPUT, P, RCON, EMPLOY, RUC, CPI,
...), every vintage of the data as a workbook: a row per observation date (``1947:Q1``, or ``1947:01`` for monthly
data) and a column per vintage, named by the variable and the vintage (``ROUTPUT65Q4``, ``ROUTPUT98Q4``,
``ROUTPUT24Q3``, or ``EMPLOY98M11`` for a monthly vintage), with ``#N/A`` where a vintage has no value (periods not
yet observed, or earlier than the vintage's history goes back). The workbooks are public and need no key:
``WORKBOOK`` is the address, with the variable, the vintages' frequency (``Qv`` quarterly, ``Mv`` monthly) and the
data's (``Qd``, ``Md``) in the file's name.

Vintage dates. The RTDSM's documentation dates a quarterly vintage at the middle of its quarter, the data as they stood
on the 15th day of the quarter's middle month, and a monthly vintage at the middle of its month, the 15th: so
1965Q4 is 15 November 1965, 1998Q1 is 15 February 1998 and 1998M11 is 15 November 1998 (``vintage_date``). A
two-digit year in a column's name is in the 1900s when it is later than the current year's last two digits (65 is
1965), in the 2000s otherwise (24 is 2024): the data set starts in 1965.

Units are those of the RTDSM's documentation (``VARIABLES``); real and price-index series are in the base year of each
vintage, which changed with benchmark revisions, so levels from vintages far apart are not comparable (growth rates
are: ``VintageTable.transform("400*dlog")`` works within each vintage). The data are the Federal Reserve Bank of
Philadelphia's, used under its terms of use (``TERMS``): each series' ``source`` attributes them.
"""

from __future__ import annotations

import io
import re
import urllib.parse
import zipfile
from datetime import date, datetime
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..errors import SpecificationError
from ..io.registry import Connector, register_reader
from ..metadata import Adjustment, Variable, Vintage

if TYPE_CHECKING:
    from ..data import Dataset

__all__ = ["TERMS", "VARIABLES", "WORKBOOK", "parse_workbook", "read_philly", "vintage_date"]

WORKBOOK = ("https://www.philadelphiafed.org/-/media/frbp/assets/surveys-and-data/real-time-data/data-files/xlsx/"
            "{variable}{vintages}v{data}d.xlsx")
SOURCE = "Federal Reserve Bank of Philadelphia, Real-Time Data Set for Macroeconomists"
TERMS = ("Federal Reserve Bank of Philadelphia, Real-Time Data Set for Macroeconomists: used under the Bank's terms of use "
         "(www.philadelphiafed.org); attribute the Federal Reserve Bank of Philadelphia. Croushore, D. and Stark, T. (2001), "
         "A real-time data set for macroeconomists, Journal of Econometrics 105(1), 111-130.")

# A workbook is opened only if it unzips to at most MAX_WORKBOOK_MB megabytes in at most MAX_WORKBOOK_PARTS parts, and
# its XML parts declare no DOCTYPE (an RTDSM workbook unzips to a few megabytes in a dozen parts).
MAX_WORKBOOK_MB = 256
MAX_WORKBOOK_PARTS = 1000

# variable: (label, units, seasonal adjustment, the data's frequency), as the RTDSM's documentation gives them
VARIABLES: dict[str, tuple[str, str, Adjustment, str]] = {
    "ROUTPUT": ("Real GNP/GDP", "billions of real dollars (base year of the vintage), seasonally adjusted annual rate", Adjustment.SA, "Q"),
    "NOUTPUT": ("Nominal GNP/GDP", "billions of dollars, seasonally adjusted annual rate", Adjustment.SA, "Q"),
    "P": ("Price index for GNP/GDP", "index (base year of the vintage = 100), seasonally adjusted", Adjustment.SA, "Q"),
    "RCON": ("Real personal consumption expenditures", "billions of real dollars (base year of the vintage), seasonally adjusted annual rate",
             Adjustment.SA, "Q"),
    "RINVBF": ("Real gross private domestic nonresidential investment",
               "billions of real dollars (base year of the vintage), seasonally adjusted annual rate", Adjustment.SA, "Q"),
    "RINVRESID": ("Real gross private domestic residential investment",
                  "billions of real dollars (base year of the vintage), seasonally adjusted annual rate", Adjustment.SA, "Q"),
    "RG": ("Real government consumption and gross investment",
           "billions of real dollars (base year of the vintage), seasonally adjusted annual rate", Adjustment.SA, "Q"),
    "RNX": ("Real net exports of goods and services", "billions of real dollars (base year of the vintage), seasonally adjusted annual rate",
            Adjustment.SA, "Q"),
    "EMPLOY": ("Nonfarm payroll employment", "thousands, seasonally adjusted", Adjustment.SA, "M"),
    "RUC": ("Civilian unemployment rate", "percent, seasonally adjusted", Adjustment.SA, "M"),
    "CPI": ("Consumer price index", "index (1982-84 = 100), seasonally adjusted", Adjustment.SA, "M"),
    "CORECPI": ("Consumer price index excluding food and energy", "index (1982-84 = 100), seasonally adjusted", Adjustment.SA, "M"),
    "IPT": ("Industrial production index, total", "index (base year of the vintage = 100), seasonally adjusted", Adjustment.SA, "M"),
    "LFC": ("Civilian labor force", "thousands, seasonally adjusted", Adjustment.SA, "M"),
    "HSTARTS": ("Housing starts", "thousands of units, seasonally adjusted annual rate", Adjustment.SA, "M"),
    "M1": ("M1 money stock", "billions of dollars, seasonally adjusted", Adjustment.SA, "M"),
    "M2": ("M2 money stock", "billions of dollars, seasonally adjusted", Adjustment.SA, "M"),
}


def _year(two: str) -> int:
    """A vintage's year from its name: four digits as given; two digits in the 1900s when later than this year's."""
    if len(two) == 4:
        return int(two)
    yy = int(two)
    return 1900 + yy if yy > date.today().year % 100 else 2000 + yy


def vintage_label(text: str, variable: str = "") -> pd.Period:
    """The vintage a column or label names, as a period: ``ROUTPUT65Q4`` or ``1965Q4`` -> 1965Q4; ``EMPLOY98M11``,
    ``1998M11`` or ``1998-11`` -> 1998-11. ``variable`` is the name the column starts with (dropped)."""
    raw = str(text).strip().upper()
    rest = raw[len(variable):] if variable and raw.startswith(variable.upper()) else raw
    found = re.fullmatch(r"(\d{2}|\d{4})\s*:?\s*([QM])\s*(\d{1,2})", rest) or re.fullmatch(r"(\d{4})-(M?)(\d{1,2})", rest)
    if not found:
        raise SpecificationError(f"{text!r} is not an RTDSM vintage: a quarter (1965Q4, ROUTPUT65Q4) or a month (1998M11, EMPLOY98M11)")
    year, kind, number = _year(found.group(1)), found.group(2) or "M", int(found.group(3))
    if kind == "Q":
        if not 1 <= number <= 4:
            raise SpecificationError(f"{text!r}: a quarter is 1 to 4")
        return pd.Period(year=year, quarter=number, freq="Q")
    if not 1 <= number <= 12:
        raise SpecificationError(f"{text!r}: a month is 1 to 12")
    return pd.Period(year=year, month=number, freq="M")


def vintage_date(label: Any, variable: str = "") -> pd.Timestamp:
    """The day an RTDSM vintage stands for: the 15th of a quarterly vintage's middle month (1965Q4: 15 November
    1965), the 15th of a monthly vintage's month (1998M11: 15 November 1998)."""
    period = label if isinstance(label, pd.Period) else vintage_label(label, variable)
    if period.freqstr.startswith("Q"):
        return pd.Timestamp(period.year, 3 * period.quarter - 1, 15)
    return pd.Timestamp(period.year, period.month, 15)


def _observation(value: Any) -> pd.Period:
    """An observation date of a workbook: 1947:Q1 (a quarter), 1947:01 (a month), or a date cell."""
    if isinstance(value, (datetime, date, pd.Timestamp)):
        return pd.Period(pd.Timestamp(value), freq="M")
    text = str(value).strip().upper()
    if m := re.fullmatch(r"(\d{4})\s*:?\s*Q([1-4])", text):
        return pd.Period(year=int(m.group(1)), quarter=int(m.group(2)), freq="Q")
    if m := re.fullmatch(r"(\d{4})\s*[:\-M]\s*(\d{1,2})", text):
        return pd.Period(year=int(m.group(1)), month=int(m.group(2)), freq="M")
    raise SpecificationError(f"{value!r} is not an RTDSM observation date (1947:Q1 or 1947:01)")


def _number(value: Any) -> float:
    """A cell's value: a number, or missing (#N/A, empty, text)."""
    if value is None or isinstance(value, bool):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    try:
        return float(str(value).replace(",", "").strip())
    except ValueError:
        return np.nan  # "#N/A" and the like


def _declares_a_doctype(data: bytes) -> bool:
    """Whether a part's text has a DOCTYPE or ENTITY declaration anywhere (in UTF-8, a single-byte code or UTF-16)."""
    text = data.replace(b"\0", b"").upper()
    return b"<!DOCTYPE" in text or b"<!ENTITY" in text


def _check_workbook(content: bytes, variable: str, what: str = "") -> None:
    """Refuse a workbook larger than the download limit, one that would unzip to more than ``MAX_WORKBOOK_MB``
    megabytes or into more than ``MAX_WORKBOOK_PARTS`` parts, and one whose XML declares a DOCTYPE. The sizes are
    those the zip file declares, which are the most ``zipfile`` (and so openpyxl) reads of each part.

    A VML part (a legacy drawing: the boxes of cell comments) is refused only for a DOCTYPE or ENTITY declaration.
    Excel writes VML that is not well-formed XML (``<br>`` left open), and openpyxl, reading values, never parses it."""
    import xml.etree.ElementTree as ET

    from . import safe_xml
    from .connectors import download_limit

    what = what or f"the RTDSM workbook of {variable}"  # another provider's workbook names itself (the ONS's)
    if len(content) > download_limit():
        raise SpecificationError(f"{what} is larger than the download limit of {download_limit() / 2**20:g} MB: not read")
    try:
        archive = zipfile.ZipFile(io.BytesIO(content))
    except zipfile.BadZipFile:
        raise SpecificationError(f"{what} is not an xlsx workbook") from None
    with archive:
        parts = archive.infolist()
        if len(parts) > MAX_WORKBOOK_PARTS:
            raise SpecificationError(f"{what} has {len(parts)} parts, more than the {MAX_WORKBOOK_PARTS} allowed: not read")
        unzipped = sum(p.file_size for p in parts)
        if unzipped > MAX_WORKBOOK_MB * 2**20:
            raise SpecificationError(f"{what} would unzip to {unzipped / 2**20:.0f} MB, more than the {MAX_WORKBOOK_MB} MB "
                                     "allowed: not read")
        for part in parts:
            vml = part.filename.lower().endswith(".vml")
            if vml or part.filename.lower().endswith((".xml", ".rels")):
                try:
                    if vml:
                        if _declares_a_doctype(archive.read(part)):
                            raise SpecificationError(f"{what} ({part.filename}) declares a DOCTYPE or entities: not read")
                        continue
                    with archive.open(part) as f:
                        safe_xml.check(f, f"{what} ({part.filename})")
                except (zipfile.BadZipFile, OSError, RuntimeError) as exc:
                    raise SpecificationError(f"{what} could not be unzipped ({part.filename}: {exc})") from None
                except ET.ParseError as exc:
                    raise SpecificationError(str(exc)) from None


def parse_workbook(content: bytes, variable: str) -> pd.DataFrame:
    """An RTDSM workbook's vintages: a row per observation period, a column per vintage (named by its period, 1965Q4
    or 1998-11, oldest first), missing values as NaN. The first sheet is read; its first row holds DATE and the
    vintages' names (``ROUTPUT65Q4``...); columns that do not name a vintage of ``variable`` are left out."""
    _check_workbook(content, variable)
    try:
        import openpyxl
    except ImportError as exc:
        raise ImportError("Reading the Philadelphia Fed's workbooks needs openpyxl: pip install 'pymetrix[excel]'") from exc

    book = openpyxl.load_workbook(io.BytesIO(content), read_only=True, data_only=True)
    try:
        rows = list(book.worksheets[0].iter_rows(values_only=True))
    finally:
        book.close()
    rows = [r for r in rows if r and any(c is not None and str(c).strip() for c in r)]
    if not rows:
        raise SpecificationError(f"the RTDSM workbook of {variable} is empty")
    header = rows[0]
    columns: dict[int, pd.Period] = {}
    for j, name in enumerate(header[1:], start=1):
        if name is None or not str(name).strip().upper().startswith(variable.upper()):
            continue
        try:
            columns[j] = vintage_label(name, variable)
        except SpecificationError:
            continue
    if not columns:
        raise SpecificationError(f"the RTDSM workbook names no vintage of {variable} (columns such as {variable}65Q4)")
    periods, values = [], []
    for row in rows[1:]:
        if row[0] is None or not str(row[0]).strip():
            continue
        periods.append(_observation(row[0]))
        values.append([_number(row[j]) if j < len(row) else np.nan for j in columns])
    freqs = {p.freqstr for p in periods}
    if len(freqs) != 1:
        raise SpecificationError(f"the RTDSM workbook of {variable} mixes frequencies ({', '.join(sorted(freqs))})")
    frame = pd.DataFrame(values, index=pd.PeriodIndex(periods), columns=pd.Index([str(p) for p in columns.values()], name="vintage"),
                         dtype=float)
    frame.index.name = "period"
    order = sorted(frame.columns, key=lambda c: vintage_date(c))
    return frame[order]


# ---------------------------------------------------------------------------------------------
# the address and the download


def address(source: str) -> tuple[str, dict[str, str]]:
    """``philly://ROUTPUT?vintages=monthly`` -> ("ROUTPUT", {"vintages": "monthly"}): one variable."""
    parts = urllib.parse.urlsplit(str(source))
    if parts.scheme.lower() != "philly":
        raise SpecificationError(f"{source!r} is not a philly:// address")
    variable = (parts.netloc + parts.path).strip("/").strip().upper()
    if not variable or "," in variable or not re.fullmatch(r"[A-Z][A-Z0-9_]*", variable):
        raise SpecificationError("give one RTDSM variable, e.g. philly://ROUTPUT (several: read them one at a time)")
    return variable, dict(urllib.parse.parse_qsl(parts.query))


def vintage_frequency(given: Any) -> str:
    """"Q" (quarterly vintages, the default) or "M" (monthly) from ``vintages=quarterly|monthly`` (or Q, M)."""
    text = str(given or "quarterly").strip().lower()
    if text in ("q", "quarterly", "quarter"):
        return "Q"
    if text in ("m", "monthly", "month"):
        return "M"
    raise SpecificationError(f"vintages= is quarterly or monthly (the RTDSM's vintages), not {given!r}")


def data_frequency(variable: str, given: Any = None) -> str:
    """The frequency of a variable's data: given (``data=quarterly|monthly``), else from ``VARIABLES`` (quarterly for
    one not listed)."""
    if given:
        return vintage_frequency(given)
    return VARIABLES.get(variable, ("", "", Adjustment.SA, "Q"))[3]


def workbook_url(variable: str, vintages: str = "Q", data: str = "Q") -> str:
    return WORKBOOK.format(variable=variable.lower(), vintages=vintages.lower(), data=data.lower())


def download(url: str) -> bytes:
    """The workbook (through the connectors' one fetch, which tests replace with recorded files)."""
    from . import connectors as transport

    return transport._get(url)


def _chosen(label: Any, frame: pd.DataFrame, variable: str) -> str:
    """The column of ``frame`` a vintage asks for: a label (2020Q1, 2020M4), or a date (YYYY-MM-DD: the vintage in force
    that day, the latest dated on or before it)."""
    text = str(label).strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        day = pd.Timestamp(text)
        dates = [c for c in frame.columns if vintage_date(c) <= day]
        if not dates:
            raise SpecificationError(f"no RTDSM vintage of {variable} is dated on or before {text} (the first: {frame.columns[0]}, "
                                     f"dated {vintage_date(frame.columns[0]).date()})")
        return dates[-1]
    wanted = str(vintage_label(text))
    if wanted not in frame.columns:
        raise SpecificationError(f"the RTDSM has no vintage {wanted} of {variable} in this workbook ({frame.columns[0]} to "
                                 f"{frame.columns[-1]})")
    return wanted


def read_philly(source: str, **kw: Any) -> Dataset:
    """``philly://VARIABLE``: the latest vintage; ``?vintage=2020Q1`` (or 2020M4, a monthly vintage, or a date: the
    vintage in force that day) one vintage; ``vintages=monthly`` reads the monthly vintages' workbook; ``start=`` and
    ``end=`` keep the periods between them."""
    from datetime import datetime as _dt

    from .connectors import _dataset, _ident, _now

    variable, query = address(source)
    asked = [v for v in (query.get("vintage"), kw.get("vintage")) if v not in (None, "", "latest")]
    if len({str(v).strip().upper() for v in asked}) > 1:
        raise SpecificationError(f"two different vintages asked for: {asked[0]} in the address and {asked[1]} as vintage=; give one of them")
    label = asked[0] if asked else None
    given = query.get("vintages")
    if given is None and label is not None and re.search(r"M\d{1,2}$", str(label).strip().upper()):
        given = "monthly"  # a monthly vintage's label: the monthly vintages' workbook
    by = vintage_frequency(given)
    url = workbook_url(variable, by, data_frequency(variable, query.get("data")))
    frame = parse_workbook(download(url), variable)
    column = _chosen(label, frame, variable) if label is not None else frame.columns[-1]
    released = vintage_date(column).date()
    series = frame[column].dropna()
    name = _ident(variable)
    info = VARIABLES.get(variable)
    note = f"vintage {column}, dated {released}" + ("" if label is not None else ", the latest")
    var = Variable(name, label=info[0] if info else variable, units=info[1] if info else "", adjustment=info[2] if info else Adjustment.NSA,
                   source=f"{SOURCE}: {variable} ({note})", source_key=variable,
                   vintage=Vintage(released, retrieved=_dt.now()), retrieved=_now(),
                   extra={"rtdsm_vintage": column, "workbook": url})
    request = {"policy": "as_of", "date": str(released), "rtdsm_vintage": column} if label is not None else None
    data = _dataset(pd.DataFrame({name: series}), {name: var}, f"Philadelphia Fed RTDSM: {variable} ({column})", vintage=request,
                    license=TERMS)
    start, end = query.get("start") or kw.get("start"), query.get("end") or kw.get("end")
    return data.select(span=(start or None, end or None)) if start or end else data


register_reader("philly", read_philly, Connector("Philadelphia Fed Real-Time Data Set for Macroeconomists",
                                                 "one variable, e.g. ROUTPUT (vintage=1998Q4 for one vintage)", "start", "end",
                                                 vintage=True))
