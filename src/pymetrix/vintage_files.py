"""Vintages from your own archive: real-time data kept by a central bank, ministry or statistics office, read from a
CSV or Excel file.

    archive = read_vintage_file("gdp_vintages.csv")          # series, period, release date, value: one row each
    archive = read_vintage_file("rt.xlsx", sheet="GDP", layout="wide", name="gdp")   # a real-time triangle
    archive["gdp"]                                           # a VintageTable, as read_vintages gives from ALFRED
    archive.as_of("2024-05-15")                              # the data as they stood that day: a historical vintage
    archive.report()                                         # the columns used, the counts and the warnings
    nowcast_backtest(..., vintages=archive)                  # each day uses the vintage published by then
    backtest(fit, archive.latest(), ("2015Q1", "2019Q4"), vintages=archive.at_origins(("2015Q1", "2019Q4"), days=45))

Two layouts are read. **Long** (the one to prefer): a row per series, observation period, release date and value,
with a header row. The columns are found by their headers (series, id or code; period, date or observation; release,
vintage, released or as_of; value), or named with ``series=``, ``period=``, ``released=`` and ``value=``; a file
without a series column holds one series (named by ``name=``, else the file's name). A release may list every
period as it then stood or only the periods it published or revised: either way each period's value on a day is its
latest release on or before that day. **Wide** (a real-time triangle): a row per observation period (its first
column), a column per release date (the headers), one series per file or sheet (``sheet="all"``: each sheet a series,
named after it). **Philadelphia Fed RTDSM** (``layout="rtdsm"`` or ``"philadelphia"``, or told from the headings):
the Real-Time Data Set for Macroeconomists' triangles, the observation date first (1947:Q1, 1965:M01) and a column per
vintage named <MNEMONIC><YY><Q|M><n> (ROUTPUT65Q4, CPI98M11), one mnemonic per sheet, the series named by the
mnemonic in lower case; years 65-99 are 1965-1999 and 00-64 2000-2064; a quarterly vintage is dated the 15th of the
quarter's middle month and a monthly one the 15th of its month (``vintage_day=``, ``vintage_month=``), the middle of
the period, when the Philadelphia Fed describes its vintages as taken; the convention is kept in ``provenance``.

Periods are quarters (2024Q1, 2024-Q1, 2024:Q1, Q1 2024), months (2024-01, 2024M01), years (2024) or dates (2024-03-31: the
period that holds it; the frequency is then told from their spacing, or given with ``freq=``). Release dates are
dates (2024-04-30); a month or quarter written alone means its first day.

The file is checked before anything is made, and every problem is named with its row (the spreadsheet's row number,
the header being row 1): two different values for the same series, period and release (an error), a period or
release date that cannot be read (an error), a value that is not a number (an error), a release dated before its
period ends (a warning: a flash estimate, or a wrong date), and an empty value (a warning; the row is left out).
Errors raise ``VintageFileError`` listing them all; warnings are kept in ``archive.warnings``.

What was read is recorded: the file, its SHA-256, the sheet, the columns used, the frequency and the counts
(``archive.provenance``), and each dataset ``as_of`` makes records that it is a historical vintage from that file
(``meta.vintage``: ``{"policy": "as_of", "date": ..., "file": ..., "sha256": ...}``), which its overview and every
result made from it show.
"""

from __future__ import annotations

import hashlib
import io
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ._api import api
from .errors import NotFoundError, SpecificationError
from .output import Table
from .vintages import VintageError, VintageTable
from ._maturity import maturity

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["VintageArchive", "VintageFileError", "read_vintage_file"]

LAYOUTS = ("auto", "long", "wide", "rtdsm", "philadelphia")  # "philadelphia" is "rtdsm"
RTDSM_PIVOT = 65  # RTDSM vintages' two-digit years: 65-99 are 1965-1999 (its first vintage is 1965Q4), 00-64 are 2000-2064
_RTDSM = re.compile(r"(.+)(\d{2})([QqMm])(\d{1,2})")  # ROUTPUT65Q4, CPI98M11: mnemonic, year, Q or M, quarter or month
FREQS = ("Q", "M", "Y")
MOST = 12  # problems listed one by one; the rest counted

# headers recognised for each column, compared in lower case with _ and - read as spaces
HEADERS: dict[str, tuple[str, ...]] = {
    "series": ("series", "series id", "series code", "series name", "id", "code", "variable", "mnemonic", "ticker", "indicator"),
    "period": ("period", "observation", "observation date", "observation period", "obs date", "reference period",
               "ref period", "date", "time", "quarter", "month", "year"),
    "released": ("released", "release", "release date", "vintage", "vintage date", "as of", "asof", "as of date",
                 "realtime start", "publication date", "published", "publication"),
    "value": ("value", "values", "obs value", "observation value", "figure", "amount", "level", "data"),
}
_MISSING = {"", ".", "na", "n/a", "nan", "#n/a", "-", "--", "null", "none", "..", "n.a."}


class VintageFileError(VintageError):
    """A vintage file that cannot be read as asked: each problem named with its row."""


def _norm(header: Any) -> str:
    return re.sub(r"\s+", " ", str(header).strip().lower().replace("_", " ").replace("-", " "))


def _listed(problems: Sequence[str], most: int = MOST) -> str:
    shown = [f"- {p}" for p in problems[:most]]
    if len(problems) > most:
        shown.append(f"- and {len(problems) - most} more")
    return "\n".join(shown)


# -- reading the cells --------------------------------------------------------------------------------------------


def _blank(cell: Any) -> bool:
    if cell is None:
        return True
    if isinstance(cell, float) and np.isnan(cell):
        return True
    return isinstance(cell, str) and cell.strip().lower() in _MISSING


def _period_text(cell: Any) -> tuple[str, Any] | None:
    """A period cell as (kind, value): ("Q"|"M"|"Y", text pandas reads at that frequency) or ("D", a Timestamp); None
    if it cannot be read."""
    if isinstance(cell, (pd.Timestamp, datetime, np.datetime64)):
        return "D", pd.Timestamp(cell).normalize()
    if isinstance(cell, pd.Period):
        return cell.freqstr[0].replace("A", "Y"), str(cell)
    if isinstance(cell, (int, np.integer)) or (isinstance(cell, (float, np.floating)) and float(cell).is_integer()):
        cell = str(int(cell))
    text = str(cell).strip()
    m = re.fullmatch(r"(\d{4})\s*[-/ :]?\s*[Qq]([1-4])", text) or re.fullmatch(r"[Qq]([1-4])\s*[-/ :]?\s*(\d{4})", text)
    if m:
        year, q = (m.group(1), m.group(2)) if len(m.group(1)) == 4 else (m.group(2), m.group(1))
        return "Q", f"{year}Q{q}"
    m = re.fullmatch(r"(\d{4})\s*:?\s*[Mm](\d{1,2})", text) or re.fullmatch(r"(\d{4})[-/.](\d{1,2})", text)
    if m and 1 <= int(m.group(2)) <= 12:
        return "M", f"{m.group(1)}-{int(m.group(2)):02d}"
    if re.fullmatch(r"\d{4}", text):
        return "Y", text
    if re.fullmatch(r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}([ T].*)?", text):  # ISO dates only: 03/04/2024 is ambiguous
        try:
            return "D", pd.Timestamp(text.replace("/", "-").replace(".", "-")).normalize()
        except (ValueError, TypeError):
            return None
    return None


def _release_day(cell: Any) -> pd.Timestamp | None:
    if isinstance(cell, (pd.Timestamp, datetime, np.datetime64)):
        return pd.Timestamp(cell).normalize()
    if isinstance(cell, (int, np.integer, float, np.floating)):
        return None
    text = str(cell).strip()
    if re.fullmatch(r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}([ T].*)?", text):
        try:
            return pd.Timestamp(text.replace("/", "-").replace(".", "-")).normalize()
        except (ValueError, TypeError):
            return None
    found = _period_text(text)  # 2024-05, 2024Q2: the first day
    if found is not None and found[0] in ("Q", "M"):
        return pd.Period(found[1], freq=found[0]).start_time.normalize()
    return None


def _number(cell: Any) -> float | None:
    if isinstance(cell, bool):
        return None
    if isinstance(cell, (int, float, np.integer, np.floating)):
        return float(cell)
    text = str(cell).strip().replace("−", "-")
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", text):  # 1,234.5: thousands separated
        text = text.replace(",", "")
    try:
        return float(text)
    except ValueError:
        return None


def _gap_freq(days: Sequence[pd.Timestamp]) -> str | None:
    """The frequency the spacing of distinct dates suggests (as ALFRED's dates are read), None with fewer than two."""
    unique = pd.DatetimeIndex(sorted(set(days)))
    if len(unique) < 2:
        return None
    gap = float(np.median(np.diff(unique.values).astype("timedelta64[D]").astype(int)))
    return "Y" if gap > 300 else "Q" if gap > 80 else "M" if gap > 25 else None


def _ident(text: str) -> str:
    name = re.sub(r"\W+", "_", str(text).strip()).strip("_")
    return name if name and not name[0].isdigit() else f"s_{name}"


# -- the parse ----------------------------------------------------------------------------------------------------


@dataclass
class _Rows:
    """The observations read: one entry per row kept (series, period cell kind/value, release day, value, row)."""

    series: list[str] = field(default_factory=list)
    periods: list[tuple[str, Any]] = field(default_factory=list)
    released: list[pd.Timestamp] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    rows: list[str] = field(default_factory=list)  # "row 5" or "sheet GDP, row 5"


@dataclass(frozen=True)
class _Parsed:
    tables: dict[str, VintageTable]
    errors: list[str]
    warnings: list[str]
    columns: dict[str, str | None]
    layout: str
    freq: dict[str, str]
    counts: dict[str, int]
    names: dict[str, str]  # table name -> the series' ID in the file
    rtdsm: Mapping[str, Any] | None = None  # Philadelphia Fed headings: how their vintage dates were read, the mnemonics


def _frames(blob: bytes, path: str, sheet: Any, header: bool = True) -> list[tuple[str | None, pd.DataFrame]]:
    """The file's tables as text-or-native cells: [(sheet name or None, frame)]."""
    suffix = Path(path).suffix.lower()
    if suffix in (".xlsx", ".xlsm", ".xls"):
        which = None if isinstance(sheet, str) and sheet.strip().lower() == "all" else (sheet if sheet not in (None, "") else 0)
        if isinstance(which, str) and which.strip().isdigit():
            which = int(which)
        try:
            read = pd.read_excel(io.BytesIO(blob), sheet_name=which, dtype=object, header=0 if header else None)
        except ValueError as exc:  # a sheet that is not there
            raise VintageFileError(f"{Path(path).name}: {exc}") from None
        if isinstance(read, dict):
            return [(str(k), v) for k, v in read.items()]
        names = pd.ExcelFile(io.BytesIO(blob)).sheet_names
        return [(names[which] if isinstance(which, int) and which < len(names) else str(which), read)]
    if suffix in (".csv", ".txt", ".tsv"):
        if sheet not in (None, ""):
            raise VintageFileError(f"{Path(path).name} is a text file: sheet= is for Excel files")
        text = blob.decode("utf-8-sig")
        sep = "\t" if suffix == ".tsv" else None
        return [(None, pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False, sep=sep, engine="python"))]
    raise VintageFileError(f"{Path(path).name}: a vintage file is a CSV (.csv) or Excel (.xlsx, .xls) file")


def infer_columns(headers: Sequence[Any]) -> dict[str, str | None]:
    """The series, period, release and value columns among ``headers``, by their names (None where none matches)."""
    lower = {_norm(h): str(h) for h in headers}
    out: dict[str, str | None] = {}
    taken: set[str] = set()
    for role in ("released", "value", "series", "period"):  # release first: "vintage date" before "date"
        found = next((lower[c] for c in HEADERS[role] if c in lower and lower[c] not in taken), None)
        out[role] = found
        if found:
            taken.add(found)
    return {k: out[k] for k in ("series", "period", "released", "value")}


def _wide_headers(frame: pd.DataFrame) -> bool:
    """A real-time triangle: every header after the first is a release date."""
    rest = list(frame.columns[1:])
    return bool(rest) and all(_release_day(h) is not None for h in rest)


def _rtdsm_headers(frame: pd.DataFrame, vintage_day: int, vintage_month: int) -> tuple[str, dict[Any, pd.Timestamp]] | None:
    """A Philadelphia Fed real-time triangle (RTDSM): every heading after the first is <MNEMONIC><YY><Q|M><n> with one
    mnemonic (ROUTPUT65Q4, CPI98M11). The mnemonic and each column's vintage date: a quarterly vintage on
    ``vintage_day`` of the quarter's ``vintage_month``-th month, a monthly one on ``vintage_day`` of its month."""
    rest = list(frame.columns[1:])
    if not rest:
        return None
    mnemonics, days = set(), {}
    for h in rest:
        m = _RTDSM.fullmatch(str(h).strip())
        if m is None:
            return None
        mnemonic, yy, kind, n = m.group(1), int(m.group(2)), m.group(3).upper(), int(m.group(4))
        year = 1900 + yy if yy >= RTDSM_PIVOT else 2000 + yy
        if (kind == "Q" and not 1 <= n <= 4) or (kind == "M" and not 1 <= n <= 12):
            return None
        month = 3 * (n - 1) + vintage_month if kind == "Q" else n
        mnemonics.add(mnemonic)
        days[h] = pd.Timestamp(year=year, month=month, day=vintage_day)
    return (next(iter(mnemonics)), days) if len(mnemonics) == 1 else None


def _where(sheet: str | None, index: int) -> str:
    return (f"sheet {sheet}, " if sheet else "") + f"row {index + 2}"


def _parse(blob: bytes, path: str, series: str | None = None, period: str | None = None, released: str | None = None,
           value: str | None = None, sheet: Any = None, freq: str | None = None, layout: str = "auto",
           name: str | None = None, vintage_day: int = 15, vintage_month: int = 2) -> _Parsed:
    """Read and check a vintage file: the tables and every problem found (none made when there are errors)."""
    if layout not in LAYOUTS:
        raise SpecificationError(f"layout is {', '.join(LAYOUTS)}, not {layout!r}")
    layout = "rtdsm" if layout == "philadelphia" else layout
    if not 1 <= int(vintage_day) <= 28 or not 1 <= int(vintage_month) <= 3:
        raise SpecificationError("vintage_day is a day from 1 to 28, vintage_month a month of the quarter from 1 to 3")
    mnemonics: dict[str, str] = {}
    code = None
    if freq not in (None, ""):
        code = str(freq).strip().upper().replace("A", "Y")[:1]
        if code not in FREQS:
            raise SpecificationError(f"freq is Q (quarters), M (months) or Y (years), not {freq!r}")
    given = {"series": series, "period": period, "released": released, "value": value}
    frames = _frames(blob, path, sheet)
    errors: list[str] = []
    warnings: list[str] = []
    rows = _Rows()
    snapshots: set[str] = set()  # series read from triangles: each column the whole series as it then stood
    columns: dict[str, str | None] = {}
    chosen = layout
    for sheet_name, frame in frames:
        frame = frame.dropna(how="all")
        frame = frame.loc[:, [not str(c).startswith("Unnamed:") or frame[c].notna().any() for c in frame.columns]]
        found = infer_columns(frame.columns)
        mapping = {k: (given[k] or found[k]) for k in given}
        missing = [k for k, v in given.items() if v and v not in [str(c) for c in frame.columns]]
        if missing:
            errors += [f"{'sheet ' + sheet_name + ': ' if sheet_name else ''}no column {given[k]!r} ({k}=); the columns are "
                       f"{', '.join(map(str, frame.columns))}" for k in missing]
            continue
        long_ok = mapping["period"] and mapping["released"] and mapping["value"]
        rtdsm = _rtdsm_headers(frame, int(vintage_day), int(vintage_month))
        kind = layout if layout != "auto" else ("long" if long_ok else "wide" if _wide_headers(frame) else "rtdsm" if rtdsm else "long")
        chosen = kind if chosen in ("auto", kind) else "mixed"
        if kind == "long":
            if not long_ok:
                need = [f"{k} ({k}=)" for k in ("period", "released", "value") if not mapping[k]]
                errors.append(f"{'sheet ' + sheet_name + ': ' if sheet_name else ''}no {' or '.join(need)} column found among "
                              f"{', '.join(map(str, frame.columns))}: name it, e.g. read_vintage_file(path, period='date', "
                              "released='vintage', value='value'), or give a real-time triangle (layout='wide')")
                continue
            columns = mapping
            _long_rows(frame, mapping, sheet_name, name or Path(path).stem, rows, errors, warnings)
        elif kind == "rtdsm":
            where = f"sheet {sheet_name}: " if sheet_name else ""
            if rtdsm is None:
                errors.append(f"{where}a Philadelphia Fed real-time triangle has a heading such as ROUTPUT65Q4 or CPI98M11 (one "
                              f"mnemonic, a two-digit year, Q or M and its number) on each column after the first; it has "
                              f"{', '.join(map(str, frame.columns[1:6]))}")
                continue
            mnemonic, days = rtdsm
            columns = {"series": "the mnemonic in the headings", "period": str(frame.columns[0]),
                       "released": "the vintage in the headings", "value": "cells"}
            label = name if (name and len(frames) == 1) else mnemonic.lower()
            mnemonics[label] = mnemonic
            convention = (f"Philadelphia Fed RTDSM headings: a quarterly vintage dated day {int(vintage_day)} of month {int(vintage_month)} "
                          f"of its quarter (the middle of the quarter, by default), a monthly one day {int(vintage_day)} of its "
                          f"month; two-digit years {RTDSM_PIVOT}-99 are 19{RTDSM_PIVOT}-1999, 00-{RTDSM_PIVOT - 1} are "
                          f"2000-20{RTDSM_PIVOT - 1}")
            snapshots.add(label)
            _wide_rows(frame, sheet_name, label, rows, errors, warnings, days)
        else:
            if not _wide_headers(frame):
                bad = [str(h) for h in frame.columns[1:] if _release_day(h) is None]
                errors.append(f"{'sheet ' + sheet_name + ': ' if sheet_name else ''}a real-time triangle has a release date "
                              f"heading each column after the first; {', '.join(bad[:5])} {'is' if len(bad) == 1 else 'are'} not dates")
                continue
            columns = {"series": None, "period": str(frame.columns[0]), "released": "column headings", "value": "cells"}
            label = sheet_name if (sheet_name and len(frames) > 1) else (name or sheet_name or Path(path).stem)
            snapshots.add(label)
            _wide_rows(frame, sheet_name, label, rows, errors, warnings)
    from dataclasses import replace

    rtdsm_info = None
    if mnemonics:
        rtdsm_info = {"vintage dates": convention, "vintage_day": int(vintage_day), "vintage_month": int(vintage_month),
                      "two-digit year pivot": RTDSM_PIVOT, "mnemonics": mnemonics}
    return replace(_build(rows, errors, warnings, columns, chosen, code, snapshots), rtdsm=rtdsm_info)


def _long_rows(frame: pd.DataFrame, mapping: Mapping[str, str | None], sheet: str | None, default: str, rows: _Rows,
               errors: list[str], warnings: list[str]) -> None:
    for i, (_, r) in enumerate(frame.iterrows()):
        where = _where(sheet, i)
        sid = default if not mapping["series"] else r[mapping["series"]]
        if _blank(sid):
            errors.append(f"{where}: no series")
            continue
        sid = str(sid).strip()
        _one(sid, r[mapping["period"]], r[mapping["released"]], r[mapping["value"]], where, rows, errors, warnings)


def _wide_rows(frame: pd.DataFrame, sheet: str | None, label: str, rows: _Rows, errors: list[str], warnings: list[str],
               days: Mapping[Any, pd.Timestamp] | None = None) -> None:
    first = frame.columns[0]
    days = days if days is not None else {h: _release_day(h) for h in frame.columns[1:]}
    for i, (_, r) in enumerate(frame.iterrows()):
        where = _where(sheet, i)
        for h, day in days.items():
            cell = r[h]
            if _blank(cell):  # a triangle is empty before a period's first release: not a warning
                continue
            _one(label, r[first], day, cell, f"{where}, column {h}", rows, errors, warnings)


def _one(sid: str, period_cell: Any, release_cell: Any, value_cell: Any, where: str, rows: _Rows, errors: list[str],
         warnings: list[str]) -> None:
    ok = True
    if _blank(period_cell):
        errors.append(f"{where}: no period")
        ok = False
        found = None
    else:
        found = _period_text(period_cell)
        if found is None:
            errors.append(f"{where}: the period {str(period_cell).strip()!r} cannot be read (2024Q1, 2024-01, 2024 or 2024-03-31)")
            ok = False
    if isinstance(release_cell, pd.Timestamp):
        day = release_cell
    elif _blank(release_cell):
        errors.append(f"{where}: no release date")
        ok, day = False, None
    else:
        day = _release_day(release_cell)
        if day is None:
            errors.append(f"{where}: the release date {str(release_cell).strip()!r} cannot be read (a date such as 2024-04-30)")
            ok = False
    if _blank(value_cell):
        if ok:
            warnings.append(f"{where}: {sid} {_shown(found)} released {day.date()} has no value; left out")
        return
    number = _number(value_cell)
    if number is None:
        errors.append(f"{where}: the value {str(value_cell).strip()!r} is not a number")
        return
    if not ok:
        return
    rows.series.append(sid)
    rows.periods.append(found)
    rows.released.append(day)
    rows.values.append(number)
    rows.rows.append(where)


def _shown(found: tuple[str, Any] | None) -> str:
    if found is None:
        return "?"
    return str(found[1].date()) if found[0] == "D" else str(found[1])


def _build(rows: _Rows, errors: list[str], warnings: list[str], columns: dict[str, str | None], layout: str,
           code: str | None, snapshots: set[str] = frozenset()) -> _Parsed:
    """Periods at each series' frequency, duplicates and early releases checked, then a VintageTable per series."""
    freqs: dict[str, str] = {}
    period_of: list[pd.Period | None] = [None] * len(rows.series)
    by_series: dict[str, list[int]] = {}
    for i, s in enumerate(rows.series):
        by_series.setdefault(s, []).append(i)
    for s, idx in by_series.items():
        kinds = {rows.periods[i][0] for i in idx}
        target = code
        if target is None:
            text_kinds = kinds - {"D"}
            if len(text_kinds) > 1:
                errors.append(f"the periods of {s} are written at different frequencies ({', '.join(sorted(text_kinds))}): give freq=")
                continue
            if text_kinds:
                target = next(iter(text_kinds))
                if "D" in kinds:
                    errors.append(f"the periods of {s} mix dates and {target} periods: give freq=")
                    continue
            else:
                target = _gap_freq([rows.periods[i][1] for i in idx])
                if target is None:
                    errors.append(f"the frequency of {s} cannot be told from its dates: give freq= (Q, M or Y)")
                    continue
        freqs[s] = target
        for i in idx:
            kind, val = rows.periods[i]
            if kind == "D":
                period_of[i] = pd.Timestamp(val).to_period(target)
            elif kind != target:
                errors.append(f"{rows.rows[i]}: the period {val} is not a {_FREQ_WORD[target]} (freq={target})")
            else:
                period_of[i] = pd.Period(val, freq=target)
    seen: dict[tuple[str, pd.Period, pd.Timestamp], int] = {}
    keep: list[int] = []
    duplicates = 0
    for i, p in enumerate(period_of):
        if p is None:
            continue
        key = (rows.series[i], p, rows.released[i])
        if key in seen:
            j = seen[key]
            if rows.values[j] != rows.values[i]:
                both = (f"rows {rows.rows[j][4:]} and {rows.rows[i][4:]}" if rows.rows[j].startswith("row ") and rows.rows[i].startswith("row ")
                        else f"{rows.rows[j]} and {rows.rows[i]}")
                errors.append(f"{both}: {key[0]} {p} released {key[2].date()} has two values, "
                              f"{rows.values[j]:g} and {rows.values[i]:g}")
            else:
                duplicates += 1
            continue
        seen[key] = i
        keep.append(i)
        end = p.end_time.normalize()
        if rows.released[i] < end:
            warnings.append(f"{rows.rows[i]}: {key[0]} {p} released {key[2].date()}, before the period ends ({end.date()})")
    if duplicates:
        warnings.insert(0, f"{duplicates} repeated row{'s' if duplicates > 1 else ''} (the same series, period, release and value) "
                           "read once")
    counts = {"rows": len(rows.series), "observations": len(keep), "series": len({rows.series[i] for i in keep}),
              "releases": len({rows.released[i] for i in keep}), "warnings": len(warnings), "errors": len(errors)}
    if errors:
        return _Parsed({}, errors, warnings, columns, layout, freqs, counts, {})
    tables: dict[str, VintageTable] = {}
    names: dict[str, str] = {}
    for s in by_series:
        idx = [i for i in keep if rows.series[i] == s]
        if not idx:
            continue
        long = pd.DataFrame({"period": [period_of[i] for i in idx], "released": [rows.released[i] for i in idx],
                             "value": [rows.values[i] for i in idx]})
        wide = long.pivot(index="period", columns="released", values="value").sort_index().sort_index(axis=1)
        wide.index = pd.PeriodIndex(wide.index, freq=freqs[s])
        if s not in snapshots:  # a long file's release lists what it published or revised: the rest stands as before
            wide = wide.ffill(axis=1)  # (a triangle's column is the whole series then: a missing cell stays missing)
        ident = _ident(s)
        if ident in tables:
            errors.append(f"the series {names[ident]!r} and {s!r} would both be named {ident}: rename one in the file")
            continue
        names[ident] = s
        tables[ident] = VintageTable(ident, wide)
    counts["periods"] = sum(len(t.values) for t in tables.values())
    return _Parsed(tables if not errors else {}, errors, warnings, columns, layout, freqs, counts, names)


_FREQ_WORD = {"Q": "quarter", "M": "month", "Y": "year"}


# -- the archive --------------------------------------------------------------------------------------------------


def _day(when: Any) -> pd.Timestamp:
    try:
        return pd.Timestamp(str(when)).normalize()
    except ValueError:
        raise SpecificationError(f"the day is a date such as 2024-05-15, not {when!r}") from None


@dataclass(frozen=True, eq=False)
class VintageArchive(Mapping[str, VintageTable]):
    """Vintages read from a file: a ``VintageTable`` per series (``archive["gdp"]``; it is a mapping of series to
    tables, so wherever vintages are taken it can be given whole), with what was read (``provenance``: the file, its
    SHA-256, the sheet, the columns used, the frequency and the counts) and the warnings the file raised."""

    tables: Mapping[str, VintageTable]
    provenance: Mapping[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()

    def __getitem__(self, key: str) -> VintageTable:
        try:
            return self.tables[key]
        except KeyError:
            raise NotFoundError(f"no series {key!r} in the vintage file; it has {', '.join(self.tables)}") from None

    def __iter__(self) -> Iterator[str]:
        return iter(self.tables)

    def __len__(self) -> int:
        return len(self.tables)

    def __eq__(self, other: object) -> bool:  # an object, as results are: equal only to itself
        return self is other

    def __hash__(self) -> int:
        return id(self)

    @property
    def series(self) -> list[str]:
        return list(self.tables)

    @property
    def file(self) -> str:
        return str(self.provenance.get("file", ""))

    @property
    def release_dates(self) -> list[pd.Timestamp]:
        """Every release date in the file, oldest first."""
        return sorted({d for t in self.tables.values() for d in t.vintage_dates})

    def _chosen(self, series: Any) -> list[str]:
        names = self.series if series is None else ([series] if isinstance(series, str) else list(series))
        unknown = [n for n in names if n not in self.tables]
        if unknown:
            raise SpecificationError(f"no series {', '.join(map(repr, unknown))} in the vintage file; it has {', '.join(self.tables)}")
        freqs = {self.tables[n].periods.freqstr for n in names}
        if len(freqs) > 1:
            raise SpecificationError(f"the series are at different frequencies ({', '.join(sorted(freqs))}): choose them with series=")
        return names

    @api("pymetrix:vintage_archive.as_of")
    def as_of(self, when: Any, series: Any = None) -> Dataset:
        """The data as they stood on ``when``: each period's latest release on or before that day (missing where none
        was out yet). A historical vintage, recorded in ``meta.vintage`` with the file and the day; ``series``: some
        of the series only (all of one frequency)."""
        from dataclasses import replace

        from .data import Dataset
        from .metadata import Variable, Vintage

        day = _day(when)
        names = self._chosen(series)
        columns, variables, used = {}, {}, {}
        source = Path(self.file).name or "vintage file"
        for n in names:
            table = self.tables[n]
            on = table.vintage_on(day)
            used[n] = str(on.date()) if on is not None else None
            columns[n] = table.as_of(day)
            ids = dict(self.provenance.get("series ids", {}))
            variables[n] = Variable(n, source=f"{source} (vintage file)", source_key=str(ids.get(n, n)),
                                    vintage=Vintage(on.date()) if on is not None else None,
                                    extra={"vintage file": {"file": self.file, "sha256": self.provenance.get("sha256", "")}})
        frame = pd.DataFrame(columns)
        frame.index = pd.PeriodIndex(frame.index, freq=self.tables[names[0]].periods.freq)
        frame.index.name = "time"
        data = Dataset.from_frame(frame.sort_index(), variables=variables)
        request = {"policy": "as_of", "date": str(day.date()), "source": "vintage file", "file": self.file,
                   "sha256": self.provenance.get("sha256", ""), "vintages": used}
        meta = replace(data.meta, title=f"{Path(self.file).stem or 'vintages'} as of {day.date()}", vintage=request)
        return Dataset(data.frame, data.axes, data.variables, data.flags, meta)

    def latest(self, series: Any = None) -> Dataset:
        """The data as they stand in the file's latest release (``as_of`` its last release date)."""
        dates = self.release_dates
        if not dates:
            raise VintageError("the vintage file has no releases")
        return self.as_of(dates[-1], series=series)

    def at_origins(self, origins: tuple[Any, Any] | Sequence[Any], days: int = 0, series: Any = None) -> dict[pd.Period, Dataset]:
        """For ``backtest(..., vintages=)``: each origin period (a (first, last) range, or a list of periods) to the
        data as they stood ``days`` after that period's end."""
        names = self._chosen(series)
        freq = self.tables[names[0]].periods.freq
        if isinstance(origins, tuple) and len(origins) == 2:
            periods = list(pd.period_range(pd.Period(str(origins[0]), freq=freq), pd.Period(str(origins[1]), freq=freq), freq=freq))
        else:
            periods = [pd.Period(str(o), freq=freq) for o in origins]
        return {p: self.as_of(p.end_time.normalize() + pd.Timedelta(days=int(days)), series=names) for p in periods}

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        """Every observation kept, long: series, period, release date and value (each value as first published on
        that date or carried from an earlier release)."""
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        parts = []
        for n, t in self.tables.items():
            v = t.values.copy()
            v.index = v.index.astype(str)
            long = v.stack(future_stack=True).dropna().rename("value").reset_index()
            long.insert(0, "series", n)
            parts.append(long)
        frame = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["series", "period", "vintage", "value"])
        return frame.rename(columns={"vintage": "released"})

    def report(self) -> Table:
        """What was read: the file, the columns used, the counts, and each warning."""
        p = self.provenance
        rows = [["file", Path(str(p.get("file", ""))).name], ["SHA-256", p.get("sha256", "")]]  # the path: provenance["file"]
        if p.get("sheet") not in (None, ""):
            rows.append(["sheet", str(p["sheet"])])
        rows.append(["layout", {"rtdsm": "Philadelphia Fed real-time triangle (RTDSM)"}.get(str(p.get("layout", "")), str(p.get("layout", "")))])
        if p.get("vintage dates"):
            rows.append(["vintage dates", str(p["vintage dates"])])
        for role, col in dict(p.get("columns", {})).items():
            rows.append([f"{role} column", col or ("(one series: " + ", ".join(self.series) + ")" if role == "series" else "")])
        rows.append(["frequency", ", ".join(f"{k} {v}" for k, v in dict(p.get("freq", {})).items())])
        for k, v in dict(p.get("counts", {})).items():
            rows.append([k, str(v)])
        notes = list(self.warnings[:MOST]) + ([f"and {len(self.warnings) - MOST} more warnings"] if len(self.warnings) > MOST else [])
        return Table(["value"], [[str(v)] for _, v in rows], index=[k for k, _ in rows], title="Vintage file: what was read", notes=notes)

    def summary(self) -> Table:
        rows, index = [], []
        for n, t in self.tables.items():
            v = t.values
            first = t.first_release_dates()
            index.append(n)
            rows.append([str(v.index[0]) if len(v) else "", str(v.index[-1]) if len(v) else "", str(v.shape[1]),
                         str(t.vintage_dates[0].date()) if v.shape[1] else "", str(t.vintage_dates[-1].date()) if v.shape[1] else "",
                         str(int(first.notna().sum()))])
        notes = [f"From {Path(self.file).name} (SHA-256 {str(self.provenance.get('sha256', ''))[:12]}…)"]
        if self.warnings:
            notes.append(f"{len(self.warnings)} warning{'s' if len(self.warnings) > 1 else ''}: see the report")
        return Table(["first period", "last period", "releases", "first release", "last release", "periods published"], rows,
                     index=index, title="Vintage archive", notes=notes)

    def __repr__(self) -> str:
        return f"<VintageArchive {Path(self.file).name}: {', '.join(self.tables)}; {len(self.release_dates)} release dates>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


def _archive(parsed: _Parsed, path: str, sha: str, sheet: Any, imported: str) -> VintageArchive:
    if parsed.errors:
        raise VintageFileError(f"{Path(path).name}: {len(parsed.errors)} problem{'s' if len(parsed.errors) > 1 else ''}\n"
                               + _listed(parsed.errors))
    if not parsed.tables:
        raise VintageFileError(f"{Path(path).name}: no observations to read")
    source = f"{Path(path).name} (vintage file, SHA-256 {sha[:12]}…)"
    tables = {n: VintageTable(t.variable, t.values, source, imported) for n, t in parsed.tables.items()}
    provenance = {"file": str(path), "sha256": sha, "sheet": sheet, "layout": parsed.layout, "columns": dict(parsed.columns),
                  "freq": {n: parsed.freq.get(parsed.names[n], "") for n in tables}, "counts": dict(parsed.counts),
                  "series ids": {n: (parsed.rtdsm or {}).get("mnemonics", {}).get(n, i) for n, i in parsed.names.items()},
                  "imported": imported}
    if parsed.rtdsm:
        provenance["vintage dates"] = parsed.rtdsm["vintage dates"]
        provenance["rtdsm"] = {k: v for k, v in parsed.rtdsm.items() if k != "vintage dates"}
    return VintageArchive(tables, provenance, tuple(parsed.warnings))


def sha256(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def from_bytes(blob: bytes, path: str, **kw: Any) -> VintageArchive:
    """``read_vintage_file`` on the file's contents ``blob`` (a project's copy), ``path`` naming it."""
    parsed = _parse(blob, str(path), **kw)
    return _archive(parsed, str(path), sha256(blob), kw.get("sheet"), datetime.now().isoformat(timespec="seconds"))


def check(blob: bytes, path: str, **kw: Any) -> tuple[VintageArchive | None, list[str], list[str], dict[str, Any]]:
    """For a dialog: the archive (None when the file has errors), the errors, the warnings and the columns used."""
    try:
        parsed = _parse(blob, str(path), **kw)
    except (VintageError, SpecificationError) as exc:
        return None, [str(exc)], [], {}
    except Exception as exc:  # noqa: BLE001 - a file pandas cannot read: say so
        return None, [f"{Path(path).name} cannot be read: {exc}"], [], {}
    if parsed.errors or not parsed.tables:
        return None, parsed.errors or ["no observations to read"], parsed.warnings, parsed.columns
    archive = _archive(parsed, str(path), sha256(blob), kw.get("sheet"), datetime.now().isoformat(timespec="seconds"))
    return archive, [], parsed.warnings, parsed.columns


@maturity("beta")
@api("pymetrix:read_vintage_file")
def read_vintage_file(path: str, series: str | None = None, period: str | None = None, released: str | None = None,
                      value: str | None = None, *, sheet: Any = None, freq: str | None = None, layout: str = "auto",
                      name: str | None = None, vintage_day: int = 15, vintage_month: int = 2) -> VintageArchive:
    """Vintages from your own archive: a CSV or Excel file with a row per series, observation period, release date
    and value (``layout="long"``), or a real-time triangle (``layout="wide"``: a row per period, a column per release
    date). ``series``, ``period``, ``released`` and ``value`` name the columns (default: found by their headers);
    ``sheet``: the Excel sheet (default the first; ``"all"``: every sheet); ``freq``: Q, M or Y (default: told from
    the periods); ``name``: the series' name when the file has no series column.

    A Philadelphia Fed Real-Time Data Set for Macroeconomists (RTDSM) file is read too (``layout="rtdsm"``, also
    ``"philadelphia"``, or told from its headings): a triangle whose first column is the observation date (1947:Q1,
    1965:M01) and whose other columns are vintages named <MNEMONIC><YY><Q|M><n> (ROUTPUT65Q4, CPI98M11), one
    mnemonic per sheet, the series named by the mnemonic in lower case (routput). Two-digit years 65-99 are 1965-1999,
    00-64 are 2000-2064. The headings give no day, and the release date drives ``as_of``: following the Philadelphia
    Fed's description of its vintages as the data available in the middle of the quarter (or month), a quarterly
    vintage is dated ``vintage_day`` (15) of month ``vintage_month`` (2, the middle month) of its quarter and a
    monthly one ``vintage_day`` of its month; ``provenance["vintage dates"]`` records the convention. #N/A and blank
    cells are missing.

    Returns a ``VintageArchive``: a
    ``VintageTable`` per series, ``as_of(day)`` for the data as they stood that day. Every problem is named with its
    row; errors raise ``VintageFileError``, warnings are kept in ``warnings``."""
    from .models.source_files import refuse_outside_read

    file = Path(str(path))
    refuse_outside_read(file)  # opening a project that is not trusted: the file is not read
    if not file.is_file():
        raise VintageFileError(f"no file {str(path)!r}")
    return from_bytes(file.read_bytes(), str(path), series=series, period=period, released=released, value=value, sheet=sheet,
                      freq=freq, layout=layout, name=name, vintage_day=vintage_day, vintage_month=vintage_month)
