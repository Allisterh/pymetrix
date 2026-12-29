"""CSV and Excel. These formats carry no metadata, so the caller names the axes.

What a file says is checked before it becomes a dataset, the same way for Load data's preview and for the load:
a CSV header that names a column twice, or a row with more fields than the header (pandas would otherwise take the
first field as row labels and shift every column), is refused, naming the row; a column of codes written with leading
zeros (``001``, ``01``) is kept as text, so distinct codes are not merged as numbers; a row with no date is refused,
naming its row; and an Excel formula with no saved result (read as missing) is reported by sheet and cell.
"""

from __future__ import annotations

import csv
import math
import re
import warnings
from pathlib import Path
from typing import Any

import pandas as pd

from ..data import Dataset
from ..errors import DataError

_PADDED = re.compile(r"^\s*[+-]?0\d+\s*$")  # an integer written with leading zeros: a code, not a number
_EXCEL_FORMULAS = (".xlsx", ".xlsm")


class UncachedFormula(UserWarning):
    """An Excel formula cell with no saved result: pandas reads it as missing. Open and save the file in a spreadsheet
    program (which stores the results), or treat the cells as missing knowingly."""


def _flat(ds: Dataset) -> pd.DataFrame:
    df = ds.frame.reset_index()
    t = ds.time_axis
    if t is not None:
        df[t.name] = df[t.name].astype(str)
    return df


def _sourced(ds: Dataset, path: str) -> Dataset:
    """Each series names the file it came from and when it was read; a file has no release date, so no vintage."""
    from dataclasses import replace
    from datetime import datetime

    when = datetime.now().isoformat(timespec="seconds")
    name = Path(str(path)).name
    variables = {n: replace(v, source=v.source or f"file {name}", retrieved=v.retrieved or when) for n, v in ds.variables.items()}
    return Dataset(ds.frame, ds.axes, variables, ds.flags, ds.meta)


# CSV structure


def _csv_layout(kw: dict[str, Any]) -> dict[str, Any] | None:
    """How to read a CSV file's records as pandas will (delimiter, quoting, encoding, rows skipped, header row), or None
    when the options given are beyond a plain check (a regex delimiter, rows skipped by a list, explicit names)."""
    sep = kw.get("sep", kw.get("delimiter", ","))
    skip = kw.get("skiprows", 0) or 0
    header = kw.get("header", "infer")
    if (not isinstance(sep, str) or len(sep) != 1 or kw.get("names") is not None or kw.get("comment") is not None
            or not isinstance(skip, int) or header is None or (header != "infer" and not isinstance(header, int))
            or kw.get("engine") == "pyarrow"):
        return None
    encoding = kw.get("encoding") or "utf-8"
    if encoding.lower().replace("_", "-") in ("utf-8", "utf8"):
        encoding = "utf-8-sig"  # pandas drops a byte-order mark
    return {"sep": sep, "quotechar": kw.get("quotechar", '"') or '"', "escapechar": kw.get("escapechar"),
            "doublequote": kw.get("doublequote", True), "encoding": encoding, "skip": skip,
            "header": 0 if header == "infer" else header, "blank": kw.get("skip_blank_lines", True)}


def _records(path: str, layout: dict[str, Any]) -> Any:
    """The file's records, quote-aware, as (row number from 1, fields), after the rows skipped."""
    with open(path, newline="", encoding=layout["encoding"], errors="replace") as handle:
        reader = csv.reader(handle, delimiter=layout["sep"], quotechar=layout["quotechar"], escapechar=layout["escapechar"],
                            doublequote=layout["doublequote"])
        for number, fields in enumerate(reader, 1):
            if number > layout["skip"]:
                yield number, fields


def check_csv(path: str, *, nrows: int | None = None, **kw: Any) -> None:
    """Refuse a CSV file whose header names a column twice, or with a row of more fields than the header (the first
    ``nrows`` rows only, for a preview). Quoted fields may hold the delimiter and line breaks."""
    layout = _csv_layout(kw)
    if layout is None:
        return
    name = Path(path).name
    header: list[str] | None = None
    seen = 0
    for number, fields in _records(path, layout):
        if header is None:
            if not fields and layout["blank"]:
                continue
            if seen < layout["header"]:
                seen += 1
                continue
            header = fields
            if kw.get("names") is None:
                _check_header(name, number, header)
            continue
        if not fields and layout["blank"]:
            continue
        if len(fields) > len(header) and kw.get("index_col") in (None, False):
            extra = fields[len(header):]
            how = ("ends with an extra delimiter" if not any(f.strip() for f in extra)
                   else f"has {len(fields)} fields but the header (row {_header_row(layout)}) has {len(header)}")
            raise DataError(f"{name}: row {number} {how}; pandas would take the first field as row labels and shift every "
                            f"column. Correct the row (quote a value that holds {layout['sep']!r}), or add the missing "
                            f"header name")
        if nrows is not None:
            nrows -= 1
            if nrows <= 0:
                return


def _header_row(layout: dict[str, Any]) -> int:
    return layout["skip"] + layout["header"] + 1


def _check_header(name: str, number: int, header: list[str]) -> None:
    places: dict[str, list[int]] = {}
    for i, h in enumerate(header, 1):
        if h.strip():
            places.setdefault(h, []).append(i)
    twice = {h: p for h, p in places.items() if len(p) > 1}
    if twice:
        listed = "; ".join(f"{h!r} (columns {', '.join(map(str, p))})" for h, p in twice.items())
        raise DataError(f"{name}: the header (row {number}) names a column more than once: {listed}. Give each column its "
                        f"own name in the file, or read it with names=[...]; pandas would rename the copies "
                        f"({', '.join(f'{h}.1' for h in twice)}) and a series could be taken for another")


def _csv_row(path: str, kw: dict[str, Any], position: int) -> int | None:
    """The file row (from 1, the header counted) of the data row at ``position`` (from 0)."""
    layout = _csv_layout(kw)
    if layout is None:
        return None
    seen, header = 0, False
    for number, fields in _records(path, layout):
        if not fields and layout["blank"]:
            continue
        if not header:
            if seen < layout["header"]:
                seen += 1
                continue
            header = True
            continue
        if position == 0:
            return number
        position -= 1
    return None


def _excel_row(kw: dict[str, Any], position: int) -> int | None:
    header, skip = kw.get("header", 0), kw.get("skiprows", 0) or 0
    if not isinstance(header, int) or not isinstance(skip, int):
        return None
    return skip + header + 2 + position


# codes kept as text


def _excel_text(value: Any) -> Any:
    """An Excel cell's value as text, the way the sheet shows a whole number: 7.0 as "7"."""
    if isinstance(value, str):
        return value.strip()
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _keep_codes(df: pd.DataFrame, read_raw: Any, kw: dict[str, Any], notes: list[str]) -> pd.DataFrame:
    """``df`` with each column whose values are whole numbers written with leading zeros (``001``, ``01``) as text,
    as written: as numbers, 001 and 01 would both be 1. ``read_raw(columns)`` reads those columns as written."""
    given = kw.get("dtype")
    if given is not None and not isinstance(given, dict):
        return df
    if kw.get("index_col") is not None or kw.get("names") is not None or kw.get("converters"):
        return df
    def whole(values: pd.Series) -> bool:  # only whole numbers can have been written 001: measurements are not read again
        if pd.api.types.is_bool_dtype(values.dtype) or not pd.api.types.is_numeric_dtype(values.dtype):
            return False
        if pd.api.types.is_integer_dtype(values.dtype):
            return True
        present = values.dropna()
        return bool(len(present)) and bool((present == present.round()).all())

    numeric = [c for c in df.columns if c not in (given or {}) and whole(df[c])]
    if not numeric:
        return df
    try:
        raw = read_raw(numeric)
    except (OSError, ValueError, ImportError):
        return df
    out = None
    for c in numeric:
        if c not in raw.columns:
            continue
        values = raw[c]
        texts = values[values.map(lambda v: isinstance(v, str))]
        if not texts.map(lambda v: bool(_PADDED.match(v))).any():
            continue
        out = df.copy() if out is None else out
        column = values.map(_excel_text)
        out[c] = pd.Series(column.to_numpy(object), index=df.index, dtype=object)
        example = texts[texts.map(lambda v: bool(_PADDED.match(v)))].iloc[0].strip()
        notes.append(f"{c}: kept as text, as written ({example!r} would lose its leading zeros as a number)")
    return df if out is None else out


# Excel formulas


def _uncached_formulas(path: str, kw: dict[str, Any], nrows: int | None) -> list[str]:
    """The cells of the sheet read that hold a formula with no saved result, as "Sheet!C2 (=B2*2)"."""
    if not str(path).lower().endswith(_EXCEL_FORMULAS):
        return []
    sheet = kw.get("sheet_name", 0)
    if not isinstance(sheet, (int, str)):
        return []
    try:
        import openpyxl
    except ImportError:
        return []
    header, skip = kw.get("header", 0), kw.get("skiprows", 0) or 0
    last = (skip + header + 1 + nrows) if nrows is not None and isinstance(header, int) and isinstance(skip, int) else None
    found: list[str] = []
    formulas = openpyxl.load_workbook(path, read_only=True, data_only=False)
    values = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        f_sheet = formulas.worksheets[sheet] if isinstance(sheet, int) else formulas[sheet]
        v_sheet = values.worksheets[sheet] if isinstance(sheet, int) else values[sheet]
        from openpyxl.utils import get_column_letter

        rows = zip(f_sheet.iter_rows(min_row=1, min_col=1, max_row=last, values_only=True),
                   v_sheet.iter_rows(min_row=1, min_col=1, max_row=last, values_only=True))
        for r, (f_row, v_row) in enumerate(rows, 1):
            for c, formula in enumerate(f_row, 1):
                written = isinstance(formula, str) and formula.startswith("=")
                if not (written or type(formula).__name__ in ("ArrayFormula", "DataTableFormula")):
                    continue
                cached = v_row[c - 1] if c - 1 < len(v_row) else None
                if cached is None:
                    text = formula if written else getattr(formula, "text", "") or "an array formula"
                    found.append(f"{f_sheet.title}!{get_column_letter(c)}{r} ({text})")
    except (KeyError, IndexError):
        return []
    finally:
        formulas.close()
        values.close()
    return found


def _check_formulas(path: str, df: pd.DataFrame, kw: dict[str, Any], nrows: int | None, notes: list[str]) -> None:
    if not df.isna().to_numpy().any():  # a formula with no saved result is read as missing: none missing, none to find
        return
    cells = _uncached_formulas(path, kw, nrows)
    if not cells:
        return
    shown = ", ".join(cells[:5]) + (f" and {len(cells) - 5} more" if len(cells) > 5 else "")
    text = (f"{Path(path).name}: {len(cells)} formula cell{'s' if len(cells) > 1 else ''} with no saved result, read as "
            f"missing: {shown}. Open and save the file in a spreadsheet program to store the results")
    notes.append(text)
    warnings.warn(UncachedFormula(text), stacklevel=4)


# reading


def read_frame(path: str, *, nrows: int | None = None, **kw: Any) -> tuple[pd.DataFrame, list[str]]:
    """A CSV or Excel file as a DataFrame, checked and typed as Load data reads it (its preview, with ``nrows``, too),
    and notes on what was done: codes kept as text, formula cells with no saved result."""
    notes: list[str] = []
    path = str(path)
    if nrows is not None:
        kw = {**kw, "nrows": nrows}
    if Path(path).suffix.lower() in (".xlsx", ".xls", ".xlsm"):
        df = pd.read_excel(path, **kw)
        if isinstance(df, dict):
            return df, notes  # several sheets: as pandas gives them
        df = _keep_codes(df, lambda cols: pd.read_excel(path, **{**kw, "dtype": object})[cols], kw, notes)
        _check_formulas(path, df, kw, nrows, notes)
        return df, notes
    check_csv(path, **kw)
    df = pd.read_csv(path, **kw)
    df = _keep_codes(df, lambda cols: pd.read_csv(path, **{**kw, "usecols": cols, "dtype": object}), kw, notes)
    return df, notes


def _dataset(path: str, df: pd.DataFrame, notes: list[str], kw: dict[str, Any], *, time: str | None, entity: Any,
             freq: str | None, start: str | None, dayfirst: bool | None, date_format: str | None,
             fiscal_label: str | None = None) -> Dataset:
    from dataclasses import replace

    from ..data.dataset import TimeKeyError, date_order, is_fiscal_frequency

    name = Path(path).name
    if time is not None and time in df.columns and not date_format:
        try:
            rule, how = date_order(df[time], dayfirst, time)
        except DataError as exc:
            raise DataError(f"{name}: {exc}") from None
        if how:
            dayfirst = rule
            notes.append(how)
    try:
        ds = Dataset.from_frame(df, time=time, entity=entity, freq=freq, start=start, dayfirst=dayfirst, date_format=date_format,
                                fiscal_label=fiscal_label)
    except TimeKeyError as exc:
        excel = Path(path).suffix.lower() in (".xlsx", ".xls", ".xlsm")
        row = _excel_row(kw, exc.position) if excel else _csv_row(path, kw, exc.position)
        where = f"row {row} of {name}" if row is not None else f"data row {exc.position + 1} of {name}"
        raise DataError(exc.describe(where)) from None
    if fiscal_label == "start":
        notes.append(f"plain years in {time!r} read as the fiscal year starting in them (2023 is the {freq} year from "
                     f"{pd.Period('2024', freq=freq).start_time:%B 2023})")
    elif (time is not None and time in df.columns and freq and is_fiscal_frequency(freq)
          and df[time].astype(str).str.fullmatch(r"\s*\d{4}\s*").all()):  # pandas' rule, said so: data named by start year come out a year early
        notes.append(f"plain years in {time!r} read as the fiscal year ending in them (2023 is the {freq} year from "
                     f"{pd.Period('2023', freq=freq).start_time:%B %Y}); for years named by the year they start in "
                     "(the IMF's WEO names India's so; check the source's notes), give fiscal_label='start'")
    if notes:
        ds = Dataset(ds.frame, ds.axes, ds.variables, ds.flags,
                     replace(ds.meta, extra={**dict(ds.meta.extra or {}), "_notes": [*ds.meta.extra.get("_notes", []), *notes]}))
    return _sourced(ds, path)


def _parsing(kw: dict[str, Any], dayfirst: bool | None, date_format: str | None) -> dict[str, Any]:
    """The options for pandas: with ``parse_dates`` pandas parses the dates itself, so it is given the rule too."""
    if kw.get("parse_dates") in (None, False):
        return kw
    extra = {k: v for k, v in (("dayfirst", dayfirst), ("date_format", date_format)) if v is not None}
    return {**kw, **extra}


def read_csv(path: str, *, time: str | None = None, entity: Any = None, freq: str | None = None, start: str | None = None,
             dayfirst: bool | None = None, date_format: str | None = None, fiscal_label: str | None = None,
             **kw: Any) -> Dataset:
    """A CSV file: ``time`` names its column of dates, or ``start`` dates a file without one (rows in order, from that
    period at frequency ``freq``). Dates written ``03/04/2024`` that read both ways need ``dayfirst=True`` (day/month/
    year) or ``False``, or a ``date_format`` such as ``"%d/%m/%Y"``. Fiscal years written as plain years name the
    year they end in, or with ``fiscal_label="start"`` the year they start in (``Dataset.from_frame``). Other keywords
    go to ``pandas.read_csv``."""
    df, notes = read_frame(path, **_parsing(kw, dayfirst, date_format))
    return _dataset(str(path), df, notes, kw, time=time, entity=entity, freq=freq, start=start, dayfirst=dayfirst,
                    date_format=date_format, fiscal_label=fiscal_label)


def write_csv(ds: Dataset, path: str, **kw: Any) -> None:
    _flat(ds).to_csv(path, index=False, **kw)


def read_excel(path: str, *, time: str | None = None, entity: Any = None, freq: str | None = None, start: str | None = None,
               dayfirst: bool | None = None, date_format: str | None = None, fiscal_label: str | None = None,
               **kw: Any) -> Dataset:
    """An Excel sheet, with its time column or a ``start``, and ``dayfirst``, ``date_format`` or ``fiscal_label``, as
    for ``read_csv``.
    A formula cell with no saved result is read as missing, with a warning (``UncachedFormula``) naming its sheet and
    cell, also kept in the load's notes."""
    df, notes = read_frame(path, **_parsing(kw, None, date_format))
    return _dataset(str(path), df, notes, kw, time=time, entity=entity, freq=freq, start=start, dayfirst=dayfirst,
                    date_format=date_format, fiscal_label=fiscal_label)


def write_excel(ds: Dataset, path: str, **kw: Any) -> None:
    """The dataset as an Excel sheet; its strings (identifiers, labels) are written as text, never as formulas."""
    from .._excel import write_frame

    write_frame(_flat(ds), path, index=False, **kw)
