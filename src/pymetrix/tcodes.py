"""Transformation codes: the FRED-MD and FRED-QD way of making each series of a large panel stationary.

    panel = Dataset.read("fred-md.csv", time="sasdate")
    codes = read_tcodes("fred-md.csv")                  # the codes on the file's "Transform:" row
    ready = apply_tcodes(panel, codes)                  # or a dict: {"INDPRO": 5, "UNRATE": 2, "FEDFUNDS": 2}
    ready.variables["indpro"].extra["tcode"]            # 5: each series says how it was transformed

McCracken and Ng (2016) give each series a code:

    1  x                    the level
    2  x - x[-1]            the first difference
    3  (x - x[-1]) - (x[-1] - x[-2])   the second difference
    4  log(x)               the log
    5  log(x) - log(x[-1])  the first difference of the log (growth)
    6  the second difference of the log
    7  x/x[-1] - 1, differenced: the change in the growth rate

The transformed series keep their names and metadata (the publication lag among them, for ``as_of``); each records its
code in ``extra["tcode"]`` and the formula in ``derived_from`` stays as it was. A ``scale`` multiplies the result
(100 for percent changes, 1200 for annualised monthly growth). Codes 4 to 6 need positive values: a value at or below
zero gives a missing value, with a warning naming the series.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ._api import api
from .errors import SpecificationError
from ._maturity import maturity

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["TCODES", "TransformCodeError", "apply_tcodes", "read_tcodes", "tcode_transform"]

TCODES: dict[int, str] = {
    1: "level",
    2: "first difference",
    3: "second difference",
    4: "log",
    5: "first difference of the log",
    6: "second difference of the log",
    7: "first difference of the growth rate (x/x[-1] - 1)",
}


class TransformCodeError(SpecificationError):  # so a PyMetrixError and a ValueError, as before
    """A transformation code that is not 1 to 7, or one given for a series the data do not have."""


def _code(value: Any, name: str = "") -> int:
    try:
        code = int(float(value))
    except (TypeError, ValueError):
        code = -1
    if code not in TCODES or float(value) != code:
        raise TransformCodeError(f"{'the code of ' + name + ' ' if name else ''}{value!r} is not a transformation code (1 to 7: "
                                 + "; ".join(f"{k} {v}" for k, v in TCODES.items()) + ")")
    return code


def _log(x: pd.Series, name: str) -> pd.Series:
    bad = x.notna() & (x <= 0)
    if bad.any():
        warnings.warn(f"{name}: {int(bad.sum())} value(s) at or below zero have no log; they are missing after the transformation",
                      RuntimeWarning, stacklevel=4)
    return np.log(x.where(~bad))


@maturity("beta")
@api("pymetrix:tcode_transform")
def tcode_transform(values: pd.Series, code: int, scale: float = 1.0) -> pd.Series:
    """One series transformed by FRED-MD code ``code`` (1 to 7), times ``scale``."""
    code = _code(code, str(values.name or ""))
    from ._calendar import on_calendar

    return on_calendar(values.astype(float), lambda x: _tcode(x, code, scale, values.name))  # an absent period is a gap


def _tcode(x: pd.Series, code: int, scale: float, label: Any) -> pd.Series:
    name = str(label or "the series")
    if code == 1:
        out = x
    elif code == 2:
        out = x.diff()
    elif code == 3:
        out = x.diff().diff()
    elif code == 4:
        out = _log(x, name)
    elif code == 5:
        out = _log(x, name).diff()
    elif code == 6:
        out = _log(x, name).diff().diff()
    else:
        out = (x / x.shift(1) - 1.0).diff()
    return (out * float(scale)).rename(label)


@maturity("beta")
@api("pymetrix:apply_tcodes")
def apply_tcodes(data: Dataset, codes: Any, scale: Mapping[str, float] | float | None = None, drop: bool = False) -> Dataset:
    """Each series named in ``codes`` (a dict or Series from series to code, or a FRED-MD CSV file whose
    "Transform:" row holds them) transformed by its code; ``scale`` multiplies the results (one number, or by series).
    Series without a code are kept as they are, or left out with ``drop``. Names are matched exactly, then ignoring
    case (FRED-MD's INDPRO is indpro once read)."""
    if isinstance(codes, (str, Path)):
        codes = read_tcodes(codes)
    if isinstance(codes, pd.Series):
        codes = codes.to_dict()
    if not isinstance(codes, Mapping):
        raise SpecificationError(f"codes is a dict from series to code, a Series or a FRED-MD file, not {type(codes).__name__}")
    lower = {n.lower(): n for n in data.names}
    resolved: dict[str, int] = {}
    unknown = []
    for key, value in codes.items():
        name = key if key in data.names else lower.get(str(key).lower())
        if name is None:
            unknown.append(str(key))
            continue
        resolved[name] = _code(value, name)
    if unknown:
        raise TransformCodeError(f"codes are given for {', '.join(unknown[:8])}{'...' if len(unknown) > 8 else ''}, which the data do not have")
    factor = (lambda n: float(scale.get(n, 1.0))) if isinstance(scale, Mapping) else (lambda n: float(scale if scale is not None else 1.0))
    series = {name: tcode_transform(data.frame[name].rename(name), code, scale=factor(name)) for name, code in resolved.items()}
    out = data.with_series(**series) if series else data
    variables = dict(out.variables)
    for name, code in resolved.items():
        var = variables.get(name)
        if var is not None:
            old = data.variables.get(name)  # the same figures transformed: published when they were, from the same source
            kept = {k: getattr(old, k) for k in ("release_lag", "vintage", "source", "source_key", "retrieved", "external_ref")} if old else {}
            variables[name] = replace(var, extra={**dict(var.extra), "tcode": code, "transformation": TCODES[code],
                                                  **({"scale": factor(name)} if factor(name) != 1.0 else {})}, recipe=None, **kept)
    from .data import Dataset

    frame = out.frame if not drop else out.frame[[n for n in out.names if n in resolved]]
    keep = {n: v for n, v in variables.items() if n in frame.columns}
    meta = replace(out.meta, extra={**dict(out.meta.extra or {}), "tcodes": {n: resolved[n] for n in resolved}}) if out.meta is not None else None
    return Dataset(frame, out.axes, keep, None, meta)


@maturity("beta")
@api("pymetrix:read_tcodes")
def read_tcodes(path: Any) -> dict[str, int]:
    """The transformation codes of a FRED-MD or FRED-QD file: the row whose first cell is "Transform:", by column."""
    if isinstance(path, (str, Path)):  # read as a project keeps it: opening one reads its copy (models.source_files)
        import io

        from .models.source_files import read_source_file

        path = io.StringIO(read_source_file(path))
    table = pd.read_csv(path, dtype=str, nrows=3, header=0)
    first = table.columns[0]
    rows = table[table[first].astype(str).str.strip().str.lower().str.startswith("transform")]
    if rows.empty:
        raise TransformCodeError(f"{path} has no 'Transform:' row (FRED-MD puts the codes under the series names)")
    row = rows.iloc[0]
    return {str(c): _code(row[c], str(c)) for c in table.columns[1:] if pd.notna(row[c]) and str(row[c]).strip()}
