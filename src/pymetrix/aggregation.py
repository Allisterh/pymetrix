"""Aggregation operators: the matrices that turn a high-frequency series into its low-frequency values.

    C = conversion_matrix(years, quarters, "sum")       # C @ quarterly = annual (sum, average, first or last)
    C = aggregation_matrix(quarterly, [pd.Period("2019", "Y"), pd.Period("2020", "Y-JUN")])   # any periods, named rows

Temporal disaggregation (``pymetrix.disaggregation``), reconciliation (``pymetrix.reconciliation``) and plugins'
benchmarking and balancing build their constraints C y = Y from these. ``conversion_matrix`` is how a low-frequency
value is made of its high-frequency ones: a flow sums them, a rate or index averages them, a stock is the first or last
value. ``aggregation_matrix`` builds the rows for any mix of low-frequency periods (calendar and fiscal years,
quarters), overlapping or not. Both are re-exported from ``pymetrix.disaggregation``, where they were until December
2026, and ``conversion_matrix`` from ``pymetrix.extension``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from .errors import NotFoundError, SpecificationError
from ._maturity import maturity
from ._positional import positional

if TYPE_CHECKING:
    from .data import Dataset
    from .matrix import Matrix

__all__ = ["CONVERSIONS", "Conversion", "aggregation_matrix", "conversion_matrix"]

Conversion = Literal["sum", "average", "first", "last"]
CONVERSIONS = ("sum", "average", "first", "last")


def conversion_matrix(low: pd.PeriodIndex, high: pd.PeriodIndex, conversion: str) -> np.ndarray:
    """C with C @ y_high = y_low: each low-frequency period from its high-frequency periods (all must be present).

    ``low`` and ``high`` are the two PeriodIndexes (years and quarters, say); ``conversion`` is how a low-frequency
    value is made of its high-frequency ones: ``"sum"``, ``"average"``, ``"first"`` or ``"last"``. A low period not
    fully covered by ``high`` raises ``SpecificationError``. In ``pymetrix.extension`` (API 1.14), for a plugin's own
    benchmarking or balancing constraints."""
    owner = pd.PeriodIndex([p.asfreq(low.freq, how="end") for p in high])  # the low-frequency period each belongs to
    C = np.zeros((len(low), len(high)))
    for i, period in enumerate(low):
        cols = np.flatnonzero(owner == period)
        expected = len(pd.period_range(period.start_time, period.end_time, freq=high.freq))
        if len(cols) != expected:
            raise SpecificationError(f"{period} is not fully covered by the high-frequency periods ({len(cols)} of {expected})")
        if conversion == "sum":
            C[i, cols] = 1.0
        elif conversion == "average":
            C[i, cols] = 1.0 / len(cols)
        elif conversion == "first":
            C[i, cols[0]] = 1.0
        elif conversion == "last":
            C[i, cols[-1]] = 1.0
        else:
            raise SpecificationError("conversion must be 'sum', 'average', 'first' or 'last'")
    return C


def _period_label(p: pd.Period) -> str:
    """A period's name, with its frequency where the name alone would be ambiguous (a July-June year: '2020 Y-JUN')."""
    plain = {"Y-DEC", "YE-DEC", "A-DEC", "Q-DEC", "QE-DEC", "M", "ME", "D", "B"}
    return str(p) if p.freqstr in plain or p.freqstr.startswith("W") else f"{p} {p.freqstr}"


@maturity("beta")
@positional()
def aggregation_matrix(high: Any, periods: Sequence[Any], conversion: Conversion = "sum") -> Matrix:
    """The aggregation matrix of low-frequency ``periods`` of any frequencies over the high-frequency periods of
    ``high`` (a dataset or a PeriodIndex): one row per period, named by it ('2019', '2020 Y-JUN'), one column per
    high-frequency period. Calendar years, fiscal years and quarters can be mixed and can overlap:

        C = aggregation_matrix(quarterly, [pd.Period("2018", "Y"), pd.Period("2019", "Y-JUN"), pd.Period("2020", "Y-JUN")])
    """
    from .matrix import Matrix

    index = pd.PeriodIndex(high.frame.index if hasattr(high, "frame") else high)
    rows, labels = [], []
    for p in periods:
        p = p if isinstance(p, pd.Period) else pd.Period(p)
        rows.append(conversion_matrix(pd.PeriodIndex([p]), index, conversion)[0])
        labels.append(_period_label(p))
    if not rows:
        raise SpecificationError("give at least one low-frequency period")
    return Matrix(np.vstack(rows), tuple(labels), tuple(str(p) for p in index))


def _read_table(path: str) -> pd.DataFrame:
    from pathlib import Path

    import io

    from .models.source_files import read_source_bytes, read_source_file, source_file_exists

    suffix = Path(path).suffix.lower()
    if not source_file_exists(path):
        raise NotFoundError(f"no aggregation file {path!r}")
    # read as a project keeps it: opening one reads its copy (models.source_files)
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(io.BytesIO(read_source_bytes(path)), index_col=0)
    if suffix == ".parquet":
        return pd.read_parquet(io.BytesIO(read_source_bytes(path)))
    return pd.read_csv(io.StringIO(read_source_file(path)), index_col=0)


def _aggregation_rows(aggregation: Any, high: Dataset) -> tuple[np.ndarray, list[str] | None]:
    """The aggregation matrix over every period of ``high`` (columns in its order), and its rows' names (None: rows
    are matched to the low-frequency data by position).

    Accepted: a Matrix or DataFrame (rows = constraints, columns = high-frequency periods, matched by name), a dataset
    at the high frequency (each series one constraint's weights, the transpose), a path to a CSV, Excel or Parquet
    table laid out like the Matrix, or a NumPy array (by position: one row per low-frequency observation, one column
    per high-frequency period)."""
    from .data import Dataset
    from .matrix import Matrix, _numbered

    hi_labels = [str(p) for p in high.frame.index]
    if isinstance(aggregation, str):
        aggregation = _read_table(aggregation)
    if isinstance(aggregation, Dataset):
        if aggregation.kind != "time_series" or aggregation.frame.index.freq != high.frame.index.freq:
            raise SpecificationError("an aggregation dataset has the high frequency: one series per constraint, its weights by period")
        frame = aggregation.frame.select_dtypes("number").reindex(high.frame.index)
        return np.nan_to_num(frame.to_numpy(float).T), [str(c) for c in frame.columns]
    if isinstance(aggregation, pd.DataFrame):
        aggregation = Matrix.from_frame(aggregation)
    if isinstance(aggregation, Matrix):
        values, rows, cols = np.asarray(aggregation.values, float), list(aggregation.rows), list(aggregation.cols)
        if all(c in hi_labels for c in cols):
            C = np.zeros((values.shape[0], len(hi_labels)))
            position = {c: j for j, c in enumerate(hi_labels)}
            for k, c in enumerate(cols):
                C[:, position[c]] = values[:, k]
        elif tuple(cols) == _numbered(len(cols)) and len(cols) == len(hi_labels):
            C = values
        else:
            unknown = [c for c in cols if c not in hi_labels]
            raise SpecificationError(f"the aggregation matrix's columns are the high-frequency periods ({hi_labels[0]}...); "
                                     f"{unknown[0]!r} is not one of them")
        named = tuple(rows) != _numbered(len(rows))
        return np.nan_to_num(C), (rows if named else None)
    values = np.asarray(aggregation, float)
    if values.ndim != 2 or values.shape[1] != len(hi_labels):
        raise SpecificationError(f"an aggregation array has one column per high-frequency period ({len(hi_labels)}), not shape {values.shape}")
    return np.nan_to_num(values), None


_CONVERSION_OF = {"flow": "sum", "count": "sum", "stock": "last", "rate": "average", "index": "average", "ratio": "average"}


# public as pymetrix.extension.conversion_for (provisional: may change in a minor version)
def _conversion_for(conversion: str | None, low: Any, target: str) -> tuple[str, str | None]:
    """The conversion to use, and why when it was not given: the target's measure (as ``Dataset.to_freq``
    aggregates), or a sum when it has none."""
    if conversion is not None:
        return conversion, None
    variable = low.variables.get(target)
    measure = getattr(variable, "measure", None)
    if measure is None:
        return "sum", f"the default: {target} has no measure"
    name = getattr(measure, "value", str(measure))
    return _CONVERSION_OF[name], f"{target}'s measure is {name}"
