"""A CSV's time column read into periods (``Dataset.read(..., time=, freq=)``): each way of writing dates and periods
gives the periods written, "A" (annual, as pandas before 3 wrote it) as "Y", as ``start=`` already read it, and the
values that are not periods are refused naming their row."""

from __future__ import annotations

import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix.errors import DataError


def _read(tmp_path, rows: str, **kw):
    path = tmp_path / "data.csv"
    path.write_text("date,x\n" + rows, encoding="utf-8")
    return Dataset.read(str(path), time="date", **kw)


@pytest.mark.parametrize("rows, freq, periods", [
    ("2001,1\n2002,2\n", "A", ["2001", "2002"]),  # whole-number years, "A" as pandas before 3 wrote annual
    ("2001,1\n2002,2\n", "a", ["2001", "2002"]),
    ("2001,1\n2002,2\n", "Y", ["2001", "2002"]),
    ("2001-12-31,1\n2002-12-31,2\n", "A", ["2001", "2002"]),
    ("2001Q1,1\n2001Q2,2\n", "Q", ["2001Q1", "2001Q2"]),
    ("2001-Q3,1\n2001-Q4,2\n", "Q", ["2001Q3", "2001Q4"]),
    ("2001-01-01,1\n2001-02-01,2\n", "M", ["2001-01", "2001-02"]),
    ("31/01/2001,1\n28/02/2001,2\n", "M", ["2001-01", "2001-02"]),  # day first: 28/02 cannot be month first
])
def test_time_columns_read_as_periods(tmp_path, rows, freq, periods):
    data = _read(tmp_path, rows, freq=freq)
    assert [str(p) for p in data.frame.index] == periods
    assert data.frame["x"].tolist() == [1, 2]


def test_annual_from_start_and_from_a_column_agree(tmp_path):
    by_column = _read(tmp_path, "2001,1\n2002,2\n", freq="A")
    frame = pd.DataFrame({"x": [1, 2]})
    by_start = Dataset.from_frame(frame, start="2001", freq="A")
    assert list(by_column.frame.index) == list(by_start.frame.index)


@pytest.mark.parametrize("rows, freq, words", [
    ("2001,1\n2002,2\n", None, "freq= is required"),
    ("2001Q1,1\n,2\n", "Q", "is empty in row 3"),
    ("2001Q1,1\n2001Q1,2\n", "Q", "must appear once"),
    ("2001:1,1\n2001:2,2\n", "Q", "'2001:1' in row 2"),
])
def test_time_columns_refused(tmp_path, rows, freq, words):
    with pytest.raises(DataError, match=words):
        _read(tmp_path, rows, freq=freq)
