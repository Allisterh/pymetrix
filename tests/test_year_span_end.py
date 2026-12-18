"""A year as the end of a span, on data more frequent than yearly, means that year's last period.

Before 0.1.0a30, ``span=("2001", "2002")`` on quarterly data gave 2001Q1 to 2002Q1 (five quarters), because the end
was read as the first quarter of 2002; it now gives 2001Q1 to 2002Q4, as heat maps' reference periods already did.
"""

import numpy as np
import pandas as pd
import pytest

from pymetrix import SARIMA, Dataset, Equation, Sample
from pymetrix._calendar import as_period, span_end
from pymetrix.data.conditions import condition_mask


@pytest.fixture(scope="module")
def data():
    return Dataset.example("sample_macro")


@pytest.mark.parametrize(("end", "freq", "expected"), [
    ("2002", "Q", "2002Q4"), ("2002", "M", "2002-12"), ("2002Q1", "M", "2002-03"), ("2002Q3", "Q", "2002Q3"),
    ("2002", "Y", "2002"), ("2002", "Y-JUN", "2002"), ("2002-03-15", "M", "2002-03"), ("1Q1", "Q", None),
])
def test_span_end(end, freq, expected):
    if expected is None:  # read as as_period reads it (pandas prints year 1 as 1Q1 or 0001Q1, by version)
        assert span_end(end, freq) == as_period(end, freq)
        return
    assert str(span_end(end, freq)) == expected


def test_select_with_sample_and_sample(data):
    chosen = data.select(span=("2001", "2002")).frame.index
    assert (str(chosen[0]), str(chosen[-1]), len(chosen)) == ("2001Q1", "2002Q4", 8)
    assert data.with_sample(start="2001", end="2002").sample.mask(data).sum() == 8
    assert Sample(("2001", "2002")).mask(data).sum() == 8
    assert Sample("2001:2002").mask(data).sum() == 8
    assert data.select(span=("2001Q2", "2002Q2")).frame.index.size == 5  # an end at the data's frequency is unchanged


def test_fit_and_within(data):
    fit = Equation("y ~ 1").fit(data, span=("2001", "2002"))
    assert fit.stats["nobs"] == 8 and fit.provenance.sample == ("2001Q1", "2002Q4")
    assigned = data.with_series(within=("2001", "2002"), z="1").frame["z"]
    assert assigned.notna().sum() == 8 and str(assigned.dropna().index[-1]) == "2002Q4"


def test_conditions_on_the_time_axis(data):
    frame = data.frame
    periods = frame.index

    def last(where):
        keep = condition_mask(frame, where)
        return str(periods[keep][0]), str(periods[keep][-1]), int(keep.sum())

    assert last("time <= '2001'") == ("2000Q1", "2001Q4", 8)
    assert last("'2001' >= time") == ("2000Q1", "2001Q4", 8)
    assert last("time > '2001' and time <= '2002'") == ("2002Q1", "2002Q4", 4)
    assert last("time >= '2001' and time < '2002'") == ("2001Q1", "2001Q4", 4)  # opening dates are first periods
    assert last("time <= '2001Q2'")[1] == "2001Q2"
    named = frame.rename(columns={"y": "gdp y"})
    keep = condition_mask(named, "`gdp y` > 0 and time <= '2001'")
    assert keep.sum() == 8


def test_forecast_span(data):
    fit = SARIMA("y", order=(1, 0, 0)).fit(data, span=(None, "2010"))
    forecast = fit.forecast(span=("2011", "2012"))
    index = forecast.frame.index
    assert (str(index[0]), str(index[-1])) == ("2011Q1", "2012Q4")
    assert np.isfinite(forecast.frame.iloc[:, 0].to_numpy(float)).all()


def test_period_objects_unchanged():
    assert span_end(pd.Period("2002Q2", "Q"), "Q") == pd.Period("2002Q2", "Q")
