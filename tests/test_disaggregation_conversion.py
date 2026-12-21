"""The conversion a disaggregation assumes when none is given (``conversion=None``, the default since December 2026):
from the target's ``Variable.measure``, as ``Dataset.to_freq`` aggregates (flows and counts summed, stocks the last
value, rates, indices and ratios averaged); without a measure, a sum, as before, and the summary and provenance say
which and why. A conversion given is used as given, and code written for a fit names it."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, TemporalDisaggregation
from pymetrix.metadata import Variable


def _data(measure: str | None):
    rng = np.random.default_rng(11)
    q = pd.period_range("2000Q1", periods=60, freq="Q", name="time")
    x = 100 + np.cumsum(rng.normal(0.3, 1, 60))
    y = 2 * x + np.cumsum(rng.normal(0, 0.2, 60))
    years = pd.period_range("2000", periods=15, freq="Y", name="time")
    by_measure = {"flow": y.reshape(-1, 4).sum(axis=1), "count": y.reshape(-1, 4).sum(axis=1),
                  "stock": y.reshape(-1, 4)[:, -1], "rate": y.reshape(-1, 4).mean(axis=1),
                  "index": y.reshape(-1, 4).mean(axis=1), "ratio": y.reshape(-1, 4).mean(axis=1), None: y.reshape(-1, 4).sum(axis=1)}
    variables = {"y": Variable("y", measure=measure)} if measure else None
    low = Dataset.from_frame(pd.DataFrame({"y": by_measure[measure]}, index=years), variables=variables)
    return low, Dataset.from_frame(pd.DataFrame({"x": x}, index=q))


@pytest.mark.parametrize("measure, conversion", [("flow", "sum"), ("count", "sum"), ("stock", "last"), ("rate", "average"),
                                                 ("index", "average"), ("ratio", "average")])
def test_the_conversion_follows_the_measure(measure, conversion):
    low, high = _data(measure)
    fit = TemporalDisaggregation("y ~ x").fit(low, high)
    given = TemporalDisaggregation("y ~ x", conversion=conversion).fit(low, high)
    pd.testing.assert_series_equal(fit.series, given.series)
    assert fit.conversion == conversion and fit.check < 1e-8
    assert fit.provenance.resolved["conversion"] == f"{conversion} (y's measure is {measure})"
    assert f"conversion: {conversion} (y's measure is {measure})" in fit.summary().notes[0]


def test_without_a_measure_it_is_a_sum_and_says_so():
    low, high = _data(None)
    fit = TemporalDisaggregation("y ~ x").fit(low, high)
    assert fit.conversion == "sum"
    assert fit.provenance.resolved["conversion"] == "sum (the default: y has no measure)"
    pd.testing.assert_series_equal(fit.series, TemporalDisaggregation("y ~ x", conversion="sum").fit(low, high).series)


def test_a_conversion_given_overrides_the_measure_and_code_names_it():
    from pymetrix.commands.builtin import _code

    low, high = _data("stock")
    fit = TemporalDisaggregation("y ~ x", conversion="sum").fit(low, high)  # summed although a stock: as asked
    assert fit.conversion == "sum" and "conversion" not in (fit.provenance.resolved or {})
    assert "conversion='sum'" in _code(TemporalDisaggregation("y ~ x", conversion="sum"))
    assert "conversion" not in _code(TemporalDisaggregation("y ~ x"))  # the default: from the measure


def test_an_aggregation_matrix_needs_no_conversion():
    from pymetrix import aggregation_matrix

    low, high = _data("stock")
    C = aggregation_matrix(high, [pd.Period(str(y), "Y") for y in range(2000, 2015)])
    fit = TemporalDisaggregation("y ~ x").fit(low, high, aggregation=C)  # the matrix says how: no conversion is resolved
    assert "aggregation" in fit.info and fit.conversion is None
