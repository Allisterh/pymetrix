"""Bad arguments are refused, not read as something else: a number or a span as ``forecast``'s first argument (the
data), and a coverage outside (0, 1) in any band method, each a ``SpecificationError``."""

import numpy as np
import pytest

from pymetrix import (SARIMA, VAR, Dataset, ExponentialSmoothing, SpecificationError, STLForecast, Theta,
                      TransferFunction)
from pymetrix._api import check_coverage, complement


@pytest.fixture(scope="module")
def data():
    return Dataset.example("sample_macro").derive(ly="log(y)", gy="dlog(y)", gc="dlog(c)")


@pytest.fixture(scope="module")
def fits(data):
    return {"ARIMA": SARIMA("ly", order=(1, 1, 0)).fit(data), "Theta": Theta("ly").fit(data),
            "STL": STLForecast("ly").fit(data), "Exponential smoothing": ExponentialSmoothing("ly").fit(data),
            "Transfer-function": TransferFunction("gy", inputs=['step("2011Q1")'], order=(1, 0, 0)).fit(data)}


@pytest.mark.parametrize("what", ["ARIMA", "Theta", "STL", "Exponential smoothing", "Transfer-function"])
def test_forecast_refuses_a_number_or_periods_as_data(fits, data, what):
    fit = fits[what]
    with pytest.raises(SpecificationError, match=r"not a number; for 2 periods write forecast\(horizon=2\)"):
        fit.forecast(2)  # it gave the default 8 periods
    with pytest.raises(SpecificationError, match="not periods; write forecast"):
        fit.forecast("2025Q1:2025Q4")
    assert len(fit.forecast(horizon=2).frame) == 2
    assert len(fit.forecast(data, horizon=3).frame) == 3


@pytest.mark.parametrize("bad", [0, 1, 1.5, 95, -0.1, "wide"])
def test_coverage_is_checked_once(bad):
    with pytest.raises(SpecificationError, match="coverage is a probability between 0 and 1"):
        check_coverage(bad)
    with pytest.raises(SpecificationError):
        complement(bad)
    assert complement(0.95) == 0.05 and complement(None) is None


def test_band_methods_refuse_a_coverage_outside_zero_and_one(data, fits):
    var = VAR(["gy", "gc"], lags=1).fit(data)
    with pytest.raises(SpecificationError, match=r"got 95 \(for 95%, write 0.95\)"):
        var.irf(coverage=95)  # numpy's bare ValueError before
    with pytest.raises(SpecificationError):
        var.irf(coverage=1.0)
    with pytest.raises(SpecificationError):
        fits["ARIMA"].forecast(horizon=2, coverage=0)
    from pymetrix.mcmc import hpd

    with pytest.raises(SpecificationError):
        hpd(np.random.default_rng(0).normal(size=100), coverage=1.2)
    from pymetrix.stats.evaluation import christoffersen

    with pytest.raises(SpecificationError):
        christoffersen(np.zeros(20), coverage=90)
