"""A historical nowcast is of the quarter after the estimation sample, from the months known by its end.

A fit on quarterly data whose active sample (or span) ends in 2022Q4 used to nowcast the quarter after the target's
last figure in the data (2025Q1), from every month there is. Now it nowcasts 2023Q1, from the monthly data through
March 2023 only, with the same numbers as fitting and nowcasting on data trimmed to end there (the quarterly data at
2022Q4, the monthly at 2023-03); ``through`` still says which quarters; without a sample nothing changes. Each
nowcast estimator the active-sample work touched is covered: bridge (point and density), quantile bridge, component
bridge, targeted predictors (bridge and factor model), dynamic factor model (fit and update) and the mixed-frequency
BVAR.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from pymetrix import (Bridge, ComponentBridge, Dataset, DynamicFactor, MixedFrequencyBVAR, QuantileBridge,
                      TargetedPredictors)

NOTE = "2023Q1, after the estimation sample's end, 2022Q4"
Q1 = pd.Period("2023Q1", freq="Q")


@pytest.fixture(scope="module")
def data():
    q = Dataset.example("sample_macro").with_series(gc="400*dlog(c)", gi="400*dlog(i)", gg="400*dlog(g)", gy="400*dlog(y)")
    m = Dataset.example("sample_monthly").with_series(gr="1200*dlog(retail)", gip="1200*dlog(ip)", gemp="1200*dlog(emp)")
    return q, m, q.with_sample(end="2022Q4"), q.select(span=(None, "2022Q4")), m.select(span=(None, "2023-03"))


@pytest.fixture(autouse=True)
def quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _equal(a, b):
    assert list(a.index) == list(b.index)
    np.testing.assert_allclose(np.asarray(a, float), np.asarray(b, float), rtol=1e-10, atol=1e-12)


# -- bridge -----------------------------------------------------------------------------------------------------------


def test_bridge_nowcasts_the_quarter_after_the_sample(data):
    q, m, low, tq, tm = data
    fit = Bridge("gy ~ gr + pmi").fit(low, m)
    assert fit.sample_end == "2022Q4"
    now = fit.nowcast(low, m)
    assert list(now.index) == [Q1] and now.attrs["nowcast"] == NOTE
    _equal(now, Bridge("gy ~ gr + pmi").fit(tq, tm).nowcast(tq, tm))
    assert any("Estimated through 2022Q4" in n for n in fit.summary().notes)


def test_bridge_density_too(data):
    q, m, low, tq, tm = data
    got = Bridge("gy ~ gr + pmi").fit(low, m).nowcast_density(low, m)
    want = Bridge("gy ~ gr + pmi").fit(tq, tm).nowcast_density(tq, tm)
    _equal(got.forecast, want.forecast)
    _equal(got.se, want.se)
    assert got.provenance.method["density"]["nowcast"] == NOTE


def test_bridge_fit_on_an_explicit_span(data):
    q, m, _, tq, tm = data
    fit = Bridge("gy ~ gr + pmi").fit(q, m, span=(None, "2022Q4"))
    assert fit.sample_end == "2022Q4"
    _equal(fit.nowcast(q, m), Bridge("gy ~ gr + pmi").fit(tq, tm).nowcast(tq, tm))


def test_bridge_without_a_sample_is_unchanged(data):
    q, m, *_ = data
    fit = Bridge("gy ~ gr + pmi").fit(q, m)
    assert fit.sample_end is None
    now = fit.nowcast(q, m)
    last = q.frame["gy"].last_valid_index()
    assert now.index[0] == last + 1 and "nowcast" not in now.attrs
    # a sample that reaches the last figure: as without one
    reach = q.with_sample(start="2000Q1")
    _equal(Bridge("gy ~ gr + pmi").fit(reach, m).nowcast(reach, m), now)


def test_explicit_through_wins(data):
    q, m, low, tq, _ = data
    fit = Bridge("gy ~ gr + pmi").fit(low, m)
    now = fit.nowcast(low, m, through="2023Q2")
    assert [str(p) for p in now.index] == ["2023Q1", "2023Q2"]
    six = m.select(span=(None, "2023-06"))
    _equal(now, Bridge("gy ~ gr + pmi").fit(tq, six).nowcast(tq, six, through="2023Q2"))
    assert "2023Q1 to 2023Q2" in now.attrs["nowcast"]


def test_quantile_bridge(data):
    q, m, low, tq, tm = data
    got = QuantileBridge("gy ~ gr + pmi").fit(low, m).nowcast_quantiles(low, m)
    want = QuantileBridge("gy ~ gr + pmi").fit(tq, tm).nowcast_quantiles(tq, tm)
    assert list(got.predicted.index) == [Q1]
    np.testing.assert_allclose(got.predicted.to_numpy(), want.predicted.to_numpy())
    assert got.provenance.method["density"]["nowcast"] == NOTE


# -- component bridge -------------------------------------------------------------------------------------------------


def _components():
    return {"gc": Bridge("gc ~ gr + gemp"), "gi": Bridge("gi ~ gip + pmi"), "gg": Bridge("gg ~ gemp")}


def test_component_bridge(data):
    q, m, low, tq, tm = data
    levels = {"gc": "c", "gi": "i", "gg": "g"}
    got = ComponentBridge(_components(), levels, name="gy").fit(low, m)
    want = ComponentBridge(_components(), levels, name="gy").fit(tq, tm)
    _equal(got.nowcast(low, m), want.nowcast(tq, tm))
    assert list(got.nowcast(low, m).index) == [Q1]
    parts = got.nowcast_components(low, m)
    _equal(parts.aggregate, want.nowcast_components(tq, tm).aggregate)
    assert parts.provenance.spec["nowcast"] == NOTE


# -- targeted predictors ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("model", ["bridge", "factor"])
def test_targeted_predictors(data, model):
    q, m, low, tq, tm = data
    spec = TargetedPredictors("gy", candidates=("gr", "gemp", "pmi"), threshold=0.0, model=model)
    got = spec.fit(low, m).nowcast(low, m)
    want = spec.fit(tq, tm).nowcast(tq, tm)
    assert list(got.index) == [Q1]
    _equal(got, want)


# -- dynamic factor model and mixed-frequency BVAR ----------------------------------------------------------------------


def test_dynamic_factor_fit_and_update(data):
    q, m, low, tq, tm = data
    spec = DynamicFactor(monthly=["gr", "gemp"], quarterly=["gy"], max_iter=20)
    fit, trimmed = spec.fit(low, m), spec.fit(tq, tm)
    assert list(fit.nowcast("gy").index) == [Q1]
    _equal(fit.nowcast("gy"), trimmed.nowcast("gy"))
    assert fit.provenance.spec["nowcast"] == NOTE and any(NOTE in n for n in fit.summary().notes)
    _equal(fit.update(low, m).nowcast("gy"), trimmed.update(tq, tm).nowcast("gy"))
    plain = spec.fit(q, m)
    assert plain.nowcast("gy").index[0] == q.frame["gy"].last_valid_index() + 1 and "nowcast" not in plain.provenance.spec


def test_mixed_frequency_bvar(data):
    q, m, low, tq, tm = data
    spec = MixedFrequencyBVAR(monthly=("gr", "pmi"), quarterly=("gy",), lags=1, draws=20, burn=5, seed=3)
    got = spec.fit(low.with_sample(start="2010Q1", end="2022Q4"), m)
    want = spec.fit(tq.select(span=("2010Q1", None)), tm)
    _equal(got.nowcast(variable="gy"), want.nowcast(variable="gy"))
    assert list(got.nowcast(variable="gy").index) == [Q1]
    assert got.provenance.method["nowcast"] == NOTE
    through = spec.fit(low.with_sample(start="2010Q1", end="2022Q4"), m, through="2023Q2")
    assert [str(p) for p in through.nowcast(variable="gy").index] == ["2023Q1", "2023Q2"]
    plain = spec.fit(q.select(span=("2010Q1", None)), m)
    assert plain.nowcast(variable="gy").index[0] == q.frame["gy"].last_valid_index() + 1
