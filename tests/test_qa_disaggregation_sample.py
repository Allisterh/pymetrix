"""Temporal disaggregation and reconciliation use the active samples, as the other estimators since 0.1.0a24.

``TemporalDisaggregation.fit`` and ``reconcile`` read whole series, so a sample set with ``with_sample`` was ignored:
annual totals after the low-frequency sample's end, and indicators after the high-frequency sample's end, entered the
estimates. Each dataset is now read as if trimmed to its active sample (values outside it blank, the calendar kept),
an explicit span (low-frequency periods) replaces both, and the provenance records the rule. The Disaggregate dialog
gains Estimation start and end, and its write-back covers the fitted (sampled) periods only.
"""

import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, TemporalDisaggregation
from pymetrix.commands import Session, load_project, save_project
from pymetrix.commands.disaggregation import Disaggregate, Reconcile
from pymetrix.reconciliation import reconcile

METHODS = ["chow-lin", "chow-lin-minrss", "fernandez", "litterman", "litterman-minrss", "denton", "denton-additive", "cholette-dagum"]


@pytest.fixture(scope="module")
def economy():
    """Quarterly y = 10 + 2 ip + AR(1); annual sums 2000-2023; ip to 2024Q3 (as tests/test_disaggregation.py)."""
    rng = np.random.default_rng(3)
    q = pd.period_range("2000Q1", "2023Q4", freq="Q", name="time")
    n = len(q)
    ip = 100 + np.cumsum(rng.normal(0.5, 1, n + 3))
    u = np.zeros(n)
    for t in range(1, n):
        u[t] = 0.8 * u[t - 1] + rng.normal(0, 1)
    y = 10 + 2 * ip[:n] + u
    quarterly = Dataset.from_frame(pd.DataFrame({"ip": ip}, index=pd.period_range("2000Q1", periods=n + 3, freq="Q", name="time")))
    sums = pd.Series(y, index=q).groupby(q.year).sum()
    annual = Dataset.from_frame(pd.DataFrame({"gdp": sums.to_numpy()}, index=pd.period_range("2000", "2023", freq="Y", name="time")))
    return annual, quarterly


def _same(a, b):
    pd.testing.assert_series_equal(a.series, b.series)
    np.testing.assert_allclose(a.params, b.params)
    assert (np.isnan(a.rho) and np.isnan(b.rho)) or a.rho == pytest.approx(b.rho)
    assert list(a.low_index) == list(b.low_index)


@pytest.mark.parametrize("method", METHODS)
def test_low_frequency_sample_is_trimming(economy, method):
    annual, quarterly = economy
    spec = TemporalDisaggregation("gdp ~ ip", method=method)
    sampled = spec.fit(annual.with_sample(end="2015"), quarterly)
    _same(sampled, spec.fit(annual.select(span=(None, "2015")), quarterly))
    assert str(sampled.low_index[-1]) == "2015"
    assert str(spec.fit(annual, quarterly).low_index[-1]) == "2023"  # without a sample: every year


@pytest.mark.parametrize("method", METHODS)
def test_high_frequency_sample_is_trimming(economy, method):
    annual, quarterly = economy
    spec = TemporalDisaggregation("gdp ~ ip", method=method)
    sampled = spec.fit(annual, quarterly.with_sample(start="2004Q1", end="2019Q4"))
    trimmed = spec.fit(annual, quarterly.select(span=("2004Q1", "2019Q4")))
    _same(sampled, trimmed)
    assert [str(p) for p in (sampled.series.index[0], sampled.series.index[-1])] == ["2004Q1", "2019Q4"]


@pytest.mark.parametrize("method", ["chow-lin", "denton"])
def test_both_samples_together(economy, method):
    annual, quarterly = economy
    spec = TemporalDisaggregation("gdp ~ ip", method=method)
    sampled = spec.fit(annual.with_sample(start="2003"), quarterly.with_sample(end="2020Q4"))
    trimmed = spec.fit(annual.select(span=("2003", None)), quarterly.select(span=(None, "2020Q4")))
    _same(sampled, trimmed)
    prov = sampled.provenance
    assert prov.sample_source == "active sample of the dataset"
    assert prov.sample_definition == {"low": {"start": "2003"}, "high": {"end": "2020Q4"}}


def test_lags_before_the_sample_are_blank_as_in_trimmed_data(economy):
    annual, quarterly = economy
    spec = TemporalDisaggregation("gdp ~ ip + ip[-1]")
    _same(spec.fit(annual, quarterly.with_sample(start="2004Q1")), spec.fit(annual, quarterly.select(span=("2004Q1", None))))


@pytest.mark.parametrize("method", ["chow-lin", "fernandez", "denton"])
def test_explicit_span_replaces_the_samples(economy, method):
    annual, quarterly = economy
    spec = TemporalDisaggregation("gdp ~ ip", method=method)
    fit = spec.fit(annual.with_sample(end="2010"), quarterly.with_sample(end="2012Q4"), span=("2005", "2020"))
    trimmed = spec.fit(annual.select(span=("2005", "2020")), quarterly.select(span=("2005Q1", "2020Q4")))
    _same(fit, trimmed)
    assert fit.provenance.sample_source == "explicit" and fit.provenance.sample_definition == {"span": ["2005", "2020"]}


def test_provenance_records_the_sample(economy):
    annual, quarterly = economy
    fit = TemporalDisaggregation("gdp ~ ip").fit(annual.with_sample(end="2015"), quarterly)
    prov = fit.provenance
    assert prov.sample_source == "active sample of the dataset" and prov.sample_definition == {"end": "2015"}
    assert prov.nobs == 16 and prov.sample == ("2000Q1", "2024Q3")  # 16 years used; extrapolated with the indicator
    plain = TemporalDisaggregation("gdp ~ ip").fit(annual, quarterly).provenance
    assert plain.sample_source == "all observations" and plain.sample_definition is None


def test_aggregation_matrix_with_a_sample(economy):
    annual, quarterly = economy
    from pymetrix.disaggregation import aggregation_matrix

    C = aggregation_matrix(quarterly, [str(y) for y in range(2000, 2024)], conversion="sum")
    spec = TemporalDisaggregation("gdp ~ ip")
    sampled = spec.fit(annual.with_sample(end="2015"), quarterly, aggregation=C)
    assert str(sampled.low_index[-1]) == "2015"
    np.testing.assert_allclose(sampled.params, spec.fit(annual.with_sample(end="2015"), quarterly).params)


# -- the Disaggregate dialog --------------------------------------------------------------------------------------------


@pytest.fixture()
def session(economy):
    annual, quarterly = economy
    s = Session()
    s.objects.update(annual=annual.with_sample(end="2015"), data=quarterly.with_sample(end="2018Q4"))
    return s


def test_dialog_fits_the_sample_and_writes_back_only_its_periods(session, economy):
    annual, quarterly = economy
    before = session["data"]
    fit = session.run(Disaggregate("gdp ~ ip", low="annual", high="data"))
    direct = TemporalDisaggregation("gdp ~ ip").fit(annual.select(span=(None, "2015")), quarterly.select(span=(None, "2018Q4")))
    _same(fit, direct)
    gdp = session["data"]["gdp"]
    assert gdp.loc["2000Q1":"2018Q4"].notna().all() and gdp.loc["2019Q1":].isna().all()  # only the fitted periods
    np.testing.assert_allclose(gdp.loc["2000Q1":"2018Q4"].to_numpy(), direct.series.to_numpy())
    assert session["data"].meta.sample == before.meta.sample  # the data keep their sample


def test_dialog_estimation_dates(session, economy):
    annual, quarterly = economy
    step = Disaggregate("gdp ~ ip", low="annual", high="data", start="2005", end="2020", add_to_high=False)
    assert "span=('2005', '2020')" in step.to_code()
    assert "span" not in Disaggregate("gdp ~ ip", low="annual", high="data").to_code()
    fit = session.run(step)
    _same(fit, TemporalDisaggregation("gdp ~ ip").fit(annual, quarterly, span=("2005", "2020")))
    code = step.to_code()
    namespace = {"TemporalDisaggregation": TemporalDisaggregation, "annual": session["annual"], "data": session["data"]}
    exec(code, namespace)  # the script gives the same fit
    pd.testing.assert_series_equal(namespace["disaggregation"].series, fit.series)


def test_dialog_labels():
    from pymetrix.forms import form_spec

    labels = {s.name: s.label for s in form_spec(Disaggregate)}
    assert labels["start"] == "Estimation start" and labels["end"] == "Estimation end"


def test_old_project_step_replays_with_the_same_numbers(economy, tmp_path):
    annual, quarterly = economy
    session = Session()
    session.objects.update(annual=annual, data=quarterly)
    first = session.run(Disaggregate("gdp ~ ip", low="annual", high="data"))
    path = save_project(session, tmp_path / "td.pymx")
    with zipfile.ZipFile(path) as z:
        files = {n: z.read(n) for n in z.namelist()}
    steps = json.loads(files["commands.json"])
    for step in steps:  # as saved before the step had Estimation start and end
        step.get("fields", {}).pop("start", None)
        step.get("fields", {}).pop("end", None)
    files["commands.json"] = json.dumps(steps).encode()
    files["manifest.json"] = json.dumps({k: v for k, v in json.loads(files["manifest.json"]).items() if k != "cache"}).encode()
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    reopened = load_project(path, trust=False)
    pd.testing.assert_series_equal(reopened["disaggregation"].series, first.series)
    pd.testing.assert_series_equal(reopened["data"]["gdp"], session["data"]["gdp"])


# -- reconciliation -------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def components():
    rng = np.random.default_rng(7)
    q = pd.period_range("2010Q1", "2019Q4", freq="Q", name="time")
    a, b = 50 + rng.normal(0, 1, len(q)).cumsum(), 30 + rng.normal(0, 1, len(q)).cumsum()
    total = a + b + rng.normal(0, 0.5, len(q))
    data = Dataset.from_frame(pd.DataFrame({"a": a, "b": b, "total": total}, index=q))
    years = pd.period_range("2010", "2019", freq="Y", name="time")
    low = Dataset.from_frame(pd.DataFrame({"a": pd.Series(a * 1.01, index=q).groupby(q.year).sum().to_numpy()}, index=years))
    return data, low


def test_reconcile_uses_the_active_samples(components):
    data, low = components
    sampled = reconcile(data.with_sample(end="2016Q4"), ["a", "b"], "total", low.with_sample(end="2014"))
    trimmed = reconcile(data.select(span=(None, "2016Q4")), ["a", "b"], "total", low.select(span=(None, "2014")))
    pd.testing.assert_frame_equal(sampled.series, trimmed.series)
    assert str(sampled.series.index[-1]) == "2016Q4"
    assert sampled.provenance.sample_source == "active sample of the dataset"
    assert sampled.provenance.sample_definition == {"data": {"end": "2016Q4"}, "low": {"end": "2014"}}
    plain = reconcile(data, ["a", "b"], "total", low)
    assert str(plain.series.index[-1]) == "2019Q4" and plain.provenance.sample_source == "all observations"


def test_reconcile_dialog_replaces_only_the_sampled_periods(components):
    data, low = components
    session = Session()
    session.objects.update(data=data.with_sample(end="2016Q4"), low=low)
    session.run(Reconcile("a, b", "total", low="low"))
    out = session["data"]
    pd.testing.assert_series_equal(out["a"].loc["2017Q1":], data["a"].loc["2017Q1":])  # outside the sample: unchanged
    assert not np.allclose(out["a"].loc[:"2016Q4"], data["a"].loc[:"2016Q4"])
