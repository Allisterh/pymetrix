"""Sample boundaries and the information available on the forecast date, from an independent QA sweep of 0.1.0a24.

1. The bridge family (Bridge, QuantileBridge, targeted predictors in bridge mode, ComponentBridge's children) followed
   the quarterly active sample only: the indicators' own active sample was ignored, so months after its end entered
   the fit. Each frequency's sample now applies independently (the factor model and the mixed-frequency BVAR already
   masked theirs), with earlier months kept as lag history.
2. Forecast backtests refitted another specification: the fit's row condition (``where``), weight series and, for a
   VAR, requested start were dropped at each origin. They are now carried in a ``FitSpecification``; only the window
   moves, a rolling window overrides the start, each origin's effective sample is reported, and an origin whose data
   lack the filter or weight series is refused.
3. ETS, SARIMA, Theta, STL forecasting and transfer functions refused a dated blank but fitted across a deleted row.
   A missing period is now the same gap in either form; state-space models (unobserved components) treat an absent
   period as unobserved, like a blank one, and Markov-switching models refuse a gap in either form.
4. Weekly and daily data: a month with an observation held back (published later) was reported complete with a
   partial total. Completeness now needs every observation the month expects to be published.
5. The nowcast backtest's AR benchmark paired values across a gap as if adjacent; it now pairs dated lags.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from pymetrix import VAR, Dataset, Equation, backtest, nowcast_backtest
from pymetrix.errors import SpecificationError
from pymetrix.mfbvar import MixedFrequencyBVAR
from pymetrix.nowcast import Bridge, DynamicFactor
from pymetrix.nowcast_components import ComponentBridge
from pymetrix.nowcast_quantile import QuantileBridge
from pymetrix.nowcast_targeted import TargetedPredictors
from pymetrix.nowcast_weekly import weekly_to_monthly
from pymetrix.release_calendar import ReleaseCalendar

pytestmark = pytest.mark.filterwarnings("ignore:EM reached maximum number of iterations", "ignore::UserWarning",
                                        "ignore::RuntimeWarning")

MONTH_END = "2019-06"


# -- 1. the indicators' active sample in the bridge family ---------------------------------------------------------------


@pytest.fixture(scope="module")
def mixed():
    rng = np.random.default_rng(42)
    months = pd.period_range("2015-01", "2024-12", freq="M", name="time")
    quarters = pd.period_range("2015Q1", "2024Q4", freq="Q", name="time")
    x = rng.normal(size=len(months))
    z = 0.4 * x + rng.normal(size=len(months))
    xq, zq = x.reshape(-1, 3).mean(axis=1), z.reshape(-1, 3).mean(axis=1)
    g = 1.0 + 1.3 * xq + rng.normal(scale=0.25, size=len(quarters))
    h = 2.0 + 0.8 * zq + rng.normal(scale=0.25, size=len(quarters))
    low = Dataset.from_frame(pd.DataFrame({"g": g, "h": h, "g_level": 45.0, "h_level": 55.0}, index=quarters))
    high = Dataset.from_frame(pd.DataFrame({"x": x, "z": z}, index=months))
    return low, high


def _bridge_family(name):
    return {
        "bridge": Bridge("g ~ x + z"),
        "quantile bridge": QuantileBridge("g ~ x + z"),
        "targeted bridge": TargetedPredictors("g", candidates=("x", "z"), threshold=0, lags=0, model="bridge"),
        "component bridge": ComponentBridge({"g": Bridge("g ~ x"), "h": Bridge("h ~ z")}, {"g": "g_level", "h": "h_level"}),
        "dynamic factor": DynamicFactor(("x", "z"), quarterly=("g",), factor_order=1, max_iter=25),
        "mixed-frequency BVAR": MixedFrequencyBVAR(("x", "z"), quarterly=("g",), lags=1, draws=6, burn=3, seed=7),
    }[name]


def _params(name, fit):
    if name == "dynamic factor":
        return np.asarray(fit.result.params)
    if name == "mixed-frequency BVAR":
        return np.asarray(fit.draws_B)
    if name == "component bridge":
        return np.concatenate([np.asarray(p.params.values) for p in fit.fits.values()])
    if name == "quantile bridge":
        return fit.params.to_numpy()
    if name == "targeted bridge":
        return np.asarray(fit.model.params.values)
    return np.asarray(fit.params.values)


FAMILY = ["bridge", "quantile bridge", "targeted bridge", "component bridge", "dynamic factor", "mixed-frequency BVAR"]


@pytest.mark.parametrize("name", FAMILY)
def test_the_monthly_active_sample_alone_matches_trimming_the_indicators(name, mixed):
    low, high = mixed  # the quarterly data have no sample: only the indicators' sample cuts
    spec = _bridge_family(name)
    active = spec.fit(low, high.with_sample(end=MONTH_END))
    trimmed = spec.fit(low, high.select(span=(None, MONTH_END)))
    assert active.provenance.sample == trimmed.provenance.sample
    np.testing.assert_allclose(_params(name, active), _params(name, trimmed), atol=1e-9)


@pytest.mark.parametrize("name", FAMILY)
def test_months_after_the_indicator_sample_cannot_change_the_fit(name, mixed):
    low, high = mixed
    frame = high.frame.copy()
    frame.loc[pd.Period(MONTH_END, "M") + 1:, "x"] += 50
    changed = Dataset.from_frame(frame)
    a, b = [_bridge_family(name).fit(low, d.with_sample(end=MONTH_END)) for d in (high, changed)]
    np.testing.assert_allclose(_params(name, a), _params(name, b), atol=1e-10)


def test_both_samples_apply_independently_the_earlier_end_binding(mixed):
    low, high = mixed
    fit = Bridge("g ~ x + z").fit(low.with_sample(end="2021Q4"), high.with_sample(end=MONTH_END))
    assert fit.provenance.sample == ("2015Q1", "2019Q2")
    fit = Bridge("g ~ x + z").fit(low.with_sample(end="2018Q4"), high.with_sample(end=MONTH_END))
    assert fit.provenance.sample == ("2015Q1", "2018Q4")


def test_months_before_the_indicator_sample_remain_lag_history(mixed):
    low, high = mixed
    fit = Bridge("g ~ x + x[-1]").fit(low, high.with_sample(start="2017-01", end=MONTH_END))
    assert fit.provenance.sample == ("2017Q1", "2019Q2")  # 2017Q1's lag is 2016Q4, before the monthly sample
    # a sample starting inside a quarter: the first whole quarter is the first estimated
    fit = Bridge("g ~ x").fit(low, high.with_sample(start="2017-02", end=MONTH_END))
    assert fit.provenance.sample == ("2017Q2", "2019Q2")


def test_an_explicit_span_still_controls_the_quarters_within_the_indicator_sample(mixed):
    low, high = mixed
    fit = Bridge("g ~ x + z").fit(low, high, span=("2016Q1", "2018Q4"))
    assert fit.provenance.sample == ("2016Q1", "2018Q4")
    fit = Bridge("g ~ x + z").fit(low, high.with_sample(end=MONTH_END), span=("2016Q1", "2021Q4"))
    assert fit.provenance.sample == ("2016Q1", "2019Q2")


def test_an_excluded_month_inside_the_indicator_sample_drops_its_quarter(mixed):
    low, high = mixed
    flagged = Dataset.from_frame(high.frame.assign(use=(high.frame.index != pd.Period("2017-05", "M")).astype(float)))
    fit = Bridge("g ~ x").fit(low, flagged.with_sample(where="use == 1"))
    quarters = [str(q) for q in fit.equation.resid.index]
    assert "2017Q2" not in quarters and "2017Q1" in quarters and "2017Q3" in quarters


# -- 2. backtests refit the same specification ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def series():
    rng = np.random.default_rng(6)
    idx = pd.period_range("2000Q1", periods=96, freq="Q", name="time")
    x = rng.normal(size=len(idx))
    stable = np.arange(len(idx)) % 3 != 0
    y = np.where(stable, 1.5, 6.0) * x + rng.normal(size=len(idx)) + np.where(stable, 0.0, 10.0)
    y[:24] += 14 * x[:24]
    frame = pd.DataFrame({"x": x, "y": y, "stable": stable.astype(int), "w": np.where(stable, 40.0, 0.5)}, index=idx)
    return Dataset.from_frame(frame), idx


@pytest.mark.parametrize("settings", [{"where": "stable == 1"}, {"weights": "w"}, {"where": "stable == 1", "weights": "w"}],
                         ids=["where", "weights", "both"])
def test_equation_backtest_carries_the_row_condition_and_weights(series, settings):
    data, idx = series
    start, origin, target = map(str, idx[[24, 76, 77]])
    fitted = Equation("y ~ x").fit(data, span=(start, origin), **settings)
    direct = fitted.forecast(data, span=(target, target), dynamic=True).frame["forecast"].iloc[0]
    result = backtest(fitted, data, (origin, origin), horizon=1)
    assert result.errors["forecast"].iloc[0] == pytest.approx(direct)
    kind = {"weight_kind": "relative inverse variance"} if "weights" in settings else {}  # what the weights are
    assert result.provenance.spec["fit specification"] == {"start": start, **settings, **kind}


def test_equation_backtest_moves_only_the_end_at_each_origin(series):
    data, idx = series
    start = str(idx[24])
    fitted = Equation("y ~ x").fit(data, span=(start, str(idx[70])), where="stable == 1")
    result = backtest(fitted, data, (str(idx[72]), str(idx[74])), horizon=1)
    for k, origin in enumerate(idx[72:75]):
        direct = Equation("y ~ x").fit(data, span=(start, str(origin)), where="stable == 1")
        expected = direct.forecast(data, span=(str(origin + 1), str(origin + 1)), dynamic=True).frame["forecast"].iloc[0]
        assert result.errors["forecast"].iloc[k] == pytest.approx(expected)
        assert result.samples.loc[str(origin), "nobs"] == direct.provenance.nobs
        assert result.samples.loc[str(origin), "last"] == direct.provenance.sample[1]


def test_an_active_sample_with_a_condition_is_carried_too(series):
    data, idx = series
    origin, target = map(str, idx[[76, 77]])
    fitted = Equation("y ~ x").fit(data.with_sample(start=str(idx[24]), end=origin, where="stable == 1"))
    direct = Equation("y ~ x").fit(data, span=(str(idx[24]), origin), where="stable == 1")
    expected = direct.forecast(data, span=(target, target), dynamic=True).frame["forecast"].iloc[0]
    assert backtest(fitted, data, (origin, origin), horizon=1).errors["forecast"].iloc[0] == pytest.approx(expected)


def test_a_rolling_window_overrides_the_start_but_keeps_the_condition(series):
    data, idx = series
    origin, target = map(str, idx[[76, 77]])
    fitted = Equation("y ~ x").fit(data, span=(str(idx[24]), origin), weights="w")
    direct = Equation("y ~ x").fit(data, span=(str(idx[57]), origin), weights="w")
    expected = direct.forecast(data, span=(target, target), dynamic=True).frame["forecast"].iloc[0]
    result = backtest(fitted, data, (origin, origin), horizon=1, window=20)
    assert result.errors["forecast"].iloc[0] == pytest.approx(expected)
    assert result.samples.loc[origin, "first"] == str(idx[57])


def test_var_backtest_keeps_the_requested_start(series):
    data, idx = series
    start, origin, target = map(str, idx[[24, 76, 77]])
    fitted = VAR(["y", "x"], lags=2).fit(data, span=(start, origin))
    expected = fitted.forecast(data, (target, target)).frame["y"].iloc[0]
    result = backtest(fitted, data, (origin, origin), horizon=1)
    assert result.errors.query("variable == 'y'")["forecast"].iloc[0] == pytest.approx(expected)
    assert result.samples.loc[origin, "first"] == start


@pytest.mark.parametrize("missing", ["w", "stable"])
def test_an_origin_whose_vintage_lacks_the_filter_or_weights_is_refused(series, missing):
    data, idx = series
    origin = idx[76]
    settings = {"weights": "w"} if missing == "w" else {"where": "stable == 1"}
    fitted = Equation("y ~ x").fit(data, span=(str(idx[24]), str(origin)), **settings)
    vintage = Dataset.from_frame(data.frame.drop(columns=[missing]).loc[:str(origin)])
    with pytest.raises(SpecificationError, match=f"origin {origin}"):
        backtest(fitted, data, (str(origin), str(origin)), horizon=1, vintages={str(origin): vintage})


# -- 3. an omitted month is the same gap as a blank one ------------------------------------------------------------------


@pytest.fixture(scope="module")
def monthly():
    rng = np.random.default_rng(6)
    index = pd.period_range("2010-01", periods=96, freq="M", name="time")
    season = np.tile([0.0, 1.0, 2.0, 1.0, 0.0, -1.0, -2.0, -1.0, 0.5, 0.0, -0.5, 0.0], 8)
    return pd.DataFrame({"y": 80 + season + np.cumsum(rng.normal(scale=0.3, size=96))}, index=index)


def _univariate(name):
    from pymetrix.arima import SARIMA, STLForecast, Theta
    from pymetrix.ets import ExponentialSmoothing
    from pymetrix.interventions import TransferFunction

    return {"ETS": lambda: ExponentialSmoothing("y"), "SARIMA": lambda: SARIMA("y"), "Theta": lambda: Theta("y"),
            "STL": lambda: STLForecast("y"), "transfer function": lambda: TransferFunction("y", inputs=['step("2014-01")'])}[name]()


SPAN = ("2011-01", "2016-12")


@pytest.mark.parametrize("name", ["ETS", "SARIMA", "Theta", "STL", "transfer function"])
def test_omitted_and_blank_months_are_refused_alike(name, monthly):
    spec = _univariate(name)
    gap = pd.Period("2013-04", "M")
    blank = Dataset.from_frame(monthly.assign(y=monthly.y.where(monthly.index != gap)))
    omitted = Dataset.from_frame(monthly.drop(index=gap))
    messages = []
    for data in (blank, omitted):
        with pytest.raises(SpecificationError, match="missing values inside the sample") as info:
            spec.fit(data, span=SPAN)
        messages.append(str(info.value))
    assert messages[0] == messages[1] and "2013-04" in messages[0]


@pytest.mark.parametrize("name", ["ETS", "SARIMA", "Theta", "STL"])
def test_gaps_outside_the_sample_do_not_matter(name, monthly):
    spec = _univariate(name)
    outside = monthly.drop(index=[pd.Period("2010-06", "M"), pd.Period("2017-03", "M")])
    fit = spec.fit(Dataset.from_frame(outside).with_sample(SPAN))
    same = spec.fit(Dataset.from_frame(monthly).with_sample(SPAN))
    assert fit.provenance.sample == same.provenance.sample == SPAN
    assert fit.provenance.nobs == same.provenance.nobs == 72


def test_unobserved_components_treat_an_absent_month_as_unobserved(monthly):
    from pymetrix.statespace import UnobservedComponents

    gap = pd.Period("2013-04", "M")
    spec = UnobservedComponents("y", trend="local level", cycle=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        blank = spec.fit(Dataset.from_frame(monthly.assign(y=monthly.y.where(monthly.index != gap))), span=SPAN)
        omitted = spec.fit(Dataset.from_frame(monthly.drop(index=gap)), span=SPAN)
    assert len(omitted.index) == len(blank.index) == 72
    np.testing.assert_allclose(omitted.params.values if hasattr(omitted.params, "values") else omitted.params,
                               blank.params.values if hasattr(blank.params, "values") else blank.params)


@pytest.mark.parametrize("form", ["blank", "omitted"])
def test_markov_switching_refuses_a_gap_in_either_form(form, monthly):
    from pymetrix.markov import MarkovSwitching

    gap = pd.Period("2013-04", "M")
    frame = monthly.drop(index=gap) if form == "omitted" else monthly.assign(y=monthly.y.where(monthly.index != gap))
    with pytest.raises(SpecificationError, match="2013-04"):
        MarkovSwitching("y ~ 1", search=0).fit(Dataset.from_frame(frame.diff()), span=SPAN)


# -- 4. a held weekly or daily value leaves its month incomplete ---------------------------------------------------------


@pytest.mark.parametrize("frequency, days", [
    ("W-SAT", ["2025-01-04", "2025-01-11", "2025-01-18", "2025-01-25", "2025-02-01"]),
    ("D", list(pd.date_range("2025-01-01", "2025-02-03", freq="D").strftime("%Y-%m-%d"))),
])
def test_a_month_with_a_held_value_is_not_complete(frequency, days):
    idx = pd.PeriodIndex(days, freq=frequency, name="time")
    frame = pd.DataFrame({"x": np.arange(1.0, len(idx) + 1)}, index=idx)
    frame.loc[idx[1], "x"] = 1000.0
    data = Dataset.from_frame(frame)
    calendar = ReleaseCalendar.from_table(pd.DataFrame({"series": ["x"], "period": [str(idx[1])], "date": ["2025-02-10"]}))
    january = pd.Period("2025-01", freq="M")
    in_january = idx.to_timestamp(how="end").to_period("M") == january
    before = weekly_to_monthly(data, when="2025-02-05", how="sum", calendar=calendar)
    after = weekly_to_monthly(data, when="2025-02-10", how="sum", calendar=calendar)
    assert np.isnan(before.frame.loc[january, "x"])
    assert after.frame.loc[january, "x"] == pytest.approx(frame.loc[in_january, "x"].sum())
    # the partial total is given where it is asked for
    filled = weekly_to_monthly(data, when="2025-02-05", how="sum", calendar=calendar, partial="fill")
    assert filled.frame.loc[january, "x"] == pytest.approx(frame.loc[in_january, "x"].drop(index=idx[1]).sum())


def test_a_missing_week_leaves_its_month_incomplete():
    idx = pd.period_range("2025-01-04", "2025-02-22", freq="W-SAT", name="time")
    frame = pd.DataFrame({"x": np.arange(1.0, len(idx) + 1)}, index=idx)
    for data in (Dataset.from_frame(frame.drop(index=idx[2])), Dataset.from_frame(frame.assign(x=frame.x.where(frame.index != idx[2])))):
        out = weekly_to_monthly(data, how="sum")
        assert np.isnan(out.frame.loc["2025-01", "x"]) and out.frame.loc["2025-02", "x"] == pytest.approx(frame.loc["2025-02-01":, "x"].sum())


# -- 5. the AR benchmark pairs dated lags --------------------------------------------------------------------------------


@pytest.mark.parametrize("form", ["omitted", "dated blank"])
def test_ar_benchmark_pairs_only_adjacent_quarters(form, mixed):
    low, high = mixed
    gap = "2022Q3"
    frame = low.frame.copy()
    frame = frame.drop(index=gap) if form == "omitted" else frame.assign(g=frame.g.where(frame.index != pd.Period(gap, "Q")))
    altered = Dataset.from_frame(frame)

    def prediction(quarterly, monthly):
        return pd.Series([0.0], index=pd.PeriodIndex(["2023Q1"], freq="Q"))

    result = nowcast_backtest(prediction, altered, high, "g", ("2023Q1", "2023Q1"), days=(-1, -1), step=1, lags={"g": 30})
    known = altered.as_of(result.nowcasts["date"].iloc[0], lags={"g": 30}).frame["g"].dropna()
    lagged = known.reindex(known.index - 1).to_numpy()
    ok = np.isfinite(lagged)
    c, phi = np.linalg.lstsq(np.column_stack([np.ones(ok.sum()), lagged[ok]]), known.to_numpy()[ok], rcond=None)[0]
    assert result.nowcasts["benchmark"].iloc[0] == pytest.approx(c + phi * known.iloc[-1])


def test_ar_benchmark_unchanged_without_gaps(mixed):
    low, high = mixed

    def prediction(quarterly, monthly):
        return pd.Series([0.0], index=pd.PeriodIndex(["2023Q1"], freq="Q"))

    result = nowcast_backtest(prediction, low, high, "g", ("2023Q1", "2023Q1"), days=(-1, -1), step=1, lags={"g": 30})
    known = low.as_of(result.nowcasts["date"].iloc[0], lags={"g": 30}).frame["g"].dropna().to_numpy()
    c, phi = np.linalg.lstsq(np.column_stack([np.ones(len(known) - 1), known[:-1]]), known[1:], rcond=None)[0]
    assert result.nowcasts["benchmark"].iloc[0] == pytest.approx(c + phi * known[-1])


# -- 6. at risk and other period-on-period operations count calendar periods --------------------------------------


@pytest.fixture(scope="module")
def quarterly_gap():
    rng = np.random.default_rng(3)
    idx = pd.period_range("1990Q1", periods=120, freq="Q", name="time")
    frame = pd.DataFrame({"g": rng.normal(2, 1, 120), "f": rng.normal(size=120),
                          "level": 100 + np.cumsum(rng.normal(1, 1, 120))}, index=idx)
    gap = pd.Period("2000Q1", "Q")
    blank = frame.where(pd.Series(frame.index != gap, index=frame.index), axis=0)
    return frame, blank, frame.drop(index=gap), gap


def test_at_risk_future_average_is_missing_across_an_absent_quarter(quarterly_gap):
    from pymetrix import at_risk

    _, blank, omitted, gap = quarterly_gap
    a, b = [at_risk(Dataset.from_frame(f), "g", ["f"], horizons=(4,)) for f in (blank, omitted)]
    for q in (0.05, 0.5, 0.95):
        pd.testing.assert_index_equal(a.fits[(4, q)].resid.index, b.fits[(4, q)].resid.index)
        np.testing.assert_allclose(a.fits[(4, q)].params.values, b.fits[(4, q)].params.values)
    used = b.fits[(4, 0.5)].resid.index
    assert all(p not in used for p in pd.period_range(gap - 4, gap, freq="Q"))  # their four-quarter averages need it
    assert gap - 5 in used and gap + 1 in used


def test_fred_md_codes_difference_on_the_calendar(quarterly_gap):
    from pymetrix.tcodes import tcode_transform

    _, blank, omitted, gap = quarterly_gap
    for code in (2, 5, 7):
        a = tcode_transform(blank["level"], code)
        b = tcode_transform(omitted["level"], code)
        pd.testing.assert_series_equal(a.drop(index=gap), b)
        assert np.isnan(b.loc[gap + 1])


def test_vintage_transforms_difference_on_the_calendar(quarterly_gap):
    from pymetrix.vintages import VintageTable

    _, blank, omitted, gap = quarterly_gap
    a = VintageTable("level", pd.DataFrame({"2025-01-01": blank["level"]})).transform("400*dlog").values
    b = VintageTable("level", pd.DataFrame({"2025-01-01": omitted["level"]})).transform("400*dlog").values
    pd.testing.assert_frame_equal(a.drop(index=gap), b)
    assert np.isnan(b.loc[gap + 1].iloc[0])


def test_chart_changes_are_on_the_calendar(quarterly_gap):
    from pymetrix.figures import _transform

    _, blank, omitted, gap = quarterly_gap
    for how in ("change", "growth", "yoy"):
        pd.testing.assert_series_equal(_transform(blank["level"], how).drop(index=gap), _transform(omitted["level"], how))


def test_nonparametric_autoregression_uses_dated_lags(quarterly_gap):
    from pymetrix.nonparametric import nonparametric_autoregression

    _, blank, omitted, _ = quarterly_gap
    a, b = [nonparametric_autoregression(Dataset.from_frame(f), "g", bandwidth=0.5) for f in (blank, omitted)]
    pd.testing.assert_series_equal(a.fitted, b.fitted)


def test_midas_autoregressive_lags_are_dated(mixed):
    from pymetrix.midas import MIDAS

    low, high = mixed
    gap = pd.Period("2020Q2", "Q")
    blank = Dataset.from_frame(low.frame.assign(g=low.frame.g.where(low.frame.index != gap)))
    omitted = Dataset.from_frame(low.frame.drop(index=gap))
    a, b = [MIDAS("g ~ x", lags=3, weights="unrestricted", ar=1).fit(d, high) for d in (blank, omitted)]
    pd.testing.assert_index_equal(a.resid.index, b.resid.index)
    assert gap + 1 not in a.resid.index
    np.testing.assert_allclose(a.params.values, b.params.values)


def test_realignment_moves_by_calendar_periods():
    from pymetrix.nowcast import realign

    idx = pd.period_range("2024-01", "2024-08", freq="M", name="time")
    frame = pd.DataFrame({"a": np.arange(8.0), "b": [0.0, 1, 2, 3, 4, 5, 6, np.nan]}, index=idx)
    out = realign(Dataset.from_frame(frame.drop(index=idx[3]))).frame  # April absent; b one month behind
    assert np.isnan(out.loc[idx[4], "b"])  # May takes April's value, which there is none of
    assert out.loc[idx[5], "b"] == 4.0 and out.loc[idx[7], "b"] == 6.0
