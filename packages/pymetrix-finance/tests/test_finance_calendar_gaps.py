"""The HAR on the trading-day calendar (calendar-gap QA sweep): a trading day omitted from the data gives the same
fit as that day present as a blank, both matching least squares on features built and lagged on the full business-day
grid with pandas; a normal weekend is not a gap; and a forecast whose last days include a gap is refused."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from pymetrix import Dataset, har
from pymetrix.errors import SpecificationError


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=1e-8)


def rv_frame(freq="B", n=100):
    rng = np.random.default_rng(42)
    x, e = rng.normal(size=(2, n))
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = .7 * y[t - 1] + .45 * x[t] + .6 * e[t]
    index = pd.period_range("2000-01-03", periods=n, freq=freq, name="time")
    return pd.DataFrame({"rv": np.exp(.5 * y)}, index=index)


def variants(frame, at):
    gap = frame.index[at]
    return frame, frame.drop(index=gap), frame.assign(rv=frame.rv.mask(frame.index == gap))


def reference(rv, span=5):
    """Daily and weekly features built and lagged on the business-day grid by pandas, then least squares."""
    d = pd.DataFrame({"y": rv, "d": rv.shift(1), "week": rv.shift(1).rolling(span).mean()}).dropna()
    return sm.OLS(d.y, sm.add_constant(d[["d", "week"]])).fit(), len(d)


def test_har_missing_business_day_matches_the_calendar_reference():
    full = rv_frame()
    complete, absent, blank = variants(full, 49)  # 2000-03-10, a Friday
    fits = []
    for f in (complete, absent, blank):
        wanted, n = reference(f.rv.reindex(full.index))
        got = har(Dataset.from_frame(f), series="rv", lags=(1, 5), log=False)
        close(np.r_[got.params, got.provenance.nobs], np.r_[wanted.params, n])
        fits.append(got)
    assert fits[0].provenance.nobs == 95 and fits[1].provenance.nobs == fits[2].provenance.nobs == 89
    close(fits[1].params, fits[2].params)
    close(fits[1].fit.params.se, fits[2].fit.params.se)


def test_a_weekend_is_not_a_gap():
    """Weekday data on a daily index (as realized_measures gives) fit as the same data on business days: lags, the
    averages and Newey-West's lags all count trading days, so Friday is Monday's yesterday."""
    b = rv_frame("B")
    d = b.set_axis(b.index.asfreq("D"))
    assert (d.index.dayofweek < 5).all() and (d.index[1:] - d.index[:-1] != 1 * d.index.freq).any()  # weekends absent
    fb = har(Dataset.from_frame(b), series="rv", lags=(1, 5))
    fd = har(Dataset.from_frame(d), series="rv", lags=(1, 5))
    wanted, n = reference(b.rv)
    close(np.r_[fd.params, fd.provenance.nobs], np.r_[wanted.params, n])
    close(fd.fit.params.se, fb.fit.params.se)
    close(fd.forecast(3), fb.forecast(3))
    last = d.index[-1]
    assert last.dayofweek == 4  # a Friday: the next trading days are Monday to Wednesday
    assert list(fd.forecast(3).index) == [last + 3, last + 4, last + 5]
    # a weekday missing from the daily index is a gap, as on the business-day index
    gap = d.index[49]
    fdg = har(Dataset.from_frame(d.drop(index=gap)), series="rv", lags=(1, 5))
    fbg = har(Dataset.from_frame(b.drop(index=b.index[49])), series="rv", lags=(1, 5))
    close(np.r_[fdg.params, fdg.provenance.nobs], np.r_[fbg.params, fbg.provenance.nobs])


def test_daily_index_with_weekends_counts_every_day():
    d = rv_frame("D", n=120)
    wanted, n = reference(d.rv)
    got = har(Dataset.from_frame(d), series="rv", lags=(1, 5))
    close(np.r_[got.params, got.provenance.nobs], np.r_[wanted.params, n])


def test_har_forecast_checks_the_calendar_history_even_after_fit():
    full = rv_frame()
    result = har(Dataset.from_frame(full), series="rv", lags=(1, 5), log=False)
    next_day = full.index[-1] + 1
    expected = result.params.to_numpy() @ [1, full.rv.iloc[-1], full.rv.iloc[-5:].mean()]  # by hand
    close(result.forecast(1).loc[next_day], expected)
    missing = full.index[-2]
    for rv in (full.rv.drop(index=missing), full.rv.mask(full.index == missing)):
        with pytest.raises(SpecificationError, match=rf"last 5 trading days .*{missing} is missing \(a gap in the calendar\)"):
            replace(result, rv=rv).forecast(1)
    # a gap further back than the five days the forecast needs does not matter
    early = full.index[-6]
    for rv in (full.rv.drop(index=early), full.rv.mask(full.index == early)):
        close(replace(result, rv=rv).forecast(1).loc[next_day], expected)


def test_har_fitted_with_a_gap_in_its_last_days_refuses_to_forecast():
    full = rv_frame()
    for f in variants(full, 97)[1:]:
        fit = har(Dataset.from_frame(f), series="rv", lags=(1, 5))
        with pytest.raises(SpecificationError, match="gap in the calendar"):
            fit.forecast(1)
        assert len(fit.plot().panels) == 1  # the fit is still drawn, without a forecast
        from pymetrix.views import sections

        assert "Forecast" not in [t for t, _ in sections(fit)] and "Summary" in [t for t, _ in sections(fit)]


# exchange holidays: listed non-trading days are not gaps ----------------------------------------------------------

HOLIDAYS = ["2000-02-21", "2000-04-21", "2000-05-29"]  # a Monday, a Friday and a Monday


def holiday_frame(n=100):
    """rv on the trading days of a pandas CustomBusinessDay with the holidays (the grid built by pandas, not the plugin),
    and those days."""
    from pandas.tseries.offsets import CustomBusinessDay

    days = pd.date_range("2000-01-03", periods=n, freq=CustomBusinessDay(holidays=HOLIDAYS))
    rng = np.random.default_rng(7)
    x, e = rng.normal(size=(2, n))
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = .7 * y[t - 1] + .45 * x[t] + .6 * e[t]
    return pd.DataFrame({"rv": np.exp(.5 * y)}, index=pd.PeriodIndex(days, freq="B", name="time")), days


def hac_reference(rv, lags):
    """Least squares on features built and lagged on the holiday-adjusted grid ``rv`` is on (blanks for gaps), with
    statsmodels' Newey-West, whose lags count rows of that grid."""
    d = pd.DataFrame({"y": rv, "d": rv.shift(1), "week": rv.shift(1).rolling(5).mean()}).dropna()
    return sm.OLS(d.y, sm.add_constant(d[["d", "week"]])).fit(cov_type="HAC", cov_kwds={"maxlags": lags}), d


def test_listed_holidays_are_not_gaps():
    from pandas.tseries.holiday import AbstractHolidayCalendar, Holiday
    from pandas.tseries.offsets import CustomBusinessDay

    frame, days = holiday_frame()
    rv = pd.Series(frame.rv.to_numpy(), index=days)  # on the CustomBusinessDay grid: the holidays are not rows

    class Exchange(AbstractHolidayCalendar):
        rules = [Holiday(f"h{i}", year=int(h[:4]), month=int(h[5:7]), day=int(h[8:])) for i, h in enumerate(HOLIDAYS)]

    for holidays in (HOLIDAYS, ", ".join(HOLIDAYS), Exchange(), CustomBusinessDay(holidays=HOLIDAYS)):
        got = har(Dataset.from_frame(frame), series="rv", lags=(1, 5), holidays=holidays)
        wanted, d = hac_reference(rv, int(got.fit.stats["hac_lags"]))
        close(np.r_[got.params, got.provenance.nobs], np.r_[wanted.params, len(d)])
        n, k = len(d), 3  # statsmodels' HAC has no n / (n - k) factor; the plugin's (as its OLS) has
        close(got.fit.params.se, wanted.bse * np.sqrt(n / (n - k)))
        assert got.fit.stats["hac_lags"] == np.floor(4 * (n / 100) ** (2 / 9))  # Newey and West's rule on trading days
        assert got.provenance.spec["holidays"] == HOLIDAYS and got.holidays == tuple(HOLIDAYS)
    plain = har(Dataset.from_frame(frame), series="rv", lags=(1, 5))  # without them, the holidays are gaps
    assert plain.provenance.nobs == got.provenance.nobs - 2 * 5  # two holidays in the data, five averages each


def test_an_unlisted_missing_weekday_is_still_a_gap():
    frame, days = holiday_frame()
    gap = frame.index[60]
    assert str(gap) not in HOLIDAYS
    on_grid = pd.Series(frame.rv.to_numpy(), index=days)
    for f in (frame.drop(index=gap), frame.assign(rv=frame.rv.mask(frame.index == gap))):
        got = har(Dataset.from_frame(f), series="rv", lags=(1, 5), holidays=HOLIDAYS)
        wanted, d = hac_reference(on_grid.mask(on_grid.index == days[60]), int(got.fit.stats["hac_lags"]))
        close(np.r_[got.params, got.provenance.nobs], np.r_[wanted.params, len(d)])
    assert len(d) == len(days) - 5 - 6  # the first five days, the gap's own row and the five whose averages hold it


def test_the_forecast_skips_holidays():
    frame, _ = holiday_frame(n=103)  # the data end on Friday 2000-05-26; Monday 29 May is a holiday
    assert str(frame.index[-1]) == "2000-05-26"
    got = har(Dataset.from_frame(frame), series="rv", lags=(1, 5), holidays=HOLIDAYS)
    assert [str(p) for p in got.forecast(3).index] == ["2000-05-30", "2000-05-31", "2000-06-01"]
    daily = frame.set_axis(frame.index.asfreq("D"))  # weekday data on a daily index, as realized_measures gives
    got_d = har(Dataset.from_frame(daily), series="rv", lags=(1, 5), holidays=HOLIDAYS)
    assert [str(p) for p in got_d.forecast(3).index] == ["2000-05-30", "2000-05-31", "2000-06-01"]
    close(got_d.forecast(3), got.forecast(3))
    close(got_d.fit.params.se, got.fit.params.se)
    # a holiday among the last five days is not a gap for the forecast: the window is the five trading days
    cut = frame.loc[:"2000-04-25"]  # Good Friday 21 April is in the last five days
    fit = har(Dataset.from_frame(cut), series="rv", lags=(1, 5), holidays=HOLIDAYS)
    close(fit.forecast(1).iloc[0], fit.params.to_numpy() @ [1, cut.rv.iloc[-1], cut.rv.iloc[-5:].mean()])
    with pytest.raises(SpecificationError, match="2000-04-21 is missing"):  # without the holiday listed, a gap
        har(Dataset.from_frame(cut), series="rv", lags=(1, 5)).forecast(1)


def test_a_listed_day_with_data_trades():
    frame, _ = holiday_frame()
    got = har(Dataset.from_frame(frame), series="rv", lags=(1, 5), holidays=[*HOLIDAYS, str(frame.index[30])])
    close(got.params, har(Dataset.from_frame(frame), series="rv", lags=(1, 5), holidays=HOLIDAYS).params)


def test_the_dialog_records_holidays_and_replays(tmp_path):
    from pymetrix.commands import Session, load_project, save_project
    from pymetrix.commands.registry import COMMANDS

    frame, _ = holiday_frame()
    s = Session()
    s.objects["daily"] = Dataset.from_frame(frame)
    s.run(COMMANDS["FitHAR"].cls(holidays=", ".join(HOLIDAYS)))
    record = s.history[-1]
    assert record.ok, record.error
    assert "holidays='2000-02-21, 2000-04-21, 2000-05-29'" in record.code
    direct = har(Dataset.from_frame(frame), series="rv", holidays=HOLIDAYS)
    close(s.objects["har_fit"].params, direct.params)
    ns = {"daily": s.objects["daily"]}
    exec("from pymetrix_finance import *\n" + s.script(), ns)  # the generated script
    close(ns["har_fit"].params, direct.params)
    reopened = load_project(save_project(s, tmp_path / "har.pymx"), trust=False)  # the project replayed
    close(reopened["har_fit"].params, direct.params)
    assert reopened["har_fit"].holidays == tuple(HOLIDAYS)
    assert "holidays" not in COMMANDS["FitHAR"].cls().to_call().to_code()  # no holidays: the script as before
