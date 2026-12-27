"""Forecast information in as-of snapshots and nowcast backtests, from the forecast-information QA sweep.

Two findings. F1: a fixed calculated series with a lead, ``with_series(next_x="x[+1]")``, showed December's ``x`` in
November's ``next_x`` on 2012-12-16, before December's figure came out on 2013-01-12, and changing only that
unreleased figure by +50 moved the 2012-12-21 backtest forecast from 0.5274567936 to 50.5274567936. F2: a live
``derive(previous="x[-1]")`` left February's lag missing on 2012-02-16, though January's ``x``, all it uses, was out;
it appeared only with February's ``x`` on 2012-03-12. Each term now dates a series with the period it names.

The reference is an independent release ledger: the dates the fixture publishes each figure on, applied by hand,
never through ``as_of``. The perturbation tests change only figures not yet published on a day and require that no
snapshot value and no backtest result moves.
"""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from pymetrix import MIDAS, Bridge, Dataset, DynamicFactor, nowcast_backtest
from pymetrix.nowcast_targeted import TargetedPredictors
from pymetrix.release_calendar import ReleaseCalendar
from pymetrix.vintages import VintageTable


def end(index):
    return index.to_timestamp(how="end").normalize()


@pytest.fixture(scope="module")
def released():
    rng = np.random.default_rng(814)
    q = pd.period_range("2000Q1", "2013Q4", freq="Q")
    m = pd.period_range("2000-01", "2013-12", freq="M")
    high = pd.DataFrame(rng.normal(size=(len(m), 3)), index=m, columns=["x", "z", "noise"])
    high = high + .4 * high.shift(1).fillna(0)
    y = (3 * high.x + .7 * high.z).groupby(m.asfreq("Q")).mean() + rng.normal(0, .35, len(q))
    low = y.rename("y").to_frame()
    release_x = end(m) + pd.to_timedelta(12 + np.arange(len(m)) % 5, unit="D")
    release_y = end(q) + pd.Timedelta(days=32)
    rows = pd.concat([
        pd.DataFrame({"series": "x", "period": m.astype(str), "date": release_x}),
        pd.DataFrame({"series": "y", "period": q.astype(str), "date": release_y}),
    ], ignore_index=True)
    return low, high, ReleaseCalendar.from_table(rows), release_y, release_x


def gdp_vintages(low, release_dates, revision_size):
    as_published = pd.concat(
        {day: low.y.where(release_dates <= day) for day in release_dates}, axis=1
    )
    old = pd.Period("2012Q3", freq="Q")
    revision = pd.Timestamp("2012-12-24")
    revised = low.y.where(release_dates <= revision).copy()
    revised.loc[old] += revision_size
    as_published[revision] = revised
    as_published.loc[old, as_published.columns >= revision] = revised.loc[old]
    return VintageTable("y", as_published, "synthetic release ledger")


def run(spec, low, high, calendar, table, **kwargs):
    return nowcast_backtest(
        spec, Dataset.from_frame(low), Dataset.from_frame(high), "y",
        quarters=("2012Q4", "2012Q4"), days=(-20, 10), step=10,
        calendar=calendar, lags={"z": 7, "noise": 5}, vintages=table, **kwargs
    ).nowcasts


def manual_known(released, table, day):
    _, high, _, release_y, release_x = released
    # The independent mask uses release-ledger dates, never PyMetrix as_of.
    vintage = table.values.loc[:, table.values.columns <= day].iloc[:, -1]
    y = vintage.where(release_y <= day).rename("y")
    dates = {"x": release_x, "z": end(high.index) + pd.Timedelta(days=7),
             "noise": end(high.index) + pd.Timedelta(days=5)}
    return y, high.assign(**{name: high[name].where(dates[name] <= day) for name in high})


@pytest.mark.parametrize("kind", ["bridge", "midas", "dfm", "selection"])
@pytest.mark.parametrize("reestimate", ["each", "once"])
def test_unreleased_indicators_and_revisions_leave_earlier_nowcasts_unchanged(released, kind, reestimate):
    low, high, calendar, release_y, release_x = released
    if kind == "bridge":
        spec = Bridge("y ~ x + z", fill_lags=1)
    elif kind == "midas":
        spec = MIDAS("y ~ x + z", lags=3, weights="unrestricted")
    elif kind == "dfm":
        spec = DynamicFactor(("x", "z"), quarterly=("y",), factor_order=1, max_iter=40, refine=False)
    else:
        spec = TargetedPredictors("y", candidates=("x", "z", "noise"), rule="hard", threshold=2.5, lags=1, model="bridge")
    base_table = gdp_vintages(low, release_y, .1)
    alt_table = gdp_vintages(low, release_y, 25.)
    changed_low = low.copy()
    changed_high = high.copy()
    changed_low.loc["2012Q4":, "y"] += 200.0
    boundary = pd.Timestamp("2012-12-21")
    changed_high.loc[release_x > boundary, "x"] += 70.0
    changed_high.loc[end(high.index) + pd.Timedelta(days=7) > boundary, "z"] -= 50.0
    first = run(spec, low, high, calendar, base_table, reestimate=reestimate)
    second = run(spec, changed_low, changed_high, calendar, alt_table, reestimate=reestimate)
    guarded = first.date <= boundary
    assert guarded.sum() == 2, first.date.to_list()
    columns = ["date", "nowcast", "benchmark", "estimated", "vintage"]
    if kind == "selection":
        columns += ["selected"]
        y, h = manual_known(released, base_table, first.date.iloc[0])
        means = h.groupby(h.index.asfreq("Q")).mean().where(h.groupby(h.index.asfreq("Q")).count() == 3)
        chosen = []
        for name in h:
            f = pd.concat([y, y.shift().rename("lag"), means[name]], axis=1).dropna()
            if abs(sm.OLS(f.y, sm.add_constant(f[["lag", name]])).fit().tvalues[name]) > 2.5:
                chosen.append(name)
        actual = first.selected.iloc[0]
        assert set(actual.split(", ") if isinstance(actual, str) else actual) == set(chosen)
    pd.testing.assert_frame_equal(first.loc[guarded, columns], second.loc[guarded, columns], atol=1e-10, rtol=1e-10)
    assert not np.allclose(first.loc[~guarded, "benchmark"], second.loc[~guarded, "benchmark"])


@pytest.mark.parametrize("outturn", ["first", "latest"])
def test_bridge_and_ar_benchmark_match_the_release_ledger(released, outturn):
    low, high, calendar, release_y, _ = released
    table = gdp_vintages(low, release_y, 5.)
    q = pd.Period("2012Q4", freq="Q")
    latest = low.copy()
    latest.loc[q, "y"] += 40
    forecast = run(Bridge("y ~ x + z", fill_lags=1), latest, high, calendar, table, outturn=outturn)
    for row in forecast.itertuples():
        y, h = manual_known(released, table, row.date)
        predictors = h.groupby(h.index.asfreq("Q")).mean()
        sample = y.to_frame().join(predictors[["x", "z"]]).dropna()
        reg = sm.OLS(sample.y, sm.add_constant(sample[["x", "z"]])).fit()
        target = []
        for name in ("x", "z"):
            # Explicit fit of an AR(1) to the observed calendar and forecast each unavailable month.
            series = h[name].loc[:q.asfreq("M", how="end")].copy()
            ar = pd.concat([series, series.shift().rename("lag")], axis=1).dropna()
            beta = sm.OLS(ar[name], sm.add_constant(ar[["lag"]])).fit().params
            for month in series.index[series.isna()]:
                series.loc[month] = beta["const"] + beta["lag"] * series.loc[month - 1]
            target.append(series.loc[q.asfreq("M", "start"):q.asfreq("M", "end")].mean())
        expected = reg.params @ [1., *target]
        ar = pd.concat([y, y.shift().rename("lag")], axis=1).dropna()
        beta = sm.OLS(ar.y, sm.add_constant(ar[["lag"]])).fit().params
        value = y.dropna().iloc[-1]
        for _ in range(q.ordinal - y.last_valid_index().ordinal):
            value = beta["const"] + beta["lag"] * value
        assert row.nowcast == pytest.approx(expected, abs=1e-9, rel=1e-9)
        assert row.benchmark == pytest.approx(value, abs=1e-9, rel=1e-9)
        expected_actual = low.loc[q, "y"] + (40. if outturn == "latest" else 0.)
        assert row.actual == pytest.approx(expected_actual, abs=1e-12)


# -- F2: a lag is out with the period it names ----------------------------------------------------------------------


@pytest.mark.parametrize("recipe", ["live", "fixed"])
def test_lagged_derived_series_uses_the_lagged_release_date(released, recipe):
    _, high, calendar, _, release_x = released
    # February's lag of x is known on January's actual release date; February x is still unpublished then.
    data = Dataset.from_frame(high)
    data = data.derive(previous="x[-1]") if recipe == "live" else data.with_series(previous="x[-1]")
    feb = pd.Period("2012-02", freq="M")
    jan_release = release_x[high.index.get_loc(feb - 1)]
    feb_release = release_x[high.index.get_loc(feb)]
    assert (str(jan_release.date()), str(feb_release.date())) == ("2012-02-16", "2012-03-12")
    before = data.as_of(jan_release - pd.Timedelta(days=1), calendar=calendar).frame
    day = data.as_of(jan_release, calendar=calendar).frame
    assert pd.isna(before.loc[feb, "previous"])
    assert pd.isna(day.loc[feb, "x"])
    assert day.loc[feb, "previous"] == pytest.approx(high.loc[feb - 1, "x"], abs=1e-12)
    assert day.loc[feb, "previous"] == pytest.approx(0.5109724483, abs=1e-10)  # the sweep's figure


# -- F1: a lead waits for the period it names -----------------------------------------------------------------------


@pytest.mark.parametrize("recipe", ["fixed", "live"])
def test_fixed_lead_is_withheld_until_the_referenced_future_month_releases(released, recipe):
    _, high, calendar, _, release_x = released
    data = Dataset.from_frame(high)
    data = data.with_series(next_x="x[+1]") if recipe == "fixed" else data.derive(next_x="x[+1]")
    nov = pd.Period("2012-11", freq="M")
    nov_release = release_x[high.index.get_loc(nov)]
    dec_release = release_x[high.index.get_loc(nov + 1)]
    assert (str(nov_release.date()), str(dec_release.date())) == ("2012-12-16", "2013-01-12")
    early = data.as_of(nov_release, calendar=calendar).frame
    assert pd.isna(early.loc[nov + 1, "x"])
    assert pd.isna(early.loc[nov, "next_x"]), (str(nov_release.date()), str(dec_release.date()), early.loc[nov, "next_x"])
    eve = data.as_of(dec_release - pd.Timedelta(days=1), calendar=calendar).frame
    assert pd.isna(eve.loc[nov, "next_x"])
    on_release = data.as_of(dec_release, calendar=calendar).frame
    assert on_release.loc[nov, "next_x"] == pytest.approx(high.loc[nov + 1, "x"], abs=1e-12)
    assert on_release.loc[nov, "next_x"] == pytest.approx(0.5274567936, abs=1e-10)  # the sweep's figure


def _with_release_lag(frame, name, days):
    from dataclasses import replace

    data = Dataset.from_frame(frame)
    variables = {**data.variables, name: replace(data.variables[name], release_lag=days)}
    return Dataset(data.frame, data.axes, variables, data.flags, data.meta)


@pytest.mark.parametrize("recipe", ["fixed", "live"])
@pytest.mark.parametrize("dates", ["calendar", "release lag"])
def test_backtest_is_invariant_to_future_month_used_in_an_indicator_lead(released, recipe, dates):
    """Two runs differing only in December's x, unpublished on 2012-12-21 (out 2013-01-12 by the calendar, or 12 days
    after the month by x's own release lag, which a series made from it no longer inherits as its own)."""
    low, high, calendar, release_y, _ = released
    target = pd.Period("2012Q4", freq="Q")
    november = pd.Period("2012-11", freq="M")
    revised = high.copy()
    revised.loc[november + 1, "x"] += 50.0
    table = gdp_vintages(low, release_y, .1)

    def estimate(known_low, known_high):
        lead = known_high.frame.loc[november, "next_x"]
        if np.isnan(lead):
            lead = 0.0  # a deliberately simple fallback for a genuinely unavailable observation
        return pd.Series({target: float(lead)})

    def known_input(frame):
        data = Dataset.from_frame(frame) if dates == "calendar" else _with_release_lag(frame, "x", 12)
        if recipe == "live":
            return data.derive(next_x="x[+1]")
        return data.with_series(next_x="x[+1]")

    results = []
    for frame in (high, revised):
        result = nowcast_backtest(
            estimate, Dataset.from_frame(low), known_input(frame), "y",
            quarters=("2012Q4", "2012Q4"), days=(-10, -10), step=10, benchmark="ar",
            calendar=calendar if dates == "calendar" else None, vintages=table,
        )
        results.append(result.nowcasts.iloc[0].nowcast)
    assert results == pytest.approx([0.0, 0.0], abs=1e-12), results


# -- other formulas: changing a figure not yet out moves no value of the snapshot --------------------------------------

FORMULAS = ["x[+1]", "x[-1]", "x[+2] - x[-1]", "d(x)", "cmovavg(x, 5)", "movavg(x, 3)", "cumavg(x)", "mean(x)",
            "x - mean(x)", "rebase(x + 10, 2012)", "rebase(x + 10, 2005)", "deflate(z + 10, x + 10, 2012)",
            'splice(x + 10, z + 10, "2012-11")', "fillna(x[+1], 0)", "max(x[+1], z)"]
DAYS = ["2012-02-15", "2012-02-16", "2012-12-15", "2012-12-16", "2013-01-11", "2013-01-12", "2013-06-30"]


@pytest.mark.parametrize("recipe", ["fixed", "live"])
@pytest.mark.parametrize("formula", FORMULAS)
def test_changing_an_unreleased_figure_moves_no_snapshot_value(released, recipe, formula):
    _, high, calendar, _, release_x = released
    z_release = end(high.index) + pd.Timedelta(days=7)

    def snapshot(frame, day):
        data = Dataset.from_frame(frame)
        data = data.with_series(s=formula) if recipe == "fixed" else data.derive(s=formula)
        return data.as_of(day, calendar=calendar, lags={"z": 7, "noise": 5}).frame["s"]

    shown = 0
    for day in map(pd.Timestamp, DAYS):
        changed = high.copy()
        changed.loc[release_x > day, "x"] += 50.0
        changed.loc[z_release > day, "z"] -= 30.0
        a, b = snapshot(high, day), snapshot(changed, day)
        pd.testing.assert_series_equal(a, b, check_exact=False, atol=1e-10, rtol=1e-10, obj=f"{formula} on {day.date()}")
        shown += int(a.notna().sum())
    if formula not in ("mean(x)", "x - mean(x)") or recipe == "live":  # a statistic of every period waits for the last
        assert shown > 0


def test_values_that_used_only_published_figures_are_shown_on_their_day(released):
    """A fixed formula of figures out by a day is shown on it: a lag of two periods, a past base."""
    _, high, calendar, _, release_x = released
    data = Dataset.from_frame(high).with_series(lag2="x[-2]", based="rebase(x + 10, 2005)", running="cumavg(x)")
    day = release_x[high.index.get_loc(pd.Period("2012-06", freq="M"))]
    known = data.as_of(day, calendar=calendar).frame
    june, july, aug = (pd.Period(p, freq="M") for p in ("2012-06", "2012-07", "2012-08"))
    assert known.loc[aug, "lag2"] == pytest.approx(high.loc[june, "x"], abs=1e-12)  # August's x[-2] is June's x
    assert pd.isna(known.loc[july, "based"]) and not pd.isna(known.loc[june, "based"])
    assert known.loc[june, "running"] == pytest.approx(high.loc[:june, "x"].mean(), abs=1e-12)
    assert pd.isna(known.loc[july, "running"])


def test_a_fixed_series_that_does_not_say_which_periods_it_read_is_withheld(released):
    """User code (or a frozen filter) leaves no formula: without its own release dates it waits for every figure of
    the series it names, and says why; given a release lag, it is shown by it."""
    from pymetrix.interop import apply_np

    _, high, calendar, _, _ = released
    data = apply_np(Dataset.from_frame(high), "smooth", lambda a: np.convolve(a, np.ones(3) / 3, mode="same"), "x")
    known = data.as_of("2012-12-21", calendar=calendar)
    assert known.frame["smooth"].isna().all()
    assert "release lag" in known.variables["smooth"].extra["as_of"]
    given = data.as_of("2012-12-21", calendar=calendar, lags={"smooth": 12})
    assert given.frame["smooth"].notna().any() and "as_of" not in given.variables["smooth"].extra
    after = data.as_of("2014-06-30", calendar=calendar)  # every figure of x out
    assert after.frame["smooth"].equals(data.frame["smooth"])


# -- a period omitted from the index is the same period left blank -------------------------------------------------


@pytest.mark.parametrize("formula", ["x[-1]", "x[-2]", "x[+1]", "cumavg(x)"])
@pytest.mark.parametrize("recipe", ["fixed", "live"])
def test_an_omitted_month_dates_a_calculated_series_as_a_blank_month_does(released, formula, recipe):
    _, high, calendar, _, release_x = released
    gone = pd.Period("2012-06", freq="M")
    blank = high.copy()
    blank.loc[gone] = np.nan
    omitted = high.drop(index=gone)

    def make(frame):
        data = Dataset.from_frame(frame)
        return data.with_series(s=formula) if recipe == "fixed" else data.derive(s=formula)

    by_blank, by_omission = make(blank), make(omitted)
    for day in release_x[(high.index >= gone - 2) & (high.index <= gone + 3)]:
        for shift in (pd.Timedelta(0), pd.Timedelta(days=-1)):
            a = by_blank.as_of(day + shift, calendar=calendar).frame.drop(index=gone)
            b = by_omission.as_of(day + shift, calendar=calendar).frame
            pd.testing.assert_frame_equal(a, b, check_freq=False)
