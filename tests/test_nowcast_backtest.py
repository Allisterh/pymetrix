"""Nowcast backtests by release day and nowcast tracking: pymetrix.nowcast_backtest and pymetrix.nowcast_tracking."""

import numpy as np
import pandas as pd
import pytest

from pymetrix import Bridge, Dataset, DynamicFactor, MIDAS, nowcast_backtest, nowcast_tracking
from pymetrix.errors import PyMetrixError
from pymetrix.nowcast import as_of
from pymetrix.nowcast_backtest import NowcastBacktestError

NAMES = ["gr", "gip", "gemp", "pmi"]


@pytest.fixture(scope="module")
def growth():
    quarterly = Dataset.example("sample_macro").with_series(gy="400*dlog(y)")
    monthly = Dataset.example("sample_monthly").with_series(gr="1200*dlog(retail)", gip="1200*dlog(ip)", gemp="1200*dlog(emp)")
    return quarterly, monthly


# the publication lags of the growth rates are their levels': y 30 days, retail 15, ip 45, emp 5
LAGS = {"gy": 30, "gr": 15, "gip": 45, "gemp": 5}


def test_growth_rates_are_published_with_their_levels(growth):
    from pymetrix.nowcast import _published
    from pymetrix.release_calendar import release_days

    quarterly, monthly = growth
    for data, names in ((monthly, ("gr", "gip", "gemp")), (quarterly, ("gy",))):
        days = release_days(data)
        for name in names:  # dated by the levels they are made from (this period's and the last), not given a lag
            assert days[name][0].equals(_published(data.frame.index, LAGS[name]).as_unit("ns"))
    # so a backtest with the lags given is the same as one that dates them by their levels
    a = nowcast_backtest(Bridge("gy ~ gr + pmi"), quarterly, monthly, "gy", quarters=("2024Q4", "2024Q4"), days=(-30, 20), step=25)
    b = nowcast_backtest(Bridge("gy ~ gr + pmi"), quarterly, monthly, "gy", quarters=("2024Q4", "2024Q4"), days=(-30, 20), step=25, lags=LAGS)
    pd.testing.assert_frame_equal(a.nowcasts, b.nowcasts)


def test_the_factor_model_at_fixed_parameters_is_a_direct_fit(growth):
    quarterly, monthly = growth
    spec = DynamicFactor(monthly=NAMES, quarterly=["gy"])
    bt = nowcast_backtest(spec, quarterly, monthly, "gy", quarters=("2024Q3", "2024Q4"), days=(-60, 20), step=20, reestimate="quarter",
                          benchmark=None)
    n = bt.nowcasts
    assert set(n["stage"]) == {"nowcast", "backcast"}
    # each day's nowcast is a fit on the data as known on the day the parameters were estimated, updated to that day's data
    fits = {}
    for row in n.itertuples():
        est = row.estimated
        if est not in fits:
            fits[est] = spec.fit(as_of(quarterly, est, LAGS), as_of(monthly, est, LAGS))
        day = row.date
        if str(day.date()) == est:  # estimated that day: the direct fit itself
            direct = fits[est]
        else:
            direct = fits[est].update(as_of(quarterly, day, LAGS), as_of(monthly, day, LAGS))
        value = direct.nowcast("gy", through=str(row.quarter if row.quarter > day.to_period("Q") else day.to_period("Q"))).loc[row.quarter]
        assert row.nowcast == pytest.approx(value, rel=1e-10, abs=1e-10)
    assert n["estimated"].nunique() >= 2 and (n["date"].dt.strftime("%Y-%m-%d") != n["estimated"]).any()  # both kinds of day checked
    assert bt.provenance.spec["reestimate"].startswith("re-estimated on the first day of each quarter")


@pytest.mark.reference("nowcast_backtest", ref="hand calculation", what="errors and RMSE by horizon", tol="1e-12")
def test_rmse_by_horizon_by_hand(growth):
    from pymetrix import diebold_mariano
    from pymetrix.nowcast_backtest import quarters_ahead

    quarterly, monthly = growth
    bt = nowcast_backtest(Bridge("gy ~ gr + pmi"), quarterly, monthly, "gy", quarters=("2023Q1", "2024Q4"), days=(-90, 20), step=30,
                          reestimate="quarter")
    n = bt.nowcasts
    actual = quarterly.frame["gy"]
    np.testing.assert_allclose(n["actual"], [actual[q] for q in n["quarter"]])
    np.testing.assert_allclose(n["error"], n["actual"] - n["nowcast"])
    scores = bt.scores()
    for d, row in scores.iterrows():
        e = n.loc[n["days"] == d, "error"].to_numpy()
        b = n.loc[n["days"] == d, "benchmark error"].to_numpy()
        assert row["n"] == len(e) == 8
        assert row["RMSE"] == pytest.approx(np.sqrt(np.mean(e**2)), rel=1e-12)
        assert row["MAE"] == pytest.approx(np.mean(np.abs(e)), rel=1e-12)
        assert row["benchmark RMSE"] == pytest.approx(np.sqrt(np.mean(b**2)), rel=1e-12)
        assert row["relative RMSE"] == pytest.approx(np.sqrt(np.mean(e**2)) / np.sqrt(np.mean(b**2)), rel=1e-12)
        g = n[n["days"] == d]
        h = int(quarters_ahead(g["date"], g["quarter"]).max())  # 2 where a nowcast was made in the quarter before
        assert h == (2 if d == -90 else 1)
        test = diebold_mariano(e, b, horizon=h)
        assert row["DM"] == pytest.approx(test.statistic) and row["DM p-value"] == pytest.approx(test.p_value)
    assert list(scores.index) == [-90, -60, -30, 0] and scores.loc[0, "stage"] == "nowcast"  # day 30: the figure is out (lag 30)
    # the AR(1) benchmark as known on a day, by hand
    row = n.iloc[0]
    y = as_of(quarterly, row.date, LAGS).frame["gy"].dropna()
    X = np.column_stack([np.ones(len(y) - 1), y.to_numpy()[:-1]])
    c, phi = np.linalg.lstsq(X, y.to_numpy()[1:], rcond=None)[0]
    path, value = y.iloc[-1], None
    for _ in range((row.quarter - y.index[-1]).n):
        path = c + phi * path
    assert row.benchmark == pytest.approx(path, rel=1e-10)
    # tables, the figure, and the Backtest form for the forecast evaluation tools
    assert bt.table().shape == (8, 4) and len(bt.path("2024Q4")) == 4
    assert "Diebold-Mariano" in str(bt.compare()) and "Nowcast accuracy" in str(bt.accuracy())
    pytest.importorskip("matplotlib")
    assert bt.plot().panels[0].xlabel == "days from the end of the quarter"
    as_bt = bt.as_backtest()
    assert as_bt.scores().loc[("gy", -30), "RMSE"] == pytest.approx(scores.loc[-30, "RMSE"])


def test_errors_fall_as_the_quarter_ends(growth):
    quarterly, monthly = growth
    bt = nowcast_backtest(Bridge("gy ~ gr + gip + pmi"), quarterly, monthly, "gy", quarters=("2021Q1", "2024Q4"), days=(-150, 20), step=30,
                          reestimate="quarter", benchmark="mean")
    rmse = bt.scores()["RMSE"]
    assert rmse.loc[rmse.index >= -30].mean() < 0.8 * rmse.loc[rmse.index <= -120].mean()
    assert rmse.iloc[-1] < bt.scores()["benchmark RMSE"].iloc[-1]  # better than the mean at the end of the quarter
    assert bt.benchmark_label == "mean"


def test_midas_a_function_and_workers(growth):
    from _helpers import assert_close_to_rounding
    quarterly, monthly = growth
    midas = nowcast_backtest(MIDAS("gy ~ gr + pmi", lags=6), quarterly, monthly, "gy", quarters=("2024Q3", "2024Q4"), days=(-60, 0), step=30,
                             benchmark=None)
    assert len(midas.nowcasts) == 6 and midas.nowcasts["nowcast"].notna().all()

    def mean_of_known(low, high):  # any function of the data as known: here the target's mean, for the next quarters
        y = low.frame["gy"].dropna()
        return pd.Series(y.mean(), index=pd.period_range(y.index[-1] + 1, periods=3, freq="Q"))

    own = nowcast_backtest(mean_of_known, quarterly, monthly, "gy", quarters=("2024Q3", "2024Q4"), days=(-60, 0), step=30, benchmark="mean")
    np.testing.assert_allclose(own.nowcasts["nowcast"], own.nowcasts["benchmark"])
    bridge = Bridge("gy ~ gr + pmi")
    one = nowcast_backtest(bridge, quarterly, monthly, "gy", quarters=("2024Q4", "2024Q4"), days=(-60, 0), step=30, benchmark=None)
    two = nowcast_backtest(bridge, quarterly, monthly, "gy", quarters=("2024Q4", "2024Q4"), days=(-60, 0), step=30, benchmark=None, workers=2)
    assert_close_to_rounding(two.nowcasts, one.nowcasts)  # equal but for rounding (macOS)
    fitted = bridge.fit(quarterly, monthly)  # a fitted model: its specification is used
    pd.testing.assert_frame_equal(one.nowcasts, nowcast_backtest(fitted, quarterly, monthly, "gy", quarters=("2024Q4", "2024Q4"), days=(-60, 0),
                                                                 step=30, benchmark=None).nowcasts)


def test_bad_requests(growth):
    quarterly, monthly = growth
    bridge = Bridge("gy ~ gr + pmi")
    with pytest.raises(ValueError, match="no series"):
        nowcast_backtest(bridge, quarterly, monthly, "gdp", quarters=("2024Q4", "2024Q4"))
    with pytest.raises(ValueError, match="reestimate"):
        nowcast_backtest(bridge, quarterly, monthly, "gy", quarters=("2024Q4", "2024Q4"), reestimate="weekly")
    with pytest.raises(ValueError, match="from the earlier"):
        nowcast_backtest(bridge, quarterly, monthly, "gy", quarters=("2024Q4", "2024Q1"))
    with pytest.raises(NowcastBacktestError, match="no nowcast"):
        nowcast_backtest(bridge, quarterly, monthly, "gy", quarters=("2024Q1", "2024Q1"), days=(40, 60), step=10)
    assert issubclass(NowcastBacktestError, PyMetrixError)
    with pytest.raises(NowcastBacktestError, match="already published"):
        nowcast_tracking(bridge, quarterly, monthly, "gy", "2024Q1", days=(40, 60))


def test_tracking_news_adds_up_to_the_nowcast(growth):
    quarterly, monthly = growth
    groups = {"surveys": ["pmi"], "real": ["gr", "gip", "gemp"]}
    track = nowcast_tracking(DynamicFactor(monthly=NAMES, quarterly=["gy"]), quarterly, monthly, "gy", "2024Q4", days=(-120, 30), step=14,
                             groups=groups, reestimate="quarter")
    path = track.path
    total = path["nowcast"].iloc[-1] - path["nowcast"].iloc[0]
    parts = track.contributions()
    assert abs(parts.to_numpy().sum() - total) < 1e-8
    # day by day: the news of each figure, the revisions and the re-estimation add up to the change
    np.testing.assert_allclose(path["news"].iloc[1:] + path["revisions"].iloc[1:] + path["re-estimation"].iloc[1:], path["change"].iloc[1:],
                               atol=1e-8)
    assert track.discrepancy < 1e-8
    assert (path["re-estimation"].iloc[1:] != 0).any()  # 2025-01: re-estimated, reported apart
    news = track.news
    np.testing.assert_allclose(news.groupby("date")["impact"].sum(), path.loc[sorted(set(news["date"])), "news"], atol=1e-12)
    assert set(news["group"]) <= {"surveys", "real", "gy"} and set(news.loc[news["series"] == "pmi", "group"]) == {"surveys"}
    assert list(parts.columns)[:2] == ["surveys", "real"]
    np.testing.assert_allclose(track.contributions(cumulative=True).sum(axis=1).iloc[-1], total, atol=1e-8)
    # the first day's nowcast is the direct fit's on the data as known then
    first = DynamicFactor(monthly=NAMES, quarterly=["gy"]).fit(as_of(quarterly, str(path.index[0]), LAGS), as_of(monthly, str(path.index[0]), LAGS))
    assert path["nowcast"].iloc[0] == pytest.approx(first.nowcast("gy", through="2024Q4").loc["2024Q4"], rel=1e-8)
    assert track.actual == pytest.approx(quarterly.frame["gy"].loc["2024Q4"])
    assert path.index[-1] < pd.Period("2025-01-30", freq="D")  # stops before the figure is out
    assert "Outturn" in str(track.summary()) and "surveys" in str(track.news_table())
    pytest.importorskip("matplotlib")
    figure = track.plot()
    assert any(getattr(layer, "step", False) for layer in figure.panels[0].layers)
    assert any(getattr(layer, "stacked", False) for layer in figure.panels[0].layers)


def test_tracking_a_bridge_equation(growth):
    quarterly, monthly = growth
    track = nowcast_tracking(Bridge("gy ~ gr + pmi"), quarterly, monthly, "gy", "2024Q4", days=(-60, 30), step=30, reestimate="each")
    track_fit = Bridge("gy ~ gr + pmi").fit(quarterly.as_of("2024-09-01"), monthly.as_of("2024-09-01"))
    path = track.path
    np.testing.assert_allclose(path["news"].iloc[1:] + path["revisions"].iloc[1:] + path["re-estimation"].iloc[1:], path["change"].iloc[1:],
                               atol=1e-10)
    assert len(track.news) and "new data" not in track.contributions().columns  # news figure by figure (tests/test_nowcast_news.py)
    # a plain function of the data has no parameters to hold: its change is new data
    plain = nowcast_tracking(lambda lo, hi: track_fit.nowcast(lo, hi), quarterly, monthly, "gy", "2024Q4", days=(-60, 30), step=30)
    assert "new data" in plain.contributions().columns and plain.news.empty
    with pytest.raises(ValueError, match="two groups"):
        nowcast_tracking(Bridge("gy ~ gr + pmi"), quarterly, monthly, "gy", "2024Q4", groups={"a": ["gr"], "b": ["gr"]})


@pytest.fixture(scope="module")
def flow(growth):
    """A factor model's tracking with groups, re-estimated each quarter: news, re-estimation and a published figure."""
    quarterly, monthly = growth
    return nowcast_tracking(DynamicFactor(monthly=NAMES, quarterly=["gy"]), quarterly, monthly, "gy", "2024Q4", days=(-120, 30), step=14,
                            groups={"surveys": ["pmi"], "real": ["gr", "gip", "gemp"]}, reestimate="quarter")


def _bars(figure):
    """The stacked bars of a news flow, by label."""
    return {layer.label: layer.y for layer in figure.panels[0].layers if type(layer).__name__ == "Bars"}


@pytest.mark.parametrize("by", ["group", "indicator", "kind"])
def test_the_news_flow_adds_up_to_each_days_change(flow, by):
    change = flow.path["change"].iloc[1:].to_numpy(float)
    parts = flow.contributions(by=by)
    np.testing.assert_allclose(parts.sum(axis=1).to_numpy(float), change, rtol=0, atol=1e-10)
    np.testing.assert_allclose(flow.contributions(cumulative=True, by=by).iloc[-1].sum(),
                               flow.path["nowcast"].iloc[-1] - flow.path["nowcast"].iloc[0], rtol=0, atol=1e-10)
    pytest.importorskip("matplotlib")
    for top in (8, 2, 1, None):  # however many parts are drawn apart, the bars add up to the change, "other" taking the rest
        bars = _bars(flow.plot_news_flow(by=by, top=top))
        assert len([b for b in bars if b != "other"]) <= (top or len(parts.columns))
        drawn = pd.DataFrame(bars).iloc[1:]  # no bar on the first day
        np.testing.assert_allclose(drawn.sum(axis=1).to_numpy(float), change, rtol=0, atol=1e-10)
        assert ("other" in bars) == (top is not None and top < len(parts.columns))


def test_the_news_flow_draws_the_trackings_numbers(flow):
    pytest.importorskip("matplotlib")
    from pymetrix.views import titles, view

    figure = flow.plot_news_flow()
    bars = _bars(figure)
    parts = flow.contributions()
    assert list(bars) == list(parts.columns) == ["surveys", "real", "gy", "re-estimation"]  # the groups as given, then the rest
    for name, y in bars.items():
        np.testing.assert_array_equal(y.iloc[1:].to_numpy(float), parts[name].to_numpy(float))
        assert list(y.index.astype(str)) == list(flow.path.index.astype(str))
    lines = {layer.label: layer for layer in figure.panels[0].layers if type(layer).__name__ == "Line"}
    held = lines["nowcast"].y  # every day, each nowcast held until the next, and one step past the last day
    assert lines["nowcast"].step and held.notna().all() and list(held.reindex(flow.path.index)) == list(flow.path["nowcast"])
    assert lines["nowcast"].y.iloc[-1] == flow.path["nowcast"].iloc[-1]
    assert set(lines["outturn"].y) == {flow.actual} and "outturn 7.24" in figure.subtitle
    by_series = _bars(flow.plot_news_flow(by="indicator"))
    totals = flow.news.groupby("series")["impact"].sum()
    for series, impact in totals.items():
        assert by_series[series].sum() == pytest.approx(impact, abs=1e-12)
    kinds = _bars(flow.plot_news_flow(by="kind"))
    assert list(kinds) == ["news", "re-estimation"]
    np.testing.assert_allclose(kinds["news"].iloc[1:].to_numpy(float), flow.path["news"].iloc[1:].to_numpy(float), rtol=0, atol=1e-12)
    np.testing.assert_array_equal(kinds["re-estimation"].iloc[1:].to_numpy(float), flow.path["re-estimation"].iloc[1:].to_numpy(float))
    # the views: the news flow, by indicator and by kind (both differ from the groups), the waterfall and the table
    names = titles(flow)
    assert names[:3] == ["Summary", "Graph", "Cumulative news"]
    assert names[3:8] == ["News flow", "News flow by indicator", "News flow by kind", "Waterfall", "Contributions table"]
    assert view(flow, "News flow").data().equals(figure.data())
    with pytest.raises(ValueError, match="by is one of"):
        flow.contributions(by="series")
    with pytest.raises(NowcastBacktestError, match="component bridge"):
        flow.plot_news_flow(by="component")
    with pytest.raises(ValueError, match="top"):
        flow.plot_news_flow(top=0)


def test_the_waterfall_steps_from_the_first_nowcast_to_the_last(flow):
    pytest.importorskip("matplotlib")
    figure = flow.plot_waterfall()
    layers = [layer for layer in figure.panels[0].layers if type(layer).__name__ == "Bars"]
    first, last = flow.path["nowcast"].iloc[0], flow.path["nowcast"].iloc[-1]
    totals = flow.contributions().sum()
    assert [layer.label.split(" ")[0] for layer in layers[1:-2]] == list(totals.index)
    assert layers[0].label == f"first nowcast, 10 Sep 2024: {first:.2f}" and layers[-1].label == f"outturn: {flow.actual:.2f}"
    level = first
    for layer, (name, total) in zip(layers[1:-2], totals.items()):  # each part floats from where the last one ended
        assert layer.horizontal and layer.label == f"{name} {total:+.2f}"
        assert layer.base[layer.label] == pytest.approx(level, abs=1e-12) and layer.y[layer.label] == pytest.approx(total, abs=1e-12)
        assert (layer.y.drop(layer.label) == 0).all()  # one bar per part
        level += total
    assert level == pytest.approx(last, abs=1e-10) and layers[-2].y.iloc[-2] == last
    drawn = figure.draw()  # the floating bars start at their bases
    patches = [p for p in drawn.axes[0].patches if p.get_width() != 0]
    assert len(patches) == len(layers)
    assert patches[1].get_x() == pytest.approx(first) and patches[1].get_width() == pytest.approx(totals.iloc[0])
    assert "ax0.barh(" in figure.matplotlib_code()


def test_the_contributions_table_reads_the_news_flow(flow):
    table = flow.contributions_table()
    frame = table.to_frame()
    parts = flow.contributions()
    assert list(frame.columns) == ["nowcast", "change", *parts.columns, "moved most", "released"]
    assert list(frame.index) == [*flow.path.index.astype(str), "total"]
    body = frame.iloc[1:-1]
    np.testing.assert_allclose(body[list(parts.columns)].to_numpy(float), parts.to_numpy(float), rtol=0, atol=0)
    np.testing.assert_allclose(body[list(parts.columns)].sum(axis=1).to_numpy(float), body["change"].to_numpy(float), rtol=0, atol=1e-10)
    total = frame.loc["total"]
    assert total["change"] == pytest.approx(flow.path["nowcast"].iloc[-1] - flow.path["nowcast"].iloc[0], abs=1e-12)
    assert total["moved most"] == parts.sum().abs().idxmax()
    for day, row in body.iterrows():
        moved = parts.loc[pd.Period(day, freq="D")]
        assert row["moved most"] == (moved.abs().idxmax() if moved.abs().max() > 1e-12 else "")
        released = flow.news.loc[flow.news["date"] == pd.Period(day, freq="D"), "series"]
        assert set(filter(None, row["released"].split(", "))) == set(released)
    narrow = flow.contributions_table(by="indicator", top=2).to_frame()
    assert "other" in narrow.columns and len(narrow.columns) == 2 + 3 + 2


def test_dialogs_views_and_projects(growth, tmp_path):
    from pymetrix.commands import BacktestNowcasts, FitBridge, Session, TrackNowcast
    from pymetrix.testing import check_project
    from pymetrix.views import titles

    quarterly, monthly = growth
    s = Session()
    s.objects["quarterly"], s.objects["monthly"] = quarterly, monthly
    check_project(s, FitBridge("gy ~ gr + pmi", low="quarterly", high="monthly"), tmp_path)
    run = BacktestNowcasts("bridge", "gy", "2024Q3", "2024Q4", low="quarterly", high="monthly", before=60, after=0, step=30, reestimate="once",
                           benchmark="mean")
    assert run.validate(s) == []
    check_project(s, run, tmp_path)
    assert ("nowcast_bt = nowcast_backtest(bridge, quarterly, monthly, 'gy', ('2024Q3', '2024Q4'), days=(-60, 0), step=30, "
            "reestimate='once', benchmark='mean')") in s.script()
    assert titles(s["nowcast_bt"])[:2] in (["Summary", "Graph"], ["Summary", "Accuracy"])
    track = TrackNowcast("bridge", "gy", "2024Q4", low="quarterly", high="monthly", groups="surveys: pmi; real: gr", before=60, after=30,
                         step=30)
    assert track.validate(s) == []
    check_project(s, track, tmp_path)
    assert "groups={'surveys': ['pmi'], 'real': ['gr']}" in s.script()
    assert TrackNowcast("bridge", "gy", "2024Q4", low="quarterly", high="monthly", groups="surveys pmi").validate(s)[0].startswith("write each group")
    assert BacktestNowcasts("bridge", "gdp", "2024Q1", "2024Q4", low="quarterly", high="monthly").validate(s) == ["no series 'gdp' in quarterly"]
    assert BacktestNowcasts("quarterly", "gy", "2024Q1", "2024Q4", low="quarterly").validate(s)[0].endswith("dynamic factor model")
    assert BacktestNowcasts("bridge", "gy", "2024Q1", "24", low="quarterly", high="monthly").validate(s) == [
        "a quarter is written like 2024Q4, not '24'"]


def test_a_backtest_works_out_each_datasets_release_days_once(growth, monkeypatch):
    """On every day of a run, the data as known are what ``as_of`` gives; the release days, which do not depend on the
    day, are worked out once per dataset and are not sent to worker processes."""
    import pickle

    from pymetrix import nowcast
    from pymetrix.nowcast_backtest import _Known

    q, m = growth
    days = ("2024-08-20", "2024-11-03", "2025-02-15")
    expected = {day: (as_of(q, day).frame, as_of(m, day).frame) for day in days}
    calls = []
    original = nowcast._release_days
    monkeypatch.setattr(nowcast, "_release_days", lambda *a: calls.append(a[0]) or original(*a))
    known = _Known()
    for day in days:
        lo, hi, _ = known(q, m, pd.Timestamp(day))
        assert lo.frame.equals(expected[day][0]) and hi.frame.equals(expected[day][1])
    assert sum(c is q for c in calls) == 1 and sum(c is m for c in calls) == 1
    changed = m.with_series(gr=m.frame["gr"] * 2)  # another dataset: its own days
    known(q, changed, pd.Timestamp("2025-02-15"))
    assert sum(c is changed for c in calls) == 1
    assert pickle.loads(pickle.dumps(known))._days == {} and pickle.loads(pickle.dumps(known)) == known
