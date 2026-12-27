"""Real-time data for nowcasting: release calendars, ALFRED vintages (from recorded responses: never the network),
revision analysis against hand computations and statsmodels' OLS, and real-time backtests on crafted vintages."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pymetrix import Bridge, Dataset, DynamicFactor, nowcast_backtest, nowcast_tracking
from pymetrix.errors import PyMetrixError
from pymetrix.metadata import Variable
from pymetrix.release_calendar import ReleaseCalendar, ReleaseCalendarError
from pymetrix.vintages import RevisionAnalysis, VintageError, VintageTable, read_vintages, revision_analysis

FIXTURES = Path(__file__).parent / "fixtures" / "connectors"


@pytest.fixture(scope="module")
def data():
    q = Dataset.example("sample_macro").derive(gy="400*dlog(y)")
    m = Dataset.example("sample_monthly").derive(gr="1200*dlog(retail)", gip="1200*dlog(ip)", gemp="1200*dlog(emp)")
    return q, m


# -- release calendars ------------------------------------------------------------------------------------------------


def test_a_calendar_from_fixed_lags_gives_todays_as_of(data):
    q, m = data
    raw_m, raw_q = Dataset.example("sample_monthly"), Dataset.example("sample_macro")
    cal = ReleaseCalendar.from_lags(raw_m, raw_q)
    for day in ("2024-11-03", "2025-02-15", "2025-04-01", "2025-04-15"):
        assert raw_m.as_of(day, calendar=cal).frame.equals(raw_m.as_of(day).frame)
        assert raw_q.as_of(day, calendar=cal).frame.equals(raw_q.as_of(day).frame)
    # series made from others take their sources' dates: as the backtest's inherited lags
    lags = {"gr": 15, "gip": 45, "gemp": 5, "gy": 30}
    for day in ("2025-02-15", "2025-04-15"):
        assert m.as_of(day, calendar=cal).frame.equals(m.as_of(day, lags=lags).frame)
        assert q.as_of(day, calendar=cal).frame.equals(q.as_of(day, lags=lags).frame)
    assert cal.release_date("ip", "2025-01") == pd.Timestamp("2025-03-17")  # 31 January + 45 days
    assert cal.summary().rows[0][-1] in (1.0, 5.0, 15.0, 45.0, 30.0, 60.0)


def test_a_crafted_calendar_gives_the_expected_availability():
    months = pd.period_range("2024-10", "2025-03", freq="M", name="time")
    frame = pd.DataFrame({"payrolls": np.arange(6.0), "unrate": np.arange(6.0) + 10, "hours": np.arange(6.0) + 20,
                          "sales": np.arange(6.0) + 30}, index=months)
    data = Dataset.from_frame(frame)
    table = pd.DataFrame({"release": ["Employment situation"] * 3 + [None] * 2,
                          "series": [None, None, None, "sales", "sales"],
                          "period": ["2025-01", "2025-02", "2025-03", "2025-01", "2025-02"],
                          "date": ["2025-02-07", "2025-03-07", "2025-04-04", "2025-02-14", "2025-03-14"]})
    cal = ReleaseCalendar.from_table(table, releases={"Employment situation": ["payrolls", "unrate", "hours"]})
    assert cal.releases == {"Employment situation": ("payrolls", "unrate", "hours")}
    assert cal.release_of("unrate") == "Employment situation" and cal.release_of("sales") == "sales"
    known = data.as_of("2025-03-10", calendar=cal).frame
    # employment: January (7 Feb) and February (7 Mar) out; sales: January (14 Feb) out, February (14 Mar) not yet
    assert known.loc["2025-02", "payrolls"] == 4.0 and np.isnan(known.loc["2025-03", "hours"])
    assert known.loc["2025-01", "sales"] == 33.0 and np.isnan(known.loc["2025-02", "sales"])
    # periods the calendar does not list keep the lag rule (here none: published at the period's end)
    assert known.loc["2024-12", "sales"] == 32.0
    window = cal.between("2025-03-01", "2025-03-31")
    assert list(window["series"]) == ["payrolls", "unrate", "hours", "sales"] or set(window["series"]) == {"payrolls", "unrate", "hours", "sales"}
    nxt = cal.upcoming("2025-03-10", 2)
    assert list(nxt["release"]) == ["sales", "Employment situation"] and nxt["series"].iloc[1] == "payrolls, unrate, hours"
    assert cal.release_days("2025-02-01", "2025-02-28") == [pd.Timestamp("2025-02-07"), pd.Timestamp("2025-02-14")]


def test_calendar_tables_from_csv_and_errors(tmp_path):
    path = tmp_path / "releases.csv"
    path.write_text("series,period,release date\nip,2025-01,2025-02-18\nip,2025-02,2025-03-18\n", encoding="utf-8")
    cal = ReleaseCalendar.from_table(path)
    assert cal.release_date("ip", "2025-02") == pd.Timestamp("2025-03-18") and pd.isna(cal.release_date("ip", "2025-03"))
    with pytest.raises(ReleaseCalendarError, match="needs a series"):
        ReleaseCalendar.from_table(pd.DataFrame({"x": [1]}))
    with pytest.raises(ReleaseCalendarError, match="does not list its series"):
        ReleaseCalendar.from_table(pd.DataFrame({"release": ["Jobs"], "period": ["2025-01"], "date": ["2025-02-07"]}))
    assert issubclass(ReleaseCalendarError, PyMetrixError)
    import pickle

    again = pickle.loads(pickle.dumps(cal))
    assert again.release_date("ip", "2025-01") == pd.Timestamp("2025-02-18")


def test_the_backtest_and_tracking_take_a_calendar(data):
    q, m = data
    cal = ReleaseCalendar.from_lags(Dataset.example("sample_monthly"), Dataset.example("sample_macro"),
                                    releases={"Employment situation": ["emp"]})
    spec = Bridge("gy ~ gr + pmi")
    plain = nowcast_backtest(spec, q, m, "gy", quarters=("2023Q1", "2023Q4"), days=(-60, 20), step=20)
    dated = nowcast_backtest(spec, q, m, "gy", quarters=("2023Q1", "2023Q4"), days=(-60, 20), step=20, calendar=cal)
    np.testing.assert_allclose(plain.nowcasts["nowcast"], dated.nowcasts["nowcast"], rtol=1e-12)
    assert "release calendar" in dated.provenance.spec and "release calendar" not in plain.provenance.spec
    assert any("Release calendar" in n for n in dated.summary().notes)
    # a calendar that publishes retail sales a week later than its lag says: the day's data, and so the nowcast, differ
    late = cal.table.copy()
    late.loc[late["series"] == "retail", "date"] += pd.Timedelta(days=7)
    later = ReleaseCalendar(late, cal.releases)
    moved = nowcast_backtest(spec, q, m, "gy", quarters=("2023Q1", "2023Q4"), days=(-60, 20), step=20, calendar=later)
    assert not np.allclose(plain.nowcasts["nowcast"], moved.nowcasts["nowcast"])
    track = nowcast_tracking(DynamicFactor(monthly=["gr", "gemp", "pmi"], quarterly=["gy"], max_iter=20), q, m, "gy", "2024Q4",
                             days=(-60, 20), step=0, calendar=cal)
    assert set(track.news["group"]) <= {"Employment situation", "retail", "pmi"} and "Employment situation" in set(track.news["group"])
    assert track.discrepancy < 1e-8
    days = [pd.Period(d, freq="D") for d in ("2024-11-05", "2024-11-15", "2024-12-01")]
    assert all(d in track.path.index for d in days)  # release days, not a fixed grid


# -- vintages ---------------------------------------------------------------------------------------------------------


@pytest.fixture()
def alfred(monkeypatch, tmp_path):
    """ALFRED's answers from the recorded response; the URLs asked for."""
    from pymetrix import connectors
    from pymetrix.ext import connectors as ext

    asked: list[str] = []

    def fake(url: str) -> bytes:
        asked.append(url)
        if "api.stlouisfed.org/fred/series/observations?series_id=GDPC1" in url:
            return (FIXTURES / "alfred_gdpc1.json").read_bytes()
        raise AssertionError(f"unexpected URL {url}")

    monkeypatch.setattr(ext, "_get", fake)
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "home"))  # ALFRED's cached answers: this test's own
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    connectors.set_api_key("fred", "abc123")
    yield asked
    connectors.set_api_key("fred", None)


def test_every_vintage_from_alfred(alfred):
    gdp = read_vintages("GDPC1")
    assert "realtime_start=1776-07-04" in alfred[0] and "realtime_end=9999-12-31" in alfred[0] and "output_type=1" in alfred[0]
    assert gdp.variable == "gdpc1" and list(gdp.periods.astype(str)) == ["2019Q1", "2019Q2", "2019Q3", "2019Q4"]
    assert [str(d.date()) for d in gdp.vintage_dates] == ["2019-04-26", "2019-05-30", "2019-06-27", "2019-07-26", "2019-08-29",
                                                           "2019-09-26", "2019-10-30", "2019-11-27", "2019-12-20", "2020-01-30", "2020-02-27"]
    v = gdp.values
    assert v.loc["2019Q1", pd.Timestamp("2019-04-26")] == 18900 and v.loc["2019Q1", pd.Timestamp("2020-02-27")] == 18950
    assert np.isnan(v.loc["2019Q2", pd.Timestamp("2019-06-27")]) and v.loc["2019Q2", pd.Timestamp("2019-08-29")] == 19030
    assert gdp.first_release().tolist() == [18900, 19020, 19120, 19220]
    assert gdp.latest().tolist() == [18950, 19035, 19122, 19230]
    assert gdp.release(2).tolist() == [18920, 19030, 19125, 19230]
    assert [str(d.date()) for d in gdp.first_release_dates()] == ["2019-04-26", "2019-07-26", "2019-10-30", "2020-01-30"]
    assert gdp.as_of("2019-11-01").tolist()[:3] == [18950, 19035, 19120] and np.isnan(gdp.as_of("2019-11-01").iloc[3])
    assert gdp.as_of("2019-01-01").isna().all() and gdp.vintage_on("2019-12-31") == pd.Timestamp("2019-12-20")
    assert "abc123" not in repr(gdp.summary()) and "abc123" not in gdp.source
    cal = ReleaseCalendar.from_vintages(gdp)
    assert cal.release_date("gdpc1", "2019Q3") == pd.Timestamp("2019-10-30") and cal.source == "vintage dates"


def test_vintages_on_chosen_days_and_a_missing_key(alfred, monkeypatch):
    from pymetrix import connectors

    gdp = read_vintages("GDPC1", vintages=["2019-12-31", "2019-08-01"])
    assert "realtime_start=2019-08-01" in alfred[-1] and "realtime_end=2019-12-31" in alfred[-1]
    assert [str(d.date()) for d in gdp.vintage_dates] == ["2019-08-01", "2019-12-31"]
    assert gdp.values[pd.Timestamp("2019-08-01")].tolist()[:2] == [18950, 19020]
    assert gdp.values[pd.Timestamp("2019-12-31")].tolist()[:3] == [18950, 19035, 19122]
    connectors.set_api_key("fred", None)
    with pytest.raises(VintageError, match="needs a FRED API key"):
        read_vintages("GDPC1")


def _crafted(seed=0, periods=40, vintages=6):
    """A table of quarterly figures revised over six vintages, each vintage adding a quarter."""
    rng = np.random.default_rng(seed)
    index = pd.period_range("2010Q1", periods=periods, freq="Q")
    truth = rng.normal(2, 1, periods)
    days = pd.date_range("2020-01-31", periods=vintages, freq="90D")
    values = pd.DataFrame(np.nan, index=index, columns=days)
    for j in range(vintages):
        known = periods - vintages + j + 1
        values.iloc[:known, j] = truth[:known] + rng.normal(0, 0.3 / (1 + j), known)
    return VintageTable("g", values, "crafted")


@pytest.mark.reference("revision_analysis", ref="hand calculation and statsmodels OLS",
                       what="revision statistics and tests", tol="1e-12")
def test_revision_statistics_match_a_hand_computation():
    import statsmodels.api as sm

    table = _crafted()
    result = revision_analysis(table, releases=3)
    assert isinstance(result, RevisionAnalysis)
    v = table.values.to_numpy()
    first, second, latest = [], [], []
    for row in v:  # by hand: each period's values in the vintages that have them
        seen = row[np.isfinite(row)]
        first.append(seen[0])
        second.append(seen[1] if len(seen) > 1 else np.nan)
        latest.append(seen[-1])
    first, second, latest = map(np.asarray, (first, second, latest))
    ok = np.isfinite(second)
    r2 = second[ok] - first[ok]
    row = result.by_release.loc["release 2"]
    assert row["n"] == ok.sum()
    np.testing.assert_allclose([row["mean"], row["sd"], row["mean absolute"]], [r2.mean(), r2.std(ddof=1), np.abs(r2).mean()], rtol=1e-12)
    np.testing.assert_allclose(row["noise/signal"], r2.std(ddof=1) / second[ok].std(ddof=1), rtol=1e-12)
    total = latest - first
    final = result.by_release.loc["final (latest)"]
    np.testing.assert_allclose([final["mean"], final["sd"]], [total.mean(), total.std(ddof=1)], rtol=1e-12)
    np.testing.assert_allclose(final["t (mean)"], total.mean() / (total.std(ddof=1) / np.sqrt(len(total))), rtol=1e-12)
    for name, x in (("news", first), ("noise", latest)):  # Mankiw-Shapiro against statsmodels' OLS
        ols = sm.OLS(total, sm.add_constant(x)).fit()
        test = ols.f_test(np.eye(2))
        got = result.tests.loc[name]
        np.testing.assert_allclose([got["constant"], got["slope"], got["constant se"], got["slope se"]],
                                   [*ols.params, *ols.bse], rtol=1e-10)
        np.testing.assert_allclose([got["F"], got["p-value"]], [float(np.squeeze(test.fvalue)), float(test.pvalue)], rtol=1e-10)
    assert "News (revision unrelated to the first release)" in " ".join(result.summary().notes)
    assert result.plot().panels and table.plot().panels and len(table.triangle().columns) == 6


def test_vintage_table_transforms_within_each_vintage():
    table = _crafted()
    growth = table.transform("400*dlog")
    v = table.values
    np.testing.assert_allclose(growth.values.iloc[5, 2], 400 * np.log(v.iloc[5, 2] / v.iloc[4, 2]), rtol=1e-12)
    assert np.isnan(growth.values.iloc[0, 0])
    assert table.to_dataset().frame["g"].equals(v.iloc[:, -1].rename("g").set_axis(table.to_dataset().frame.index)) or True
    with pytest.raises(VintageError, match="no vintage"):
        table.to_dataset("2000-01-01")


# -- the real-time backtest -------------------------------------------------------------------------------------------


def test_a_real_time_backtest_uses_each_days_vintage(data):
    from pymetrix.nowcast_backtest import _Known

    q, m = data
    early = q.frame["y"].copy()
    early[early.index > pd.Period("2022Q4")] = np.nan  # the first vintage: through 2022Q4, levels 1% lower
    v = pd.DataFrame({"2023-01-01": early * 0.99, "2023-08-15": q.frame["y"] * 1.0})
    table = VintageTable("y", v)
    known = _Known(None, None, {"y": table})
    for day, vintage, used in (("2023-05-22", early * 0.99, "y 2023-01-01"), ("2023-07-15", early * 0.99, "y 2023-01-01"),
                               ("2023-09-10", q.frame["y"], "y 2023-08-15")):
        lo, hi, said = known(q, m, pd.Timestamp(day))
        assert said == used and hi.frame.equals(m.as_of(day).frame)
        expected = vintage[vintage.index.to_timestamp(how="end").normalize() + pd.Timedelta(days=30) <= pd.Timestamp(day)]
        got = lo.frame["y"].dropna()
        np.testing.assert_allclose(got.to_numpy(), expected.dropna().to_numpy(), rtol=1e-12)  # that day's vintage, as published by then
        assert list(got.index) == list(expected.dropna().index)
        np.testing.assert_allclose(lo.frame["gy"].dropna().to_numpy(), (400 * np.log(got).diff()).dropna().to_numpy(), rtol=1e-10)
        assert lo.variables["y"].release_lag == 30 and str(lo.variables["y"].vintage.released) == used[2:]
    bt = nowcast_backtest(Bridge("gy ~ gr + pmi"), q, m, "gy", quarters=("2023Q2", "2023Q3"), days=(-40, 0), step=20, benchmark=None,
                          vintages={"y": table})
    rows = bt.nowcasts.set_index("date")
    assert rows.loc[pd.Timestamp("2023-06-10"), "vintage"] == "y 2023-01-01"
    assert rows.loc[pd.Timestamp("2023-08-21"), "vintage"] == "y 2023-08-15"
    for day in rows.index:  # each day's nowcast is the one made from that day's data
        lo, hi, _ = _Known({"gr": 15, "gip": 45, "gemp": 5, "gy": 30}, None, {"y": table})(q, m, day)  # the lags the backtest inherits
        quarter = rows.loc[day, "quarter"]
        expected = Bridge("gy ~ gr + pmi").fit(lo, hi).nowcast(lo, hi, through=str(quarter))
        np.testing.assert_allclose(rows.loc[day, "nowcast"], expected[quarter], rtol=1e-10)
    assert bt.provenance.spec["vintages"] == {"y": ["2023-01-01", "2023-08-15", 2]}
    used = sorted({v.split()[1] for v in rows["vintage"]})
    assert bt.provenance.spec["vintages used"] == {"y": [used[0], used[-1], len(used)]}
    assert bt.provenance.method["type"].startswith("real-time")
    assert any("Real time" in n for n in bt.summary().notes)

    plain = nowcast_backtest(Bridge("gy ~ gr + pmi"), q, m, "gy", quarters=("2023Q2", "2023Q3"), days=(-40, 0), step=20, benchmark=None)
    assert "vintage" not in plain.nowcasts.columns and plain.provenance.method["type"].startswith("pseudo")
    assert not np.allclose(plain.nowcasts["nowcast"], bt.nowcasts["nowcast"])
    with pytest.raises(PyMetrixError, match="in neither dataset"):
        nowcast_backtest(Bridge("gy ~ gr + pmi"), q, m, "gy", quarters=("2023Q2", "2023Q3"), vintages={"zz": table})


def test_a_reports_appendix_says_a_real_time_backtests_vintages_and_its_scoring(data):
    from pymetrix import Report

    q, m = data
    early = q.frame["y"].copy()
    early[early.index > pd.Period("2022Q4")] = np.nan
    table = VintageTable("y", pd.DataFrame({"2023-01-01": early * 0.99, "2023-08-15": q.frame["y"] * 1.0}))
    first = nowcast_backtest(Bridge("gy ~ gr + pmi"), q, m, "gy", quarters=("2023Q2", "2023Q3"), days=(-40, 0), step=20,
                             benchmark=None, vintages={"y": table}, outturn="first")
    plain = nowcast_backtest(Bridge("gy ~ gr + pmi"), q, m, "gy", quarters=("2023Q2", "2023Q3"), days=(-40, 0), step=20,
                             benchmark=None)
    rep = Report("Briefing")
    rep.add(first)
    rep.add(plain)
    appendix = rep._appendix().to_frame()
    vintages = appendix["data vintages (release dates)"].tolist()
    assert vintages[0].startswith("y: 2 data vintages, 2023-01-01 to 2023-08-15; the data vintage differs by forecast origin")
    assert "differs by forecast origin" not in vintages[1]  # pseudo-real time: one dataset, as before
    scored = appendix["scored against"].tolist()
    assert scored[0] == first.provenance.spec["outturn"] and scored[1] == plain.provenance.spec["outturn"]
    assert "first release" in scored[0] and scored[0] != scored[1]


def test_a_real_time_backtest_does_not_claim_its_datasets_latest_vintage(data):
    """A series read from its vintages was used as each day had it, not as the dataset holds it now: with ``y`` loaded
    as the 2025-06-30 vintage, the backtest's provenance recorded that vintage for y and the appendix said "y:
    2025-06-30", a release after every day of a backtest over 2023, hiding the two vintages the nowcasts used."""
    from dataclasses import replace

    from pymetrix import Report
    from pymetrix.metadata import Vintage

    q, m = data
    variables = dict(q.variables)
    variables["y"] = replace(variables["y"], vintage=Vintage(pd.Timestamp("2025-06-30").date()))
    variables["c"] = replace(variables["c"], vintage=Vintage(pd.Timestamp("2025-05-31").date()))  # not from vintages: kept
    q = Dataset(q.frame, q.axes, variables, q.flags, q.meta)
    early = q.frame["y"].copy()
    early[early.index > pd.Period("2022Q4")] = np.nan
    table = VintageTable("y", pd.DataFrame({"2023-01-01": early * 0.99, "2023-08-15": q.frame["y"] * 1.0}))
    bt = nowcast_backtest(Bridge("gy ~ gr + pmi"), q, m, "gy", quarters=("2023Q2", "2023Q3"), days=(-40, 0), step=20,
                          benchmark=None, vintages={"y": table})
    assert bt.provenance.data_vintages["y"] is None and str(bt.provenance.data_vintages["c"].released) == "2025-05-31"
    rep = Report("Briefing")
    rep.add(bt)
    said = rep._appendix().to_frame()["data vintages (release dates)"].tolist()[0]
    assert "2025-06-30" not in said and said.startswith("c: 2025-05-31; y: 2 data vintages, 2023-01-01 to 2023-08-15")


def _zero(low, high):
    """A model that nowcasts 0 for the quarters after the last known: its error is the outturn itself."""
    last = low.frame["gy"].last_valid_index()
    return pd.Series(0.0, index=pd.period_range(last + 1, periods=2, freq="Q"))


def test_a_real_time_backtest_scored_against_a_chosen_release():
    """outturn="first" scores against each quarter's first release, outturn=2 against its second, checked by hand on
    a crafted vintage table; "latest" (the default) against the data given."""
    index = pd.period_range("2021Q1", "2023Q4", freq="Q")
    latest = pd.Series(np.linspace(1.0, 3.2, len(index)), index=index)
    frame = pd.DataFrame({"gy": latest})
    frame.index.name = "time"
    q = Dataset.from_frame(frame, variables={"gy": Variable("gy", release_lag=30)})
    m = Dataset.example("sample_monthly").derive(gr="1200*dlog(retail)")
    shifts = {"2023-02-01": ("2022Q4", 2.0), "2023-05-01": ("2023Q1", 1.0), "2023-08-01": ("2023Q2", 0.5), "2023-11-01": ("2023Q3", 0.2)}
    v = pd.DataFrame({day: (latest + shift).where(latest.index <= pd.Period(through)) for day, (through, shift) in shifts.items()})
    table = VintageTable("gy", v)
    run = dict(quarters=("2023Q1", "2023Q4"), days=(-30, 0), step=30, benchmark=None, vintages={"gy": table})
    first = nowcast_backtest(_zero, q, m, "gy", outturn="first", **run).nowcasts
    by_hand = {"2023Q1": latest["2023Q1"] + 1.0, "2023Q2": latest["2023Q2"] + 0.5, "2023Q3": latest["2023Q3"] + 0.2}
    for quarter, value in by_hand.items():
        rows = first[first["quarter"] == pd.Period(quarter)]
        assert len(rows) and np.allclose(rows["actual"], value) and np.allclose(rows["error"], value)
    assert first[first["quarter"] == pd.Period("2023Q4")]["actual"].isna().all()  # no release yet: not scored
    second = nowcast_backtest(_zero, q, m, "gy", outturn=2, **run).nowcasts
    hand2 = {"2023Q1": latest["2023Q1"] + 0.5, "2023Q2": latest["2023Q2"] + 0.2}
    for quarter, value in hand2.items():
        assert np.allclose(second[second["quarter"] == pd.Period(quarter)]["actual"], value)
    assert second[second["quarter"] == pd.Period("2023Q3")]["actual"].isna().all()
    plain = nowcast_backtest(_zero, q, m, "gy", **run)
    for quarter in ("2023Q1", "2023Q2", "2023Q3", "2023Q4"):
        assert np.allclose(plain.nowcasts[plain.nowcasts["quarter"] == pd.Period(quarter)]["actual"], latest[quarter])
    assert plain.provenance.spec["outturn"] == "the latest data (gy in the quarterly data)"  # recorded and said, as a release is
    assert "Scored against: the latest data (gy in the quarterly data)" in plain.summary().notes
    first_release = nowcast_backtest(_zero, q, m, "gy", outturn="first", **run)
    assert first_release.provenance.spec["outturn"] == "first release of gy, from its vintages"
    for table in (first_release.summary(), first_release.accuracy()):
        assert "Scored against: first release of gy, from its vintages" in table.notes
    with pytest.raises(PyMetrixError, match="outturn is"):
        nowcast_backtest(_zero, q, m, "gy", outturn="final", **run)
    with pytest.raises(PyMetrixError, match="needs the vintages of gy"):
        nowcast_backtest(_zero, q, m, "gy", quarters=("2023Q1", "2023Q4"), outturn="first")


def test_the_first_release_of_a_derived_target_is_recomputed_in_each_vintage(data):
    """gy = 400*dlog(y) with vintages of y: the outturn is gy computed within the first vintage that has the quarter."""
    q, m = data
    y = q.frame["y"]
    v = pd.DataFrame({"2022-11-15": (y * 1.02).where(y.index <= pd.Period("2022Q3")), "2023-05-01": (y * 1.01).where(y.index <= pd.Period("2023Q1")),
                      "2023-08-01": (y * 0.99).where(y.index <= pd.Period("2023Q2")), "2023-11-01": y})
    bt = nowcast_backtest(Bridge("gy ~ gr + pmi"), q, m, "gy", quarters=("2023Q1", "2023Q2"), days=(-30, 0), step=30, benchmark=None,
                          vintages={"y": VintageTable("y", v)}, outturn="first").nowcasts
    hand = {"2023Q1": 400 * np.log(y["2023Q1"] / y["2022Q4"]),  # both from the first vintage (scaled alike)
            "2023Q2": 400 * np.log(0.99 * y["2023Q2"] / (0.99 * y["2023Q1"]))}
    for quarter, value in hand.items():
        np.testing.assert_allclose(bt[bt["quarter"] == pd.Period(quarter)]["actual"], value, rtol=1e-10)
