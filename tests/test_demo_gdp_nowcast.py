"""The GDP nowcast demo (pymetrix.demo("gdp_nowcast")): built offline from the bundled FRED and ALFRED snapshots, with
the numbers its windows show, the vintages checked against the snapshots, and its live version built from a stand-in
for FRED's download and ALFRED's API."""

import importlib
import socket
import warnings

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, demo

IDS = ["payems", "indpro", "rsafs", "houst", "pcec96"]
DFM_NOWCAST = 1.360  # the factor model's nowcast of 2025Q2 on the eve
demos = importlib.import_module("pymetrix.demos")  # the module (pymetrix.demos is also the function)


@pytest.fixture
def offline(monkeypatch):
    def refuse(*args, **kwargs):
        raise OSError("no network in this test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture(scope="module")
def built():
    """The demo, built once for the tests that only read it (it estimates, tracks and backtests: some seconds)."""
    return demo("gdp_nowcast")


def _archive():
    from pymetrix.vintage_files import read_vintage_file

    return read_vintage_file(demos.us_vintages_file())


def test_the_snapshots_are_the_connectors_reads_and_the_vintages_hold_them():
    monthly, gdp = Dataset.example("us_activity"), Dataset.example("us_gdp")
    assert monthly.names == IDS and gdp.names == ["gdpc1"]
    assert monthly.frame.index.freqstr.startswith("M") and gdp.frame.index.freqstr.startswith("Q")
    assert str(monthly.frame.index[0]) == "1999-01" and str(gdp.frame.index[0]) == "1999Q1"
    assert str(gdp.frame["gdpc1"].last_valid_index()) == "2025Q2"  # the advance estimate, out that day
    assert str(monthly.frame["pcec96"].first_valid_index()) == "2007-01"  # real PCE by month, since BEA's 2023 update
    assert str(monthly.frame["payems"].last_valid_index()) == "2025-06" and str(monthly.frame["pcec96"].last_valid_index()) == "2025-05"
    for data in (monthly, gdp):
        assert data.meta.extra["vintage"] == "2025-07-30" and data.meta.extra["tracked"] == "2025Q2"
        assert "public domain" in data.meta.license and "FRED" in data.meta.license
        assert all(v.source_key == v.label and "ALFRED vintage as of 2025-07-30" in v.source for v in data.variables.values())
    archive = _archive()
    assert sorted(archive) == sorted([*IDS, "gdpc1"])
    assert str(archive["gdpc1"].vintage_dates[-1].date()) == "2025-07-30" and str(archive["payems"].vintage_dates[0].date()) == "2021-05-07"
    for data in (monthly, gdp):  # the vintage file, as of the day, is the snapshot
        known = archive.as_of("2025-07-30", series=data.names).frame[data.names].reindex(data.frame.index)
        assert np.allclose(known.to_numpy(float), data.frame.to_numpy(float), equal_nan=True)
    first = archive["gdpc1"].values.loc[pd.Period("2025Q1", "Q")].dropna()  # 2025Q1's GDP: its first estimate, then revisions
    assert str(first.index[0].date()) == "2025-04-30" and first.iloc[0] == pytest.approx(23526.085)


def test_the_demo_builds_offline_with_the_numbers_it_shows(offline):
    s = demo("gdp_nowcast")
    assert all(r.ok for r in s.history) and not s.dirty
    assert "RunCode" not in [type(r.command).__name__ for r in s.history]  # no typed code: an untrusted project replays it all
    tracking = s["tracking"]
    path = tracking.path
    assert str(path.index[0]) == "2025-03-31" and str(path.index[-1]) == "2025-07-18"  # to the last release before the figure
    assert path["nowcast"].iloc[0] == pytest.approx(2.139, abs=1e-3) and path["nowcast"].iloc[-1] == pytest.approx(1.865, abs=1e-3)
    assert tracking.actual == pytest.approx(2.925, abs=1e-3)  # the advance estimate: 3.0% at BEA's compound annual rate
    by = tracking.contributions().sum()  # by release, named by source
    assert by["Payrolls (BLS)"] == pytest.approx(2.290, abs=1e-3) and by["Retail sales (Census)"] == pytest.approx(-2.112, abs=1e-3)
    assert by["Real consumption (BEA)"] == pytest.approx(-0.466, abs=1e-3)
    assert by.sum() == pytest.approx(path["nowcast"].iloc[-1] - path["nowcast"].iloc[0], abs=1e-9)  # the parts add up
    free = tracking.shapley.groupby("group")[["shapley", "ordered"]].sum()  # same-day releases, filled by a VAR: order matters
    ip, retail = free.loc["Industrial production (Fed)"], free.loc["Retail sales (Census)"]
    assert ip["shapley"] == pytest.approx(0.007, abs=1e-3) and ip["ordered"] == pytest.approx(-0.176, abs=1e-3)
    assert retail["shapley"] == pytest.approx(-2.112, abs=1e-3) and retail["ordered"] == pytest.approx(-1.902, abs=1e-3)
    assert free["shapley"].sum() == pytest.approx(free["ordered"].sum(), abs=1e-9)  # the same change, split differently
    assert tracking.label == "What moved the US GDP nowcast for 2025Q2?" and tracking.axis == "Real GDP growth, % a year (400 x log change)"
    assert s["bridge"].spec.formula.endswith("+ payrolls*consumption") and s["bridge"].spec.fill == "var"
    assert "*" not in s["linear_bridge"].spec.formula and s["linear_bridge"].spec.fill == "ar"
    band = s["nowcast_bands"]  # from the backtest's errors 24 days after the quarter (the nearest to the eve's 29)
    assert band.bands == "past errors" and band.coverage == 0.8 and "at +24 days" in band.bands_text()
    row = band.to_frame().loc[pd.Period("2025Q2", "Q")]
    assert row["forecast"] == pytest.approx(1.812, abs=1e-3) and row["lower"] == pytest.approx(-1.813, abs=1e-3)
    assert row["upper"] == pytest.approx(4.171, abs=1e-3) and row["lower"] < tracking.actual < row["upper"]
    dfm = s["dfm"].nowcast_density("gy").to_frame().loc[pd.Period("2025Q2", "Q")]
    assert dfm["forecast"] == pytest.approx(DFM_NOWCAST, abs=1e-3) and dfm["lower"] < tracking.actual < dfm["upper"]
    errors = s["nowcast_bt"].errors(0)  # on the day each quarter ends
    assert len(errors) == 13 and str(errors.index[0]) == "2022Q1" and str(errors.index[-1]) == "2025Q1"
    assert np.sqrt((errors ** 2).mean()) == pytest.approx(1.980, abs=1e-3)
    assert np.sqrt((s["linear_bt"].errors(0) ** 2).mean()) == pytest.approx(2.469, abs=1e-3)  # the linear bridge equation
    late = {n: np.sqrt((s[n].errors(24) ** 2).mean()) for n in ("nowcast_bt", "linear_bt")}  # the last day before every release
    assert late["nowcast_bt"] == pytest.approx(1.425, abs=1e-3) and late["linear_bt"] == pytest.approx(2.809, abs=1e-3)
    assert "exploratory" in s["nowcast_bt"].label and "13 quarters at each horizon" in s["nowcast_bt"].plot().footnote


def test_the_tracking_uses_each_days_vintage_and_actual_release_day(built):
    tracking, archive = built["tracking"], _archive()
    payrolls = tracking.news[tracking.news["series"] == "payrolls"]
    payrolls = payrolls.set_index(payrolls["period"].astype(str))
    april, june = pd.Period("2025-04", "M"), pd.Period("2025-06", "M")
    first = archive["payems"].as_of("2025-05-02")  # April's payrolls as first published, on 2 May
    assert str(payrolls.loc["2025-04", "date"]) == "2025-05-02"
    assert payrolls.loc["2025-04", "observed"] == pytest.approx(100 * np.log(first[april] / first[april - 1]), abs=1e-9)
    assert payrolls.loc["2025-04", "observed"] == pytest.approx(0.1110, abs=1e-4)  # not 0.0992, as revised by 30 July
    assert str(payrolls.loc["2025-06", "date"]) == "2025-07-03"  # ALFRED's day, the day before the holiday
    assert str(archive["payems"].values.loc[june].first_valid_index().date()) == "2025-07-03"
    days = {str(d) for d in tracking.path.index[1:]}  # every day of the path is a first release of some figure
    firsts = {str(d.date()) for name in archive for d in archive[name].first_release_dates().dropna()}
    assert days <= firsts
    assert tracking.provenance.spec["vintages"] == sorted([*IDS, "gdpc1"])


def test_the_backtest_is_real_time_and_scored_before_the_first_release(built):
    archive = _archive()
    firsts = archive["gdpc1"].first_release_dates()
    for name in ("nowcast_bt", "linear_bt"):
        nowcasts = built[name].nowcasts
        assert nowcasts.groupby("days")["nowcast"].count().eq(13).all()  # each quarter at every horizon, -84 to +24
        released = nowcasts["quarter"].map(lambda q: firsts[q])
        assert (pd.to_datetime(nowcasts["date"]) < released).all()  # every nowcast before its quarter's figure is out
    nowcasts = built["nowcast_bt"].nowcasts
    row = nowcasts[(nowcasts["quarter"].astype(str) == "2024Q2") & (nowcasts["days"] == 24)].iloc[0]
    assert str(pd.Timestamp(row["date"]).date()) == "2024-07-24"  # the day before 2024Q2's first release, 25 July
    assert "gdpc1 2024-06-27" in row["vintage"] and "payems 2024-07-05" in row["vintage"]  # each day: the vintages by then
    gdp = archive["gdpc1"].values[pd.Timestamp("2024-07-25")]  # 2024Q2's first release, beside 2024Q1 as it then stood
    q = pd.Period("2024Q2", "Q")
    assert row["actual"] == pytest.approx(400 * np.log(gdp[q] / gdp[q - 1]), abs=1e-9)
    assert row["actual"] == pytest.approx(2.802, abs=1e-3)  # BEA's 2.8% (since revised up)
    errors = built["linear_bt"].errors(0)  # the largest misses: GDP's first estimates fell in early 2022 as payrolls boomed
    assert errors.abs().idxmax() == pd.Period("2022Q1", "Q") and errors[pd.Period("2022Q1", "Q")] == pytest.approx(-6.814, abs=1e-3)
    assert built["nowcast_bt"].errors(0)[pd.Period("2022Q1", "Q")] == pytest.approx(-5.752, abs=1e-3)  # damped somewhat


def test_its_script_reads_the_snapshots_as_files(built):
    script = built.script()
    assert "monthly = Dataset.read(" in script and "us_activity.parquet" in script and "us_gdp.parquet" in script
    assert "Dataset.example" not in script
    assert "vintages = read_vintage_file(" in script and "us_nowcast_vintages.csv" in script
    assert "calendar = ReleaseCalendar.from_vintages(vintages, releases={'Payrolls (BLS)': ['payems']" in script
    assert "monthly_eve = monthly.as_of('2025-07-29', calendar=calendar)" in script
    assert "shapley=True" in script and "vintages=vintages, outturn='first'" in script
    assert "label='What moved the US GDP nowcast for 2025Q2?'" in script
    assert ("nowcast_bands = bridge.nowcast_density(quarterly_eve, monthly_eve, coverage=0.8).with_past_errors(nowcast_bt, days=29)"
            in script)


def test_its_headline_is_the_waterfall_on_views_they_have(built):
    from pymetrix.demos import headline
    from pymetrix.views import view_sections

    windows = headline("gdp_nowcast")[0]
    assert windows[-1] == ("tracking", "Waterfall")  # on top
    for obj, view in windows:
        assert view in [t for t, _ in view_sections(built[obj])]
    figure = built["tracking"].plot_waterfall()
    assert figure.title == "What moved the US GDP nowcast for 2025Q2?"
    assert figure.panels[0].xlabel == "Real GDP growth, % a year (400 x log change)"


@pytest.fixture
def fred(monkeypatch, offline):
    """FRED's download and ALFRED's API, stood in for by the snapshots and the vintage file."""
    from pymetrix import vintages
    from pymetrix.ext import connectors

    archive = _archive()
    asked = []

    def get(url):  # with the key, fred:// asks FRED's web service (ALFRED's day for a vintage); without, the download
        import json
        import urllib.parse

        asked.append(url)
        query = dict(urllib.parse.parse_qsl(url.split("?", 1)[1]))
        sid = query.get("id") or query["series_id"]
        if url.split("?")[0].endswith("/fred/series"):
            return json.dumps({"seriess": [{"id": sid, "title": sid, "units": "", "frequency": ""}]}).encode()
        day = query.get("vintage_date") or query.get("realtime_start")
        assert day == "2025-07-30" and ("alfredgraph.csv" in url or query.get("realtime_end") == day)
        data = Dataset.example("us_gdp" if sid == "GDPC1" else "us_activity")
        values = data.frame[sid.lower()].dropna()
        dates = values.index.to_timestamp().strftime("%Y-%m-%d")
        if "alfredgraph.csv" not in url:
            rows = [{"date": d, "value": f"{v:.10g}"} for d, v in zip(dates, values)]
            return json.dumps({"count": len(rows), "observations": rows}).encode()
        body = f"observation_date,{sid}_{day.replace('-', '')}\n" + "".join(f"{d},{v:.10g}\n" for d, v in zip(dates, values))
        return body.encode()

    def observations(sid, window, key):  # ALFRED's API: each value with the real-time period it held
        asked.append(f"alfred api {sid}")
        table = archive[sid.lower()].values
        days = list(table.columns)
        rows = []
        for period, values in table.iterrows():
            date = period.to_timestamp().strftime("%Y-%m-%d")
            run = None
            for k, (day, value) in enumerate(values.items()):
                if np.isnan(value) or (run is not None and run[1] == value):
                    continue
                if run is not None:
                    rows.append({"date": date, "realtime_start": run[0], "realtime_end": str((day - pd.Timedelta(days=1)).date()), "value": str(run[1])})
                run = (str(day.date()), value)
            if run is not None:
                rows.append({"date": date, "realtime_start": run[0], "realtime_end": vintages.LATEST, "value": str(run[1])})
        return rows

    monkeypatch.setattr(connectors, "_get", get)
    monkeypatch.setattr(vintages, "_observations", observations)
    monkeypatch.setattr(vintages, "_cache_on", lambda cache: False)
    monkeypatch.setenv("FRED_API_KEY", "a stand-in key")
    return asked


def test_the_live_version_reads_fred_and_alfred_with_the_same_results(fred, built):
    s = demo("gdp_nowcast", live=True)
    assert all(r.ok for r in s.history), [str(getattr(r, "error", "")) for r in s.history if not r.ok]
    assert sum("/series/observations?" in a and "realtime_start=2025-07-30" in a for a in fred) == 6  # by the key
    assert not any("graph.csv" in a for a in fred)  # never the anonymous download when there is a key
    assert sorted(a for a in fred if a.startswith("alfred api")) == sorted(f"alfred api {i.upper()}" for i in [*IDS, "gdpc1"])
    for name in ("monthly", "quarterly"):
        a, b = s[name].frame, built[name].frame
        assert np.allclose(a[b.columns].to_numpy(float), b.to_numpy(float), equal_nan=True)
    assert np.allclose(s["tracking"].path["nowcast"], built["tracking"].path["nowcast"])
    assert s["dfm"].nowcast_density("gy").forecast.iloc[0] == pytest.approx(built["dfm"].nowcast_density("gy").forecast.iloc[0], abs=1e-6)
    assert np.allclose(s["nowcast_bt"].errors(0), built["nowcast_bt"].errors(0))
    assert np.allclose(s["nowcast_bands"].interval(), built["nowcast_bands"].interval())
    script = s.script()
    assert "read_vintages(series='GDPC1'" in script or "read_vintages('GDPC1'" in script
    assert "a stand-in key" not in script


def test_every_demo_reads_live_and_two_take_countries():
    import inspect

    from pymetrix.demos import demo as build

    assert "live" in build.__kwdefaults__ and "live=True)" not in inspect.getsource(build).split('"""')[-1]  # none refuses it
    with pytest.raises(Exception, match="only the capital_inflows and debt_sustainability demos take countries"):
        demo("gdp_nowcast", countries=["USA"])


def test_it_saves_and_reopens_as_a_project_without_trusting_code(built, tmp_path, monkeypatch):
    from zipfile import ZipFile

    from pymetrix.commands import load_project, save_project

    path = save_project(built, tmp_path / "gdp_nowcast.pymx")
    assert {"data/monthly.parquet", "data/quarterly.parquet", "opened/0.pymxr"} <= set(ZipFile(path).namelist())  # its inputs
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "someone else"))  # opened by another user, who trusts no code
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        reopened = load_project(path, trust=False)
    assert not [w for w in caught if "not trusted" in str(w.message)]  # no step is held back as untrusted typed code
    reopened.compute()  # a step slow enough is left to compute when asked (deferred), however long it took here
    assert np.allclose(reopened["dfm"].nowcast_density("gy").forecast, built["dfm"].nowcast_density("gy").forecast)
    assert reopened.script() == built.script()
    assert np.allclose(reopened["tracking"].path["nowcast"], built["tracking"].path["nowcast"])
    assert np.allclose(reopened["nowcast_bt"].errors(0), built["nowcast_bt"].errors(0))
    assert np.allclose(reopened["nowcast_bands"].interval(), built["nowcast_bands"].interval())
