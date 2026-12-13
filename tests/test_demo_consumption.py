"""The consumption demo (pymetrix.demo("consumption")): Lecture 1's consumption function on US data from the bundled
FRED snapshot (us_macro, ALFRED's vintage of 11 December 2026): the snapshot as the connector reads it, the numbers its
windows show (the propensities to consume and the static fit's Durbin-Watson), every series' source, the opening chart,
its script replayed in a fresh process, a project reopened without trusting code, and the live version read through a
stand-in for ALFRED."""

import json
import socket
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, demo

VINTAGE = "2026-12-11"
QUARTERLY = ["pcecc96", "gdpc1", "gpdic1", "tnwbshno", "gdppot"]
MONTHLY = ["dspic96", "pcepi", "tb3ms", "fedfunds"]  # averaged to quarters
SHORT_RUN, LONG_RUN, WEALTH, DW = 0.2348, 0.7319, 0.0275, 0.2425  # ecm's MPCs at the means; static's Durbin-Watson


@pytest.fixture
def offline(monkeypatch):
    def refuse(*args, **kwargs):
        raise OSError("no network in this test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture(scope="module")
def built():
    return demo("consumption")


def test_the_snapshot_is_the_connectors_read_at_one_vintage():
    data = Dataset.example("us_macro")
    assert data.names == QUARTERLY + MONTHLY and data.frame.index.freqstr.startswith("Q")
    assert (str(data.frame.index[0]), str(data.frame.index[-1])) == ("1960Q1", "2026Q3") and not data.frame.isna().any().any()
    extra = data.meta.extra
    assert extra["vintage"] == VINTAGE and extra["start"] == "1960Q1" and extra["end"] == "2026Q3"
    assert extra["monthly_to_quarterly"] == {m: "mean" for m in MONTHLY}
    assert [r.split("?")[0] for r in extra["reads"]] == ["fred://PCECC96,GDPC1,GPDIC1,TNWBSHNO,GDPPOT", "fred://DSPIC96,PCEPI,TB3MS,FEDFUNDS"]
    assert all(f"vintage={VINTAGE}" in r for r in extra["reads"])
    assert "public domain" in data.meta.license and "FRED" in data.meta.license
    for name, var in data.variables.items():  # each as the connector names it, with its vintage
        assert var.source_key == var.label == name.upper() and f"ALFRED vintage as of {VINTAGE}" in var.source
    frame = data.frame
    assert frame.loc[pd.Period("2026Q3", "Q"), "pcecc96"] == pytest.approx(16960.654)  # as published by the vintage
    first = pd.Period("1960Q1", "Q")  # the monthly series: the average of the quarter's three months as ALFRED gives them
    assert frame.loc[first, "tb3ms"] == pytest.approx((4.35 + 3.96 + 3.31) / 3)
    assert frame.loc[first, "dspic96"] == pytest.approx((2404.9 + 2405.3 + 2408.1) / 3)


def test_the_demo_builds_offline_with_the_numbers_it_shows(offline):
    from pymetrix.demos import mpcs

    s = demo("consumption")
    assert all(r.ok for r in s.history) and not s.dirty
    assert "RunCode" not in [type(r.command).__name__ for r in s.history]  # every step a dialog: no typed code
    assert {"data", "static", "dynamic"} <= set(s.objects)  # the names the lessons and the app's tests use
    assert s["static"].params.names == ("const", "y") and s["dynamic"].params.names == ("const", "y", "c[-1]")
    for fit in ("static", "dynamic", "ecm"):  # fitted before the pandemic
        assert s[fit].provenance.sample[1] == "2019Q4"
    assert s["static"].stats["durbin_watson"] == pytest.approx(DW, abs=1e-3)  # far below 2: serial correlation
    m = mpcs(s["ecm"], s["data"])
    assert (m["short"], m["long"], m["wealth"]) == pytest.approx((SHORT_RUN, LONG_RUN, WEALTH), abs=1e-3)
    assert 0 < m["short"] < m["long"] < 1 and 0 < m["wealth"] < 0.1  # economically sensible: spent over time, in part
    assert 0 < m["adjustment"] < 1 and m["c_over_y"] == pytest.approx(0.885, abs=1e-3)
    p = dict(zip(s["dynamic"].params.names, s["dynamic"].params.values))
    assert 0 < p["y"] * m["c_over_y"] < p["y"] / (1 - p["c[-1]"]) * m["c_over_y"] < 1  # the dynamic fit's: 0.07 and 0.90
    for test in ("serial_correlation", "heteroskedasticity", "stability"):  # the static fit fails all three
        assert s[test].p_value < 0.01
    mpc = s["data"].frame["mpc"]
    assert mpc[pd.Period("1999Q4", "Q")] > 0.3 and mpc[pd.Period("2007Q4", "Q")] < 0.1  # before and after the 2001 rebates
    forecast = s["forecast"].to_frame()
    assert str(forecast.index[0]) == "2020Q1" and str(forecast.index[-1]) == "2026Q3"
    gap = forecast["actual"] - forecast["forecast"]
    assert gap[pd.Period("2020Q2", "Q")] < forecast["lower"][pd.Period("2020Q2", "Q")] - forecast["forecast"][pd.Period("2020Q2", "Q")]
    inside = (forecast["actual"] >= forecast["lower"]) & (forecast["actual"] <= forecast["upper"])
    assert not inside.loc[:"2021Q1"].any() and inside.loc["2021Q2":].all()  # below the band through 2021Q1, inside since
    before, after = mpc.loc[:"2001Q2"].mean(), mpc.loc["2001Q3":"2019Q4"].mean()  # the docstring's 0.34 and 0.05
    assert (round(before, 2), round(after, 2)) == (0.34, 0.05)


def test_every_series_has_a_source(built):
    data = built["data"]
    for name in ("c", "y", "w", "r", "mpc", "mpc_se"):
        var = data.variables[name]
        assert var.label and var.units and var.source, name
    assert "TNWBSHNO" in data.variables["w"].source and "PCEPI" in data.variables["w"].source
    assert all(f"vintage of {VINTAGE}" in data.variables[n].source for n in ("c", "y", "w", "r"))
    for fit in ("static", "dynamic", "ecm", "rolling"):  # the file each fit read, by its fingerprint
        request = built[fit].provenance.vintage_request if fit != "rolling" else None
        if request is not None:
            assert request["policy"] == "file" and request["source"].endswith("us_macro.parquet") and request["sha256"]


def test_its_opening_windows_ask_the_question_on_views_they_have(built):
    from pymetrix.demos import headline, mpcs, needs, title
    from pymetrix.views import view_sections

    windows, note = headline("consumption")
    assert windows[-1] == ("extra_dollar", "Figure")  # on top
    assert len(f"Demo consumption: {note}. History shows each step.") <= 130  # whole in the status bar at 1366 pixels
    for obj, view in windows:
        assert view in [t for t, _ in view_sections(built[obj])]
    assert title("consumption") == "Consumption function" and {"FitRolling", "Forecast", "RunTest"} <= set(needs("consumption"))
    figure = dict(view_sections(built["extra_dollar"]))["Figure"]
    assert figure.title == "How much of an extra dollar of income do US households spend?"
    m = mpcs(built["ecm"], built["data"])
    assert f"MPCs {m['short']:.2f} (short run) and {m['long']:.2f} (long run)" in figure.footnote
    assert "mean ratio of consumption to income" in figure.footnote and "Aggregate data" in figure.footnote
    assert [round(v, 2) for v, _ in figure.reference][:2] == [round(m["long"], 2), round(m["short"], 2)]


def test_its_script_reads_the_snapshot_as_a_file_and_replays(built, tmp_path):
    script = built.script()
    assert "data = Dataset.read(" in script and "us_macro.parquet" in script and "Dataset.example" not in script
    assert "static.test('breusch_godfrey', lags=4)" in script and "static.test('cusum')" in script
    assert "fit_rolling(data, 40" in script and "data.with_series(mpc=rolling.params['d(dspic96)'])" in script
    path = tmp_path / "consumption.py"
    path.write_text(script + "\nimport json\nprint(json.dumps({'ecm': [float(v) for v in ecm.params.values], "
                             "'dw': float(static.stats['durbin_watson'])}))\n", encoding="utf-8")
    run = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-2000:]
    out = json.loads(run.stdout.strip().splitlines()[-1])
    assert np.allclose(out["ecm"], built["ecm"].params.values) and out["dw"] == pytest.approx(DW, abs=1e-3)


def test_it_saves_and_reopens_without_trusting_code(built, tmp_path, monkeypatch, tmp_path_factory):
    from zipfile import ZipFile

    from pymetrix.commands import load_project, save_project
    from pymetrix.commands.project import outside_reads, project_code

    path = save_project(built, tmp_path / "consumption.pymx")
    assert "data/data.parquet" in set(ZipFile(path).namelist())  # its input, kept
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path_factory.mktemp("another_user")))  # one who trusts nothing yet
    info = project_code(path)
    assert not info.steps and not info.needs_trust
    reopened = load_project(path)
    reopened.compute()
    assert outside_reads(reopened) == [] and all(r.ok for r in reopened.history)
    assert np.allclose(reopened["ecm"].params.values, built["ecm"].params.values)
    assert reopened.script() == built.script()


@pytest.fixture
def alfred(monkeypatch, offline):
    """ALFRED's downloads, stood in for by the snapshot: each monthly series' three months the quarter's average."""
    from pymetrix.ext import connectors

    snapshot = Dataset.example("us_macro").frame
    asked = []

    def get(url):
        asked.append(url)
        sid = url.split("id=")[1].split("&")[0]
        day = url.split("vintage_date=")[1].split("&")[0]
        values = snapshot[sid.lower()]
        if sid.lower() in MONTHLY:
            values = pd.Series(np.repeat(values.to_numpy(), 3), index=pd.period_range("1960-01", periods=3 * len(values), freq="M"))
        dates = values.index.to_timestamp().strftime("%Y-%m-%d")
        # named by the last release before the day asked for, as ALFRED does when the series was not released that day
        body = f"observation_date,{sid}_{day.replace('-', '')[:6]}09\n" + "".join(f"{d},{v!r}\n" for d, v in zip(dates, values))
        return body.encode()

    monkeypatch.setattr(connectors, "_get", get)
    return asked


def test_the_live_version_reads_alfred_with_the_same_results(alfred, built):
    s = demo("consumption", live=True)
    assert all(r.ok for r in s.history), [str(getattr(r, "error", "")) for r in s.history if not r.ok]
    assert "RunCode" not in [type(r.command).__name__ for r in s.history]
    assert len(alfred) == 9 and all("alfredgraph.csv" in a and f"vintage_date={VINTAGE}" in a for a in alfred)
    a, b = s["data"].frame, built["data"].frame
    assert np.allclose(a[b.columns].to_numpy(float), b.to_numpy(float), equal_nan=True)
    assert np.allclose(s["ecm"].params.values, built["ecm"].params.values)
    assert "fred://PCECC96,GDPC1,GPDIC1,TNWBSHNO,GDPPOT" in s.script() or "'PCECC96,GDPC1,GPDIC1,TNWBSHNO,GDPPOT'" in s.script()
