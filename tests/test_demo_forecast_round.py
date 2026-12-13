"""The forecast round demo (pymetrix.demo("forecast_round")): Lab 3 on US data from the bundled FRED snapshot (us_macro,
ALFRED's vintage of 11 December 2026): a VAR in GDP growth, PCE inflation and the federal funds rate, the 2026Q3 round
with an illustrative judgement, the round four quarters earlier, the revisions and the scores against the outturns; the
numbers its windows show, every series' source, the opening chart, its script replayed in a fresh process, a project
reopened without trusting code, and the live version read through a stand-in for ALFRED."""

import json
import socket
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, demo

VINTAGE = "2026-12-11"
MONTHLY = ["dspic96", "pcepi", "tb3ms", "fedfunds"]
QUESTION = "Where are US growth and inflation heading over the next two years, and what does judgement add?"


@pytest.fixture
def offline(monkeypatch):
    def refuse(*args, **kwargs):
        raise OSError("no network in this test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture(scope="module")
def built():
    return demo("forecast_round")


def test_the_demo_builds_offline_with_the_numbers_it_shows(offline):
    s = demo("forecast_round")
    assert all(r.ok for r in s.history) and not s.dirty
    assert "RunCode" not in [type(r.command).__name__ for r in s.history]  # every step a dialog: no typed code
    assert {"data", "var", "fc", "forecast_round", "previous_round", "revisions", "scores", "outlook"} <= set(s.objects)
    var = s["var"]
    assert var.provenance.sample == ("1985Q1", "2019Q4") and np.abs(var.roots).max() == pytest.approx(0.9464, abs=1e-4)
    rnd, prev = s["forecast_round"], s["previous_round"]
    assert rnd.data_end == "2026Q3" and str(rnd.paths.index[0]) == "2026Q4" and str(rnd.paths.index[-1]) == "2028Q3"
    assert prev.data_end == "2025Q3" and str(prev.paths.index[0]) == "2025Q4"
    assert rnd.name == "2026Q3 round" and prev.name == "2025Q3 round"
    gy = rnd.path("gy")
    assert gy["2026Q4"] == pytest.approx(2.470, abs=1e-3)
    assert [round(a["change"], 2) for a in rnd.adjustments] == [-1.0, 0.5]
    assert [a["period"] for a in rnd.adjustments] == ["2027Q1", "2027Q2"]
    assert gy["2027Q1"] == pytest.approx(rnd.base["gy"]["2027Q1"] - 1.0) and gy["2027Q1"] == pytest.approx(2.028, abs=1e-3)
    assert all("Illustrative" in a["reason"] and "Source:" in a["reason"] for a in rnd.adjustments)
    assert rnd.path("pi")["2026Q4"] == pytest.approx(2.093, abs=1e-3) and rnd.path("r")["2028Q3"] == pytest.approx(3.645, abs=1e-3)
    revisions = s["revisions"].to_frame()
    assert revisions.loc["2026Q4", "gy revision"] == pytest.approx(-0.304, abs=1e-3)
    assert revisions.loc["2026Q4", "r revision"] == pytest.approx(-0.381, abs=1e-3)
    assert any(n.startswith("What changed: data") for n in s["revisions"].notes)
    scores = s["scores"].to_frame()
    assert list(scores["period"].unique()) == ["2025Q4", "2026Q1", "2026Q2", "2026Q3"]
    err = scores.groupby("variable")["error"]
    rmse = err.apply(lambda e: float(np.sqrt(np.mean(e ** 2))))
    assert (round(rmse["gy"], 2), round(rmse["pi"], 2), round(rmse["r"], 2)) == (1.73, 1.59, 0.53)
    assert round(err.mean()["pi"], 2) == 1.12 and round(err.mean()["r"], 2) == -0.52
    assert any(n.startswith("gy: 4 outturns") for n in s["scores"].notes)
    kinds = [i["kind"] for i in s.report_outline]  # the report, put together in the Report panel
    assert kinds.count("item") == 5 and {i.get("source") for i in s.report_outline} >= {"outlook", "revisions", "scores"}


def test_every_series_has_a_source(built):
    data = built["data"]
    for name in ("ly", "lc", "li", "gy", "pi", "r"):
        var = data.variables[name]
        assert var.label and var.units and var.source and f"vintage of {VINTAGE}" in var.source, name
    request = built["var"].provenance.vintage_request
    assert request["policy"] == "file" and request["source"].endswith("us_macro.parquet") and request["sha256"]


def test_its_opening_windows_ask_the_question_on_views_they_have(built):
    from pymetrix.demos import headline, needs, title
    from pymetrix.views import view_sections

    windows, note = headline("forecast_round")
    assert windows[-1] == ("outlook", "Figure") and ("forecast_round", "Judgement") in windows
    assert len(f"Demo forecast_round: {note}. History shows each step.") <= 130
    for obj, view in windows:
        assert view in [t for t, _ in view_sections(built[obj])]
    assert title("forecast_round") == "Forecast round" and {"RoundRevisions", "ScoreRound"} <= set(needs("forecast_round"))
    figure = dict(view_sections(built["outlook"]))["Figure"]
    assert figure.title == QUESTION and len(figure.panels) == 3
    assert "not a forecast by any institution" in figure.footnote and VINTAGE in figure.footnote


def test_its_script_reads_the_snapshot_as_a_file_and_replays(built, tmp_path):
    script = built.script()
    assert "data = Dataset.read(" in script and "us_macro.parquet" in script and "Dataset.example" not in script
    assert "VAR(['gy', 'pi', 'r'], lags=2).fit(data, span=('1985Q1', '2019Q4'))" in script
    assert "forecast_round.adjust('gy', {'2027Q1': -1.0, '2027Q2': 0.5}" in script
    assert "revisions = forecast_round.compare(previous_round)" in script and "scores = previous_round.score(data)" in script
    path = tmp_path / "round.py"
    path.write_text(script + "\nimport json\nprint(json.dumps({'gy': [float(v) for v in forecast_round.path('gy')], "
                             "'scores': [float(v) for v in scores.to_frame()['error']]}))\n", encoding="utf-8")
    run = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-2000:]
    out = json.loads(run.stdout.strip().splitlines()[-1])
    assert np.allclose(out["gy"], built["forecast_round"].path("gy"))
    assert np.allclose(out["scores"], built["scores"].to_frame()["error"].astype(float))


def test_it_saves_and_reopens_without_trusting_code(built, tmp_path, monkeypatch, tmp_path_factory):
    from pymetrix.commands import load_project, save_project
    from pymetrix.commands.project import outside_reads, project_code

    path = save_project(built, tmp_path / "round.pymx")
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path_factory.mktemp("another_user")))
    info = project_code(path)
    assert not info.steps and not info.needs_trust
    reopened = load_project(path)
    reopened.compute()
    assert outside_reads(reopened) == [] and all(r.ok for r in reopened.history)
    assert np.allclose(reopened["forecast_round"].paths["gy"], built["forecast_round"].paths["gy"])
    assert reopened.script() == built.script() and reopened.report_outline == built.report_outline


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
        body = f"observation_date,{sid}_{day.replace('-', '')[:6]}09\n" + "".join(f"{d},{v!r}\n" for d, v in zip(dates, values))
        return body.encode()

    monkeypatch.setattr(connectors, "_get", get)
    return asked


def test_the_live_version_reads_alfred_with_the_same_results(alfred, built):
    s = demo("forecast_round", live=True)
    assert all(r.ok for r in s.history), [str(getattr(r, "error", "")) for r in s.history if not r.ok]
    assert len(alfred) == 9 and all(f"vintage_date={VINTAGE}" in a for a in alfred)
    assert np.allclose(s["var"].params.values, built["var"].params.values)
    assert np.allclose(s["forecast_round"].paths["gy"], built["forecast_round"].paths["gy"])


def test_a_round_compares_and_scores_in_the_session():
    from pymetrix import ForecastRound
    from pymetrix.errors import DataError

    idx = pd.period_range("2024Q1", periods=4, freq="Q")
    data = Dataset.from_frame(pd.DataFrame({"y": [1.0, 2.0, 3.0, np.nan]}, index=idx))
    old = ForecastRound("old", pd.DataFrame({"y": [1.5, 2.5, 2.0]}, index=idx[1:]), data_end="2024Q1")
    new = ForecastRound("new", pd.DataFrame({"y": [3.5, 4.0]}, index=idx[2:]), data_end="2024Q2").adjust("y", {"2024Q4": 1.0}, "why")
    table = new.compare(old).to_frame()
    assert table.loc["2024Q3", "y revision"] == pytest.approx(1.0) and table.loc["2024Q4", "y revision"] == pytest.approx(3.0)
    scores = old.score(data).to_frame()
    assert list(scores["horizon"]) == [1, 2] and list(scores["error"]) == pytest.approx([0.5, 0.5])
    with pytest.raises(DataError):
        new.score(data.select(span=(None, "2024Q2")))
