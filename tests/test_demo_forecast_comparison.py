"""The forecast comparison demo (pymetrix.demo("forecast_comparison")): the forecasting course's labs F1-F4 in miniature
on US data from the bundled FRED snapshot (us_macro, ALFRED's vintage of 11 December 2026). Four rival forecasts of PCE
inflation one quarter ahead, backtested on an expanding window over 2000Q1-2019Q4; Diebold-Mariano and Clark-West; an
equal-weight combination; the densities' tests. The numbers its docstring, the instructor walkthrough
(docs/teaching-forecasting.md) and the pymetrix.org story state; its needs, title and opening windows; and (slow) its
script replayed in a fresh process, a project reopened without trusting code, and the live version read through a
stand-in for ALFRED."""

import ast
import inspect
import json
import socket
import subprocess
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, demo

VINTAGE = "2026-12-11"
ROOT = Path(__file__).resolve().parents[1]
BACKTESTS = ("bt_mean", "bt_ar", "bt_pc", "bt_ets")
RMSE = {"bt_mean": 1.69, "bt_ar": 1.66, "bt_pc": 1.68, "bt_ets": 1.70, "combination": 1.63}  # to 2 decimals, as stated
P_VALUES = {"dm_mean_ar": 0.85, "cw_mean_ar": 0.023, "cw_ar_pc": 0.60, "dm_ets_ar": 0.60, "dm_combination_ar": 0.42}


def _refuse(*args, **kwargs):
    raise OSError("no network in this test")


@pytest.fixture(scope="module")
def built():
    """The demo, built once with the network refused: it reads only the snapshot installed with pymetrix."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(socket.socket, "connect", _refuse)
        mp.setattr(socket, "create_connection", _refuse)
        return demo("forecast_comparison")


def _row(table):
    return table.to_frame().iloc[0]


def test_the_demo_builds_offline_with_the_numbers_it_states(built):
    s = built
    assert all(r.ok for r in s.history) and not s.dirty
    assert "RunCode" not in [type(r.command).__name__ for r in s.history]  # every step a dialog: no typed code
    assert {"data", "mean", "ar", "pc", "ets", *BACKTESTS, "combination", *P_VALUES} <= set(s.objects)
    for name in ("mean", "ar", "pc"):
        assert s[name].provenance.sample == ("1985Q1", "1999Q4")  # the first origin's sample
    assert s["pc"].params.names[-1] == "gap[-1]" and len(s["ar"].params.names) == 5  # a constant and four lags
    for name in (*BACKTESTS, "combination"):
        e = s[name].errors
        assert len(e) == 80 and set(e["horizon"]) == {1}, name  # 80 forecasts one quarter ahead
        assert str(e["target"].iloc[0]) == "2000Q1" and str(e["target"].iloc[-1]) == "2019Q4", name
        assert round(float(_row(s[name].accuracy())["RMSE"]), 2) == RMSE[name], name
    assert min(RMSE, key=RMSE.get) == "combination"  # the lowest RMSE ...
    logs = {n: float(_row(s[n].density_accuracy())["log score"]) for n in RMSE}
    assert max(logs, key=logs.get) == "combination" and round(logs["combination"], 2) == -1.95  # ... and the best log score
    assert round(float(_row(s["bt_mean"].accuracy())["mean error"]), 2) == -0.61  # the prevailing mean is biased
    assert s["combination"].weights is not None and np.allclose(s["combination"].weights_table().to_frame().to_numpy(float), 0.25)
    for name, p in P_VALUES.items():
        assert round(float(s[name].p_value), 3 if p < 0.1 else 2) == p, name
    assert "Clark-West" in str(s["cw_mean_ar"]) and "Diebold-Mariano" in str(s["dm_mean_ar"])
    chart = s["forecasts"]  # the forecasts and outturns: the outturn and three models, their RMSEs in the footnote
    assert [layer.label for layer in chart.panels[0].layers] == ["outturn", "bt_mean", "bt_ar", "combination"]
    assert "RMSE: bt_mean 1.69; bt_ar 1.66; combination 1.63." in chart.footnote.replace("\n", " ")
    tests = {n: _row(s[n].evaluation()) for n in ("bt_mean", "bt_ar", "combination")}
    assert round(float(tests["bt_ar"]["PIT (Berkowitz)"]), 6) == 0.000005  # the AR's PITs fail ...
    assert round(float(_row(s["bt_ar"].density_accuracy())["in 90%"]), 2) == 0.90  # ... though its 90% intervals cover 90%
    e = s["bt_ar"].errors.set_index("target")  # 2008Q4: nine standard errors below the forecast, a PIT of about 1e-20
    assert round(float(e.loc[pd.Period("2008Q4", "Q"), "error"] / e.loc[pd.Period("2008Q4", "Q"), "sd"])) == -9
    assert round(float(tests["bt_mean"]["PIT (Berkowitz)"]), 5) == 0.00006
    assert round(float(tests["combination"]["PIT (Berkowitz)"]), 3) == 0.027  # the linear pool fails least badly


def test_every_series_has_a_source_and_the_data_is_the_snapshot(built):
    data = built["data"]
    for name in ("pi", "gap"):
        var = data.variables[name]
        assert var.label and var.units and var.source and f"vintage of {VINTAGE}" in var.source, name
    assert "PCEPI" in data.variables["pi"].source and "GDPPOT" in data.variables["gap"].source
    load = built.history[0].command
    assert type(load).__name__ == "LoadData" and str(load.path).endswith("us_macro.parquet")
    assert data.meta.extra["vintage"] == VINTAGE


def test_its_needs_title_and_opening_windows(built):
    from pymetrix.demos import headline, missing, needs, title
    from pymetrix.views import view_sections

    module = import_module("pymetrix.demos")
    tree = ast.parse(inspect.getsource(module))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_forecast_comparison")
    imported = {a.name for n in ast.walk(fn) if isinstance(n, ast.ImportFrom) for a in n.names}
    assert set(needs("forecast_comparison")) == imported and missing("forecast_comparison") == {}
    assert title("forecast_comparison") == "Comparing forecasts"
    windows, note = headline("forecast_comparison")
    assert windows[-1] == ("forecasts", "Figure")  # on top: the forecasts against the outturns
    assert ("cw_mean_ar", "Result") in windows  # behind: the test that finds what Diebold-Mariano misses
    assert len(f"Demo forecast_comparison: {note}. History shows each step.") <= 130  # whole in the status bar at 1366 pixels
    for obj, view in windows:
        assert view in [t for t, _ in view_sections(built[obj])]
    sections = [t for t, _ in view_sections(built["bt_ar"])]
    assert {"Accuracy", "Forecasts and outturns", "Density scores", "PIT", "Tests", "Forecasts"} <= set(sections)  # the density check


def test_the_walkthrough_and_the_demo_point_to_each_other():
    page = (ROOT / "docs" / "teaching-forecasting.md").read_text(encoding="utf-8")
    assert "pymetrix.demo('forecast_comparison')" in page and "Comparing forecasts" in page
    assert "teaching-forecasting.md" in (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    assert "docs.pymetrix.org/teaching-forecasting/" in inspect.getsource(import_module("pymetrix.demos"))


# the demo again in a fresh process (some 8 s)
def test_its_script_reads_the_snapshot_as_a_file_and_replays(built, tmp_path):
    script = built.script()
    assert "data = Dataset.read(" in script and "us_macro.parquet" in script and "Dataset.example" not in script
    assert "clark-west" in script and "combine_forecasts" in script
    path = tmp_path / "forecast_comparison.py"
    path.write_text(script + "\nimport json\nprint(json.dumps({'cw': float(cw_mean_ar.p_value), "
                             "'errors': [float(v) for v in combination.errors['error']]}))\n", encoding="utf-8")
    run = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, run.stderr[-2000:]
    out = json.loads(run.stdout.strip().splitlines()[-1])
    assert out["cw"] == pytest.approx(built["cw_mean_ar"].p_value)
    assert np.allclose(out["errors"], built["combination"].errors["error"].to_numpy(float))


# reopened, its steps run again
def test_it_saves_and_reopens_without_trusting_code(built, tmp_path, monkeypatch, tmp_path_factory):
    from zipfile import ZipFile

    from pymetrix.commands import load_project, save_project
    from pymetrix.commands.project import outside_reads, project_code

    path = save_project(built, tmp_path / "forecast_comparison.pymx")
    assert "data/data.parquet" in set(ZipFile(path).namelist())  # its input, kept
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path_factory.mktemp("another_user")))  # one who trusts nothing yet
    info = project_code(path)
    assert not info.steps and not info.needs_trust
    reopened = load_project(path)
    reopened.compute()
    assert outside_reads(reopened) == [] and all(r.ok for r in reopened.history)
    assert reopened["cw_mean_ar"].p_value == pytest.approx(built["cw_mean_ar"].p_value)
    assert reopened.script() == built.script()


@pytest.fixture
def alfred(monkeypatch):
    """ALFRED's downloads, stood in for by the snapshot: each monthly series' three months the quarter's average."""
    from pymetrix.ext import connectors

    monkeypatch.setattr(socket.socket, "connect", _refuse)
    monkeypatch.setattr(socket, "create_connection", _refuse)
    snapshot = Dataset.example("us_macro").frame
    asked = []

    def get(url):
        asked.append(url)
        sid = url.split("id=")[1].split("&")[0]
        day = url.split("vintage_date=")[1].split("&")[0]
        values = snapshot[sid.lower()]
        if sid.lower() == "pcepi":
            values = pd.Series(np.repeat(values.to_numpy(), 3), index=pd.period_range("1960-01", periods=3 * len(values), freq="M"))
        dates = values.index.to_timestamp().strftime("%Y-%m-%d")
        body = f"observation_date,{sid}_{day.replace('-', '')[:6]}09\n" + "".join(f"{d},{v!r}\n" for d, v in zip(dates, values))
        return body.encode()

    monkeypatch.setattr(connectors, "_get", get)
    return asked


# the demo again, on the stand-in's data
def test_the_live_version_reads_alfred_with_the_same_results(alfred, built):
    s = demo("forecast_comparison", live=True)
    assert all(r.ok for r in s.history), [str(getattr(r, "error", "")) for r in s.history if not r.ok]
    assert "RunCode" not in [type(r.command).__name__ for r in s.history]
    assert len(alfred) == 3 and all("alfredgraph.csv" in a and f"vintage_date={VINTAGE}" in a for a in alfred)
    a, b = s["data"].frame.loc["1984Q1":"2019Q4"], built["data"].frame.loc["1984Q1":"2019Q4"]
    assert np.allclose(a[["pi", "gap"]].to_numpy(float), b[["pi", "gap"]].to_numpy(float))
    for name in (*BACKTESTS, "combination"):
        assert np.allclose(s[name].errors["error"].to_numpy(float), built[name].errors["error"].to_numpy(float)), name


def test_opening_it_in_the_app_shows_its_headline_windows():
    """File -> Examples -> Open demo project...: the three windows open, the forecasts and outturns on top and selected in Objects."""
    import os

    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from pymetrix.commands import Session
    from pymetrix.demos import headline
    from pymetrix.ui.qt import main_window

    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = main_window(Session())
    try:
        window.resize(1366, 768)
        window.show()
        window.open_demo("forecast_comparison")
        QtWidgets.QApplication.processEvents()
        windows, _ = headline("forecast_comparison")
        assert len(window.mdi.subWindowList()) == len(windows)
        top = window.mdi.activeSubWindow()
        assert top.windowTitle().startswith("forecasts — ") and top.widget().current_title() == "Figure"
        assert window.objects.currentItem().text(0) == "forecasts"
        assert window.statusBar().currentMessage().startswith("Demo forecast_comparison: ")
    finally:
        window.state["session"].dirty = False
        window.close()
