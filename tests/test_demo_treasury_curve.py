"""The Treasury curve demo (pymetrix.demo("treasury_curve")): the H.15 constant-maturity yields the finance plugin
ships, the 10-year less 3-month spread beside the NBER's recessions, Nelson-Siegel factors of every month's curve and
a dynamic Nelson-Siegel model on 2000-2026; offline, its script, a project reopened without trusting code, live
through a stand-in for FRED, and what the Start window says without the plugin."""

import socket

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, demo

pytest.importorskip("pymetrix_finance")


@pytest.fixture
def offline(monkeypatch):
    def refuse(*args, **kwargs):
        raise OSError("no network in this test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture(scope="module")
def built():
    return demo("treasury_curve")


def test_the_demo_builds_with_the_numbers_it_shows(built):
    from pymetrix.demos import treasury_numbers
    from pymetrix.views import view_sections

    s = built
    assert all(r.ok for r in s.history) and not s.dirty
    assert s.stale() == {}  # nothing opens out of date: the dynamic model's sample is since_2000's, not treasury's
    assert "RunCode" not in [type(r.command).__name__ for r in s.history]  # every step a dialog: no typed code
    n = treasury_numbers(s)
    # the spread: 25 months in a row inverted, 2022-11 to 2024-11, against 10 before (2006-08 to 2007-05)
    assert (n["longest"], n["longest_from"], n["longest_to"]) == (25, "2022-11", "2024-11")
    assert (n["before"], n["before_from"], n["before_to"]) == (10, "2006-08", "2007-05")
    assert (n["last_inverted"], n["last_months"], n["last_to"]) == (30, 34, "2025-08")
    assert n["deepest"] == pytest.approx(-1.74) and n["deepest_at"] == "2023-05"
    assert (n["m3_deepest"], n["y10_deepest"]) == (pytest.approx(5.31), pytest.approx(3.57))
    assert n["latest"] == pytest.approx(0.90) and n["latest_at"] == "2026-09"
    assert (n["m3_latest"], n["y10_latest"]) == (pytest.approx(4.09), pytest.approx(4.99))
    # five episodes; each of the four earlier ones followed by an NBER recession 9 to 17 months after it began
    assert [a for a, _ in n["episodes"]] == ["1989-06", "2000-07", "2006-08", "2019-06", "2022-11"]
    assert n["lead"] == {"1989-06": 14, "2000-07": 9, "2006-08": 17, "2019-06": 9, "2022-11": None}
    # Nelson-Siegel: the slope (short less long) from -2.1 to +2.0, the level from 2.0% to 5.4%, its highest since 2004-08
    assert n["slope_before"] == pytest.approx(-2.094, abs=1e-3) and n["slope_peak"] == pytest.approx(1.983, abs=1e-3)
    assert n["slope_peak_at"] == "2023-06" and n["level_before"] == pytest.approx(2.020, abs=1e-3)
    assert n["level_latest"] == pytest.approx(5.432, abs=1e-3) and n["level_highest_since"] == "2004-08"
    assert n["lam"] == pytest.approx(0.5368, abs=1e-4)
    figure = dict(view_sections(s["inversion"]))["Figure"]
    assert figure.title == "How unusual was the Treasury curve's inversion of 2022-25?"
    assert figure.footnote.startswith("Inverted 25 months in a row (2022-11 to 2024-11), the longest since 1982 (before: 10, "
                                      "2006-08 to 2007-05); 30 of 34 months to 2025-08; deepest -1.74 (2023-05).")
    assert "an NBER recession began 9 to 17 months after each first inverted" in figure.footnote
    assert "2026-09: +0.90." in figure.footnote


def test_the_dynamic_model_runs_on_2000_2026_and_forecasts_a_year_ahead(built):
    from pymetrix.demos import treasury_numbers

    dns = built["dns"]
    assert str(dns.factors.index[0]) == "2000-01" and str(dns.factors.index[-1]) == "2026-09" and len(dns.yields) == 321
    assert dns.lam == pytest.approx(0.5255, abs=1e-3) and not dns.full
    assert np.all(np.diag(dns.A) > 0.97) and np.all(np.diag(dns.A) < 1)  # persistent, stationary factors
    n = treasury_numbers(built)
    assert n["ahead_at"] == "2027-09"
    assert n["ahead_m3"] == pytest.approx(3.86, abs=0.01) and n["ahead_y10"] == pytest.approx(4.71, abs=0.01)
    assert built["curve"].factors.index[0] == pd.Period("1982-01", "M")  # the static fit on every month since 1982


def test_its_opening_windows_ask_the_question_on_views_they_have(built):
    from pymetrix.demos import headline, missing, needs, title
    from pymetrix.views import view_sections

    windows, note = headline("treasury_curve")
    assert windows[-1] == ("inversion", "Figure")  # on top
    assert len(f"Demo treasury_curve: {note}. History shows each step.") <= 130  # whole in the status bar at 1366 pixels
    for obj, view in windows:
        assert view in [t for t, _ in view_sections(built[obj])], (obj, view)
    assert title("treasury_curve") == "Treasury yield curve"
    assert {"FitYieldCurve", "FitDynamicNelsonSiegel", "SetSample"} <= set(needs("treasury_curve"))
    assert missing("treasury_curve") == {}


def test_a_demos_needs_are_the_dialogs_its_steps_run():
    import ast
    import importlib
    import inspect

    from pymetrix.demos import needs

    tree = ast.parse(inspect.getsource(importlib.import_module("pymetrix.demos")))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_treasury_curve")
    imported = {a.name for n in ast.walk(fn) if isinstance(n, ast.ImportFrom) for a in n.names}
    plugin = {n.value for n in ast.walk(fn) if isinstance(n, ast.Constant) and n.value in ("FitYieldCurve", "FitDynamicNelsonSiegel")}
    assert set(needs("treasury_curve")) == imported | plugin


def test_its_script_reads_the_plugins_snapshot(built):
    script = built.script()
    assert "treasury = Dataset.example('treasury_yields')" in script
    assert "treasury = treasury.with_series(spread='y10 - m3')" in script
    assert "since_2000 = since_2000.with_sample(Sample(start='2000-01'))" in script
    assert "dns = dynamic_nelson_siegel(since_2000, " in script
    assert "curve = yield_curve(treasury, ['m3', 'm6', 'y1', 'y2', 'y3', 'y5', 'y7', 'y10', 'y20', 'y30']" in script


def test_it_saves_and_reopens_without_trusting_code(built, tmp_path, monkeypatch, tmp_path_factory):
    from pymetrix.commands import load_project, save_project
    from pymetrix.commands.project import outside_reads, project_code

    path = save_project(built, tmp_path / "treasury.pymx")
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path_factory.mktemp("another_user")))  # one who trusts nothing yet
    info = project_code(path)
    assert not info.steps and not info.needs_trust
    reopened = load_project(path)
    reopened.compute()
    assert outside_reads(reopened) == [] and all(r.ok for r in reopened.history)
    assert np.allclose(reopened["curve"].factors, built["curve"].factors, equal_nan=True)
    assert reopened["dns"].lam == pytest.approx(built["dns"].lam)
    assert reopened.script() == built.script()


@pytest.fixture
def fred(monkeypatch, offline):
    """FRED's downloads, stood in for by the snapshot: each H.15 series its column of treasury_yields."""
    from pymetrix.demos import _T_YIELDS
    from pymetrix.ext import connectors

    snapshot = Dataset.example("treasury_yields").frame
    column = {fred: series for series, fred, _ in _T_YIELDS}
    asked = []

    def get(url):
        asked.append(url)
        sid = url.split("id=")[1].split("&")[0]
        values = snapshot[column[sid]]
        dates = values.index.to_timestamp().strftime("%Y-%m-%d")
        body = f"observation_date,{sid}\n" + "".join(f"{d},{'.' if np.isnan(v) else repr(v)}\n" for d, v in zip(dates, values))
        return body.encode()

    monkeypatch.setattr(connectors, "_get", get)
    return asked


def test_the_live_version_reads_fred_with_the_same_results(fred, built):
    from pymetrix.demos import treasury_numbers

    s = demo("treasury_curve", live=True)
    assert all(r.ok for r in s.history), [str(getattr(r, "error", "")) for r in s.history if not r.ok]
    assert "RunCode" not in [type(r.command).__name__ for r in s.history]
    assert len(fred) == 20 and all("fredgraph.csv?id=GS" in a for a in fred)  # treasury, and since_2000
    names = ["m3", "m6", "y1", "y2", "y3", "y5", "y7", "y10", "y20", "y30", "spread"]
    assert np.allclose(s["treasury"].frame[names], built["treasury"].frame[names], equal_nan=True)
    live, offline_ = treasury_numbers(s), treasury_numbers(built)
    assert live.pop("lead") == offline_.pop("lead") and live.pop("episodes") == offline_.pop("episodes")
    assert live == pytest.approx(offline_)


def test_without_the_finance_plugin_the_start_window_says_how_to_install_it(monkeypatch):
    """The demo's yield-curve dialogs are pymetrix-finance's, found by importing the plugin as the demo does: without
    it, each is missing with the install line, the Start window says which plugin, and demo() says so too."""
    import builtins

    from pymetrix.demos import missing
    from pymetrix.welcome import demo_note

    real = builtins.__import__

    def without_finance(name, *args, **kwargs):
        if name.startswith("pymetrix_finance"):
            raise ModuleNotFoundError(f"No module named {name!r}", name="pymetrix_finance")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_finance)
    monkeypatch.setattr("importlib.import_module", lambda name, package=None: without_finance(name))
    gone = missing("treasury_curve")
    assert set(gone) == {"FitYieldCurve", "FitDynamicNelsonSiegel"}
    assert "the pymetrix-finance plugin, which is not installed" in gone["FitYieldCurve"]
    assert "pymetrix[finance]" in gone["FitYieldCurve"]
    assert demo_note(gone) == "Requires the finance plugin."
    with pytest.raises(AttributeError, match="pymetrix-finance plugin"):
        demo("treasury_curve")
