"""Replay parity across the dialog, the project and the generated script (a24 replay sweep).

- Files a step reads besides data loads, model imports and vintage files (a release calendar's table, a FRED-MD
  file's codes, an aggregation matrix's table) are kept with the project as read: changing, deleting or moving the
  file leaves a reopened project's numbers as saved. A calendar kept linked to its file refuses to open instead,
  until the file is restored, read as it is (changed_data="read") or refreshed.
- Tuple keys (singleton, nested) in a step's arguments are written as tuples, so the script runs.
- Every registered free function and classmethod a script calls is imported by the script.
- A saved VAR's dialog keeps its recursive order when reopened and accepted.
- The script names the files it reads with their SHA-256 and stops if one changed; exported with its inputs it reads
  the project's copies.
- A forecast round keeps the time it was made through replay and the script.
"""

from __future__ import annotations

import json
import warnings
import zipfile
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix.calls import make_call, python_code
from pymetrix.codec import Ref
from pymetrix.commands import FitVAR, LoadData, LoadExample, Session, load_project, save_project
from pymetrix.models.source_files import ModelFileChanged


def _macro(session: Session) -> Dataset:
    session.run(LoadExample("sample_macro"))
    return session["data"]


def _run(script: str) -> dict:
    scope: dict = {}
    exec(script, scope)  # noqa: S102 - the session's own script
    return scope


# -- 1. a release calendar's table, and the other files steps read ------------------------------------------------------


def _calendar_session(tmp_path, linked: bool = False):
    from pymetrix.commands.nowcast_tools import ReleaseCalendarFromTable

    table = tmp_path / "release-dates.csv"
    table.write_text("series,period,date\nc,2024Q4,2025-03-01\n")
    s = Session()
    _macro(s)
    s.run(ReleaseCalendarFromTable(str(table), linked=linked))
    s.run(make_call("pymetrix:dataset.as_of", Ref("data"), output="known", when="2025-02-01", calendar=Ref("calendar")))
    assert np.isnan(s["known"].frame.loc["2024Q4", "c"])  # not released by February 1
    return s, table, save_project(s, tmp_path / "calendar.pymx")


def test_a_project_keeps_the_calendar_it_read(tmp_path):
    s, table, saved = _calendar_session(tmp_path)
    with zipfile.ZipFile(saved) as z:
        manifest = json.loads(z.read("manifest.json"))
        kept = {p.replace("\\", "/"): info for p, info in manifest["sources"].items()}  # keyed with either separator
        assert table.as_posix() in kept  # the table as read, with its SHA-256
        assert z.read(kept[table.as_posix()]["file"]).decode() == table.read_text()
    table.write_text("series,period,date\nc,2024Q4,2025-01-15\n")  # changed: released before the cutoff
    with pytest.warns(ModelFileChanged, match="changed since the project was saved"):
        changed = load_project(saved, trust=False)
    assert np.isnan(changed["known"].frame.loc["2024Q4", "c"])
    pd.testing.assert_frame_equal(changed["known"].frame, s["known"].frame)
    moved = tmp_path / "elsewhere.csv"
    table.rename(moved)  # deleted (or moved away): the copy still stands in
    with warnings.catch_warnings():
        warnings.simplefilter("error", ModelFileChanged)
        gone = load_project(saved, trust=False)
    pd.testing.assert_frame_equal(gone["known"].frame, s["known"].frame)
    moved.rename(table)
    changed.set_mode("automatic")
    changed.refresh("calendar")  # File > Refresh data...: the table as it is now
    assert changed["known"].frame.loc["2024Q4", "c"] == pytest.approx(s["data"].frame.loc["2024Q4", "c"])


@pytest.mark.parametrize("how", ["changed", "deleted", "relocated"])
def test_a_linked_calendar_refuses_to_open_when_its_file_differs(tmp_path, how):
    from pymetrix.models.source_files import LinkedFileChanged

    s, table, saved = _calendar_session(tmp_path, linked=True)
    assert load_project(saved, trust=False)["known"].frame.equals(s["known"].frame)  # unchanged: opens as saved
    if how == "changed":
        table.write_text("series,period,date\nc,2024Q4,2025-01-15\n")
    elif how == "deleted":
        table.unlink()
    else:
        table.rename(tmp_path / "moved.csv")
    with pytest.raises(LinkedFileChanged, match="linked to the file"):
        load_project(saved, trust=False)
    if how == "changed":  # read as it is now: the figure is known by then
        now = load_project(saved, trust=False, changed_data="read")
        assert now["known"].frame.loc["2024Q4", "c"] == pytest.approx(s["data"].frame.loc["2024Q4", "c"])


def test_fred_md_codes_and_aggregation_tables_are_kept_as_read(tmp_path):
    from pymetrix import aggregation_matrix
    from pymetrix.commands import Disaggregate
    from pymetrix.commands.nowcast_tools import ApplyTransformCodes

    codes = tmp_path / "fred-md.csv"
    codes.write_text("sasdate,a,b\nTransform:,5,2\n1/1/2020,1,2\n", encoding="utf-8")
    frame = pd.DataFrame({"a": [100.0, 101, 103, 104], "b": [3.5, 3.6, 3.4, 3.1]},
                         index=pd.period_range("2020-01", periods=4, freq="M", name="time"))
    rng = np.random.default_rng(3)
    q = pd.period_range("2000Q1", "2009Q4", freq="Q", name="time")
    ip = np.cumsum(rng.normal(size=len(q))) + 50
    high = Dataset.from_frame(pd.DataFrame({"ip": ip}, index=q))
    years = [pd.Period(str(y), "Y") for y in range(2000, 2010)]
    C = aggregation_matrix(high, years)
    low = Dataset.from_frame(pd.DataFrame({"gdp": C.values @ (2 * ip + 10)}, index=pd.PeriodIndex(years, name="time")))
    table = tmp_path / "C.csv"
    C.to_frame().to_csv(table)
    s = Session()
    s.objects.update(monthly=Dataset.from_frame(frame), low=low, high=high)
    s.run(ApplyTransformCodes("monthly", file=str(codes)))
    s.run(Disaggregate("gdp ~ ip", "low", high="high", method="denton-additive", aggregation_file=str(table), add_to_high=False))
    saved = save_project(s, tmp_path / "files.pymx")
    codes.write_text("sasdate,a,b\nTransform:,1,1\n1/1/2020,1,2\n", encoding="utf-8")
    (C.to_frame() * 2).to_csv(table)
    with pytest.warns(ModelFileChanged):
        reopened = load_project(saved, trust=False)
    pd.testing.assert_frame_equal(reopened["transformed"].frame, s["transformed"].frame)
    np.testing.assert_allclose(reopened["disaggregation"].series, s["disaggregation"].series)


# -- 2. tuple keys ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("value", [{("B", "2024Q1"): 77.0}, {("x",): 1}, {(("a", "b"), 1): 2.0}, {("a", ("b",)): 3},
                                   {frozenset({1, 2}): 4}, {"x": {("B", "2024Q1"): 77.0}}])
def test_tuple_keys_are_written_as_tuples(value):
    assert eval(python_code(value)) == value  # noqa: S307 - generated Python
    assert eval(python_code(value, top=True)) == value  # noqa: S307


def test_panel_edits_and_correlated_shocks_have_scripts_that_run(tmp_path):
    from pymetrix.commands.builtin import LoadTemplate, SolveRationalExpectations
    from pymetrix.commands.data_edit import EditData

    path = tmp_path / "panel.csv"
    pd.DataFrame(dict(firm=["A", "A", "B", "B"], period=["2024Q1", "2024Q2"] * 2, x=[1.0, 2.0, 3.0, 4.0])).to_csv(path, index=False)
    s = Session()
    s.run(LoadData(str(path), time="period", entity="firm", freq="Q"))
    s.run(EditData("data", json.dumps([["x", ["B", "2024Q1"], 77.0], ["x", ["B", "2024Q2"], None]])))
    pd.testing.assert_frame_equal(_run(s.script())["data"].frame, s["data"].frame)
    m = Session()
    m.run(LoadTemplate("new_keynesian"))
    m.run(SolveRationalExpectations(next(iter(m.objects))))
    m.run_code("response = re.irf(6, shock_corr={('ey', 'ei'): 0.4}, shocks=['ey'])")
    np.testing.assert_allclose(_run(m.script())["response"].values, m["response"].values)


def test_a_day_recorded_from_typed_code_has_a_script_that_runs(tmp_path):
    """``archive.latest()`` typed in the Code window records ``as_of`` with the release day, written
    ``datetime.datetime(...)``: the script imports datetime, so it runs (it stopped with a NameError)."""
    from pymetrix.commands.nowcast_tools import ImportVintages

    path = tmp_path / "vintages.csv"
    path.write_text("series,period,released,value\ngdp,2024Q1,2024-05-01,1.0\ngdp,2024Q1,2024-08-01,1.5\n"
                    "gdp,2024Q2,2024-08-01,2.0\n", encoding="utf-8")
    s = Session()
    s.run(ImportVintages(str(path), name="v"))
    s.run_code("latest = v.latest()")
    script = s.script()
    assert "datetime.datetime(2024, 8, 1, 0, 0)" in script and "import datetime\n" in script
    pd.testing.assert_frame_equal(_run(script)["latest"].frame, s["latest"].frame)


# -- 3. the script imports the functions it calls -----------------------------------------------------------------------


def _resolves(callee: str, spec) -> bool:
    from pymetrix.commands.session import SCRIPT_HEADER, _plugin_imports, _standard_imports

    line = f"result = {callee}()"
    scope: dict = {}
    exec(_standard_imports(line) + SCRIPT_HEADER + _plugin_imports(line), scope)  # noqa: S102 - the script's imports alone
    found = scope[callee.split(".")[0]]
    for part in callee.split(".")[1:]:
        found = getattr(found, part)
    return getattr(found, "__api__", None) is spec


def test_every_registered_function_and_classmethod_is_imported_by_the_script():
    from pymetrix.calls import API_CALLS, MATRIX_EXPRESSION, VALUE, _function_name
    from pymetrix.plugins import load

    load("commands")
    unresolved = []
    for api_id, spec in sorted(API_CALLS.items()):
        if spec.kind == "method" or api_id in (MATRIX_EXPRESSION, VALUE):
            continue
        callee = f"{spec.owner.__name__}.{spec.name}" if spec.kind == "classmethod" else _function_name(spec)
        try:
            if not _resolves(callee, spec):
                unresolved.append(f"{api_id}: {callee} is another object")
        except (KeyError, AttributeError, ImportError) as exc:
            unresolved.append(f"{api_id}: {callee} ({type(exc).__name__}: {exc})")
    assert not unresolved, unresolved


def test_functions_with_equal_names_are_written_with_their_module(tmp_path, monkeypatch):
    import importlib
    import sys
    import textwrap

    from pymetrix import _api, plugins
    from pymetrix.calls import _function_name

    module = "pmx_equal_names_plugin_for_tests"
    (tmp_path / f"{module}.py").write_text(textwrap.dedent('''
        from pymetrix.extension import PluginInfo, api, plugin_context

        with plugin_context(PluginInfo(name="pymetrix-equal-names-test", version="0.1")):
            @api("equalnames:compare")
            def compare(x: float = 1.0) -> float:
                """Named as pymetrix's own compare: the script must not take one for the other."""
                return 2 * x
    '''), encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        importlib.import_module(module)
        spec = _api.API_CALLS["equalnames:compare"]
        assert _function_name(spec) == f"{module}.compare"
        s = Session()
        s.run(make_call("equalnames:compare", output="doubled", x=3.0))
        script = s.script()
        assert f"import {module}\n" in script and f"doubled = {module}.compare(x=3.0)" in script
        assert _run(script)["doubled"] == 6.0
        assert _resolves(_function_name(spec), spec)
    finally:
        _api.API_CALLS.pop("equalnames:compare", None)
        plugins._PLUGINS.pop("pymetrix-equal-names-test", None)
        sys.modules.pop(module, None)


def test_core_normalise_and_finance_risk_scripts_run(tmp_path):
    from pymetrix.heatmap import normalise

    s = Session()
    data = _macro(s)
    s.run(make_call("pymetrix:normalise", output="normalised", data=Ref("data"), series=["c", "y"], method="robust_zscore", window=12))
    assert "from pymetrix.heatmap import normalise" in s.script()
    pd.testing.assert_frame_equal(_run(s.script())["normalised"], normalise(data, series=["c", "y"], method="robust_zscore", window=12))
    finance = pytest.importorskip("pymetrix_finance")
    s.run(make_call("pymetrix:dataset.derive", Ref("data"), output="returns_data", dc="dlog(c)", dy="dlog(y)"))
    s.run(make_call("finance:risk_contributions", output="risk_parts", data=Ref("returns_data"), assets=["dc", "dy"],
                    weights=[0.6, 0.4], level=0.9, method="historical"))
    script = s.script()
    assert "from pymetrix_finance import risk_contributions" in script
    expected = finance.risk_contributions(s["returns_data"], ["dc", "dy"], [0.6, 0.4], level=0.9, method="historical")
    pd.testing.assert_frame_equal(_run(script)["risk_parts"].frame(), expected.frame())


# -- 4. a saved VAR's order ---------------------------------------------------------------------------------------------


def test_opening_and_accepting_a_saved_var_keeps_its_order(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication, QDialogButtonBox

    from pymetrix import VAR
    from pymetrix.ui import qt
    from pymetrix.var import Cholesky

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(qt, "run_blocking", lambda fn, title: fn())
    s = Session()
    data = _macro(s)
    s.run(FitVAR("i, y, c", lags="2", end="2022Q4"))
    reopened = load_project(save_project(s, tmp_path / "var.pymx"), trust=False)
    dialog = qt.command_dialog(type(reopened.history[-1].command), reopened, initial=reopened.history[-1].command)
    try:
        dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()
        accepted = reopened.history[-1]
        assert accepted.ok, accepted.error
        assert list(reopened["var"].variables) == ["i", "y", "c"]
    finally:
        dialog.close()
        dialog.deleteLater()
        app.processEvents()
    before = VAR(["i", "y", "c"], lags=2).fit(data, span=(None, "2022Q4")).identify(Cholesky()).irf(periods=2, draws=0)
    after = reopened["var"].identify(Cholesky()).irf(periods=2, draws=0)
    impact = before.values[0, before.responses.index("y"), before.shocks.index("i")]
    assert impact == pytest.approx(1.7281, abs=1e-4)
    assert after.values[0, after.responses.index("y"), after.shocks.index("i")] == pytest.approx(impact)


# -- 5. the script's input files ----------------------------------------------------------------------------------------


def test_the_script_names_its_input_files_and_stops_if_one_changed(tmp_path, monkeypatch):
    from pymetrix.commands import export_script
    from pymetrix.script_inputs import InputFileChanged, file_sha256

    monkeypatch.chdir(tmp_path)
    pd.DataFrame({"quarter": ["2024Q1", "2024Q2", "2024Q3"], "x": [1.0, 2.0, 3.0]}).to_csv("observations.csv", index=False)
    s = Session()
    original = s.run(LoadData("observations.csv", time="quarter", freq="Q"))
    saved = save_project(s, tmp_path / "inputs.pymx")
    with zipfile.ZipFile(saved) as z:
        script = z.read("session.py").decode()
    assert script == s.script()
    assert f"'observations.csv': '{file_sha256('observations.csv')}',  # data read into data" in script
    assert script.index("check_inputs({") < script.index("data = Dataset.read(")
    pd.testing.assert_frame_equal(_run(script)["data"].frame, original.frame)
    pd.DataFrame({"quarter": ["2024Q1", "2024Q2", "2024Q3"], "x": [101.0, 2.0, 3.0]}).to_csv("observations.csv", index=False)
    with pytest.raises(InputFileChanged, match="observations.csv has changed"):
        _run(script)
    monkeypatch.setenv("PYMETRIX_SKIP_INPUT_CHECK", "1")  # on the files as they are now
    assert _run(script)["data"].frame.iloc[0, 0] == 101.0
    monkeypatch.delenv("PYMETRIX_SKIP_INPUT_CHECK")
    assert _run(script.replace("}, check=True)", "}, check=False)"))["data"].frame.iloc[0, 0] == 101.0
    restored = load_project(saved, trust=False)  # the project keeps the data as read
    written = export_script(restored, tmp_path / "exported")
    monkeypatch.chdir(tmp_path / "exported")
    pd.testing.assert_frame_equal(_run(written.read_text())["data"].frame, original.frame)
    assert (tmp_path / "exported" / "inputs" / "data" / "data.parquet").is_file()


MODEL = """var y;
varexo e;
parameters rho;
rho = {rho};
model;
y = rho*y(-1) + e;
end;
shocks;
var e; stderr 0.5;
end;
"""


def test_a_script_exported_with_its_inputs_reads_the_saved_model_file(tmp_path, monkeypatch):
    from pymetrix.commands import export_script
    from pymetrix.commands.builtin import ImportDynare, SolveRationalExpectations
    from pymetrix.script_inputs import InputFileChanged

    path = tmp_path / "simple.mod"
    path.write_text(MODEL.format(rho=0.7))
    s = Session()
    s.run(ImportDynare(str(path)))
    first = s.run(SolveRationalExpectations("dynare"))
    saved = save_project(s, tmp_path / "dynare.pymx")
    script = s.script()
    assert repr(str(path)) + ":" in script  # named among the input files
    path.write_text(MODEL.format(rho=0.85))
    with pytest.raises(InputFileChanged, match="simple.mod has changed"):
        _run(script)
    with pytest.warns(ModelFileChanged):
        restored = load_project(saved, trust=False)
    np.testing.assert_allclose(restored["re"].P, first.P)
    folder = tmp_path / "with-inputs"
    written = export_script(restored, folder)
    text = written.read_text()
    assert str(path) not in text.split("check_inputs(")[1]  # the step reads the copy kept beside the script
    monkeypatch.chdir(tmp_path)
    scope: dict = {"__file__": str(written)}
    exec(text, scope)  # noqa: S102 - run as a script in its folder
    np.testing.assert_allclose(scope["re"].P, first.P)


# -- 6. a forecast round's creation time --------------------------------------------------------------------------------


def test_a_round_keeps_when_it_was_made_through_replay_and_its_script(tmp_path, monkeypatch):
    import pymetrix.forecasting as forecasting
    from pymetrix.commands.builtin import Forecast
    from pymetrix.commands.forecasting import MakeRound

    class Clock(datetime):
        selected = datetime.fromisoformat("2025-01-10T09:00:00")

        @classmethod
        def now(cls, tz=None):
            return cls.selected if tz is None else cls.selected.astimezone(tz)

    monkeypatch.setattr(forecasting, "datetime", Clock)
    s = Session()
    _macro(s)
    s.run(FitVAR("c, i, y", lags="2", end="2022Q4"))
    s.run(Forecast("var", "2023Q1", "2023Q4"))
    made = s.run(MakeRound("forecast", "2023 working baseline"))
    assert made.made == "2025-01-10T09:00:00"
    assert s.history[-1].command.made == "2025-01-10T09:00:00"  # recorded with the step
    saved = save_project(s, tmp_path / "round.pymx")
    Clock.selected = datetime.fromisoformat("2025-02-10T09:00:00")
    reopened = load_project(saved, trust=False)
    assert reopened["forecast_round"].made == "2025-01-10T09:00:00"
    pd.testing.assert_frame_equal(reopened["forecast_round"].paths, made.paths)
    assert "made='2025-01-10T09:00:00'" in s.script()
    assert _run(s.script())["forecast_round"].made == "2025-01-10T09:00:00"
    with pytest.raises(Exception, match="ISO 8601"):
        forecasting.ForecastRound.from_forecast("bad", s["forecast"], made="January")


def test_a_result_named_like_a_pymetrix_function_does_not_hide_it_in_the_script():
    """A result named nowcast made ``nowcast = nowcast.combine(...)``: the step ran, but in the script the name was the
    result by then, not pymetrix's nowcast, for that step and any later one. Such steps now write the call
    ``pymetrix.nowcast.combine(...)``, so the script runs; a name that hides Python's or NumPy's own is refused."""
    from pymetrix.commands.nowcast import CombineNowcasts, FitBridge
    from pymetrix.commands.session import _pymetrix_names, _shadowing

    s = Session()
    s.objects["q"] = Dataset.example("sample_macro").with_series(gy="400*dlog(y)")
    s.objects["m"] = Dataset.example("sample_monthly").with_series(gr="1200*dlog(retail)")
    s.run(FitBridge("gy ~ gr", low="q", high="m", name="bridge"))
    s.run(CombineNowcasts("bridge", low="q", high="m", name="nc"))  # no clash: written as before
    assert s.history[-1].code == "nc = nowcast.combine({'bridge': bridge.nowcast(q, m)})"
    s.run(CombineNowcasts("bridge", low="q", high="m", name="nowcast"))
    s.run(CombineNowcasts("bridge", low="q", high="m", name="again"))  # a later step: nowcast is the result by now
    script = s.script()
    assert "nowcast = pymetrix.nowcast.combine({'bridge': bridge.nowcast(q, m)})" in script
    assert "again = pymetrix.nowcast.combine(" in script and script.startswith("import pymetrix\nfrom pymetrix import *\n")
    scope = {"q": s["q"], "m": s["m"]}
    exec(script, scope)  # noqa: S102 - the session's own script
    for name in ("nc", "nowcast", "again"):
        pd.testing.assert_series_equal(scope[name], s[name])
    # Python's and NumPy's names cannot be written another way: a step whose result would hide one is refused
    assert _shadowing(object(), "len = len([x])", {}, set()) == ["len"] and "len" not in _pymetrix_names()
    assert _shadowing(object(), "np = np.mean(x)", {}, set()) == ["np"]
    assert _shadowing(object(), "fit = fit.forecast(data)", {"fit": 1}, {"fit"}) == []  # a result the step reads
