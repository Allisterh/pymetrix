"""What a result depends on, from the dependency sweep of 0.1.0a24: values in row order, row conditions and active
samples, the objects a dialog's call refers to, result-relevant metadata, whole-dataset consumers, recalculating a
named result with its inputs, refreshing a source with its generated series, and projects that loaded one name twice.
The controls (an unrelated series edited or added, a label changed) must leave results current."""

import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, Equation, backtest
from pymetrix.commands import FitEquation, GenerateSeries, LoadData, Session, load_project, save_project
from pymetrix.commands.builtin import Forecast
from pymetrix.commands.data_edit import EditData, SeriesInfo
from pymetrix.commands.data_tools import ConvertFrequency
from pymetrix.commands.forecasting import RunBacktest
from pymetrix.commands.nowcast import DataAsOf
from pymetrix.commands.samples import CheckData, NewSample, SetSample
from pymetrix.commands.session import UNDO_STEPS
from pymetrix.errors import PyMetrixError
from pymetrix.metadata import Variable

FIT_END = "2021Q4"
HORIZON = ("2022Q1", "2022Q4")


@pytest.fixture
def data():
    rng = np.random.default_rng(413)
    dates = pd.period_range("2008Q1", "2024Q4", freq="Q", name="time")
    x = rng.normal(size=len(dates))
    y = 2 + 0.6 * x + rng.normal(size=len(dates))
    return Dataset.from_frame(pd.DataFrame({"x": x, "y": y, "flag": np.ones(len(dates)), "other": 2 - x}, index=dates))


def _session(data):
    s = Session()
    s.objects["data"] = data
    return s


def _edit(session, *cells, name="data"):
    return session.run(EditData(name, json.dumps([[series, list(key), value] for series, key, value in cells])))


def _chain(session):
    session.run(FitEquation("y ~ y[-1] + x", end=FIT_END))
    session.run(Forecast("fit", *HORIZON, dynamic=True, coverage=0.8))


def _fresh_forecast(data):
    return Equation("y ~ y[-1] + x").fit(data, span=(None, FIT_END)).forecast(data, HORIZON, dynamic=True, coverage=0.8)


def _swap(session, series, a, b, name="data"):
    frame = session[name].frame

    def value(key):
        return float(frame.loc[key[0] if len(key) == 1 else key, series])

    _edit(session, (series, a, value(b)), (series, b, value(a)), name=name)


# -- values bound to their rows ---------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["manual", "automatic"])
def test_swapping_two_dated_values_makes_the_fit_and_forecast_out_of_date(data, mode):
    s = _session(data)
    _chain(s)
    s.set_mode(mode)
    before = s["forecast"].frame.copy()
    _swap(s, "x", ("2014Q1",), ("2017Q2",))
    fresh = _fresh_forecast(s["data"]).frame
    assert not np.allclose(before["forecast"], fresh["forecast"])
    if mode == "manual":
        assert {"fit", "forecast"} <= set(s.stale())
        s.recompute()
    assert not s.stale()
    pd.testing.assert_frame_equal(s["forecast"].frame, fresh)


def test_swapping_values_between_entities_counts_as_a_change():
    rng = np.random.default_rng(5)
    index = pd.MultiIndex.from_product([["A", "B"], pd.period_range("2001", "2020", freq="Y")], names=["country", "year"])
    frame = pd.DataFrame({"x": rng.normal(size=len(index))}, index=index)
    frame["y"] = 1 + frame["x"] + rng.normal(size=len(index))
    s = _session(Dataset.from_frame(frame.reset_index(), entity="country", time="year", freq="Y"))
    s.run(FitEquation("y ~ x"))
    _swap(s, "x", ("A", "2005"), ("B", "2005"))
    assert "fit" in s.stale()


def test_one_cell_change_and_an_unrelated_series_behave_as_before(data):
    s = _session(data)
    fit = s.run(FitEquation("y ~ x"))
    _edit(s, ("other", ("2014Q1",), 123.0))  # a series the fit does not use
    s.run(GenerateSeries("independent", "other / 2"))  # and one added
    assert not s.stale() and s["fit"] is fit
    _edit(s, ("x", ("2014Q1",), 5.0))
    assert "fit" in s.stale()


def test_a_report_after_a_swap_says_the_fit_is_out_of_date(data, tmp_path):
    from pymetrix.commands import ExportReport

    s = _session(data)
    s.run(FitEquation("y ~ x"))
    _swap(s, "x", ("2014Q1",), ("2017Q2",))
    path = tmp_path / "report.md"
    s.run(ExportReport("fit", path=str(path)))
    assert "out of date" in path.read_text()


# -- row conditions and active samples -------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["manual", "automatic"])
def test_a_row_condition_depends_on_the_series_it_reads(data, mode):
    s = _session(data)
    s.run(FitEquation("y ~ x", where="flag == 1"))
    assert s.producer("fit").series["data"] >= {"flag", "x", "y"}
    s.set_mode(mode)
    _edit(s, ("flag", ("2014Q1",), 0.0))
    fresh = Equation("y ~ x").fit(s["data"], where="flag == 1")
    if mode == "manual":
        assert "fit" in s.stale()
        s.recompute()
    assert s["fit"].provenance.nobs == fresh.provenance.nobs == 67
    pd.testing.assert_series_equal(s["fit"].resid, fresh.resid)


def test_an_active_sample_condition_depends_on_the_rows_it_selects(data):
    s = _session(data)
    s.run(NewSample("eligible", where="flag == 1"))
    s.run(SetSample(sample="eligible"))
    fit = s.run(FitEquation("y ~ x"))
    assert not s.stale()  # setting a named sample does not make the sample, the data or the fit out of date
    _edit(s, ("flag", ("2014Q2",), 1.0))  # the same value: the same rows
    _edit(s, ("other", ("2014Q2",), 9.0))  # a series the condition does not read
    assert "fit" not in s.stale() and s["fit"] is fit
    _edit(s, ("flag", ("2014Q1",), 0.0))
    assert "fit" in s.stale()
    s.recompute(["fit"])
    fresh = Equation("y ~ x").fit(s["data"])
    assert fresh.provenance.nobs == 67
    pd.testing.assert_series_equal(s["fit"].resid, fresh.resid)


def test_a_named_active_sample_reopens_current(data, tmp_path):
    s = _session(data)
    s.run(NewSample("eligible", where="flag == 1"))
    s.run(SetSample(sample="eligible"))
    fit = s.run(FitEquation("y ~ x"))
    reopened = load_project(save_project(s, tmp_path / "sample.pymx"), trust=False)
    assert not reopened.stale() and not reopened.dead_ends()
    pd.testing.assert_series_equal(reopened["fit"].resid, fit.resid)


# -- the objects a dialog's own call refers to -------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["manual", "automatic"])
def test_a_backtest_dialog_reads_the_vintages_its_call_names(data, mode):
    s = _session(data)
    s.objects["vintage"] = data
    s.run(FitEquation("y ~ y[-1]", end=FIT_END))
    s.run(RunBacktest("fit", FIT_END, FIT_END, vintages=f"{FIT_END}=vintage", horizon=1, name="bt"))
    assert "vintage" in s.producer("bt").reads
    s.set_mode(mode)
    _edit(s, ("y", (FIT_END,), 37.0), name="vintage")
    if mode == "manual":
        assert "bt" in s.stale()
        s.recompute()
    fresh = backtest(s["fit"], s["data"], (FIT_END, FIT_END), horizon=1, vintages={FIT_END: s["vintage"]}, label="fit")
    pd.testing.assert_frame_equal(s["bt"].errors, fresh.errors)


def test_the_step_that_made_a_vintage_a_backtest_used_is_not_a_dead_end(data):
    from pymetrix.calls import make_call
    from pymetrix.codec import Ref

    s = _session(data)
    s.run(make_call("pymetrix:dataset.with_sample", Ref("data"), output="vintage", sample=None))
    made = s.history[-1]
    s.run(FitEquation("y ~ y[-1]", end=FIT_END))
    s.run(RunBacktest("fit", FIT_END, FIT_END, vintages=f"{FIT_END}=vintage", horizon=1, name="bt"))
    s.run(make_call("pymetrix:dataset.with_sample", Ref("data"), output="vintage", sample=None))  # replaced since
    assert made not in s.dead_ends()


def test_a_component_bridge_reads_its_component_models():
    from pymetrix import Bridge, ComponentBridge
    from pymetrix.commands.component_bridges import FitComponentBridge
    from pymetrix.commands.nowcast import FitBridge

    low = Dataset.example("sample_macro").derive(gc="400*dlog(c)", gi="400*dlog(i)")
    high = Dataset.example("sample_monthly").derive(gr="1200*dlog(retail)", gip="1200*dlog(ip)")
    s = Session()
    s.objects.update(low=low, high=high)
    s.run(FitBridge("gc ~ gr", low="low", high="high", name="c_fit"))
    s.run(FitBridge("gi ~ gip", low="low", high="high", name="i_fit"))
    s.run(FitComponentBridge("gc: c_fit; gi: i_fit", "gc: c; gi: i", "low", "high"))
    assert {"c_fit", "i_fit"} <= set(s.producer("component_bridge").reads)
    s.run(FitBridge("gc ~ gip", low="low", high="high", name="c_fit"))
    assert "component_bridge" in s.stale()
    s.recompute()
    fresh = ComponentBridge({"gc": Bridge("gc ~ gip"), "gi": Bridge("gi ~ gip")}, {"gc": "c", "gi": "i"}).fit(low, high)
    pd.testing.assert_series_equal(s["component_bridge"].fits["gc"].equation.resid, fresh.fits["gc"].equation.resid)


# -- metadata that changes results ---------------------------------------------------------------------------------


def test_a_release_lag_change_makes_an_as_of_result_out_of_date():
    months = pd.period_range("2024-10", "2025-01", freq="M", name="time")
    frame = pd.DataFrame({"x": [30., 35., 40., 42.], "z": [1., 2., 3., 4.]}, index=months)
    s = _session(Dataset.from_frame(frame, variables={"x": Variable("x", release_lag=0)}))
    s.run(DataAsOf("2025-02-15"))
    assert s["known"].frame.loc["2025-01", "x"] == 42
    s.run(SeriesInfo("data", "x", json.dumps({"release_lag": 40})))
    assert "known" in s.stale()
    s.recompute()
    pd.testing.assert_frame_equal(s["known"].frame, s["data"].as_of("2025-02-15").frame)
    assert np.isnan(s["known"].frame.loc["2025-01", "x"])


def test_flow_to_stock_makes_a_frequency_conversion_out_of_date():
    months = pd.period_range("2025-01", "2025-06", freq="M", name="time")
    frame = pd.DataFrame({"x": [10., 20., 30., 40., 50., 60.]}, index=months)
    s = _session(Dataset.from_frame(frame, variables={"x": Variable("x", measure="flow")}))
    s.run(ConvertFrequency())
    assert s["converted"].frame.loc["2025Q1", "x"] == 60
    s.run(SeriesInfo("data", "x", json.dumps({"measure": "stock"})))
    assert "converted" in s.stale()
    s.recompute()
    assert s["converted"].frame.loc["2025Q1", "x"] == 30


def test_a_label_or_description_does_not_make_a_fit_out_of_date(data):
    s = _session(data)
    fit = s.run(FitEquation("y ~ x"))
    s.run(SeriesInfo("data", "x", json.dumps({"label": "Activity", "description": "a new description"})))
    assert not s.stale() and s["fit"] is fit


# -- whole-dataset consumers --------------------------------------------------------------------------------------


def test_check_data_sees_a_series_added_but_a_named_fit_does_not(data):
    s = _session(data)
    fit = s.run(FitEquation("y ~ x"))
    checks = s.run(CheckData())
    s.run(GenerateSeries("constant_series", "1"))
    assert set(s.stale()) == {"checks"}
    assert s["fit"] is fit
    s.recompute()
    assert s["checks"].series == checks.series + 1 == s["data"].validate().series


# -- recalculation ----------------------------------------------------------------------------------------------


def test_recalculating_a_forecast_recalculates_its_fit_first_once(data):
    s = _session(data)
    _chain(s)
    _edit(s, ("y", ("2014Q1",), 42.0))
    assert {"fit", "forecast"} <= set(s.stale())
    done = s.recompute(["forecast"])
    assert [r.outputs for r in done] == [("fit",), ("forecast",)]
    assert not s.stale()
    pd.testing.assert_frame_equal(s["forecast"].frame, _fresh_forecast(s["data"]).frame)


def test_a_frozen_fit_is_the_boundary_of_a_recalculation(data):
    s = _session(data)
    _chain(s)
    first = s["forecast"].frame.copy()
    s.freeze("fit")
    _edit(s, ("y", ("2014Q1",), 42.0))
    assert "fit" in s.stale(frozen=True)
    done = s.recompute(["forecast"])
    assert [r.outputs for r in done] == [("forecast",)]
    assert not s.stale()
    pd.testing.assert_frame_equal(s["forecast"].frame, first)


def _csv(data, path, bump=0.0):
    frame = data.frame.reset_index()
    frame["time"] = frame["time"].astype(str)
    frame.loc[frame["time"] == "2017Q2", "y"] += bump
    frame.to_csv(path, index=False)
    return frame


@pytest.mark.parametrize("mode", ["manual", "automatic"])
def test_refreshing_restores_generated_series_before_recalculating(data, tmp_path, mode):
    source = tmp_path / "macro.csv"
    _csv(data, source)
    s = Session()
    s.run(LoadData(str(source), time="time", freq="Q"))
    s.run(GenerateSeries("z", "x * 2", keep_updated=True))
    s.run(FitEquation("y ~ z"))
    s.set_mode(mode)
    _csv(data, source, bump=38.0)
    s.refresh("data")
    if mode == "manual":
        assert "fit" in s.stale()
        s.recompute()
    assert not s.stale() and "z" in s["data"].names
    clean = Dataset.read(str(source), time="time", freq="Q").derive(z="x * 2")
    pd.testing.assert_series_equal(s["fit"].resid, Equation("y ~ z").fit(clean).resid)


def test_a_refresh_that_fails_keeps_the_dataset_as_it_was(data, tmp_path):
    source = tmp_path / "macro.csv"
    _csv(data, source)
    s = Session()
    s.run(LoadData(str(source), time="time", freq="Q"))
    s.run(GenerateSeries("z", "x * 2"))
    fit = s.run(FitEquation("y ~ z"))
    s.set_mode("automatic")
    before, steps = s["data"], len([r for r in s.history if r.ok])
    _csv(data, source, bump=38.0).drop(columns=["x"]).to_csv(source, index=False)  # z can no longer be made
    with pytest.raises(PyMetrixError):
        s.refresh("data")
    assert s["data"] is before and "z" in s["data"].names
    assert s["fit"] is fit and not s.stale()
    assert len([r for r in s.history if r.ok]) == steps and not s.history[-1].ok


def _failing_refresh(data, tmp_path, mode):
    """A loaded dataset with a generated series and a fit on it; its source then loses the series the generated one is
    made from, so a refresh reads the file but fails to make ``z`` again, and is rolled back."""
    source = tmp_path / "macro.csv"
    _csv(data, source)
    s = Session()
    s.run(LoadData(str(source), time="time", freq="Q"))
    s.run(GenerateSeries("z", "x * 2", keep_updated=True))
    s.run(FitEquation("y ~ z"))
    s.set_mode(mode)

    def fail():
        _csv(data, source, bump=38.0).drop(columns=["x"]).to_csv(source, index=False)
        before = (s["data"], s["fit"], dict(s.versions), s.stale(), len([r for r in s.history if r.ok]))
        with pytest.raises(PyMetrixError):
            s.refresh("data")
        assert (s["data"], s["fit"], dict(s.versions), s.stale(), len([r for r in s.history if r.ok])) == before
        assert not s.history[-1].ok  # the failure stays in History

    return s, fail


@pytest.mark.parametrize("mode", ["manual", "automatic"])
def test_a_failed_refresh_keeps_the_step_to_redo(data, tmp_path, mode):
    s, fail = _failing_refresh(data, tmp_path, mode)
    _edit(s, ("y", ("2014Q1",), 42.0))
    s.undo()
    assert s["data"].frame.loc["2014Q1", "y"] != 42.0 and s.redo_blocked() is None
    fail()
    assert s.redo_blocked() is None
    s.redo()
    assert s["data"].frame.loc["2014Q1", "y"] == 42.0


@pytest.mark.parametrize("mode", ["manual", "automatic"])
def test_a_failed_refresh_keeps_the_last_step_undoable_when_undo_is_full(data, tmp_path, mode):
    s, fail = _failing_refresh(data, tmp_path, mode)
    for i in range(25):  # more steps than Undo keeps
        _edit(s, ("y", ("2014Q1",), float(i)))
    assert len(s._undo) == UNDO_STEPS and s.undo_blocked() is None
    fail()
    assert s.undo_blocked() is None and len(s._undo) == UNDO_STEPS
    s.undo()
    assert s["data"].frame.loc["2014Q1", "y"] == 23.0
    s.redo()
    assert s["data"].frame.loc["2014Q1", "y"] == 24.0


@pytest.mark.parametrize("mode", ["manual", "automatic"])
def test_a_failed_refresh_leaves_a_saved_project_saved(data, tmp_path, mode):
    s, fail = _failing_refresh(data, tmp_path, mode)
    save_project(s, tmp_path / "saved.pymx")
    assert not s.dirty
    fail()
    assert not s.dirty


def test_the_window_offers_undo_and_redo_after_a_failed_refresh(data, tmp_path, monkeypatch):
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from pymetrix.ui import qt as ui

    shown = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", lambda *args, **kwargs: shown.append(args[1:]))
    s, _ = _failing_refresh(data, tmp_path, "automatic")
    _edit(s, ("y", ("2014Q1",), 42.0))
    _edit(s, ("y", ("2014Q2",), 43.0))
    s.undo()
    window = ui.main_window(s)
    try:
        window.refresh()
        assert window.undo_action.isEnabled() and window.redo_action.isEnabled()
        _csv(data, tmp_path / "macro.csv").drop(columns=["x"]).to_csv(tmp_path / "macro.csv", index=False)
        window.open_refresh_data()
        window.refresh_data_dialog.accept()
        assert len(shown) == 1 and not s.history[-1].ok
        assert window.undo_action.isEnabled() and window.redo_action.isEnabled()
        window.redo_step()
        assert s["data"].frame.loc["2014Q2", "y"] == 43.0
    finally:
        s.dirty = False  # closing would ask to save
        window.close()


# -- projects: each load step's data -------------------------------------------------------------------------------


def _two_loads(data, tmp_path, frozen):
    source = tmp_path / "revision.csv"
    _csv(data, source)
    s = Session()
    s.run(LoadData(str(source), time="time", freq="Q"))
    fit = s.run(FitEquation("y ~ x"))
    if frozen:
        s.freeze("fit")
    _csv(data, source, bump=38.0)
    s.refresh("data")
    assert s["fit"] is fit and "fit" in s.stale(frozen=frozen)
    return s, fit, source


@pytest.mark.parametrize("frozen", [False, True], ids=["stale", "frozen"])
def test_reopening_replays_a_fit_on_the_data_it_was_made_from(data, tmp_path, frozen):
    s, fit, source = _two_loads(data, tmp_path, frozen)
    path = save_project(s, tmp_path / "two-loads.pymx")
    source.unlink()  # the project has what it needs
    reopened = load_project(path, trust=False)
    assert reopened.frozen == ({"fit"} if frozen else set())
    pd.testing.assert_frame_equal(reopened["data"].frame, s["data"].frame)
    np.testing.assert_allclose(reopened["fit"].params.values, fit.params.values)
    assert "fit" in reopened.stale(frozen=frozen)
    resaved = load_project(save_project(reopened, tmp_path / "again.pymx"), trust=False)  # and keeps it when saved again
    np.testing.assert_allclose(resaved["fit"].params.values, fit.params.values)


def test_loads_of_the_same_data_are_kept_once(data, tmp_path, monkeypatch):
    import datetime as _dt

    class _Frozen(_dt.datetime):  # each load records when it read the file: the same second for both reads here
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 1, 9, 0, 0, tzinfo=tz)

    monkeypatch.setattr(_dt, "datetime", _Frozen)
    source = tmp_path / "same.parquet"  # its series say when they were retrieved: reading it twice gives the same data
    stamped = {n: Variable(n, retrieved="2026-12-01T09:00:00") for n in data.names}
    Dataset.from_frame(data.frame, variables=stamped).write(str(source))
    s = Session()
    s.run(LoadData(str(source)))
    s.run(FitEquation("y ~ x"))
    s.refresh("data")  # the file unchanged
    with zipfile.ZipFile(save_project(s, tmp_path / "same.pymx")) as z:
        manifest = json.loads(z.read("manifest.json"))
        parquet = [n for n in z.namelist() if n.endswith(".parquet")]
    assert parquet == ["data/data.parquet"]
    assert set(manifest["loads"].values()) == {"data/data.parquet"}


def test_a_project_saved_before_load_snapshots_opens_as_it_did(data, tmp_path):
    s, fit, source = _two_loads(data, tmp_path, frozen=False)
    path = save_project(s, tmp_path / "new.pymx")
    old = tmp_path / "old.pymx"  # as written before each load step's data was kept: no "loads", no "loaded"
    with zipfile.ZipFile(path) as z, zipfile.ZipFile(old, "w") as out:
        for item in z.namelist():
            blob = z.read(item)
            if item == "manifest.json":
                manifest = json.loads(blob)
                manifest.pop("loads", None)
                blob = json.dumps(manifest).encode()
            elif item == "commands.json":
                blob = json.dumps([{k: v for k, v in e.items() if k != "loaded"} for e in json.loads(blob)]).encode()
            elif item.startswith("data/loads/"):
                continue
            out.writestr(item, blob)
    reopened = load_project(old, trust=False)
    pd.testing.assert_frame_equal(reopened["data"].frame, s["data"].frame)
    fresh = Equation("y ~ x").fit(s["data"])  # the one copy of the data it kept, as before
    np.testing.assert_allclose(reopened["fit"].params.values, fresh.params.values)


def test_a_setting_that_equals_an_objects_name_is_not_a_read():
    """A heatmap ordered by group, beside a dataset named ``group``: the choice is a setting, not the dataset."""
    from pymetrix.commands.surveillance import MakeSurveillanceHeatmap

    s = Session()
    s.objects["wide"] = Dataset.example("sample_macro")
    s.objects["group"] = Dataset.example("grunfeld")
    series = s["wide"].names[:3]
    s.run(MakeSurveillanceHeatmap(", ".join(series), data="wide", groups=f"a: {series[0]} {series[1]}; b: {series[2]}",
                                  order="group", name="ordered"))
    assert set(s.history[-1].reads) == {"wide"}
    s.objects["group"] = Dataset.example("grunfeld").derive(extra="invest * 2")
    assert "ordered" not in s.stale()


def test_settings_are_not_read_fields_but_text_fields_naming_objects_are():
    from pymetrix.commands.figures import FigureOptions
    from pymetrix.commands.session import _read_fields
    from pymetrix.commands.surveillance import MakeSurveillanceHeatmap

    heatmap = set(_read_fields(MakeSurveillanceHeatmap))
    assert "data" in heatmap
    assert not {"order", "series", "name"} & heatmap
    assert "source" in _read_fields(FigureOptions)  # a figure named in a text field is still an input
