"""Forecasts and outturns: Backtest.plot and backtest_figure draw a backtest's forecasts at one horizon against what
happened, one backtest or several in one chart; the Backtest window's Forecasts and outturns view; and Forecast > Plot
forecasts and outturns..., recorded as a step and replayed from its script. Drawn offscreen."""

import os

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, Equation, backtest, backtest_figure
from pymetrix.errors import NotFoundError, SpecificationError
from pymetrix.figures import Band, Line

ORIGINS = ("2016Q1", "2021Q4")


@pytest.fixture(scope="module")
def data():
    return Dataset.example("sample_macro")


@pytest.fixture(scope="module")
def pair(data):
    ar = backtest(Equation("c ~ c[-1]").fit(data), data, ORIGINS, horizon=2, label="ar")
    wy = backtest(Equation("c ~ c[-1] + y[-1]").fit(data), data, ORIGINS, horizon=2, label="wy")
    return ar, wy


def _line(figure, label):
    return next(layer for layer in figure.panels[0].layers if isinstance(layer, Line) and layer.label == label)


@pytest.mark.reference("backtest_figure", ref="hand calculation",
                       what="the forecasts and outturns drawn, the 90% interval as 1.645 standard deviations, the RMSE", tol="1e-12")
def test_one_backtest_its_forecasts_outturns_and_interval(pair):
    ar, _ = pair
    figure = ar.plot(horizon=2)
    rows = ar.errors[ar.errors["horizon"] == 2].set_index("target")
    forecast, outturn = _line(figure, "ar").y, _line(figure, "outturn").y
    assert np.allclose(forecast.loc[rows.index].to_numpy(), rows["forecast"].to_numpy(float), rtol=0, atol=1e-12)
    assert np.allclose(outturn.loc[rows.index].to_numpy(), rows["actual"].to_numpy(float), rtol=0, atol=1e-12, equal_nan=True)
    band = next(layer for layer in figure.panels[0].layers if isinstance(layer, Band))  # normal densities: the 90% interval
    half = 1.6448536269514722 * rows["sd"].to_numpy(float)
    assert np.allclose(band.upper.loc[rows.index].to_numpy() - rows["forecast"].to_numpy(float), half, rtol=1e-12)
    rmse = float(np.sqrt(np.mean(rows["error"].dropna() ** 2)))
    assert f"RMSE: ar {rmse:.3g}." in figure.footnote.replace("\n", " ")
    assert figure.title == "Forecasts and outturns of c, 2 quarters ahead"
    assert ar.plot().title.endswith("1 quarter ahead")  # the first horizon by default


def test_several_backtests_in_one_chart(pair):
    ar, wy = pair
    figure = backtest_figure({"AR": ar, "with y": wy}, "c", horizon=1, title="Which forecast?")
    labels = [layer.label for layer in figure.panels[0].layers]
    assert labels == ["outturn", "AR", "with y"] and figure.title == "Which forecast?"  # no interval for several
    assert backtest_figure([ar, wy], "c", horizon=1).panels[0].layers[1].label == "ar"  # a sequence: named by its labels
    with pytest.raises(NotFoundError):
        backtest_figure(ar, "c", horizon=5)  # forecast only two ahead
    with pytest.raises(SpecificationError):
        backtest_figure({}, "c")


def test_backtests_scored_against_different_outturns_are_refused(pair, data):
    ar, wy = pair
    revised = data.frame["c"] + 1.0
    with pytest.raises(SpecificationError):
        backtest_figure({"ar": ar, "wy": wy.with_outturn(revised)}, "c", horizon=1)


def test_probability_forecasts_shade_the_event(data):
    frame = data.frame.copy()
    frame["down"] = (frame["c"].diff() < frame["c"].diff().median()).astype(float)
    binary = Dataset.from_frame(frame)
    from pymetrix import ML, Logit

    fit = Equation("down ~ dlog(y)[-1]", family=Logit()).fit(binary, method=ML())
    bt = backtest(fit, binary, ORIGINS, horizon=1, label="logit")
    figure = bt.plot()
    events = bt.errors.set_index("target")["actual"]
    expected = tuple((a, b) for a, b, _ in __import__("pymetrix.figures", fromlist=["_runs"])._runs(events))
    assert tuple((a, b) for a, b, _ in figure.shade) == expected and len(expected) > 1
    assert figure.ylim == (0.0, 1.0) and "Brier score: logit" in figure.footnote.replace("\n", " ")
    assert [layer.label for layer in figure.panels[0].layers] == ["logit"]  # no outturn line: the shading is the outturn


def test_the_window_and_drawing_offscreen(pair):
    pytest.importorskip("matplotlib")
    from pymetrix.views import view_sections

    ar, _ = pair
    sections = dict(view_sections(ar))
    assert list(sections)[:3] == ["Accuracy", "Forecasts and outturns", "Graph"]
    axes = sections["Forecasts and outturns"].draw().axes
    assert axes and len(axes[0].get_lines()) >= 2
    assert ar.plot_accuracy().panels[0].xlabel == "horizon"  # the RMSE by horizon, what plot() drew before


def test_the_dialog_records_a_step_that_replays(data, tmp_path):
    from pymetrix.commands import FitEquation, LoadExample, PlotBacktests, RunBacktest, Session

    s = Session()
    s.run(LoadExample("sample_macro", name="data"))
    s.run(FitEquation("c ~ c[-1]", name="ar"))
    s.run(FitEquation("c ~ c[-1] + y[-1]", name="wy"))
    for name in ("ar", "wy"):
        s.run(RunBacktest(name, *ORIGINS, horizon=2, name=f"bt_{name}"))
    assert PlotBacktests("bt_ar", variable="nothing").validate(s)  # said in the dialog
    assert PlotBacktests("", variable="c").validate(s) and PlotBacktests("data", variable="c").validate(s)
    command = PlotBacktests("bt_ar, bt_wy", variable="c", horizon=2, name="chart")
    assert command.validate(s) == []
    s.run(command)
    assert s.history[-1].ok and [layer.label for layer in s["chart"].panels[0].layers] == ["outturn", "bt_ar", "bt_wy"]
    script = s.script()
    assert "chart = backtest_figure({'bt_ar': bt_ar, 'bt_wy': bt_wy}, variable='c', horizon=2)" in script
    namespace: dict = {}
    exec(compile(script, "script", "exec"), namespace)  # noqa: S102 - the session's own script
    again = namespace["chart"]
    assert np.allclose(_line(again, "bt_wy").y.to_numpy(float), _line(s["chart"], "bt_wy").y.to_numpy(float), equal_nan=True)
    from pymetrix.ui.next_steps import NEXT_STEPS

    assert NEXT_STEPS["Backtest"][0][1:3] == ("PlotBacktests", "backtests")


def test_the_dialog_round_trip_offscreen(data):
    """The dialog filled in from a step shows the code the step records, and its fields give the step back."""
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from pymetrix.commands import FitEquation, PlotBacktests, RunBacktest, Session
    from pymetrix.ui.qt import command_dialog

    s = Session()
    s.objects["data"] = data
    s.run(FitEquation("c ~ c[-1]", name="ar"))
    s.run(RunBacktest("ar", *ORIGINS, horizon=2, name="bt_ar"))
    step = PlotBacktests("bt_ar", variable="c", horizon=2, title="AR", name="chart")
    dialog = command_dialog(PlotBacktests, s, initial=step)
    try:
        assert dialog.code_text() == step.to_code()
        assert dialog.code_text() == "chart = bt_ar.plot('c', horizon=2, title='AR')" or "backtest_figure(bt_ar" in dialog.code_text()
    finally:
        dialog.close()


def test_period_axis_kept_where_targets_are_missing(pair):
    ar, _ = pair
    figure = ar.plot()
    y = _line(figure, "ar").y
    assert isinstance(y.index, pd.PeriodIndex) and y.index.is_monotonic_increasing
