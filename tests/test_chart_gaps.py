"""Missing periods and forecast intervals in charts, and what exported charts keep.

A dated series drawn as a line or band is put on its complete calendar first, so a period left out of its dates and a
blank value draw the same way: every period keeps its place on the date axis, and the figure's ``gaps`` option says
whether the line (and band) breaks there ("break", the default: no observation is implied) or is drawn straight
across ("connect": for drawing only, the data unchanged). A forecast's interval never starts before the forecast does,
whatever the setting; its central path may join the last actual value. Exported charts (PNG, SVG, reports) keep the
labels, the subtitle on the intervals, the forecast's start line and its footnote."""

import html
import json
import pickle
import zipfile

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("matplotlib")

from pymetrix import Dataset
from pymetrix.errors import SpecificationError
from pymetrix.figures import (
    Band,
    Figure,
    Line,
    Panel,
    _period_x,
    forecast_figure,
)

CALENDAR = pd.period_range("2023Q1", "2024Q4", freq="Q")
VALUES = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]  # 2024Q2 (position 5) is the missing period


def _blank() -> pd.Series:
    s = pd.Series(VALUES, index=CALENDAR, name="y")
    s.iloc[5] = np.nan
    return s


def _omitted() -> pd.Series:
    s = pd.Series(VALUES, index=CALENDAR, name="y")
    return s.drop(pd.Period("2024Q2", "Q"))


def _figure(s: pd.Series, gaps: str | None = None) -> Figure:
    fig = Figure((Panel((Band(s - 1, s + 1, "band"), Line(s, "y")),),))
    return fig if gaps is None else fig.with_options(gaps=gaps)


def _drawn(fig: Figure):
    ax = fig.draw().axes[0]
    line = next(l for l in ax.lines if l.get_label() == "y")
    band = ax.collections[0]
    return line, band


@pytest.mark.parametrize("make", [_blank, _omitted], ids=["blank", "omitted"])
def test_a_missing_period_keeps_its_place_and_breaks_the_line_by_default(make):
    fig = _figure(make())
    assert fig.gaps == "break"
    line, band = _drawn(fig)
    x = np.asarray(line.get_xdata(), float)
    assert np.allclose(x, np.asarray(_period_x(CALENDAR), float))  # every period of the calendar, in its place
    y = np.asarray(line.get_ydata(), float)
    assert np.isnan(y[5]) and np.allclose(np.delete(y, 5), np.delete(VALUES, 5))  # a gap: nothing drawn for 2024Q2
    assert len(band.get_paths()) == 2  # the band broken in two at the gap


@pytest.mark.parametrize("make", [_blank, _omitted], ids=["blank", "omitted"])
def test_connect_draws_straight_across_on_the_same_calendar(make):
    fig = _figure(make(), "connect")
    line, band = _drawn(fig)
    assert np.allclose(np.asarray(line.get_xdata(), float), np.asarray(_period_x(CALENDAR), float))
    assert np.allclose(np.asarray(line.get_ydata(), float), VALUES)  # 2024Q2 halfway between its neighbours: a straight line
    assert len(band.get_paths()) == 1
    assert fig.data()["y"].isna().sum() == (1 if make is _blank else 0)  # the figure's data unchanged
    assert len(fig.panels[0].layers[1].y) == (8 if make is _blank else 7)


def test_a_blank_and_an_omitted_period_draw_the_same():
    for gaps in ("break", "connect"):
        a, b = (_drawn(_figure(make(), gaps))[0] for make in (_blank, _omitted))
        assert np.allclose(np.asarray(a.get_xdata(), float), np.asarray(b.get_xdata(), float))
        assert np.allclose(np.asarray(a.get_ydata(), float), np.asarray(b.get_ydata(), float), equal_nan=True)


def test_gaps_is_checked_and_reaches_the_code_the_dialog_and_saved_figures(tmp_path):
    from pymetrix.commands import FigureOptions
    from pymetrix.saved import _decode_view, _encode_view

    with pytest.raises(SpecificationError, match="break"):
        _figure(_blank(), "join")
    fig = _figure(_omitted(), "connect")
    code = fig.matplotlib_code()
    assert "gaps='connect'" in code and "gaps='break'" in _figure(_omitted()).matplotlib_code()
    namespace: dict = {}
    exec(compile(code, "plotting", "exec"), namespace)  # the script draws the full calendar, joined
    ys = [np.asarray(l.get_ydata(), float) for l in namespace["fig"].axes[0].lines if l.get_label() == "y"]
    assert np.allclose(ys[0], VALUES)
    saved = _decode_view(json.loads(json.dumps(_encode_view(fig))))
    assert saved.gaps == "connect" and _decode_view(json.loads(json.dumps(_encode_view(_figure(_blank()))))).gaps == "break"
    assert pickle.loads(pickle.dumps(fig)).gaps == "connect"
    dialog = FigureOptions.for_figure("chart", fig, is_figure=True)
    assert dialog.gaps == "connect" and "gaps='connect'" in dialog.to_code()
    assert "gaps='connect'" in fig.describe()


def test_a_dataset_plot_breaks_at_an_omitted_quarter():
    frame = pd.DataFrame({"y": _omitted()}).rename_axis("time")
    data = Dataset.from_frame(frame)
    line = next(l for l in data.plot("y").draw().axes[0].lines if l.get_label() == "y")
    assert len(line.get_xdata()) == 8 and np.isnan(np.asarray(line.get_ydata(), float)[5])
    joined = data.plot("y", gaps="connect").draw().axes[0]
    assert not np.isnan(np.asarray(next(l for l in joined.lines if l.get_label() == "y").get_ydata(), float)).any()


# ---------------------------------------------------------------------------------------------
# a forecast's interval starts with the forecast


def _forecast_q3():
    history = pd.DataFrame({"y": np.linspace(1.0, 2.0, 10)}, index=pd.period_range("2022Q1", "2024Q2", freq="Q").rename("time"))
    ahead = pd.period_range("2024Q3", periods=4, freq="Q").rename("time")
    fc = pd.DataFrame({"y": [2.1, 2.2, 2.3, 2.4], "y_lower": [1.9, 1.9, 1.9, 1.9], "y_upper": [2.3, 2.5, 2.7, 2.9]}, index=ahead)
    return Dataset.from_frame(fc), Dataset.from_frame(history)


@pytest.mark.parametrize("gaps", ["break", "connect"])
def test_a_forecasts_interval_does_not_start_before_the_forecast(gaps):
    fc, data = _forecast_q3()
    fig = forecast_figure(fc, data).with_options(gaps=gaps)
    band = next(layer for layer in fig.panels[0].layers if isinstance(layer, Band))
    central = next(layer for layer in fig.panels[0].layers if isinstance(layer, Line) and layer.label == "forecast")
    assert band.lower.first_valid_index() == pd.Period("2024Q3", "Q")  # no interval in 2024Q2
    assert central.y.index[0] == pd.Period("2024Q2", "Q")  # the central path joins the last actual
    ax = fig.draw().axes[0]
    from matplotlib.dates import date2num

    start = float(date2num(_period_x(pd.PeriodIndex([pd.Period("2024Q3", "Q")])))[0])
    shaded = np.concatenate([p.vertices[:, 0] for p in ax.collections[0].get_paths()])
    assert shaded.min() >= start - 1e-9  # drawn from the first forecast period on


def test_a_fan_chart_has_no_band_before_the_forecast():
    from pymetrix.forecasting import fan_figure

    fc, data = _forecast_q3()
    paths = pd.DataFrame({"y": [2.1, 2.2, 2.3, 2.4], "y_se": [0.1, 0.2, 0.3, 0.4]}, index=fc.frame.index)
    fan = fan_figure(paths, data).panels[0].layers[0]
    assert all(lo.first_valid_index() == pd.Period("2024Q3", "Q") for lo in fan.lower)
    assert str(fan.center.index[0]) == "2024Q2"


# ---------------------------------------------------------------------------------------------
# exported charts keep their texts


@pytest.fixture(scope="module")
def forecast_chart():
    from pymetrix import demo
    from pymetrix._lineage import intervals_text

    session = demo("forecast_round")
    fc, data = session["fc"], session["data"]
    return forecast_figure(fc, data).with_options(subtitle=intervals_text(fc), title="Forecast")


def _texts(fig: Figure) -> list[str]:
    drawn = fig.draw()
    texts = [t.get_text() for t in (drawn._suptitle, drawn._supxlabel) if t is not None]
    for ax in drawn.axes:
        texts.append(ax.get_title(loc="left"))
        if ax.get_legend() is not None:
            texts += [t.get_text() for t in ax.get_legend().get_texts()]
    return texts


def test_an_exported_forecast_chart_keeps_its_labels_subtitle_start_and_footnote(forecast_chart, tmp_path):
    fig = forecast_chart
    assert "prediction intervals" in fig.subtitle and fig.footnote.startswith("Dashed line: the forecast starts in")
    wanted = [fig.panels[0].title, fig.subtitle, fig.footnote, "forecast"]
    assert fig.panels[0].title.startswith("Real GDP growth (gy), % a year")
    texts = _texts(fig)
    assert all(any(w in t for t in texts) for w in wanted)
    dashed = [l for ax in fig.draw().axes for l in ax.lines if l.get_linestyle() == "--"]
    assert len(dashed) == len(fig.panels)  # the forecast's start, in every panel
    svg = html.unescape(fig.save(str(tmp_path / "f.svg"), editable_text=True).read_text(encoding="utf-8"))
    assert all(w in svg for w in wanted)
    from PIL import Image

    png = Image.open(fig.save(str(tmp_path / "f.png")))
    assert "Real GDP growth (gy), % a year, annualised" in png.info["Description"]


def test_a_report_keeps_the_forecast_charts_texts(forecast_chart, tmp_path):
    from pymetrix.report import Report

    rep = Report("Round").add(forecast_chart, caption="The forecast")
    page = html.unescape((tmp_path / "r.html").read_text(encoding="utf-8") if rep.save(str(tmp_path / "r.html")) else "")
    assert "Real GDP growth (gy), % a year, annualised" in page and "Dashed line: the forecast starts in" in page
    pytest.importorskip("docx")
    rep.save(str(tmp_path / "r.docx"))
    with zipfile.ZipFile(tmp_path / "r.docx") as z:
        document = html.unescape(z.read("word/document.xml").decode("utf-8"))
    assert "Real GDP growth (gy), % a year, annualised" in document and "prediction intervals" in document


# ---------------------------------------------------------------------------------------------
# the session's default (set_figure_defaults), recorded where it changes a chart


@pytest.fixture
def built_in_defaults():
    from pymetrix import set_figure_defaults

    set_figure_defaults(reset=True)
    yield
    set_figure_defaults(reset=True)


def test_new_figures_take_the_sessions_default_and_their_own_setting_wins(built_in_defaults):
    from pymetrix import figure_defaults, set_figure_defaults

    assert figure_defaults() == {"gaps": "break"} and _figure(_omitted()).gaps == "break"
    previous = set_figure_defaults(gaps="connect")
    assert previous == {"gaps": "break"} and figure_defaults() == {"gaps": "connect"}
    made = _figure(_omitted())
    assert made.gaps == "connect" and np.allclose(np.asarray(_drawn(made)[0].get_ydata(), float), VALUES)
    assert _figure(_omitted(), "break").gaps == "break"  # its own setting overrides the default
    assert "gaps='connect'" in made.matplotlib_code()  # the code says what it was drawn with
    with pytest.raises(SpecificationError, match="break"):
        set_figure_defaults(gaps="join")
    set_figure_defaults(reset=True)
    assert figure_defaults() == {"gaps": "break"} and _figure(_omitted()).gaps == "break"
    assert made.gaps == "connect"  # a figure keeps the value it was made with


def test_the_default_is_a_recorded_step_that_a_script_and_a_project_replay(built_in_defaults, tmp_path):
    from pymetrix import set_figure_defaults
    from pymetrix.commands import (
        FigureDefaults,
        PlotSeries,
        Session,
        load_project,
        save_project,
    )

    s = Session()
    s.objects["data"] = Dataset.from_frame(pd.DataFrame({"y": _omitted()}).rename_axis("time"))
    s.run(FigureDefaults(gaps="connect"))
    s.run(PlotSeries("y", title="Joined"))
    assert "set_figure_defaults(gaps='connect')" in s.script() and s["figure"].gaps == "connect"
    set_figure_defaults(reset=True)  # another machine: no preference
    frame = pd.DataFrame({"y": _omitted()}).rename_axis("time")
    namespace = {"data": Dataset.from_frame(frame)}
    exec(compile(s.script(), "session", "exec"), namespace)  # noqa: S102 - the session's own script
    assert namespace["figure"].gaps == "connect"
    set_figure_defaults(reset=True)
    path = save_project(s, tmp_path / "joined.pymx")
    set_figure_defaults(gaps="break")
    reopened = load_project(path)
    assert reopened["figure"].gaps == "connect"
