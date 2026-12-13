"""The desktop QA review's findings (off-screen Qt where it needs a window): the Start window's one obvious path (Open
forecast demo, with Open the walkthrough beside it, the other ways in below), the empty History and Immediate panels
given less room at first, forecast charts that name each series by its label and units and mark where the forecast
starts, an imported Dynare model's Commands view that says its commands were read, not run, and a History Code column
wide enough for the recorded Python."""

import os

import pytest

from pymetrix import Dataset
from pymetrix.commands import FitEquation, LoadExample, Session


@pytest.fixture(scope="module")
def round_session():
    from pymetrix import demo

    return demo("forecast_round")


# ---------------------------------------------------------------------------------------------
# charts: labels, units and the forecast's start


def test_a_log_of_a_labelled_series_is_labelled():
    data = Dataset.example("sample_macro").with_series(ly="log(y)", other="log(y) + 1")
    assert data.variables["y"].label == "GDP"
    assert data.variables["ly"].label == "Log of GDP" and data.variables["ly"].units == "log of currency units"
    assert data.variables["other"].label == ""  # any other formula: no label made up
    derived = Dataset.example("sample_macro").derive(lc="log(c)")
    assert derived.variables["lc"].label == "Log of Consumption"


def test_the_demos_data_describe_the_forecast_variables(round_session):
    data = round_session["data"]
    assert [data.variables[v].label for v in ("gy", "pi", "r")] == ["Real GDP growth", "PCE inflation", "Federal funds rate"]


def _titles(data):  # each panel as the round's chart names it: the label, the name and the units, from the data
    return [f"{data.variables[v].label} ({v}), {data.variables[v].units}" for v in ("gy", "pi", "r")]


def _start_lines(fig):
    from pymetrix.figures import Rule

    return [[layer.y for layer in p.layers if isinstance(layer, Rule) and layer.vertical and layer.style == "--"] for p in fig.panels]


def test_the_rounds_fan_chart_names_each_series_and_marks_the_forecast_start(round_session):
    rnd = round_session["forecast_round"]
    fig = rnd.plot()
    TITLES = _titles(round_session["data"])
    assert [p.title for p in fig.panels] == TITLES
    first = str(rnd.paths.index[0])
    assert _start_lines(fig) == [[first]] * 3  # a dashed line at the first forecast period, in every panel
    assert fig.footnote == f"Dashed line: the forecast starts in {first}, after data to {rnd.data_end}."
    mpl = fig.draw()
    axes = [ax for ax in mpl.axes if ax.get_visible()]
    assert axes[0].get_title(loc="left") == TITLES[0]
    from matplotlib import dates

    start = dates.date2num(rnd.paths.index[0].start_time)
    for ax in axes:
        dashed = [ln for ln in ax.get_lines() if ln.get_linestyle() == "--"]
        assert any(dates.date2num(ln.get_xdata()[0]) == start if not isinstance(ln.get_xdata()[0], float)
                   else ln.get_xdata()[0] == start for ln in dashed)
    assert any("the forecast starts in" in t.get_text() for t in mpl.texts)


def test_the_figure_code_draws_the_labels_and_the_start_line(round_session):
    from pymetrix.figure_code import matplotlib_code

    code = matplotlib_code(round_session["forecast_round"].plot())
    assert repr(_titles(round_session["data"])[0]) in code
    first = str(round_session["forecast_round"].paths.index[0])  # 2026Q4: after the data
    assert f"axvline(pd.Period('{first}').start_time" in code and f"the forecast starts in {first}" in code
    exec(code, {})  # the code runs


def test_a_forecasts_chart_names_its_series_and_marks_the_start(round_session):
    from pymetrix.figures import forecast_figure

    fig = forecast_figure(round_session["fc"], round_session["data"])
    first = str(round_session["fc"].frame.index[0])
    assert fig.panels[0].title == _titles(round_session["data"])[0]
    assert _start_lines(fig)[0] == [first] and fig.footnote.startswith(f"Dashed line: the forecast starts in {first}")
    alone = forecast_figure(round_session["fc"])  # no history shown: nothing to mark
    assert _start_lines(alone)[0] == [] and alone.footnote == ""


def test_unlabelled_series_keep_their_names():
    from pymetrix.figures import _described_name

    data = Dataset.example("sample_macro").with_series(z="y * 2")
    assert _described_name("z", data) == ("z", "")
    assert _described_name("y", data) == ("GDP (y)", "currency units")
    assert _described_name("x", {"x": {"label": "", "units": "%"}}) == ("x", "%")


def test_a_stored_round_keeps_its_labels(round_session, tmp_path):
    from pymetrix.forecasting import ForecastStore

    store = ForecastStore(tmp_path)
    rnd = round_session["forecast_round"]
    assert rnd.labels["gy"]["label"] == "Real GDP growth" and rnd.labels["gy"]["units"].startswith("% a year")
    store.save(rnd)
    loaded = store.load(rnd.name)
    assert dict(loaded.labels) == {k: dict(v) for k, v in rnd.labels.items()}
    assert loaded.plot().panels[0].title == _titles(round_session["data"])[0]


# ---------------------------------------------------------------------------------------------
# an imported Dynare model's Commands view


def test_an_imported_dynare_models_commands_say_they_were_read_not_run():
    from pymetrix.models.dynare import read_mod
    from pymetrix.views import DYNARE_COMMANDS_NOTE, sections

    dyn = read_mod("var y; varexo e; parameters a; a = 0.5; model; y = a*y(-1) + e; end; "
                   "shocks; var e; stderr 0.1; end; steady; stoch_simul(order=1, irf=20) y;")
    table = dict(sections(dyn))["Commands"]
    assert "read, not run" in table.title and table.notes == (DYNARE_COMMANDS_NOTE,)
    assert "without running them" in DYNARE_COMMANDS_NOTE and "Rational expectations" in DYNARE_COMMANDS_NOTE
    assert [r[0] for r in table.rows] == ["steady", "stoch_simul(order=1, irf=20) y"]


# ---------------------------------------------------------------------------------------------
# the app


@pytest.fixture
def app():
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _settle(app, n=30):
    for _ in range(n):
        app.processEvents()


def test_the_start_window_has_one_obvious_path(app, first_run):
    from pymetrix.ui.qt import main_window
    from pymetrix.welcome import slide

    forecast = slide("forecast")
    FIRST_DEMO, FIRST_WALKTHROUGH = forecast.primary.target, forecast.secondary.target

    window = main_window(Session())
    helped = []
    try:
        window.resize(1366, 768)
        window.show()
        _settle(app)
        sub = window.start_page
        tour = sub.welcome
        assert tour.current().id == "forecast"  # the first task: the forecast demo and its walkthrough
        demo_button, walk = tour.primary, tour.secondary
        assert demo_button.text() == forecast.primary.label and walk.text() == forecast.secondary.label
        assert demo_button.font().bold() and demo_button.isDefault() and not walk.font().bold()
        # beside each other, or the guide under the demo where the two do not fit (a wider font), above the other ways in
        first, then = demo_button.mapTo(sub, demo_button.rect().topLeft()), walk.mapTo(sub, walk.rect().topLeft())
        assert first.y() == then.y() or (first.y() < then.y() and first.x() == then.x())
        other = sub.buttons["Load example data…"]
        assert other.mapTo(sub, other.rect().topLeft()).y() > demo_button.mapTo(sub, demo_button.rect().topLeft()).y()
        assert not other.font().bold() and not sub.buttons["Open a project…"].font().bold()
        from pymetrix import howto

        assert FIRST_WALKTHROUGH in {p.id for p in howto.pages()}  # the forecast round's how-to
        walk.click()  # the how-to opens; the Start window stays, its demo a click away
        _settle(app, 5)
        from PySide6.QtWidgets import QWidget

        helps = [w for w in window.findChildren(QWidget) if w.isWindow() and w.windowTitle() == "PyMetrix help"]
        assert len(helps) == 1 and helps[0].isVisible() and window.start_page is sub and sub.isVisible()
        view = next(w for w in helps[0].findChildren(QWidget) if hasattr(w, "current") and callable(w.current))
        assert view.current() == f"pymetrix:topic/{FIRST_WALKTHROUGH}" and "forecast round" in view.text.toPlainText().lower()
        for w in helps:
            helped.append(w)
        demo_button.click()
        _settle(app)
        session = window.state["session"]
        assert session.demo == FIRST_DEMO and FIRST_DEMO in session.objects
    finally:
        for w in helped:
            w.close()
        window.state["session"].dirty = False
        window.close()


def test_the_start_window_without_a_way_to_open_demos_says_so(app):
    from pymetrix.ui.qt import main_window, start_page

    s = Session()
    s.run(LoadExample())
    window = main_window(s)  # no Start window of its own: it has data
    try:
        sub = start_page(window, lambda *a: None, lambda *a: None, lambda *a: None)  # no open_demo
        assert "Load example data…" in sub.buttons
        sub.welcome.primary.click()  # Open forecast demo: said on the card, the window stays
        assert not sub.isHidden() and "cannot be opened from here" in sub.welcome.problem.text()
        sub.close()
    finally:
        window.state["session"].dirty = False
        window.close()


def test_empty_history_and_immediate_panels_start_small(app, first_run):
    from pymetrix.ui.qt import EMPTY_BOTTOM, main_window

    window = main_window(Session())
    try:
        window.resize(1366, 768)
        window.show()
        _settle(app)
        from PySide6.QtWidgets import QDockWidget

        docks = {d.objectName(): d for d in window.findChildren(QDockWidget)}
        immediate, objects, history = docks["immediate"], docks["objects"], docks["history"]
        assert window.layout_fit["pending"] and window.layout_fit["empty"]
        assert immediate.height() <= EMPTY_BOTTOM + 40  # its tab bar aside
        assert history.height() < 0.6 * objects.height()  # an empty History a third of the column
        session = window.state["session"]
        session.run(LoadExample())  # the first step: the panels at their usual sizes
        window.refresh()
        _settle(app)
        assert not window.layout_fit["empty"]
        assert immediate.height() > EMPTY_BOTTOM + 10 and abs(history.height() - objects.height()) <= 0.2 * objects.height()
    finally:
        window.state["session"].dirty = False
        window.close()


@pytest.fixture(params=("default", "wide", "windows"))
def look(request, app):
    """This machine's font and style, a wider font, and Windows' style (tests/_fit_check.py)."""
    import _fit_check as fc

    with fc.look(request.param) as name:
        yield name


def test_the_history_code_column_shows_the_recorded_python(app, look):
    from pymetrix.ui.history_qt import CODE, HistoryPanel

    s = Session()
    s.run(LoadExample())
    s.run(FitEquation("c ~ y + i + g", name="a_long_equation_name"))
    panel = HistoryPanel(print, print, print, print)
    panel.resize(270, 300)  # the History panel's width on a laptop
    panel.show()
    panel.show_session(s)
    _settle(app, 5)
    header = panel.header()
    assert header.logicalIndex(header.count() - 1) == CODE  # Code last, after From and Made
    longest = panel.sizeHintForColumn(CODE)  # its longest line, in this machine's font and style
    metrics = panel.fontMetrics()
    for row in range(panel.topLevelItemCount()):
        assert longest >= metrics.horizontalAdvance(panel.topLevelItem(row).text(CODE))

    def check() -> None:
        """The design, whatever the font: From and Made within their shares of the panel; Code as wide as its longest
        line or the rest of the panel, whichever is wider; the panel scrolls sideways exactly when Code is wider."""
        room = panel.viewport().width()
        others = sum(panel.columnWidth(c) for c in (0, 1, 3, 4) if not panel.isColumnHidden(c))
        assert panel.columnWidth(1) <= max(48, round(0.3 * room)) and panel.columnWidth(3) <= max(48, round(0.2 * room))
        assert panel.columnWidth(CODE) == max(longest, room - others), (panel.columnWidth(CODE), longest, room, others)
        assert (others + panel.columnWidth(CODE) > room) == (panel.horizontalScrollBar().maximum() > 0)

    check()  # a 270-pixel panel: Code as wide as its longest line, scrolled to
    assert panel.columnWidth(CODE) == longest and panel.horizontalScrollBar().maximum() > 0
    for width in (600, 900, 3000):  # wider panels: Code its longest line, or the rest of the panel where that is wider
        panel.resize(width, 300)
        _settle(app, 5)
        check()
    assert panel.horizontalScrollBar().maximum() == 0  # 3000 pixels: no line wider than that
    panel.close()
