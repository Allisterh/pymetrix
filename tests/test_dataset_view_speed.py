"""A dataset's window opens in a moment whatever its size, and shows, copies and exports what it did.

Its Data view was a table widget filled with one item a cell before the window opened: a 36,000 × 16 panel took 17.5
seconds (the app frozen meanwhile) and a 240,000 × 64 one did not open in 20. The view is now a model over the data,
each cell formatted when it is drawn (``pymetrix.ui.table_model``), and a graph is drawn when its view is first picked.
Timed here with generous slack (about 0.3 s and 1.7 s on a 4-core Linux machine, bounds of 4 s and 30 s); the rest checks that the cells read,
align, sort and copy as the table widget's did."""

import os
import time

import numpy as np
import pandas as pd
import pytest

QtWidgets = pytest.importorskip("PySide6.QtWidgets")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtCore  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402

from pymetrix import Dataset  # noqa: E402
from pymetrix.commands import Session  # noqa: E402
from pymetrix.output import Table  # noqa: E402

RIGHT = Qt.AlignmentFlag.AlignRight


@pytest.fixture
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _panel(entities: int, width: int) -> Dataset:
    """``entities`` entities of 120 months each (2000-01 to 2009-12), ``width`` normal series: 120 × entities rows."""
    rng = np.random.default_rng(673 + entities)
    months = pd.period_range("2000-01", periods=120, freq="M").to_timestamp()
    frame = pd.DataFrame(rng.normal(size=(120 * entities, width)), columns=[f"v{j:02}" for j in range(width)])
    frame.insert(0, "date", np.tile(months, entities))
    frame.insert(0, "entity", np.repeat(np.arange(entities, dtype=np.int32), 120))
    return Dataset.from_frame(frame, time="date", entity="entity", freq="M")


def _open(app, data: Dataset) -> tuple[float, float, object, object]:
    """The dataset's window opened in the app, as Window → its name does: (seconds until it is shown, delay of the first
    event queued before, the window's views, the main window)."""
    from pymetrix.ui.qt import main_window

    s = Session()
    s.objects["data"] = data
    window = main_window(s)
    window.show()
    app.processEvents()
    ticks = []
    QtCore.QTimer.singleShot(0, lambda: ticks.append(time.perf_counter()))
    began = time.perf_counter()
    window.show_object("data")
    app.processEvents()
    took = time.perf_counter() - began
    return took, (ticks[0] - began) if ticks else took, window.mdi.activeSubWindow().widget(), window


def _close(window) -> None:
    window.state["session"].dirty = False
    window.close()


@pytest.mark.timing
@pytest.mark.parametrize(("entities", "width", "bound"), [(300, 16, 4.0), (2000, 64, 30.0)])
def test_a_large_panel_opens_in_a_moment(app, entities, width, bound):
    """36,000 × 16 (17.5 s before) under 4 s, 240,000 × 64 (not done in 20 s before; filled a cell at a time, as
    17.5 s for 576,000 cells, its 15.4 million would take minutes) under 30 s: over 10 times what a 4-core Linux
    machine takes, as a macOS runner busy with the other test processes has taken 13 to 16 s. The GUI's first queued
    event waits no longer than the window takes. The best of up to three openings (the marker's rule): a loaded
    runner's first opening also pays for what is made once."""
    data = _panel(entities, width)
    for attempt in range(3):
        took, delay, tabs, window = _open(app, data)
        try:
            grid = tabs.grids["Data"]
            assert (grid.rowCount(), grid.columnCount()) == (120 * entities, width)
            last = grid.item(grid.rowCount() - 1, width - 1)
            assert last.text() and last.data(Qt.ItemDataRole.UserRole) == data.frame.iat[-1, -1]  # the last cell, as any
            print(f"dataset view {120 * entities:,} × {width}: {took:.3f} s, first event after {delay:.3f} s")
        finally:
            _close(window)
        if took < bound and delay < bound:
            break
    assert took < bound and delay < bound, f"{took:.1f} s, first event after {delay:.1f} s, the last of three tries"


def _remember_no_view() -> None:
    """No view remembered for a dataset's window (it opens on the view picked last): it opens on its first."""
    QtCore.QSettings(QtCore.QSettings.defaultFormat(), QtCore.QSettings.Scope.UserScope, "pymetrix",
                     "desktop").remove("result_views/Dataset")


def test_the_graph_is_drawn_when_its_view_is_first_picked(app, monkeypatch):
    from pymetrix.ui import qt
    from pymetrix.ui.view_switcher import LaterView

    drawn = []
    original = qt.figure_view
    monkeypatch.setattr(qt, "figure_view", lambda *a, **k: (drawn.append(a[1]), original(*a, **k))[1])
    _remember_no_view()
    data = Dataset.example("sample_macro")
    tabs = qt.object_view(data, name="data")
    assert "Graph" in tabs.titles() and tabs.current_title() != "Graph"
    graph = tabs.widget(tabs.titles().index("Graph"))
    assert isinstance(graph, LaterView) and graph.view is None and drawn == []  # not drawn with the window
    assert tabs.figures["Graph"] is not None  # the figure itself is there, to export or edit
    tabs.zoom_in()  # zoomed before the graph is drawn: drawn at the zoom
    assert tabs.select("Graph")
    assert drawn == ["Graph"] and graph.view is not None and graph.canvas is graph.view.canvas
    assert graph.canvas.figure.dpi == pytest.approx(graph.canvas.base_dpi * tabs.zoom_factor()) and tabs.zoom_factor() > 1
    tabs.select("Data")
    tabs.select("Graph")
    assert drawn == ["Graph"]  # once


def test_a_window_that_opens_on_its_graph_draws_it(app):
    from pymetrix.ui.qt import object_view

    data = Dataset.example("sample_macro")
    figure = data.plot(layout="each")
    tabs = object_view(figure, name="chart")
    assert tabs.currentWidget().view is not None and callable(tabs.currentWidget().save_chart)


def _small() -> Table:
    """A table with what a result table holds: numbers of every size, a p-value column, integers, text, gaps."""
    return Table(["coef", "p>|t|", "n", "note"],
                 [[0.123456789, 3.2e-7, 12, "first"], [-1234567.891, 0.0412345, 7, ""],
                  [float("nan"), 0.5, 0, "third"], [2.5e-6, float("nan"), 30, "x"]],
                 index=["a", "b", "c", "d"], title="Estimates")


def test_the_cells_read_and_align_as_the_table_widget_showed_them(app):
    from pymetrix.ui.qt import object_view

    tabs = object_view(_small(), name="t")
    grid = tabs.grids["Table"]
    assert [grid.horizontalHeaderItem(c).text() for c in range(4)] == ["coef", "p>|t|", "n", "note"]
    assert [grid.horizontalHeaderItem(c).toolTip() for c in range(4)] == ["coef", "p>|t|", "n", "note"]
    assert [grid.verticalHeaderItem(r).text() for r in range(4)] == ["a", "b", "c", "d"]
    shown = [[grid.item(r, c).text() for c in range(4)] for r in range(4)]
    assert shown == [["0.1235", "<0.0001", "12", "first"], ["-1.2346e+06", "0.0412", "7", ""],
                     ["", "0.5000", "0", "third"], ["2.5000e-06", "", "30", "x"]]
    for c in range(3):  # numbers right-aligned, their headers too; text as it is
        assert grid.item(0, c).textAlignment() & RIGHT and grid.horizontalHeaderItem(c).textAlignment() & RIGHT
    assert not grid.item(0, 3).textAlignment() & RIGHT and not grid.horizontalHeaderItem(3).textAlignment() & RIGHT
    assert grid.item(0, 0).data(Qt.ItemDataRole.UserRole) == 0.123456789
    assert grid.item(0, 3).data(Qt.ItemDataRole.UserRole) is None
    assert grid.item(4, 0) is None and grid.horizontalHeaderItem(4) is None  # past the end, as a table widget
    plain = object_view(Table(["name", "value"], [["x", 1.5], ["y", 2]]), name="u").grids["Table"]
    assert plain.verticalHeaderItem(0) is None and plain.model().headerData(1, Qt.Orientation.Vertical) == "2"  # numbered


def test_copying_gives_the_numbers_at_full_precision(app):
    from pymetrix.ui.qt import _copy_text, _selected_text, object_view

    tabs = object_view(_small(), name="t")
    grid = tabs.grids["Table"]
    assert [_copy_text(grid.item(0, c)) for c in range(4)] == ["0.123456789", "3.2e-07", "12", "first"]
    assert _copy_text(grid.item(2, 0)) == "nan" and _copy_text(None) == ""
    grid.setRangeSelected(QtWidgets.QTableWidgetSelectionRange(0, 0, 1, 1), True)
    assert _selected_text(grid) == "\tcoef\tp>|t|\na\t0.123456789\t3.2e-07\nb\t-1234567.891\t0.0412345"
    grid.clearSelection()
    grid.item(3, 2).setSelected(True)
    assert grid.item(3, 2).isSelected() and _selected_text(grid) == "\tn\nd\t30"
    texts = tabs.copy_texts["Table"]  # Copy and Copy as: the whole table, made when asked for
    assert texts["excel"] == _small().to_csv(sep="\t") and texts["markdown"] == _small().to_markdown()
    assert texts["values"] == _small().to_csv(sep="\t", header=False) and set(texts) == {"excel", "values", "markdown", "python"}


def test_sorting_the_view_keeps_each_rows_heading_and_the_table(app):
    from pymetrix.ui.qt import _selected_text, object_view

    tabs = object_view(_small(), name="t")
    grid = tabs.grids["Table"]
    grid.sort_by(0, False)  # largest first, missing values last
    assert [grid.verticalHeaderItem(r).text() for r in range(4)] == ["a", "d", "b", "c"]
    assert grid.item(0, 0).text() == "0.1235" and grid.item(3, 3).text() == "third" and grid.sorted_by == (0, False)
    grid.item(1, 0).setSelected(True)
    assert _selected_text(grid) == "\tcoef\nd\t2.5e-06"
    assert list(tabs.tables["Table"].index) == ["a", "b", "c", "d"]  # what Export writes: the table, in its order
    grid.sort_by(None, True)
    assert [grid.verticalHeaderItem(r).text() for r in range(4)] == ["a", "b", "c", "d"] and grid.sorted_by is None


def test_a_numbered_table_sorted_copies_each_rows_own_number(app):
    """A table without row labels is numbered 1, 2, 3; sorted, each row keeps its number, and Copy selected cells gives
    that number, as shown, not the row's place on screen."""
    from pymetrix.ui.qt import _selected_text, object_view

    grid = object_view(Table(["x", "y"], [[1.0, 10.0], [3.0, 30.0], [2.0, 20.0]]), name="u").grids["Table"]
    grid.sort_by(0, False)
    shown = [grid.model().headerData(r, Qt.Orientation.Vertical) for r in range(3)]
    assert shown == ["2", "3", "1"]
    grid.setRangeSelected(QtWidgets.QTableWidgetSelectionRange(0, 0, 0, 1), True)
    assert _selected_text(grid) == "\tx\ty\n2\t3.0\t30.0"


def test_the_data_view_shows_and_exports_every_row_of_the_dataset(app, tmp_path, monkeypatch):
    from pymetrix.ui.qt import _copy_text, object_view

    data = _panel(30, 3)  # 3,600 rows: more than are measured one by one
    tabs = object_view(data, name="data")
    grid = tabs.grids["Data"]
    frame = data.in_sample()
    assert (grid.rowCount(), grid.columnCount()) == frame.shape
    assert [grid.horizontalHeaderItem(c).text() for c in range(3)] == ["v00", "v01", "v02"]
    assert grid.verticalHeaderItem(0).text() == "0 2000-01" and grid.verticalHeaderItem(3599).text() == "29 2009-12"
    last = frame.iat[3599, 2]
    assert grid.item(3599, 2).text() == f"{last:.4f}" and _copy_text(grid.item(3599, 2)) == repr(float(last))
    exported = tabs.tables["Data"]  # Export… writes this: every row, whatever the view shows or how it is sorted
    grid.sort_by(1, True)
    assert exported.shape == frame.shape and np.array_equal(exported.to_numpy(), frame.to_numpy())
    assert list(exported.index[:2]) == ["0 2000-01", "0 2000-02"]
    path = tmp_path / "data.csv"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), ""))
    page = tabs.widget(tabs.titles().index("Data"))
    next(b for b in page.findChildren(QtWidgets.QPushButton) if b.text() == "Export…").click()
    assert len(pd.read_csv(path)) == len(frame)
