"""Getting from one step to the next, from the independent menu review of 0.1.0a24.

The review kept the top menus and the Model menu's order; what it found weak was the way between steps: a forecast's
Next menu did not offer a forecast round, the Forecast toolbar started at Make round, nowcasting was twenty items deep
in Estimate → Mixed frequency (and "as of" found nothing), a dataset could not be exported nor a chart saved from the
menus or Find anything, and four labels did not say how they differ from their neighbours.
"""

import os

import pytest

pytest.importorskip("statsmodels")

from pymetrix import VAR, Dataset  # noqa: E402
from pymetrix.commands import Session  # noqa: E402
from pymetrix.ui.next_steps import steps_for  # noqa: E402

RENAMED = {"Generate series": "Calculate series…", "Derived series": "Calculate series…",
           "Calculate series (fixed values)": "Calculate series…", "Create derived series (keeps formula)": "Calculate series…",
           "Derived series for each selected series": "Calculate series…",
           "Set sample": "Set active sample…", "New sample": "Create named sample…"}


@pytest.fixture(scope="module")
def forecast():
    data = Dataset.example("sample_macro").with_series(ly="100*log(y)", lc="100*log(c)")
    return VAR(["ly", "lc"], lags=2).fit(data, span=("2000Q1", "2019Q4")).forecast(data, ("2023Q1", "2024Q4"))


def test_a_forecast_s_next_menu_leads_with_the_round_and_the_fan_chart(forecast):
    from pymetrix.forecasting import Forecast

    assert isinstance(forecast, Forecast)
    labels = [label for label, *_ in steps_for(forecast)]
    assert labels[:2] == ["Make forecast round…", "Fan chart…"]
    assert "Seasonal adjustment…" in labels and "Estimate an equation…" in labels  # then what any data offers
    (_, round_cls, field, stage), (_, fan_cls, fan_field, _) = steps_for(forecast)[:2]
    assert (round_cls.__name__, field, stage) == ("MakeRound", "forecast", "forecast")
    assert (fan_cls.__name__, fan_field) == ("MakeFanChart", "forecast")
    # a forecast kept without its lineage (data with intervals) is offered the same
    plain = Dataset.from_frame(forecast.frame)
    assert [label for label, *_ in steps_for(plain)][:2] == ["Make forecast round…", "Fan chart…"]
    assert [label for label, *_ in steps_for(Dataset.example("sample_macro"))][0] == "Plot series…"


@pytest.fixture
def window(monkeypatch):
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from PySide6.QtCore import QSettings

    from pymetrix.ui import plugins_qt
    from pymetrix.ui.qt import main_window

    monkeypatch.setattr(plugins_qt, "ask_new_plugins", lambda *a, **k: None)
    settings = QSettings(QSettings.defaultFormat(), QSettings.Scope.UserScope, "pymetrix", "desktop")
    settings.remove("workspace")
    session = Session()
    session.objects["data"] = Dataset.example("sample_macro")
    win = main_window(session)
    yield win, session
    session.dirty = False
    win.close()
    settings.remove("workspace")


def _submenu(menu, title):
    return next(a.menu() for a in menu.actions() if a.menu() is not None and a.text().replace("&", "") == title)


def _texts(menu):
    return [a.text().replace("&", "") for a in menu.actions() if not a.isSeparator()]


def _opened(monkeypatch):
    from pymetrix.ui import qt

    opened = []
    monkeypatch.setattr(qt, "command_dialog", lambda cls, session, parent=None, initial=None: opened.append(cls) or
                        type("Shut", (), {"exec": lambda self: False})())
    return opened


def test_the_forecast_toolbar_starts_with_make_forecast(window, monkeypatch):
    win, _ = window
    opened = _opened(monkeypatch)
    win.switch_workspace("forecast")
    tools = [a.text() for a in win.workspace_tools.actions()]
    assert tools[:2] == ["Make forecast", "Make round"]
    win.workspace_tools.actions()[0].trigger()
    assert [c.__name__ for c in opened] == ["Forecast"]
    win.switch_workspace("all")


def test_forecast_nowcasting_opens_the_three_starting_dialogs(window, monkeypatch):
    win, _ = window
    opened = _opened(monkeypatch)
    nowcasting = _submenu(win.command_menus["Forecast"], "Nowcasting")
    assert _texts(nowcasting) == ["Prepare as-of data…", "Estimate a nowcast…", "Update and evaluate"]
    for action in nowcasting.actions()[:2]:
        action.trigger()
    later = _submenu(nowcasting, "Update and evaluate")
    for action in later.actions():
        action.trigger()
    assert [c.__name__ for c in opened] == ["DataAsOf", "FitDynamicFactor", "TrackNowcast", "BacktestNowcasts", "CombineNowcasts",
                                            "NowcastBands"]
    # each keeps its own place: the data's in Data → Real-time data (since 0.1.0a30), the nowcasts' in Estimate →
    # Mixed frequency
    mixed = _submenu(win.command_menus["Estimate"], "Mixed frequency")
    assert {"Dynamic factor model (nowcasting)…", "Track a nowcast…", "Nowcast backtest by release day…"} <= set(_texts(mixed))
    assert "Data as known on a day…" in _texts(_submenu(win.command_menus["Data"], "Real-time data"))


def test_lists_of_the_commands_give_each_its_own_place_once():
    from pymetrix.commands import COMMANDS
    from pymetrix.commands.menus import menu_order

    places = [(info.cls.__name__, path) for info, path in menu_order([i for i in COMMANDS.values() if i.menu])]
    assert len({name for name, _ in places}) == len(places)
    assert dict(places)["DataAsOf"] == "Data → Real-time data → Data as known on a day…"
    from pymetrix.commands.menus import MENU_LAYOUT, Also

    def also(entries):
        for e in entries:
            if isinstance(e, Also):
                yield e
            elif isinstance(e, tuple) and isinstance(e[1], list):
                yield from also(e[1])

    for top, layout in MENU_LAYOUT.items():  # each second way names a command placed in another menu
        for entry in also(layout):
            assert COMMANDS[entry.name].menu.partition("/")[0] != top, entry


def _found(win, text, n=3):
    from pymetrix.ui.palette import rank

    return [e.title for e in rank(win.palette_entries(), text)][:n]


def test_find_anything_finds_nowcasting_saving_and_exporting(window):
    win, _ = window
    assert _found(win, "nowcast", 1) == ["Forecast → Nowcasting → Estimate a nowcast…"]
    for words in ("as of", "as-of", "snapshot"):
        found = _found(win, words)
        assert "Data → Real-time data → Data as known on a day…" in found, words
        assert "Forecast → Nowcasting → Prepare as-of data…" in found, words
    assert "Data → Real-time data → Data as known on a day…" in _found(win, "vintage", 5)
    for words in ("export chart", "save chart", "png"):
        assert _found(win, words, 1) == ["File → Export → Chart…"], words
    for words in ("export data", "excel"):
        assert _found(win, words, 1) == ["File → Export → Data…"], words
    # File → Export's lines, by the names they had as lines of File until 0.1.0a25
    for words, found in (("export script", "Script…"), ("export script with its inputs", "Script with its inputs…"),
                         ("export report", "Report…")):
        assert _found(win, words, 1) == ["File → Export → " + found], words


def test_file_export_gathers_the_exports(window):
    """File had more lines than letters for their access keys: the exports are one submenu of it."""
    file_menu = window[0].command_menus["File"]
    assert _texts(_submenu(file_menu, "Export")) == ["Script…", "Script with its inputs…", "Data…", "Chart…", "Report…"]
    assert not {"Export script…", "Export data…", "Save chart…", "Export report…"} & set(_texts(file_menu))
    assert "Save result…" in _texts(file_menu)


def test_the_renamed_items_and_their_old_names(window):
    win, _ = window
    data = win.command_menus["Data"]
    assert "Calculate series…" in _texts(data)
    assert _texts(_submenu(data, "Sample"))[:2] == ["Set active sample…", "Create named sample…"]
    shown = set(_texts(data) + _texts(_submenu(data, "Sample")))
    assert not shown & {"Generate series…", "Derived series…", "Set sample…", "New sample…", "Calculate series (fixed values)…",
                        "Create derived series (keeps formula)…", "Derived series for each selected series…"}
    for old, new in RENAMED.items():  # the old names still find them, first (after the help page called Derived series)
        found = _found(win, old.lower(), 2 if old == "Derived series" else 1)
        assert found[-1].endswith("→ " + new), (old, found)


def test_a_dataset_s_right_click_exports_it_and_a_chart_is_saved_from_the_menus(window, monkeypatch, tmp_path):
    from PySide6 import QtWidgets

    win, session = window
    tree = win.objects
    items = [tree.topLevelItem(i) for i in range(tree.topLevelItemCount())]
    item = next(i for i in items if i.text(0) == "data")
    tree.customContextMenuRequested.emit(tree.visualItemRect(item).center())
    assert "Export data…" in win.last_objects_menu
    path = tmp_path / "data.csv"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), ""))
    next(a for a in win.last_objects_qmenu.actions() if a.text() == "Export data…").trigger()
    assert path.exists() and "y" in path.read_text().splitlines()[0]
    # File → Export → Chart… saves the chart of the active window
    from pymetrix.commands import PlotSeries

    session.run(PlotSeries(series="c", name="fig"))
    win.show_object("fig")
    page = win.active_chart()
    assert page is not None
    saved = []
    monkeypatch.setattr(page, "save_chart", lambda: saved.append("fig"))
    export_menu = _submenu(win.command_menus["File"], "Export")
    next(a for a in export_menu.actions() if a.text().replace("&", "") == "Chart…").trigger()
    assert saved == ["fig"]
    menu = page.context_menu(2, 2)
    assert "Save chart…" in [a.text() for a in menu.actions()]
