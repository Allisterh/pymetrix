"""The desktop's forecast handoffs, driven through the real dialogs: a fit's Next > Forecast… forecasts from the data the
model was estimated on (and says so, and says when other data are chosen); Make forecast round… starts on the data the
forecast used, so the round's last observed period is the forecast's; a saved round's Next > Compare with a saved
round… picks both rounds from the store by name; and a workfile opened from a clean folder shows what its comparison
waits for, restores both rounds into one folder chosen once, and then recalculates and exports.

The fixture is synthetic: two releases of quarterly GDP and costs, the prior one ending a quarter earlier, its costs
revised. Both have every series a ``gdp ~ cost`` equation reads, so nothing but the handoff tells them apart."""

from __future__ import annotations

import os
import shutil
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix.commands import (AdjustRound, CompareRounds, ExportReport, FitEquation, MakeRound, SaveRound, Session,
                               load_project, save_project)
from pymetrix.commands.builtin import Forecast
from pymetrix.ui.next_steps import next_values, prefilled

QtWidgets = pytest.importorskip("PySide6.QtWidgets")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

BASELINE, SIGNED = "Approved baseline", "Committee sign-off"


def _releases() -> tuple[Dataset, Dataset]:
    """(prior, current): GDP to 2024Q3 and to 2024Q4; costs to 2025Q4 in both, the prior's at an older level."""
    idx = pd.period_range("2010Q1", "2025Q4", freq="Q")
    rng = np.random.default_rng(2612)
    cost = np.cumsum(rng.normal(0.4, 1.0, len(idx)))
    gdp = 1.2 + 0.7 * cost + rng.normal(0, 0.3, len(idx))
    current = pd.DataFrame({"gdp": gdp, "cost": cost}, index=idx)
    current.loc[idx > pd.Period("2024Q4", "Q"), "gdp"] = np.nan
    prior = current.copy()
    prior["cost"] = prior["cost"] - 4.0  # a revised level of costs
    prior.loc[idx > pd.Period("2024Q3", "Q"), "gdp"] = np.nan
    return Dataset.from_frame(prior), Dataset.from_frame(current)


def _session() -> Session:
    """Two compatible releases (data, then release) and a fit on the second, the newer."""
    s = Session()
    s.objects["data"], s.objects["release"] = _releases()
    s.run(FitEquation("gdp ~ cost", data="release", start="2015Q1", end="2024Q4", name="release_fit"))
    return s


def _expected(data: Dataset) -> np.ndarray:
    """The 2025 forecasts of an OLS of gdp on cost over 2015Q1-2024Q4 of the current release, from ``data``'s costs."""
    _, current = _releases()
    sample = current.frame.loc["2015Q1":"2024Q4"]
    X = np.column_stack([np.ones(len(sample)), sample["cost"]])
    beta = np.linalg.lstsq(X, sample["gdp"].to_numpy(), rcond=None)[0]
    future = data.frame.loc["2025Q1":"2025Q4", "cost"].to_numpy()
    return beta[0] + beta[1] * future


@pytest.fixture
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def window(app, monkeypatch):
    from PySide6.QtCore import QSettings

    from pymetrix.ui.qt import main_window

    settings = QSettings(QSettings.defaultFormat(), QSettings.Scope.UserScope, "pymetrix", "desktop")
    settings.remove("workspace")
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", staticmethod(lambda *a, **k: pytest.fail(str(a[1:]))))
    s = _session()
    win = main_window(s)
    yield win, s
    win.state["session"].dirty = False
    win.close()
    settings.remove("workspace")


def _answering(monkeypatch, fill):
    """The dialogs the window opens, as they are, with ``fill(dialog)`` setting fields; then OK. The dialogs opened are
    listed."""
    from pymetrix.ui import qt

    real, opened = qt.command_dialog, []

    def answer(cls, session, parent=None, initial=None):
        dialog = real(cls, session, parent, initial=initial)
        opened.append(dialog)
        try:
            fill(dialog)
        except BaseException as exc:  # a check in fill: kept, to fail the test where it is looked at (a Qt slot ate it)
            dialog.fill_error = exc
            dialog.exec = lambda: False
            return dialog
        dialog.exec = lambda: (dialog.findChild(QtWidgets.QDialogButtonBox).accepted.emit(), dialog.result() == 1)[1]
        return dialog

    monkeypatch.setattr(qt, "command_dialog", answer)
    return opened


def _filled(opened):
    """The dialog opened, filled in without a failed check."""
    assert opened, "no dialog opened"
    error = getattr(opened[-1], "fill_error", None)
    if error is not None:
        raise error
    return opened[-1]


def _next(win, name, label):
    win.show_object(name)
    menu = win.mdi.subWindowList()[-1].widget().next_menu
    actions = {a.text(): a for a in menu.actions()}
    return actions.get(label)


# -- P1: Forecast… from a fit forecasts from the data it was estimated on ------------------------------------------

def test_next_forecast_uses_the_data_the_model_was_estimated_on(window, monkeypatch):
    """The fit is on release, the second of two datasets with the same series: Next > Forecast… with only the dates
    gives release's forecast, not data's, and says where the model was estimated beside it."""
    win, s = window

    def dates(dialog):
        dialog.editors["start"].set("2025Q1")
        dialog.editors["end"].set("2025Q4")
        dialog.editors["name"].set("baseline_forecast")

    opened = _answering(monkeypatch, dates)
    _next(win, "release_fit", "Forecast…").trigger()
    dialog = _filled(opened)
    assert dialog.editors["data"].get() == "release"
    assert dialog.field_notes["fit"].text() == "Estimated on: release" and dialog.field_notes["fit"].isVisibleTo(dialog)
    assert not dialog.field_notes["data"].text()
    forecast = win.state["session"]["baseline_forecast"]
    np.testing.assert_allclose(forecast.frame.loc["2025Q1":"2025Q4", "forecast"].to_numpy(), _expected(s["release"]), rtol=1e-10)
    record = win.state["session"].producer("baseline_forecast")
    assert record.command.data == "release" and "release_fit.forecast(release," in record.code
    from pymetrix.metadata import result_cautions

    assert result_cautions(forecast) == ()


def test_choosing_other_data_says_so_before_and_in_the_result(window, monkeypatch):
    win, s = window

    def other(dialog):
        dialog.editors["start"].set("2025Q1")
        dialog.editors["end"].set("2025Q4")
        dialog.editors["data"].set("data")  # deliberately the prior release
        dialog.editors["name"].set("first_try")
        note = dialog.field_notes["data"]
        assert note.text() == "Forecast uses data; model estimated on release" and note.isVisibleTo(dialog)
        assert note.property("kind") == "warning" and not dialog.ok_gate.held()  # said, not refused

    opened = _answering(monkeypatch, other)
    _next(win, "release_fit", "Forecast…").trigger()
    assert "data" in _filled(opened).touched
    session = win.state["session"]
    forecast = session["first_try"]
    np.testing.assert_allclose(forecast.frame.loc["2025Q1":"2025Q4", "forecast"].to_numpy(), _expected(s["data"]), rtol=1e-10)
    assert not np.allclose(_expected(s["data"]), _expected(s["release"]))  # the two paths do differ
    from pymetrix.metadata import result_cautions
    from pymetrix.ui.qt import window_cautions
    from pymetrix.views import view_sections

    assert result_cautions(forecast) == ("Forecast uses data; model estimated on release",)
    assert window_cautions(forecast) == ["Caution: Forecast uses data; model estimated on release"]
    first_table = next(v for _, v in view_sections(forecast) if type(v).__name__ == "Table")
    assert "Forecast uses data; model estimated on release" in first_table.notes
    assert any(c.endswith("Forecast uses data; model estimated on release") for c in session.producer("first_try").cautions)


def test_with_the_estimation_data_unknown_and_several_datasets_a_choice_is_required(app):
    """A fit placed in the session directly (no step records its data), with two datasets holding its series: Data
    starts empty and OK waits for a choice; choosing one runs."""
    from pymetrix.ui.qt import command_dialog

    s = Session()
    s.objects["data"], s.objects["release"] = _releases()
    made = _session()
    s.objects["fit"] = made["release_fit"]
    dialog = command_dialog(Forecast, s, initial=prefilled(Forecast, fit="fit"))
    dialog.editors["start"].set("2025Q1")
    dialog.editors["end"].set("2025Q4")
    assert dialog.editors["data"].get() == ""
    assert dialog.ok_gate.held() and "Choose the data to forecast from" in dialog.ok_gate.reason()
    assert "data, release have its series" in dialog.field_notes["data"].text()
    dialog.findChild(QtWidgets.QDialogButtonBox).accepted.emit()
    assert "forecast" not in s.objects  # not run
    dialog.editors["data"].set("release")
    assert not dialog.ok_gate.held()
    dialog.findChild(QtWidgets.QDialogButtonBox).accepted.emit()
    np.testing.assert_allclose(s["forecast"].frame["forecast"].to_numpy(), _expected(s["release"]), rtol=1e-10)
    # one dataset with its series: that one, without asking
    lone = Session()
    lone.objects["release"] = s["release"]
    lone.objects["fit"] = s["fit"]
    assert Forecast.follows(lone, {"fit": "fit"}) == {"data": "release"}


def test_a_reopened_forecast_step_keeps_its_data_and_an_empty_data_is_named_when_recorded():
    s = _session()
    s.run(Forecast("release_fit", "2025Q1", "2025Q4", data="", name="fc"))  # empty: the estimation data
    record = s.producer("fc")
    assert record.command.data == "release" and "release_fit.forecast(release," in record.code
    bare = Session()  # a fit no step made: nothing says where it was estimated
    bare.objects["fit"] = s["release_fit"]
    bare.objects["release"] = s["release"]
    with pytest.raises(Exception, match="choose the data to forecast from"):
        bare.run(Forecast("fit", "2025Q1", "2025Q4", data="", name="fc"))
    from pymetrix.ui.qt import command_dialog

    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    reopened = command_dialog(Forecast, s, initial=Forecast("release_fit", "2025Q1", "2025Q4", data="data", name="fc"))
    assert reopened.editors["data"].get() == "data"  # a saved step reopened: as it was, and said
    assert reopened.field_notes["data"].text() == "Forecast uses data; model estimated on release"
    reopened.reject()


# -- P2: Make forecast round… records the cutoff of the data the forecast used --------------------------------------

def _forecasts(s: Session) -> Session:
    s.run(Forecast("release_fit", "2025Q1", "2025Q4", data="release", name="baseline_forecast"))
    return s


def test_next_make_round_starts_on_the_data_the_forecast_used(window, monkeypatch):
    win, s = window
    _forecasts(win.state["session"])
    win.refresh()

    def named(dialog):
        assert dialog.editors["data"].get() == "release" and dialog.editors["as_name"].get() == "gdp"
        assert dialog.row_label("data").text().replace("&", "").startswith("Data used for this forecast")
        dialog.refresh_rows_preview()
        rows = [[dialog.rows_preview.item(r, c).text() for c in range(2)] for r in range(dialog.rows_preview.rowCount())]
        assert rows == [["periods in the round", "2025Q1 to 2025Q4 (4)"], ["Last observed gdp", "2024Q4"]]
        dialog.editors["round_name"].set(BASELINE)
        dialog.editors["name"].set("baseline")

    opened = _answering(monkeypatch, named)
    _next(win, "baseline_forecast", "Make forecast round…").trigger()
    _filled(opened)
    rnd = win.state["session"]["baseline"]
    assert rnd.data_end == "2024Q4"
    np.testing.assert_allclose(rnd.paths["gdp"].to_numpy(), _expected(s["release"]), rtol=1e-10)


def test_the_round_preview_follows_the_forecast_and_the_data(app):
    """Choosing another forecast moves Data to the data it used, and the preview with it; data chosen by hand stays,
    and is said; the notes box starts a few lines high, under Notes and sign-off, below the round's other fields."""
    from pymetrix.ui.qt import command_dialog

    s = _forecasts(_session())
    s.run(Forecast("release_fit", "2025Q1", "2025Q4", data="data", name="first_try"))  # an explicit scenario input
    dialog = command_dialog(MakeRound, s, initial=prefilled(MakeRound, forecast="first_try"))
    assert dialog.editors["data"].get() == "data"  # the data that forecast used
    dialog.refresh_rows_preview()
    assert dialog.rows_preview.item(1, 1).text() == "2024Q3"
    dialog.editors["forecast"].set("baseline_forecast")
    dialog.refresh_rows_preview()
    assert dialog.editors["data"].get() == "release" and dialog.rows_preview.item(1, 1).text() == "2024Q4"
    dialog.editors["data"].set("data")  # by hand: kept, and said
    dialog.editors["forecast"].set("first_try")
    dialog.editors["forecast"].set("baseline_forecast")
    assert dialog.editors["data"].get() == "data"
    assert dialog.field_notes["data"].text() == ("baseline_forecast was made from release; the round's last observed period "
                                                 "will come from data.")
    dialog.editors["as_name"].set("cost")
    dialog.refresh_rows_preview()
    assert dialog.rows_preview.item(1, 0).text() == "Last observed cost"
    from pymetrix.commands import form_spec

    assert [f.name for f in form_spec(MakeRound)][:4] == ["forecast", "data", "as_name", "round_name"]
    assert [f.name for f in form_spec(MakeRound)][-1] == "notes"
    notes = dialog.editors["notes"].widget
    assert notes.maximumHeight() < 100 and notes.maximumHeight() < notes.sizeHint().height() + 120
    dialog.reject()


def test_a_round_from_a_forecast_whose_data_is_not_recorded_leaves_the_cutoff_unknown(app):
    """A forecast placed in the session (imported, no step): Data starts empty, the note asks for it, and the round
    made so records no cutoff rather than another release's."""
    from pymetrix.ui.qt import command_dialog

    s = _forecasts(_session())
    s.objects["imported"] = s["baseline_forecast"]
    dialog = command_dialog(MakeRound, s, initial=prefilled(MakeRound, forecast="imported"))
    assert dialog.editors["data"].get() == ""
    assert dialog.field_notes["data"].text().startswith("The data imported used is not recorded")
    dialog.refresh_rows_preview()
    assert dialog.rows_preview.item(1, 1).text() == "not known (no data chosen)"
    dialog.editors["as_name"].set("gdp")
    dialog.editors["round_name"].set("Imported")
    dialog.findChild(QtWidgets.QDialogButtonBox).accepted.emit()
    assert s["forecast_round"].data_end is None and "data=" not in s.producer("forecast_round").code
    assert MakeRound.follows(s, {"forecast": "imported"}).get("data") == ""


# -- P2: Compare rounds from the store's own list --------------------------------------------------------------------

def _signed_off(s: Session, folder: str = "rounds") -> Session:
    _forecasts(s)
    s.run(MakeRound("baseline_forecast", BASELINE, data="release", as_name="gdp", made="2026-01-30T09:00:00", name="baseline"))
    s.run(SaveRound("baseline", folder=folder))
    s.run(MakeRound("baseline_forecast", SIGNED, data="release", as_name="gdp", made="2026-02-20T09:00:00", name="signed"))
    s.run(AdjustRound("signed", "gdp", "2025Q1=-0.25", "committee judgement"))
    s.run(SaveRound("signed", folder=folder))
    return s


def test_compare_with_a_saved_round_picks_both_rounds_by_name(window, monkeypatch, tmp_path):
    win, s = window
    monkeypatch.chdir(tmp_path)
    session = win.state["session"]
    _forecasts(session)
    session.run(MakeRound("baseline_forecast", BASELINE, data="release", as_name="gdp", made="2026-01-30T09:00:00", name="baseline"))
    win.refresh()
    assert _next(win, "baseline", "Compare with a saved round…") is None  # not saved yet: nothing to compare with
    _signed_off(session)
    win.refresh()

    def picked(dialog):
        assert list(dialog.editors)[:3] == ["folder", "old", "new"]
        assert dialog.row_label("folder").text().replace("&", "").startswith("Round store")
        assert dialog.editors["folder"].get() == "rounds"
        assert (dialog.editors["old"].get(), dialog.editors["new"].get()) == (BASELINE, SIGNED)
        combo = dialog.editors["old"].widget
        assert [combo.itemText(i) for i in range(combo.count())] == [
            f"{BASELINE} · made 2026-01-30 09:00 · data to 2024Q4", f"{SIGNED} · made 2026-02-20 09:00 · data to 2024Q4"]

    opened = _answering(monkeypatch, picked)
    _next(win, "signed", "Compare with a saved round…").trigger()
    _filled(opened)
    table = win.state["session"]["revisions"].to_frame()
    revisions = table["gdp revision"]
    assert revisions.abs().gt(1e-12).sum() == 1 and revisions.loc["2025Q1"] == pytest.approx(-0.25)


def test_the_compare_dialog_lists_the_store_s_rounds_and_follows_a_change_of_store(app, tmp_path, monkeypatch):
    from pymetrix.ui.qt import command_dialog

    monkeypatch.chdir(tmp_path)
    s = _signed_off(_session())
    other = _session()
    _forecasts(other)
    other.run(MakeRound("baseline_forecast", "Spring scenario", data="release", as_name="gdp", made="2026-03-01T09:00:00", name="x"))
    other.run(SaveRound("x", folder="scenarios"))
    dialog = command_dialog(CompareRounds, s)  # from the Forecast menu: the store the rounds were last saved to
    assert dialog.editors["folder"].get() == "rounds"
    assert (dialog.editors["old"].get(), dialog.editors["new"].get()) == (BASELINE, SIGNED)
    dialog.editors["folder"].set("scenarios")  # another store: its rounds
    combo = dialog.editors["new"].widget
    assert [combo.itemData(i) for i in range(combo.count())] == ["Spring scenario"]
    dialog.editors["folder"].set("rounds")
    dialog.editors["old"].set(SIGNED)
    dialog.editors["new"].set(BASELINE)
    assert (dialog.editors["old"].get(), dialog.editors["new"].get()) == (SIGNED, BASELINE)
    dialog.editors["old"].widget.setCurrentText("typed by hand")  # a name typed (a store not reachable here)
    assert dialog.editors["old"].get() == "typed by hand"
    assert next_values(s, CompareRounds, "new", "signed") == {"folder": "rounds", "new": SIGNED, "old": BASELINE}
    assert next_values(s, CompareRounds, "new", "baseline") == {"folder": "rounds", "new": BASELINE, "old": SIGNED}
    dialog.reject()


# -- P2: a reopened workfile says what its comparison waits for, and recovers it in one go ---------------------------

def _workfile(folder: Path) -> Path:
    s = _signed_off(_session())
    s.run(CompareRounds(BASELINE, SIGNED, folder="rounds", variables="gdp"))
    s.run(ExportReport("signed, release_fit, revisions", path="briefing.xlsx", title="Briefing", all_sections=True))
    return save_project(s, folder / "Workflow QA.pymx")


def _files(folder: Path) -> list[str]:
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*"))


@pytest.fixture
def received(tmp_path, monkeypatch):
    pytest.importorskip("openpyxl")
    pytest.importorskip("pyarrow")
    made = tmp_path / "made"
    made.mkdir()
    monkeypatch.chdir(made)
    project = _workfile(made)
    recipient = tmp_path / "Received"
    recipient.mkdir()
    copy = Path(shutil.copyfile(project, recipient / project.name))
    monkeypatch.chdir(recipient)
    from test_project_security import _forget_everything

    _forget_everything(copy)
    return copy


def _workbook_revisions(path: Path) -> list[float]:
    from openpyxl import load_workbook

    book = load_workbook(path, read_only=True, data_only=True)
    try:
        for sheet in book:
            rows = list(sheet.values)
            for i, row in enumerate(rows):
                if row and "gdp revision" in row:
                    k = row.index("gdp revision")
                    return [r[k] for r in rows[i + 1:] if r and isinstance(r[k], float)]
    finally:
        book.close()
    raise AssertionError("no revisions table in the workbook")


def test_a_received_workfile_recovers_its_comparison_from_one_folder_choice(received, tmp_path, monkeypatch, app):
    from pymetrix import plugins
    from pymetrix.ui.qt import main_window

    monkeypatch.setattr(plugins, "pending", lambda: [])
    folder = received.parent
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        opened = load_project(received, trust=False)
    assert _files(folder) == [received.name]  # opening writes nothing
    window = main_window(Session())
    asked: list[tuple[str, str]] = []
    try:
        monkeypatch.setattr(QtWidgets.QMessageBox, "critical", staticmethod(lambda *a, **k: pytest.fail(str(a[1:]))))
        window.switch(opened)
        s = window.state["session"]
        bar = window.recovery_bar
        assert bar.isVisibleTo(window) and bar.label.text() == "Comparison waiting for two saved rounds"
        assert bar.choose.text() == "Choose round-store folder…" and bar.choose.isEnabled()
        assert not bar.recalculate.isEnabled() and bar.recalculate.text() == "Recalculate comparison"
        assert window.status_labels["last"].text() == "Report export waiting for comparison"
        assert "failed" not in window.status_labels["last"].text() and not window.export_button.isVisibleTo(window)
        objects = window.objects
        row = next(objects.topLevelItem(i) for i in range(objects.topLevelItemCount()) if objects.topLevelItem(i).text(0) == "revisions")
        assert row.text(2) == "waiting" and "Comparison waiting for two saved rounds" in row.toolTip(2)

        window.recompute()  # Recalculate (F9) first: still waiting, and the status bar says why
        assert "revisions" in window.state["session"].pending()
        assert window.statusBar().currentMessage().startswith("Comparison waiting for two saved rounds: Choose round-store folder…")
        assert _files(folder) == [received.name]

        store = tmp_path / "chosen store"
        monkeypatch.setattr(QtWidgets.QFileDialog, "getExistingDirectory",
                            staticmethod(lambda parent, title, start="", *a, **k: (asked.append(("folder", title)), str(store))[1]))
        monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                            staticmethod(lambda parent, title, start="", *a, **k: (asked.append(("save", start)),
                                                                                   (str(tmp_path / "out" / start), ""))[1]))
        monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                            staticmethod(lambda parent, title, text, *a, **k: (asked.append(("confirm", text)),
                                                                               QtWidgets.QMessageBox.StandardButton.Yes)[1]))
        bar.choose.click()
        assert [a[0] for a in asked] == ["folder", "confirm"]  # one folder, one confirmation, for both rounds
        assert str(store) in asked[1][1] and BASELINE in asked[1][1] and SIGNED in asked[1][1]
        from pymetrix import ForecastStore

        assert ForecastStore(store).names() == [BASELINE, SIGNED]  # both rounds, in the one folder
        assert not [r for r in s.held() if isinstance(r.command, SaveRound)]
        assert bar.recalculate.isEnabled() and bar.label.text() == f"Saved rounds restored in {store}"
        bar.recalculate.click()
        s = window.state["session"]
        assert "revisions" in s.objects and not s.pending()
        revisions = s["revisions"].to_frame()["gdp revision"]
        assert revisions.abs().gt(1e-12).sum() == 1 and revisions.loc["2025Q1"] == pytest.approx(-0.25)
        assert not bar.isVisibleTo(window)
        assert window.export_button.isVisibleTo(window) and window.export_button.text() == "Export report…"
        window.export_button.click()
        assert asked[-1] == ("save", "briefing.xlsx")
        book = tmp_path / "out" / "briefing.xlsx"
        assert book.is_file() and not s.held() and not window.export_button.isVisibleTo(window)
        numbers = _workbook_revisions(book)
        assert sum(abs(v) > 1e-12 for v in numbers) == 1 and min(numbers) == pytest.approx(-0.25)
        assert _files(folder) == [received.name]  # nothing written beside the workfile: only where chosen
    finally:
        window.state["session"].dirty = False
        window.close()


def test_held_steps_keep_their_own_actions_and_are_never_called_failed(received, monkeypatch, app):
    from pymetrix import plugins
    from pymetrix.ui.qt import main_window

    monkeypatch.setattr(plugins, "pending", lambda: [])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        opened = load_project(received, trust=False)
    window = main_window(Session())
    try:
        window.switch(opened)
        s = window.state["session"]
        assert [type(r.command).__name__ for r in s.held()] == ["SaveRound", "SaveRound", "ExportReport"]
        history = window.history
        last = history.topLevelItem(history.topLevelItemCount() - 1)
        assert last.text(3) == "not run"
        history.clearSelection()
        last.setSelected(True)
        shown = []
        from PySide6.QtCore import QTimer

        def close_menu():
            menu = QtWidgets.QApplication.activePopupWidget()
            shown.append([x.text() for x in menu.actions()] if menu is not None else [])
            if menu is not None:
                menu.close()

        QTimer.singleShot(50, close_menu)  # the History menu, as shown: then closed
        history._menu(history.viewport().rect().center())
        assert "Run export…" in shown[-1]
        assert window.status_labels["last"].text() == "Report export waiting for comparison"
    finally:
        window.state["session"].dirty = False
        window.close()


def test_backtest_starts_on_the_data_the_model_was_estimated_on(window, monkeypatch):
    """Next > Backtest… from a fit on release: Data is release (not the dataset called data), said beside the model;
    choosing data instead is said beside Data, not refused."""
    from pymetrix.commands import RunBacktest

    win, s = window

    def origins(dialog):
        assert dialog.editors["data"].get() == "release"
        assert dialog.field_notes["fit"].text() == "Estimated on: release" and not dialog.field_notes["data"].text()
        dialog.editors["start"].set("2022Q1")
        dialog.editors["end"].set("2023Q4")
        dialog.editors["horizon"].set(2)
        dialog.editors["name"].set("release_backtest")

    opened = _answering(monkeypatch, origins)
    _next(win, "release_fit", "Backtest…").trigger()
    _filled(opened)
    record = win.state["session"].producer("release_backtest")
    assert record.command.data == "release"
    # other data: said under Data before the step runs
    notes = RunBacktest.form_notes(s, {"fit": "release_fit", "data": "data"})
    assert notes["data"] == ("Backtest uses data; model estimated on release", "warning")
    assert RunBacktest.follows(s, {"fit": "release_fit"}) == {"data": "release"}
    # the estimation data not recorded, two datasets with its series: Data is left empty, for a choice (as Forecast's)
    bare = Session()
    bare.objects["data"], bare.objects["release"] = _releases()
    bare.objects["fit"] = s["release_fit"]
    assert RunBacktest.follows(bare, {"fit": "fit"}) == {"data": ""}


def test_backtest_asks_for_the_data_when_the_estimation_data_is_not_known():
    """The fit's estimation data not recorded and two datasets with its series: Backtest's Data starts empty and OK
    waits for a choice, as Forecast's does (not the dataset called data, picked silently); choosing one runs. With one
    dataset holding its series, that one is chosen; a recorded estimation data fills an empty Data in the step."""
    from pymetrix.commands import RunBacktest
    from pymetrix.ui.qt import command_dialog

    s = Session()
    s.objects["data"], s.objects["release"] = _releases()
    made = _session()
    s.objects["fit"] = made["release_fit"]
    dialog = command_dialog(RunBacktest, s, initial=prefilled(RunBacktest, fit="fit"))
    dialog.editors["start"].set("2022Q1")
    dialog.editors["end"].set("2023Q4")
    dialog.editors["horizon"].set(2)
    assert dialog.editors["data"].get() == ""
    assert dialog.ok_gate.held() and "Choose the data to backtest on" in dialog.ok_gate.reason()
    assert "data, release have its series" in dialog.field_notes["data"].text()
    assert RunBacktest("fit", "2022Q1", "2023Q4", data="").validate(s) == [
        "choose the data to backtest on: the data fit was estimated on is not recorded"]
    dialog.findChild(QtWidgets.QDialogButtonBox).accepted.emit()
    assert "backtest_result" not in s.objects  # not run
    dialog.editors["data"].set("release")
    assert not dialog.ok_gate.held()
    dialog.findChild(QtWidgets.QDialogButtonBox).accepted.emit()
    assert s.producer("backtest_result").command.data == "release"
    # one dataset with its series: that one, as Forecast's
    one = Session()
    one.objects["macro"] = _releases()[1]
    one.objects["fit"] = made["release_fit"]
    assert RunBacktest.follows(one, {"fit": "fit"}) == {"data": "macro"}
    # recorded: an empty Data is the estimation data, named in the step
    step = RunBacktest("release_fit", "2022Q1", "2023Q4", data="", horizon=2).as_recorded(made)
    assert step.data == "release" and step.validate(made) == []
