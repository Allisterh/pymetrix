"""A forecast sign-off project (two rounds saved to a store, compared, exported to Excel) opened from a clean folder:
the saves are held (opening never writes files), the comparison that reads the store waits with them instead of
failing, and running them explicitly completes the comparison and the export with the values from before the move."""

import os
import runpy
import shutil
import warnings

import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from pymetrix import Dataset
from pymetrix.commands import (AdjustRound, CompareRounds, ExportReport, FitEquation, MakeRound, SaveRound, Session,
                               load_project, save_project)
from pymetrix.commands.builtin import Forecast, LoadData
from pymetrix.commands.script_export import export_script
from pymetrix.io.parquet import write_parquet

OLD, NEW = "January baseline", "February signed-off"


def _data(bump=0.0):
    idx = pd.period_range("2005Q1", "2026Q4", freq="Q")
    rng = np.random.default_rng(4137)
    y = np.empty(len(idx))
    y[0] = 0.5
    for i in range(1, len(idx)):
        y[i] = 0.24 + 0.67 * y[i - 1] + rng.normal(scale=0.21)
    y[-4:] = np.nan
    y[-5] += bump
    return Dataset.from_frame(pd.DataFrame({"gdp": y}, index=idx))


def _sign_off(folder):
    """The project, built in ``folder`` with relative paths (a store and a workbook beside it)."""
    s = Session()
    for name, data in (("old_data", _data()), ("new_data", _data(0.4))):  # read from files: the script gets copies
        write_parquet(data, str(folder / f"{name}.parquet"))
        s.run(LoadData(f"{name}.parquet", name=name))
    s.run(FitEquation("gdp ~ gdp[-1]", data="old_data", end="2025Q3", name="fit"))
    s.run(Forecast("fit", "2026Q1", "2026Q4", data="old_data", dynamic=True, coefficients=False, name="prior_forecast"))
    s.run(MakeRound("prior_forecast", OLD, data="old_data", as_name="gdp", made="2026-01-30T09:00:00", name="prior"))
    s.run(SaveRound("prior", folder="store"))
    s.run(Forecast("fit", "2026Q1", "2026Q4", data="new_data", dynamic=True, coefficients=False, name="updated_forecast"))
    s.run(MakeRound("updated_forecast", NEW, data="new_data", as_name="gdp", made="2026-02-20T09:00:00", name="updated"))
    s.run(AdjustRound("updated", "gdp", "2026Q1=-0.25", "port disruption"))
    s.run(SaveRound("updated", folder="store"))
    s.run(CompareRounds(OLD, NEW, folder="store", variables="gdp"))
    s.run(ExportReport("prior, updated, revisions", path="rounds.xlsx", title="Sign-off", all_sections=True))
    assert (folder / "store").is_dir() and (folder / "rounds.xlsx").is_file()
    return s, save_project(s, folder / "sign-off.pymx")


def _files(folder):
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*"))


def _workbook_numbers(path):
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


@pytest.fixture
def moved(tmp_path, monkeypatch):
    pytest.importorskip("openpyxl")
    pytest.importorskip("pyarrow")
    made = tmp_path / "made"
    made.mkdir()
    monkeypatch.chdir(made)
    original, project = _sign_off(made)
    wanted = original["revisions"].to_frame()["gdp revision"].to_numpy()
    recipient = tmp_path / "recipient"
    recipient.mkdir()
    copy = Path(shutil.copyfile(project, recipient / "sign-off.pymx"))
    monkeypatch.chdir(recipient)
    return copy, wanted


def _open(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return load_project(path, trust=False)


def test_opening_holds_the_saves_and_the_comparison_waits_for_them(moved):
    copy, wanted = moved
    folder = copy.parent
    s = _open(copy)  # never raises: the comparison reads the store the held saves write
    assert _files(folder) == ["sign-off.pymx"]  # nothing written
    assert [type(r.command).__name__ for r in s.held()] == ["SaveRound", "SaveRound", "ExportReport"]
    comparison = next(r for r in s.history if isinstance(r.command, CompareRounds))
    assert comparison.deferred and not comparison.held and not comparison.ok
    assert "revisions" in s.pending() and "revisions" not in s.objects
    assert "waits for steps 6, 10 (Save round), which write store" in comparison.note
    export = s.held()[-1]
    assert "it uses revisions, not computed yet" in export.note
    assert s.compute() == [] and _files(folder) == ["sign-off.pymx"]  # Compute leaves it: the saves come first
    with pytest.raises(Exception, match="compute revisions first"):
        s.run_held(export)
    assert _files(folder) == ["sign-off.pymx"]

    for record in s.held()[:2]:
        s.run_held(record)
    assert comparison.note not in [r.note for r in s.history]  # no longer waiting
    [done] = s.compute()
    assert done.ok and isinstance(done.command, CompareRounds)
    np.testing.assert_allclose(s["revisions"].to_frame()["gdp revision"].to_numpy(), wanted, atol=1e-12)
    s.run_held(s.held()[0])
    assert not s.held() and (folder / "rounds.xlsx").is_file()
    np.testing.assert_allclose(_workbook_numbers(folder / "rounds.xlsx"), wanted, atol=1e-12)

    # the generated Python replays the whole workflow, from another folder
    script = export_script(s, folder / "python")
    elsewhere = folder / "elsewhere"
    elsewhere.mkdir()
    os.chdir(elsewhere)
    replay = runpy.run_path(str(script), run_name="__main__")
    np.testing.assert_allclose(replay["revisions"].to_frame()["gdp revision"].to_numpy(), wanted, atol=1e-12)


def test_a_slow_comparison_still_says_it_waits_for_the_held_saves(moved):
    """A comparison that took 2 seconds or more when the project was saved is deferred on opening as a slow step: it
    still says it waits for the held saves (the note was empty, and the test above failed under a loaded machine)."""
    import json
    import zipfile

    from pymetrix.commands.project import EXPENSIVE

    copy, _ = moved
    slow = copy.with_name("slow.pymx")
    with zipfile.ZipFile(copy) as old, zipfile.ZipFile(slow, "w", zipfile.ZIP_DEFLATED) as new:
        for item in old.infolist():
            data = old.read(item.filename)
            if item.filename == "commands.json":
                steps = json.loads(data)
                for step in steps:
                    if step.get("id") == "pymetrix:compare_rounds":
                        step["seconds"] = EXPENSIVE + 0.5
                data = json.dumps(steps).encode()
            new.writestr(item, data)
    s = _open(slow)
    comparison = next(r for r in s.history if isinstance(r.command, CompareRounds))
    assert comparison.deferred and not comparison.held and not comparison.ok
    assert "waits for steps 6, 10 (Save round), which write store" in comparison.note
    assert s.compute() == []  # still left for the saves
    for record in s.held()[:2]:
        s.run_held(record)
    [done] = s.compute()
    assert done.ok and isinstance(done.command, CompareRounds)


def test_saving_the_rounds_elsewhere_moves_the_comparison_with_them(moved, tmp_path):
    """A project someone else saved: each held save is run to a folder chosen then; the second save and the
    comparison, which name the same store, follow the first."""
    copy, wanted = moved
    s = _open(copy)
    chosen = tmp_path / "chosen" / "rounds-store"
    s.run_held(s.held()[0], str(chosen))
    second = s.held()[0]
    assert isinstance(second.command, SaveRound) and second.command.folder == str(chosen)
    s.run_held(second)
    [done] = s.compute()
    assert done.command.folder == str(chosen) and not (copy.parent / "store").exists()
    np.testing.assert_allclose(s["revisions"].to_frame()["gdp revision"].to_numpy(), wanted, atol=1e-12)


def test_the_desktop_runs_the_held_saves_then_the_comparison_and_export(moved, tmp_path, monkeypatch):
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from pymetrix import plugins
    from pymetrix.ui.qt import main_window

    from test_project_security import _forget_everything

    monkeypatch.setattr(plugins, "pending", lambda: [])
    copy, wanted = moved
    _forget_everything(copy)
    window = main_window(Session())
    try:
        window.switch(_open(copy))
        session = window.state["session"]
        assert not session.trusted_destinations
        store, book = tmp_path / "picked" / "store", tmp_path / "picked" / "rounds.xlsx"
        answers = iter([str(store), str(store), str(book)])
        asked = []
        monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                            staticmethod(lambda parent, title, start="", *a, **k: (asked.append(start), (next(answers), ""))[1]))
        monkeypatch.setattr(QtWidgets.QMessageBox, "critical", staticmethod(lambda *a, **k: pytest.fail(str(a))))
        for _ in range(2):  # Right-click, Run export… on each save
            window.run_held(window.state["session"].held()[0])
        window.compute()
        window.run_held(window.state["session"].held()[0])  # then the workbook
        assert asked == ["store", "store", "rounds.xlsx"]
        assert not window.state["session"].held() and book.is_file()
        np.testing.assert_allclose(_workbook_numbers(book), wanted, atol=1e-12)
        assert _files(copy.parent) == ["sign-off.pymx"]
    finally:
        window.state["session"].dirty = False
        window.close()
