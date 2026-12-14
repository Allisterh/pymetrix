"""The usage summary (pymetrix.usage, pymetrix.ui.usage_qt): counts kept on this computer of the commands used, never
their data, names, paths or text; off in Python unless asked for; in a problem report only when ticked; never sent."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import textwrap
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import pymetrix
from pymetrix import feedback, usage
from pymetrix.commands import FitEquation, Session
from pymetrix.commands.registry import COMMAND_IDS, COMMANDS, Command, command
from pymetrix.data import Dataset
from pymetrix.errors import PyMetrixError
from pymetrix.plugins import PluginInfo, plugin_context, registry
from pymetrix.progress import Cancelled

ROOT = Path(__file__).resolve().parents[1]
SECRET_SERIES, SECRET_DATA, SECRET_VALUE, SECRET_USER = "zqseriesname", "zqdatasetname", 31415.9265, "zqlogin"


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A pymetrix folder of the test's own, and this process as if counting had never been decided."""
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "pmhome"))
    monkeypatch.delenv(usage.ENV, raising=False)
    usage._reset_for_tests()
    yield tmp_path / "pmhome"
    usage._reset_for_tests()


@pytest.fixture
def counted(home):
    usage.count_usage(True)
    return home


@pytest.fixture(scope="module")
def probe():
    """A plugin's command: runs, fails with an error whose message holds a name, or is cancelled."""
    info = PluginInfo("pymetrix-usageprobe", "0.3")
    with plugin_context(info):
        @command(None)
        @dataclass(frozen=True)
        class UsageProbe(Command):
            what: str = "run"

            def run(self, session):
                if self.what == "fail":
                    raise KeyError(f"{SECRET_SERIES} in {SECRET_DATA}")
                if self.what == "cancel":
                    raise Cancelled("stopped")

            def to_code(self):
                return f"usage_probe({self.what!r})"

    yield UsageProbe
    COMMAND_IDS.pop(UsageProbe.command_id, None)
    COMMANDS.pop("UsageProbe", None)


def _session() -> Session:
    s = Session()
    s.objects["data"] = Dataset.example("sample_macro")
    return s


def _file(home: Path) -> dict:
    usage.flush()
    return json.loads((home / "usage.json").read_text(encoding="utf-8"))


# --- counting ---------------------------------------------------------------------------------------------------

def test_core_steps_are_counted_with_failures_by_type_only(counted):
    s = _session()
    s.run(FitEquation("c ~ y", name="fit"))
    with pytest.raises(PyMetrixError) as raised:
        s.run(FitEquation("c ~ nothing_here", name="bad"))
    data = _file(counted)
    fit = data["commands"]["pymetrix:fit_equation"]
    assert (fit["count"], fit["ok"], fit["failed"]) == (2, 1, 1)
    assert fit["errors"] == {type(raised.value).__name__: 1}
    assert fit["seconds"] >= fit["max_seconds"] >= 0
    assert data["frequencies"] == {"Q": 2} and data["sessions"] == 1 and data["interfaces"] == {"python": 1}
    assert data["versions"] == {pymetrix.__version__: 1} and data["first_day"] == data["last_day"]
    assert "nothing_here" not in json.dumps(data)


def test_typed_code_and_cancellations_are_counted(counted):
    s = _session()
    s.run_code("a = 1 + 1", "immediate")
    with pytest.raises(ZeroDivisionError):
        s.run_code("b = 1 / 0", "immediate")
    with pytest.raises(Cancelled):
        s.run_code("from pymetrix.progress import Cancelled\nraise Cancelled('zqstop')")
    typed = _file(counted)["commands"]["pymetrix:run_code"]
    assert (typed["count"], typed["ok"], typed["failed"], typed["cancelled"]) == (3, 1, 1, 1)
    assert typed["errors"] == {"ZeroDivisionError": 1}


def test_a_plugin_s_command_is_counted_run_failed_and_cancelled(counted, probe):
    s = _session()
    s.run(probe())
    with pytest.raises(KeyError):
        s.run(probe("fail"))
    with pytest.raises(Cancelled):
        s.run(probe("cancel"))
    data = _file(counted)
    counts = data["commands"][probe.command_id]
    assert probe.command_id == "usageprobe:usage_probe"
    assert counts == {**counts, "count": 3, "ok": 1, "failed": 1, "cancelled": 1, "errors": {"KeyError": 1}}
    assert data["plugins"]["pymetrix-usageprobe"] == {"0.3": True}
    assert SECRET_SERIES not in json.dumps(data) and SECRET_DATA not in json.dumps(data)


def test_recalculation_undo_open_and_save_are_not_counted_as_steps(counted, tmp_path):
    from pymetrix.commands import load_project, save_project

    s = _session()
    s.run(FitEquation("c ~ y", name="fit"))
    s.undo()
    s.run(FitEquation("c ~ y", name="fit"))
    save_project(s, tmp_path / "p.pymx")
    load_project(tmp_path / "p.pymx")  # its steps replayed: not the user's own
    data = _file(counted)
    assert data["commands"]["pymetrix:fit_equation"]["count"] == 2
    assert data["events"] == {"undone": 1, "saved": 1, "opened": 1}


def test_windows_are_counted_by_kind_only(counted):
    usage.note_view("FittedEquation")
    usage.note_view("FittedEquation")
    usage.note_view("not a type name/with a path")  # never anything but a type's name
    assert _file(counted)["views"] == {"FittedEquation": 2}


def test_nothing_of_the_data_names_values_formulas_or_paths_is_recorded(counted, tmp_path, monkeypatch):
    monkeypatch.setenv("USER", SECRET_USER)
    folder = tmp_path / SECRET_USER / "zqfolder"
    folder.mkdir(parents=True)
    frame = pd.DataFrame({SECRET_SERIES: np.linspace(SECRET_VALUE, SECRET_VALUE + 7, 8), "zqother": np.arange(8.0)},
                         index=pd.period_range("2000Q1", periods=8, freq="Q", name="time"))
    path = folder / "zqfilename.csv"
    frame.to_csv(path)
    s = Session()
    s.objects[SECRET_DATA] = Dataset.from_frame(frame)
    s.run_code(f"zqloaded = Dataset.read({str(path)!r}, time='time', freq='Q')", "immediate")
    s.run(FitEquation(f"{SECRET_SERIES} ~ zqother", data=SECRET_DATA, name="zqresult"))
    with pytest.raises(PyMetrixError):
        s.run(FitEquation(f"{SECRET_SERIES} ~ zqmissing", data=SECRET_DATA, name="zqbad"))
    with pytest.raises(ValueError):
        s.run_code(f"raise ValueError('zqmessage ' + {str(path)!r})", "immediate")  # a Windows path's \\U is no escape
    usage.flush()
    stored = (counted / "usage.json").read_text(encoding="utf-8")
    report = feedback.gather(s, "x", include={"usage"}).file("usage.json").text
    for text in (stored, report):
        for secret in (SECRET_SERIES, SECRET_DATA, "31415", SECRET_USER, "zqfolder", "zqfilename", "zqother",
                       "zqresult", "zqmissing", "zqmessage", "zqloaded", str(tmp_path), " ~ "):
            assert secret not in text, secret
    assert json.loads(report)["commands"]["pymetrix:fit_equation"]["failed"] == 1


# --- the file ---------------------------------------------------------------------------------------------------

def test_counts_are_written_atomically_and_a_failed_write_never_reaches_the_work(counted, monkeypatch):
    s = _session()
    s.run(FitEquation("c ~ y", name="fit"))
    before = _file(counted)
    s.run(FitEquation("c ~ y", name="fit2"))

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", broken)
    assert usage.flush() is False  # no error raised
    monkeypatch.undo()
    assert json.loads((counted / "usage.json").read_text(encoding="utf-8")) == before  # the file as it was
    assert not usage.counting() and not [p for p in counted.iterdir() if p.name.endswith(".tmp")]
    s.run(FitEquation("c ~ y", name="fit3"))  # the work goes on, uncounted
    assert not any(e.obj.name == usage.OBSERVER for e in registry("observers").entries())


def test_a_corrupt_file_is_set_aside_and_counting_starts_again(counted):
    (counted / "usage.json").parent.mkdir(parents=True, exist_ok=True)
    (counted / "usage.json").write_text("{not json", encoding="utf-8")
    _session().run(FitEquation("c ~ y", name="fit"))
    data = _file(counted)
    assert data["commands"]["pymetrix:fit_equation"]["count"] == 1
    assert (counted / "usage.json.bad").read_text(encoding="utf-8") == "{not json"
    (counted / "usage.json").write_text(json.dumps({"schema": usage.SCHEMA, "sessions": "many", "commands": []}))
    _session().run(FitEquation("c ~ y", name="fit"))
    assert _file(counted)["commands"]["pymetrix:fit_equation"]["count"] == 1 and usage.counting()


def test_counts_from_another_pymetrix_are_merged_not_lost(counted):
    _session().run(FitEquation("c ~ y", name="fit"))
    usage.flush()
    other = json.loads((counted / "usage.json").read_text(encoding="utf-8"))  # another window writes meanwhile
    other["commands"]["pymetrix:fit_equation"]["count"] += 5
    other["commands"]["pymetrix:fit_equation"]["max_seconds"] = 99.0
    other["sessions"] += 1
    (counted / "usage.json").write_text(json.dumps(other), encoding="utf-8")
    _session().run(FitEquation("c ~ y", name="fit"))
    data = _file(counted)
    assert data["commands"]["pymetrix:fit_equation"]["count"] == 7 and data["sessions"] == 2
    assert data["commands"]["pymetrix:fit_equation"]["max_seconds"] == 99.0


def test_several_processes_counting_at_once_lose_nothing(home, tmp_path):
    script = textwrap.dedent("""
        import pymetrix
        from pymetrix.commands import Session
        s = Session()
        for i in range(20):
            s.run_code(f"a{i} = {i}", "immediate")
            pymetrix.usage.flush()
    """)
    env = {**os.environ, "PYMETRIX_HOME": str(home), usage.ENV: "1",
           "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")])}
    procs = [subprocess.Popen([sys.executable, "-c", script], env=env) for _ in range(3)]
    assert all(p.wait(timeout=240) == 0 for p in procs)
    data = json.loads((home / "usage.json").read_text(encoding="utf-8"))
    assert data["commands"]["pymetrix:run_code"]["count"] == 60 and data["sessions"] == 3


# --- on and off -------------------------------------------------------------------------------------------------

def test_switched_off_nothing_is_written(counted):
    assert usage.count_usage(False) is True and not usage.counting()
    usage.clear_usage()
    _session().run(FitEquation("c ~ y", name="fit"))
    usage.note_view("Dataset")
    assert usage.flush() is False and not (counted / "usage.json").exists()
    assert not any(e.obj.name == usage.OBSERVER for e in registry("observers").entries())


def test_python_does_not_count_unless_asked(home, monkeypatch):
    usage.start_from_environment()  # PYMETRIX_USAGE unset: off
    assert not usage.counting()
    _session().run(FitEquation("c ~ y", name="fit"))
    assert not home.exists() or not (home / "usage.json").exists()
    monkeypatch.setenv(usage.ENV, "1")
    usage.start_from_environment()
    assert usage.counting()
    usage._reset_for_tests()
    monkeypatch.setenv(usage.ENV, "0")  # keeps the app from counting too
    assert usage.start_app(True) is False and not usage.counting()
    monkeypatch.delenv(usage.ENV)
    assert usage.start_app(False) is False and usage.start_app(True) is True
    assert usage.usage_summary()["interfaces"] == {"app": 1}


def test_a_fresh_python_does_not_count(home):
    env = {k: v for k, v in os.environ.items() if k != usage.ENV}
    env.update(PYMETRIX_HOME=str(home), PYTHONPATH=os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]))
    code = ("import pymetrix\nfrom pymetrix.commands import Session\ns = Session()\ns.run_code('a = 1', 'immediate')\n"
            "print(pymetrix.usage.counting())")
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=240, check=False)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().endswith("False") and not (home / "usage.json").exists()


def test_the_python_functions_are_not_steps(counted):
    s = _session()
    s.run(FitEquation("c ~ y", name="fit"))
    s.run_code("summary = usage_summary()\nclear_usage()\ncount_usage(True)", "immediate")
    assert all(getattr(r.call, "function", "").split(":")[-1] not in ("usage_summary", "clear_usage", "count_usage")
               for r in s.history)
    summary = pymetrix.usage_summary()
    assert summary["counting"] is True and summary["schema"] == usage.SCHEMA
    pymetrix.clear_usage()
    assert pymetrix.usage_summary()["commands"] == {} and not (counted / "usage.json").exists()
    assert pymetrix.count_usage(False) is True and pymetrix.usage_summary()["counting"] is False


# --- in a problem report ----------------------------------------------------------------------------------------

def test_the_report_part_is_off_by_default_and_holds_the_summary_when_chosen(counted, tmp_path):
    s = _session()
    s.run(FitEquation("c ~ y", name="fit"))
    assert "usage" in feedback.PARTS and "usage" not in feedback.DEFAULT_PARTS
    assert feedback.PART_LABELS["usage"] == "Usage summary"
    assert "usage.json" not in feedback.gather(s, "x").names()
    bundle = feedback.gather(s, "x", include={"usage"})
    data = json.loads(bundle.file("usage.json").data)
    assert data["commands"]["pymetrix:fit_equation"]["count"] == 1
    assert bundle.report["included"]["usage"] is True and "no data" in bundle.report["included_notes"]["usage"]
    assert "usage.json" in bundle.file("README.md").text and feedback.check_report(bundle.report) == []
    path = pymetrix.report_problem(s, "x", include={"usage"}, path=tmp_path)
    with zipfile.ZipFile(path) as z:
        assert "usage.json" in z.namelist()


def test_nothing_goes_over_the_network(counted, monkeypatch, tmp_path):
    def refuse(*args, **kwargs):
        raise AssertionError("a network connection was attempted")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    s = _session()
    s.run(FitEquation("c ~ y", name="fit"))
    usage.flush()
    pymetrix.usage_summary()
    feedback.gather(s, "x", include={"usage"}).write(tmp_path)
    pymetrix.clear_usage()
    pymetrix.count_usage(False)


# --- the app ----------------------------------------------------------------------------------------------------

@pytest.fixture
def app():
    """The Qt application (these tests are skipped without PySide6; the others above run without it)."""
    widgets = pytest.importorskip("PySide6.QtWidgets")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return widgets.QApplication.instance() or widgets.QApplication([])


def test_the_report_dialog_offers_the_part_unticked_and_previews_it(app, counted):
    from pymetrix.ui.feedback_qt import ReportDialog

    s = _session()
    s.run(FitEquation("c ~ y", name="fit"))
    dialog = ReportDialog(None, s, shots={})
    try:
        box = dialog.boxes["usage"]
        assert box.isEnabled() and not box.isChecked() and box.text().startswith("Usage summary")
        assert "usage.json" not in dialog.bundle().names()
        box.setChecked(True)
        listed = [dialog.file_list.item(i).data(0x0100) for i in range(dialog.file_list.count())]
        assert "usage.json" in listed
        dialog.file_list.setCurrentRow(listed.index("usage.json"))
        shown = dialog.text_view.toPlainText()
        assert shown == dialog.bundle().file("usage.json").text and "pymetrix:fit_equation" in shown
    finally:
        dialog.deleteLater()


def test_the_usage_dialog_shows_clears_and_switches_counting(app, counted):
    from pymetrix.ui import usage_qt

    s = _session()
    s.run(FitEquation("c ~ y", name="fit"))
    with pytest.raises(PyMetrixError):
        s.run(FitEquation("c ~ nothing_here", name="bad"))
    usage.note_view("Dataset")
    dialog = usage_qt.UsageDialog(None)
    try:
        assert dialog.table.rowCount() == 1 and dialog.table.item(0, 0).text() == "pymetrix:fit_equation"
        assert [dialog.table.item(0, c).data(0) for c in (1, 2, 3)] == [2, 1, 1]
        assert "Dataset 1" in dialog.totals.text() and "Q 2" in dialog.totals.text()
        assert dialog.count_box.isChecked() and "Counting is on" in dialog.where.text()
        from PySide6.QtWidgets import QLabel

        assert "nothing is sent" in " ".join(w.text() for w in dialog.findChildren(QLabel))
        dialog.clear_button.click()
        assert dialog.table.rowCount() == 0 and not (counted / "usage.json").exists()
        dialog.count_box.setChecked(False)
        assert not usage.counting() and usage_qt.saved_choice() is False and "Counting is off" in dialog.where.text()
        dialog.count_box.setChecked(True)
        assert usage.counting() and usage_qt.saved_choice() is True
    finally:
        usage_qt.save_choice(True)
        dialog.deleteLater()


def test_the_help_menu_opens_the_usage_summary(app, home, first_run):
    from pymetrix.ui import usage_qt
    from pymetrix.ui.qt import main_window

    window = main_window(Session())
    try:
        labels = [a.text().replace("&", "") for a in window.help_menu.actions()]
        assert usage_qt.MENU_LABEL in labels
        dialog = window.usage_summary()
        assert isinstance(dialog, usage_qt.UsageDialog) and window.usage_summary() is dialog  # one at a time
        dialog.close()
    finally:
        window.close()
        window.deleteLater()


def test_the_app_counts_from_start_unless_switched_off(app, home):
    from pymetrix.ui import usage_qt

    try:
        usage_qt.save_choice(False)
        assert usage_qt.start(app) is False and not usage.counting()
        usage_qt.save_choice(True)
        assert usage_qt.start(app) is True and usage.usage_summary()["interfaces"] == {"app": 1}
    finally:
        usage_qt.save_choice(True)
        try:
            app.aboutToQuit.disconnect(usage.flush)
        except (RuntimeError, TypeError):
            pass


def test_the_help_topic_says_what_is_counted_and_how_to_stop():
    from pymetrix.help import topic

    text = topic("report-a-problem").text
    for words in ("Usage summary", "usage_summary(", "clear_usage(", "count_usage(", "never", "usage.json"):
        assert words in text, words


def test_a_flush_that_cannot_take_the_lock_keeps_its_counts_for_later(counted):
    """Another pymetrix still writing after LOCK_SECONDS: the counts are not written over its (which lost one of the
    two), they wait for the next flush; the flush at exit, with no later one, writes anyway."""
    usage.flush()
    before = (counted / "usage.json").read_bytes() if (counted / "usage.json").exists() else None
    _session().run(FitEquation("c ~ y", name="fit"))
    lock = counted / (usage.FILE_NAME + ".lock")
    lock.write_text("")  # held by another process, not stale
    try:
        assert usage.flush(wait=0.05) is False and usage.counting()
        assert ((counted / "usage.json").read_bytes() if (counted / "usage.json").exists() else None) == before
    finally:
        lock.unlink()
    assert usage.flush()
    assert _file(counted)["commands"]["pymetrix:fit_equation"]["count"] == 1
    _session().run(FitEquation("c ~ y", name="fit"))
    lock.write_text("")
    try:
        assert usage.flush(wait=0.05, final=True)  # at exit: written anyway
    finally:
        lock.unlink()
    assert _file(counted)["commands"]["pymetrix:fit_equation"]["count"] == 2
