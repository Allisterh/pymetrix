"""Report a problem (pymetrix.feedback, pymetrix.ui.feedback_qt): the bundle a reviewer of the alpha emails to the
maintainers, made only with their consent, shown before it is saved, redacted, and never sent by pymetrix."""

from __future__ import annotations

import io
import itertools
import json
import os
import re
import sys
import threading
import zipfile
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import numpy as np
import pandas as pd
import pytest

import pymetrix
from pymetrix import feedback
from pymetrix.commands import Session
from pymetrix.data import Dataset

MARK = 98765.4321  # a data value that must never reach a text part


@pytest.fixture
def session() -> Session:
    s = Session()
    frame = pd.DataFrame({"y": np.arange(8.0), "x": np.full(8, MARK)},
                         index=pd.period_range("2000Q1", periods=8, freq="Q", name="time"))
    s.objects["macro"] = Dataset.from_frame(frame)
    s.run_code("a = 1 + 1", "immediate")
    with pytest.raises(NameError):  # a failed step, recorded with its error
        s.run_code("b = undefined_name + 1", "immediate")
    return s


def _bundle_texts(bundle: feedback.Bundle) -> str:
    return "\n".join(f.text for f in bundle.files if f.is_text)


# --- contents --------------------------------------------------------------------------------------------------

SHOTS = {"01-PyMetrix": b"\x89PNG fake"}
COMBOS = [set(c) for n in range(len(feedback.PARTS) + 1) for c in itertools.combinations(feedback.PARTS, n)]


@pytest.fixture(scope="module")
def prepared_session():
    s = Session()
    frame = pd.DataFrame({"y": np.arange(8.0), "x": np.full(8, MARK)},
                         index=pd.period_range("2000Q1", periods=8, freq="Q", name="time"))
    s.objects["macro"] = Dataset.from_frame(frame)
    s.run_code("a = 1 + 1", "immediate")
    return s, feedback.prepare(s)


@pytest.mark.parametrize("parts", COMBOS, ids=lambda c: "+".join(sorted(c)) or "nothing")
def test_each_combination_of_parts_holds_exactly_its_files(prepared_session, parts):
    s, prepared = prepared_session
    bundle = feedback.gather(s, "It broke", title="Broken", include=parts, screenshots=SHOTS, prepared=prepared)
    names = set(bundle.names())
    expected = {"README.md", "report.json", "history.json"}
    if "script" in parts:
        expected.add("session.py")
    if "screenshots" in parts:
        expected.add("screenshots/01-PyMetrix.png")
    if "data" in parts:
        expected.add("data/macro.parquet")
    if "project" in parts:
        expected.add("project.pymx")
    if "usage" in parts:
        expected.add("usage.json")
    assert names == expected
    report = bundle.report
    assert report["included"] == {p: p in parts for p in feedback.PARTS}
    assert ("environment" in report) == ("environment" in parts)
    assert report["files"] == bundle.names()
    assert feedback.check_report(report) == []
    history = json.loads(bundle.file("history.json").data)
    assert all(("code" in step) == ("script" in parts) for step in history["steps"])
    if "data" not in parts and "project" not in parts:
        assert str(MARK) not in _bundle_texts(bundle)  # values only with the data (or the project) chosen


def test_defaults_leave_out_the_data_and_the_project(session, tmp_path, monkeypatch):
    if "PySide6.QtWidgets" in sys.modules:  # windows other tests left open would be photographed
        from pymetrix.ui import feedback_qt
        monkeypatch.setattr(feedback_qt, "screenshots", lambda *a, **k: [])
    assert feedback.DEFAULT_PARTS == {"screenshots", "script", "environment"}
    bundle = feedback.gather(session, "x", screenshots=SHOTS)
    assert not any(n.startswith("data/") for n in bundle.names()) and "project.pymx" not in bundle.names()
    assert {"session.py", "history.json", "screenshots/01-PyMetrix.png"} <= set(bundle.names())
    assert bundle.report["environment"]["pymetrix"] == pymetrix.__version__
    path = pymetrix.report_problem(session, "x", path=tmp_path)  # from code: no Qt windows, no screenshots
    with zipfile.ZipFile(path) as z:
        assert not any(n.startswith(("data/", "screenshots/")) for n in z.namelist()) and "project.pymx" not in z.namelist()
    assert len(session.history) == 2  # not a step: nothing recorded


def test_the_history_has_status_warnings_and_errors(session):
    history = json.loads(feedback.gather(session, include={"script"}).file("history.json").data)
    ok, failed = history["steps"]
    assert ok["ok"] and ok["code"] == "a = 1 + 1" and not failed["ok"] and "undefined_name" in failed["error"]
    assert history["objects"][0]["name"] == "macro" and history["objects"][0]["n_rows"] == 8
    assert str(MARK) not in json.dumps(history)


def test_the_zip_reads_back_and_report_json_validates(session, tmp_path):
    error = None
    try:
        raise RuntimeError("boom")
    except RuntimeError as exc:
        error = exc
    path = pymetrix.report_problem(session, "Described", title="Title", steps="1. open\n2. click", error=error,
                                   include={"script", "environment"}, path=tmp_path)
    assert path.parent == tmp_path and path.name.startswith("pymetrix-report-") and path.suffix == ".zip"
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        report = json.loads(z.read("report.json"))
        assert set(z.namelist()) == set(report["files"])
        assert "RuntimeError: boom" in z.read("crash.txt").decode()
        readme = z.read("README.md").decode()
    assert feedback.check_report(report) == []
    assert report["title"] == "Title" and report["steps_to_reproduce"] == "1. open\n2. click"
    assert "RuntimeError: boom" in report["traceback"] and report["crash"] is False
    assert "How to reproduce" in readme and feedback.FEEDBACK_ADDRESS in readme
    assert feedback.check_report({**report, "schema_version": 99}) == ["schema_version is not 1"]
    assert "missing included" in feedback.check_report({k: v for k, v in report.items() if k != "included"})


def test_an_unknown_part_is_refused(session):
    with pytest.raises(pymetrix.PyMetrixError, match="no part pictures"):
        feedback.gather(session, include={"pictures"})


# --- redaction --------------------------------------------------------------------------------------------------

def test_the_home_folder_and_login_name_are_taken_out(session, tmp_path, monkeypatch):
    home = tmp_path / "home" / "zelda"
    home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    for key in ("USER", "USERNAME", "LOGNAME"):
        monkeypatch.setenv(key, "zelda")
    monkeypatch.setattr(feedback.getpass, "getuser", lambda: "zelda")
    assert feedback.redact(f"open {home}/data/x.csv") == "open ~/data/x.csv"
    assert feedback.redact(f'File "{home}\\x.py", by zelda') == 'File "~\\x.py", by <user>'
    assert feedback.redact(f"{home}2/other") == f"{home}2/other"  # neither the home folder nor the name as a word
    session.run_code(f"where = {str(home / 'data' / 'gdp.csv')!r}", "immediate")
    try:
        raise OSError(f"cannot read {home}/data/gdp.csv for zelda")
    except OSError as exc:
        error = exc
    bundle = feedback.gather(session, f"My files are in {home}", title="zelda's report", include=set(feedback.PARTS) - {"project"},
                             error=error, screenshots=SHOTS)
    texts = _bundle_texts(bundle)
    assert "zelda" not in texts and str(home) not in texts
    assert re.search(r"~[\\/]+data[\\/]+gdp\.csv", bundle.file("session.py").text)  # Windows: ~\\data\\gdp.csv in the code
    assert "~/data/gdp.csv" in bundle.file("crash.txt").text
    assert "<user>'s report" == bundle.report["title"]
    url = feedback.mailto_url(bundle.report, home / "Downloads" / bundle.file_name)
    assert "zelda" not in unquote(url) and str(home) not in unquote(url)


# --- disclosure -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["metadata_only", "local_model"])
def test_a_project_that_allows_only_metadata_keeps_code_data_and_pictures_out(session, mode):
    session.attachments["pymetrix-assistant"] = {"mode": mode.encode()}
    assert feedback.restricted(session)
    bundle = feedback.gather(session, "x", include=set(feedback.PARTS), screenshots=SHOTS)
    assert set(bundle.names()) == {"README.md", "report.json", "history.json", "usage.json"}  # usage: no data
    assert set(bundle.report["withheld"]) == {"screenshots", "script", "data", "project"}
    assert bundle.report["included"] == {p: p in ("environment", "usage") for p in feedback.PARTS}
    assert "any disclosure mode" in bundle.report["included_notes"]["usage"]
    history = json.loads(bundle.file("history.json").data)
    assert history["steps"] and all("code" not in s and "error" not in s for s in history["steps"])
    assert "1 + 1" not in _bundle_texts(bundle) and str(MARK) not in _bundle_texts(bundle)


@pytest.mark.parametrize("mode", ["off", "full_context"])
def test_other_disclosure_modes_leave_the_choice_to_the_reviewer(session, mode):
    session.attachments["pymetrix-assistant"] = {"mode": mode.encode()}
    assert not feedback.restricted(session)
    assert "session.py" in feedback.gather(session, include={"script"}).names()


# --- writing ----------------------------------------------------------------------------------------------------

def test_the_zip_is_written_atomically(session, tmp_path, monkeypatch):
    target = tmp_path / "report.zip"
    target.write_bytes(b"the earlier report")
    bundle = feedback.gather(session, "x", include={"script"})
    real = zipfile.ZipFile.writestr
    calls = []

    def failing(self, *args, **kwargs):
        calls.append(args)
        if len(calls) == 2:
            raise OSError("disk full")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "writestr", failing)
    with pytest.raises(OSError, match="disk full"):
        bundle.write(target)
    assert target.read_bytes() == b"the earlier report" and sorted(p.name for p in tmp_path.iterdir()) == ["report.zip"]
    monkeypatch.setattr(zipfile.ZipFile, "writestr", real)
    assert bundle.write(target) == target and zipfile.is_zipfile(target)


def test_the_email_link(session, tmp_path):
    bundle = feedback.gather(session, "The chart is empty & wrong?\nSecond line", title="Empty chart", include={"environment"})
    zip_path = tmp_path / bundle.file_name
    url = feedback.mailto_url(bundle.report, zip_path)
    parts = urlsplit(url)
    assert parts.scheme == "mailto" and parts.path == feedback.FEEDBACK_ADDRESS == "feedback@pymetrix.org"
    query = parse_qs(parts.query)
    assert set(query) == {"subject", "body"}  # no attachment: a mailto link cannot carry one
    assert query["subject"] == [f"[pymetrix report] {pymetrix.__version__} Empty chart"]
    body = query["body"][0]
    assert body.startswith("The chart is empty & wrong?\nSecond line") and f"pymetrix {pymetrix.__version__}" in body
    assert f"attach the report file before sending: {bundle.file_name}" in body
    assert " " not in url and "\n" not in url and "&" not in unquote(parts.query.split("&body=")[0])[len("subject="):]
    long = feedback.mailto_url({**bundle.report, "description": "x" * 5000}, zip_path)
    assert len(long) < 2000 + 500


# --- the app ----------------------------------------------------------------------------------------------------

QtWidgets = pytest.importorskip("PySide6.QtWidgets")
QtCore = pytest.importorskip("PySide6.QtCore")


@pytest.fixture
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_screenshots_are_of_pymetrix_windows_only(app):
    from PySide6.QtGui import QImage

    from pymetrix.ui import feedback_qt

    window = QtWidgets.QMainWindow()
    window.setWindowTitle("PyMetrix — test")
    window.resize(420, 310)
    window.show()
    hidden = QtWidgets.QDialog()
    hidden.resize(200, 100)
    app.processEvents()
    try:
        shots = feedback_qt.screenshots()
        windows = feedback_qt._windows()
        assert window in windows and hidden not in windows and len(shots) == len(windows)
        name = next(n for n in shots if n.endswith("PyMetrix — test"))
        image = QImage.fromData(shots[name], "PNG")
        ratio = window.devicePixelRatio()
        assert (image.width(), image.height()) == (round(420 * ratio), round(310 * ratio))
        screen = app.primaryScreen().size()
        assert (image.width(), image.height()) != (screen.width(), screen.height())  # the window, not the desktop
        assert window not in feedback_qt._windows(exclude=(window,))
    finally:
        window.close()
        window.deleteLater()
        hidden.deleteLater()


def test_the_dialog_previews_then_saves_and_opens_the_email(app, session, tmp_path):
    from pymetrix.ui.feedback_qt import ReportDialog

    dialog = ReportDialog(None, session, shots=SHOTS)
    try:
        assert {p: b.isChecked() for p, b in dialog.boxes.items()} == {
            "screenshots": True, "script": True, "environment": True, "data": False, "project": False, "usage": False}
        assert dialog.boxes["data"].isEnabled() and dialog.boxes["project"].isEnabled()
        assert "1 dataset" in dialog.boxes["data"].text()
        assert any(f" {unit}, as saved" in dialog.boxes["project"].text() for unit in ("bytes", "KB", "MB"))
        listed = [dialog.file_list.item(i).data(0x0100) for i in range(dialog.file_list.count())]
        assert listed == dialog.bundle().names() and "session.py" in listed and "project.pymx" not in listed
        dialog.file_list.setCurrentRow(listed.index("session.py"))
        assert "a = 1 + 1" in dialog.text_view.toPlainText()
        dialog.boxes["data"].setChecked(True)
        dialog.boxes["script"].setChecked(False)
        listed = [dialog.file_list.item(i).data(0x0100) for i in range(dialog.file_list.count())]
        assert "data/macro.parquet" in listed and "session.py" not in listed
        dialog.title_edit.setText("Empty chart")
        dialog.description_edit.setPlainText("It was empty")
        assert dialog.bundle().report["title"] == "Empty chart"
        opened = []
        dialog.open_url = lambda url: opened.append(url.toString()) or True
        dialog.folder = tmp_path
        path = dialog.save(open_email=True)
        assert path.parent == tmp_path and zipfile.is_zipfile(path)
        with zipfile.ZipFile(path) as z:
            assert "data/macro.parquet" in z.namelist() and "session.py" not in z.namelist()
            assert pd.read_parquet(io.BytesIO(z.read("data/macro.parquet")))["x"].iloc[0] == MARK
        assert len(opened) == 1 and opened[0].startswith("mailto:feedback@pymetrix.org?subject=")
        assert str(path) in dialog.status.text() and dialog.show_folder_button.isEnabled()
        dialog.show_in_folder()
        assert opened[1] == f"file://{tmp_path}" or opened[1].endswith(tmp_path.name)
        again = dialog.save(open_email=False)
        assert len(opened) == 2 and again.exists()
    finally:
        dialog.deleteLater()


def test_the_dialog_respects_disclosure_and_names_where_it_goes(app, session):
    from pymetrix.ui.feedback_qt import ReportDialog

    session.attachments["pymetrix-assistant"] = {"mode": b"metadata_only"}
    dialog = ReportDialog(None, session, error="Traceback...\nValueError: x", shots=SHOTS)
    try:
        assert all(not dialog.boxes[p].isEnabled() for p in ("screenshots", "script", "data", "project"))
        assert set(dialog.bundle().names()) == {"README.md", "report.json", "history.json", "crash.txt"}
        text = " ".join(w.text() for w in dialog.findChildren(QtWidgets.QLabel))
        assert "feedback@pymetrix.org" in text and "sends nothing" in text and "only metadata" in text
    finally:
        dialog.deleteLater()


def test_the_main_window_has_the_menu_line_and_failed_steps_offer_a_report(app, first_run):
    from pymetrix.errors import PyMetrixError
    from pymetrix.ui import feedback_qt
    from pymetrix.ui.dialog_checks import error_box
    from pymetrix.ui.qt import main_window

    window = main_window(Session())
    try:
        labels = [a.text().replace("&", "") for a in window.help_menu.actions()]
        assert feedback_qt.MENU_LABEL in labels and labels.index(feedback_qt.MENU_LABEL) + 2 == labels.index("About PyMetrix")
        assert labels[labels.index(feedback_qt.MENU_LABEL) + 1] == "Usage summary…"  # beside it (tests/test_usage.py)
        dialog = window.report_problem()
        assert dialog.isVisible() and window.report_problem() is dialog  # one at a time
        dialog.close()
        box = error_box(window, "Forecast", RuntimeError("internal"), show=False)
        assert box.report_button is not None
        shown = []
        window.report_problem = lambda **kw: shown.append(kw)
        box.report_button.click()
        assert isinstance(shown[0]["error"], RuntimeError)
        assert error_box(window, "Forecast", PyMetrixError("choose a series"), show=False).report_button is None
        assert error_box(None, "Forecast", RuntimeError("x"), show=False).report_button is None
    finally:
        window.close()
        window.deleteLater()


def _deliver(restore):
    """Deliver the offers the hooks queued, and nothing else: app.processEvents() would also run whatever earlier tests
    left pending in the application's event queue (a timer, a redraw), and an error raised there reaches the hooks
    under test as one more uncaught error, so these tests failed or passed by the order the tests ran in."""
    QtCore.QCoreApplication.sendPostedEvents(restore.relay, 0)


def test_the_excepthooks_offer_a_report_and_are_put_back(app, monkeypatch):
    from pymetrix.ui.feedback_qt import install_excepthook

    printed = []
    monkeypatch.setattr(sys, "excepthook", lambda *a: printed.append("sys"))
    monkeypatch.setattr(threading, "excepthook", lambda a: printed.append("thread"))
    before_sys, before_thread = sys.excepthook, threading.excepthook
    QtCore.QTimer.singleShot(0, lambda: 1 / 0)  # as another test may leave pending: it must not count as one of ours
    owner = QtWidgets.QWidget()
    offered = []
    restore = install_excepthook(owner, offer=offered.append)
    try:
        assert sys.excepthook is restore.hook and threading.excepthook is restore.thread_hook
        try:
            raise ValueError("nothing caught this")
        except ValueError:
            sys.excepthook(*sys.exc_info())
        _deliver(restore)
        assert printed == ["sys"] and len(offered) == 1 and "ValueError: nothing caught this" in offered[0]

        def work():
            raise KeyError("in a thread")

        thread = threading.Thread(target=work)
        thread.start()
        thread.join()
        _deliver(restore)
        assert printed == ["sys", "thread"] and len(offered) == 2 and "KeyError: 'in a thread'" in offered[1]
        try:
            raise KeyboardInterrupt
        except KeyboardInterrupt:
            sys.excepthook(*sys.exc_info())
        _deliver(restore)
        assert len(offered) == 2  # Ctrl+C is not a problem to report
    finally:
        restore()
        owner.deleteLater()
    assert sys.excepthook is before_sys and threading.excepthook is before_thread
    app.processEvents()  # the pending error runs now, with the hooks put back: printed, never offered
    assert len(offered) == 2 and printed[-1] == "sys"


def test_a_report_that_fails_is_not_offered_again_in_a_loop(app, monkeypatch):
    from pymetrix.ui.feedback_qt import install_excepthook

    monkeypatch.setattr(sys, "excepthook", lambda *a: None)
    owner = QtWidgets.QWidget()
    calls = []

    def broken(text):
        calls.append(text)
        raise RuntimeError("the report dialog failed")

    restore = install_excepthook(owner, offer=broken)
    try:
        try:
            raise ValueError("first")
        except ValueError:
            sys.excepthook(*sys.exc_info())
        _deliver(restore)
        _deliver(restore)
        assert len(calls) == 1
    finally:
        restore()
        owner.deleteLater()


def test_a_hard_crash_is_offered_at_the_next_start_then_moved_aside(app, tmp_path, monkeypatch):
    from pymetrix.ui.feedback_qt import offer_crash_logs

    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path))
    enabled = []
    monkeypatch.setattr(feedback.faulthandler, "enable", lambda file, all_threads=True: enabled.append(file.name))
    monkeypatch.setattr(feedback.faulthandler, "disable", lambda: enabled.append("off"))
    monkeypatch.setattr(feedback, "_CRASH_FILE", None)
    own = feedback.enable_crash_log()
    assert own.parent == tmp_path / "crashes" and enabled == [str(own)]
    assert feedback.enable_crash_log() == own  # once per process
    earlier = tmp_path / "crashes" / "crash-20261204-101010-4242.log"
    earlier.write_text(f'Fatal Python error: Segmentation fault\n  File "{Path.home()}/x.py", line 1\n')
    empty = tmp_path / "crashes" / "crash-20261203-101010-4343.log"
    empty.write_text("")
    assert feedback.crash_logs() == [earlier]  # not this run's, not an empty one

    class Window:
        def __init__(self):
            self.reports = []

        def report_problem(self, **kw):
            self.reports.append(kw)

    window = Window()
    assert offer_crash_logs(window, answer=lambda logs: "report") == [earlier]
    assert "Segmentation fault" in window.reports[0]["crash"]
    assert not earlier.exists() and (tmp_path / "crashes" / "offered" / earlier.name).exists()
    assert feedback.crash_logs() == [] and offer_crash_logs(window, answer=lambda logs: "report") == []
    bundle = feedback.gather(None, "crashed", crash=window.reports[0]["crash"])
    assert bundle.report["crash"] is True and "Segmentation fault" in bundle.file("crash.txt").text
    assert str(Path.home()) not in bundle.file("crash.txt").text
    feedback.disable_crash_log()  # a normal exit: the empty log goes
    assert not own.exists() and enabled[-1] == "off"


def test_the_help_topic_says_what_is_collected():
    from pymetrix.help import topic

    text = topic("report-a-problem").text
    for words in ("feedback@pymetrix.org", "nothing is sent", "Screenshots", "data", "~", "report_problem("):
        assert words in text


def test_a_windows_home_folder_is_taken_out_as_a_script_writes_it(monkeypatch):
    monkeypatch.setattr(feedback, "_homes", lambda: ["C:\\Users\\zq"])
    monkeypatch.setattr(feedback, "_user_names", lambda: [])
    code = "place = " + repr("C:\\Users\\zq\\data\\gdp.csv")  # 'C:\\Users\\zq\\data\\gdp.csv' in the script
    assert feedback.redact(code) == "place = '~\\\\data\\\\gdp.csv'"
    assert feedback.redact("open C:\\Users\\zq\\data") == "open ~\\data"
