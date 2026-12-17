"""A newer PyMetrix in the app (pymetrix.ui.updates_qt): the check on opening (off in tests unless a test turns it on,
once a day, kept in the app's settings), the bar with What's new, Install and restart and Not now, Help → Check for
updates… (up to date, newer, or the error), the preference, and Install and restart handing the work to the update
helper. PyPI, GitHub, pip and the helper's process are all faked."""

import json
import os
import time

import pytest

QtWidgets = pytest.importorskip("PySide6.QtWidgets")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pymetrix import updates  # noqa: E402
from pymetrix.commands import Session  # noqa: E402
from pymetrix.updates import CheckResult, Installed, Plan, Update  # noqa: E402

CORE = Installed("pymetrix", "0.1.0a29")
FINANCE = Installed("pymetrix-finance", "0.1.0a29")


def _page(*versions):
    return json.dumps({"releases": {v: [{"filename": "x.whl"}] for v in versions}}).encode()


class FakePyPI:
    def __init__(self, pages):
        self.pages, self.asked = pages, []

    def __call__(self, url, timeout):
        name = url.split("/")[-2]
        self.asked.append(name)
        answer = self.pages[name]
        if isinstance(answer, BaseException):
            raise answer
        return answer


NEWER = {"pymetrix": _page("0.1.0a29", "0.1.0a30"), "pymetrix-finance": _page("0.1.0a29", "0.1.0a30")}


def refuse(url, timeout):
    raise AssertionError(f"PyPI asked: {url}")


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(scope="module")
def window(app):
    from pymetrix.ui.qt import main_window

    win = main_window(Session())
    yield win
    win.state["session"].dirty = False
    win.close()


@pytest.fixture
def fresh(window, monkeypatch):
    """No result, Not now or note kept; the bar hidden; the plan a pip install (whatever this machine is)."""
    from pymetrix.ui import updates_qt

    def clear():
        settings = updates_qt._settings()
        settings.remove("updates")
        settings.sync()
        found = getattr(window, "update_bar", None)
        if found is not None:
            found.hide()

    clear()
    monkeypatch.setattr(updates, "plan", lambda found, packages=None, python=None: Plan("pip", [["py", "-m", "pip"]], "py -m pip"))
    yield updates_qt
    clear()


def _labels(bar):
    return [b.text() for b in bar.findChildren(QtWidgets.QPushButton) if not b.isHidden()]


def test_no_check_on_opening_in_tests_unless_a_test_turns_it_on(fresh, window):
    assert updates.switched_off() and not fresh.automatic()
    assert fresh.start(window, opener=refuse, background=False, packages=[CORE]) is False
    assert getattr(window, "update_bar", None) is None or window.update_bar.isHidden()


def test_the_check_on_opening_shows_the_bar_with_the_note_the_first_time(fresh, window, monkeypatch):
    monkeypatch.delenv(updates.ENV)
    pypi = FakePyPI(NEWER)
    assert fresh.start(window, opener=pypi, now=1000.0, background=False, packages=[CORE, FINANCE])
    bar = window.update_bar
    assert pypi.asked == ["pymetrix", "pymetrix-finance"]
    assert not bar.isHidden() and bar.parent() is window.centralWidget()  # above the workspace, not a dialog
    assert bar.message.text() == ("pymetrix 0.1.0a30 is available (you have 0.1.0a29); also newer: pymetrix-finance "
                                  "0.1.0a30.")
    assert not bar.note.isHidden() and "pypi.org" in bar.note.text() and "nothing about you" in bar.note.text()
    assert bar.note.text() == fresh.NOTE
    assert "Edit → Preferences" in bar.note.text()
    assert _labels(bar) == ["What's new", "Install and restart", "Not now"]
    bar.hide()
    # the next opening, the same day: the kept result, PyPI not asked, and no note
    assert fresh.start(window, opener=refuse, now=1000.0 + 3600, background=False, packages=[CORE, FINANCE])
    assert not bar.isHidden() and bar.note.isHidden()
    # a day on: asked again
    pypi = FakePyPI({"pymetrix": _page("0.1.0a29"), "pymetrix-finance": _page("0.1.0a29")})
    bar.hide()
    assert fresh.start(window, opener=pypi, now=1000.0 + updates.DAY, background=False, packages=[CORE, FINANCE])
    assert pypi.asked == ["pymetrix", "pymetrix-finance"] and bar.isHidden()  # up to date: nothing said


def test_a_failed_check_on_opening_is_silent_and_tried_again(fresh, window, monkeypatch):
    monkeypatch.delenv(updates.ENV)
    fresh._set(fresh.NOTED_KEY, True)
    assert fresh.start(window, opener=FakePyPI({"pymetrix": OSError("offline")}), now=1000.0, background=False,
                       packages=[CORE])
    assert getattr(window, "update_bar", None) is None or window.update_bar.isHidden()
    assert fresh.kept_result() is None  # not kept: the next opening asks again
    pypi = FakePyPI(NEWER)
    fresh.start(window, opener=pypi, now=1001.0, background=False, packages=[CORE])
    assert pypi.asked == ["pymetrix"] and not window.update_bar.isHidden()


def test_not_now_keeps_quiet_about_that_version_until_a_newer_one(fresh, window, monkeypatch):
    monkeypatch.delenv(updates.ENV)
    fresh._set(fresh.NOTED_KEY, True)
    fresh.start(window, opener=FakePyPI(NEWER), now=1000.0, background=False, packages=[CORE])
    bar = window.update_bar
    bar.not_now_button.click()
    assert bar.isHidden() and fresh.dismissed() == {"pymetrix": "0.1.0a30"}
    fresh.start(window, opener=refuse, now=2000.0, background=False, packages=[CORE])  # the kept result: quiet
    assert bar.isHidden()
    fresh.start(window, opener=FakePyPI({"pymetrix": _page("0.1.0a31")}), now=1000.0 + updates.DAY, background=False,
                packages=[CORE])
    assert not bar.isHidden() and bar.message.text().startswith("pymetrix 0.1.0a31 is available")


def test_the_preference_switches_the_check_off(fresh, window, monkeypatch):
    monkeypatch.delenv(updates.ENV)
    assert fresh.check_on_opening()  # on by default
    dialog = window.open_preferences()
    try:
        assert dialog.check_updates.isChecked() and dialog.check_updates.text() == "Check for a newer version on opening"
        dialog.check_updates.setChecked(False)
        dialog.findChild(QtWidgets.QDialogButtonBox).button(QtWidgets.QDialogButtonBox.StandardButton.Ok).click()
    finally:
        dialog.close()
    assert not fresh.check_on_opening() and not fresh.automatic()
    assert fresh.start(window, opener=refuse, background=False, packages=[CORE]) is False
    fresh.save_check_on_opening(True)
    monkeypatch.setenv(updates.ENV, "1")
    dialog = window.open_preferences()
    try:
        assert any(updates.ENV in label.text() for label in dialog.findChildren(QtWidgets.QLabel))
    finally:
        dialog.close()


def test_the_check_runs_in_the_background_and_reports_on_the_gui_thread(fresh, window, monkeypatch, app):
    monkeypatch.delenv(updates.ENV)
    fresh._set(fresh.NOTED_KEY, True)

    def slow(url, timeout):
        time.sleep(0.05)
        return NEWER["pymetrix"]

    assert fresh.start(window, opener=slow, now=1000.0, packages=[CORE])
    thread = next(t for t in __import__("threading").enumerate() if t.name == "pymetrix-update-check")
    deadline = time.monotonic() + 10
    while (getattr(window, "update_bar", None) is None or window.update_bar.isHidden()) and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert not window.update_bar.isHidden() and not thread.is_alive()


def test_help_check_for_updates_says_up_to_date_newer_or_the_error(fresh, window):
    labels = [a.text().replace("&", "") for a in window.help_menu.actions()]
    assert labels[labels.index("Plugins…") + 1] == fresh.MENU_LABEL == "Check for updates…"
    fresh._set(fresh.DISMISSED_KEY, json.dumps({"pymetrix": "0.1.0a30"}))  # asked for: shown even if put off
    for pages, packages, expected in (
            ({"pymetrix": _page("0.1.0a29"), "pymetrix-finance": _page("0.1.0a29")}, [CORE, FINANCE],
             f"PyMetrix {updates.__version__} is up to date, and its 1 plugin too."),
            (NEWER, [CORE], "pymetrix 0.1.0a30 is available (you have 0.1.0a29)."),
            ({"pymetrix": OSError("Name or service not known")}, [CORE],
             "Could not check for updates: could not reach PyPI: Name or service not known.")):
        window.check_for_updates(opener=FakePyPI(pages), background=False, packages=packages, show=False)
        assert window.update_message.text() == expected
    window.check_for_updates(opener=FakePyPI(NEWER), background=False, packages=[CORE], show=False)
    assert not window.update_bar.isHidden() and "What's new" in _labels(window.update_bar)


def test_the_install_button_says_what_it_will_do(fresh, window, monkeypatch):
    bar = fresh.bar(window)
    for kind, label in (("pip", "Install and restart"), ("pull", "Pull the latest code"), ("command", "How to update…")):
        monkeypatch.setattr(updates, "plan", lambda found, packages=None, python=None, k=kind: Plan(k, text="x"))
        bar.show_updates([Update("pymetrix-finance", "0.1.0a29", "0.1.0a30")])
        assert _labels(bar) == [label, "Not now"]  # What's new is the core's release notes: not for a plugin alone


def test_whats_new_shows_the_release_notes_without_scripts(fresh, window):
    changelog = "# Changelog\n\n## 0.1.0a30: more (1 January 2027)\n\n- **Check for updates.** <script>x()</script>\n"
    dialog = fresh.whats_new_dialog(window, "0.1.0a30", opener=lambda url, t: changelog.encode(), background=False)
    try:
        assert dialog.windowTitle() == "What's new in PyMetrix 0.1.0a30"
        text = dialog.text.toPlainText()
        assert "Check for updates." in text and "0.1.0a29" not in text
    finally:
        dialog.close()
    failed = fresh.whats_new_dialog(window, "0.1.0a30", opener=FakePyPI({"pymetrix": OSError("offline")}),
                                    background=False)
    try:
        assert "Could not fetch the release notes" in failed.text.toPlainText()
        assert "github.com/GeoffHeenan/pymetrix/blob/v0.1.0a30/CHANGELOG.md" in failed.text.toPlainText()
    finally:
        failed.close()


class FakeWindow:
    """What Install and restart needs of the window: closing it (its own close path asks about unsaved work)."""

    def __init__(self, closes, path=None):
        self.closes, self.closed = closes, 0
        self.state = {"session": type("S", (), {"path": path})()}

    def close(self):
        self.closed += 1
        return self.closes


def test_install_and_restart_closes_the_app_and_starts_the_helper(fresh, tmp_path, monkeypatch):
    project = tmp_path / "work.pymx"
    project.write_text("x", encoding="utf-8")
    monkeypatch.setattr(updates, "plan", lambda found, packages=None, python=None: Plan(
        "pip", [["py", "-m", "pip", "install", "--upgrade", "pymetrix==0.1.0a30"]], "py -m pip install --upgrade pymetrix==0.1.0a30"))
    monkeypatch.setattr(fresh.tempfile, "mkdtemp", lambda prefix="": str(tmp_path))
    started, quit_, questions = [], [], []

    def popen(command, **options):
        started.append((command, options))
        return "helper"

    found = [Update("pymetrix", "0.1.0a29", "0.1.0a30")]
    cancelled = FakeWindow(closes=True)
    assert fresh.install_updates(cancelled, found, ask=lambda q: False, popen=popen, quit_app=quit_.append) is None
    assert cancelled.closed == 0 and started == []  # never without the click
    kept_open = FakeWindow(closes=False)  # Cancel when asked about unsaved work
    assert fresh.install_updates(kept_open, found, ask=lambda q: True, popen=popen, quit_app=lambda: quit_.append(1)) is None
    assert started == [] and quit_ == []
    window = FakeWindow(closes=True, path=project)
    assert fresh.install_updates(window, found, ask=lambda q: questions.append(q) or True, popen=popen,
                                 quit_app=lambda: quit_.append(1)) == "helper"
    assert "py -m pip install --upgrade pymetrix==0.1.0a30" in questions[0] and "unsaved work" in questions[0]
    command, options = started[0]
    assert command[1:3] == ["-m", "pymetrix_app.update_helper"] and options["stdin"] is not None
    plan = json.loads((tmp_path / "plan.json").read_text(encoding="utf-8"))
    assert plan["kind"] == "pip" and plan["steps"] == [["py", "-m", "pip", "install", "--upgrade", "pymetrix==0.1.0a30"]]
    assert plan["restart"][1:] == ["-m", "pymetrix_app", str(project)]  # the project that was open
    assert plan["report"] == str(tmp_path / "report.json") and quit_ == [1]
    fresh._HELPERS.clear()
    with pytest.raises(RuntimeError, match="fake popen"):  # never started for real in tests
        fresh.launch_helper(Plan("pip", [["x"]], "x"), folder=str(tmp_path))


def test_where_nothing_can_be_run_the_command_is_shown_to_copy(fresh, window, monkeypatch, app):
    monkeypatch.setattr(updates, "plan", lambda found, packages=None, python=None: Plan(
        "command", text="py -m pip install --upgrade pymetrix==0.1.0a30", why="this is a conda environment: update it with conda"))
    dialog = fresh.install_updates(window, [Update("pymetrix", "0.1.0a29", "0.1.0a30")],
                                   ask=lambda q: pytest.fail("nothing is run, so nothing is asked"))
    try:
        assert dialog.command.text() == "py -m pip install --upgrade pymetrix==0.1.0a30" and dialog.command.isReadOnly()
        dialog.copy_button.click()
        assert app.clipboard().text() == "py -m pip install --upgrade pymetrix==0.1.0a30"
    finally:
        dialog.close()


def test_after_an_update_the_app_says_how_it_went(fresh, window, tmp_path, app):
    done = tmp_path / "report.json"
    done.write_text(json.dumps({"ok": True, "summary": "installed", "command": "c", "output": "Successfully installed"}),
                    encoding="utf-8")
    assert fresh.show_report(window, str(done))["ok"] and not done.exists()
    bar = window.update_bar
    assert bar.message.text().startswith("PyMetrix was updated (installed)") and _labels(bar) == ["Details…", "OK"]
    failed = tmp_path / "failed.json"
    failed.write_text(json.dumps({"ok": False, "summary": "pip did not complete", "command": "py -m pip install x",
                                  "output": "ERROR: no space"}), encoding="utf-8")
    fresh.show_report(window, str(failed))
    assert "did not complete: pip did not complete" in bar.message.text()
    assert _labels(bar) == ["Details…", "Copy command", "OK"]
    bar.copy_button.click()
    assert app.clipboard().text() == "py -m pip install x"
    details = bar._details()
    try:
        assert details.output.toPlainText() == "ERROR: no space" and details.command.text() == "py -m pip install x"
    finally:
        details.close()
    assert fresh.show_report(window, str(tmp_path / "missing.json")) is None
