"""A newer PyMetrix, in the app: the check on opening, the bar that tells about an update, Help → Check for updates…,
What's new, and Install and restart (``pymetrix.updates`` is the part without Qt).

The check on opening runs once the main window is up, in a thread of its own (the window never waits for it), at most
once a day: its result and time are kept in the app's settings (``QSettings("pymetrix", "desktop")``, keys under
``updates/``) and reused until a day has passed or what is installed has changed. A failure (offline, a proxy, an odd
answer) says nothing on opening. If anything is newer, a bar at the top of the workspace says so, with **What's new**,
**Install and restart** (or **Pull the latest code** for a git clone, or **How to update…** where nothing is run) and
**Not now**, which keeps quiet about that version (a newer one is mentioned again).

Switching it off: Edit → Preferences → **Check for a newer version on opening** (on by default), or the environment
variable ``PYMETRIX_NO_UPDATE_CHECK=1``. The first time the check runs, the bar says what it contacts and how to switch it
off. The tests set the variable (tests/conftest.py), so it never runs there unless a test turns it on with fakes.
"""

from __future__ import annotations

import contextlib
import json
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from html import escape
from pathlib import Path
from typing import Any

from PySide6 import QtWidgets
from PySide6.QtCore import QObject, Qt, Signal

from .. import updates
from . import metrics
from ..updates import CheckResult, Update

MENU_LABEL = "Check for updates…"
MENU_TIP = "Ask PyPI now whether a newer PyMetrix (or plugin) is out, and install it if you choose"
CHECK_KEY = "updates/check_on_opening"  # whether to check on opening (true by default)
RESULT_KEY = "updates/result"  # the last check's result (JSON), with its time
DISMISSED_KEY = "updates/not_now"  # {package: version} put off with Not now (JSON)
NOTED_KEY = "updates/noted"  # whether the first check's note has been shown
NOTE = "Checked on pypi.org once a day; nothing about you is sent. Switch off: Edit → Preferences."

_HELPERS: list[Any] = []  # the update helper's process: its pipe stays open until this process ends
_RELAYS: list[Any] = []  # background checks under way (kept until they report)


def _settings() -> Any:
    from PySide6.QtCore import QSettings

    return QSettings(QSettings.defaultFormat(), QSettings.Scope.UserScope, "pymetrix", "desktop")


def _get(key: str, default: Any = None) -> Any:
    try:
        return _settings().value(key, default)
    except Exception:  # noqa: BLE001 - a setting that cannot be read: the default
        return default


def _set(key: str, value: Any) -> None:
    with contextlib.suppress(Exception):
        settings = _settings()
        settings.setValue(key, value)
        settings.sync()


def check_on_opening() -> bool:
    """The preference: check for a newer version on opening (on unless switched off)."""
    return _get(CHECK_KEY, True) not in (False, "false", "0", 0)


def save_check_on_opening(on: bool) -> None:
    _set(CHECK_KEY, bool(on))


def automatic() -> bool:
    """Whether the check on opening runs: the preference is on and ``PYMETRIX_NO_UPDATE_CHECK`` does not stop it."""
    return check_on_opening() and not updates.switched_off()


def kept_result() -> CheckResult | None:
    text = _get(RESULT_KEY, "")
    return CheckResult.from_json(text) if isinstance(text, str) and text else None


def keep_result(result: CheckResult) -> None:
    if not result.error:  # a failed check is tried again at the next opening
        _set(RESULT_KEY, result.to_json())


def dismissed() -> dict[str, str]:
    try:
        data = json.loads(_get(DISMISSED_KEY, "") or "{}")
        return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
    except (TypeError, ValueError):
        return {}


def not_now(found: list[Update]) -> None:
    """Keep quiet about these versions (a newer one is mentioned again)."""
    kept = dismissed()
    kept.update({u.name: u.latest for u in found})
    _set(DISMISSED_KEY, json.dumps(kept))


class _Relay(QObject):
    """Brings a background thread's result to the GUI thread (a queued signal)."""

    done = Signal(object)


def in_background(work: Callable[[], Any], then: Callable[[Any], None], background: bool = True) -> Any:
    """Run ``work`` in a thread and call ``then`` with what it returned (or the exception it raised) on the GUI thread.
    With ``background`` False (tests), at once."""
    def call() -> Any:
        try:
            return work()
        except Exception as exc:  # noqa: BLE001 - handed to ``then``
            return exc

    if not background:
        then(call())
        return None
    relay = _Relay()
    _RELAYS.append(relay)

    def finish(value: Any) -> None:
        with contextlib.suppress(ValueError):
            _RELAYS.remove(relay)
        with contextlib.suppress(RuntimeError):  # the window it was for has gone
            then(value)

    relay.done.connect(finish, Qt.ConnectionType.QueuedConnection)
    thread = threading.Thread(target=lambda: relay.done.emit(call()), name="pymetrix-update-check", daemon=True)
    thread.start()
    return thread


# -- the bar ------------------------------------------------------------------------------------------------------------

class _OneLine(QtWidgets.QLabel):
    """A label kept to one line: its text cut short with "…" to the width it is given, the whole text in its tooltip
    (``text()`` gives the whole text)."""

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self._whole = ""
        self.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)

    def setText(self, text: str) -> None:  # noqa: N802 - Qt's name
        self._whole = text
        self.setToolTip(text)
        self._cut()

    def text(self) -> str:
        return self._whole

    def _cut(self) -> None:
        width = max(self.contentsRect().width(), 1)
        super().setText(self.fontMetrics().elidedText(self._whole, Qt.TextElideMode.ElideRight, width))

    def resizeEvent(self, event: Any) -> None:  # noqa: N802 - Qt's name
        super().resizeEvent(event)
        self._cut()

    def changeEvent(self, event: Any) -> None:  # noqa: N802 - Qt's name (the font changed: the text size setting)
        super().changeEvent(event)
        if self._whole:
            self._cut()

    def sizeHint(self) -> Any:  # noqa: N802 - Qt's name
        hint = super().sizeHint()
        hint.setWidth(self.fontMetrics().horizontalAdvance(self._whole) + 2 * self.margin() + 4)
        return hint


class UpdateBar(QtWidgets.QFrame):
    """The bar at the top of the workspace: a newer version (and the first check's note), with What's new, Install and
    restart and Not now; or how an update went, with Details… and Copy command."""

    def __init__(self, window: Any) -> None:
        super().__init__(window)
        self.window_ = window
        self.setObjectName("updateBar")
        self.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        self.setAutoFillBackground(True)
        self.setBackgroundRole(self.palette().ColorRole.AlternateBase)
        layout = QtWidgets.QVBoxLayout(self)
        metrics.set_margins(layout, "normal", "hairline")  # a compact bar: the grid's half step top and bottom
        metrics.set_spacing(layout, "hairline")
        # one line each, the message beside the buttons and the note (the first time) under them, cut short with "…"
        # where the room runs out (the whole text in their tooltips and in Help → Check for updates…): a wrapping
        # message took a fifth of a laptop's workspace with Windows' larger text and the side panels open
        row = QtWidgets.QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        self.message = _OneLine(self)
        row.addWidget(self.message, 1)
        self.note = _OneLine(self)
        self.note.setText(NOTE)
        self.whats_new_button = QtWidgets.QPushButton("What's new", self)
        self.whats_new_button.setToolTip("the release notes of the new version (its section of the CHANGELOG)")
        self.install_button = QtWidgets.QPushButton("Install and restart", self)
        self.details_button = QtWidgets.QPushButton("Details…", self)
        self.copy_button = QtWidgets.QPushButton("Copy command", self)
        self.copy_button.setToolTip("copy the command, to run it yourself")
        self.not_now_button = QtWidgets.QPushButton("Not now", self)
        self.not_now_button.setToolTip("hide this; this version is not mentioned again, a newer one will be")
        self.close_button = QtWidgets.QPushButton("OK", self)
        for button in (self.whats_new_button, self.install_button, self.details_button, self.copy_button,
                       self.not_now_button, self.close_button):
            row.addWidget(button, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addLayout(row)
        layout.addWidget(self.note)
        self.found: list[Update] = []
        self.report: dict[str, Any] = {}
        self.whats_new_button.clicked.connect(self._whats_new)
        self.install_button.clicked.connect(self._install)
        self.not_now_button.clicked.connect(self._not_now)
        self.close_button.clicked.connect(self.hide)
        self.details_button.clicked.connect(self._details)
        self.copy_button.clicked.connect(lambda: QtWidgets.QApplication.clipboard().setText(self.report.get("command", "")))
        self.hide()

    def _buttons(self, *shown: Any) -> None:
        for button in (self.whats_new_button, self.install_button, self.details_button, self.copy_button,
                       self.not_now_button, self.close_button):
            button.setVisible(button in shown)

    def show_updates(self, found: list[Update], note: bool = False) -> None:
        """Tell about ``found`` (and, the first time, what the check contacts)."""
        self.found, self.report = list(found), {}
        if not found:
            self.show_note()
            return
        self.message.setText(updates.summary(found) + ".")
        self.message.setVisible(True)
        self.note.setVisible(note)
        kind = updates.plan(found).kind
        self.install_button.setText({"pull": "Pull the latest code", "command": "How to update…"}.get(kind, "Install and restart"))
        self.install_button.setToolTip({"pull": "pull the latest commits of the clone's branch (git pull --ff-only) and "
                                                "start again",
                                        "command": "the command that installs it, to copy: nothing is run from here"}.get(
            kind, "close PyMetrix (asking to save your work), install the new version with pip, and start again"))
        shown = [self.install_button, self.not_now_button]
        if any(u.name == updates.CORE for u in found):
            shown.insert(0, self.whats_new_button)
        self._buttons(*shown)
        self.show()

    def show_note(self) -> None:
        """The first check's note on its own (nothing newer found, or not known yet)."""
        self.found, self.report = [], {}
        self.message.setText(NOTE)
        self.message.setVisible(True)
        self.note.setVisible(False)
        self._buttons(self.close_button)
        self.show()

    def show_report(self, report: dict[str, Any]) -> None:
        """How an update went: done, or not done with the error and the command to copy."""
        self.found, self.report = [], dict(report)
        self.note.setVisible(False)
        self.message.setVisible(True)
        if report.get("ok"):
            self.message.setText(f"PyMetrix was updated ({report.get('summary', 'done')}); this is version "
                                 f"{updates.__version__}.")
            self._buttons(self.details_button, self.close_button)
        else:
            self.message.setText(f"The update did not complete: {report.get('summary', 'an error')}. PyMetrix started "
                                 "as it was; Details… shows the output, Copy command copies the command to run yourself.")
            self._buttons(self.details_button, self.copy_button, self.close_button)
        self.show()

    def _whats_new(self) -> Any:
        core = next((u for u in self.found if u.name == updates.CORE), None)
        if core is None:
            return None
        dialog = whats_new_dialog(self.window_, core.latest)
        dialog.show()
        return dialog

    def _install(self) -> Any:
        return install_updates(self.window_, self.found)

    def _not_now(self) -> None:
        not_now(self.found)
        self.hide()

    def _details(self) -> Any:
        dialog = command_dialog(self.window_, "Update output", self.message.text(), self.report.get("command", ""),
                                self.report.get("output", ""))
        dialog.show()
        return dialog


def bar(window: Any) -> UpdateBar:
    """The window's update bar, made on first use at the top of its workspace (``window.top_bars``)."""
    found = getattr(window, "update_bar", None)
    if found is not None:
        return found
    made = UpdateBar(window)
    holder = getattr(window, "top_bars", None)
    if holder is not None:
        holder.insertWidget(0, made)
    window.update_bar = made
    return made


# -- checking -----------------------------------------------------------------------------------------------------------

def start(window: Any, opener: Any = None, now: float | None = None, background: bool = True,
          packages: list[Any] | None = None) -> bool:
    """The check on opening (if ``automatic()``): the kept result if it still stands, else PyPI asked in the
    background. Returns whether it ran. Failures are silent."""
    if not automatic():
        return False
    now = time.time() if now is None else now
    first = _get(NOTED_KEY, False) in (False, "false", "0", 0, None)
    if first:
        _set(NOTED_KEY, True)
        bar(window).show_note()

    def tell(result: Any) -> None:
        if not isinstance(result, CheckResult) or result.error:
            return
        keep_result(result)
        found = updates.to_mention(result, dismissed())
        if found:
            bar(window).show_updates(found, note=first)

    try:
        packages = updates.installed() if packages is None else packages
    except Exception:  # noqa: BLE001 - metadata that cannot be read: no check
        return False
    kept = kept_result()
    if updates.still_valid(kept, packages, now):
        tell(kept)
        return True
    in_background(lambda: updates.check(packages, opener=opener, now=now), tell, background)
    return True


def check_now(window: Any, opener: Any = None, background: bool = True, packages: list[Any] | None = None,
              show: bool = True) -> Any:
    """Help → Check for updates…: ask PyPI now (whatever was kept) and say what it found, newer, up to date or the
    error. The answer is a message box (``window.update_message``); anything newer is also shown in the bar."""
    with contextlib.suppress(Exception):
        window.statusBar().showMessage("Checking for updates…", 5000)

    def tell(result: Any) -> None:
        if not isinstance(result, CheckResult):
            result = CheckResult(error=f"could not check: {result}", when=time.time())
        box = QtWidgets.QMessageBox(window)
        box.setWindowTitle("Check for updates")
        if result.error:
            box.setIcon(QtWidgets.QMessageBox.Icon.Warning)
            box.setText(f"Could not check for updates: {result.error}.")
        elif result.updates:
            keep_result(result)
            bar(window).show_updates(result.updates)
            box.setText(updates.summary(result.updates) + ".")
            box.setInformativeText("The bar at the top of the window has What's new and the way to install it.")
        else:
            keep_result(result)
            others = len(result.checked) - 1
            also = f", and its {others} plugin{'s' if others != 1 else ''} too" if others > 0 else ""
            box.setText(f"PyMetrix {updates.__version__} is up to date{also}.")
        window.update_message = box
        if show:
            box.open()

    return in_background(lambda: updates.check(packages, opener=opener), tell, background)


# -- what's new ---------------------------------------------------------------------------------------------------------

def whats_new_dialog(parent: Any, version: str, opener: Any = None, background: bool = True) -> Any:
    """The release notes of pymetrix ``version`` (its CHANGELOG section, fetched from GitHub in the background, shown
    as Markdown: no scripts, links open in the browser), with the release page's link."""
    from packaging.version import Version

    from .fit import fit_to_screen

    version = str(Version(version))  # only a version goes into the title and the link
    dialog = QtWidgets.QDialog(parent)
    dialog.setObjectName("whatsNew")
    dialog.setWindowTitle(f"What's new in PyMetrix {version}")
    layout = QtWidgets.QVBoxLayout(dialog)
    text = QtWidgets.QTextBrowser(dialog)
    text.setOpenExternalLinks(True)
    text.setOpenLinks(True)
    text.setPlainText("Fetching the release notes…")
    layout.addWidget(text, 1)
    page = updates.RELEASE_PAGE.format(version=escape(version))
    link = QtWidgets.QLabel(f'<a href="{page}">The release on GitHub</a>', dialog)
    link.setOpenExternalLinks(True)
    link.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
    layout.addWidget(link)
    buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Close, dialog)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    dialog.text = text

    def show(result: Any) -> None:
        if isinstance(result, str):
            text.setMarkdown(result)
        else:
            reason = getattr(result, "reason", None) or result
            text.setPlainText(f"Could not fetch the release notes ({reason}). They are in the CHANGELOG on GitHub: "
                              f"{updates.REPOSITORY}/blob/v{version}/CHANGELOG.md")

    in_background(lambda: updates.whats_new(version, opener=opener), show, background)
    fit_to_screen(dialog, 680, 520)
    return dialog


# -- installing ---------------------------------------------------------------------------------------------------------

def command_dialog(parent: Any, title: str, message: str, command: str, output: str = "") -> Any:
    """A message, the command (selectable, with Copy command) and, if given, the output of what ran."""
    from .fit import fit_to_screen

    dialog = QtWidgets.QDialog(parent)
    dialog.setObjectName("updateCommand")
    dialog.setWindowTitle(title)
    layout = QtWidgets.QVBoxLayout(dialog)
    label = QtWidgets.QLabel(message, dialog)
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.PlainText)
    layout.addWidget(label)
    line = QtWidgets.QLineEdit(command, dialog)
    line.setReadOnly(True)
    line.setCursorPosition(0)
    line.setVisible(bool(command))
    layout.addWidget(line)
    shown = None
    if output:
        shown = QtWidgets.QPlainTextEdit(output, dialog)
        shown.setReadOnly(True)
        shown.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap)
        layout.addWidget(shown, 1)
    row = QtWidgets.QHBoxLayout()
    copy = QtWidgets.QPushButton("Copy command", dialog)
    copy.setVisible(bool(command))
    copy.clicked.connect(lambda: QtWidgets.QApplication.clipboard().setText(command))
    close = QtWidgets.QPushButton("Close", dialog)
    close.clicked.connect(dialog.accept)
    row.addWidget(copy)
    row.addStretch(1)
    row.addWidget(close)
    layout.addLayout(row)
    dialog.command, dialog.copy_button, dialog.output = line, copy, shown
    fit_to_screen(dialog, 640, 420 if output else 200)
    return dialog


def _console_python() -> str:
    """The Python to run the helper with: python.exe beside pythonw.exe on Windows (a console to show pip's output)."""
    exe = Path(sys.executable or "python")
    if sys.platform == "win32" and exe.name.lower() == "pythonw.exe" and exe.with_name("python.exe").exists():
        return str(exe.with_name("python.exe"))
    return str(exe)


def restart_command(project: str | None = None) -> list[str]:
    """The command that starts the app again (with the project that was open)."""
    from .shortcut import _gui_python

    return [str(_gui_python()), "-m", "pymetrix_app", *([project] if project else [])]


def launch_helper(plan: updates.Plan, project: str | None = None, popen: Any = None, folder: str | None = None) -> Any:
    """Write the plan and start ``pymetrix_app.update_helper`` with a pipe on its input, which stays open until this
    process ends: the helper then runs the plan and starts the app again."""
    place = Path(folder or tempfile.mkdtemp(prefix="pymetrix-update-"))
    data = {"kind": plan.kind, "steps": plan.steps, "text": plan.text, "root": plan.root, "reinstall": plan.reinstall,
            "restart": restart_command(project), "report": str(place / "report.json")}
    path = place / "plan.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    command = [_console_python(), "-m", "pymetrix_app.update_helper", str(path)]
    flags: dict[str, Any] = {}
    if sys.platform == "win32":
        flags["creationflags"] = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
    else:
        flags["start_new_session"] = True
    if popen is None:
        import os

        if os.environ.get("PYTEST_CURRENT_TEST"):
            raise RuntimeError("tests pass a fake popen: the update helper is never started for real")
        popen = subprocess.Popen
    process = popen(command, stdin=subprocess.PIPE, cwd=str(place), close_fds=True, **flags)
    _HELPERS.append(process)
    return process


def install_updates(window: Any, found: list[Update], packages: list[Any] | None = None, ask: Any = None,
                    popen: Any = None, quit_app: Any = None) -> Any:
    """Install and restart: never without this click (and the question it asks). A pip install or a git clone's
    pull is done by the helper once the app has closed (unsaved work asked about first, as on closing); anything
    else shows the command to copy. Returns the dialog shown, the helper's process, or None if cancelled."""
    if not found:
        return None
    plan = updates.plan(found, packages)
    if plan.kind == "command":
        if not plan.text:
            dialog = command_dialog(window, "How to update", plan.why.capitalize() + ".", "")
        else:
            dialog = command_dialog(window, "How to update",
                                    f"Nothing is run from here: {plan.why}. The command that installs it:", plan.text)
        dialog.show()
        return dialog
    what = "pull the latest code of the clone's branch" if plan.kind == "pull" else "install the new version"
    question = (f"PyMetrix will close (asking about unsaved work first), {what} with\n\n{plan.text}\n\nand start again. "
                "If it does not complete, PyMetrix starts as it was and shows the error.")
    if ask is None:
        box = QtWidgets.QMessageBox(window)
        box.setWindowTitle("Install and restart" if plan.kind == "pip" else "Pull the latest code")
        box.setText(question)
        go = box.addButton("Install and restart" if plan.kind == "pip" else "Pull and restart",
                           QtWidgets.QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QtWidgets.QMessageBox.StandardButton.Cancel)
        box.exec()
        if box.clickedButton() is not go:
            return None
    elif not ask(question):
        return None
    state = getattr(window, "state", None)
    session = state.get("session") if isinstance(state, dict) else None
    if not window.close():  # the app's own close: unsaved work is asked about, Cancel keeps it open
        return None
    path = getattr(session, "path", None)
    project = str(path) if path and Path(path).is_file() else None
    try:
        process = launch_helper(plan, project, popen)
    except OSError as exc:
        command_dialog(None, "Install and restart", f"Could not start the update ({exc}). Run the command yourself, "
                                                    "then start PyMetrix again:", plan.text).exec()
        process = None
    (quit_app or QtWidgets.QApplication.quit)()
    return process


# -- after an update ----------------------------------------------------------------------------------------------------

def show_report(window: Any, path: str) -> dict[str, Any] | None:
    """``--update-report``: how the update went, in the bar (the report file is then removed)."""
    try:
        where = Path(path)
        report = json.loads(where.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(report, dict):
        return None
    with contextlib.suppress(OSError):
        where.unlink()
    bar(window).show_report(report)
    return report


def install(window: Any, help_menu: Any) -> Any:
    """Help → Check for updates…, and ``window.check_for_updates()``."""
    action = help_menu.addAction(MENU_LABEL)
    action.setToolTip(MENU_TIP)
    action.setStatusTip(MENU_TIP)
    action.triggered.connect(lambda: check_now(window))
    window.check_for_updates = lambda **kw: check_now(window, **kw)
    return action
