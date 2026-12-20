"""Help → Report a problem…: the dialog that makes a problem report (``pymetrix.feedback``), shows
exactly what it holds before it is saved, saves it and opens the reviewer's email program addressed to
``feedback.FEEDBACK_ADDRESS``. Nothing is sent by pymetrix: the reviewer attaches the file and sends the email.

Also here: the screenshots (pymetrix's own windows, never the desktop), the hooks that offer a report when an error
nothing caught reaches Python (``install_excepthook``), the Report button of a failed step's message box
(``add_report_button``), and the offer at start of a report on a hard crash of the last run (``offer_crash_logs``).
"""

from __future__ import annotations

import sys
import threading
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import feedback
from .._version import __version__

MENU_LABEL = "Report a problem…"
MENU_TIP = (f"For reviewers of this alpha: makes a report file to email to {feedback.FEEDBACK_ADDRESS}; you see what it "
            "holds first, and nothing is sent until you send the email yourself")
_SKIPPED_TYPES = (Qt.WindowType.Popup, Qt.WindowType.ToolTip, Qt.WindowType.SplashScreen, Qt.WindowType.Desktop)


def _windows(exclude: tuple[Any, ...] = ()) -> list[Any]:
    app = QtWidgets.QApplication.instance()
    if app is None:
        return []
    out = []
    for w in app.topLevelWidgets():
        if (not w.isVisible() or not w.isWindow() or w in exclude or isinstance(w, QtWidgets.QMenu)
                or w.windowType() in _SKIPPED_TYPES or w.width() <= 1 or w.height() <= 1):
            continue
        out.append(w)
    main = [w for w in out if isinstance(w, QtWidgets.QMainWindow)]  # the main window first
    return main + [w for w in out if w not in main]


def screenshots(exclude: tuple[Any, ...] = ()) -> dict[str, bytes]:
    """PNG pictures of pymetrix's own open windows (the main window, dialogs, floating panels), each grabbed from the
    window itself (``QWidget.grab``): never the desktop or another program's windows."""
    out: dict[str, bytes] = {}
    for i, w in enumerate(_windows(exclude), start=1):
        pixmap = w.grab()
        data = QtCore.QByteArray()
        buffer = QtCore.QBuffer(data)
        buffer.open(QtCore.QIODevice.OpenModeFlag.WriteOnly)
        pixmap.save(buffer, "PNG")
        buffer.close()
        title = w.windowTitle() or w.objectName() or type(w).__name__
        out[f"{i:02d}-{feedback.redact(title)}"] = bytes(data.data())
    return out


def _size(n: int) -> str:
    for unit in ("bytes", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:,} {unit}" if unit == "bytes" else f"{n:.1f} {unit}"
        n /= 1024
    return ""


class ReportDialog(QtWidgets.QDialog):
    """The report dialog: what the reviewer says, the parts to include, a preview of every file, then Save."""

    def __init__(self, parent: Any, session: Any, error: Any = None, crash: str = "", shots: dict[str, bytes] | None = None):
        super().__init__(parent)
        self.setObjectName("report-problem")
        self.setWindowTitle("Report a problem")
        self.session, self.crash = session, crash
        self.error = feedback._error_text(error)
        self.shots = screenshots(exclude=(self,)) if shots is None else shots  # before this dialog shows
        self.prepared = feedback.prepare(session)
        self.restricted = feedback.restricted(session)
        self.folder = feedback.default_folder()
        self.saved_path: Path | None = None
        self.mail_url = ""
        self.open_url: Callable[[Any], Any] = QtGui.QDesktopServices.openUrl  # tests replace it
        self._bundle: feedback.Bundle | None = None

        layout = QtWidgets.QVBoxLayout(self)
        intro = QtWidgets.QLabel(
            f"<b>For reviewers of the pymetrix {__version__} alpha.</b> This makes a report file for the maintainers. "
            f"It goes to <b>{feedback.FEEDBACK_ADDRESS}</b> only by an email you send yourself: pymetrix sends "
            "nothing. You can see every file below before it is saved; your home folder and login name are taken "
            "out of the text.")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        if self.error or crash:
            what = ("pymetrix closed unexpectedly last time" if crash else "pymetrix hit an error it did not expect")
            note = QtWidgets.QLabel(f"{what}: its details are included below (crash.txt). Saying what you were doing "
                                    "helps most.")
            note.setWordWrap(True)
            layout.addWidget(note)

        form = QtWidgets.QFormLayout()
        self.title_edit = QtWidgets.QLineEdit()
        self.title_edit.setPlaceholderText("A short title, e.g. Forecast chart empty after Re-run")
        self.description_edit = QtWidgets.QPlainTextEdit()
        self.description_edit.setPlaceholderText("What happened, and what you expected")
        self.description_edit.setMaximumHeight(110)
        self.steps_edit = QtWidgets.QPlainTextEdit()
        self.steps_edit.setPlaceholderText("Optional: the steps that make it happen")
        self.steps_edit.setMaximumHeight(70)
        for label, widget in (("&Title:", self.title_edit), ("&What happened:", self.description_edit),
                              ("Steps to re&produce:", self.steps_edit)):
            caption = QtWidgets.QLabel(label)
            caption.setBuddy(widget)
            form.addRow(caption, widget)
        layout.addLayout(form)

        parts = QtWidgets.QGroupBox("Include")
        grid = QtWidgets.QVBoxLayout(parts)
        self.boxes: dict[str, QtWidgets.QCheckBox] = {}
        data_size = sum(len(b) for b in self.prepared["data"].values())
        project = self.prepared["project"]
        extra = {
            "screenshots": f" ({len(self.shots)} window{'s' if len(self.shots) != 1 else ''}; they may show numbers from your data)",
            "script": " (session.py and history.json: the code may hold file paths and formulas)",
            "environment": " (pymetrix, plugins, Python, libraries, operating system, screens)",
            "data": f" ({len(self.prepared['data'])} dataset{'s' if len(self.prepared['data']) != 1 else ''}, {_size(data_size)})",
            "project": f" ({_size(len(project))}, as saved: it holds your data, notes and file paths)" if project is not None
                       else f" (unavailable: {self.prepared['project_error']})",
            "usage": " (how often you used each command, kept on this computer: no data, names or paths; "
                     "Help → Usage summary… shows it)",
        }
        for part in feedback.PARTS:
            box = QtWidgets.QCheckBox(feedback.PART_LABELS[part] + extra[part])
            box.setChecked(part in feedback.DEFAULT_PARTS)
            box.toggled.connect(self.refresh_preview)
            self.boxes[part] = box
            grid.addWidget(box)
        if not self.shots:
            self.boxes["screenshots"].setChecked(False)
            self.boxes["screenshots"].setEnabled(False)
        if session is None or not self.prepared["data"]:
            self.boxes["data"].setEnabled(False)
        if project is None:
            self.boxes["project"].setEnabled(False)
        if session is None:
            self.boxes["script"].setChecked(False)
            self.boxes["script"].setEnabled(False)
        if self.restricted:
            for part in ("screenshots", "script", "data", "project"):
                self.boxes[part].setChecked(False)
                self.boxes[part].setEnabled(False)
            limit = QtWidgets.QLabel("This project allows only metadata to leave the computer (its assistant setting), "
                                     "so its code, data, project file and screenshots are left out: its steps are "
                                     "listed by dialog only.")
            limit.setWordWrap(True)
            grid.addWidget(limit)
        layout.addWidget(parts)
        for line in (self.title_edit.textChanged, self.description_edit.textChanged, self.steps_edit.textChanged):
            line.connect(self._text_changed)

        preview = QtWidgets.QGroupBox("What the report holds")
        row = QtWidgets.QHBoxLayout(preview)
        self.file_list = QtWidgets.QListWidget()
        self.file_list.setMaximumWidth(260)
        self.file_list.currentRowChanged.connect(self._show_file)
        row.addWidget(self.file_list)
        self.viewer = QtWidgets.QStackedWidget()
        self.text_view = QtWidgets.QPlainTextEdit()
        self.text_view.setReadOnly(True)
        self.image_view = QtWidgets.QLabel()
        self.image_view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.viewer.addWidget(self.text_view)
        self.viewer.addWidget(self.image_view)
        row.addWidget(self.viewer, 1)
        layout.addWidget(preview, 1)

        where = QtWidgets.QHBoxLayout()
        self.folder_label = QtWidgets.QLabel()
        where.addWidget(self.folder_label, 1)
        change = QtWidgets.QPushButton("&Folder…")
        change.clicked.connect(self._choose_folder)
        where.addWidget(change)
        self.show_folder_button = QtWidgets.QPushButton("Show in fo&lder")
        self.show_folder_button.clicked.connect(self.show_in_folder)
        self.show_folder_button.setEnabled(False)
        where.addWidget(self.show_folder_button)
        layout.addLayout(where)
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.status)

        buttons = QtWidgets.QDialogButtonBox()
        self.email_button = buttons.addButton("&Save and open email", QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole)
        self.save_button = buttons.addButton("Save &only", QtWidgets.QDialogButtonBox.ButtonRole.ActionRole)
        self.close_button = buttons.addButton(QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        self.email_button.clicked.connect(lambda: self.save(open_email=True))
        self.save_button.clicked.connect(lambda: self.save(open_email=False))
        self.close_button.clicked.connect(self.reject)
        layout.addWidget(buttons)
        self._update_folder()
        self.refresh_preview()
        self.resize(820, 760)

    # what is chosen ----------------------------------------------------------------------------------------------
    def include(self) -> set[str]:
        return {part for part, box in self.boxes.items() if box.isChecked() and box.isEnabled()}

    def bundle(self) -> feedback.Bundle:
        """The report as the dialog stands."""
        if self._bundle is None:
            self._bundle = feedback.gather(
                self.session, self.description_edit.toPlainText(), title=self.title_edit.text(),
                steps=self.steps_edit.toPlainText(), include=self.include(), error=self.error or None,
                crash=self.crash, screenshots=self.shots, prepared=self.prepared)
        return self._bundle

    def _text_changed(self) -> None:
        self._bundle = None
        if self.file_list.currentItem() is not None and self.file_list.currentItem().data(Qt.ItemDataRole.UserRole) in ("README.md", "report.json"):
            self.refresh_preview()

    def refresh_preview(self) -> None:
        """List the files the report will hold, with their sizes; the selected one is shown beside the list."""
        self._bundle = None
        bundle = self.bundle()
        current = self.file_list.currentItem()
        keep = current.data(Qt.ItemDataRole.UserRole) if current is not None else "README.md"
        self.file_list.blockSignals(True)
        self.file_list.clear()
        for f in bundle.files:
            item = QtWidgets.QListWidgetItem(f"{f.name}  ({_size(len(f.data))})")
            item.setData(Qt.ItemDataRole.UserRole, f.name)
            self.file_list.addItem(item)
        self.file_list.blockSignals(False)
        names = bundle.names()
        self.file_list.setCurrentRow(names.index(keep) if keep in names else 0)
        self._show_file(self.file_list.currentRow())
        self.status.setText(f"{len(names)} files, {_size(bundle.size)} in all.")

    def _show_file(self, row: int) -> None:
        if row < 0:
            return
        f = self.bundle().file(self.file_list.item(row).data(Qt.ItemDataRole.UserRole))
        if f.name.endswith(".png"):
            pixmap = QtGui.QPixmap()
            pixmap.loadFromData(f.data, "PNG")
            self.image_view.setPixmap(pixmap.scaled(520, 400, Qt.AspectRatioMode.KeepAspectRatio,
                                                    Qt.TransformationMode.SmoothTransformation))
            self.viewer.setCurrentWidget(self.image_view)
        else:
            self.text_view.setPlainText(f.text if f.is_text else
                                        f"{f.name}: {_size(len(f.data))}, binary (data as Parquet, or the project file).")
            self.viewer.setCurrentWidget(self.text_view)

    # saving ---------------------------------------------------------------------------------------------------
    def _update_folder(self) -> None:
        self.folder_label.setText(f"Folder: {self.folder}")

    def _choose_folder(self) -> None:
        chosen = QtWidgets.QFileDialog.getExistingDirectory(self, "Save the report in", str(self.folder))
        if chosen:
            self.folder = Path(chosen)
            self._update_folder()

    def save(self, open_email: bool = True) -> Path:
        """Write the report into the folder; with ``open_email``, open the email program on a message to the
        feedback address (the reviewer attaches the file and sends it)."""
        bundle = self.bundle()
        try:
            self.saved_path = bundle.write(self.folder)
        except OSError as exc:
            QtWidgets.QMessageBox.critical(self, "Could not save the report", str(exc))
            raise
        self.mail_url = feedback.mailto_url(bundle.report, self.saved_path)
        self.show_folder_button.setEnabled(True)
        message = f"Saved as {self.saved_path}."
        if open_email:
            opened = self.open_url(QtCore.QUrl(self.mail_url))
            message += (f" Attach this file to the email to {feedback.FEEDBACK_ADDRESS} and send it."
                        if opened is not False else
                        f" No email program opened: email the file to {feedback.FEEDBACK_ADDRESS}.")
        else:
            message += f" Email it to {feedback.FEEDBACK_ADDRESS} when you are ready."
        self.status.setText(message)
        self.close_button.setText("Close")
        return self.saved_path

    def show_in_folder(self) -> None:
        if self.saved_path is not None:
            self.open_url(QtCore.QUrl.fromLocalFile(str(self.saved_path.parent)))


def report_dialog(parent: Any, session: Any, error: Any = None, crash: str = "", shots: dict[str, bytes] | None = None) -> ReportDialog:
    return ReportDialog(parent, session, error=error, crash=crash, shots=shots)


# --- errors nothing caught -------------------------------------------------------------------------------------------

class _Relay(QtCore.QObject):
    """Carries an error from whichever thread it was raised on to the GUI thread. The queued call is the relay's own
    slot, so the event is posted to the relay (a plain Python function would get it posted to a helper object that
    PySide6 6.6 makes, which ``sendPostedEvents(relay)`` does not reach)."""
    raised = QtCore.Signal(str)

    def __init__(self, parent: Any, deliver: Callable[[str], None]) -> None:
        super().__init__(parent)
        self._deliver = deliver
        self.raised.connect(self.offer, Qt.ConnectionType.QueuedConnection)

    @QtCore.Slot(str)
    def offer(self, text: str) -> None:
        self._deliver(text)


def install_excepthook(window: Any, offer: Callable[[str], Any] | None = None) -> Callable[[], None]:
    """Offer a report when an error nothing caught reaches Python, on the GUI thread or another
    (``sys.excepthook``, ``threading.excepthook``): the previous hooks still run first (the traceback is still
    printed). ``offer(traceback_text)`` defaults to ``window.report_problem(error=...)``. Returns the function that
    puts the previous hooks back."""
    previous_sys, previous_thread = sys.excepthook, threading.excepthook
    shown: set[str] = set()

    busy: list[bool] = []

    def deliver(text: str) -> None:
        if text in shown or busy:  # the same error again (a timer, say), or one raised while offering: offered once
            return
        shown.add(text)
        busy.append(True)
        try:
            (offer or (lambda t: window.report_problem(error=t)))(text)
        except Exception:  # noqa: BLE001 - the report itself failed: printed, never offered again in a loop
            traceback.print_exc()
        finally:
            busy.clear()

    relay = _Relay(window, deliver)

    def hook(kind: type[BaseException], value: BaseException, tb: Any) -> None:
        previous_sys(kind, value, tb)
        if not issubclass(kind, (KeyboardInterrupt, SystemExit)):
            relay.raised.emit("".join(traceback.format_exception(kind, value, tb)))

    def thread_hook(args: Any) -> None:
        previous_thread(args)
        if args.exc_type is not None and not issubclass(args.exc_type, (KeyboardInterrupt, SystemExit)):
            relay.raised.emit("".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback)))

    sys.excepthook, threading.excepthook = hook, thread_hook

    def restore() -> None:
        if sys.excepthook is hook:
            sys.excepthook = previous_sys
        if threading.excepthook is thread_hook:
            threading.excepthook = previous_thread

    restore.hook, restore.thread_hook, restore.relay = hook, thread_hook, relay  # type: ignore[attr-defined]
    return restore


def _host(widget: Any) -> Any:
    while widget is not None:
        if callable(getattr(widget, "report_problem", None)):
            return widget
        widget = widget.parentWidget()
    return None


def add_report_button(box: Any, parent: Any, exc: BaseException) -> Any:
    """A failed step's message box: a Report a problem… button when the error is not one of pymetrix's own (those
    say what to change) and the box belongs to the main window. Returns the button, or None."""
    from ..errors import PyMetrixError

    host = _host(parent)
    if host is None or isinstance(exc, (PyMetrixError, OSError)):
        return None
    button = box.addButton("&Report a problem…", QtWidgets.QMessageBox.ButtonRole.ActionRole)
    button.setToolTip(MENU_TIP)
    button.clicked.connect(lambda: host.report_problem(error=exc))
    return button


# --- hard crashes -----------------------------------------------------------------------------------------------

def offer_crash_logs(window: Any, answer: Callable[[list[Path]], str] | None = None) -> list[Path]:
    """At start: when the last run crashed hard (``feedback.crash_logs``), ask whether to report it; the logs are
    then moved aside (``feedback.dismiss_crash_log``) whatever the answer, so each is offered once. ``answer(logs)`` ->
    ``"report"`` | ``"no"`` replaces the question (tests). Returns the logs offered."""
    logs = feedback.crash_logs()
    if not logs:
        return []
    text = "\n\n".join(f"== {p.name} ==\n{feedback.read_crash_log(p)}" for p in logs[-3:])
    if answer is not None:
        choice = answer(logs)
    else:
        box = QtWidgets.QMessageBox(window)
        box.setWindowTitle("pymetrix closed unexpectedly")
        box.setText("pymetrix closed unexpectedly last time. Would you like to make a report for the maintainers?")
        box.setInformativeText(f"You see what it holds before it is saved; it goes to {feedback.FEEDBACK_ADDRESS} only "
                               "if you email it.")
        yes = box.addButton("&Make a report…", QtWidgets.QMessageBox.ButtonRole.AcceptRole)
        box.addButton("&Not now", QtWidgets.QMessageBox.ButtonRole.RejectRole)
        box.exec()
        choice = "report" if box.clickedButton() is yes else "no"
    for p in logs:
        feedback.dismiss_crash_log(p)
    if choice == "report":
        window.report_problem(crash=text)
    return logs


def install(window: Any, current: Callable[[], Any], help_menu: Any) -> Any:
    """Help → Report a problem…, and ``window.report_problem(error=None, crash="")``, which opens the
    dialog (one at a time) on the current session."""
    dialogs: list[ReportDialog] = []

    def report_problem(error: Any = None, crash: str = "") -> ReportDialog:
        if dialogs and dialogs[0].isVisible() and not (error or crash):
            dialogs[0].raise_()
            dialogs[0].activateWindow()
            return dialogs[0]
        dialog = report_dialog(window, current(), error=error, crash=crash)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.finished.connect(lambda _=0, d=dialog: d in dialogs and dialogs.remove(d))
        dialogs.insert(0, dialog)
        dialog.show()
        return dialog

    action = help_menu.addAction(MENU_LABEL)
    action.setToolTip(MENU_TIP)
    action.setStatusTip(MENU_TIP)
    action.triggered.connect(lambda: report_problem())
    window.report_problem, window.report_dialogs = report_problem, dialogs
    return action
