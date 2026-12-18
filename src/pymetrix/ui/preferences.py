"""Edit → Preferences… (the application menu's Preferences on macOS): app-wide choices kept for the next start.

Charts: how new charts draw missing periods in lines and bands (``gaps``: "break", the built-in default, or
"connect"). The choice is kept in the app's settings (``QSettings("pymetrix", "desktop")``, key ``charts/gaps``) and
applied to each new session as a recorded step, ``set_figure_defaults(gaps=...)`` (the ``FigureDefaults`` command),
so the session's script (``set_figure_defaults('connect')``) and a project saved from it draw the same charts on a machine without the preference. A
project opened later sets its own defaults from its steps. The built-in default is not recorded: a session that
keeps it has no extra step.

Appearance: **Reduce motion** (key ``appearance/reduce_motion``, off by default) makes the Start window's tour change
its preview at once instead of fading it in. Qt tells no platform's reduced-motion preference reliably, so the app
keeps its own; it is not part of any project.

Updates: **Check for a newer version on opening** (key ``updates/check_on_opening``, on by default): once a day, when the
app opens, ask pypi.org whether a newer PyMetrix is out (``pymetrix.ui.updates_qt``). ``PYMETRIX_NO_UPDATE_CHECK=1``
switches it off whatever this says.

Recovery: **Autosave for recovery** (key ``autosave_minutes``: 2 when on, the default, and 0 when off; in File until
0.1.0a30): every 2 minutes, a copy of unsaved work in ~/.pymetrix/recovery, offered back after a crash.
"""

from __future__ import annotations

import contextlib
from typing import Any

__all__ = ["AUTOSAVE_KEY", "GAPS_KEY", "MOTION_KEY", "apply_at_start", "autosave_on", "save_autosave", "preferences_dialog", "reduce_motion", "save_gaps",
           "save_reduce_motion", "saved_gaps"]

GAPS_KEY = "charts/gaps"  # in QSettings("pymetrix", "desktop")
GAPS_CHOICES = (("break", "Break the line (a gap where periods are missing)"),
                ("connect", "Connect with a straight line across them"))


MOTION_KEY = "appearance/reduce_motion"
AUTOSAVE_KEY = "autosave_minutes"  # minutes between copies of unsaved work; 0 is off
AUTOSAVE_MINUTES = 2


def _settings() -> Any:
    from PySide6.QtCore import QSettings

    return QSettings(QSettings.defaultFormat(), QSettings.Scope.UserScope, "pymetrix", "desktop")


def saved_gaps() -> str:
    """The kept choice ("break" when none is, or the settings cannot be read)."""
    from ..figures import BUILT_IN_DEFAULTS, GAPS

    try:
        value = _settings().value(GAPS_KEY, BUILT_IN_DEFAULTS["gaps"])
    except Exception:  # noqa: BLE001 - a preference that cannot be read is the built-in default, never a failure
        return BUILT_IN_DEFAULTS["gaps"]
    return value if value in GAPS else BUILT_IN_DEFAULTS["gaps"]


def save_gaps(gaps: str) -> None:
    """Keep ``gaps`` for the next start (a setting that cannot be written is let go)."""
    from ..errors import SpecificationError
    from ..figures import GAPS

    if gaps not in GAPS:
        raise SpecificationError(f"gaps is one of {', '.join(GAPS)}, not {gaps!r}")
    with contextlib.suppress(Exception):
        settings = _settings()
        settings.setValue(GAPS_KEY, gaps)
        settings.sync()


def reduce_motion() -> bool:
    """Whether to change things at once rather than animate them (off when unset or unreadable)."""
    try:
        value = _settings().value(MOTION_KEY, False)
    except Exception:  # noqa: BLE001 - a preference that cannot be read is the default
        return False
    return value is True or str(value).lower() in ("true", "1")


def save_reduce_motion(on: bool) -> None:
    """Keep Reduce motion (a setting that cannot be written is let go)."""
    with contextlib.suppress(Exception):
        settings = _settings()
        settings.setValue(MOTION_KEY, bool(on))
        settings.sync()


def autosave_on() -> bool:
    """Whether Autosave for recovery is on (on when unset or unreadable)."""
    try:
        return float(_settings().value(AUTOSAVE_KEY, AUTOSAVE_MINUTES)) > 0
    except Exception:  # noqa: BLE001 - a preference that cannot be read is the default
        return True


def save_autosave(on: bool) -> None:
    """Keep Autosave for recovery on or off (a setting that cannot be written is let go)."""
    with contextlib.suppress(Exception):
        settings = _settings()
        settings.setValue(AUTOSAVE_KEY, AUTOSAVE_MINUTES if on else 0)
        settings.sync()


def apply_at_start(session: Any) -> bool:
    """Set the kept chart defaults in a new ``session`` as a recorded step, where they differ from the built-in ones
    (and from the session's own, set already); returns whether a step was recorded."""
    from ..commands import FigureDefaults
    from ..figures import BUILT_IN_DEFAULTS, figure_defaults

    gaps = saved_gaps()
    if gaps == BUILT_IN_DEFAULTS["gaps"] and figure_defaults()["gaps"] == gaps:
        return False
    session.run(FigureDefaults(gaps=gaps))
    return True


def preferences_dialog(parent: Any, run_step: Any) -> Any:
    """The Preferences dialog: a Charts group with how new charts draw missing periods; Appearance, Updates and
    Recovery (Autosave for recovery). OK keeps the choice for the next
    start and, if it changes the session's default, records ``set_figure_defaults`` with ``run_step`` (the app's way
    of running a command as a step)."""
    from PySide6 import QtWidgets

    from ..commands import FigureDefaults
    from ..figures import figure_defaults

    dialog = QtWidgets.QDialog(parent)
    dialog.setWindowTitle("Preferences")
    layout = QtWidgets.QVBoxLayout(dialog)
    charts = QtWidgets.QGroupBox("Charts", dialog)
    form = QtWidgets.QFormLayout(charts)
    gaps = QtWidgets.QComboBox(charts)
    for value, text in GAPS_CHOICES:
        gaps.addItem(text, value)
    now = figure_defaults()["gaps"]
    gaps.setCurrentIndex(max(0, gaps.findData(now)))
    gaps.setToolTip("how new charts draw lines and bands where periods are missing (a blank, or a date left out); the dates "
                    "keep every period either way, and a chart's own setting (Titles, shading and marks) overrides this")
    form.addRow("Missing periods:", gaps)
    layout.addWidget(charts)
    note = QtWidgets.QLabel("Kept for the next start; recorded in the session's script as set_figure_defaults(...).", dialog)
    note.setWordWrap(True)
    layout.addWidget(note)
    appearance = QtWidgets.QGroupBox("Appearance", dialog)
    box = QtWidgets.QVBoxLayout(appearance)
    motion = QtWidgets.QCheckBox("Reduce motion", appearance)
    motion.setChecked(reduce_motion())
    motion.setToolTip("change the Start window's previews at once instead of fading them in; kept for this computer, "
                      "not in the project")
    box.addWidget(motion)
    layout.addWidget(appearance)
    dialog.motion = motion
    from . import updates_qt
    from .. import updates

    updates_box = QtWidgets.QGroupBox("Updates", dialog)
    column = QtWidgets.QVBoxLayout(updates_box)
    check = QtWidgets.QCheckBox("Check for a newer version on opening", updates_box)
    check.setChecked(updates_qt.check_on_opening())
    check.setToolTip("once a day, when PyMetrix opens, ask pypi.org whether a newer version is out; nothing about you or "
                     "your work is sent. Help → Check for updates… asks at any time")
    column.addWidget(check)
    if updates.switched_off():
        off = QtWidgets.QLabel(f"Switched off on this computer by {updates.ENV}.", updates_box)
        off.setWordWrap(True)
        column.addWidget(off)
    layout.addWidget(updates_box)
    dialog.check_updates = check
    recovery_box = QtWidgets.QGroupBox("Recovery", dialog)
    rows = QtWidgets.QVBoxLayout(recovery_box)
    autosave = QtWidgets.QCheckBox("Autosave for recovery", recovery_box)
    autosave.setChecked(autosave_on())
    autosave.setToolTip("every 2 minutes, a copy of unsaved work in ~/.pymetrix/recovery, offered back after a crash; "
                        "never written over the project itself")
    rows.addWidget(autosave)
    layout.addWidget(recovery_box)
    dialog.autosave = autosave
    buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
                                         dialog)
    layout.addWidget(buttons)
    dialog.gaps = gaps

    def accept() -> None:
        chosen = gaps.currentData()
        save_gaps(chosen)
        save_reduce_motion(motion.isChecked())
        updates_qt.save_check_on_opening(check.isChecked())
        save_autosave(autosave.isChecked())
        if chosen != figure_defaults()["gaps"] and not run_step(FigureDefaults(gaps=chosen)):
            return
        dialog.accept()

    buttons.accepted.connect(accept)
    buttons.rejected.connect(dialog.reject)
    return dialog
