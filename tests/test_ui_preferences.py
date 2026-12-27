"""Edit → Preferences… (pymetrix.ui.preferences): how new charts draw missing periods, kept in the app's settings for
the next start and applied to each new session as a recorded step, so the session's script draws the same charts on a
machine without the preference; the built-in default records nothing."""

import os

import pytest

QtWidgets = pytest.importorskip("PySide6.QtWidgets")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pymetrix import figure_defaults, set_figure_defaults
from pymetrix.commands import Session
from pymetrix.ui import preferences


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def built_in(app):
    """Each test starts and ends with the built-in default kept and in force."""
    preferences.save_gaps("break")
    set_figure_defaults(reset=True)
    yield
    preferences.save_gaps("break")
    set_figure_defaults(reset=True)


def _close(window):
    window.state["session"].dirty = False
    window.close()


def test_the_preference_is_kept_and_applied_to_a_new_session_as_a_step(app, built_in):
    from pymetrix.ui.qt import main_window

    first = main_window(Session())
    try:
        assert first.state["session"].history == []  # the built-in default: no step
        actions = {a.text().replace("&", ""): a for a in first.edit_menu.actions()}  # with its access key
        assert actions["Preferences…"].menuRole() == actions["Preferences…"].MenuRole.PreferencesRole
        dialog = first.open_preferences()
        assert dialog.gaps.currentData() == "break"
        dialog.gaps.setCurrentIndex(dialog.gaps.findData("connect"))
        dialog.findChild(QtWidgets.QDialogButtonBox).button(QtWidgets.QDialogButtonBox.StandardButton.Ok).click()
        assert preferences.saved_gaps() == "connect" and figure_defaults()["gaps"] == "connect"
        assert "set_figure_defaults(gaps='connect')" in first.state["session"].script()  # recorded where it is set
    finally:
        _close(first)
    set_figure_defaults(reset=True)  # as a new process starts: the built-in default, the setting still "connect"
    second = main_window(Session())
    try:
        session = second.state["session"]
        assert figure_defaults()["gaps"] == "connect"
        assert [r.code for r in session.history] == ["set_figure_defaults(gaps='connect')"]
    finally:
        _close(second)


def test_a_project_or_demo_keeps_its_own_steps(app, built_in):
    from pymetrix import demo
    from pymetrix.ui.qt import main_window

    preferences.save_gaps("connect")
    session = demo("consumption")
    steps = len(session.history)
    window = main_window(session)
    try:
        assert len(window.state["session"].history) == steps  # an opened session is not changed
    finally:
        _close(window)


def test_an_unreadable_setting_is_the_built_in_default(app, built_in):
    from PySide6.QtCore import QSettings

    QSettings(QSettings.defaultFormat(), QSettings.Scope.UserScope, "pymetrix", "desktop").setValue(preferences.GAPS_KEY, "sideways")
    assert preferences.saved_gaps() == "break"
    assert preferences.apply_at_start(Session()) is False


def test_reduce_motion_is_kept_for_this_computer_and_not_recorded(app, built_in):
    """Appearance → Reduce motion (the Start window's previews change at once): an app setting, off by default, and
    no step in the session."""
    from PySide6.QtCore import QSettings

    from pymetrix.ui.qt import main_window

    QSettings(QSettings.defaultFormat(), QSettings.Scope.UserScope, "pymetrix", "desktop").remove(preferences.MOTION_KEY)
    assert preferences.reduce_motion() is False
    window = main_window(Session())
    try:
        dialog = window.open_preferences()
        assert dialog.motion.isChecked() is False
        dialog.motion.setChecked(True)
        dialog.findChild(QtWidgets.QDialogButtonBox).button(QtWidgets.QDialogButtonBox.StandardButton.Ok).click()
        assert preferences.reduce_motion() is True and window.state["session"].history == []
        assert window.open_preferences().motion.isChecked()
    finally:
        preferences.save_reduce_motion(False)
        _close(window)


def test_autosave_for_recovery_is_a_preference_not_a_line_of_file(app, built_in):
    """0.1.0a30: Autosave for recovery moved from File to Edit → Preferences…; unticking it keeps 0 minutes, which the
    app's autosave reads each time, and Find anything finds Preferences by "autosave"."""
    from pymetrix.ui.qt import main_window, search_terms_of

    window = main_window(Session())
    try:
        assert "Autosave for recovery" not in [a.text().replace("&", "") for a in window.command_menus["File"].actions()]
        preferences_action = next(a for a in window.edit_menu.actions() if a.text().replace("&", "") == "Preferences…")
        assert "autosave" in search_terms_of(preferences_action)
        dialog = window.open_preferences()
        assert dialog.autosave.text() == "Autosave for recovery" and dialog.autosave.isChecked()
        dialog.autosave.setChecked(False)
        dialog.findChild(QtWidgets.QDialogButtonBox).button(QtWidgets.QDialogButtonBox.StandardButton.Ok).click()
        assert not preferences.autosave_on()
        window.state["session"].dirty = True
        assert not window.autosave_now(force=False)  # off: no copy
    finally:
        preferences.save_autosave(True)
        _close(window)
    assert preferences.autosave_on()
