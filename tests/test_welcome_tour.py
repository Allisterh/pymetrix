"""The Start window's welcome tour (pymetrix.ui.welcome_qt; its records are tested in test_welcome_records.py): every
task reached with the keyboard; each action routed to its demo, how-to page or dialog; the Demos task listing every
demo, disabled where its plugin is missing; actions that are cancelled or fail leave the Start window open; Help →
Start here opens it again over an open project without changing it; a narrow window and a large font stack the card
with no sideways scroll; Reduce motion changes the preview at once; closing the window leaves nothing running; and
the Assistant link, with the plugin's draft method or without it. Off-screen Qt."""

import os

import pytest

from pymetrix import help as pm_help
from pymetrix.demos import demos
from pymetrix.welcome import DEMOS, SLIDES, slide

# -- the tour (Qt) ---------------------------------------------------------------------------------------------------

QtWidgets = pytest.importorskip("PySide6.QtWidgets")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _settle(app, n=10):
    for _ in range(n):
        app.processEvents()


@pytest.fixture
def motion():
    """Reduce motion set for the test, put back afterwards."""
    from pymetrix.ui import preferences

    before = preferences.reduce_motion()
    yield preferences.save_reduce_motion
    preferences.save_reduce_motion(before)


@pytest.fixture
def tour(app, motion):
    """A tour with routes that record what they were asked: ``tour.calls``; ``tour.gone``, demos made unavailable."""
    from pymetrix.ui.welcome_qt import WelcomeTour

    motion(True)
    calls, gone = [], {}

    def make(assistant=None, ask=None):
        routes = {"demo": lambda n: calls.append(("demo", n)), "topic": lambda t: calls.append(("topic", t)),
                  "dialog": lambda d: calls.append(("dialog", d)) or False,
                  "missing": lambda n: dict(gone.get(n, {})), "reduce_motion": lambda: True}
        if assistant is not None:
            routes["assistant"], routes["ask"] = assistant, ask
        widget = WelcomeTour(routes)
        widget.resize(900, 700)
        widget.show()
        _settle(app)
        widget.calls, widget.gone = calls, gone
        return widget

    made = []

    def keep(*a, **k):
        made.append(make(*a, **k))
        return made[-1]

    keep.gone = gone
    yield keep
    for w in made:
        w.close()


def test_every_task_is_reached_with_the_keyboard(app, tour):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    t = tour()
    tab = Qt.FocusPolicy.TabFocus.value
    # one tab stop for the chooser (the chosen task, as for a group of radio buttons); the arrows move within it
    assert [bool(b.focusPolicy().value & tab) for b in t.tasks] == [k == 0 for k in range(len(SLIDES))]
    t.tasks[0].setFocus()
    seen = [t.current().id]
    for _ in range(len(SLIDES) + 2):  # Right to the end, and no further
        QTest.keyClick(t.window().focusWidget(), Qt.Key.Key_Right)
        seen.append(t.current().id)
    assert seen[:len(SLIDES)] == [s.id for s in SLIDES] and seen[-1] == DEMOS
    assert t.window().focusWidget() is t.tasks[-1] and t.tasks[-1].isChecked()
    QTest.keyClick(t.tasks[-1], Qt.Key.Key_Up)
    assert t.current().id == "reproducibility"
    QTest.keyClick(t.window().focusWidget(), Qt.Key.Key_Home)
    assert t.current().id == "forecast" and t.window().focusWidget() is t.tasks[0]
    QTest.keyClick(t.tasks[0], Qt.Key.Key_End)
    assert t.current().id == DEMOS
    assert [bool(b.focusPolicy().value & tab) for b in t.tasks] == [k == len(SLIDES) - 1 for k in range(len(SLIDES))]
    assert t.next.isEnabled() is False and t.previous.isEnabled()
    t.previous.click()
    assert t.current().id == "reproducibility" and t.position.text() == f"{len(SLIDES) - 1} of {len(SLIDES)}"
    for w in (t.primary, t.secondary, t.previous, t.next):  # the actions and the navigation are tab stops
        assert w.focusPolicy().value & tab
    assert t.image.accessibleDescription() == slide("reproducibility").alt and t.title.text() == slide("reproducibility").title


def test_each_action_routes_to_its_demo_topic_or_dialog(tour):
    t = tour()
    for s in SLIDES:
        t.show_slide(s.id)
        for button, action in ((t.primary, s.primary), (t.secondary, s.secondary)):
            if action is None:
                continue
            t.calls.clear()
            assert button.isVisible() and button.text() == action.label
            button.click()
            assert t.calls == [(action.kind, action.target)], (s.id, button.text())
    t.show_slide("forecast")
    assert t.primary.font().bold() and t.primary.isDefault() and not t.secondary.font().bold()


def test_the_demos_task_lists_every_demo_and_disables_those_it_cannot_open(app, tour):
    tour.gone["policy_and_nonlinear"] = {"LoadTemplate": "pymetrix.commands.LoadTemplate is in the pymetrix-macro plugin"}
    tour.gone["nk_estimation"] = {"LoadTemplate": "pymetrix.commands.LoadTemplate is in the pymetrix-macro plugin"}
    t = tour()
    t.show_slide(DEMOS)
    _settle(app)
    assert t.demo_list.isVisible() and list(t.demo_rows) == list(demos())
    assert not t.preview.isVisible()  # no preview: the list takes the card's width
    assert t.demo_list.width() > t.card.width() * 0.8 and t.demo_list.columns == 2
    from pymetrix.demos import title

    for name, card in t.demo_rows.items():
        unavailable = name in tour.gone
        assert card.button.isEnabled() is not unavailable, name
        assert (card.note == "Requires the macro plugin.") is unavailable
        assert card.heading.text() == f"<b>{title(name)}</b>" and name in card.toolTip()
        assert card.description.text() == demos()[name]
    first, second = t.demo_rows["forecast_round"], t.demo_rows["forecast_comparison"]  # the first two
    assert first.y() == second.y() and first.x() < second.x()  # two columns
    t.resize(360, 900)
    _settle(app, 20)
    assert t.demo_list.columns == 1 and first.x() == second.x() and first.y() < second.y()
    t.calls.clear()
    t.demo_rows["consumption"].button.click()
    assert t.calls == [("demo", "consumption")]
    t.show_slide("models")  # the policy demo missing: the model guide is the primary action, and one line says why
    assert t.primary.text() == "Read the model guide" and not t.secondary.isVisible()
    assert t.note.isVisible() and t.note.text() == "Policy demo requires the macro plugin."
    t.show_slide("forecast")
    assert not t.demo_list.isVisible() and not t.note.isVisible()


def test_a_failed_action_is_said_on_the_card(app, tour):
    t = tour()

    def broken(name):
        raise RuntimeError("the demo could not be built")

    t.routes["demo"] = broken
    t.primary.click()
    assert t.problem.isVisible() and "the demo could not be built" in t.problem.text()
    t.show_slide("data")
    assert not t.problem.isVisible()


def test_reduce_motion_changes_the_preview_at_once_and_the_fade_otherwise(app, tour):
    from PySide6.QtCore import QAbstractAnimation

    from pymetrix.ui.welcome_qt import FADE_MS

    t = tour()
    t.show_slide("data")
    assert t.fade.state() == QAbstractAnimation.State.Stopped and t.fade_effect.opacity() == 1.0
    t.routes["reduce_motion"] = lambda: False
    t.show_slide("estimation")
    assert t.fade.state() == QAbstractAnimation.State.Running and t.fade.duration() == FADE_MS
    t.show_slide("estimation")  # the same task again: nothing to fade
    t.stop()
    assert t.fade.state() == QAbstractAnimation.State.Stopped and t.fade_effect.opacity() == 1.0


def test_the_assistant_link_shows_only_where_the_assistant_can_be_asked(app, tour):
    asked = []
    t = tour(assistant=lambda: True, ask=asked.append)
    t.show_slide("estimation")
    assert t.ask.isVisible() and "Ask Assistant about this task" in t.ask.text()
    t.ask.linkActivated.emit("ask")
    assert [s.id for s in asked] == ["estimation"]
    off = tour(assistant=lambda: False, ask=asked.append)
    assert not off.ask.isVisible()
    plain = tour()
    assert not plain.ask.isVisible()


# -- in the app -----------------------------------------------------------------------------------------------------


@pytest.fixture
def window(app, first_run, motion):
    pytest.importorskip("qtconsole")
    from pymetrix.commands import Session
    from pymetrix.ui.qt import main_window

    motion(True)
    w = main_window(Session())
    w.resize(1366, 768)
    w.show()
    _settle(app)
    yield w
    w.state["session"].dirty = False
    w.close()


def test_a_cancelled_demo_leaves_the_start_window_open(app, window, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    sub = window.start_page
    s = window.state["session"]
    s.dirty = True  # unsaved work: opening a demo asks first
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Cancel)
    sub.welcome.primary.click()  # Open forecast demo, then Cancel
    _settle(app)
    assert window.start_page is sub and sub.isVisible() and window.state["session"] is s
    assert not sub.welcome.problem.isVisible()


def test_a_failed_demo_leaves_the_start_window_open_and_says_why(app, window, monkeypatch):
    import importlib

    def fails(name="forecast_round"):
        raise RuntimeError("no room to build it")

    monkeypatch.setattr(importlib.import_module("pymetrix.demos"), "demo", fails)
    sub = window.start_page
    s = window.state["session"]
    sub.welcome.primary.click()
    _settle(app)
    assert window.start_page is sub and sub.isVisible() and window.state["session"] is s
    assert "no room to build it" in sub.welcome.problem.text()


def test_a_demo_opened_from_the_tour_closes_the_start_window_with_its_session(app, window):
    window.start_page.welcome.show_slide(DEMOS)
    window.start_page.welcome.demo_rows["consumption"].button.click()
    _settle(app)
    assert window.start_page is None and window.state["session"].demo == "consumption"


def test_a_cancelled_dialog_leaves_it_open_and_a_step_run_closes_it(app, window):
    from pymetrix.commands import LoadExample
    from pymetrix.ui.qt import start_page

    window.start_page.close()
    ran = []

    def run_dialog(cls):
        ran.append(cls.__name__)
        if len(ran) > 1:  # the second time, OK: the step runs
            window.state["session"].run(LoadExample())

    sub = start_page(window, run_dialog, lambda *a: None, lambda *a: None)
    sub.welcome.show_slide("data")
    sub.welcome.primary.click()  # Load example data…, cancelled
    _settle(app)
    assert ran == ["LoadExample"] and sub.isVisible()
    sub.buttons["Load example data…"].click()  # from More ways to start: this time it runs
    _settle(app)
    assert ran == ["LoadExample", "LoadExample"] and "data" in window.state["session"].objects
    assert not sub.isVisible()


def test_help_start_here_reopens_it_over_a_project_without_changing_it(app, window):
    from pymetrix.commands import LoadExample

    s = window.state["session"]
    s.run(LoadExample())
    window.refresh()
    window.show_object("data")
    window.start_page.close()
    window.start_page = None
    _settle(app)
    before = (dict(s.objects), len(s.history), s.dirty, [w.windowTitle() for w in window.mdi.subWindowList()])
    action = next(a for a in window.help_menu.actions() if a.text().replace("&", "") == "Start here")
    action.trigger()
    _settle(app)
    sub = window.start_page
    from PySide6.QtWidgets import QMdiArea

    on_top = lambda: window.mdi.subWindowList(QMdiArea.WindowOrder.StackingOrder)[-1]  # noqa: E731
    assert sub is not None and sub.isVisible() and on_top() is sub
    assert window.state["session"] is s and (dict(s.objects), len(s.history), s.dirty) == before[:3]
    assert [w.windowTitle() for w in window.mdi.subWindowList()] == [*before[3], "Start"]
    window.show_object("data")  # another window in front
    _settle(app)
    action.trigger()  # again: the same window, brought forward
    _settle(app)
    assert window.start_page is sub and on_top() is sub and [w.windowTitle() for w in window.mdi.subWindowList()].count("Start") == 1


def test_a_narrow_window_and_a_large_font_stack_the_card_with_no_sideways_scroll(app, first_run, motion):
    pytest.importorskip("qtconsole")
    from PySide6.QtCore import QPoint

    from pymetrix.commands import Session
    from pymetrix.ui.qt import main_window

    motion(True)
    before = app.font()
    big = app.font()
    big.setPointSizeF(before.pointSizeF() * 2 if before.pointSizeF() > 0 else 20)
    app.setFont(big)
    w = main_window(Session())
    try:
        w.resize(1024, 768)
        w.show()
        w.mdi.setFixedWidth(420)
        _settle(app, 30)
        sub = w.start_page
        scroll = sub.widget()
        assert not scroll.horizontalScrollBar().isVisible()
        assert scroll.widget().width() == scroll.viewport().width()
        tour = sub.welcome
        assert not tour.card.side_by_side()
        for s in SLIDES:
            tour.show_slide(s.id)
            _settle(app)
            first = tour.primary if tour.primary.isVisible() else tour.secondary
            top = first.mapTo(tour.card, QPoint(0, first.height())).y()
            if s.asset:  # its action before its preview
                assert top <= tour.image.mapTo(tour.card, QPoint(0, 0)).y(), s.id
            else:  # the Demos task: its list, in one column
                assert not tour.preview.isVisible() and tour.demo_list.columns == 1
            assert all(b.geometry().right() <= tour.chooser.width() for b in tour.tasks)
            assert not scroll.horizontalScrollBar().isVisible(), s.id
    finally:
        w.close()
        app.setFont(before)


def test_a_wide_window_puts_the_preview_beside_the_copy(app, window):
    window.resize(1920, 1080)
    _settle(app, 30)
    tour = window.start_page.welcome
    if tour.card.width() < 700:
        pytest.skip("the workspace is too narrow here for the card's two columns")
    assert tour.card.side_by_side()


def test_closing_the_start_window_leaves_no_animation_running(app, window, motion):
    from PySide6.QtCore import QAbstractAnimation
    from shiboken6 import isValid

    motion(False)
    sub = window.start_page
    tour = sub.welcome
    tour.show_slide("data")
    fade = tour.fade
    assert fade.state() == QAbstractAnimation.State.Running
    sub.close()
    assert not isValid(fade) or fade.state() == QAbstractAnimation.State.Stopped
    _settle(app)
    from PySide6.QtCore import QCoreApplication, QEvent

    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert not isValid(fade)


def test_the_assistant_link_opens_ask_with_a_draft_or_on_ask_with_an_earlier_plugin(app, window, monkeypatch):
    """The panel's ``open_ask_draft`` where it has one; an earlier release of the plugin has none, and is opened on
    its Ask tab. A course that turns the assistant off hides the link."""
    from PySide6.QtWidgets import QDockWidget, QTabWidget, QWidget

    from pymetrix.ui import qt

    drafts = []

    class NewPanel(QWidget):
        def open_ask_draft(self, topic, question):
            drafts.append((topic, question))

    old = QWidget()
    old.tabs = QTabWidget(old)
    old.tabs.addTab(QWidget(), "Ask")
    old.tabs.addTab(QWidget(), "Connect")
    old.tabs.setCurrentIndex(1)
    for panel in (NewPanel(), old):
        dock = QDockWidget("Assistant", window)
        dock.setWidget(panel)
        dock.hide()
        monkeypatch.setattr(window, "plugin_docks", {**window.plugin_docks, "Assistant": dock})
        assert qt.ask_assistant(window, "howto-run-a-forecast-round", "Where?") is panel
        assert dock.isVisibleTo(window)
    assert drafts == [("howto-run-a-forecast-round", "Where?")] and old.tabs.currentIndex() == 0
    monkeypatch.setattr(pm_help, "courses", lambda: [type("C", (), {"assistant": "off", "name": "x"})()])
    assert qt.assistant_dock(window) is None and qt.ask_assistant(window, "t", "q") is None
