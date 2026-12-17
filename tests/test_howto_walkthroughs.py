"""The task pages as walkthroughs (pymetrix.howto.steps): each page is one, or is a listed skip with its reason; each
walkthrough's steps are the page's steps in the app (the table tests/test_how_do_i.py runs), in the page's order,
each dialog built from its settings and checked by a check in the Guide's grammar, with the page's own words; the
help offers Walk me through this under "In the app" (or says how to get the Guide), and in the app the link opens
the Guide panel on that page. The Guide's own run of the walkthroughs is in packages/pymetrix-guide/tests."""

import os
import re

import pytest

from pymetrix import help as hp
from pymetrix import howto
from pymetrix.howto import steps
from pymetrix.plugins import load

load("commands")  # the plugins' dialogs, as the app loads them: pymetrix-macro's DSGE ones among them

CHECK = re.compile(r"^(object \w+ exists|object \w+ is \w+|series \w+ in \w+|step \w+ ran( on \w+)?)"
                   r"( and (object \w+ exists|series \w+ in \w+|step \w+ ran( on \w+)?))*$")
SKIPS = {"assess-debt-sustainability", "load-data-with-browse-series", "run-a-script-in-the-app", "translate-an-eviews-program",
         "measure-central-bank-communication"}


def test_every_page_is_a_walkthrough_or_a_skip_with_its_reason(tmp_path):
    pages = howto.pages()
    assert {p.path.stem for p in pages if not howto.has_walkthrough(p)} == SKIPS == set(steps.SKIPPED)
    assert set(howto.skipped()) == {f"howto-{s}" for s in SKIPS} and all(howto.skipped().values())
    assert [p.id for p in howto.walkthrough_pages()] == [p.id for p in pages if p.path.stem not in SKIPS]
    for page in howto.walkthrough_pages():
        w = howto.walkthrough(page, tmp_path)
        assert w.title == page.title and [t for t, _ in w.intro] == ["What you will do", "Before you start"]
        assert w.intro[0][1] and "Open…" in w.intro[1][1] and "## Check the result" in w.closing
        assert [s.item for s in w.steps] == sorted(s.item for s in w.steps)  # the page's order
        assert {s.item for s in w.steps} == set(range(1, len(steps.app_items(page)) + 1))  # every step of the page
        for s in w.steps:
            assert s.title and s.text, (page.id, s)
            assert "](" not in s.text + s.why + s.look, (page.id, s.title)  # links as their text
            if s.command:
                assert CHECK.match(s.check), (page.id, s.title, s.check)
                cls = steps.command_class(s.command)
                cls(**s.settings)  # the dialog's command, from its settings
            assert not s.check or s.command or s.title == "Export the report outline", (page.id, s.title)
        used = [v for s in w.steps for v in s.settings.values()]
        for name, content in steps.files(page).items():  # the page's files: read from the folder given, or pasted
            assert (tmp_path / name).as_posix() in used or content in used or name.endswith(".prg"), (page.id, name)
    with pytest.raises(steps.StepError, match="network"):
        howto.walkthrough("load-data-with-browse-series")


def test_each_command_is_placed_at_the_step_of_the_page_that_names_it():
    assert steps.placement("estimate-and-test-an-equation") == [0, 1, 3, 4, 5]
    assert steps.placement("cointegration-in-a-short-sample") == [0, 1, 2, 2, 3, 4, 5]
    assert steps.placement("run-a-forecast-round") == [0, 0, 0, 1, 1, 2, 3, 3, 4, 4, 5, 5, 6, 7]
    for stem in steps.STEPS:
        where = steps.placement(stem)
        assert where == sorted(where) and len(where) == len(steps.STEPS[stem]), stem


def test_a_step_takes_its_text_why_and_what_to_look_for_from_the_page(tmp_path):
    w = howto.walkthrough("estimate-and-test-an-equation", tmp_path)
    titles = [s.title for s in w.steps]
    assert titles == ["Load example data: data", "Equation: fit", "In the result's window, choose Diagnostics in the list…",
                      "Run test: bg", "Equation: ecm", "Equation: ecm_white"]
    bg = w.steps[3]
    assert bg.command == "RunTest" and bg.settings["options"] == "lags=4" and bg.check == "object bg exists"
    ecm = w.steps[4]
    assert ecm.text.startswith("Change the equation: Estimate → Equation… again")
    assert ecm.why.startswith("Breusch-Godfrey rejects (p-value 0.0001)")
    assert ecm.look.startswith("The lagged levels make it an error-correction equation.")
    w = howto.walkthrough("seasonally-adjust-a-series", tmp_path)
    assert w.steps[0].settings["path"] == (tmp_path / "sales.csv").as_posix() and "`sales.csv`" in w.intro[1][1]
    adjust = w.steps[1]
    assert "Seasonal: 7" in adjust.text and adjust.check == "step SeasonalAdjust ran on data"
    w = howto.walkthrough("save-and-share-a-project", tmp_path)
    typed = w.steps[2]
    assert (typed.command, typed.settings, typed.check) == (
        "RunCode", {"code": "speed = -float(ecm.params['log(c[-1])'])", "source": "immediate"}, "object speed exists")


def test_the_help_offers_walk_me_through_this():
    page = "pymetrix:topic/howto-estimate-a-var"
    text = hp.page_for_link(page)
    head = text.split("## In the app\n", 1)[1].lstrip().splitlines()[0]
    assert head.startswith("**") and "Walk me through this" in head and "View → Guide → How do I → Estimate a VAR, then" in head
    if howto.guide_installed():
        assert "(pymetrix:walkthrough/howto-estimate-a-var)" in head
    else:
        assert "pymetrix-guide" in head and "pip install -e packages/pymetrix-guide" in head and "experimental" in head
    assert "Walk me through" not in hp.page_for_link("pymetrix:topic/howto-load-data-with-browse-series")
    assert "Walk me through this" in hp.topic(howto.INDEX).text
    shown = hp.page_for_link("pymetrix:walkthrough/howto-estimate-a-var")
    assert shown.startswith("# Walk me through: Estimate a VAR, then") and "(pymetrix:topic/howto-estimate-a-var)" in shown
    assert "not a walkthrough: its steps read from the data services" in hp.page_for_link(
        "pymetrix:walkthrough/howto-load-data-with-browse-series")


def test_the_help_says_how_to_get_the_guide_without_it(monkeypatch):
    monkeypatch.setattr(howto, "guide_installed", lambda: False)
    text = hp.page_for_link("pymetrix:topic/howto-run-a-forecast-round")
    assert "pymetrix:walkthrough" not in text and 'pip install --pre \"pymetrix[guide]\"' in text
    assert "pip install -e packages/pymetrix-guide" in hp.page_for_link("pymetrix:walkthrough/howto-run-a-forecast-round")


@pytest.fixture(scope="module")
def window():
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from pymetrix.commands import Session
    from pymetrix.ui.qt import main_window

    w = main_window(Session())
    yield w
    w.state["session"].dirty = False
    w.close()


def test_walk_me_through_this_in_the_app_opens_the_guide(window):
    from PySide6.QtWidgets import QWidget

    actions = {a.text().replace("&", ""): a for a in window.help_menu.actions()}
    actions["How do I…"].trigger()
    help_window = next(w for w in window.findChildren(QWidget) if w.windowTitle() == "PyMetrix help" and hasattr(w, "view"))
    help_window.view.go("pymetrix:topic/howto-estimate-a-var")
    assert "Walk me through this" in help_window.view.text.toPlainText()
    help_window.view.go("pymetrix:walkthrough/howto-estimate-a-var")
    guide = getattr(window, "plugin_docks", {}).get("Guide")
    if howto.guide_installed() and guide is not None:
        assert guide.isVisibleTo(window) and guide.widget().study.meta["howto"] == "howto-estimate-a-var"
        assert help_window.view.current() == "pymetrix:topic/howto-estimate-a-var"  # the help stays on the page
        assert not window.walk_through("howto-load-data-with-browse-series")  # not a walkthrough: the help says why
        help_window.view.go("pymetrix:walkthrough/howto-load-data-with-browse-series")
    else:
        assert not window.walk_through("howto-estimate-a-var")
    assert help_window.view.text.toPlainText().startswith("Walk me through:")
    help_window.close()


def test_the_docs_site_tells_the_reader_to_follow_a_walkthrough_in_the_app():
    """scripts/build_docs_site.py puts a tip under "In the app" on each page that is a walkthrough, and only there."""
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("build_docs_site", root / "scripts" / "build_docs_site.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assembler = module.Assembler.__new__(module.Assembler)
    for page in howto.pages():
        repo = f"src/pymetrix/howto/{page.path.name}"  # where the page lives in the repository, wherever pymetrix is imported from
        text = assembler.walkthrough_tip(repo, page.path.read_text(encoding="utf-8"))
        tip = f"!!! tip \"Follow this step by step in the app\"\n    **View → Guide → How do I → {page.title}**."
        if howto.has_walkthrough(page):
            assert text.count("!!! tip") == 1 and f"## In the app\n\n{tip}" in text, page.id
            assert '"pymetrix[guide]"' in text
        else:
            assert "!!! tip" not in text, page.id
