"""The Start window's welcome tour: one record per task (Help → Start here reopens it).

Each slide says what a task is, shows a small packaged preview of its result (a PNG in this folder, illustrative and
labelled "Preview"; in ``pymetrix/ui/welcome_previews``), and routes to what the app already has: a demo project (``pymetrix.demos``), a how-to page
(``pymetrix.howto``, read in the help window) or a dialog. The steps themselves stay in the how-to pages; the tour
holds no instructions of its own. The Demos slide lists every demo, each with an Open button.

No Qt here, nor anything of ``pymetrix.ui`` (the help, part of the engine, reads it): the help contents' "Start here"
page (``start_here_markdown``) and the tests read these records. The Qt side is ``pymetrix.ui.welcome_qt``. The previews are made by ``scripts/make_welcome_previews.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

__all__ = ["ASSETS", "DEMOS", "SLIDES", "START_HERE", "Action", "Slide", "asset_path", "demo_note", "slide",
           "start_here_markdown"]

ASSETS = Path(__file__).resolve().parent / "ui" / "welcome_previews"  # the previews, packaged with the wheel
START_HERE = "start-here"  # the help topic that lists the tasks and their pages
DEMOS = "demos"  # the slide that lists every demo project
PREVIEW_SIZE = (900, 420)  # pixels: each preview, drawn at twice the size it is usually shown

ActionKind = Literal["demo", "topic", "dialog"]


@dataclass(frozen=True)
class Action:
    """What a slide's button does: open a demo (``target`` a name in ``pymetrix.demos.demos()``), a help topic
    (``target`` a topic id: the help window opens beside the Start window) or a dialog (``target`` a command name
    in ``pymetrix.commands``)."""

    kind: ActionKind
    target: str
    label: str
    tip: str = ""


@dataclass(frozen=True)
class Slide:
    """One task: its chooser label, title and one line of copy, its preview (``asset`` in this folder, with
    ``alt`` text for screen readers; none for the Demos task, whose list takes the card), its primary and secondary actions, the help topic it is about, and the question
    offered to the Assistant panel (where that plugin is installed). ``fallback``: shown instead of ``primary``'s demo
    when that demo cannot be opened here, with ``note`` saying why."""

    id: str
    label: str
    title: str
    copy: str
    asset: str
    alt: str
    primary: Action | None
    secondary: Action | None
    topic: str
    question: str
    note: str = ""


_LOAD_EXAMPLE = Action("dialog", "LoadExample", "Load example data…", "a dataset that ships with pymetrix")

SLIDES: tuple[Slide, ...] = (
    Slide("forecast", "Forecast", "Run a forecast round.",
          "Open a quarterly VAR forecast, see the uncertainty bands, and inspect a judgemental adjustment with its "
          "reason.", "forecast.png",
          "Preview of the forecast demo: US GDP growth observed to 2026Q3, then the forecast with uncertainty bands to "
          "2028Q3, and the judgement for an illustrative harsh winter in 2027Q1-Q2.",
          Action("demo", "forecast_round", "Open forecast demo",
                 "a finished quarterly VAR forecast round with judgement: its fan chart opens, and History shows each step"),
          Action("topic", "howto-run-a-forecast-round", "Read the forecast walkthrough",
                 "the forecast round's how-to: each step in the app and in Python"),
          "howto-run-a-forecast-round",
          "Where do I find the judgemental adjustment and its reason in the forecast demo?"),
    Slide("data", "Data", "Start with the data.",
          "Load a quarterly example, inspect the dates in the spreadsheet, and see how to bring in your own series.",
          "data.png",
          "Preview of the sample_macro example data: the last six quarters, 2023Q3 to 2024Q4, of output, "
          "consumption and investment.",
          _LOAD_EXAMPLE,
          Action("topic", "howto-load-data-with-browse-series", "Read the data guide",
                 "loading data, from a file or a data service (a service needs an internet connection)"),
          "howto-load-data-with-browse-series",
          "How do I check that the dates and frequency in my quarterly dataset are right?"),
    Slide("estimation", "Estimation", "Fit and check an equation.",
          "Open a consumption equation, inspect the residuals, and compare the static and dynamic specifications.",
          "estimation.png",
          "Preview of the consumption demo: the residuals of the static US consumption function, 1960 to 2019, "
          "long swings with a Durbin-Watson statistic of 0.24, with its Diagnostics view named.",
          Action("demo", "consumption", "Open estimation demo",
                 "US consumption and income: how much of an extra dollar households spend, from a static fit, its "
                 "diagnostics and a dynamic one"),
          Action("topic", "howto-estimate-and-test-an-equation", "Read the estimation walkthrough",
                 "estimating an equation and testing its residuals, in the app and in Python"),
          "howto-estimate-and-test-an-equation",
          "Which residual checks should I look at after fitting the consumption equation?"),
    Slide("nowcasting", "Nowcasting", "Nowcast GDP.",
          "Use monthly indicators to estimate the current quarter and see which releases moved the nowcast.",
          "nowcasting.png",
          "Preview of a GDP nowcast's news: how each monthly release (retail sales, industrial production, "
          "employment, the PMI) moved the estimate between two dates.",
          Action("topic", "howto-nowcast-gdp", "Read the nowcast walkthrough",
                 "a GDP nowcast from monthly indicators, with the example datasets it uses"),
          _LOAD_EXAMPLE,
          "howto-nowcast-gdp",
          "How does the GDP nowcast walkthrough show which releases moved the estimate?"),
    Slide("models", "Models", "Explore a policy model.",
          "See how long a demand shock the size of 2008-09 keeps a New Keynesian model at the zero lower bound, then use "
          "the modelling guide to bring in a model of your own.",
          "models.png",
          "Preview of the zero-lower-bound demo's steps: the federal funds rate and PCE inflation of 2006-2016, a "
          "calibrated New Keynesian model at the floor, the cost of the bound, optimal policy, the best simple rule and "
          "the time at the floor as the shock's persistence varies.",
          Action("demo", "policy_and_nonlinear", "Open policy demo",
                 "the zero lower bound beside the US data, optimal policy under commitment and discretion, and a sweep "
                 "of the shock's persistence"),
          Action("topic", "howto-bring-in-an-iris-or-dynare-model", "Read the model guide",
                 "bringing an IRIS or Dynare model across, then checking and solving it"),
          "howto-bring-in-an-iris-or-dynare-model",
          "What should I check after bringing in an IRIS or Dynare model?",
          note="Policy demo requires the macro plugin."),
    Slide("reproducibility", "Reproducibility", "Share work someone can rerun.",
          "Save a workfile and use History or exported Python to show how the results were made. Turn selected "
          "results into a report.",
          "reproducibility.png",
          "Preview of a project's History: the consumption demo's steps as Python, which File → Export → Script "
          "saves and a report can draw on.",
          Action("topic", "howto-save-and-share-a-project", "Read the save and share guide",
                 "saving, reopening and sharing a project, and replaying its script"),
          Action("topic", "howto-make-a-report", "Read the reporting guide", "turning results into a report"),
          "howto-save-and-share-a-project",
          "How do I share a workfile and the Python steps needed to rerun it?"),
    Slide(DEMOS, "Demos", "Try a finished project.",
          "Each demo is a project built step by step from the app's own dialogs: its results open in windows, and "
          "History and Script show every step.",
          "", "",  # no preview: the list of demos is the card
          None,
          Action("topic", "how-do-i", "Read the How do I… pages", "pages that take one task from start to finish"),
          "how-do-i",
          "Which demo project should I open first, and what does each one show?"),
)


def slide(id: str) -> Slide:
    """The slide with this id."""
    for s in SLIDES:
        if s.id == id:
            return s
    from .errors import NotFoundError

    raise NotFoundError(f"no slide {id!r}; slides: {', '.join(s.id for s in SLIDES)}")


def demo_note(missing: dict[str, str]) -> str:
    """Why a demo cannot be opened here, in a few words (``missing``: ``pymetrix.demos.missing``): "Requires the macro
    plugin." for pymetrix-macro's dialogs, "Requires the fiscal plugin." for pymetrix-fiscal's; empty where nothing is
    missing."""
    if not missing:
        return ""
    from ._macro import DIALOG_NAMES, PLUGIN
    from .demos import _PLUGIN_DIALOGS

    if all(name in DIALOG_NAMES or PLUGIN in why for name, why in missing.items()):
        return "Requires the macro plugin."
    plugins = {_PLUGIN_DIALOGS.get(name) for name in missing}
    if len(plugins) == 1 and None not in plugins:
        return f"Requires the {plugins.pop()} plugin."
    return "Needs " + ", ".join(sorted(missing)) + ", not available here."


def asset_path(s: Slide) -> Path:
    """The slide's preview image."""
    return ASSETS / s.asset


def start_here_markdown() -> str:
    """The help contents' "Start here" page: each task and the page that takes it from start to finish."""
    from .help import link

    lines = [("**Help → Start here** opens the Start window again at any time, without changing the open project. Its "
              "tour shows a task at a time: what it is, a preview of the result, and the page that takes it step by step."),
             ""]
    for s in SLIDES:
        pages = [a for a in (s.primary, s.secondary) if a is not None and a.kind == "topic"]
        where = ", ".join(f"[{a.label.removeprefix('Read the ')}]({link('topic', a.target)})" for a in pages)
        demo = [a.target for a in (s.primary, s.secondary) if a is not None and a.kind == "demo"]
        line = f"- **{s.label}**: {s.title} {s.copy} Read: {where}."
        lines.append(line + (f" Demo project: `{demo[0]}`." if demo else "") + (f" {s.note}" if s.note else ""))
    lines += ["", "Every demo project is also under **File → Examples → Open demo project…**."]
    return "\n".join(lines)
