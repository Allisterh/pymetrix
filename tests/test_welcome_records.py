"""The Start window's welcome tour, its records (pymetrix.welcome, no Qt): seven tasks, each routing to a demo,
a how-to page or a dialog the app has, with a packaged preview and its alternative text; what each demo needs
(pymetrix.demos.needs, missing); and the help contents' Start here page. The tour itself: test_welcome_tour.py."""

import ast
import inspect

from pymetrix import help as pm_help
from pymetrix.demos import demos, missing, needs
from pymetrix.welcome import DEMOS, PREVIEW_SIZE, SLIDES, asset_path, slide

# -- the records (no Qt) ---------------------------------------------------------------------------------------------


def test_seven_tasks_each_with_a_title_copy_and_a_route():
    assert [s.id for s in SLIDES] == ["forecast", "data", "estimation", "nowcasting", "models", "reproducibility", DEMOS]
    for s in SLIDES:
        assert s.title.endswith(".") and s.copy and s.label and s.question.endswith("?")
        assert s.primary is not None or s.id == DEMOS  # the Demos task's actions are its list
        assert s.secondary is not None


def test_every_topic_resolves_in_the_help_and_every_demo_and_dialog_exists():
    from pymetrix import commands

    for s in SLIDES:
        assert pm_help.topic(s.topic).title, s.id
        for action in (s.primary, s.secondary):
            if action is None:
                continue
            if action.kind == "topic":
                assert pm_help.topic(action.target).title, (s.id, action.target)
            elif action.kind == "demo":
                assert action.target in demos(), (s.id, action.target)
            else:
                assert action.kind == "dialog" and hasattr(commands, action.target), (s.id, action.target)
    assert slide("forecast").primary.target == "forecast_round" and slide("estimation").primary.target == "consumption"
    assert slide("models").primary.target == "policy_and_nonlinear"


def test_each_preview_is_packaged_loads_is_small_and_has_alt_text():
    from PIL import Image

    assert slide(DEMOS).asset == "" and slide(DEMOS).alt == ""  # its list of demos is its card: no preview
    for s in SLIDES:
        if s.id == DEMOS:
            continue
        path = asset_path(s)
        assert path.is_file() and path.parent.name == "welcome_previews" and path.parent.parent.name == "ui", path
        with Image.open(path) as image:
            image.load()
            assert image.size == PREVIEW_SIZE, s.id
        assert path.stat().st_size < 60 * 1024, (s.id, path.stat().st_size)
        assert len(s.alt) > 40 and s.alt.startswith("Preview"), s.id
    assert len({s.asset for s in SLIDES}) == len(SLIDES)
    assert sorted(p.name for p in asset_path(slide("forecast")).parent.glob("*.png")) == sorted(
        s.asset for s in SLIDES if s.asset)  # no preview left over


def test_the_previews_ship_in_the_wheel():
    """The wheel holds the package folder whole (pyproject's packages), and nothing ignores the PNGs."""
    import tomllib
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    targets = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["hatch"]["build"]["targets"]
    assert "src/pymetrix" in targets["wheel"]["packages"] and "src/pymetrix" in targets["sdist"]["only-include"]
    assert not any("png" in line for line in (root / ".gitignore").read_text(encoding="utf-8").splitlines())


def test_the_forecast_preview_says_the_demos_own_judgement():
    """Text in a preview is the demo's: the forecast round's reason for its judgement (pymetrix.demos)."""
    source = inspect.getsource(__import__("pymetrix.demos", fromlist=["demo"]).demo)
    source = inspect.getsource(__import__("pymetrix.demos", fromlist=["demo"]))
    assert "a harsh winter in January-February 2027" in source and '_R_JUDGEMENT = "2027Q1=-1.0, 2027Q2=0.5"' in source
    assert "illustrative harsh winter in 2027Q1-Q2" in slide("forecast").alt


def test_a_demos_needs_are_the_dialogs_its_steps_run():
    import importlib

    module = importlib.import_module("pymetrix.demos")  # the module (pymetrix.demos is also the function)
    tree = ast.parse(inspect.getsource(module))
    imported = {}
    for fn in (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("demo", "_capital_inflows", "_gdp_nowcast", "_qpm", "_consumption", "_forecast_round", "_zlb", "_nk_estimation")):
        imported[fn.name] = {a.name for n in ast.walk(fn) if isinstance(n, ast.ImportFrom) for a in n.names}
    assert set(needs("nk_estimation")) == imported["_nk_estimation"] and missing("nk_estimation") == {}
    assert set(needs("policy_and_nonlinear")) == imported["_zlb"]
    assert set(needs("forecast_round")) == imported["_forecast_round"]
    assert set(needs("consumption")) == imported["_consumption"]
    assert set(needs("capital_inflows")) == imported["_capital_inflows"] and missing("capital_inflows") == {}
    assert set(needs("gdp_nowcast")) == imported["_gdp_nowcast"] and missing("gdp_nowcast") == {}
    assert set(needs("qpm")) == imported["_qpm"] and missing("qpm") == {}
    assert missing("forecast_round") == {} and missing("consumption") == {}
    assert needs("no_such_demo") == () and missing("no_such_demo") == {}


def test_each_demo_has_a_title_for_people_and_an_unknown_one_its_id():
    from pymetrix.demos import title

    assert [title(n) for n in demos()] == ["Forecast round", "Comparing forecasts", "Consumption function",
                                            "New Keynesian estimation", "Monetary policy at the zero lower bound",
                                            "Capital inflows to emerging markets", "Debt sustainability",
                                            "Treasury yield curve", "Real-time GDP nowcast",
                                            "Quarterly projection model for Canada"]
    assert title("a_plugins_demo") == "a_plugins_demo"


def test_a_demo_whose_dialogs_cannot_be_had_is_missing_them(monkeypatch):
    from pymetrix import commands
    from pymetrix.welcome import demo_note

    real = commands.__getattr__

    def without_macro(name):
        if name in ("LoadTemplate", "OccasionallyBinding"):
            raise AttributeError(f"pymetrix.commands.{name} is in the pymetrix-macro plugin: pip install it")
        return real(name)

    monkeypatch.delattr(commands, "LoadTemplate", raising=False)
    monkeypatch.delattr(commands, "OccasionallyBinding", raising=False)
    monkeypatch.setattr(commands, "__getattr__", without_macro)
    gone = missing("policy_and_nonlinear")
    # those two at least (without pymetrix-macro installed, as in the no-extras job, all of its dialogs)
    assert {"LoadTemplate", "OccasionallyBinding"} <= set(gone) and "pymetrix-macro" in gone["LoadTemplate"]
    assert demo_note(gone) == "Requires the macro plugin."
    assert demo_note({}) == ""
    import pytest

    from pymetrix import demo

    with pytest.raises(AttributeError, match="policy_and_nonlinear demo cannot be opened: .*pymetrix-macro plugin"):
        demo("policy_and_nonlinear")  # said before a step runs, not "cannot import name 'LoadTemplate'" from one


def test_a_demo_without_the_fiscal_plugin_says_how_to_install_it(monkeypatch):
    """The debt sustainability demo's dialogs are pymetrix-fiscal's, found by importing the plugin as the demo does:
    without it, each is missing with the install line, the Start window says which plugin, and demo() says so too."""
    import builtins

    import pytest

    from pymetrix import demo
    from pymetrix.welcome import demo_note

    pytest.importorskip("pymetrix_fiscal")
    assert missing("debt_sustainability") == {}  # installed here
    real = builtins.__import__

    def without_fiscal(name, *args, **kwargs):
        if name.startswith("pymetrix_fiscal"):
            raise ModuleNotFoundError(f"No module named {name!r}", name="pymetrix_fiscal")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_fiscal)
    monkeypatch.setattr("importlib.import_module", lambda name, package=None: without_fiscal(name))
    gone = missing("debt_sustainability")
    assert set(gone) == {"DebtProfileDialog", "DebtHistory", "DebtSustainability", "DebtStressTests", "CyclicallyAdjustedBalance"}
    assert "the pymetrix-fiscal plugin, which is not installed" in gone["DebtHistory"] and 'pymetrix[fiscal]' in gone["DebtHistory"]
    assert demo_note(gone) == "Requires the fiscal plugin."
    with pytest.raises(AttributeError, match="pymetrix-fiscal plugin"):
        demo("debt_sustainability")


def test_the_start_here_help_page_lists_the_tasks_first_in_the_contents():
    text = pm_help.topic("start-here").text
    for s in SLIDES:
        assert f"**{s.label}**" in text
        for action in (s.primary, s.secondary):
            if action is not None and action.kind == "topic":
                assert f"pymetrix:topic/{action.target}" in text
    home = pm_help.home_markdown()
    assert home.index("pymetrix:topic/start-here") < home.index("pymetrix:topic/how-do-i")
