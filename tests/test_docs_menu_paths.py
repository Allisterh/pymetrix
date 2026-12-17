"""Menu paths written in the docs and the in-app help ("Estimate → VARs and local projections → VAR…") name menus that
exist: each is followed through the main window's menu bar as built, so a moved or renamed entry fails here rather than
in a reader's hands. Paths through a figure's Edit… button or a window's own menu are not the menu bar's and are not
checked; a plugin's menu is checked only when the plugin is installed, and so is a path in a paragraph that names a
plugin of this repository (``pymetrix-guide``, ``pymetrix[guide]``): "View → Guide" is the guide plugin's panel.

The pymetrix-macro plugin's dialogs are lines of the core's own Model menu (Model → Import → IRIS file…), placed by
its layout (``pymetrix.commands.menus.MENU_LAYOUT``). Where the plugin is not installed (the installed-wheel job), its
lines are added to the menus as built, read from its source (each dialog's ``@command(menu=...)``) and placed by the
layout, so a path to one of them is still checked against where the plugin puts it, and every other path against the
menus alone; where it is installed, the menus as built are all there is."""

from __future__ import annotations

import ast
import copy
import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Docs that describe the app as it is now (the changelog, design notes and reviews are history and keep old names).
DOCS = ["README.md", "docs/guide.md", "docs/features.md", "docs/known-gaps.md", "docs/concepts.md", "docs/install.md",
        "docs/modelling-quickstart.md", "docs/how-to-help.md", "docs/tutorials/frbus.md", "docs/teaching-forecasting.md",
        "docs/how-do-i/README.md",
        *sorted(str(p.relative_to(ROOT)) for p in ROOT.glob("src/pymetrix/howto/*.md")),  # the task pages
        *sorted(str(p.relative_to(ROOT)) for p in ROOT.glob("packages/*/docs/*.md"))]

# The plugins kept in this repository (packages/pymetrix-*), by their short name: "guide", "finance", ...
BUNDLED = sorted(p.name.removeprefix("pymetrix-") for p in ROOT.glob("packages/pymetrix-*") if p.is_dir())

_ARROW = re.compile(r"\s*(?:→|->)\s*")
_HEAD = re.compile(r"(?<![\w.…])(\w[\w ]*?)\s*(?:→|->)\s*")


def _norm(label: str) -> str:
    return label.replace("&", "").replace("...", "…").rstrip("…").strip().lower()


def menu_tree(window) -> dict:
    """The menu bar as nested dicts of normalised labels."""

    def walk(menu) -> dict:
        out: dict = {}
        for action in menu.actions():
            if action.menu() is not None:
                out[_norm(action.menu().title())] = walk(action.menu())
            elif not action.isSeparator() and action.text():
                out.setdefault(_norm(action.text()), {})
        return out

    tops: dict = {}
    for top in window.menuBar().actions():
        if top.menu() is not None:
            tops[top.menu().title().replace("&", "")] = walk(top.menu())
    return tops


def _without_plugins(text: str, absent: list[str]) -> str:
    """``text`` less its paragraphs that name one of the ``absent`` plugins (their menu paths are theirs)."""
    if not absent:
        return text
    names = re.compile(r"pymetrix[-_](?:%s)\b|pymetrix\[(?:%s)\]" % ("|".join(absent), "|".join(absent)), re.IGNORECASE)
    return "\n\n".join(par for par in re.split(r"\n[ \t]*\n", text) if not names.search(par))


def bad_paths(text: str, tree: dict, known_tops: set[str], absent: list[str] = ()) -> list[str]:
    """The menu paths of ``text`` that the menus do not have: "Top → A → B", each step matched against the labels
    (longest first, the trailing "…" optional), the path ending where the text stops naming a submenu's entry.
    Paragraphs naming a plugin of ``absent`` (not installed) are left out."""
    text = _without_plugins(text, list(absent))
    flat = re.sub(r"[ \t]*\n[ \t]*(?:#\s?)?(?=\S)", " ", text).replace("**", "").replace("`", "")
    bad = []
    for m in _HEAD.finditer(flat):
        head = m.group(1)
        top = next((t for t in sorted(known_tops, key=len, reverse=True)
                    if head.endswith(t) and (len(head) == len(t) or not head[-len(t) - 1].isalnum())), None)
        if top is None or top not in tree:
            continue  # not a menu (or a plugin's menu, the plugin not installed)
        node, rest, path = tree[top], flat[m.end():], [top]
        while True:
            low = rest.lower().replace("...", "…")
            labels = [k for k in node if k and low.startswith(k)]
            if not labels:
                bad.append(" → ".join(path) + " → " + re.split(r"[,;:.)]|\s(?:→|->)\s", rest)[0][:60].strip())
                break
            label = max(labels, key=len)
            path.append(label)
            rest = re.sub(r"^(?:…|\.\.\.)", "", rest[len(label):])
            arrow = _ARROW.match(rest)
            if not arrow:
                break
            if not node[label]:
                bad.append(" → ".join(path) + " is not a submenu")
                break
            node, rest = node[label], rest[arrow.end():]
    return bad


MACRO_DIALOGS = ROOT / "packages" / "pymetrix-macro" / "src" / "pymetrix_macro" / "commands"


def macro_menus() -> dict[str, str]:
    """The pymetrix-macro plugin's dialogs' menu paths by class name (``{"ImportIris": "Model/Import IRIS file..."}``),
    read from its source, which is not imported."""
    out = {}
    for path in sorted(MACRO_DIALOGS.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.ClassDef):
                continue
            for deco in node.decorator_list:
                if isinstance(deco, ast.Call) and getattr(deco.func, "id", "") == "command":
                    out.update({node.name: kw.value.value for kw in deco.keywords
                                if kw.arg == "menu" and isinstance(kw.value, ast.Constant)})
    return out


def with_dialogs(tree: dict, dialogs: dict[str, str]) -> dict:
    """``tree`` with the lines of ``dialogs`` (class name -> menu path) where the layout puts them: in its submenus,
    under the label it gives or the dialog's own, and the ones it does not list at the end of their menu."""
    from pymetrix.commands.menus import MENU_LAYOUT

    tree = copy.deepcopy(tree)
    placed: set[str] = set()

    def place(node: dict, entries: list) -> bool:
        added = False
        for entry in entries:
            if isinstance(entry, tuple) and isinstance(entry[1], list):  # a submenu: kept only if a line lands in it
                sub = node.get(_norm(entry[0]), {})
                if place(sub, entry[1]):
                    node[_norm(entry[0])] = sub
                    added = True
            elif isinstance(entry, (str, tuple)):
                name, label = entry if isinstance(entry, tuple) else (entry, None)
                if name in dialogs:
                    node.setdefault(_norm(label or dialogs[name].partition("/")[2]), {})
                    placed.add(name)
                    added = True
        return added

    for top, entries in MENU_LAYOUT.items():
        node = tree.get(top, {})
        if place(node, entries):
            tree[top] = node
    for name, menu in dialogs.items():
        if name not in placed:
            top, _, label = menu.partition("/")
            tree.setdefault(top, {}).setdefault(_norm(label), {})
    return tree


@pytest.fixture(scope="module")
def menus():
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841 (kept alive for the window)
    from pymetrix.commands import Session
    from pymetrix.ui.qt import main_window

    window = main_window(Session())
    try:
        tree = menu_tree(window)
        if not _macro_installed():  # the plugin's lines, where it puts them (see the module's docstring)
            tree = with_dialogs(tree, macro_menus())
        yield tree
    finally:
        window.close()
        window.deleteLater()


def _macro_installed() -> bool:
    import importlib.util

    from pymetrix.plugins import is_disabled

    return importlib.util.find_spec("pymetrix_macro") is not None and not is_disabled("pymetrix-macro")


@pytest.fixture(scope="module")
def absent(menus) -> list[str]:
    """The bundled plugins not loaded in the window (not installed here, as in the installed-wheel job)."""
    from pymetrix.plugins import plugins

    loaded = {p.prefix.replace("_", "-") for p in plugins()}
    return [name for name in BUNDLED if name not in loaded]


# Every top-level menu the app or a bundled plugin may show; one missing from the window (a plugin not installed) is
# skipped, while one present is checked.
TOPS = {"File", "Edit", "View", "Data", "Estimate", "Test", "Model", "Forecast", "Calculate", "Finance", "Help"}


def test_the_checker_finds_a_wrong_path_and_passes_right_ones():
    tree = {"Estimate": {"equation": {}, "nonlinear": {"threshold var": {}}}, "Help": {"about pymetrix": {}}}
    assert bad_paths("**Estimate → Nonlinear → Threshold VAR…** and Estimate → Equation…", tree, TOPS) == []
    assert bad_paths("Estimate → Threshold VAR…", tree, TOPS) == ["Estimate → Threshold VAR…"]
    assert bad_paths("In the app: **Estimate →\n  Nonlinear → Bilinear model…**", tree, TOPS) == ["Estimate → nonlinear → Bilinear model…"]
    assert bad_paths("Help → About PyMetrix; Finance → Anything (no plugin)", tree, TOPS) == []
    assert bad_paths("the figure's Edit… → Style", tree, TOPS) == []
    plugin = 'The **Guide** panel (`pymetrix-guide`; `pip install "pymetrix[guide]"`): View → Guide.'
    tree["View"] = {"workspace": {}}
    assert bad_paths(plugin, tree, TOPS) == ["View → Guide"]
    assert bad_paths(plugin + "\n\nAnd View → Nothing.", tree, TOPS, ["guide"]) == ["View → Nothing"]


def test_the_macro_plugins_lines_are_placed_as_the_layout_places_them():
    dialogs = macro_menus()
    assert dialogs["ImportIris"] == "Model/Import IRIS file..." and dialogs["KalmanFilter"] == "Model/Kalman filter..."
    tree = with_dialogs({"Model": {"model equations": {}, "solution": {"solve model": {}}}},
                        {k: dialogs[k] for k in ("ImportIris", "SolveRationalExpectations", "KalmanFilter")})
    assert bad_paths("Model → Import → IRIS file…, Model → Solution → Rational expectations… and Model → Analysis → "
                     "Kalman filter…", tree, TOPS) == []
    assert tree["Model"]["solution"] == {"solve model": {}, "rational expectations": {}}
    assert "policy" not in tree["Model"]  # a submenu none of the given lines is in is not added
    assert bad_paths("Model → Policy → Optimal policy…", tree, TOPS) == ["Model → Policy"]


@pytest.mark.parametrize("doc", DOCS)
def test_menu_paths_in_the_docs_exist(menus, absent, doc):
    path = ROOT / doc
    if not path.exists():
        pytest.skip(f"{doc} not in this checkout")
    assert bad_paths(path.read_text(encoding="utf-8"), menus, TOPS, absent) == []


def test_menu_paths_in_the_help_exist(menus, absent):
    from pymetrix.commands import COMMANDS
    from pymetrix.help import _load_all, topics

    _load_all()
    bad = {}
    for t in topics():
        if found := bad_paths(t.text, menus, TOPS, absent):
            bad[f"topic {t.id}"] = found
    for info in COMMANDS.values():
        if found := bad_paths(info.cls.__doc__ or "", menus, TOPS, absent):
            bad[f"dialog {info.cls.__name__}"] = found
    assert bad == {}
