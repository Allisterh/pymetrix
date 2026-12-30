"""Help built from the extensions themselves, in three levels.

1. **Usage**: what the method, test or filter does and how to fill in its
   dialog. From the class docstring and the help line of each setting.
2. **Reference**: the wrapped library's own documentation, for classes that
   declare ``wraps = "linearmodels.iv.IVLIML"`` (and optionally ``docs``, a URL).
3. **Background**: the statistics and econometrics, through ``topics`` (ids of
   help topics such as ``"garch"``) and ``references`` (citations).

Plugins add topics with ``add_topic``. ``search`` looks through everything,
so the Help menu and the dialogs' Help buttons read the same pages.
"""

from __future__ import annotations

import importlib
import inspect
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import NotFoundError
from .forms import form_spec
from .plugins import Entry, registry

__all__ = ["Course", "HelpPage", "Note", "Topic", "add_topic", "contents", "courses", "load_course", "link_of", "unload_course", "dialog_markdown", "help_page", "link", "page_for_link", "search", "topic", "topics"]

HELP_GROUPS = ("methods", "variances", "tests", "filters", "solvers", "models", "commands")


@dataclass(frozen=True)
class Topic:
    """Background on a statistical or econometric idea, shared by the extensions that link to it."""

    id: str
    title: str
    text: str
    references: tuple[str, ...] = ()
    see_also: tuple[str, ...] = ()


_TOPICS: dict[str, Topic] = {}
# the module that added each topic (``add_topic``'s caller): pymetrix's own topics are those added in pymetrix's modules,
# whatever plugins have been imported since; the documentation site publishes only those (scripts/build_docs_site.py)
_TOPIC_MODULES: dict[str, str] = {}
_TOPIC_PLUGINS: dict[str, str] = {}  # and the plugin being loaded when it was added (``plugin_context``), if any


# a DOI runs to the next space; old Wiley DOIs (SICI) hold ; ( ) < > themselves, so only a final . , or ; is left out
_DOI = re.compile(r"\b(?:doi:\s*|https?://(?:dx\.)?doi\.org/)(10\.\d{4,9}/\S+?)(?=[.,;]?(?:\s|$))", re.IGNORECASE)
_URL = re.compile(r"(?<![(<])\bhttps?://[^\s)>]+")
# a JSTOR stable ID, for an article with no DOI: digits, or JSTOR's j.ctt... form for books and their chapters
_JSTOR = re.compile(r"\bjstor:\s*(\d+|j\.[a-z0-9]+(?:\.\d+)?)(?=[.,;]?(?:\s|$))", re.IGNORECASE)


def reference_markdown(citation: str) -> str:
    """A citation as a list item with a link: its DOI through doi.org, which keeps resolving when a publisher moves
    the article; for an article with no DOI, its JSTOR stable URL (``jstor:1827924``); a web address it already gives;
    otherwise a search for the citation on Google Scholar, which needs no
    upkeep and finds the article and its free copies."""
    from urllib.parse import quote, quote_plus

    found = _DOI.search(citation)
    if found:
        doi = found.group(1)
        url = "https://doi.org/" + quote(doi, safe="/:()")  # < > and ; escaped; balanced ( ) are fine in a link
        return "- " + citation[: found.start()] + f"[doi:{doi}]({url})" + citation[found.end():]
    found = _JSTOR.search(citation)
    if found:
        stable = found.group(1)
        return "- " + citation[: found.start()] + f"[jstor:{stable}](https://www.jstor.org/stable/{stable})" + citation[found.end():]
    if _URL.search(citation):
        return "- " + _URL.sub(lambda m: f"<{m.group(0)}>", citation)
    return f"- {citation} ([search](https://scholar.google.com/scholar?q={quote_plus(citation)}))"


def add_topic(id: str, title: str, text: str, references: tuple[str, ...] = (), see_also: tuple[str, ...] = ()) -> Topic:
    _TOPICS[id] = Topic(id, title, inspect.cleandoc(text), tuple(references), tuple(see_also))
    _TOPIC_MODULES[id] = sys._getframe(1).f_globals.get("__name__", "")
    from .plugins import CORE, current_plugin

    _TOPIC_PLUGINS[id] = "" if (plugin := current_plugin().name) == CORE.name else plugin
    return _TOPICS[id]


def _is_core_topic(id: str) -> bool:
    """Whether pymetrix itself added the topic, rather than a plugin (pymetrix.extension.add_help_topic) or a course."""
    module = _TOPIC_MODULES.get(id, "")
    return module == "pymetrix" or module.startswith("pymetrix.")


def _plugin_topics(plugin: str, packages: set[str]) -> list[str]:
    """The topics a plugin added (not pymetrix's own, even if they were added while it was loading): while it was
    loading, or in one of its ``packages`` (top-level module names)."""
    return sorted(i for i in _TOPICS if not _is_core_topic(i) and (
        _TOPIC_PLUGINS.get(i) == plugin or _TOPIC_MODULES.get(i, "").split(".")[0] in packages))


def topic(id: str) -> Topic:
    try:
        return _TOPICS[id]
    except KeyError:
        raise NotFoundError(f"no help topic {id!r}; topics: {sorted(_TOPICS)}") from None


def topics() -> list[Topic]:
    return sorted(_TOPICS.values(), key=lambda t: t.title)


SCHEME = "pymetrix:"


def link(kind: str, key: str = "") -> str:
    """A help link: ``pymetrix:topic/garch``, ``pymetrix:methods/linearmodels:liml``,
    ``pymetrix:reference/methods/linearmodels:liml`` or ``pymetrix:home``."""
    return f"{SCHEME}{kind}/{key}" if key else f"{SCHEME}{kind}"


def _cell(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


@dataclass(frozen=True)
class HelpPage:
    title: str
    summary: str
    usage: str
    settings: list[tuple[str, str, Any, bool]] = field(default_factory=list)  # name, help, default, advanced
    plugin: str = ""
    wraps: str = ""
    docs: str = ""
    references: tuple[str, ...] = ()
    topics: tuple[str, ...] = ()
    group: str = ""  # registry group and qualified name, for links
    key: str = ""
    choices: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = ()  # dialogs: (setting, ((title, link), ...))
    mapping: str = ""  # for wrapped estimators: how settings become the library's arguments (pymetrix.adapters)
    example: str = ""  # a short script; tests/test_help_examples.py runs every one
    menu: str = ""  # dialogs: where the app's menus put it ("Estimate → Equation...")
    results: tuple[tuple[str, str], ...] = ()  # what the output holds: (item, how to read it)
    maturity: str = ""  # "stable", "beta" or "experimental" (the class's ``maturity``); "" shows nothing

    @property
    def link(self) -> str:
        return link(self.group, self.key) if self.group else ""

    def reference(self) -> str:
        """The wrapped library's documentation for the wrapped function or class ("" if not installed)."""
        if not self.wraps:
            return ""
        try:
            target = resolve(self.wraps)
        except (ImportError, AttributeError):
            return f"{self.wraps} is not installed."
        return inspect.getdoc(target) or ""

    def to_markdown(self, reference: bool = False, level: int = 1) -> str:
        """The page as Markdown with ``pymetrix:`` links; ``level`` sets the heading depth
        (2 when the page sits below a dialog's own page)."""
        h = "#" * level
        out = [f"{h} {self.title}", "", self.summary]
        if maturity_line(self.maturity):
            out += ["", maturity_line(self.maturity)]
        if self.usage:
            out += ["", self.usage]
        if self.menu:
            out += ["", f"In the app: **{self.menu}**"]
        if self.example:
            out += ["", f"{h}# Example", "", "```python", self.example, "```"]
        if self.link:
            out += _notes_markdown(self.link, f"{h}#")
        if self.group == "commands" and self.key:
            out += _howto_markdown(self.key, f"{h}#")
        for label, options in self.choices:
            out += ["", f"**{label}:** " + ", ".join(f"[{t}]({u})" for t, u in options)]
        if self.settings:
            out += ["", f"{h}# Settings", "", "| Setting | Default | Description |", "| --- | --- | --- |"]
            out += [f"| {n}{' (advanced)' if adv else ''} | {_default_cell(d)} | {_cell(text[:1].upper() + text[1:])} |"
                    for n, text, d, adv in self.settings]
        if self.results:
            out += ["", f"{h}# Results", "", "| Output | How to read it |", "| --- | --- |"]
            out += [f"| {_cell(item)} | {_cell(text)} |" for item, text in self.results]
        if self.wraps or self.docs:
            out += ["", f"{h}# Reference", ""]
            if self.wraps:
                shown = f"[its documentation]({link('reference', f'{self.group}/{self.key}')})" if self.group and not reference else "its documentation below"
                out += [f"Wraps `{self.wraps}`; see {shown}."]
            if self.docs:
                out += ["", f"Online: [{self.docs}]({self.docs})"]
            if self.mapping:
                out += ["", f"{h}## How the settings reach the library", "", self.mapping]
            if reference:
                out += ["", "```text", self.reference(), "```"]
        if self.topics:
            out += ["", f"{h}# Background", ""] + [f"- [{_TOPICS[t].title if t in _TOPICS else t}]({link('topic', t)})" for t in self.topics]
        if self.references:
            out += ["", f"{h}# References", ""] + [reference_markdown(r) for r in self.references]
        if self.plugin:
            out += ["", f"_Provided by {self.plugin}._"]
        return "\n".join(out).strip() + "\n"


from ._maturity import MATURITY, tier_of  # noqa: E402  (the tiers and what each means; pymetrix._maturity)



def maturity_line(tier: str) -> str:
    """The line a help page shows under its summary for a maturity tier ("" for anything else)."""
    if tier not in MATURITY:
        return ""
    return f"*Maturity: {tier}: {MATURITY[tier]}.*"  # no link: the help also runs offline


def resolve(path: str) -> Any:
    """``"linearmodels.iv.IVLIML"`` -> the object (ImportError if the library is missing)."""
    parts = path.split(".")
    for i in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except ImportError:
            continue
        for name in parts[i:]:
            obj = getattr(obj, name)
        return obj
    raise ImportError(f"cannot import {path}")


def _split_doc(cls: type) -> tuple[str, str]:
    """(summary, the rest) of the class's own docstring; dataclasses' generated signature does not count."""
    doc = cls.__dict__.get("__doc__")
    if not doc or doc.startswith(cls.__name__ + "("):
        return "", ""
    summary, _, rest = inspect.cleandoc(doc).partition("\n\n")
    return " ".join(summary.split()), rest.strip()


def help_page(obj: Any) -> HelpPage:
    """The help page for a registered extension, a class, or an instance."""
    entry = obj if isinstance(obj, Entry) else None
    cls = entry.obj if entry else (obj if isinstance(obj, type) else type(obj))
    if entry is None:
        entry = next((e for g in HELP_GROUPS for e in [registry(g).of(cls)] if e is not None), None)
    summary, usage = _split_doc(cls)
    try:
        specs = form_spec(cls)
    except (TypeError, KeyError):
        specs = []
    preset = entry.preset if entry else {}
    settings = [(s.label, s.help, preset.get(s.name, s.default), s.advanced) for s in specs if s.kind != "options"]
    plugin = f"{entry.plugin.name} {entry.plugin.version}".strip() if entry and entry.plugin.name != "pymetrix" else ""
    choices = []
    for s in specs:  # dialogs: link to the pages of what each choice field offers
        group = {"extension": s.source, "method": "methods", "test": "tests"}.get(s.kind)
        if group:
            reg = registry(group)
            choices.append((s.label, tuple((reg.display(e), link(group, e.qualified)) for e in reg.entries())))
    return HelpPage(
        title=entry.label if entry else cls.__name__,
        summary=summary,
        usage=usage,
        settings=settings,
        plugin=plugin,
        wraps=getattr(cls, "wraps", "") or "",
        docs=getattr(cls, "docs", "") or "",
        references=tuple(getattr(cls, "references", ()) or ()),
        topics=tuple(getattr(cls, "topics", ()) or ()),
        group=entry.group if entry else "",
        key=entry.qualified if entry else "",
        choices=tuple(choices),
        mapping=spec.describe() if (spec := getattr(cls, "adapter_spec", None)) is not None else "",
        example=inspect.cleandoc(getattr(cls, "example", "") or ""),
        results=tuple(getattr(cls, "results", ()) or ()),
        maturity=tier_of(cls),
        menu=menu_path(cls) if entry and entry.group == "commands" else "",
    )


def menu_path(cls: type) -> str:
    """Where the app's menus put a dialog ("Estimate → Time series → ARDL and bounds test...");
    "" if it has no menu entry."""
    from .commands.menus import menu_order
    from .commands.registry import COMMANDS

    paths = {info.cls: path for info, path in menu_order([i for i in COMMANDS.values() if i.menu])}
    return paths.get(cls, "")


GROUP_TITLES = {"commands": "Commands", "methods": "Estimation methods", "variances": "Variance models", "tests": "Tests",
                "filters": "Filters", "solvers": "Solvers", "models": "Models"}


_ENV_LOADED = False


def _load_all() -> None:
    """Built-in dialogs, plugins, and course folders named in the PYMETRIX_COURSES environment variable."""
    global _ENV_LOADED
    import os

    import pymetrix.commands  # noqa: F401  (registers the built-in dialogs)
    from .plugins import load_all

    load_all()  # includes "pymetrix.courses" entry points: functions that call load_course
    if not _ENV_LOADED:
        _ENV_LOADED = True
        for folder in filter(None, os.environ.get("PYMETRIX_COURSES", "").split(os.pathsep)):
            try:
                load_course(folder)
            except FileNotFoundError:
                pass


def contents() -> list[tuple[str, list[tuple[str, str]]]]:
    """Sections of the help contents: (section title, [(page title, link), ...])."""
    from .howto import is_howto, section

    _load_all()
    out = [section()]  # task pages first ("How do I…"), then a section per kind of page
    for group in ("commands", *(g for g in HELP_GROUPS if g != "commands")):
        reg = registry(group)
        pages = sorted(((_page_title(group, reg, e), link(group, e.qualified)) for e in reg.entries()), key=lambda p: p[0].lower())
        if pages:
            out.append((GROUP_TITLES[group], pages))
    out.append(("Background", [(t.title, link("topic", t.id)) for t in topics() if not is_howto(t.id)]))
    for course in _COURSES.values():
        out.append((f"Course: {course.name}", [(n.title, n.link) for n in course.notes]))
    return out


_TEST_NAMES = {  # tests whose description does not start with their name
    "breitung": "Breitung panel unit-root test", "breusch_godfrey": "Breusch-Godfrey LM test", "breusch_pagan": "Breusch-Pagan test", "cusumsq": "CUSUM of squares test",
    "granger": "Granger causality test", "hansen_j": "Hansen J test", "jarque_bera": "Jarque-Bera test",
    "normality": "Normality of residuals", "wald": "Wald test", "zivot_andrews": "Zivot-Andrews test",
}


def _page_title(group: str, reg: Any, entry: Any) -> str:
    """A page's name in the contents. Tests are registered by the code scripts use (adf, breusch_godfrey); the contents
    give their name too, from the first words of their description: "Augmented Dickey-Fuller test (adf)"."""
    label = reg.display(entry)
    if group != "tests":
        return label
    first = ((getattr(entry.obj, "__doc__", "") or "").strip().splitlines() or [""])[0]
    name = _TEST_NAMES.get(label) or first.split(":")[0].split(" (")[0].rstrip(".").strip()
    return f"{name} ({label})" if name and name.lower() != label.lower() and len(name) <= 60 else label


def _section_key(title: str) -> str:
    """A contents section's key in a link: "Course: Forecasting" -> "course-forecasting"."""
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def home_markdown(open_sections: Any = None, details: bool = False) -> str:
    """The help contents: a section per kind of page, one link per line.

    ``open_sections``: the keys of the sections shown open (``"all"`` for every one); the others show only their
    heading, a link that opens it (``pymetrix:home/commands,tests``: the sections open after the click), so the
    viewer folds sections with no state of its own. ``details=True`` writes each section as an HTML ``<details>``
    block instead, which notebooks fold themselves."""
    sections = contents()
    keys = [_section_key(title) for title, _ in sections]
    opened = set(keys) if open_sections == "all" or details else set(open_sections or ()) & set(keys)  # unknown keys: ignored
    out = ["# PyMetrix help", "", "Search above, or choose a page. Each dialog's **Help** button shows the page for that dialog "
           "and for what is chosen in it."]
    if "start-here" in _TOPICS:  # new to the app: the tasks, a page each (Help → Start here opens the Start window)
        out += ["", f"New here? [{_TOPICS['start-here'].title}]({link('topic', 'start-here')}): a task at a time, with "
                    "its demo and its page."]
    if "coming-from-eviews" in _TOPICS and "coming-from-iris" in _TOPICS:  # orientation for users of other packages
        out += ["", f"Used to another package? [{_TOPICS['coming-from-eviews'].title}]({link('topic', 'coming-from-eviews')}) · "
                    f"[{_TOPICS['coming-from-iris'].title}]({link('topic', 'coming-from-iris')})"
                    + (f" · [{_TOPICS['coming-from-r-stata'].title}]({link('topic', 'coming-from-r-stata')})"
                       if "coming-from-r-stata" in _TOPICS else "")]
    if "how-do-i" in _TOPICS:  # task pages, start to finish
        out += ["", f"A task from start to finish? [{_TOPICS['how-do-i'].title}]({link('topic', 'how-do-i')})"]
    if not details:
        everything, nothing = link("home", ",".join(keys)), link("home", "none")
        out += ["", f"[Open all]({everything}) · [Close all]({nothing})"]
    for key, (title, pages) in zip(keys, sections):
        lines = [f"- [{t}]({u})" for t, u in pages]
        if details:
            out += ["", f"<details><summary><b>{title}</b> ({len(pages)})</summary>", "", *lines, "", "</details>"]
            continue
        is_open = key in opened
        toggled = sorted(opened ^ {key}, key=keys.index)
        heading = f"[{'▾' if is_open else '▸'} {title}]({link('home', ','.join(toggled) or 'none')}) ({len(pages)})"
        out += ["", f"## {heading}"]
        if is_open:
            out += ["", *lines]
    return "\n".join(out) + "\n"


def topic_markdown(t: Topic) -> str:
    used = [(registry(g).display(e), link(g, e.qualified)) for g in HELP_GROUPS for e in registry(g).entries()
            if t.id in (getattr(e.obj, "topics", ()) or ())]
    out = [f"# {t.title}", "", t.text] + _notes_markdown(link("topic", t.id))
    if used:
        out += ["", "## Used by", "", " · ".join(f"[{title}]({u})" for title, u in used)]
    if t.see_also:
        out += ["", "## See also", ""] + [f"- [{_TOPICS[s].title if s in _TOPICS else s}]({link('topic', s)})" for s in t.see_also]
    if t.references:
        out += ["", "## References", ""] + [reference_markdown(r) for r in t.references]
    return "\n".join(out) + "\n"


def _default_cell(value: Any) -> str:
    """A setting's default as the reader sees it: a word as it is (data, mean), not its Python repr ('data'), and
    other values (numbers, True, lists) as Python writes them."""
    if value is None or value == "":
        return ""
    return _cell(value if isinstance(value, str) else repr(value))


def page_for_link(url: str) -> str:
    """The Markdown for a ``pymetrix:`` help link."""
    _load_all()
    kind, _, key = url.removeprefix(SCHEME).partition("/")
    if kind in ("", "home"):  # pymetrix:home/commands,tests: the contents with those sections open
        return home_markdown([k for k in key.split(",") if k and k != "none"])
    if kind == "topic":
        from .howto import PREFIX, with_walkthrough

        text = topic_markdown(topic(key))
        return with_walkthrough(key, text) if key.startswith(PREFIX) else text  # a task page: its walkthrough
    if kind == "walkthrough":  # where nothing opens the Guide (the app follows these links itself)
        from .howto import walkthrough_markdown

        return walkthrough_markdown(key)
    if kind == "note":
        note = next((n for n in _notes() if n.id == key), None)
        if note is None:
            raise NotFoundError(f"no course note {key!r}")
        return note_markdown(note)
    if kind == "reference":
        group, _, name = key.partition("/")
        return help_page(registry(group).get(name)).to_markdown(reference=True)
    return help_page(registry(kind).get(key)).to_markdown()


def dialog_markdown(command_cls: type, values: dict[str, Any]) -> str:
    """Context help for a dialog: its own page, then the page of each extension chosen in it."""
    from .forms import form_spec as specs_of

    out = [help_page(command_cls).to_markdown()]
    for spec in specs_of(command_cls):
        group = {"extension": spec.source, "method": "methods", "test": "tests"}.get(spec.kind)
        chosen = values.get(spec.name)
        if not group or not chosen:
            continue
        try:
            entry = registry(group).find(str(chosen))
        except KeyError:
            entry = None
        if entry is not None:
            out += ["---", f"*{spec.label}: {registry(group).display(entry)}*", "", help_page(entry).to_markdown(level=2)]
    return "\n\n".join(out)


# Course material: an instructor's notes and example notebooks, linked into the help.


@dataclass(frozen=True)
class Note:
    """A lecture note (Markdown) or example notebook (``.ipynb``) from a course folder.

    ``links`` say which help pages it belongs to: topic ids (``garch``) or
    ``group/name`` (``methods/LIML``, ``variances/GARCH``, ``commands/Equation``).
    """

    id: str
    title: str
    course: str
    text: str
    path: Path
    links: tuple[str, ...] = ()
    references: tuple[str, ...] = ()
    kind: str = "note"  # "note" or "notebook"

    @property
    def link(self) -> str:
        return link("note", self.id)


@dataclass(frozen=True)
class Course:
    name: str
    path: Path
    notes: tuple[Note, ...]
    problems: tuple[str, ...] = ()  # links that match no help page, local files that are missing
    assistant: str = ""  # what an AI assistant may do while the course is loaded: "explain" (no steps proposed or run), "off", or "" (no rule)


_COURSES: dict[str, Course] = {}


def _front_matter(text: str) -> tuple[dict[str, Any], str]:
    """``---``-delimited ``key: value`` lines at the top of a note (lists as ``[a, b]`` or ``- item`` lines)."""
    if not text.startswith("---"):
        return {}, text
    head, sep, body = text[3:].partition("\n---")
    if not sep:
        return {}, text
    meta: dict[str, Any] = {}
    key = ""
    for line in head.strip().splitlines():
        if line.lstrip().startswith("- ") and key:
            meta.setdefault(key, [])
            if not isinstance(meta[key], list):
                meta[key] = [meta[key]] if meta[key] else []
            meta[key].append(line.lstrip()[2:].strip().strip("'\""))
        elif ":" in line:
            key, _, value = line.partition(":")
            key, value = key.strip(), value.strip()
            if value.startswith("[") and value.endswith("]"):
                meta[key] = [v.strip().strip("'\"") for v in value[1:-1].split(",") if v.strip()]
            else:
                meta[key] = value.strip("'\"")
    return meta, body.lstrip("\n")


def _as_list(value: Any) -> tuple[str, ...]:
    if not value:
        return ()
    return tuple(value) if isinstance(value, list) else (str(value),)


def _notebook(path: Path) -> tuple[dict[str, Any], str]:
    """A notebook as Markdown: its Markdown cells, and code cells as code blocks (outputs are not shown).
    Settings come from the notebook metadata ``{"pymetrix": {...}}`` or front matter in its first cell."""
    import json

    nb = json.loads(path.read_text(encoding="utf-8"))
    meta = dict(nb.get("metadata", {}).get("pymetrix", {}))
    parts = []
    for i, cell in enumerate(nb.get("cells", [])):
        source = "".join(cell.get("source", []))
        if i == 0 and cell.get("cell_type") in ("markdown", "raw") and source.startswith("---"):
            more, source = _front_matter(source)
            meta = {**more, **meta}
        if cell.get("cell_type") == "markdown":
            parts.append(source)
        elif cell.get("cell_type") == "code" and source.strip():
            parts.append(f"```python\n{source}\n```")
    return meta, "\n\n".join(p for p in parts if p.strip())


def _absolute_links(text: str, folder: Path, root: Path | None = None) -> tuple[str, list[str]]:
    """Relative links in a note (slides, data, other notes) become file links. Reported: missing files,
    and files outside the course folder ``root`` (projects save only the folder)."""
    missing = []

    def fix(m: re.Match) -> str:
        label, target = m.group(1), m.group(2)
        if re.match(r"^[a-z][a-z0-9+.-]*:", target, re.IGNORECASE) or target.startswith("#"):
            return m.group(0)
        file = (folder / target.split("#")[0]).resolve()
        if not file.exists():
            missing.append(f"linked file {target} not found")
        elif root is not None and not file.is_relative_to(root):
            missing.append(f"linked file {target} is outside the course folder, so projects will not include it")
        return f"[{label}]({file.as_uri()})"

    return re.sub(r"\[([^\]]*)\]\(([^)\s]+)\)", fix, text), missing


def _resolve_note_link(target: str) -> str | None:
    """A note's link (``garch``, ``methods/LIML``) as the help link it belongs to, or None."""
    if "/" not in target:
        return link("topic", target) if target in _TOPICS else None
    group, _, key = target.partition("/")
    group = {"method": "methods", "test": "tests", "filter": "filters", "variance": "variances",
             "solver": "solvers", "model": "models", "command": "commands", "dialog": "commands", "dialogs": "commands"}.get(group, group)
    if group not in HELP_GROUPS:
        return None
    try:
        entry = registry(group).find(key)
    except KeyError:
        entry = None
    if entry is None and group == "commands":  # a dialog by its class name, e.g. FitEquation
        entry = next((e for e in registry(group).entries() if e.obj.__name__.lower() == key.lower()), None)
    return link(group, entry.qualified) if entry is not None else None


def load_course(path: str | Path, name: str | None = None) -> Course:
    """Add a folder of course material to the help: ``*.md`` notes and ``*.ipynb`` example notebooks.

    Each file may start with front matter::

        ---
        title: Lecture 6. Volatility
        course: ECON 5010 Applied Time Series
        links: [garch, variances/GARCH, commands/Equation]
        references:
          - Tsay, R. (2010). Analysis of Financial Time Series, chapter 3.
        assistant: explain
        ---

    (notebooks: the same keys in the first cell, or in metadata ``"pymetrix"``).
    The notes appear in the help contents and search, and on every page they link to. ``assistant``, in any note,
    sets what an AI assistant may do while the course is loaded (``Course.assistant``): ``explain`` (it explains
    methods and results, and proposes or runs no steps) or ``off``; the strictest any note sets applies.
    """
    _load_all()
    folder = Path(path).expanduser().resolve()
    if not folder.is_dir():
        raise FileNotFoundError(f"no course folder {folder}")
    read = []
    for file in sorted([*folder.rglob("*.md"), *folder.rglob("*.ipynb")]):
        if ".ipynb_checkpoints" in file.parts:
            continue
        meta, text = _notebook(file) if file.suffix == ".ipynb" else _front_matter(file.read_text(encoding="utf-8"))
        read.append((file, meta, text))
    # one folder is one course: named by the argument, else the first note that names it, else the folder
    course = name or next((str(m["course"]) for _, m, _ in read if m.get("course")), folder.name)
    slug = re.sub(r"[^a-z0-9]+", "-", course.lower()).strip("-")
    notes, problems = [], []
    rules = {"": 0, "explain": 1, "off": 2}
    assistant = ""
    for file, meta, text in read:
        rule = str(meta.get("assistant", "")).strip().lower()
        if rule not in rules:
            problems.append(f"{file.name}: assistant {rule!r} is not explain or off")
        elif rules[rule] > rules[assistant]:
            assistant = rule
        text, missing = _absolute_links(text, file.parent, folder)
        problems += [f"{file.name}: {m}" for m in missing]
        heading = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
        title = str(meta.get("title") or (heading.group(1).strip() if heading else file.stem.replace("_", " ")))
        links = _as_list(meta.get("links"))
        problems += [f"{file.name}: link {t!r} matches no help page" for t in links if _resolve_note_link(t) is None]
        notes.append(Note(f"{slug}/{file.relative_to(folder).as_posix()}", title, course, text, file, links,
                          _as_list(meta.get("references")), "notebook" if file.suffix == ".ipynb" else "note"))
    result = Course(course, folder, tuple(notes), tuple(problems), assistant)
    _COURSES[str(folder)] = result
    return result


def unload_course(path: str | Path) -> None:
    _COURSES.pop(str(Path(path).expanduser().resolve()), None)


def courses() -> list[Course]:
    return list(_COURSES.values())


def _notes() -> list[Note]:
    return [n for c in _COURSES.values() for n in c.notes]


def notes_for(page_link: str) -> list[Note]:
    """Course notes and notebooks that link to a help page."""
    return [n for n in _notes() if any(_resolve_note_link(t) == page_link for t in n.links)]


def _notes_markdown(page_link: str, h: str = "##") -> list[str]:
    found = notes_for(page_link)
    if not found:
        return []
    return ["", f"{h} Course material", ""] + [f"- [{n.title}]({n.link}) ({'example notebook, ' if n.kind == 'notebook' else ''}{n.course})" for n in found]


def _howto_markdown(command: str, h: str = "##") -> list[str]:
    """The task pages ("How do I…") whose steps open the dialog ``command``, for its help page."""
    from .commands import COMMANDS
    from .howto import pages_for_dialog

    tail = command.rsplit(":", 1)[-1]  # the help's key, "pymetrix:fitvar", is the class's name in lower case
    name = next((i.cls.__name__ for i in COMMANDS.values() if i.cls.__name__.lower() == tail), tail)
    found = pages_for_dialog(name)
    if not found:
        return []
    return ["", f"{h} How do I…", ""] + [f"- [{p.title}]({link('topic', p.id)}): {p.summary}" for p in found]


def note_markdown(note: Note) -> str:
    out = [f"*{note.course}*", "", note.text if note.text.lstrip().startswith("#") else f"# {note.title}\n\n{note.text}"]
    if note.kind == "notebook":
        out += ["", f"[Open the notebook]({note.path.as_uri()}) (code cells are shown without their output)"]
    pages = [(t, _resolve_note_link(t)) for t in note.links]
    if any(u for _, u in pages):
        out += ["", "## See in the help", "", " · ".join(f"[{t}]({u})" for t, u in pages if u)]
    if note.references:
        out += ["", "## References", ""] + [reference_markdown(r) for r in note.references]
    return "\n".join(out) + "\n"


def link_of(obj: Any) -> str:
    """The help link for a search result: an entry, a topic or a note."""
    if isinstance(obj, Entry):
        return link(obj.group, obj.qualified)
    if isinstance(obj, Topic):
        return link("topic", obj.id)
    return obj.link


def search(text: str) -> list[tuple[str, str, Any]]:
    """Help pages, topics and course notes matching every word of ``text``: (kind, title, entry, topic or note), best first."""
    words = [w for w in re.split(r"\W+", text.lower()) if w]
    found: list[tuple[int, str, str, Any]] = []
    for note in _notes():
        body = f"{note.title} {note.course} {note.text}".lower()
        if all(w in body for w in words):
            found.append((sum(w in note.title.lower() for w in words) * 10 + sum(body.count(w) for w in words), note.kind, note.title, note))
    for group in HELP_GROUPS:
        for entry in registry(group).entries():
            page = help_page(entry)
            title = page.title.lower()
            body = " ".join([title, entry.name, page.summary, page.usage, " ".join(page.topics),
                             " ".join(h for _, h, _, _ in page.settings)]).lower()
            if all(w in body for w in words):
                found.append((sum(w in title for w in words) * 10 + sum(body.count(w) for w in words), group, page.title, entry))
    for t in _TOPICS.values():
        body = f"{t.id} {t.title} {t.text}".lower()
        if all(w in body for w in words):
            named = all(w in t.title.lower() for w in words)  # a topic its title names leads: it introduces the methods and dialogs
            found.append((sum(w in t.title.lower() for w in words) * 10 + sum(body.count(w) for w in words) + 50 * named,
                          "topic", t.title, t))
    return [(kind, title, obj) for _, kind, title, obj in sorted(found, key=lambda f: -f[0])]


# Background topics for the built-in components. Short by design: what the idea is,
# when to use it, and where to read more.

add_topic("least-squares", "Least squares", """
    Ordinary least squares chooses the coefficients that minimise the sum of squared
    residuals. It is unbiased when the regressors are uncorrelated with the error, and
    efficient when the errors are also homoskedastic and serially uncorrelated; robust
    (White) and HAC (Newey-West) covariances keep inference valid when they are not.
    Equations written in explicit form are estimated by nonlinear least squares.
    In code, pymetrix.ols(y, X) estimates without a formula (see "Regression without a formula").

    Heteroskedasticity-robust standard errors come in six versions, which differ in
    small samples only. All use (X'X)^-1 X' diag(w_i u_i^2) X (X'X)^-1, with u_i the
    residuals and h_ii the leverages, the diagonal of X (X'X)^-1 X':

    | Version | Option | w_i | Notes |
    |---|---|---|---|
    | HC0 | cov="hc0" | 1 | White's own |
    | HC1 | cov="white" | n/(n-k) | Stata's vce(robust) and EViews' White |
    | HC2 | cov="hc2" | 1/(1 - h_ii) | |
    | HC3 | cov="hc3" | 1/(1 - h_ii)^2 | R's sandwich::vcovHC default |
    | HC4 | cov="hc4" | 1/(1 - h_ii)^d_i, d_i = min(4, h_ii/hbar), hbar the mean leverage | as R's sandwich::vcovHC(type = "HC4") |
    | HC5 | cov="hc5" | 1/(1 - h_ii)^(a_i/2), a_i = min(h_ii/hbar, max(4, 0.7 h_max/hbar)) | as R's "HC5" |

    HC2 to HC5 inflate the residuals of high-leverage observations, which least squares
    fits too closely; Long and Ervin (2000) found HC3's tests the most reliable below
    about 250 observations, and Cribari-Neto's HC4 and HC5 discount the most leveraged
    observations more still. HC2 to HC5 are offered for linear OLS, weighted or
    restricted (with the restricted fit's leverages) or with absorbed fixed effects
    (fe(...): the leverage is that of the regression with the effects as dummies, the
    demeaned regressors' plus 1/n_g for one fe() term, from the dummies' sparse matrix
    for several, up to 5000 levels in all), but not for explicit-form equations or for
    IV; HC0 is offered for OLS and IV. An observation with leverage 1 (fitted exactly by
    a dummy of its own, such as a group of one under fe()) leaves HC2 to HC5 undefined.

    Restricted least squares imposes linear restrictions on the coefficients, such as
    constant returns (a + b = 1) or a coefficient fixed at a value: type them under
    Method settings → Restrictions for OLS or IV (in code, OLS(restrictions=["a + b = 1"])),
    naming coefficients as the summary does (const, y, x[-1]), several separated by
    commas. The estimate is b - (X'X)^-1 R' [R (X'X)^-1 R']^-1 (R b - r), the same as
    substituting the restrictions into the equation; standard errors follow the chosen
    covariance, with one residual degree of freedom more for each restriction, and a
    coefficient fixed by a restriction has a standard error of zero. Restrictions must be
    linear; a nonlinear one belongs in an explicit-form equation, written in. The fit reports
    the test of the restrictions: the Wald test of R b = r on the unrestricted fit, with the
    same kind of standard errors, as F = W/q on q and n - k degrees of freedom (the
    summary's note; fit.stats["restrictions_f"] and its p-value, and the chi-squared
    form "restrictions_wald"). With conventional standard errors it is the F test that
    compares the restricted and unrestricted sums of squared residuals.
    """, ("Greene, W. H. (2018). Econometric Analysis, 8th ed., chapters 2 (\"The linear regression model\"), 3 (\"Least squares regression\") and 4 (\"Estimating the regression model by least squares\"). Pearson.",
          "White, H. (1980). A heteroskedasticity-consistent covariance matrix estimator and a direct test for heteroskedasticity. Econometrica 48(4), 817-838. doi:10.2307/1912934",
          "MacKinnon, J. G. and White, H. (1985). Some heteroskedasticity-consistent covariance matrix estimators with improved finite sample properties. Journal of Econometrics 29(3), 305-325.",
          "Long, J. S. and Ervin, L. H. (2000). Using heteroscedasticity consistent standard errors in the linear regression model. The American Statistician 54(3), 217-224.",
          "Cribari-Neto, F. (2004). Asymptotic inference under heteroskedasticity of unknown form. Computational Statistics & Data Analysis 45(2), 215-233.",
          "Cribari-Neto, F., Souza, T. C. and Vasconcellos, K. L. P. (2007). Inference under heteroskedasticity and leveraged data. Communications in Statistics - Theory and Methods 36(10), 1877-1888."),
    ("instrumental-variables", "regression-arrays"))
add_topic("regression-arrays", "Regression without a formula", """
    For code that runs many small regressions (loops, simulations, model building),
    pymetrix.ols(y, X) skips the formula and the dataset: y is a Series (or a 1-d array),
    X a DataFrame (or a 2-d array, with names= for its columns). The options are those
    of OLS: cov="classic", "white" (HC1), "hc0", "hc2" to "hc5", "hac" (with hac_lags and hac_correction), or
    Cluster(...) with clusters= (one- or two-way); constant=False leaves out the
    intercept; weights= gives weighted least squares; missing="raise" refuses missing
    values instead of dropping their rows.

    The result is the fitted equation a formula fit gives on the same data
    (Equation("y ~ x1 + x2").fit(data, method=OLS(...))): the same numbers, views,
    tests and diagnostics, and the same provenance, except that it records the data as
    passed directly (vintage request "direct"). A PeriodIndex makes the data a time
    series. In a session the call is recorded as the code you typed; the arrays are
    kept with the project only if you keep them there yourself. There is no dialog:
    Estimate → Equation estimates by formula.
    """, (), ("least-squares",))
add_topic("instrumental-variables", "Instrumental variables", """
    When a regressor is correlated with the error (simultaneity, measurement error,
    omitted variables), least squares is inconsistent. Instruments are variables that
    move the endogenous regressor but are unrelated to the error. Two-stage least
    squares, LIML and GMM use them; weak instruments (a low first-stage F) bias the
    estimates towards least squares, which LIML and Fuller's estimator resist better.
    Test → Weak-instrument tests runs tests that stay valid however weak the instruments
    are (Anderson-Rubin, Moreira's conditional likelihood ratio, their confidence sets,
    Stock-Wright) and the C test of a subset.

    With one endogenous regressor, every linear IV, LIML, IV-GMM and GMM fit also keeps
    what the weak-instrument-robust sets need: fit.weak_iv_robust() gives the
    Anderson-Rubin set with the fit's own covariance (classic, robust, HAC or clustered)
    and, with classic errors, the conditional likelihood ratio (CLR) set, both found
    exactly rather than over a grid, and the summary shows them under
    "Weak-instrument-robust inference" when the instruments are weak (the Weak-IV robust
    tab always). A set may be an interval, two rays (unbounded: the instruments cannot
    rule out large values), the whole line (they say nothing at that level) or, for
    Anderson-Rubin with more instruments than one, empty (the over-identifying
    restrictions are rejected): each is said as such. CLR is more powerful than
    Anderson-Rubin with several instruments but assumes homoskedastic errors; with one
    instrument the two coincide. LP-IV gives an Anderson-Rubin set for each horizon.

    With one instrument there is also the tF interval of Lee, McCrary, Moreira and
    Porter (fit.tf_interval(), tf_interval, or "tF interval" in Test → Weak-instrument
    tests): the 2SLS interval with its standard error multiplied by a factor that
    depends on the first-stage F, both with the fit's covariance (9.52 at F = 4, 1.75
    at F = 10, 1 from F = 104.67 on; the whole line for F at most 3.84). It is at the
    95% level, that of the paper's table.
    Every IV-type fit (2SLS, LIML, IV-GMM, GMM, LP-IV, shift-share, proxy SVAR)
    reports its first stage: each regressor's F, the Cragg-Donald Wald F, the
    Kleibergen-Paap rk Wald F under robust, HAC or clustered errors, Stock and Yogo's
    critical values and, with one endogenous regressor, the effective F (Montiel Olea
    and Pflueger). A fit with weak instruments says so as a caution (summary, window,
    Problems, reports), naming the statistic, the threshold and the standard errors:
    with classic errors, the Cragg-Donald F below Stock and Yogo's 10% maximal-size
    value (16.38 for one regressor and one instrument); with robust, HAC or clustered
    errors and one endogenous regressor, the effective F below 23.1, Montiel Olea and
    Pflueger's conservative value; with several, the Kleibergen-Paap F below the
    Stock-Yogo value, indicative only, as those assume i.i.d. errors. No cut-off is
    universal.
    """, ("Cragg, J. G. and Donald, S. G. (1993). Testing identifiability and specification in instrumental variable models. Econometric Theory 9(2), 222-240. doi:10.1017/S0266466600007519",
          "Kleibergen, F. and Paap, R. (2006). Generalized reduced rank tests using the singular value decomposition. Journal of Econometrics 133(1), 97-126. doi:10.1016/j.jeconom.2005.02.011",
          "Montiel Olea, J. L. and Pflueger, C. (2013). A robust test for weak instruments. Journal of Business and Economic Statistics 31(3), 358-369. doi:10.1080/00401706.2013.806694",
          "Stock, J. H. and Yogo, M. (2005). Testing for weak instruments in linear IV regression. In Andrews, D. W. K. and Stock, J. H. (eds.), Identification and Inference for Econometric Models: Essays in Honor of Thomas Rothenberg, 80-108. Cambridge University Press. doi:10.1017/cbo9780511614491.006",
          "Wooldridge, J. M. (2010). Econometric Analysis of Cross Section and Panel Data, 2nd ed., chapter 5, \"Instrumental variables estimation of single-equation linear models\". MIT Press.",
          "Anderson, T. W. and Rubin, H. (1949). Estimation of the parameters of a single equation in a complete system of stochastic equations. Annals of Mathematical Statistics 20(1), 46-63. doi:10.1214/aoms/1177730090",
          "Moreira, M. J. (2003). A conditional likelihood ratio test for structural models. Econometrica 71(4), 1027-1048. doi:10.1111/1468-0262.00438",
          "Mikusheva, A. (2010). Robust confidence sets in the presence of weak instruments. Journal of Econometrics 157(2), 236-247. doi:10.1016/j.jeconom.2009.12.003",
          "Andrews, I., Stock, J. H. and Sun, L. (2019). Weak instruments in instrumental variables regression: theory and practice. Annual Review of Economics 11, 727-753. doi:10.1146/annurev-economics-080218-025643",
          "Lee, D. S., McCrary, J., Moreira, M. J. and Porter, J. (2022). Valid t-ratio inference for IV. American Economic Review 112(10), 3260-3290. doi:10.1257/aer.20211063"), ("least-squares",))
add_topic("systems", "Systems of equations: SUR and 3SLS", """
    Estimating equations together pays when their errors are correlated, or when their
    regressors are endogenous variables of the system.

    Seemingly unrelated regressions (SUR) apply generalised least squares to the stacked
    equations, weighting by the inverse of the residual covariance across equations. When
    the equations have different regressors and correlated errors this is more precise
    than least squares one equation at a time; with identical regressors, or uncorrelated
    errors, the two coincide. The Breusch-Pagan test checks whether the errors are
    correlated at all. Iterating until the covariance settles gives maximum likelihood.

    Three-stage least squares (3SLS) does the same with instruments: two-stage least
    squares for each equation, then the residual covariance, then generalised least
    squares on the instrumented system. In a simultaneous model the left-hand sides are
    endogenous, and the constant, exogenous variables and lagged variables are the
    instruments. The Hansen-Sargan test checks the overidentifying restrictions.

    Joint estimation also allows restrictions across equations, such as the same
    coefficient in two equations, or a parameter shared by explicit-form equations.
    """, ("Zellner, A. (1962). An efficient method of estimating seemingly unrelated regressions and tests for aggregation bias. Journal of the American Statistical Association 57(298), 348-368. doi:10.1080/01621459.1962.10480664",
          "Zellner, A. and Theil, H. (1962). Three-stage least squares: simultaneous estimation of simultaneous equations. Econometrica 30(1), 54-78. doi:10.2307/1911287",
          "Breusch, T. S. and Pagan, A. R. (1980). The Lagrange multiplier test and its applications to model specification in econometrics. Review of Economic Studies 47(1), 239-253. doi:10.2307/2297111",
          "Greene, W. H. (2018). Econometric Analysis, 8th ed., chapters 10 (\"Systems of regression equations\") and 15 (\"Simulation-based estimation and inference and random parameter models\"). Pearson."),
          ("least-squares", "instrumental-variables", "model-solution"))
add_topic("panel-data", "Panel data estimators", """
    Panels follow many entities over time.

    - Fixed effects (fe() terms) remove each entity's mean. FixedEffects gives the same coefficients through
      linearmodels' PanelOLS, with time effects if asked, and adds Driscoll and Kraay's covariance (cov='hac',
      hac_lags periods): the scores are summed over entities each period, so the errors may be correlated across
      entities and over time.
    - Random effects treat entity effects as random and uncorrelated with the regressors (test with Hausman).
    - First differences remove fixed effects by differencing.
    - The between estimator uses entity means.
    - Fama-MacBeth averages period-by-period cross-section regressions.
    """, ("Wooldridge, J. M. (2010). Econometric Analysis of Cross Section and Panel Data, 2nd ed., chapter 10, \"Basic linear unobserved effects panel data models\". MIT Press.",
          "Driscoll, J. C. and Kraay, A. C. (1998). Consistent covariance matrix estimation with spatially dependent panel data. Review of Economics and Statistics 80(4), 549-560. doi:10.1162/003465398557825"))
add_topic("panel-data-tools", "Working with panel data", """
    A panel holds the same series for several entities (countries, firms, sectors) over
    time. PyMetrix keeps it in long form, one row per entity and period, indexed by a
    pandas MultiIndex; lags are always taken within each entity.

    Pivot tables summarise series by axes or categories: the mean of inflation by region
    and year, or counts of observations by country. Wide form (one column per entity,
    y_AUS, y_NZL) suits graphs and spreadsheets; long form suits estimation; reshape with
    wide() and long(). Take one country's time series with entity(), or one period's
    cross-section with cross_section().

    Group-wise functions work in any expression or derived series: mean(y, country) is
    each country's mean on every row, mean(y, time) the cross-country mean each period,
    and demean(), share(), rank(), sum(), sd(), count(), min(), max() and median() follow
    the same pattern; group by an axis or by a series of categories such as region, as
    mean(y, country) or mean(y, by=country). For max and min, write by=: max(a, b) is the
    larger of two values in each period. kmeans(y, 3, country) puts each value in one of
    three k-means clusters of its country's values, numbered from the lowest centre (1)
    to the highest (3): kmeans(y, 3, country) == 3 marks the high readings.

    Data → Panel → Add series from another dataset… brings series in from another dataset,
    matched by entity code and period: annual GDP into a quarterly panel is repeated in
    each quarter of its year.

    Before estimating, check coverage: which entity has data when, and where the gaps
    are. balance() keeps the periods (or entities) with complete data. The overall,
    between and within standard deviations show whether a series varies mostly across
    entities or over time, which matters for fixed-effects estimation: a series that
    hardly varies within entities is poorly identified once their means are removed.
    """, ("Wooldridge, J. M. (2010). Econometric Analysis of Cross Section and Panel Data, 2nd ed. MIT Press.",
          "McKinney, W. (2022). Python for Data Analysis, 3rd ed., chapters 8 (\"Data wrangling: join, combine, and reshape\") and 10 (\"Data aggregation and group operations\"). O'Reilly."),
          ("panel-data", "derived-series"))
add_topic("dynamic-panels", "Dynamic panels: Arellano-Bond and system GMM", """
    In a panel with a lagged dependent variable and entity effects, least squares is
    biased up (the lag is correlated with the effect) and the within estimator biased
    down when there are few periods (Nickell bias). Differencing removes the effects but
    makes the differenced lag correlated with the differenced error; lags two and
    earlier of the dependent variable are then valid instruments (Arellano and Bond).
    When the series are persistent, lagged levels say little about differences; system
    GMM adds the equation in levels, instrumented by lagged differences, under the extra
    assumption that changes are uncorrelated with the entity effects (Blundell and Bond).

    Two-step GMM is efficient, but its usual standard errors are far too small in finite
    samples; the Windmeijer correction fixes most of that. Check the model with the
    Arellano-Bond tests: first-order serial correlation in the differenced residuals is
    expected, second-order would invalidate the instruments. Hansen's J tests the
    overidentifying restrictions, but too many instruments weaken it (a p-value near
    one is a warning sign): keep the instrument count below the number of groups, by
    collapsing instruments or limiting lags.
    """, ("Arellano, M. and Bond, S. (1991). Some tests of specification for panel data: Monte Carlo evidence and an application to employment equations. Review of Economic Studies 58(2), 277-297. doi:10.2307/2297968",
          "Blundell, R. and Bond, S. (1998). Initial conditions and moment restrictions in dynamic panel data models. Journal of Econometrics 87(1), 115-143. doi:10.1016/s0304-4076(98)00009-8",
          "Windmeijer, F. (2005). A finite sample correction for the variance of linear efficient two-step GMM estimators. Journal of Econometrics 126(1), 25-51. doi:10.1016/j.jeconom.2004.02.005",
          "Roodman, D. (2009). How to do xtabond2: an introduction to difference and system GMM in Stata. Stata Journal 9(1), 86-136. doi:10.1177/1536867X0900900106",
          "Nickell, S. (1981). Biases in dynamic models with fixed effects. Econometrica 49(6), 1417-1426. doi:10.2307/1911408"),
          ("panel-data", "instrumental-variables"))
add_topic("quantile-regression", "Quantile regression", """
    Least squares estimates how the mean of the dependent variable moves with the
    regressors. Quantile regression estimates how a quantile moves: the median, or the
    10th percentile, by minimising absolute residuals weighted q above the line and
    1 - q below it. It is robust to outliers in the dependent variable, and it shows
    whether a regressor matters more in the tails, which is the idea behind growth at
    risk: financial conditions predict the lower quantiles of future growth much more
    than its median.

    Plotting each coefficient across quantiles, with OLS for comparison, shows where in
    the distribution an effect lies. Standard errors use a kernel estimate of the error
    density at the quantile (robust), or assume identically distributed errors (iid).
    Estimate → After estimation → Quantile process draws that plot for a fitted equation.
    """, ("Koenker, R. and Bassett, G. (1978). Regression quantiles. Econometrica 46(1), 33-50. doi:10.2307/1913643",
          "Koenker, R. (2005). Quantile Regression. Cambridge University Press. doi:10.1017/cbo9780511754098",
          "Adrian, T., Boyarchenko, N. and Giannone, D. (2019). Vulnerable growth. American Economic Review 109(4), 1263-1289. doi:10.1257/aer.20161923"),
          ("least-squares",))
add_topic("robust-regression", "Robust regression", """
    A few outlying values of the dependent variable can pull least squares a long way.
    Robust regression (M-estimation) replaces the sum of squared residuals by a sum of
    rho(u / s) that grows more slowly for large residuals: Huber's norm counts them
    linearly; Tukey's bisquare counts residuals beyond its tuning constant not at all.
    The estimates are found by iteratively reweighted least squares from the least-squares
    start, each observation weighted by how far its residual lies out, and the scale s is
    re-estimated each round by the median absolute residual over 0.6745 (the MAD).

    Choose Robust regression (M) as the method in Estimate → Equation; the norm is in
    Method settings, and the tuning constant (1.345 for Huber, 4.685 for the bisquare:
    95% efficient with normal errors; smaller is more robust), a fixed scale and the
    convergence settings under Advanced. Standard errors are Huber's H1, as statsmodels'
    RLM. Robust regression does not protect against outlying regressors (leverage), and
    the bisquare's answer can depend on its least-squares start. fit.extra["robust_weights"]
    lists each observation's final weight: those near zero are the outliers.
    """, ("Huber, P. J. (1964). Robust estimation of a location parameter. Annals of Mathematical Statistics 35(1), 73-101. doi:10.1214/aoms/1177703732",
          "Huber, P. J. (1973). Robust regression: asymptotics, conjectures and Monte Carlo. Annals of Statistics 1(5), 799-821. doi:10.1214/aos/1176342503",
          "Holland, P. W. and Welsch, R. E. (1977). Robust regression using iteratively reweighted least-squares. Communications in Statistics - Theory and Methods 6(9), 813-827. doi:10.1080/03610927708827533"),
          ("least-squares", "quantile-regression"))
add_topic("maximum-likelihood", "Maximum likelihood", """
    Maximum likelihood chooses the parameters that make the observed data most probable
    under the model: logit and probit for 0/1 outcomes, Poisson for counts, Tobit and
    Heckman's model for censored and selected samples, and regressions with ARMA errors
    or GARCH variance. The complementary log-log (family=CLogLog(), "cloglog" in the
    dialog), P(y = 1) = 1 - exp(-exp(x b)), is the 0/1 model for an asymmetric
    response: rare events, or a discrete-time hazard from a proportional-hazards model;
    OrderedCLogLog() is its ordered counterpart, P(y <= j) = 1 - exp(-exp(cut_j - x b))
    (EViews' binary and ordered with d=x). If the model is right the estimates are consistent and, in large
    samples, normal and as precise as any consistent estimator can be.

    Their precision comes from the curvature of the log likelihood at its maximum, the
    information matrix, whose inverse is their covariance. cov chooses how it is
    estimated: classic, the inverse Hessian (second derivatives), right when the
    likelihood is the true one; opg, the outer product of each
    observation's scores (first derivatives), equivalent under the same assumption but
    often worse in small samples; white, the quasi-ML sandwich of the two, still valid when the distribution
    is wrong but the part that matters (a Poisson's mean, a GARCH's variance equation)
    is right. The estimates are then quasi-ML, and only the sandwich can be trusted.

    Three tests compare a model with a restricted one, each chi-squared with as many
    degrees of freedom as restrictions. The likelihood ratio (LR) test fits both and
    doubles the gap in log likelihood; the Wald test fits only the unrestricted model
    and asks whether the restrictions nearly hold; the Lagrange multiplier (LM, score)
    test fits only the restricted one and asks whether the scores of the extra
    parameters are far from zero. They agree in large samples but not always in small
    ones, and Wald depends on how a nonlinear restriction is written.

    The maximum is found numerically from starting values. A parameter is not
    identified when the likelihood is flat in it: collinear regressors, a regressor
    that predicts a 0/1 outcome perfectly (separation: estimates running off to
    infinity), or a parameter that matters only when another is not zero. A singular
    Hessian, huge standard errors or a fit stopped at its iteration limit are the signs.
    A likelihood can have several maxima, so check that other starting values give the
    same estimates and log likelihood.

    Two steps. When one model's prediction is a regressor in another (a fitted count in
    a logit, a first-stage residual in a probit), the second fit's standard errors treat
    that regressor as known and are too small. murphy_topel(first, second, generated)
    gives the second fit Murphy and Topel's covariance, which adds the first model's
    estimation error; the estimates are unchanged.
    """, ("Greene, W. H. (2018). Econometric Analysis, 8th ed., chapter 14, \"Maximum likelihood estimation\". Pearson.",
          "Murphy, K. M. and Topel, R. H. (1985). Estimation and inference in two-step econometric models. Journal of Business and Economic Statistics 3(4), 370-379.",
          "White, H. (1982). Maximum likelihood estimation of misspecified models. Econometrica 50(1), 1-25. doi:10.2307/1912526",
          ("Engle, R. F. (1984). Wald, likelihood ratio, and Lagrange multiplier tests in econometrics. In Griliches, Z. and Intriligator, M. D. (eds.), Handbook of Econometrics, volume 2, chapter 13, 775-826. North-Holland. doi:10.1016/s1573-4412(84)02005-5")))
add_topic("garch", "Volatility models (GARCH)", """
    GARCH models let the variance of shocks change over time: today's variance depends
    on recent squared shocks (ARCH terms) and recent variances (GARCH terms). GJR,
    TARCH, EGARCH and APARCH let negative shocks raise volatility more than positive
    ones; FIGARCH gives volatility long memory. Fat-tailed (t, GED) and skewed error
    distributions are common for financial returns: GARCH(dist="skewt") is Hansen's skewed
    t (eta, its degrees of freedom; lambda, its skewness, negative for a longer left tail)
    and dist="ged" the generalised error distribution (nu, 2 for the normal, below 2 for
    fat tails), each of variance 1 and estimated with the rest, with ARMA errors too.
    """, ("Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. Journal of Econometrics 31(3), 307-327. doi:10.1016/0304-4076(86)90063-1",
          ("Glosten, L. R., Jagannathan, R. and Runkle, D. E. (1993). On the relation between the expected value and the volatility of the nominal excess return on stocks. Journal of Finance 48(5), 1779-1801. doi:10.1111/j.1540-6261.1993.tb05128.x"),
          ("Nelson, D. B. (1991). Conditional heteroskedasticity in asset returns: a new approach. Econometrica 59(2), 347-370. doi:10.2307/2938260"),
          "Hansen, B. E. (1994). Autoregressive conditional density estimation. International Economic Review 35(3), 705-730. doi:10.2307/2527081"), ("maximum-likelihood",))
add_topic("trend-cycle-filters", "Trend-cycle filters", """
    Filters split a series into a slow-moving trend and a cycle. The HP filter penalises
    changes in the trend's growth (lambda sets the smoothness); band-pass filters
    (Baxter-King, Christiano-Fitzgerald) keep cycles between two lengths; Hamilton's
    filter uses the error in a two-year-ahead regression forecast. Two-sided filters
    revise the end of the sample as data arrive; one-sided versions use only the past.
    """, (("Hodrick, R. J. and Prescott, E. C. (1997). Postwar U.S. business cycles: an empirical investigation. Journal of Money, Credit and Banking 29(1), 1-16. doi:10.2307/2953682"),
          "Hamilton, J. D. (2018). Why you should never use the Hodrick-Prescott filter. Review of Economics and Statistics 100(5), 831-843. doi:10.1162/rest_a_00706",
          "Christiano, L. and Fitzgerald, T. (2003). The band pass filter. International Economic Review 44(2), 435-465. doi:10.1111/1468-2354.t01-1-00076"))
add_topic("business-cycle-dating", "Business-cycle dating", """
    Business-cycle dating finds the peaks and troughs of a series: when its
    recessions began and ended. Data → Statistics → Date business cycles…
    (date_cycles(data, series) in code) dates any series with the rules the NBER's
    dating was first automated with, and measures the phases between the turning
    points. A recession runs from the period after a peak through the trough, as the
    NBER dates are shaded (pymetrix.recessions has the NBER's and the CEPR's).

    Classical and growth cycles. Dating the level of a series (100*log of real GDP)
    gives the classical cycle: recessions are absolute declines. Dating its deviation
    from trend gives the growth cycle: slowdowns below trend count too, so there are
    more of them. Give the gap from a trend-cycle filter as the series, or detrend=HP()
    (or "hp", "hamilton", "baxter_king", "christiano_fitzgerald") to filter it first.

    Quarterly data: BBQ. Harding and Pagan's (2002) quarterly version of Bry and
    Boschan's procedure takes as candidates the local peaks (higher than the k = 2
    quarters on either side) and troughs (lower), and then censors them, repeating
    until nothing changes: peaks and troughs alternate (of two peaks in a row the
    higher is kept, of two troughs the lower); a peak must be higher than the troughs
    next to it; no turning point within 2 quarters of the ends, and the first or last
    one is dropped if a value nearer the end is beyond it (above a peak, below a
    trough); a cycle,
    peak to peak or trough to trough, lasts at least 5 quarters (of a shorter one the
    lower peak or higher trough goes, the shortest first); and a phase, peak to trough
    or trough to peak, lasts at least 2 quarters (of a shorter one the turning point
    that ends it goes, and alternation keeps the more extreme of its neighbours).

    Monthly data: Bry and Boschan (1971). Values more than 3.5 standard deviations
    from a 15-term Spencer curve are replaced by the curve. Turning points are found in
    a centred 12-month moving average (higher or lower than the 5 months on either
    side) and alternated; each is moved to the extreme of the Spencer curve within 5
    months, and cycles shorter than 15 months are removed; then to the extreme of a
    short moving average, of 3 to 6 months by the months for cyclical dominance,
    within 5 months; then to the extreme of the series itself within 4 months (or the
    short average's span, if longer). Finally turning points within 6 months of the
    ends, cycles shorter than 15 months and phases shorter than 5 months are removed.
    The curves are extended past the ends by the average of the four end values, a
    choice of pymetrix's. method="bbq" with k=5, min_phase=5 and min_cycle=15 applies
    the monthly rules to the series directly. Every rule can be changed: k, min_phase,
    min_cycle, ends; for annual data BBQ uses k = 1, phases of a year and cycles of two.

    The statistics (Harding and Pagan 2002), for each complete phase: its duration in
    periods; its amplitude, the change from its first turning point to its last (per
    cent, for 100*log of a series); the cumulative movement, the area between the path
    and the starting level by the trapezoidal rule (the output lost in a recession); the
    triangle approximation, amplitude times duration over 2; the excess, the cumulative
    movement less the triangle per period, positive when the movement was fastest early
    in the phase (a recession that starts sharply, an expansion that starts with a
    rebound); and the steepness, amplitude over duration. The summary averages them for
    expansions and recessions; incomplete phases at the ends are left out.

    Phases and concordance. dating.phases is 1 in recession and 0 in expansion (before
    the first turning point, the phase leading into it; after the last, the phase it
    begins), a series to shade a graph with or to use as the events of early-warning
    signals. concordance(dating1, dating2) is Harding and Pagan's concordance index, the
    share of periods two cycles are in the same phase. Two unrelated cycles that are in
    expansion most of the time agree most of the time, so the index is tested: Harding
    and Pagan (2006) test that the phases are uncorrelated with the t-statistic of the
    slope in the regression of one phase series on the other, with Newey-West (HAC)
    standard errors, since phases persist. In a panel each entity is dated on its own,
    and dating.concordance() gives the index of each pair of entities.

    Dating is not forecasting: turning points near the end of the data are provisional,
    since later data can show that a decline went on or was reversed, and the rule for
    the ends holds back a turning point until enough periods follow it.
    """, ("Bry, G. and Boschan, C. (1971). Cyclical Analysis of Time Series: Selected Procedures and Computer Programs. NBER Technical "
          "Paper 20. National Bureau of Economic Research.",
          "Harding, D. and Pagan, A. (2002). Dissecting the cycle: a methodological investigation. Journal of Monetary Economics 49(2), "
          "365-381.",
          "Harding, D. and Pagan, A. (2006). Synchronization of cycles. Journal of Econometrics 132(1), 59-79."),
          ("trend-cycle-filters", "early-warning-signals", "markov-switching"))
add_topic("seasonal-adjustment", "Seasonal adjustment and calendar effects", """
    Monthly and quarterly data move with the seasons: retail sales rise before
    Christmas, construction slows in winter, tourism peaks in the dry season. Seasonal
    adjustment removes the regular within-year pattern so that underlying movements can
    be seen and compared from one period to the next.

    STL (seasonal-trend decomposition by LOESS) fits the seasonal pattern with local
    regressions, letting it change slowly; a longer seasonal smoother keeps it more
    stable, and the robust option stops outliers from distorting it. X-13ARIMA-SEATS,
    the US Census Bureau's program used by most statistical offices, first fits an ARIMA
    model (extending the series with forecasts, correcting outliers and, if asked,
    trading-day and Easter effects), then applies the X-11 moving-average filters
    (multiplicative, additive, pseudo-additive or log-additive; filters chosen by X-13 or
    set) or SEATS, which derives the filters from the ARIMA model itself. TRAMO-SEATS,
    from the Bank of Spain and the standard in Europe, does the same with TRAMO's model:
    here as Eurostat's JDemetra+ computes it, from its predefined specifications (RSA0, the
    airline model in levels, to RSAfull, with an automatic model, outliers, trading days
    and Easter), which any setting can change. The
    classical decomposition takes a centred moving average as the trend and averages
    each season's deviation from it, so its seasonal pattern never changes.

    Multiplicative adjustment, used for positive series, treats the seasonal effect as
    a percentage (a factor around 1); additive adjustment treats it as an amount. Months
    differ in their numbers of each weekday, and Easter moves between March and April:
    calendar regressors capture these effects, in regressions or in X-13.

    In an equation, seasonal() adds seasonal dummies: one 0/1 regressor per quarter of
    quarterly data or month of monthly data, leaving out the first when the equation has
    a constant (named seasonal[Q2], seasonal[Q3], ...; with - 1 every season has one).
    C(quarter) and C(month) do the same with the quarter or month taken from the dates.
    C(g, base="b") leaves out the level b instead of the first, as R's relevel and
    patsy's Treatment(reference="b"): the fit is the same, the coefficients are each
    level's difference from b.
    The dummies follow each observation's period, whatever the sample's start; a Wald
    test of them all being zero (seasonal[Q2] = 0, seasonal[Q3] = 0, seasonal[Q4] = 0)
    tests for deterministic seasonality.

    Adjusted series are revised as new data arrive, because two-sided filters use
    observations on both sides; this is why adjusted series here are derived series,
    recomputed when the original changes.
    """, ("Cleveland, R. B., Cleveland, W. S., McRae, J. E. and Terpenning, I. (1990). STL: a seasonal-trend decomposition procedure based on loess. Journal of Official Statistics 6.",
          "Findley, D. F., Monsell, B. C., Bell, W. R., Otto, M. C. and Chen, B.-C. (1998). New capabilities and methods of the X-12-ARIMA seasonal-adjustment program. Journal of Business and Economic Statistics 16(2), 127-152. doi:10.1080/07350015.1998.10524743",
          "US Census Bureau (2017). X-13ARIMA-SEATS Reference Manual, version 1.1.",
          "Ladiray, D. and Quenneville, B. (2001). Seasonal Adjustment with the X-11 Method. Springer. doi:10.1007/978-1-4613-0175-2",
          "Gómez, V. and Maravall, A. (1996). Programs TRAMO and SEATS: instructions for the user (beta version: September 1996). Banco de España working paper 9628.",
          "Eurostat (2015). ESS Guidelines on Seasonal Adjustment."),
          ("trend-cycle-filters", "derived-series"))
add_topic("forecast-workflow", "The forecast workflow", """
    A forecast is rarely one model's output. A forecasting round combines models,
    judgement and a story, is published, and is later compared with what happened.

    A forecast round records the paths of each variable with when they were made, the
    last period of data used, notes, and every judgemental adjustment: which period was
    changed, from what, to what, and why. The paths before judgement are kept, so the
    effect of judgement can be measured. A forecast store keeps every round, so rounds
    can be compared (the revisions between them) and evaluated: the errors of past
    rounds by horizon are a real-time track record. A fan chart shows the central path
    with bands that widen with uncertainty. A round keeps the forecast's intervals and
    how they were made: a normal forecast's come from its standard errors, at 30, 60 and
    90 per cent; a simulated, Bayesian or bounded forecast's are its own quantiles (a
    range on the policy rate keeps the band inside the range), and the fan draws them at
    the coverage they were made at. A band at another coverage is then a normal
    approximation, which the chart's footnote names, cut at any range the forecast was
    conditioned on. Rounds saved before the intervals were kept have normal bands, and
    say so. Judgement recentres the fan chart on the adjusted path. Its width still
    comes from the model's forecast: an adjustment moves both edges of each band (and
    the quantiles) by the same amount, and adds no uncertainty of its own.

    decompose_revision(before, after, evaluate=run, groups={"data": [...], "assumptions":
    [...]}) splits the revision between two rounds into what each group of inputs
    contributed: the groups are replaced one at a time in order, and each mixture is
    rerun. shapley=True averages each group's contribution over every order. A mixture
    that feasible= refuses, or that fails, leaves the Shapley values that need it
    missing (every order passes through it), and the result's flags and provenance name
    the subset and the reason.

    Judgement does not recondition the model. A round's conditions are those of the
    model forecast before judgement; an adjustment that moves a conditioned value (the
    policy rate fixed at 2.2, adjusted to 2.7) overrides the condition in the issued
    path, and the round's paths, conditions and judgement say so, with the standard
    error it keeps from the condition (zero for a fixed value). To condition on the new
    value, rerun the conditional forecast.

    A dynamic forecast from an equation with a lag of its own target feeds on its earlier
    forecasts, so its uncertainty compounds. Where the equation is linear in those lags
    (c ~ c[-1] + y) the standard errors are exact for normal shocks: each shock passes
    through the lags with the weights of the lag polynomial, and the coefficients'
    uncertainty is carried along the path (the delta method). Where it is not (dlog(c) on
    its own lag, for the level of c) the equation is simulated many times with drawn
    errors and coefficients, and the interval is the draws' quantiles. Equations with
    categories (C()) or fixed effects (fe()) forecast with the levels and effects they
    were estimated with; a category they never saw cannot be forecast.

    A backtest asks how a model would have forecast in the past: re-estimate it on the
    data up to each origin, forecast ahead, and compare with what happened. With
    vintages, the data as they were at each origin, the evaluation is real-time; with
    revised data, it flatters. The Diebold-Mariano test asks whether two forecasts'
    accuracy differs by more than chance, allowing for the correlation of multi-step
    errors; the Harvey-Leybourne-Newbold correction improves it in small samples.
    """, ("Diebold, F. X. and Mariano, R. S. (1995). Comparing predictive accuracy. Journal of Business and Economic Statistics 13(3), 253-263. doi:10.1080/07350015.1995.10524599",
          "Harvey, D., Leybourne, S. and Newbold, P. (1997). Testing the equality of prediction mean squared errors. International Journal of Forecasting 13(2), 281-291. doi:10.1016/s0169-2070(96)00719-4",
          "Britton, E., Fisher, P. and Whitley, J. (1998). The Inflation Report projections: understanding the fan chart. Bank of England Quarterly Bulletin.",
          "Croushore, D. and Stark, T. (2001). A real-time data set for macroeconomists. Journal of Econometrics 105(1), 111-130. doi:10.1016/s0304-4076(01)00072-0"),
          ("var", "bayesian-var", "model-solution", "fan-charts"))
add_topic("fan-charts", "Fan charts and the balance of risks", """
    A central bank's fan chart says more than its central projection: how uncertain it is, and on which side the
    risks lie. The Bank of England's (and the Riksbank's and Norges Bank's) is built from a two-piece normal in each
    period: the left half of a normal with standard deviation sigma1 joined at the mode to the right half of one with
    sigma2. The mode is the projection, the single most likely value. When sigma2 exceeds sigma1 more probability lies
    above the mode than below it (it is sigma2 / (sigma1 + sigma2)): the risks are to the upside, and the mean, mu +
    sqrt(2 / pi) (sigma2 - sigma1), lies above the mode. Everything about the distribution is in closed form: the
    density, the distribution function, the quantiles, the variance (1 - 2 / pi) (sigma2 - sigma1)^2 + sigma1 sigma2.

    The Bank states each period's distribution by three numbers: the mode, the uncertainty sigma (the standard
    deviation there would be without skew; sigma1 = sigma / sqrt(1 + gamma) and sigma2 = sigma / sqrt(1 - gamma)) and
    the skew, the balance of risks, which it reports as the mean less the mode. fan_chart takes a forecast path as the
    modes, the uncertainty given or from past forecast errors (a backtest's root mean squared error at each horizon,
    as the Bank starts from its own record), and the skew as judgement, period by period; skew_measure="gamma" takes
    gamma instead.

    The chart has nine bands of 10%, the darkest holding the mode and 90% in all. As the Bank draws them, each band is
    the narrowest interval with its probability: its two ends have the same density, so under skew the tails outside
    it are unequal. Bands between equal-tailed quantiles (bands="equal-tailed") have the same probability in each tail
    instead, as fans made from percentiles do; the two agree without skew. The probabilities of being above or below a
    level (inflation above 3%) come from the distribution function, and the density of each period can be scored
    against what happened: the log score, the probability integral transform and the CRPS, all in closed form.
    """, ("Britton, E., Fisher, P. and Whitley, J. (1998). The Inflation Report projections: understanding the fan chart. Bank of England Quarterly Bulletin.",
          "John, S. (1982). The three-parameter two-piece normal family of distributions and its fitting. Communications in Statistics - Theory and Methods 11(8), 879-885.",
          "Wallis, K. F. (1999). Asymmetric density forecasts of inflation and the Bank of England's fan chart. National Institute Economic Review 167, 106-112.",
          "Wallis, K. F. (2004). An assessment of Bank of England and National Institute inflation forecast uncertainties. National Institute Economic Review 189, 64-71."),
          ("forecast-workflow", "at-risk"))
add_topic("reverse-stress", "Reverse stress tests and feedback", """
    A stress test asks what an adverse scenario does; a reverse stress test asks which scenario does a given amount
    of harm. reverse_stress(evaluate, threshold=-5, instruments=["gdp", "rates"]) takes any model as a function from
    shocks by name to one outcome (a loss, a capital ratio, growth at risk) and finds the least severe shocks with which
    the outcome reaches the threshold: at most it (side="below"), at least it ("above") or equal to it ("equal"), within
    bounds={"rates": (0, 3)}. Severity is the weighted sum of squared moves from the baseline (metric="norm",
    weights=), the moves' Mahalanobis distance under a covariance (metric="mahalanobis", the plausibility measure of
    Breuer and others), or a function of your own. A severity ranks scenarios; it is not the probability of the
    adverse outcome, and nothing here reports one.

    The search is local. Each start (the baseline, then random points within the bounds with starts=8, or starting
    shocks you list) is solved by sequential quadratic programming; the least severe solution that reaches the target
    is reported, with every start's result in starts_table, and the summary says how many starts found it and that
    it is not shown to be the global optimum. binding names the bounds the solution sits on. When no start reaches the
    target, the outcome is pushed as far towards it as the bounds allow: if it still falls short, the status is
    "unreachable", with the closest outcome found; if that push fails (the outcome is not a finite number, the
    optimiser does not converge), the status is "failed", a numerical problem rather than a finding.

    Second-round effects that another model supplies (a bank's losses cutting credit, cutting growth, raising
    losses) are a fixed point: iterate_feedback(step, initial, damping=0.5, tol=1e-8, max_iter=200) repeats
    x = (1 - damping) step(x) + damping x until the largest change is below tol, keeping the change at each round in
    trace. A run that reaches max_iter, or whose state stops being finite, is marked not converged and keeps the
    state it reached. feedback=False gives the first round only, step(initial). An evaluate that runs the
    iteration inside it gives the baseline and the stressed outcome by the same rule: reverse_stress evaluates the
    baseline with the same function. Rules particular to an institution (which losses feed back, and how) stay in the
    step you write.
    """, ("Breuer, T., Jandacka, M., Rheinberger, K. and Summer, M. (2009). How to find plausible, severe, and useful stress scenarios. International Journal of Central Banking 5(3), 205-224.",
          "Kraft, D. (1988). A software package for sequential quadratic programming. DFVLR-FB 88-28, Deutsche Forschungs- und Versuchsanstalt fur Luft- und Raumfahrt."),
          ("at-risk", "fan-charts"))
add_topic("tail-model-evaluation", "Tail forecasts on a panel against simpler baselines", """
    Whether a tail model earns its place is a forecasting question: does it beat a simpler one from origins where only
    the past was known? evaluate_tail_models(data, "g", ["fci"], origins=("2004Q1", "2018Q4"), horizons=(1, 4),
    level=0.05, penalties=(1, 10)) answers it for a panel. At each origin and horizon it fits, on the targets known by
    then, the historical quantile (each country's past outcomes), the pooled historical quantile, a quantile regression
    per country and the pooled regression with a fixed effect per country (no penalty, then each penalty: the pooling
    strength, an L1 penalty on the fixed effects), and forecasts each country's quantile. release_lags={"c7": 1}
    makes a country that publishes late condition on its data of that many periods before; a country with fewer than
    min_obs past targets, no outcome or a missing regressor is left out of that cell and counted by reason in
    exclusions, so that every model is scored on the same cells.

    losses() gives each model's mean quantile (pinball) loss and its difference from the reference (reference=, the
    historical quantile by default) with a 90% band from a moving-block bootstrap of the origins, which keeps every
    country of an origin together; decision() says a model "improves" only when the whole band is below zero, and
    otherwise keeps the reference. coverage() gives hit rates with Kupiec's test, by_entity() the losses country by
    country, pooling() the country and pooled models side by side, and joint(model) how often at least k countries
    breached together, against what independent breaches would give.

    A set of marginal tail quantiles is not a joint scenario: two series at their 5% quantiles together can be far
    rarer, or far less rare, than 5%. joint_tail_frequencies(draws, {"gdp": -2, "credit": -5}) counts, in joint draws
    of several variables (a simulation's paths, a scenario density's draws), how often each breaches its threshold,
    how often all do, and the product of the marginal frequencies for comparison; levels={"gdp": 0.05} uses each
    series' own quantile instead.
    """, ("Koenker, R. (2004). Quantile regression for longitudinal data. Journal of Multivariate Analysis 91(1), 74-89.",
          "Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk measurement models. Journal of Derivatives 3(2), 73-84.",
          "Kunsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. Annals of Statistics 17(3), 1217-1241."),
          ("at-risk", "density-evaluation", "reverse-stress"))
add_topic("density-evaluation", "Evaluating density forecasts", """
    A density forecast says how likely each outcome is, not just which is most likely.
    Judging it needs a backtest (Forecast → Evaluate → Backtest…) of a model whose
    forecasts have a distribution: standard errors, simulated draws, a pool of models,
    an at-risk model's fitted distribution or a quantile bridge's skewed t. Two
    questions follow: is the density calibrated, and is it sharp where it matters?

    **Calibration.** The probability integral transform (PIT) of each forecast is the
    probability it gave to a value at or below what happened. If the densities are
    right, PITs are uniform: a tenth fall in each tenth of (0, 1). The PIT histogram
    (the backtest's PIT tab, `plot_pit`) shows them with a shaded 90% band for each
    bin: a hump says the densities are too wide, a U too narrow, a slope a biased
    forecast. About one bin in ten falls outside a 90% band by chance.

    **Density calibration tests…** gives p-values of five tests by variable and
    horizon (`Backtest.density_calibration`): Pearson's chi-squared on the bins;
    Rossi and Sekhposyan's (2019) Kolmogorov–Smirnov and Cramér–von Mises tests of the
    PITs' distribution, over the whole unit interval or one part of it (the lower tail
    asks whether bad outcomes come as often as forecast); Knüppel's (2015) test of the
    first four raw moments of the standardised PITs, sqrt(12)(PIT − 1/2), against 0, 1,
    0 and 9/5; and Berkowitz's likelihood-ratio test. Forecasts h steps ahead overlap, so
    their PITs are correlated even when the model is right. Rossi and Sekhposyan's
    critical values then come from a block multiplier bootstrap, and Knüppel's
    covariance allows for h − 1 lags and more. The chi-squared and Berkowitz tests
    assume independence and overstate the evidence beyond one step.

    With the few dozen forecasts of a macro backtest these tests have little power.
    pymetrix's Monte Carlo on calibrated forecasts with overlapping errors (5% tests)
    gives these rejection rates. Knüppel's four-moment test: 11% (52 forecasts) and 8%
    (100) one step ahead; conservative four steps ahead (0–5% for 52 to 100 forecasts,
    9% for 200). Rossi and Sekhposyan's bootstrap four steps ahead: 10–16% for 52 to 200
    forecasts, and about 5% one step ahead with the asymptotic critical values. Read a
    p-value near 0.05 beyond one step as weak evidence.

    **Scores that weight the tails.** The CRPS scores the whole density. Gneiting and
    Ranjan (2011) write it as twice the average quantile score over all levels tau,
    and weight the levels: (1 − tau)² for the lower tail, tau² for the upper,
    tau(1 − tau) for the centre and (2 tau − 1)² for both tails (`weighted_accuracy`,
    the Weighted CRPS tab). A threshold weight scores only outcomes below (or above) a
    value, such as zero growth. That is the CRPS of the forecast and the outcome, both
    censored at the threshold. Comparing two models on a weighted score (Compare
    backtests…, loss "crps left") tests which forecasts the tail better.
    Lower scores are better, in the variable's units.

    In Python the tests are also functions of any PITs: `pymetrix.stats.knuppel`,
    `rossi_sekhposyan`, `pit_uniformity`, `pit_histogram`, and the weighted scores are
    `crps_normal(y, mean, sd, weight="left")`, `crps_sample(y, draws, threshold=0.0)`,
    `crps_mixture(...)` and `crps_quantiles(y, quantiles)`.
    """, ("Gneiting, T. and Ranjan, R. (2011). Comparing density forecasts using threshold- and quantile-weighted scoring rules. Journal of Business and Economic Statistics 29(3), 411-422.",
          "Knüppel, M. (2015). Evaluating the calibration of multi-step-ahead density forecasts using raw moments. Journal of Business and Economic Statistics 33(2), 270-281.",
          "Rossi, B. and Sekhposyan, T. (2019). Alternative tests for correct specification of conditional predictive densities. Journal of Econometrics 208(2), 638-657.",
          "Berkowitz, J. (2001). Testing density forecasts, with applications to risk management. Journal of Business and Economic Statistics 19(4), 465-474.",
          "Czado, C., Gneiting, T. and Held, L. (2009). Predictive model assessment for count data. Biometrics 65(4), 1254-1261.",
          "Diebold, F. X., Gunther, T. A. and Tay, A. S. (1998). Evaluating density forecasts with applications to financial risk management. International Economic Review 39(4), 863-883."),
          ("forecast-workflow", "at-risk"))
add_topic("reports", "Reports", """
    A report collects results for others to read: headings and text, tables and
    figures, in Excel, Word or HTML. Each result adds the tables and graph its window
    shows: by default its summary and graph (a forecast round's paths and graph with
    its judgement, reasons and all, and its conditions), or chosen tabs, or all of them. Excel puts
    each table on its own sheet, with a contents sheet linking to them, and keeps the
    numbers as numbers, so they can be reused. Word and HTML follow the report's order,
    with numbered tables and figures.

    An appendix lists where every number came from: the data vintages (when each
    series was released), the sample, the method and the version of pymetrix. A reader
    can then tell whether two reports used the same data, and reproduce either.
    """, (), ("forecast-workflow",))
add_topic("report-a-problem", "Report a problem", """
    **Help → Report a problem…** makes a
    report file (a zip) for the maintainers, to email to feedback@pymetrix.org. It goes
    only by an email you send yourself: nothing is sent by pymetrix. The dialog saves
    the file, opens your email program with the address, subject and description filled
    in, and asks you to attach the file (an email link cannot attach one); **Save only**
    just saves it. **Show in folder** finds it.

    **You choose what goes in**, and see every file before it is saved:

    - Screenshots of pymetrix's own windows (never the rest of the screen). They may
      show numbers from your data: untick them if that matters.
    - The session's script (`session.py`) and its recent steps, with their status,
      warnings and errors (`history.json`). The code may hold file paths and formulas.
    - Versions and system information: pymetrix and its plugins, Python, NumPy,
      pandas, SciPy, statsmodels, PySide6, the operating system and the screens.
    - **Off unless you tick them:** the data (the datasets' values, as Parquet), the
      project file (.pymx), each with its size shown, and the Usage summary (below).

    **What is taken out:** your home folder becomes `~` and your login name `<user>`
    in every text part (script, history, traceback, versions, description). A project
    whose assistant setting allows only metadata to leave the computer keeps its code,
    data, project file and screenshots out: its steps are listed by dialog only.
    Nothing else is collected: no files outside pymetrix, no other programs' windows.

    **When something goes wrong:** an error pymetrix did not expect offers the dialog
    with its traceback filled in (also from a failed step's message, **Report a
    problem…**), and after a hard crash the next start offers a report on it.

    **Usage summary.** The app counts, on this computer only, how often you use each
    command and dialog (by its ID, such as `pymetrix:fit_equation`, plugins' too): how
    often it succeeded, failed (by the error's type only, such as `SpecificationError`)
    or was cancelled, and how long it took; also the sessions, the pymetrix versions and
    plugins, the first and last day used (dates only), the data frequencies (Q, M) and
    the kinds of window opened. It never records names of series, datasets, objects or
    files, values, formulas, paths, messages or anything typed, and pymetrix never sends
    it: it goes in a report only if you tick **Usage summary** (`usage.json`), and you
    send that email yourself. It is kept in `usage.json` in the pymetrix folder
    (`~/.pymetrix`, or `$PYMETRIX_HOME`). **Help → Usage summary…** shows it as a table,
    **Clear** forgets it, and **Count usage** switches counting off (kept for the next
    start). Python and scripts count nothing unless asked: `pymetrix.count_usage(True)`
    starts, `pymetrix.count_usage(False)` stops, `pymetrix.usage_summary()` returns the
    counts and `pymetrix.clear_usage()` forgets them; none is a step of the session.
    The environment variable `PYMETRIX_USAGE=0` keeps the app from counting too.

    From code: `pymetrix.report_problem(session, "what happened", include={"script",
    "environment"})` writes the same file and returns its path; it is not a step of
    the session. The zip holds `README.md`, `report.json`, `session.py`,
    `history.json`, `screenshots/`, and when chosen `data/`, `project.pymx` and
    `usage.json`; `crash.txt` with an error.
    """, (), ("programs-and-projects",))
add_topic("check-for-updates", "Checking for a newer version", """
    Once a day, when it opens, the desktop app asks pypi.org whether a newer pymetrix,
    or a newer release of an installed plugin (a package named `pymetrix-...`), is out.
    It asks in the background, so the app never waits for it, and the answer is kept
    for the rest of the day. **Nothing about you is sent:** only the plain request for
    each package's page (`https://pypi.org/pypi/pymetrix/json`), with no identifier.
    If PyPI cannot be reached (offline, behind a proxy), nothing is said. The first
    time it runs, a line at the top of the window says so.

    **When there is a newer version,** a bar at the top of the workspace names it and
    the version you have, and any plugin with a newer release too:

    - **What's new** shows that version's release notes (its section of the
      changelog, from the release on GitHub).
    - **Install and restart** closes the app (asking about unsaved work first, as on
      closing), installs the new version with pip for the Python the app runs on
      (`python -m pip install --upgrade pymetrix==... pymetrix-...==...`), and starts
      the app again with the project that was open. A window shows pip's output on
      Windows. If it does not complete, the app starts as it was and the bar shows the
      error, with **Details…** and **Copy command** to run it yourself.
    - Installed from a clone of the repository (`pip install -e`), the button is
      **Pull the latest code** instead: `git pull --ff-only` on the checked-out branch,
      as `pymetrix-gui --latest` does, then `pip install -e` again for a package whose
      `pyproject.toml` the pull changed.
    - In a conda environment, a folder your account cannot write to, or an install
      the app does not recognise, nothing is run: **How to update…** shows the command
      to copy.
    - **Not now** hides the bar; that version is not mentioned again, a newer one is.

    **Help → Check for updates…** asks at once, whatever was kept, and says what it
    found: up to date, a newer version (in the bar), or why PyPI could not be asked.

    **Switching it off:** untick **Check for a newer version on opening** in **Edit →
    Preferences…**, or set the environment variable `PYMETRIX_NO_UPDATE_CHECK=1` (for a
    classroom or a locked-down computer); Help → Check for updates… still works.
    """, (), ("report-a-problem",))
add_topic("programs-and-projects", "Reading and writing projects from programs", """
    Every step of a session is a call of a public function: its stable ID, its arguments
    (settings written out in full, datasets and results by name) and the name its result
    is kept under. Another program can build such calls (make_call), run them in a
    session (Session.run), or record a slow one without running it
    (Session.add(cmd, deferred=True): listed as not computed until Compute runs it,
    against the objects it uses as they were where it stands in the history), and
    save the project for the app to open. It can keep its own files in the project
    (session.attachments), and read a project's steps, as calls, without opening it.

    A saved result (File → Save result…) keeps the call that made it in its provenance,
    so Call(**provenance["call"]).invoke({"data": data}) makes it again from the same
    data. Each result's provenance, each save of a project and each saved result also
    record the pymetrix commit beside the version, when pymetrix runs from a checkout of
    its source, and whether the code differed from that commit.

    Two sessions, windows, processes or people may have the same project open. A
    session remembers the revision of its file (the SHA-256 of its bytes) as it opened
    or last saved it, and save_project checks that the file is still that revision,
    under a short lock (a .<name>.lock file beside the project, created exclusively and
    taken over if a crashed process left it). If another session saved the file since,
    the save is refused with ProjectChangedOnDisk (pymetrix.errors) and the file is left
    byte for byte as it was; the session keeps its unsaved work. Save to another file,
    open the file again, or pass overwrite=True to replace it regardless. In the app,
    File → Save project says "This workfile changed on disk." and offers Save a copy…
    and Reopen the latest version… (which asks first about the unsaved changes).
    Nothing is merged. A save that is refused, or fails, after observers were told of it
    ("saving") puts the session's attachments back as they were, so a plugin's record
    of the save (a Lab Book's "saved" entry) is taken back too. A new project, a save to
    another file, a file deleted since, and autosave copies are saved without the check.

    Before opening a project, a program can ask what it needs and what this installation
    has. `pymetrix.inspect_project(path)` reads only the project's manifest and step
    list, runs nothing, and reports each step as ok, migrated, needing a missing or
    disabled plugin, removed (with what to use instead) or newer than this pymetrix, and
    the plugins it was saved with against those installed. `pymetrix.capabilities()`
    describes the installation as plain data (JSON-ready): the pymetrix and extension
    API versions, the plugins with their versions and status, and the model and
    estimation families with whether each can be exchanged.

    These names (Call, make_call, the codec's encode and decode, Session.attachments) are
    a public interface, provisional before version 1.0: documented and tested as public,
    but still free to change before 1.0. The user guide's section "Reading and writing
    projects from programs" has examples.
    """, (), ("reports",))
add_topic("temporal-disaggregation", "Temporal disaggregation", """
    National accounts are often annual, while the decisions they inform are quarterly or
    monthly. Temporal disaggregation builds a high-frequency series that adds up to the
    low-frequency data (sums of flows, averages of rates and indices, first or last
    values of stocks) and moves like related high-frequency indicators.

    Chow and Lin regress the low-frequency series on the indicators, aggregated, by
    generalised least squares, assuming the high-frequency residual follows an AR(1);
    the low-frequency residuals are then spread over the high-frequency periods in the
    way that AR(1) implies. Rho is chosen by maximum likelihood, or by minimising the
    GLS-weighted residual sum of squares of the low-frequency regression (chow-lin-minrss,
    R tempdisagg's chow-lin-minrss-ecotrim; litterman-minrss likewise); both are checked
    against tempdisagg's output, and minimum RSS needs exact constraints (no soft=) unless
    rho is fixed. Fernández assumes a random
    walk residual, which suits indicators that are not cointegrated with the target.
    Litterman's residual is a random walk whose steps follow an AR(1); with rho at zero it
    is Fernández. Rho, for Chow-Lin and Litterman, is searched between 0 and 0.999 (as in
    R's tempdisagg); widen the range (-0.999, 0.999) to allow negative values. An estimate
    at an end of the range is noted in the summary: often a sign that the data say little
    about rho. Denton (in Cholette's form) moves a preliminary series, the indicator or a
    constant, as little as possible in first differences (proportional or additive) to meet
    the totals: no regression, just benchmarking, so one low-frequency total is enough (the
    regression methods need three). In second differences it keeps the adjustment's growth
    steady rather than its level. In seasonal differences (lag 4 or 12) it
    keeps the indicator's seasonal pattern, with a light weight on first differences to pin
    what seasonal differences leave free. Where the indicators continue past the last year,
    the regression methods extrapolate, giving early estimates for the current year. The
    series is written into the data with those quarters flagged as forecasts and the others
    as estimated; the result's Diagnostics compare each year with the indicator's sum.

    Cholette-Dagum benchmarking (the IMF Quarterly National Accounts Manual's
    recommendation for extrapolation) first corrects the indicator's bias, by default
    multiplying it by the historical benchmark-to-indicator ratio (the sum of the annual
    data over the indicator's), then treats the difference from the target as an AR(1)
    error with rho, proportional to the indicator (lambda 1) or additive (lambda 0). The
    benchmarked series is the generalised least squares one; past the last year the
    error dies away at the rate rho, so the extrapolation drifts back towards the
    bias-corrected indicator rather than carrying the last ratio forever, as Denton does.
    Rho 0.84 (the default for quarterly data) leaves half of the last quarter's error
    after a year; the Manual suggests 0.71 to 0.93. Near 1 the result approaches Denton's.

    The conversion follows the annual series' measure unless it is given: flows and counts
    add up, stocks are the last value, rates, indices and ratios the average. A series with
    no measure is summed, and the result's provenance records which rule applied. The
    dialog writes its choice (sum by default) into the script.

    An aggregation matrix replaces the conversion when the totals are not all of one kind:
    calendar-year and fiscal-year totals together, overlapping or not, or quarters for the
    latest year. Each row says which high-frequency periods a low-frequency value adds up
    (the weights), and the result meets every value exactly; a value that is missing drops
    its row. Soft constraints let the series miss the totals by about a given standard
    deviation, for totals known to be rough or to be revised: the regression methods treat
    it as measurement error, Denton as a penalty. Very small, it is the exact result; very
    large, the series follows the indicator alone.

    Components disaggregated one by one (consumption, investment, government) need not add
    up to the total disaggregated on its own. Data → Transform → Reconcile components…
    moves them as little as possible, each keeping its own annual totals, so that they add
    up every quarter; components known well can be held fixed. Least squares moves each
    value in proportion to its size; relative least squares moves each by about the same
    percentage (the IMF QNA Manual's balancing step, after benchmarking each component by
    Denton; components with zeros are refused); weighted least squares gives each component a share of
    every gap set by its weight, whatever its level or sign (imports, entered as negative
    values, move as any other component). Its summary gives the size of each component's
    adjustment.

    The regression methods and Cholette-Dagum give intervals for each quarter
    (fit.intervals(0.9, parameters=True)) and simulated histories that each meet the annual
    values (fit.draws(1000, seed=1)), to carry the uncertainty of a disaggregated series into
    what is done with it. Rho is taken as known. Denton, a smoothing rule, has none.

    In code, Constraints.from_identities reconciles any linear identities among series (gdp =
    cons + inv + gov + x - m, inv = gfcf + stocks) with their annual values, each row hard or
    soft (met to about a standard deviation), and reconcile(..., covariance=) uses the series'
    error covariance instead of a criterion: the conditional mean given the constraints, with
    its conditional covariance. Chain-linked volumes do not add up, so an identity adding them
    is refused. Given the components' fits as the covariance (covariance=fits), each
    component is reconciled with what its own disaggregation knows: the most uncertain
    quarters move most, and the annual values hold without being imposed again.

    Bounds keep reconciled values within limits: reconcile(..., bounds={"imports": (0, None)})
    (or one (lower, upper) for all series; by period with a series). Nothing is bounded
    unless asked: inventories and discrepancies can be negative. The bounded problem is
    solved exactly; bounds that cannot hold with the identities are reported with the
    least relaxation that would let them, and Constraints.report(bounds=...) checks them
    beforehand. smoothness=1600 adds Ando's (2024) penalty on each reconciled series'
    second differences (lambda on the Hodrick-Prescott scale).

    Forecasts reconcile the same way: a dataset of forecasts with reconcile, or simulated
    paths with reconcile_paths(paths, constraints, covariance="shrink"), which moves every
    draw (Paths.from_draws wraps draws made elsewhere). shrinkage_covariance(errors) is
    MinT(Shrink)'s covariance of forecast errors (Wickramasuriya, Athanasopoulos and
    Hyndman 2019): with it, reconcile is minimum-trace reconciliation.

    aggregate_paths(paths, "Y-JUN", {"deficit": "sum", "debt": "last"}, actual="2020Q4")
    (or paths.aggregate(...)) turns quarterly draws into fiscal or calendar years draw by
    draw, by the rules you give (a flow sums, a closing stock is its last quarter), so the
    quantiles are of the annual values. Its coverage table says, for each series and year,
    which quarters made it, how many were actual and how many forecast, and whether the
    year is complete. A year the paths only partly cover is refused unless partial="drop"
    or "keep"; a missing closing stock stays missing; a year boundary inside a quarter is
    refused. ratios={"debt ratio": ("debt", "gdp")} divides two annual series draw by draw.
    When fixed series contradict a hard total, the error names the rows that cannot all
    hold and the fixed series in them (its code and details say the same as data).

    JointDisaggregation(["cons ~ retail", "inv ~ capgoods", "gov ~ 1"], identity="gdp =
    cons + inv + gov").fit(annual, quarterly) estimates the components together (Di Fonzo
    1990, Proietti 2011): their residuals correlated (Sigma), a common random walk or AR(1),
    and quarterly GDP observed, so GDP's quarters inform every component's coefficients
    and path rather than only being imposed afterwards.

    TemporalDisaggregation("gdp ~ ip", engine="state-space") computes Chow-Lin or Fernandez
    by the Kalman filter and smoother on the state-space form (Proietti 2006: the residual,
    the coefficients as diffuse states, a cumulator for the annual sums): the same
    estimates, rho, likelihood and covariances as GLS, and draws from Durbin and Koopman's
    (2002) simulation smoother.

    With many indicators and few years, a penalty keeps the regression stable:
    TemporalDisaggregation("gdp ~ ip + emp + credit + ...", penalty="lasso") (or "ridge",
    "elastic-net") penalises the coefficients of the GLS-whitened annual regression, not
    the constant or deterministic terms, with its strength chosen by BIC, AIC or rolling
    one-step predictions of the next annual value (tuning=). method="sparse-chow-lin" is the
    published sparse estimator (Mosley, Eckley and Gibberd 2022), as R DisaggregateTS computes
    it: the lasso path, each step refitted by least squares, the step and rho chosen by BIC.
    Penalised coefficients have no standard errors. average_disaggregations(specs,
    annual, quarterly, weights="validation") averages several specifications (indicator sets,
    residual models, methods) with equal, validation or BIC weights; the average still meets
    every annual value. A good annual fit does not prove good quarters: compare the methods
    with pseudo_disaggregation.

    How good is a method on your data? pseudo_disaggregation(quarterly, [methods]) takes a
    series observed every quarter, aggregates it to years, withholds the quarters from every
    method and compares each reconstruction with them: level and growth errors, bias,
    correlation and volatility of growth rates, turning points, autocorrelation and spectral
    distortion (left blank on a short sample, with a note), interval coverage and score.
    Scarcity(years=10), Scarcity(noise=0.02) and Scarcity(withhold=2) give the methods fewer
    years, noisy indicators or the last years kept back (extrapolation and its revision).
    Annual fit is not quarterly accuracy: judge methods on the withheld quarters.
    disaggregation_metrics(estimate, actual) gives the same statistics for any two series.

    A disaggregated series carries its indicators. A regression of quarterly GDP, built from
    credit, on credit partly recovers the interpolation, not behaviour. The series written by
    fit.to_dataset records its indicators, their lags and transformations (and a reconciled
    one, the series it was reconciled with), and Equation.fit says so in its warnings when a
    regressor overlaps them; indicator_overlap("y ~ credit", data) lists every overlap:
    direct, lagged, transformed, shared, through an accounting identity or a common input.
    Each is possible circularity to look at, not proof that the regression is wrong.
    study.recovery("y ~ g") compares a regression on the reconstructions with the same one on
    the withheld quarters; paths.propagate("y ~ credit", data) estimates it on each simulated
    history. It applies Rubin's rules only when the draws include the parameters and every
    regressor was an indicator; otherwise it is labelled a sensitivity analysis.
    """, ("Chow, G. C. and Lin, A.-L. (1971). Best linear unbiased interpolation, distribution, and extrapolation of time series by related series. Review of Economics and Statistics 53(4), 372-375. doi:10.2307/1928739",
          "Fernández, R. B. (1981). A methodological note on the estimation of time series. Review of Economics and Statistics 63(3), 471-476. doi:10.2307/1924371",
          "Denton, F. T. (1971). Adjustment of monthly or quarterly series to annual totals: an approach based on quadratic minimization. Journal of the American Statistical Association 66(333), 99-102. doi:10.1080/01621459.1971.10482227",
          "Dagum, E. B. and Cholette, P. A. (2006). Benchmarking, Temporal Distribution, and Reconciliation Methods for Time Series. Springer. doi:10.1007/0-387-35439-5",
          "Cholette, P. A. and Dagum, E. B. (1994). Benchmarking time series with autocorrelated survey errors. International Statistical Review 62(3), 365-377.",
          "International Monetary Fund (2018). Quarterly National Accounts Manual, 2017 edition, chapter 6 (Benchmarking and Reconciliation) and Annex 6.1. Washington DC: IMF.",
          "Litterman, R. B. (1983). A random walk, Markov model for the distribution of time series. Journal of Business & Economic Statistics 1(2), 169-173. doi:10.1080/07350015.1983.10509336",
          "Di Fonzo, T. and Marini, M. (2011). Simultaneous and two-step reconciliation of systems of time series: methodological and practical issues. Journal of the Royal Statistical Society, Series C (Applied Statistics) 60(2), 143-164. doi:10.1111/j.1467-9876.2010.00733.x",
          "Stone, R., Champernowne, D. G. and Meade, J. E. (1942). The precision of national income estimates. Review of Economic Studies 9(2), 111-125. doi:10.2307/2967664",
          "Sax, C. and Steiner, P. (2013). Temporal disaggregation of time series. The R Journal 5(2), 80-87. doi:10.32614/rj-2013-028",
          "Mosley, L., Eckley, I. A. and Gibberd, A. (2022). Sparse temporal disaggregation. Journal of the Royal Statistical Society, Series A 185(4), 2203-2233. doi:10.1111/rssa.12952",
          "Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. Journal of the Royal Statistical Society, Series B 58(1), 267-288. doi:10.1111/j.2517-6161.1996.tb02080.x",
          "Zou, H. and Hastie, T. (2005). Regularization and variable selection via the elastic net. Journal of the Royal Statistical Society, Series B 67(2), 301-320. doi:10.1111/j.1467-9868.2005.00503.x",
          "Efron, B., Hastie, T., Johnstone, I. and Tibshirani, R. (2004). Least angle regression. Annals of Statistics 32(2), 407-499. doi:10.1214/009053604000000067",
          "Zou, H. (2006). The adaptive lasso and its oracle properties. Journal of the American Statistical Association 101(476), 1418-1429. doi:10.1198/016214506000000735",
          "Rubin, D. B. (1987). Multiple Imputation for Nonresponse in Surveys. Wiley. doi:10.1002/9780470316696",
          "Gneiting, T. and Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. Journal of the American Statistical Association 102(477), 359-378. doi:10.1198/016214506000001437",
          "Di Fonzo, T. (1990). The estimation of M disaggregate time series when contemporaneous and temporal aggregates are known. Review of Economics and Statistics 72(1), 178-182. doi:10.2307/2109757",
          "Proietti, T. (2011). Multivariate temporal disaggregation with cross-sectional constraints. Journal of Applied Statistics 38(7), 1455-1466. doi:10.1080/02664763.2010.505952",
          "Ando, S. (2024). Smooth forecast reconciliation. IMF Working Paper WP/24/66. International Monetary Fund",
          "Wickramasuriya, S. L., Athanasopoulos, G. and Hyndman, R. J. (2019). Optimal forecast reconciliation for hierarchical and grouped time series through trace minimization. Journal of the American Statistical Association 114(526), 804-819. doi:10.1080/01621459.2018.1448825",
          "Schafer, J. and Strimmer, K. (2005). A shrinkage approach to large-scale covariance matrix estimation and implications for functional genomics. Statistical Applications in Genetics and Molecular Biology 4(1), article 32. doi:10.2202/1544-6115.1175",
          "Proietti, T. (2006). Temporal disaggregation by state space methods: dynamic regression methods revisited. Econometrics Journal 9(3), 357-372. doi:10.1111/j.1368-423X.2006.00189.x",
          "de Jong, P. (1991). The diffuse Kalman filter. Annals of Statistics 19(2), 1073-1083. doi:10.1214/aos/1176348139",
          "Durbin, J. and Koopman, S. J. (2002). A simple and efficient simulation smoother for state space time series analysis. Biometrika 89(3), 603-616.",
          "Panagiotelis, A., Gamakumara, P., Athanasopoulos, G. and Hyndman, R. J. (2023). Probabilistic forecast reconciliation: properties, evaluation and score optimisation. European Journal of Operational Research 306(2), 693-706. doi:10.1016/j.ejor.2022.07.040",
          "Nocedal, J. and Wright, S. J. (2006). Numerical Optimization, 2nd edition. Springer. doi:10.1007/978-0-387-40065-5",
          "Rodriguez-Yam, G., Davis, R. A. and Scharf, L. L. (2004). Efficient Gibbs sampling of truncated multivariate normal with application to constrained linear regression. Technical report, Colorado State University"),
          ("seasonal-adjustment",))
add_topic("midas", "MIDAS: mixed-frequency regression", """
    Monthly indicators (industrial production, retail sales, surveys) arrive long before
    quarterly GDP. A MIDAS regression relates the quarterly series to many monthly lags
    of an indicator, constrained to a smooth lag polynomial so that twelve lags cost a
    slope and two shape parameters: exponential Almon or a normalised Beta function.
    Unrestricted MIDAS estimates every lag, which works when the frequency gap is small
    (months to quarters) and lags are few.

    For a nowcast, the regression can be estimated as if some months of each quarter
    were missing (data short at the end), matching what is known when the forecast is
    made; the nowcast then uses the months available for the current quarter. Its
    nowcast_density() adds forecast standard errors and intervals: least squares'
    prediction variance for unrestricted MIDAS, the delta method for the smooth lag
    polynomials.

    When the fitted weights put about nothing on some lags, the two shape parameters can
    move together without changing the weights or the fit: they are not identified, so
    their standard errors are left blank and a warning says so. The weights, the slope's
    standard error and the nowcast intervals are unaffected.
    """, ("Ghysels, E., Santa-Clara, P. and Valkanov, R. (2004). The MIDAS touch: mixed data sampling regression models. Working paper, UCLA and UNC.",
          "Ghysels, E., Sinko, A. and Valkanov, R. (2007). MIDAS regressions: further results and new directions. Econometric Reviews 26(1), 53-90. doi:10.1080/07474930600972467",
          "Foroni, C., Marcellino, M. and Schumacher, C. (2015). Unrestricted mixed data sampling (MIDAS): MIDAS regressions with unrestricted lag polynomials. Journal of the Royal Statistical Society, Series A (Statistics in Society) 178(1), 57-82. doi:10.1111/rssa.12043"),
          ("temporal-disaggregation", "forecast-workflow"))
# -- data and nowcasting dialogs: frequency conversion, the ragged edge, factors, connectors ----------------------------
add_topic("frequency-conversion", "Changing frequency and aggregating", """
    Data → Transform → Convert frequency… turns monthly data into quarterly or annual
    (or a July-June fiscal year) data, and Data → Panel → Aggregate over entities… adds a
    panel's countries or firms into totals. Both combine values the way the series'
    nature requires: flows (GDP, sales) and counts are summed, stocks (the money supply,
    employment at the end of a period) take the last value over time and are summed
    across entities, rates, indices and ratios are averaged. pymetrix reads this from
    each series' measure (Variable.measure); one choice for every series, or a rule per
    series, overrides it.

    A new period with one of its sub-periods missing is left missing rather than
    computed from part of the data, so a quarter is not reported from two of its
    months. Averages across entities are unweighted: for a weighted average (inflation
    across countries weighted by GDP) derive the weighted series first. Going the other
    way, from annual to quarterly, needs a model of how the total is spread: that is
    temporal disaggregation.
    """, (), ("temporal-disaggregation", "panel-data-tools"))
add_topic("index-numbers", "Index numbers", """
    Data → Transform → Index numbers… does what statistics offices, central banks and
    ministries do to their series every release. In formulas: rebase(cpi, 2020) is cpi
    scaled to average 100 over 2020 (its four quarters or twelve months); rebase(cpi,
    "2020Q1", 1) to 1 in one quarter; rebase(cpi, "2019:2021") to 100 over a span.
    splice(old, new) joins a discontinued series and its replacement at the first period
    both have: before it, the old series times the link factor new / old there, so the
    old growth is carried back on the new level; splice(old, new, "2015", "difference",
    "forward") links by the difference over 2015 and carries the new series forward on
    the old level. deflate(nominal, price, 2020) is the series in 2020 prices, nominal ×
    100 / the price index rebased to 100 in 2020. implicit_deflator(gdp, gdp_real) is
    the price index a current-price series and its volume imply, 100 × gdp / gdp_real.
    They work in derived series, so they stay up to date. In Python the same are
    rebase(), splice(), link_factor(old, new), deflate() and implicit_deflator() on
    pandas series.

    The series they make say what they are (Variable, saved with the data and kept
    when steps replay): rebase(cpi, 2020) is an index with base_period "2020" (and the
    value at the base in extra["index"]); a splice keeps the description of the series
    whose level it keeps; deflate(c, pc, 2020) is at constant prices
    (prices=constant) of 2020, or of the price index's own base when none is given,
    in c's units; the implicit deflator is an index on the volume's base. A
    chain-linked volume is at chained prices, its base_period the reference year
    ("2020/21" for a year from April), with the method in extra["index"]; an index
    from with_index() has its base, and contributions are in percent and percentage
    points.

    price_index(prices, quantities) and quantity_index() compute Laspeyres, Paasche,
    Fisher and Törnqvist indices, fixed-base or chained period to period, from a
    column per item (or values and prices). price_index(..., formula="lowe",
    weight_period=2015, base="2017-12") is a Lowe index: the quantities of the weight
    period b (a household budget survey's year) valued at each period's prices against
    the price reference period 0, sum p_t q_b / sum p_0 q_b; formula="young" keeps b's
    expenditure shares instead, sum s_b p_t / p_0 (CPI Manual 2020, paragraphs
    9.53-9.58). Only the weight period needs quantities or values.
    price_update_weights(shares, prices, 2015, "2017-12") price-updates b's weights to
    0, as the Manual's Table 9.2 does: each weight times its price in 0 over its price
    in b, normalised to 100; the Young index with these weights is the Lowe index.

    chain_link(values, prices) builds the chain-linked volume of an aggregate from its
    components at the previous year's average prices, as the IMF Quarterly National
    Accounts Manual (2017, chapter 8) describes: the annual overlap (quarters add up to
    the annual chain-linked volume), the one-period overlap (the Manual's one-quarter
    overlap, linking at the fourth quarter; for monthly data at December, a one-month
    overlap; "one-quarter-overlap" is still accepted) and the over-the-year technique,
    scaled so the reference year's sum equals its current-price value. Chain-linked
    components do not add up to the chain-linked total, except in the reference year
    and (annual overlap) the year after; the discrepancy column says by how much.
    contributions_to_growth() splits the aggregate's percentage change into components'
    contributions, in percentage points, that add up exactly: for a chained Fisher index
    by the BEA's formula, for the annual-overlap volume by the QNA Manual's equations
    (29) and (30) (each component's change weighted by its annual chain deflator
    relative to the total's in the year before; in the first quarter, an adjustment for
    the change in that relative deflator, which makes the contributions add up). With
    change="year" they are contributions to the change on the same period a year before
    (the four-quarter or 12-month change): for the annual-overlap volume the QNA
    Manual's equation (31) (paragraph 8.88), the change at the previous year's annual
    chain deflators plus an adjustment for the change in relative deflators the year
    before; for the chained Fisher and Laspeyres indices the period contributions of
    the year's periods, each weighted by the aggregate's level at its start relative to
    a year before. with_index(), with_chain_linked() and with_contributions() add the
    results to a dataset, as the dialog does; on a panel, each entity on its own (its
    own base and reference year).

    Fiscal years: chain_link(values, prices, year_start=4) links quarterly or monthly
    data on April-March years instead of calendar years (7 for July-June; "april" will
    do), by any of the three techniques; the dialog has it under Advanced as "Year
    starts in". Such a year is named, as pandas names it, by the calendar year it ends
    in: reference=2021 (or "2020/21") is April 2020 to March 2021. The one-period
    overlap then links at the January-March quarter (at March for monthly data), and
    with the annual overlap the quarters add up to the fiscal year's chain-linked
    volume. contributions_to_growth(..., method="annual-overlap", year_start=4) gives
    the contributions to that volume's growth.

    A worked example, annual data, two products. Prices and quantities: A 1, 1.2, 1.5
    and 10, 11, 12; B 2, 2.1, 2 and 5, 6, 8. Values at current prices are 20, 25.8 and
    34; at the previous year's prices 23 (year 2: 11 × 1 + 6 × 2) and 31.2 (year 3:
    12 × 1.2 + 8 × 2.1). Chain-linked with year 1 as reference: 20, 20 × 23 / 20 = 23,
    and 23 × 31.2 / 25.8 = 27.814. The components at year-1 prices are A 10, 11, 12 and
    B 10, 12, 16; they add up to 28 in year 3, so the discrepancy is -0.186 (none in
    years 1 and 2). Contributions to year 3's growth of 20.93%: A (12 × 1.2 - 13.2) /
    25.8 = 4.65 points, B (8 × 2.1 - 12.6) / 25.8 = 16.28 points. The Laspeyres price
    index of year 2 (year 1 = 100) is 100 × (1.2 × 10 + 2.1 × 5) / 20 = 112.5, the
    Paasche 100 × 25.8 / 23 = 112.17, the Fisher their geometric mean, 112.34.

        values = pd.DataFrame({"a": [10, 13.2, 18], "b": [10, 12.6, 16]}, index=pd.period_range("2001", periods=3, freq="Y"))
        prices = pd.DataFrame({"a": [1, 1.2, 1.5], "b": [2, 2.1, 2]}, index=values.index)
        chain_link(values, prices, reference=2001)            # a, b, total, discrepancy
        contributions_to_growth(values, prices, method="annual-overlap")
        price_index(prices, values=values, formula="laspeyres")

    Elementary aggregates of prices without weights (Jevons, Dutot, Carli) belong to
    a statistics office's price collection and are not here.
    """, ("International Monetary Fund (2017). Quarterly National Accounts Manual, 2017 Edition. Chapter 8: Price and Volume Measures. Washington, DC: IMF.",
          "ILO, IMF, OECD, UNECE, Eurostat and World Bank (2020). Consumer Price Index Manual: Concepts and Methods. Washington, DC: IMF.",
          "Reinsdorf, M. B., Diewert, W. E. and Ehemann, C. (2002). Additive decompositions for Fisher, Törnqvist and geometric mean indexes. Journal of Economic and Social Measurement 28(1-2), 51-61.",
          "Bloem, A. M., Dippelsman, R. J. and Mæhle, N. Ø. (2001). Quarterly National Accounts Manual: Concepts, Data Sources, and Compilation. Washington, DC: IMF."),
          ("derived-series", "temporal-disaggregation", "frequency-conversion"))
add_topic("nowcasting", "Nowcasting and the ragged edge", """
    A nowcast estimates the current quarter (or the one just ended) before its official
    figure, from monthly indicators that come out sooner. Each indicator is published
    with its own delay, so on any day they end in different months: the ragged edge.
    Data → Real-time data → Ragged edge… shows it; Data as known on a day… rebuilds
    it for any past day from each series' publication lag (Variable.release_lag) or a
    release calendar, so a model can be evaluated with only the data that were known
    when its nowcast would have been made.

    Forecast → Nowcasting has the three places a nowcast starts from, opening the same
    dialogs: Prepare as-of data… (Data as known on a day…), Estimate a nowcast… (the
    dynamic factor model) and Update and evaluate (tracking with the news, backtests,
    combinations). Estimate → Mixed frequency has every nowcasting dialog.

    That is "Mask unpublished observations": the data as they are now, each value not
    yet released on the day removed, so later revisions of the rest stay in. "Use
    historical vintage" (File → Load from connector…, Vintage; read_vintages) gives the
    values as they were published. The masked data record the day, the release dates
    used and that they are masked; the dataset's Overview, the nowcasts and news made
    from them and their reports show it. The ragged edge takes each value's release day
    from the calendar and labels a day worked out from a lag as an estimate.

    There are three ways of handling the edge. A model that handles missing values (the
    dynamic factor model, by the Kalman filter) takes the data as they are. Bridge
    equations first fill the missing months with forecasts from a small autoregression
    of each indicator (Fill the ragged edge…), or, with Fill months: indicators together,
    from a VAR of the indicators given every figure already out, so that one indicator's
    newer figures move the others' forecasts (the expected value of each missing month
    given all the figures published, and its band from the same joint normal). Vertical
    realignment shifts each series so that its latest value is treated as current
    (Realign the ragged edge…). Different
    models' nowcasts are often combined (Combine nowcasts…): averages of several models
    are rarely the best in any one quarter but are seldom far off, and inverse mean
    squared errors from a backtest make reasonable weights.

    Every nowcast comes with a band: nowcast_density() of a dynamic factor model,
    bridge equation or MIDAS model gives the nowcast, its standard error, a 90%
    interval, and log score and CRPS once the figure is out. The factor model's band is
    the Kalman smoother's uncertainty given the estimates (the dynamic factor model's
    window shows it under Nowcast); the bridge's adds the uncertainty of the months
    filled by autoregressions to the equation's own. Neither counts the error in the
    estimated parameters, so out of sample the nowcast errs by more than the band says.
    These bands are normal; nowcast errors are not (a recession quarter's is many
    standard errors). density.with_past_errors(backtest, days=-30) makes the band from
    the model's own past errors at that horizon instead (a nowcast backtest's): the
    nowcast plus the k-th smallest and largest errors, split conformal's ranks for each
    tail, so it covers at least 90% if past and future errors are alike, needs 19
    errors for a 90% band, and is as asymmetric as the record. The summary says which
    method made the band. In the app, Estimate → Mixed frequency → Nowcast with bands…
    makes either: a normal band, or one from a backtest's errors (Backtest, and Days
    from the quarter's end: as far from it as the nowcast is made).

    The dynamic factor model can have factor blocks (Factor blocks, e.g. Global: gr,
    gip, pmi, gy; Real: gr, gip, gy; Soft: pmi): a global factor on every series and
    others on groups, as central banks' models have. Its sample starts when every
    monthly series has data; Keep each series' full history starts with the earliest
    instead, treating the months before the others start as missing.

    How each release moved the nowcast through a quarter is its news flow: Track a
    nowcast… follows it day by day, the nowcast as steps over bars of each day's news by
    indicator, and a waterfall from the first nowcast to the last (Nowcast backtests
    and tracking).
    """, ("Bańbura, M., Giannone, D., Modugno, M. and Reichlin, L. (2013). Now-casting and the real-time data flow. In Handbook of Economic Forecasting, vol. 2A, 195-237. Elsevier. doi:10.1016/B978-0-444-53683-9.00004-9",
          "Altissimo, F., Cristadoro, R., Forni, M., Lippi, M. and Veronese, G. (2010). New Eurocoin: tracking economic growth in real time. Review of Economics and Statistics 92(4), 1024-1034. doi:10.1162/REST_a_00045",
          "Baffigi, A., Golinelli, R. and Parigi, G. (2004). Bridge models to forecast the euro area GDP. International Journal of Forecasting 20(3), 447-460. doi:10.1016/S0169-2070(03)00067-0"),
          ("midas", "forecast-workflow", "nowcasting-models", "component-bridges"))
add_topic("nowcast-evaluation", "Nowcast backtests and tracking", """
    A nowcasting model is judged by how it would have done in real time, and its nowcast is followed through the
    quarter as the figures come out. Both rebuild the data as they were known on each day from each series'
    publication lag (as in Data as known on a day…): a series made from others (400*dlog(y)) is published when the
    figures it uses are, a lead (x[+1]) with the next period's.

    Estimate → Mixed frequency → Nowcast backtest by release day… nowcasts each quarter in a range on days around its
    end (from Days before to Days after, every so many days), re-estimating the model on each day's data or keeping
    its parameters between re-estimations. A day before the quarter starts gives a forecast, one inside it a nowcast,
    one after it, before the official figure, a backcast. Errors are grouped by days from the quarter's end: their
    RMSE should fall as the quarter's data arrive, and the gain over a benchmark (an autoregression of the quarterly
    series, or its mean) is tested by Diebold and Mariano at each horizon (Harvey, Leybourne and Newbold's version;
    the errors at one horizon are a quarter apart, and a forecast made in the quarter before
    its target is two quarters ahead, so the test allows for the overlap of consecutive
    errors: h - 1 lags for h quarters ahead). The data are not revised, so this is a pseudo-real-time
    evaluation: real-time data would give larger errors. With few quarters the tests have little power.

    Estimate → Mixed frequency → Track a nowcast… follows one quarter's nowcast day by day. A dynamic factor model's
    change between two days is the news of the figures published in between, each figure's surprise (the figure less
    what the model expected) times its weight; chaining the news from day to day gives the classic tracking chart,
    the nowcast as steps over bars of each day's news by series, or by groups of series (surveys, real activity...).
    Revisions to earlier figures and, on days the model is re-estimated, the new parameters move the nowcast too, and
    are shown apart; the parts add up to the change exactly. Keep the parameters fixed (estimated once) to read
    every change as news. A bridge equation's or a MIDAS regression's news is figure by figure too: with its parameters
    held fixed, the figures are added to the earlier data one at a time, in the order they were published (by the
    release calendar when one is given), each figure's impact the change in the nowcast it makes; its expected value
    is what the indicator's autoregression had filled in. As the months still missing are forecast from those known,
    an impact depends on the figures added before it, so the order is recorded with the news. news(...,
    shapley=True) adds an order-free split beside it (the Order-free tab): each release's and each series'
    revisions' impact averaged over every order they could have come in (each series' figures kept in period order),
    exact for a few releases and otherwise averaged over orders drawn at random with a seed, with its standard error.
    Track a nowcast does the same each day with Order of releases: order-free (Shapley) under Advanced
    (nowcast_tracking(..., shapley=True)); the news flow, waterfall and contributions then show the Shapley values
    and the Order-free tab lists them beside the impacts in the order published. The refresh store takes shapley =
    true in its specification (or --shapley) and records the order in its news order column. The order matters only
    where a step holds several releases that interact in the model. A bridge equation linear in its indicators, each
    indicator's months filled from its own history, is additive in them, so the two splits agree. They differ when
    the missing months are forecast by a VAR of the indicators together (Bridge equation… → Fill months: indicators
    together; Bridge(..., fill="var")), as each release then moves the forecasts of the others' missing months, on any
    day two releases come out together (industrial production and retail sales, say), or when the equation has an
    interaction (gy ~ payrolls + consumption + payrolls*consumption) and a step holds both series' releases.

    The window's News flow is the chart central banks publish with their nowcasts: the nowcast as a step line, one
    step on each day the data changed, over bars of each day's change by group (each series alone when no group
    names it), positive above zero and negative below, the eight largest parts apart and the rest as other, so the
    bars of a day always add up to its step; the outturn is dashed once it is known. News flow by indicator and News
    flow by kind split the same changes by series, and into news, revisions and re-estimation. Waterfall goes from
    the first nowcast to the last, each part's total a floating bar starting where the one before it ends, and
    Contributions table gives the numbers day by day, with the part that moved the nowcast most and the series
    released. In code: plot_news_flow(by="indicator"), plot_waterfall() and contributions_table().

    Both dialogs take, under Advanced, a Release calendar (dating each figure by its actual release instead of a
    fixed lag; tracking then adds up the news of series in no group by release, and with Every 0 days it nowcasts on
    the calendar's release days) and Weekly data (weekly or daily
    series made monthly on each day, with the month so far, beside the monthly indicators). The backtest also takes
    Vintages, tables of vintages one per series, which make it a real-time evaluation, and Score against: the latest
    data, or each quarter's first or a chosen release, read from the vintages (so it needs them).
    """, ("Bańbura, M. and Modugno, M. (2014). Maximum likelihood estimation of factor models on datasets with arbitrary pattern of missing "
          "data. Journal of Applied Econometrics 29(1), 133-160. doi:10.1002/jae.2306",
          "Giannone, D., Reichlin, L. and Small, D. (2008). Nowcasting: the real-time informational content of macroeconomic data. Journal of "
          "Monetary Economics 55(4), 665-676. doi:10.1016/j.jmoneco.2008.05.010",
          "Bok, B., Caratelli, D., Giannone, D., Sbordone, A. M. and Tambalotti, A. (2018). Macroeconomic nowcasting and forecasting with big "
          "data. Annual Review of Economics 10, 615-643. doi:10.1146/annurev-economics-080217-053214",
          "Diebold, F. X. and Mariano, R. S. (1995). Comparing predictive accuracy. Journal of Business and Economic Statistics 13(3), 253-263."),
          ("nowcasting", "midas", "forecast-workflow", "real-time-data"))
add_topic("real-time-data", "Real-time data: masks, release calendars and vintages", """
    Nowcasts are made from data as they stood on the day, and those data are uneven: the pandemic months are far
    outside anything the models were estimated on, figures come out on set days rather than a fixed delay after the
    month, and earlier figures are revised.

    Masking. A dynamic factor model can set chosen periods to missing for estimation, so the Kalman filter and EM
    treat them as not observed: DynamicFactor(mask={"2020-03": "2021-06"}), a list of periods, or a mask per series
    (in the dialog, Masked periods under Advanced: 2020-03 to 2021-06). Outliers (a number k) sets values more than k
    interquartile ranges from each series' median to missing too, the rule central banks' models use (k of 4 to 10
    is common). The model's window lists every value so removed; the provenance records it. Bridge equations and
    MIDAS take a mask too: the masked quarters are left out of the estimation sample.

    Release calendars. ReleaseCalendar holds the day each figure was published, by series or by release (the
    Employment Situation publishes payrolls, unemployment and hours together), read from a table of series or
    release, period and date, made from the fixed publication lags, from ALFRED's vintage dates, from FRED's release
    calendar (from_fred: each series' release and its days, scheduled days to come included; each day publishes the
    latest period ended before it, less the series' own delay, and a period keeps its first day), or from rules for
    releases no provider lists (from_rules: "first Friday", "first business day", "about the 28th", weekends and US
    federal holidays skipped, or holidays="UK" for bank holidays in England and Wales, "TARGET" for the euro area's
    TARGET2 closing days); merge() puts calendars together. as_of(...,
    calendar=), nowcast_backtest(..., calendar=) and nowcast_tracking(..., calendar=) then date each figure by its
    actual release, and tracking adds the news up by release. From vintages (Release calendar… (Source: vintages)), each
    period's day is the first vintage that holds it, so a vintage that only revised earlier figures dates nothing:
    give the vintages to the backtest or the tracking as well (nowcast_tracking(..., vintages=), Track a nowcast →
    Vintages), and each revision counts on the day it came out.

    Vintages. read_vintages("GDPC1") reads every vintage of a FRED series from ALFRED (a FRED API key is needed): a
    table of reference periods by vintage date, with each period's first, second and latest release.
    read_vintages("philly://ROUTPUT") reads the Philadelphia Fed's Real-Time Data Set for Macroeconomists instead
    (no key; ?vintages=monthly for its monthly vintages) into the same table, each vintage dated as the Bank's
    documentation dates it: the 15th of the quarter's middle month (1965Q4: 15 November 1965) or of the month
    (1998M11: 15 November 1998). Dataset.read("philly://ROUTPUT?vintage=1998Q4") reads one vintage.
    read_vintages("ecb-rtd://Q.S0.S.G_GDPM_TO_C.E") reads the ECB's Real-Time Database for the euro area (no
    key): every vintage since January 2001 of a series named by its key in the ECB's RTD dataflow (euro area real
    GDP here), each dated the day the ECB published it; Dataset.read("ecb-rtd://Q.S0.S.G_GDPM_TO_C.E?vintage=2020-01-31")
    reads the vintage in force that day. read_vintages("oecd-rev://USA.Q.B1GQ_Q") reads the OECD's revisions
    database (no key): every monthly edition since February 1999 of a series named by its key (area, frequency,
    measure; US real GDP here), each dated the last day of its month, the first day it is sure to have been out;
    Dataset.read("oecd-rev://USA.Q.B1GQ_Q?vintage=2009-03-31") reads the edition in force that day.
    read_vintages("bbk-rt://Q.DE.Y.A.AG1.CA010.A.I") reads the Deutsche Bundesbank's real-time data for Germany (no key): each vintage of a series named by its key in the Bundesbank's
    BBKRT dataflow (German real GDP here) as published, dated that day (the first of the next month where the
    Bundesbank did not record the day); the early vintages cover a few recent years only and the index base changes
    with the vintages. Dataset.read("bbk-rt://Q.DE.Y.A.AG1.CA010.A.I?vintage=2020-01-31") reads the vintage in force
    that day. read_vintages("ons-rt://ABMI") reads the ONS's revisions triangle for UK GDP (no key): quarterly
    growth as published every month since 1992 (ABMI_ANNUAL annual growth, MGDP and MGDP_3M monthly GDP's growth since
    2018; the ONS's other triangles, from GDP's components and the balance of payments to production, the labour
    market, earnings and migration, by the names in pymetrix.ext.ons_rt.TRIANGLES), each vintage dated the last day of
    the month it was published. read_vintages("boc-rt://GDP") reads the Bank of Canada's real-time data (no key):
    the history kept with each of its staff's quarterly projections, five years behind (GDP, the CPI, the
    unemployment rate and others in pymetrix.ext.boc_rt.VARIABLES), each dated its quarter's last day. read_vintages("statcan-rt://GDP") reads Statistics Canada's GDP
    vintages (no key): every release since November 2012 (monthly GDP by industry, GDP_MONTHLY, since March 2015),
    each dated the day it came out. revision_analysis() describes the revisions (their mean, spread and size relative to the series) and tests
    Mankiw and Shapiro's two views of them: news (the first release is an efficient forecast, so the revision is
    unrelated to it) and noise (the first release is the truth measured with error, so the revision is unrelated to
    the final value). nowcast_backtest(..., vintages=) uses on each day the vintage then in force: a real-time
    evaluation, whose errors are usually larger than a pseudo-real-time one's. Vintages kept in your own archive (a
    central bank's or statistics office's) are read from a CSV or Excel file by read_vintage_file, or Data → Real-time
    data → Import vintages (real-time archive)…, into the same tables: see Import vintages.

    Scoring. A real-time backtest is scored against the latest data by default; outturn="first" (or a release number)
    scores it against each quarter's first (or k-th) release instead, from the vintages: the earlier figures are what
    the nowcasters of the time were judged by.

    In the app: Masked periods under Advanced in the bridge equation, MIDAS and dynamic factor model dialogs; Data →
    Real-time data → Vintages from ALFRED… (the FRED API key from FRED_API_KEY, or typed in Data → Get data…:
    kept for the session, never in the step's code), Revision analysis… (Next ▸ from a vintage table), Release
    calendar… (Source: a table, FRED with the same key, rules or vintages); Data → Transform → Apply transformation codes…. The Nowcast backtest by release day… and
    Track a nowcast… dialogs take the calendar (Release calendar) and weekly data (Weekly data) under Advanced, and the
    backtest the vintage tables (Vintages) and the outturn (Score against: the latest data, the first release or a
    chosen release).

    Large monthly panels are prepared with FRED-MD's transformation codes (apply_tcodes: 1 levels, 2 differences, 4
    logs, 5 log differences...), and nowcast_refresh (pymetrix-nowcast refresh) runs the models each day from a
    specification file and keeps a store of every day's nowcast, band and news.
    """, ("Mankiw, N. G. and Shapiro, M. D. (1986). News or noise? An analysis of GNP revisions. Survey of Current Business 66(5), 20-25.",
          "Aruoba, S. B. (2008). Data revisions are not well behaved. Journal of Money, Credit and Banking 40(2-3), 319-340. "
          "doi:10.1111/j.1538-4616.2008.00115.x",
          "Croushore, D. and Stark, T. (2001). A real-time data set for macroeconomists. Journal of Econometrics 105(1), 111-130. "
          "doi:10.1016/S0304-4076(01)00072-0",
          "McCracken, M. W. and Ng, S. (2016). FRED-MD: a monthly database for macroeconomic research. Journal of Business and Economic "
          "Statistics 34(4), 574-589. doi:10.1080/07350015.2015.1086655"),
          ("nowcasting", "nowcast-evaluation", "data-connectors", "vintage-archives"))
add_topic("vintage-archives", "Import vintages: your own real-time archive of releases", """
    ALFRED keeps the vintages of FRED's series, but central banks, ministries and statistics offices keep their own
    real-time archives: each figure as it was published on each release date. Data → Real-time data → Import vintages (real-time
    archive)… reads such an archive from a CSV or Excel file, with no API key, into the same vintage tables ALFRED
    gives, so everything that takes vintages takes it.

    The file. Long layout (the one to prefer): a row per series, observation period, release date and value, with a
    header row. The columns are found from the headers (series, id or code; period, date or observation; release,
    vintage, released or as of; value) or chosen under Columns; a file without a series column holds one series,
    named after the file. Periods are quarters (2024Q1, 2024-Q1, Q1 2024), months (2024-01, 2024M01), years (2024) or
    dates (2024-03-31: the period that holds it); the frequency is told from them, or chosen. Release dates are dates
    (2024-04-30). A release may list every period as it then stood or only the periods it published or revised:
    either way each period's value on a day is its latest release on or before that day. Wide layout: a real-time
    triangle, a row per period and a column per release date (the headings), one series per file or sheet (Sheet:
    all reads every sheet, each a series named after it). A triangle's column is the whole series as it then stood,
    so a cell left empty there stays missing in that vintage.

    Philadelphia Fed files. The Real-Time Data Set for Macroeconomists (RTDSM) is read as the Philadelphia Fed ships
    it (Layout: Philadelphia Fed real-time triangle, or told from the headings; layout="rtdsm" in code): the
    observation date first (1947:Q1, 1965:M01) and a column per vintage named <MNEMONIC><YY><Q|M><n>, such as
    ROUTPUT65Q4 or CPI98M11, one mnemonic per sheet; Sheet: all reads a whole workbook, each series named by its
    mnemonic in lower case (routput, cpi). Two-digit years 65-99 are 1965-1999 and 00-64 are 2000-2064 (the data
    set's first vintage is 1965Q4). #N/A and blank cells are missing. The headings give a vintage's quarter or month
    but no day, and the day decides what Preview as of shows: a quarterly vintage is dated the 15th of the quarter's
    middle month and a monthly one the 15th of its month, the middle of the period, when the Philadelphia Fed
    describes its vintages as taken. Vintage day and Month of the quarter, under Advanced (vintage_day=,
    vintage_month=), change the convention, and the archive's report and provenance record it.

    The checks. The preview checks the file as the dialog is filled in, and names each problem with its row (the
    spreadsheet's row number; the header is row 1). Errors hold OK: two different values for the same series, period
    and release date; a period or release date that cannot be read; a value that is not a number; a column named that
    is not there. Warnings are listed and the import goes ahead: a release dated before its period ends (a flash
    estimate, or a wrong date), and an empty value (the row is left out). Repeated rows with the same value are read
    once.

    As of a day. Preview as of shows the data as they stood on a day: each period's latest release on or before it,
    and missing for a period not yet released. Save the as-of data as keeps that dataset. It is a historical vintage
    (the values as published then, revisions undone), not masked data (Data as known on a day… removes what was not
    yet out but keeps later revisions); its Overview says "as published on ... (historical vintage from the file)",
    and so does every result made from it, in its window and in reports.

    Using them. The archive is a vintage table per series: the nowcast backtest's Vintages (a real-time evaluation,
    scored against the first or a later release if wished), Revision analysis… (for a file of one series) and the
    policy-rule benchmarks' Vintages take it. In code, read_vintage_file(path) returns it: archive["gdp"] is a
    VintageTable, archive.as_of("2024-05-15") the dataset as of that day, archive.at_origins(("2015Q1", "2019Q4"),
    days=45) the datasets backtest(..., vintages=) takes, and archive.report() what was read: the file, its SHA-256,
    the columns used, the counts and the warnings.

    Projects keep a copy of the file, as they keep the data a Load data step read: opening the project reads the copy,
    so it opens where the file has moved and gives the same vintages when the file has changed since.
    """, ("Croushore, D. and Stark, T. (2001). A real-time data set for macroeconomists. Journal of Econometrics 105(1), 111-130. "
          "doi:10.1016/S0304-4076(01)00072-0",),
          ("real-time-data", "nowcasting", "nowcast-evaluation", "data-connectors"))
add_topic("nowcasting-models", "Quantile nowcasts, targeted predictors, weekly data and the mixed-frequency BVAR", """
    Growth at risk now. QuantileBridge("gy ~ gr + pmi") estimates several quantiles of quarterly growth by quantile
    regression on the monthly indicators, averaged within each quarter (or each month apart: form="umidas"), the
    quarter's missing months forecast first by AR models. nowcast_quantiles() gives the current quarter's quantiles
    and the skewed t that passes through the 5%, 25%, 75% and 95% ones, as at_risk does for quarterly data
    (Adrian, Boyarchenko and Giannone): growth at risk is its 5% quantile, the expected shortfall the mean below it.
    In nowcast_backtest each nowcast keeps its quantiles, scored by the pinball loss of each quantile (and how often the
    outturn fell below it), the CRPS, the log score and the PITs (uniform when the densities are right).

    Targeted predictors. With many indicators, a factor model or bridge does better on those that help predict the
    target (Bai and Ng). TargetedPredictors keeps the indicators whose t-statistic passes a threshold in a
    regression of the target on its own lags and the indicator (hard thresholding), or the first few to enter least
    angle regression or the elastic net (soft: an indicator that repeats what others say enters late). The backtest
    chooses again at each estimation and lists what it kept.

    Weekly and daily data. weekly_to_monthly(weekly, when=day) gives monthly means of the complete months up to the
    ragged edge and the month so far as a series of its own ("claims, month to date": each month's weeks up to the
    same day of the month), from what was published by the day, so weekly claims or a daily financial conditions
    index can enter the factor model; nowcast_backtest(weekly=) and nowcast_tracking(weekly=) do it on each day.

    The mixed-frequency BVAR (Schorfheide and Song) is a monthly VAR in which GDP has unobserved monthly values that
    average to the quarterly figures. A Gibbs sampler draws the coefficients from the Minnesota posterior given the
    months, then the unknown months (GDP's, and the indicators' ragged edge) from their distribution given the data,
    the averages imposed exactly; the nowcast and its band come from those draws. The same model runs on quarters
    with annual figures, or months with annual ones (the frequencies come from the data); the low-frequency figures
    can be averages, sums (flows) or growth rates of levels (Aggregation), and the Minnesota prior can take
    sum-of-coefficients and initial-observation dummies. In Python, `SteadyStatePrior` puts the prior on each
    variable's long-run mean instead (Villani 2009), and `fit.steady_state()` gives its posterior.

    In the app, Estimate → Mixed frequency: Quantile bridge equation (growth at risk)…, then Next ▸ Quantile nowcast
    and growth at risk… or Nowcast backtest by release day…; Targeted predictors…; Mixed-frequency BVAR…; Weekly to
    monthly….
    """, ("Adrian, T., Boyarchenko, N. and Giannone, D. (2019). Vulnerable growth. American Economic Review 109(4), 1263-1289. "
          "doi:10.1257/aer.20161923",
          "Bai, J. and Ng, S. (2008). Forecasting economic time series using targeted predictors. Journal of Econometrics 146(2), "
          "304-317. doi:10.1016/j.jeconom.2008.08.010",
          "Schorfheide, F. and Song, D. (2015). Real-time forecasting with a mixed-frequency VAR. Journal of Business and Economic "
          "Statistics 33(3), 366-380. doi:10.1080/07350015.2014.954707",
          "Efron, B., Hastie, T., Johnstone, I. and Tibshirani, R. (2004). Least angle regression. Annals of Statistics 32(2), 407-499.",
          "Chan, J. C. C. and Jeliazkov, I. (2009). Efficient simulation and integrated likelihood estimation in state space models. "
          "International Journal of Mathematical Modelling and Numerical Optimisation 1(1-2), 101-120."),
          ("nowcasting", "nowcast-evaluation", "at-risk", "bayesian-var"))
add_topic("component-bridges", "Component bridges: GDP nowcast from its components (GDPNow style)", """
    The Atlanta Fed's GDPNow nowcasts GDP bottom up: each expenditure component (consumption, business and housing
    investment, government, exports and imports, inventories) from its own monthly source data, then added up as the
    national accounts add them. ComponentBridge does the same with any of pymetrix's nowcasting models:

        ComponentBridge({"gc": Bridge("gc ~ gr + gemp"), "gi": Bridge("gi ~ gip + pmi"), "gg": Bridge("gg ~ gemp")},
                        levels={"gc": "c", "gi": "i", "gg": "g"}, name="gy")

    Each key is a component's quarterly growth series, each value its model (a bridge equation, MIDAS, a dynamic
    factor model, a quantile bridge or targeted predictors), fitted and nowcast exactly as it would be alone. Levels
    are the components' nominal level series: their shares in the quarter before weight the components.

    Nominal shares (the default) add up the shares times the components' growth rates: the growth of a chained
    Laspeyres index, exact for simple growth rates and, for log growth rates (400*dlog), short of it by half the
    shares' variance of the components' growth divided by 400 (0.005 points when two equal components grow 4 points
    apart). Chained contributions (aggregation="chained") build the BEA's Fisher index from the previous quarter's
    levels, the components' growth and, if given, their deflators' changes, and split its growth by the BEA's formula
    for contributions to percent change: the contributions add up to the aggregate exactly. Without deflators (or with
    all prices moving together) the two agree exactly for simple growth rates. What is approximate is the
    aggregation itself: the Fisher index of a few components, not of the BEA's hundreds of detailed series. A quarter
    whose previous quarter's levels are not yet published has them rolled forward by the components' nowcasts.

    The band combines the components' standard errors (each model's nowcast_density) through the aggregate's
    derivatives with respect to them and the correlation of their errors: estimated from the models' residuals (the
    default), assumed (correlation=0.3 for every pair), or estimated from a backtest of the component bridge
    (correlation=backtest, its component_errors()).

    nowcast_backtest scores the aggregate, and each component (component_scores, component_errors), day by day;
    nowcast_tracking splits each day's change in the aggregate by component, the change in its contribution, and
    within each component by release: a dynamic factor model's news figure by figure (by groups of series, or a
    release calendar's releases), any other model's new data, re-estimation, its own figure once published, and the
    change in its share. The parts add up to the change exactly (within(component) gives one component's parts).

    In the app, Estimate → Mixed frequency: fit each component's model, then Component bridge (GDPNow style)…, with
    the components written as component: model, e.g. gc: c_bridge; gi: i_bridge; gg: g_bridge; then Next ▸ Component
    nowcast…, Nowcast backtest by release day… or Track a nowcast….
    """, ("Higgins, P. (2014). GDPNow: a model for GDP 'nowcasting'. Federal Reserve Bank of Atlanta Working Paper 2014-7.",
          "Reinsdorf, M. B., Diewert, W. E. and Ehemann, C. (2002). Additive decompositions for Fisher, Törnqvist and geometric "
          "mean indexes. Journal of Economic and Social Measurement 28(1-2), 51-61.",
          "Whelan, K. (2002). A guide to U.S. chain aggregated NIPA data. Review of Income and Wealth 48(2), 217-233. "
          "doi:10.1111/1475-4991.00049",
          "Baffigi, A., Golinelli, R. and Parigi, G. (2004). Bridge models to forecast the euro area GDP. International Journal of "
          "Forecasting 20(3), 447-460. doi:10.1016/S0169-2070(03)00067-0"),
          ("nowcasting", "nowcasting-models", "nowcast-evaluation"))
add_topic("factor-analysis", "Principal components and factor analysis", """
    Many series often move together because a few forces drive them. Principal
    components (Estimate → Factors → Principal components…) find the weighted averages
    of the series that explain most of their variance, in order; they are descriptive,
    and the usual way of summarising a large panel of indicators by a few factors for a
    regression or a forecast. Bai and Ng's criteria suggest how many to keep.

    Factor analysis (Estimate → Factors → Factor analysis…) is a model: each series is a
    combination of a few common factors plus a part of its own, estimated by maximum
    likelihood. It separates the shared variation (communalities) from each series' own
    (uniquenesses) and tests whether the number of factors is enough. The factors are
    defined only up to a rotation: varimax makes the loadings close to zero or large
    while keeping the factors uncorrelated, promax lets them correlate. Scores estimate
    each observation's factors, by regression (Thomson) or by weighted least squares
    (Bartlett); Data → Add results to dataset… adds them as series.
    """, ("Jolliffe, I. T. (2002). Principal Component Analysis, 2nd ed. Springer. doi:10.1007/b98835",
          "Lawley, D. N. and Maxwell, A. E. (1971). Factor Analysis as a Statistical Method, 2nd ed. Butterworths.",
          "Bai, J. and Ng, S. (2002). Determining the number of factors in approximate factor models. Econometrica 70(1), 191-221. doi:10.1111/1468-0262.00273"),
          ("nowcasting",))
add_topic("surveillance-heatmaps", "Surveillance heatmaps", """
    A surveillance heatmap (Data → Statistics → Surveillance heatmap…) is the chart central banks and
    the IMF publish to watch many indicators at once: the indicators down the side, the
    dates across, and each cell coloured by how unusual that reading is. Each series is
    normalised over its own history: a z-score (distance from the mean in standard
    deviations), a robust z-score (from the median, in median absolute deviations, which
    one outlier hardly moves), a percentile rank from 0 to 100, its level, or its gap
    from a trend (the HP filter, Hamilton's filter or a trailing mean). The comparison is
    over a rolling window of periods, every period up to each date, or a fixed reference
    period (2010 to 2019). In formulas the same numbers are movzscore(x, n),
    movrzscore(x, n), movpctrank(x, n) and expzscore(x), exprzscore(x), exppctrank(x).

    Colour should mean the same thing on every row: Higher is better for flips the
    series where a high reading is good (growth, surveys), so red means worse
    everywhere; a z-score changes sign and a percentile rank p becomes 100 - p. Groups
    add each group's average and a composite row: the average of the groups, or weighted
    by the first principal component of the normalised indicators. Colour bands at
    (10, 25, 75, 90) colour by bands of cut-offs rather than a continuous scale, as a
    traffic-light table does; missing readings are hatched. Ordering the rows by
    clustering puts indicators that move together side by side (average linkage on one
    minus their correlation), with the dendrogram in the window. Quarterly indicators
    beside monthly ones are put on the monthly calendar, repeated through their quarter,
    shown in its last month only, or from the day they are released until the next
    (their publication lag, or, with a Release calendar under Advanced, the day the
    calendar says each was published, as Data as known on a day… cuts the data). K-means clusters of the dates, an MS-VAR's most likely
    regime or a recession dummy can be drawn as bands of colour above the dates.

    The Latest tab is each indicator's latest reading, where it stands, and how that
    changed over 3, 6 and 12 periods. Reports export the tables with coloured cells
    (Excel, Word and HTML) and the heatmap as a picture. The settings are kept with the
    step (in code, a SurveillanceSpec): File → Refresh data… and replaying the project
    draw the same heatmap on the new data.
    """, ("International Monetary Fund (2020). Global Financial Stability Report, October: the financial stability heatmaps (chapter 1).",
          "Aikman, D., Kiley, M., Lee, S. J., Palumbo, M. G. and Warusawitharana, M. (2017). Mapping heat in the U.S. financial system. "
          "Journal of Banking and Finance 81, 36-64. doi:10.1016/j.jbankfin.2017.04.013",
          "Rousseeuw, P. J. and Croux, C. (1993). Alternatives to the median absolute deviation. Journal of the American Statistical "
          "Association 88(424), 1273-1283. doi:10.1080/01621459.1993.10476408"),
          ("k-means-clusters", "distributions-and-moments", "factor-analysis", "trend-cycle-filters"))
add_topic("k-means-clusters", "K-means cluster analysis", """
    K-means (Estimate → Clusters → K-means clusters…) splits observations into k groups
    so that each is as close as it can be to its group's centre: it minimises the
    within-cluster sum of squared distances. Clustering the dates of a set of
    indicators finds regimes (expansion, slowdown, stress) without a model; clustering
    the series by their standardised paths finds the indicators that move together.
    Standardising first (the default) lets each series count equally whatever its units.

    The algorithm (Lloyd's) alternates two steps: each observation goes to its nearest
    centre, and each centre moves to the mean of its observations, until nothing moves.
    It finds a local minimum, so it starts several times from k-means++ centres (spread
    out at random, in proportion to the squared distance from those already chosen) and
    keeps the best; the seed fixes the starts, so the clusters are the same each time.
    Clusters are numbered in the order they first appear.

    The silhouette of an observation compares its mean distance to its own cluster (a)
    with that to the nearest other cluster (b): (b - a) / max(a, b), near 1 when it sits
    well inside its cluster, near 0 between two, negative when it is closer to another.
    Number of clusters (k-means)… fits each k in a range: the within-cluster sum of
    squares always falls as k rises, so look for the elbow where it stops falling
    steeply, and for a high mean silhouette. Next ▸ draws the clusters as a band above a
    surveillance heatmap.
    """, ("MacQueen, J. (1967). Some methods for classification and analysis of multivariate observations. Proceedings of the Fifth "
          "Berkeley Symposium on Mathematical Statistics and Probability 1, 281-297.",
          "Arthur, D. and Vassilvitskii, S. (2007). k-means++: the advantages of careful seeding. Proceedings of the 18th ACM-SIAM "
          "Symposium on Discrete Algorithms, 1027-1035.",
          "Rousseeuw, P. J. (1987). Silhouettes: a graphical aid to the interpretation and validation of cluster analysis. Journal of "
          "Computational and Applied Mathematics 20, 53-65. doi:10.1016/0377-0427(87)90125-7"),
          ("surveillance-heatmaps", "factor-analysis"))
add_topic("early-warning-signals", "Early-warning signals and ROC analysis", """
    An early-warning indicator is judged by how well it signals events before they
    happen: banking or currency crises, recessions, debt distress, defaults. Forecast → Evaluate →
    Evaluate early-warning signals… (early_warning(data, indicators, events) in code)
    ranks many candidates at once; the pieces are functions of their own.

    The target. Events is a 0/1 series, 1 in every period of a crisis. A signal is
    right if an event starts within the horizon: event_windows(events, horizon=8)
    marks the 8 periods before each event's first period as pre-event (Bussière and
    Fratzscher 2006), or a range such as (5, 12) leaves out the periods too close to
    call. The crisis periods are left out, and so are the post-event periods after
    each (post=4): indicators then behave as neither calm nor pre-crisis, the
    post-crisis bias. A period after one crisis and before the next is pre-event.
    Periods whose window runs past the end of the data, with no event seen, are left
    out: they may yet precede one. In a panel the windows are per country.

    The 2 x 2 table. With A signals followed by an event, B false alarms, C missed
    events and D quiet calm periods (Kaminsky, Lizondo and Reinhart 1998),
    classification_table(scores, target, threshold) gives the hit rate A / (A + C)
    (sensitivity, power), the false-alarm rate B / (B + D) = 1 - specificity, the
    precision A / (A + B), the negative predictive value, accuracy, balanced accuracy,
    F1, the Kuipers score or Youden's J (hit rate less false-alarm rate), the odds
    ratio AD / BC and KLR's noise-to-signal ratio, the false-alarm rate over the hit
    rate (below 1, the signals beat noise), with Wilson intervals for the proportions.

    The threshold. choose_threshold(scores, target) shows the whole trade-off and
    picks the threshold that minimises the policymaker's loss L(mu) = mu T1 P1 +
    (1 - mu) T2 P2 (Sarlin 2013), with T1 the share of events missed, T2 the
    false-alarm rate, P1 the share of pre-event periods and mu the weight on a missed
    event (a cost ratio c of a miss to a false alarm is mu = c / (1 + c)). Ignoring
    the indicator costs min(mu P1, (1 - mu) P2), so the absolute usefulness is that
    less L, and the relative usefulness is it as a share of that: 1 is a perfect
    indicator, 0 or less one not worth using. Alessi and Detken's (2011) version leaves
    out P1 and P2. With rare events, signals are useful only when mu is high: a
    policymaker who weighs a miss and a false alarm alike is better off never acting.
    The Youden index and the noise-to-signal ratio are the other criteria; the second
    needs a guard against thresholds so high that one lucky signal makes the ratio
    zero, so by default a tenth of the periods must signal (KLR searched thresholds
    signalling in 10 to 20 per cent).

    The ROC curve plots the hit rate against the false-alarm rate as the threshold
    moves; the area under it (AUROC) is the chance that a pre-event period scores
    higher than a calm one: 0.5 is no skill, 1 perfect, whatever the threshold or the
    policymaker's preferences (Drehmann and Juselius 2014). roc_analysis(scores,
    target) gives it with DeLong, DeLong and Clarke-Pearson's (1988) standard error
    and interval (Sun and Xu's 2014 algorithm), or a bootstrap: events and calm
    periods resampled separately, whole countries (a panel's periods are not
    independent), or blocks of consecutive periods, which give wider and more honest
    intervals for serially correlated signals. partial=0.2 adds the area at false-alarm
    rates up to 0.2, standardised as McClish (1989) does so that 0.5 is again no
    skill. roc_test(scores1, scores2, target) is DeLong's test that two indicators
    have the same AUROC on the same periods (correlated curves); with outcomes2, on
    different samples. Direction: an indicator such as reserves signals when low;
    "auto" takes the direction that discriminates, which flatters a useless indicator
    a little, since in sample it never scores below 0.5.

    Lead times. Each event is called if the indicator signalled at least once in its
    pre-event window; the lead time is the number of periods from the first such signal
    to the event, and the ranking gives the share of events called and the average lead.
    A model's fitted probability, a logit of the pre-event target on several
    indicators, is evaluated as one more indicator; its in-sample AUROC flatters it,
    as any in-sample fit does. early_warning(..., model="logit") (or "probit") fits it
    for you, on model_indicators, and ranks its probability as "logit model".

    Several at once. roc_compare({"a": a, "b": b, "c": c}, target) is DeLong, DeLong
    and Clarke-Pearson's chi-square test that K AUROCs measured on the same periods
    are equal: the areas' differences from a reference, weighted by the inverse of
    their covariance, with K - 1 degrees of freedom. It also gives each indicator
    against the reference (the first, or reference=), with Holm's (1979) adjustment
    for the K - 1 comparisons, and contrast= tests other hypotheses (the first against
    the average of the others: [1, -0.5, -0.5]). ew.compare_all() runs it on a ranking.
    partial=0.2 compares partial AUCs instead, by the paired bootstrap: DeLong's
    variance is for the whole area, and pROC does the same.

    Thresholds by country. Countries differ in level and spread: a credit gap of 5
    points is unusual in one and ordinary in another. threshold_by="entity" gives
    each country its own threshold, the same percentile of its own distribution of
    the indicator (Kaminsky, Lizondo and Reinhart 1998), and searches the common
    percentile, from 1% to 99%, by the same criterion; each country's level is in the
    result. The AUROC is then that of each reading's percentile rank in its country.

    Out of sample. In-sample figures flatter: the threshold, the direction and a
    model's coefficients are all chosen on the periods they are judged on. With
    origins="2000Q1", each period from then on is scored with the threshold (and
    model) chosen from the data up to the period before it. An outcome is used only
    once its window has passed: whether a quarter preceded a crisis within 8 quarters
    is known 8 quarters later, a publication lag equal to the horizon, so nothing is
    learnt from the future (Alessi and Detken 2011, 2018; Holopainen and Sarlin 2017). The
    estimate is recursive (all the data so far) or, with window=40, rolling; a period
    is scored once min_events events are known, and countries' percentiles use only
    their history to date. The result's out_of_sample compares the out-of-sample
    AUROC (with its interval), hit and false-alarm rates, usefulness and events called
    with the in-sample ones; the gap is the measure of overfitting. fixed_thresholds=
    judges a rule of thumb held fixed (a credit gap above 2 points, say) instead.
    """, ("Kaminsky, G., Lizondo, S. and Reinhart, C. M. (1998). Leading indicators of currency crises. IMF Staff Papers 45(1), 1-48.",
          "Bussière, M. and Fratzscher, M. (2006). Towards a new early warning system of financial crises. Journal of International "
          "Money and Finance 25(6), 953-973.",
          "Alessi, L. and Detken, C. (2011). Quasi real time early warning indicators for costly asset price boom/bust cycles: a role "
          "for global liquidity. European Journal of Political Economy 27(3), 520-533.",
          "Sarlin, P. (2013). On policymakers' loss functions and the evaluation of early warning systems. Economics Letters 119(1), 1-7.",
          "Holopainen, M. and Sarlin, P. (2017). Toward robust early-warning models: a horse race, ensembles and model uncertainty. "
          "Quantitative Finance 17(12), 1933-1963.",
          "Alessi, L. and Detken, C. (2018). Identifying excessive credit growth and leverage. Journal of Financial Stability 35, 215-225.",
          "Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics 6(2), 65-70.",
          "Drehmann, M. and Juselius, M. (2014). Evaluating early warning indicators of banking crises: satisfying policy requirements. "
          "International Journal of Forecasting 30(3), 759-780.",
          "DeLong, E. R., DeLong, D. M. and Clarke-Pearson, D. L. (1988). Comparing the areas under two or more correlated receiver "
          "operating characteristic curves: a nonparametric approach. Biometrics 44(3), 837-845.",
          "Sun, X. and Xu, W. (2014). Fast implementation of DeLong's algorithm for comparing the areas under correlated receiver "
          "operating characteristic curves. IEEE Signal Processing Letters 21(11), 1389-1393.",
          "McClish, D. K. (1989). Analyzing a portion of the ROC curve. Medical Decision Making 9(3), 190-195.",
          "Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. Journal of the American "
          "Statistical Association 22(158), 209-212."),
          ("forecast-workflow", "surveillance-heatmaps"))
add_topic("data-connectors", "Data connectors", """
    Data services are read through connectors, each named by the start of an address:
    fred:// for FRED (and ALFRED's vintages), philly:// for the Philadelphia Fed's
    Real-Time Data Set for Macroeconomists (philly://ROUTPUT?vintage=1998Q4), ecb-rtd:// for the ECB's
    Real-Time Database for the euro area (ecb-rtd://Q.S0.S.G_GDPM_TO_C.E?vintage=2020-01-31), oecd-rev:// for the
    OECD's revisions database (oecd-rev://USA.Q.B1GQ_Q?vintage=2009-03-31), bbk-rt:// for the Bundesbank's
    real-time data for Germany (bbk-rt://Q.DE.Y.A.AG1.CA010.A.I?vintage=2020-01-31), ons-rt:// for
    the ONS's revisions triangles (ons-rt://ABMI?vintage=2009-01-31), boc-rt:// for the Bank of
    Canada's real-time data (boc-rt://GDP?vintage=2009-06-30), statcan-rt:// for Statistics Canada's GDP
    vintages (statcan-rt://GDP?vintage=2020-06-30), worldbank:// for the World Bank's
    indicators, sdmx:// for the ECB, Eurostat, the OECD, the IMF, the BIS, the Pacific
    Data Hub (SPC .Stat: sdmx://SPC/DF_CPI/A.FJ.INF._T is Fiji's inflation), the
    Australian Bureau of Statistics (ABS: sdmx://ABS/CPI/1.10001.10.50.Q is the CPI), the
    Deutsche Bundesbank (BBK), the ILO (ILO, ILOSTAT's data), the UN Statistics Division
    (UNSD: the SDG Global Database and UNdata) or an institution's own SDMX service, dbnomics:// for DBnomics, which gathers many
    providers' series (dbnomics://IMF/CPI/M.FJ.PCPI_IX), statcan:// for Statistics
    Canada's vectors (v and a number, shown on every table: statcan://v62305752 is real
    GDP), boc:// for the Bank of Canada's Valet series (boc://V39079,FXUSDCAD), the Rates
    and markets sources (treasury:// for the U.S. Treasury's yield curves, bill rates, debt
    and auctions, nyfed:// for the New York Fed's SOFR, EFFR and other reference rates,
    operations and SOMA holdings, gsw:// for the Federal Reserve Board's Gürkaynak-Sack-Wright
    curves, ofr:// for the OFR's Financial Stress Index and Short-term Funding Monitor, mof://
    for Japan's JGB yields and boj:// for the Bank of Japan's API: boj://FM01'STRDCLUCON),
    the Emerging markets central banks (bcb:// for the Banco Central do Brasil's SGS series
    by number: bcb://432 is the Selic target, bcb://433 the IPCA; bcrp:// for the Banco
    Central de Reserva del Perú's BCRPData codes: bcrp://PD04637PD, the interbank exchange
    rate; hkma:// for the Hong Kong Monetary Authority's HIBOR fixings, Exchange Fund
    yields, Monetary Base and exchange rates: hkma://hibor_3m), and those plugins add. None
    of these needs a key; the HKMA's terms allow non-commercial use only. Statistics
    Canada's series are read by code; the Rates and markets sources, with ready-made ECB
    and Bank of Canada series, are one source in Data → Get data…, and the Emerging markets
    banks another. A series read through
    DBnomics is described as the original provider's ("International Monetary Fund
    (IMF) / CPI via DBnomics"), with the provider's terms of use and the DBnomics address
    it came from. File → Load from connector…
    writes the address from a provider, the series codes and the periods wanted; the
    same address typed as the path in File → Load data…, or given to Dataset.read in
    code, reads the same data.

    Every series records where it came from and, where the provider says, when the data
    were released: its vintage. Where a provider keeps earlier releases (FRED through
    ALFRED), a vintage date gives the data as published that day, so an analysis can be
    repeated with what was known then. A project keeps the data as it was read: it
    opens with the same numbers when the provider has revised them since. File →
    Refresh data… reads the sources again, runs again the steps that changed the data
    and recomputes the results that use it.

    Data → Get data… finds the codes (see Get data): choose the Source, search by words
    or browse its tree (FRED's categories, the World Bank's sources and topics, a long
    topic in a folder for each indicator-code prefix, NY., SL., ...; DBnomics' providers
    and datasets; an SDMX provider's dataflows, in the provider's own category folders
    where it publishes useful ones, else in a folder for each family such as the IMF's
    "Monetary and Financial Statistics (MFS)", else by the first part of their IDs), and
    see each series' metadata before reading it. For SDMX, a dataflow's dimensions each
    get a list of codes, which a box above them narrows to the codes whose names or
    descriptions hold its words; the series key is previewed as it is built (a dimension
    with nothing chosen is any code). The World Bank's countries are chosen in their own
    list (none: all). Read records Dataset.read with the address, so the script replays
    without the dialog. In code: pymetrix.connectors.search("worldbank", "gdp per
    capita"), browse(...) and structure("sdmx", "ECB/EXR").key(FREQ="M", CURRENCY=["USD",
    "GBP"]).

    FRED's search needs an API key (free from FRED): set FRED_API_KEY, or type it in Get
    data, where it is kept for the session (or, ticked, in the system keychain). Reading
    FRED series by ID uses the key too, through FRED's web service, which also gives each
    series' title, units and frequency. Without a key pymetrix tries FRED's public
    download, which FRED's site now refuses to programs (HTTP 403, Access Denied): the
    error then says to get a free key and set FRED_API_KEY or enter it here.
    Searches are kept on disk for a day and lists of categories, indicators, dataflows
    and structures for a week (in ~/.pymetrix/cache/connectors), so browsing again is
    quick; tick "Ask again" to skip them. A key is never written there.
    """, (), ("nowcasting", "get-data"))
add_topic("get-data", "Get data: browse and search data stores", """
    Data → Get data… finds series in any store pymetrix can read that has a catalogue,
    registered beside its reader, and reads the ones chosen. Those with one are the SDMX
    providers (the ECB, Eurostat, the OECD, the IMF, the BIS, the Pacific Data Hub, the
    ABS, the Bundesbank, the ILO, the UN Statistics Division and any registered with
    structure_url=), FRED and ALFRED, the World Bank, DBnomics, the Philadelphia Fed's
    Real-Time Data Set, and those plugins add, such as a TimeSeriesDesk database
    (pymetrix-timeseriesdesk). Statistics Canada and the Bank of Canada have none yet and are
    read by code (File → Load from connector…).

    Choose the Source, then browse its tree (an SDMX provider's dataflows in folders,
    FRED's categories, the World Bank's sources and topics, DBnomics' providers and
    datasets) or type words and Search. The facets beside the search box narrow it: an
    SDMX provider, FRED's frequency, a World Bank source, a TimeSeriesDesk frequency, dataset or
    topic, with counts where the store gives them. Results come a page at a time; More
    results asks for the next. Selecting one shows its metadata before anything is
    read: title, units, frequency, first and last observation, last update, the source
    and its licence or terms, and for FRED the dates of ALFRED's vintages. An SDMX
    dataflow shows its dimensions instead: choose codes for each and Add key to basket.
    The box above them finds codes by words (united states, current account) in their
    names and descriptions, so a long list such as the IMF's countries need not be
    scrolled. The World Bank's indicators are read for every country unless some are
    chosen in its Countries list (none: all), which becomes country=TON;WSM in the
    address. (Browse series…, in File until 0.1.0a30, did these two.)

    Double-click a series, or Add to basket, to collect it. Each series in the basket
    has a short name made from its code (PCPI_LOC.M becomes pcpi_loc_m); edit it
    before reading. The box under the basket shows the steps Read will record: one
    Dataset.read for each address (series of one frequency are read together, an SDMX
    key or a Philadelphia Fed variable on its own), with names={code: name} where a
    short name differs from the reader's own. Read records them as File → Load from
    connector… does, so the script replays without the dialog, the catalogue or the
    cache. Browsing itself is not a step.

    Every question to a store is asked off the interface thread, so a slow store does
    not freeze the app; Cancel stops waiting (the answer, when it comes, is thrown
    away). Answers are remembered for the session, and the providers' answers are kept
    on disk for a day (searches) or a week (lists and structures), up to 64 MiB, the
    oldest going first; Clear cache forgets both, as does
    pymetrix.catalogues.clear_cache() in code. Tick Ask again to skip them.

    FRED's browsing and search need an API key. Type it in the dialog: it is kept for
    the session, or, with Remember in the system keychain ticked, in the operating
    system's keychain (Windows Credential Manager, the macOS Keychain, the Secret
    Service on Linux; needs the keyring package), where later sessions find it. A key is
    never written to a project, a script, the cache or a log. In code:
    pymetrix.connectors.remember_api_key("fred", key) and forget_api_key("fred").

    In code, pymetrix.catalogues.catalogue("fred").search("unemployment rate") gives a
    page of descriptions, describe("UNRATE") one series, children("") the tree, and
    catalogue("sdmx").dimensions("ECB/EXR") a dataflow's dimensions. A plugin registers
    its own with register_catalogue(scheme, cat) beside register_reader.
    Saved requests (a named set of series to read again) and keeping a snapshot of the
    data with them are planned, not yet built.
    """, (), ("data-connectors", "real-time-data"))
add_topic("large-data", "Large Parquet data", """
    pymetrix keeps a dataset in memory, so a Parquet file larger than memory, or than is
    comfortable, is read in part: only the columns and rows needed. pyarrow does the
    reading (pyarrow.dataset), from one file or a folder of files partitioned by their
    folder names (year=2010/country=DEU/...).

    Look first, without reading data: pymetrix.io.scan("big.parquet") gives the rows,
    row groups and files, and each column's type, smallest and largest value and
    missing values, from the files' footers. Then read part of it:
    Dataset.read("big.parquet", columns=["gdp", "cpi"], where="country in ['DEU', 'FRA']
    and gdp > 0", span=("2000Q1", "2019Q4")). The time and entity columns are always
    read; so are the columns the condition uses, dropped afterwards if not asked for.

    What is pushed down to pyarrow: comparisons of a column with a value (x > 3,
    country == 'DEU', x != 0), in [...] and not in [...], and, on the time axis and date
    columns, < <= > >= with a period or date in quotes; joined by and (each part that
    can be pushed is) or by or (when every part can). span= is pushed the same way. A
    partition folder or a row group whose statistics show no row can match is not read,
    so a condition on a column the file is sorted or partitioned by saves the most.
    What is not pushed: arithmetic and functions (log(x) > 1), comparisons of two
    columns, not, and ==, != and in on periods and dates. Those parts are applied to the
    rows read, and the whole condition is then applied exactly as Dataset.select applies
    it, so the rows kept are those reading the whole file and selecting would keep. The
    load's provenance (meta.extra["loads"]) says what was read: the columns, condition
    and span, the filter pushed down, the parts applied after reading, and the rows, row
    groups and files read against those in the data.

    In the app, File → Load data… on a Parquet file larger than 100 MB shows Part of a
    large file: the columns to tick, a row condition and the first and last periods.

    Projects keep a dataset as it was read: a selection is saved as selected, not the
    whole file. For a read too large to copy into the project, untick Keep a copy in the
    project (embed=False in code): the project keeps the file's path and a fingerprint
    of its contents (from each file's size and footer), reads the file again on opening,
    and refuses to open if the file has changed or gone, rather than compute other numbers
    without saying so; load_project(path, changed_data="read") reads it as it is now. A project
    that is not trusted (not saved by you, nor opened with trust=True) does not look at the
    file: the load is listed as not computed until you compute it.

    Everything after reading is in memory as before: estimation, models and matrices
    (dense) work on the rows and columns read. The known gaps page lists what a lazy
    engine would add.
    """, ("Apache Parquet. File format. https://parquet.apache.org/docs/file-format/",),
    ("samples", "data-connectors", "programs-and-projects"))
add_topic("algebraic-notation", "Algebraic notation", """
    Equations can be shown as an economist writes them: cₜ = β₀ + β₁ yₜ + β₂ cₜ₋₁ + εₜ
    for the formula c ~ y + c[-1]. Turn it on with View → Algebraic notation, or
    set_notation("algebraic") in code. Summaries are then titled with the equation and
    their coefficients labelled β₀, β₁ and so on, and notebooks typeset equations. Every
    fitted equation's window has an Equation tab with the code, algebraic, estimated and
    LaTeX forms whichever notation is on.

    Parameters with Greek names, typed as α and β or spelled out as alpha and beta, show
    as Greek letters; a parameter's digits and anything after an underscore become
    subscripts (b1 is b₁, phi_pi is φ_π). Time is a subscript (c[-1] is cₜ₋₁), and d(),
    dlog() and pch() show as Δ, Δlog and %Δ. A parameter's or series' own symbol, set in
    its metadata, is used instead when given.

    Notation only changes what is shown: scripts, generated code and saved projects keep
    the formulas as typed, so a project means the same whichever notation is on.
    """, (), ("least-squares", "model-solution"))
add_topic("chart-look", "How charts look", """
    Every PyMetrix chart has one look, in the app, scripts, notebooks, reports and saved
    files: a light grey grid of major lines behind the data (on bar charts across the
    values only), no top or right frame, short ticks pointing outwards, and series in
    the Okabe-Ito colours, in a fixed order, which stay distinct with the common kinds of
    colour blindness. Text is in the app's own font in the app and in DejaVu Sans
    elsewhere. A theme (publication, teaching, policy, monochrome) changes sizes, colours
    and fonts on top of this look; Edit… styling comes after that.

    The look is set for PyMetrix's charts only: matplotlib's global settings, and so your
    own matplotlib plots, are left as you set them. Under a dark app palette charts are
    drawn on the window's colour with light text, and dark greys such as an "actual" line
    turn light; anything copied, saved or put in a report is light. Charts are drawn at
    the screen's full resolution, and a chart's size in inches never changes with the
    screen or the theme.

    Series are named as the data describe them: a panel of its own is titled by label,
    name and units ("Log of GDP (ly), log of currency units"), a legend gives label and
    name, and impulse responses, variance decompositions and historical decompositions
    name the variables and shocks the same way, from the data the model was fitted on. A
    DSGE model's responses use the descriptions of its variables and shocks: Dynare's
    long_name, an IRIS file's descriptions, a template's. A series without a label keeps
    its name. A label too long for its panel is shortened and given in full in the
    footnote.

    Missing periods of a dated line or band, a blank value or a period left out of the
    dates, keep their place on the date axis. The figure option gaps (Edit… → Titles,
    shading and marks → Missing periods, or with_options(gaps=...)) says how they are drawn:
    "break" (the default) leaves a gap, so no observation is implied; "connect" draws a
    straight line across, for drawing only. New charts take the session's default,
    set_figure_defaults(gaps="connect") (figure_defaults() reads it; reset=True restores
    "break") or Edit → Preferences… (its Charts section), which the app keeps
    for the next start and records in the session's script, so the script draws the same
    charts elsewhere; a chart keeps the value it was made with. A forecast's interval
    starts at the first forecast period either way; its central path joins the last actual
    value.
    """, ("Okabe, M. and Ito, K. (2008). Color Universal Design (CUD): how to make figures and presentations that are friendly to colorblind people. J*Fly, jfly.uni-koeln.de/color.",), ())
add_topic("chart-data", "The numbers behind a chart", """
    Every principal chart can be rebuilt from its numbers, unrounded, without drawing it
    or reading a formatted table. result.plot_data(kind) (or plot_data(result, kind) for
    any result with plot methods) calls the result's own plot method and reads the series
    off the figure it returns, so the numbers are exactly the ones drawn. It gives a
    PlotData: data (every series drawn, side by side; a heat map as its table, rows the
    indicators and columns the periods), series (one row per column: panel, layer, legend
    label, role such as history, central, lower, upper, median, at risk, contribution or
    total, a band's coverage, a quantile's level, units and transformation), marks (zero
    lines, thresholds, the dashed line where a forecast starts), forecast_start, missing
    (where nothing is drawn: a gap stays a gap, never a zero), and the result's
    provenance. to_frame() gives the long form, one row per value with its description.

    The kinds: a surveillance heat map's "heatmap" (group=), "latest" and "dendrogram";
    a fan chart's "fan" (history=); a stochastic simulation's "fan" (Solution.fan's
    options); at risk's "distribution" and "term_structure"; a debt path's "path",
    "decomposition" (style=) and "financing" (pymetrix-fiscal); a disaggregation's
    "series"; a pseudo-disaggregation study's and an average of disaggregations'
    "comparison". plot_kinds(result) lists a result's kinds. Several numbers also have
    accessors of their own, which plot_data's numbers match: SurveillanceHeatmap.values,
    raw, history and weights; FanChart.band_edges() and quantiles(); Solution.bands()
    and quantiles(); AtRisk.quantiles(h) and at_risk(h); DebtPath.decomposition(style);
    FittedDisaggregation.series; DisaggregationStudy.actual and fits.

    Display settings never change the numbers: a table's decimals, a heat map's cell
    format, pandas' display precision, a figure's limits or theme. A result saved with
    save_result keeps each chart's data, so load_result(path).plot_data(kind) gives the
    same values, labels, units and provenance without the live result. A result made from
    data marked confidential exports a provenance that counts rows and never names them.
    Colour bands, thresholds of concern, house styles and spreadsheet templates stay with
    the application that uses the numbers.
    """, (), ("chart-look", "fan-charts"))
add_topic("defaults", "Defaults, and other packages' defaults", """
    Results that differ from another package's usually differ in a default, not in the
    method. These are PyMetrix's defaults where packages are known to differ; set the
    option shown to match. Where a comparison is not listed, check the other package's
    documentation before comparing numbers.

    Robust (White) standard errors: HC1, scaled by n/(n-k), as Stata's vce(robust).
    R's sandwich::vcovHC defaults to HC3 (cov="hc3"); its type = "HC1" is White here.
    Cluster-robust: the G/(G-1) x (n-1)/(n-k) small-sample factor, as Stata.

    Newey-West (HAC): Bartlett kernel with floor(4(n/100)^(2/9)) lags, scaled by
    n/(n-k); give hac_lags to fix the lag. Stata's newey has no default lag.

    ADF unit-root test: lags chosen by AIC up to 12(n/100)^(1/4). EViews chooses by the
    Schwarz criterion (lags="bic" matches it); Stata's dfuller uses no lags unless told.

    VAR residual covariance: degrees-of-freedom adjusted (divided by T - k), as
    statsmodels; impulse responses and their bands use it. Stata's var divides by T
    unless dfk is given, so its responses are slightly smaller.

    SUR and 3SLS: residual covariance divided by n, as Stata's sureg and reg3 without
    dfk; df_correction=True divides by sqrt((n - k_i)(n - k_j)).

    HP filter: lambda = 1600 (f/4)^2, that is 100, 1600 and 14,400 for annual,
    quarterly and monthly data, as EViews; power=4 gives Ravn and Uhlig's rule.

    Seasonal adjustment: STL by default (no external program); X13() uses the Census
    Bureau's X-13ARIMA-SEATS, which statistical offices and EViews use; TramoSeats()
    runs TRAMO-SEATS in Eurostat's JDemetra+ 3 (Java), the ESS's reference software.
    Both are in the pymetrix-seasonal plugin.

    Bayesian VAR: Minnesota prior with tightness 0.2 and lag decay 2, in conjugate
    form, as in Giannone, Lenza and Primiceri; other packages' Minnesota priors differ
    in their scaling, so compare hyperparameters with care.

    At risk (at_risk): the 5% quantile (Adrian, Boyarchenko and Giannone), quantile
    regressions at 5, 25, 50, 75 and 95 per cent, and a skewed t matched to the 5, 25,
    75 and 95 per cent ones by least squares, as R's atRisk (whose shape is bounded in
    [-1, 1]; ours is not). Bootstrap bands: 999 block-bootstrap draws, blocks of the
    horizon or 4 periods if longer, 90 per cent percentile bands; Adrian, Grinberg,
    Liang and Malik use 10,000 draws (Bootstrap("block", draws=10000)).

    Coefficient tests: t distributions for single-equation least squares, quantile and
    robust regression and MIDAS; normal (z) for systems, GMM and maximum likelihood.
    params.interval() uses the same distribution as the summary's p-values. Intervals
    and bands are 95 per cent unless stated (fan charts 30, 60 and 90).
    """, (), ("least-squares", "unit-roots", "var", "systems", "trend-cycle-filters", "seasonal-adjustment", "bayesian-var", "at-risk"))
add_topic("ardl", "ARDL models and the bounds test", """
    An autoregressive distributed lag (ARDL) model regresses a series on its own lags and
    on current and lagged values of other series. Its long-run multipliers, the sums of
    each regressor's coefficients divided by one less the sum of the autoregressive
    coefficients, describe the level relationship the series settle into.

    Pesaran, Shin and Smith's bounds test asks whether such a level relationship exists
    without first deciding whether each series is I(0) or I(1): an F test whose critical
    values lie between two bounds, the all-I(0) and the all-I(1) cases. Above the upper
    bound there is a relationship; below the lower bound there is not; between them the
    test cannot decide. The error-correction form rewrites the model in differences
    with the lagged levels: the coefficient on the lagged dependent level is the speed
    at which deviations from the long run close.
    """, ("Pesaran, M. H., Shin, Y. and Smith, R. J. (2001). Bounds testing approaches to the analysis of level relationships. Journal of Applied Econometrics 16(3), 289-326. doi:10.1002/jae.616",
          "Pesaran, M. H. and Shin, Y. (1999). An autoregressive distributed-lag modelling approach to cointegration analysis. In Strøm, S. (ed.), Econometrics and Economic Theory in the 20th Century: The Ragnar Frisch Centennial Symposium, 371-413. Cambridge University Press. doi:10.1017/CCOL0521633230.011"),
          ("cointegration", "unit-roots"))
add_topic("markov-switching", "Markov-switching models", """
    A Markov-switching regression lets the intercept, and optionally the coefficients and
    the error variance, take different values in a small number of unobserved regimes:
    expansion and recession, high and low inflation. Which regime holds in a period is
    not observed; it follows a Markov chain whose transition probabilities are estimated
    with the coefficients, by maximum likelihood with Hamilton's filter.

    The transition matrix gives the probability of moving from each regime to each other
    one; the expected duration of a regime is one over the probability of leaving it.
    Filtered probabilities use the data up to each period; smoothed probabilities use
    the whole sample. The likelihood often has several local maxima, so the fit tries
    random starting values (seeded, so results repeat). Regimes are numbered in the order
    estimated: read each regime's coefficients before naming it.
    """, ("Hamilton, J. D. (1989). A new approach to the economic analysis of nonstationary time series and the business cycle. Econometrica 57(2), 357-384. doi:10.2307/1912559",
          "Kim, C.-J. and Nelson, C. R. (1999). State-Space Models with Regime Switching. MIT Press. doi:10.7551/mitpress/6444.001.0001"),
          ("state-space",))
add_topic("markov-chains", "Markov chains: discretised processes and estimated transition matrices", """
    A finite Markov chain moves between a fixed set of states; the probability of moving
    from state i to state j next period depends only on i, and the transition matrix P
    collects them, each row summing to one. MarkovChain(P) holds a chain and reports how
    it behaves in the long run.

    Two states communicate when each can be reached from the other. The communication
    classes partition the states; a class the chain cannot leave is recurrent, the others
    transient. An irreducible chain has a single class. A class's period is the greatest
    common divisor of the lengths of the cycles through it, and the class is aperiodic
    when that is one. Each recurrent class has one stationary distribution, so the chain
    has a unique one when it has one recurrent class (stationary_distributions() gives one
    per class otherwise). An irreducible, aperiodic chain is ergodic: whatever the start,
    the distribution of the state converges to the stationary one. The spectral gap,
    1 - |lambda_2| for the second-largest eigenvalue in modulus, says how fast; the mixing
    time is the first period at which the distribution is within a total variation distance
    of 0.25 (or a tolerance given) of the stationary one from every starting state.

    Discretising a process. Models solved on a grid (income risk in heterogeneous-agent
    models, a productivity process in a dynamic programme) replace a continuous AR(1),
    y' = (1 - rho) mean + rho y + e with e ~ N(0, sigma^2), by a chain on n states.
    rouwenhorst(n, rho, sigma) spaces the states evenly over sqrt(n - 1) unconditional
    standard deviations either side of the mean and builds P from a two-state chain; its
    mean, variance and first-order autocorrelation are the process's exactly, for any rho,
    which makes it the method for persistent processes. tauchen(n, rho, sigma) spaces the
    states over width (3 by default) standard deviations and gives each move the normal
    probability of the interval around the state moved to; with rho near one it needs many
    states. tauchen_hussey(n, rho, sigma) puts the states at Gauss-Hermite nodes and weights
    them by quadrature; floden=True uses Flodén's base standard deviation, better when rho
    is high. tauchen_var(n, A, cov) discretises a VAR(1) on a product grid, first making
    correlated innovations independent with the Cholesky factor of cov, so the order of
    the variables matters then. Each returns a MarkovChain whose values hold the states'
    levels; moments() compares its mean, standard deviation and autocorrelation with the
    process's.

    Estimating a transition matrix. transition_matrix(data, "rating") counts the moves
    between consecutive periods in a series of states: credit ratings of firms, workers'
    labour-market status, regimes. In a panel each entity is its own sequence; a gap in
    its periods or a missing state breaks it. The maximum-likelihood estimate of P_ij is
    the share of moves from i that go to j, with standard error sqrt(P_ij (1 - P_ij) / n_i),
    n_i the moves from i (Anderson and Goodman 1957). homogeneity= tests that the matrix is
    the same throughout, by period, in blocks of periods or across groups a series defines:
    a likelihood ratio, chi-squared with sum_i (G_i - 1)(k_i - 1) degrees of freedom (G_i the
    groups in which state i is left, k_i the states it moves to). The estimate's chain gives
    the long-run distribution across ratings, and an absorbing state (default) shows as a
    recurrent class of its own.
    """, ("Tauchen, G. (1986). Finite state Markov-chain approximations to univariate and vector autoregressions. Economics Letters 20(2), 177-181.",
          "Rouwenhorst, K. G. (1995). Asset pricing implications of equilibrium business cycle models. In Cooley, T. F. (ed.), Frontiers of Business Cycle Research, 294-330. Princeton University Press.",
          "Tauchen, G. and Hussey, R. (1991). Quadrature-based methods for obtaining approximate solutions to nonlinear asset pricing models. Econometrica 59(2), 371-396.",
          "Flodén, M. (2008). A note on the accuracy of Markov-chain approximations to highly persistent AR(1) processes. Economics Letters 99(3), 516-520.",
          "Kopecky, K. A. and Suen, R. M. H. (2010). Finite state Markov-chain approximations to highly persistent processes. Review of Economic Dynamics 13(3), 701-714.",
          "Anderson, T. W. and Goodman, L. A. (1957). Statistical inference about Markov chains. Annals of Mathematical Statistics 28(1), 89-110.",
          "Levin, D. A. and Peres, Y. (2017). Markov Chains and Mixing Times, 2nd ed. American Mathematical Society."),
          ("markov-switching",))
add_topic("inequality-and-mobility", "Inequality and mobility", """
    inequality(data, "income", weights="weight") measures how unequally a series is
    distributed across the units of a survey, each counting by its weight. The Lorenz curve
    plots the cumulative share of the total held by the poorest fraction of the population;
    the Gini coefficient is one less twice the area under it (0 when everyone has the same,
    1 when one unit has everything). For a sample it equals the weighted mean absolute
    difference between units over twice the mean. Negative values (net worth) are allowed
    when the total is positive; the curve then dips below zero and the Gini can exceed 1.

    Theil's T and L are generalised-entropy indices: T, sum w (x/mu) log(x/mu), weighs the
    top of the distribution more; L, the mean log deviation sum w log(mu/x), the bottom.
    Atkinson's index with inequality aversion epsilon is the share of the total that could
    be given up, if the rest were shared equally, without lowering social welfare; the
    higher epsilon, the more the bottom counts. Top shares give the share of the total held
    by the richest fractions (the top 10%, the top 1%), a unit at the cut split between the
    groups. Percentile ratios such as P90/P10 compare two points of the distribution; a
    weighted percentile is the smallest value whose cumulative weight share reaches it, so a
    unit of weight 3 counts as three of weight 1. Theil's L and Atkinson's index with epsilon
    of 1 or more need positive values; they are left missing, with a note, otherwise.

    Standard errors come from the bootstrap: the units are drawn again with replacement,
    each with its weight, and every measure recomputed (draws times, from seed). A survey's
    design is kept by drawing its clusters (primary sampling units, cluster=) instead, and
    with strata= by drawing n_h - 1 of each stratum's n_h clusters and rescaling the weights,
    Rao and Wu's bootstrap. The interval is the percentile interval of the draws.

    Mobility. mobility(data, "parent_income", "child_income") ranks each unit in both
    distributions (weighted percentile ranks, ties at their mid-rank). The rank-rank slope,
    the destination's rank regressed on the origin's, is 1 when ranks persist and 0 when the
    destination is unrelated to the origin; the expected rank at the origin's 25th percentile
    measures absolute upward mobility. The matrix of moves between quantile groups (quintiles
    by default) is summarised as mobility_indices(P) summarises any transition matrix: the
    trace index (n - trace P) / (n - 1) of Shorrocks, and the determinant index
    1 - |det P|^(1/(n - 1)), both 0 when no one moves and 1 when every row is the same;
    the eigenvalue index, the chain's spectral gap 1 - |lambda_2|; and Bartholomew's mean
    number of groups crossed. mobility_indices takes a matrix, a MarkovChain or a transition
    matrix estimated by transition_matrix (labour-market or rating transitions).
    """, ("Atkinson, A. B. (1970). On the measurement of inequality. Journal of Economic Theory 2(3), 244-263.",
          "Shorrocks, A. F. (1980). The class of additively decomposable inequality measures. Econometrica 48(3), 613-625.",
          "Shorrocks, A. F. (1978). The measurement of mobility. Econometrica 46(5), 1013-1024.",
          "Rao, J. N. K. and Wu, C. F. J. (1988). Resampling inference with complex survey data. Journal of the American Statistical Association 83(401), 231-241.",
          "Chetty, R., Hendren, N., Kline, P. and Saez, E. (2014). Where is the land of opportunity? The geography of intergenerational mobility in the United States. Quarterly Journal of Economics 129(4), 1553-1623.",
          "Cowell, F. A. (2011). Measuring Inequality, 3rd ed. Oxford University Press."),
          ("markov-chains",))
add_topic("unit-roots", "Unit roots and stationarity", """
    A series with a unit root has shocks that never die out, and regressions between
    such series can be spurious. ADF, Phillips-Perron and DF-GLS test the null of a
    unit root; KPSS tests the null of stationarity; Zivot-Andrews allows one break at an unknown date and Perron's
    test one at a known date. Ng and Perron's M tests and Elliott, Rothenberg and Stock's point-optimal test detrend
    by GLS for better power and size.
    Cointegration (Engle-Granger, Phillips-Ouliaris, Johansen) asks whether a
    combination of unit-root series is stationary.

    ADF's and Engle-Granger's critical values and p-values are MacKinnon's response surfaces, which are asymptotic; in
    short samples (13 to 30 observations) they are far off, and the lag search moves them further. Choose Critical
    values: simulated to simulate them for the sample instead: random walks of the sample's length, each tested exactly
    as the data are (the same trend terms and lag rule). The p-value then has a Monte Carlo standard error, shown with
    it; more draws make it smaller. Impulse or break dummies in Engle-Granger's levels regression go in Exog, and enter
    every simulated regression as given.

    In panels, short series make single-series tests weak, so tests pool across
    entities. Fisher-type tests (Maddala and Wu; Choi) combine the entities' ADF
    p-values; their null is that every series has a unit root, and rejection means at
    least some are stationary. Im, Pesaran and Shin average the entities' ADF
    t-statistics, with the same null and alternative. Levin, Lin and Chu pool the ADF
    regressions with one common coefficient, so their alternative is that every series
    is stationary with the same persistence: a strong assumption, though the test is
    powerful when it holds. These tests assume the entities are independent; a common
    shock, such as a world business cycle, makes them reject too often. Pesaran's CIPS
    test adds the cross-section average to each entity's ADF regression to absorb one
    common factor, and is the usual choice for macroeconomic panels; it takes unbalanced panels, with the null simulated
    for the same missing periods. Breitung's test pools like Levin, Lin and Chu but needs no bias adjustment, so it keeps
    its power when the series have trends; Breitung and Das's robust version allows a common factor (it needs many
    entities and more periods than entities). Hadri's test reverses the null (every series stationary)
    by averaging the entities' KPSS statistics; with autocorrelated errors it rejects
    far too often unless a long-run variance is used (give lags).
    """, ("Hamilton, J. D. (1994). Time Series Analysis, chapters 17 (\"Univariate processes with unit roots\"), 18 (\"Unit roots in multivariate time series\") and 19 (\"Cointegration\"). Princeton University Press. doi:10.2307/j.ctv14jx6sm",
          "Phillips, P. C. B. and Ouliaris, S. (1990). Asymptotic properties of residual based tests for cointegration. Econometrica 58(1), 165-193. doi:10.2307/2938339",
          "Maddala, G. S. and Wu, S. (1999). A comparative study of unit root tests with panel data and a new simple test. Oxford Bulletin of Economics and Statistics 61(S1), 631-652. doi:10.1111/1468-0084.0610s1631",
          "Choi, I. (2001). Unit root tests for panel data. Journal of International Money and Finance 20(2), 249-272. doi:10.1016/s0261-5606(00)00048-6",
          "Im, K. S., Pesaran, M. H. and Shin, Y. (2003). Testing for unit roots in heterogeneous panels. Journal of Econometrics 115(1), 53-74. doi:10.1016/s0304-4076(03)00092-7",
          "Pesaran, M. H. (2007). A simple panel unit root test in the presence of cross-section dependence. Journal of Applied Econometrics 22(2), 265-312. doi:10.1002/jae.951",
          "Levin, A., Lin, C.-F. and Chu, C.-S. J. (2002). Unit root tests in panel data: asymptotic and finite-sample properties. Journal of Econometrics 108(1), 1-24. doi:10.1016/s0304-4076(01)00098-7",
          "Hadri, K. (2000). Testing for stationarity in heterogeneous panel data. Econometrics Journal 3(2), 148-161. doi:10.1111/1368-423x.00043",
          "Breitung, J. (2000). The local power of some unit root tests for panel data. Advances in Econometrics 15, 161-178. doi:10.1016/s0731-9053(00)15006-6",
          "Breitung, J. and Das, S. (2005). Panel unit root tests under cross-sectional dependence. Statistica Neerlandica 59(4), 414-433. doi:10.1111/j.1467-9574.2005.00299.x"), ("cointegration", "panel-data"))
add_topic("var", "Vector autoregressions", """
    A VAR regresses each variable on lags of all variables. Lag length is chosen by
    information criteria; impulse responses and variance decompositions need an
    identification scheme (Cholesky ordering, long-run restrictions) to give shocks
    an economic meaning.
    """, ("Kilian, L. and Lütkepohl, H. (2017). Structural Vector Autoregressive Analysis. doi:10.1017/9781108164818",), ("cointegration",))
add_topic("bootstrap-bands", "Bootstrap bands and intervals", """
    A VAR's or VECM's impulse responses, variance decompositions and historical decompositions get their bands from a
    bootstrap: new samples are drawn from the fitted model, the model is estimated again on each, and the spread of
    the re-estimated responses gives the band. How the samples are drawn matters.

    - Resampling the residuals (the residual bootstrap) assumes independent errors with one variance.
    - The wild bootstrap multiplies each period's residuals by a random sign or weight, which keeps
      heteroskedasticity of unknown form such as GARCH.
    - Block bootstraps draw runs of consecutive residuals, for errors that are dependent over time.
    - The parametric bootstrap draws normal errors.

    The recursive design builds each series again from its first values, so it carries the
    small-sample bias of the estimates; the fixed design keeps the lagged data. Near a unit root least squares
    understates persistence, and Kilian's bootstrap-after-bootstrap removes the estimated bias before drawing. A VECM is
    rebuilt with its cointegrating rank held, so every draw is cointegrated as the estimate is. Percentile bands are the
    draws' quantiles; Hall's reflect them about the estimate. The result says what was done: the procedure, the draws
    used, the fits that failed and the draws that were explosive.

    Local projections and single equations are bootstrapped with their regressors held at the data. A local
    projection's horizons are drawn together, one draw of the periods for all of them. With one extra lag of every
    variable and robust standard errors (the lag-augmented form), the analytic bands are often enough; the wild
    bootstrap suits that form, and blocks of periods suit the overlapping errors of the Newey-West form. An equation's
    coefficients can be bootstrapped by pairs (whole observations, robust to heteroskedasticity), residual, wild or
    block draws. Because each draw is estimated again with its own standard errors, studentized (bootstrap-t) intervals
    are offered too, and are often the most accurate.

    A panel VAR is bootstrapped by its entities: whole entities are drawn with replacement and the panel VAR is
    estimated again on each draw, which keeps each entity's dependence over time and any heteroskedasticity across
    entities. A VAR's conditional forecast with a bootstrap draws one path meeting the conditions under each
    re-estimated VAR, so its intervals include the coefficients' uncertainty as well as the shocks'. A single
    equation's dynamic forecast with resampled errors (errors="bootstrap") is the residual bootstrap of its shocks
    only; its coefficients' uncertainty comes from their normal approximation.
    """, ("Kilian, L. (1998). Small-sample confidence intervals for impulse response functions. Review of Economics and Statistics 80(2), 218-230. doi:10.1162/003465398557465",
          "Gonçalves, S. and Kilian, L. (2004). Bootstrapping autoregressions with conditional heteroskedasticity of unknown form. Journal of Econometrics 123(1), 89-120. doi:10.1016/j.jeconom.2003.10.030",
          "Brüggemann, R., Jentsch, C. and Trenkler, C. (2016). Inference in VARs with conditional heteroskedasticity of unknown form. Journal of Econometrics 191(1), 69-85. doi:10.1016/j.jeconom.2015.10.004",
          "Cavaliere, G., Rahbek, A. and Taylor, A. M. R. (2012). Bootstrap determination of the co-integration rank in vector autoregressive models. Econometrica 80(4), 1721-1740. doi:10.3982/ECTA9099",
          "Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. Annals of Statistics 17(3), 1217-1241. doi:10.1214/aos/1176347265",
          "Politis, D. N. and Romano, J. P. (1994). The stationary bootstrap. Journal of the American Statistical Association 89(428), 1303-1313. doi:10.1080/01621459.1994.10476870",
          "Montiel Olea, J. L. and Plagborg-Møller, M. (2021). Local projection inference is simpler and more robust than you think. Econometrica 89(4), 1789-1823. doi:10.3982/ECTA18756",
          "Davidson, R. and Flachaire, E. (2008). The wild bootstrap, tamed at last. Journal of Econometrics 146(1), 162-169. doi:10.1016/j.jeconom.2008.08.003"), ("var", "cointegration", "local-projections", "least-squares"))
add_topic("staggered-did", "Staggered difference-in-differences", """
    When units adopt a policy at different times, the usual two-way fixed effects regression compares later adopters
    with units already treated. If effects change over time those comparisons are biased, and their weights can even
    be negative, so the estimate can have the wrong sign. The Goodman-Bacon decomposition shows how much rests on them.
    Callaway and Sant'Anna's and Sun and Abraham's estimators compare each adoption cohort only with units not yet
    treated, and report effects by time since adoption; the effects before adoption test parallel trends.
    """, ("Callaway, B. and Sant'Anna, P. H. C. (2021). Difference-in-differences with multiple time periods. Journal of Econometrics 225(2), 200-230. doi:10.1016/j.jeconom.2020.12.001",
          "Goodman-Bacon, A. (2021). Difference-in-differences with variation in treatment timing. Journal of Econometrics 225(2), 254-277. doi:10.1016/j.jeconom.2021.03.014",
          "Sun, L. and Abraham, S. (2021). Estimating dynamic treatment effects in event studies with heterogeneous treatment effects. Journal of Econometrics 225(2), 175-199. doi:10.1016/j.jeconom.2020.09.006"), ("treatment-effects",))
add_topic("simulation-estimation", "Estimation by simulation", """
    Some models are easy to simulate but have no likelihood that can be written down: stochastic volatility,
    diffusions observed at intervals, DSGE models with nonlinear solutions. Estimation by simulation picks the
    parameters whose simulated data look like the real data. Indirect inference matches the estimates of a simpler
    auxiliary model (often an AR); the simulated method of moments matches chosen moments; the efficient method of
    moments sets the auxiliary model's score, averaged over a long simulation, to zero. The shocks are drawn once
    and held fixed, so the objective is smooth; standard errors are inflated by (1 + 1/S) for S simulated paths, and
    with more summaries than parameters the J statistic tests the model.
    """, ("Duffie, D. and Singleton, K. J. (1993). Simulated moments estimation of Markov models of asset prices. Econometrica 61(4), 929-952. doi:10.2307/2951768",
          "Gallant, A. R. and Tauchen, G. (1996). Which moments to match? Econometric Theory 12(4), 657-681. doi:10.1017/s0266466600006976",
          "Gourieroux, C., Monfort, A. and Renault, E. (1993). Indirect inference. Journal of Applied Econometrics 8(S1), S85-S118. doi:10.1002/jae.3950080507",
          "Martin, V., Hurn, S. and Harris, D. (2013). Econometric Modelling with Time Series, chapter 12, \"Estimation by simulation\". Cambridge University Press. doi:10.1017/cbo9781139043205"), ("maximum-likelihood",))
add_topic("structural-var", "Structural VARs by A-B restrictions", """
    A structural VAR relates the reduced-form residuals u to independent structural shocks e by A u = B e. Fixing
    some entries of A and B (often zeros) identifies the shocks; the rest are estimated by maximum likelihood. A
    recursive A with a diagonal B is the Cholesky ordering; zeros elsewhere express economic timing (output does not
    respond to policy within the quarter). Zeros of the long-run effects can be combined with zeros on impact. More
    restrictions than needed can be tested against the data with a likelihood-ratio test.

    Other routes: the shock that explains most of a variable's forecast-error variance over some horizons (max
    share; with no effect on impact, a news shock); sign restrictions sharpened by narrative ones (the shock was
    positive, or the main driver, at a known date); and shifts in the shocks' variances between regimes, which
    identify the impact matrix with no zeros at all if the shocks' variances change by different amounts.
    """, ("Amisano, G. and Giannini, C. (1997). Topics in Structural VAR Econometrics, 2nd ed. Springer. doi:10.1007/978-3-642-60623-6",
          "Blanchard, O. J. and Quah, D. (1989). The dynamic effects of aggregate demand and supply disturbances. American Economic Review 79(4), 655-673. jstor:1827924",
          "Galí, J. (1999). Technology, employment, and the business cycle: do technology shocks explain aggregate fluctuations? American Economic Review 89(1), 249-271. doi:10.1257/aer.89.1.249",
          "Lütkepohl, H. (2005). New Introduction to Multiple Time Series Analysis, chapter 9, \"Structural VARs and VECMs\". Springer. doi:10.1007/978-3-540-27752-1",
          "Antolín-Díaz, J. and Rubio-Ramírez, J. F. (2018). Narrative sign restrictions for SVARs. American Economic Review 108(10), 2802-2829. doi:10.1257/aer.20161852",
          "Barsky, R. B. and Sims, E. R. (2011). News shocks and business cycles. Journal of Monetary Economics 58(3), 273-289. doi:10.1016/j.jmoneco.2011.03.001",
          "Rigobon, R. (2003). Identification through heteroskedasticity. Review of Economics and Statistics 85(4), 777-792. doi:10.1162/003465303772815727",
          "Uhlig, H. (2004). Do technology shocks lead to a fall in total hours worked? Journal of the European Economic Association 2(2-3), 361-371. doi:10.1162/154247604323068050"), ("var",))
add_topic("nonparametric", "Nonparametric estimation", """
    Nonparametric methods let the data choose the shape: a kernel density estimates a distribution without assuming
    it normal; kernel regression estimates E[y | x] as a weighted average of nearby observations (Nadaraya-Watson) or
    a weighted local line (local linear), the bandwidth setting how near is near, chosen by cross-validation.
    Robinson's partially linear model keeps a linear part for the coefficients of interest and leaves one control's
    effect free. A nonparametric autoregression asks how y depends on its past with no functional form; the
    semiparametric GARCH estimates the shocks' density instead of assuming it normal. Many regressors need a lot of
    data: the curse of dimensionality.
    """, ("Engle, R. F. and Gonzalez-Rivera, G. (1991). Semiparametric ARCH models. Journal of Business and Economic Statistics 9(4), 345-359. doi:10.1080/07350015.1991.10509863",
          "Li, Q. and Racine, J. S. (2007). Nonparametric Econometrics: Theory and Practice. Princeton University Press.",
          "Martin, V., Hurn, S. and Harris, D. (2013). Econometric Modelling with Time Series, chapters 11 (\"Nonparametric estimation\") and 20 (\"Nonlinearities in mean\"). Cambridge University Press. doi:10.1017/cbo9781139043205",
          "Robinson, P. M. (1988). Root-N-consistent semiparametric regression. Econometrica 56(4), 931-954. doi:10.2307/1912705",
          "Silverman, B. W. (1986). Density Estimation for Statistics and Data Analysis. Chapman and Hall."), ("garch",))
add_topic("count-series", "Counts and durations over time", """
    Counts (claims, strikes, trades) and durations (the time between trades) need models that respect their nature.
    INAR(1) carries over each unit of last period's count with some probability and adds new arrivals; a Poisson
    autoregression lets the expected count depend on last period's count and expectation, as GARCH does for
    variance. The ACD model does the same for expected durations, and the ACH turns them into the probability of
    an event each period. A dynamic probit is a probit with the lagged
    outcome among its regressors. A bilinear model lets the effect of last period's shock depend on last period's
    level.
    """, ("Al-Osh, M. A. and Alzaid, A. A. (1987). First-order integer-valued autoregressive (INAR(1)) process. Journal of Time Series Analysis 8(3), 261-275. doi:10.1111/j.1467-9892.1987.tb00438.x",
          "Engle, R. F. and Russell, J. R. (1998). Autoregressive conditional duration: a new model for irregularly spaced transaction data. Econometrica 66(5), 1127-1162. doi:10.2307/2999632",
          "Fokianos, K., Rahbek, A. and Tjostheim, D. (2009). Poisson autoregression. Journal of the American Statistical Association 104(488), 1430-1439. doi:10.1198/jasa.2009.tm08270"), ("maximum-likelihood", "garch"))
add_topic("synthetic-did", "Synthetic difference-in-differences", """
    Difference-in-differences needs the treated and control groups to trend in parallel; the synthetic control needs
    a weighted control to match the treated units' level. Synthetic DiD asks for less of each: it weights the control
    units so that their pre-treatment trend parallels the treated units', weights the pre-treatment periods to look
    like the post-treatment ones, and then takes the weighted double difference. Standard errors come from the
    jackknife over units, or from placebo treatments of control units when only one unit is treated.
    """, ("Arkhangelsky, D., Athey, S., Hirshberg, D. A., Imbens, G. W. and Wager, S. (2021). Synthetic difference-in-"
          "differences. American Economic Review 111(12), 4088-4118. doi:10.1257/aer.20190159",), ("treatment-effects", "staggered-did"))
add_topic("double-ml", "Double/debiased machine learning", """
    When the controls are many, or enter in unknown ways, the effect of a treatment can be estimated by learning the
    controls' part flexibly (lasso, random forests, boosted trees, or least squares) and then solving a score that is
    insensitive to small mistakes in what was learned (Neyman orthogonality). Cross-fitting learns each fold's
    nuisance functions on the other folds, so overfitting does not leak into the estimate. The partially linear model
    gives a constant effect (with an instrument, the partially linear IV model); the interactive model gives the
    average effect, or the average effect on the treated, of a 0/1 treatment by the doubly robust (AIPW) score.
    Splitting the sample several times and taking the median removes most of the dependence on one random split.
    The partially linear models have two scores: partialling out (the default), which learns E[Y|X], and the IV-type
    score, which learns g(X) = E[Y - theta D|X] from a first partialling-out estimate, as DoubleML does.

    Clustered data: one series or axis keeps each cluster in one fold and sums the score within clusters. Two (firms
    and years, say) give two-way clustering (Chiang, Kato, Ma and Sasaki): each dimension's clusters are split into K
    folds, a test fold is a pair of them, its learners are trained only on observations in neither, and the variance
    allows for correlation within firms and within years.

    Machine learning does not fix confounding: the controls must still contain every confounder. The sensitivity
    analysis (Estimate, Double ML sensitivity analysis, or dml_sensitivity) asks how strong an omitted confounder would
    have to be to matter (Chernozhukov, Cinelli, Newey, Sharma and Syrgkanis): one that explains a share cf_y of the
    outcome's residual variation and cf_d of the Riesz representer's (in the partially linear model, of the
    treatment's) moves the estimate by at most |rho| sqrt(cf_y cf_d / (1 - cf_d)) S. It gives the bounds, their
    one-sided confidence bounds, and the robustness values: the strength at which the bound (RV) or its confidence
    bound (RVa) reaches zero. Benchmarks judge those strengths by an observed control: refit without it, and see how
    much it explained. The contour plot shows the bound over both strengths, with the benchmarks marked.
    """, ("Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W. and Robins, J. (2018). Double/debiased "
          "machine learning for treatment and structural parameters. Econometrics Journal 21(1), C1-C68. doi:10.1111/ectj.12097",
          "Chiang, H. D., Kato, K., Ma, Y. and Sasaki, Y. (2022). Multiway cluster robust double/debiased machine learning. Journal of "
          "Business & Economic Statistics 40(3), 1046-1056. doi:10.1080/07350015.2021.1895815",
          "Chernozhukov, V., Cinelli, C., Newey, W., Sharma, A. and Syrgkanis, V. (2022). Long story short: omitted variable bias in "
          "causal machine learning. NBER Working Paper 30302. doi:10.3386/w30302",
          "Robinson, P. M. (1988). Root-N-consistent semiparametric regression. Econometrica 56(4), 931-954. doi:10.2307/1912705"),
          ("treatment-effects",))
add_topic("causal-forest", "Causal forests", """
    A causal forest estimates how a treatment's effect varies: an effect for each observation, given its effect
    modifiers, with a confidence interval. Like double machine learning, it first learns the outcome's and the
    treatment's conditional means by cross-fitting and works on what is left of them (local centering), so that
    confounding by the controls is removed before the forest looks for heterogeneity. Each tree is honest: one half of
    its subsample chooses the splits, the other half, unseen by the splits, estimates the effect in each leaf; the
    forest's estimate at a point is a weighted regression of the outcome's residual on the treatment's, the weights
    being how often each observation shares the point's leaf. Trees come in small bags sharing a half-sample, and how
    much the bags disagree gives the variance (the bootstrap of little bags). Each observation's own effect is
    estimated only from trees that did not see it (out of bag).

    Individual effects are noisy and their intervals pointwise. Three summaries are firmer. The average effect (and,
    for a 0/1 treatment, the effect on the treated) comes from doubly robust scores, as in the interactive model of
    double ML. The best linear projection regresses those scores on chosen covariates: how the effect moves with
    each, with valid standard errors even if the forest is poor. The calibration test asks whether the forest's
    predictions line up with the data: a coefficient near 1 on the mean prediction says the average is right, and a
    significantly positive one on the differential prediction that the heterogeneity the forest finds is real.
    Variable importance counts how often the forest splits on each variable, the first splits weighted most; a
    variable can matter yet be split on rarely when another stands in for it.

    pymetrix grows the trees with scikit-learn's CART on the generalized random forest's gradient pseudo-outcomes,
    computed once per tree rather than at every node (a first-order approximation to GRF's splitting rule); the
    estimates, the honesty, the out-of-bag predictions and the variance are GRF's.
    """, ("Wager, S. and Athey, S. (2018). Estimation and inference of heterogeneous treatment effects using random forests. Journal of the "
          "American Statistical Association 113(523), 1228-1242. doi:10.1080/01621459.2017.1319839",
          "Athey, S., Tibshirani, J. and Wager, S. (2019). Generalized random forests. Annals of Statistics 47(2), 1148-1178. doi:10.1214/18-AOS1709",
          "Nie, X. and Wager, S. (2021). Quasi-oracle estimation of heterogeneous treatment effects. Biometrika 108(2), 299-319.",
          "Chernozhukov, V., Demirer, M., Duflo, E. and Fernández-Val, I. (2018). Generic machine learning inference on heterogeneous treatment "
          "effects in randomized experiments. NBER Working Paper 24678.",
          "Sexton, J. and Laake, P. (2009). Standard errors for bagged and random forest estimators. Computational Statistics & Data Analysis 53(3), "
          "801-811."),
          ("double-ml", "treatment-effects"))
add_topic("shap-values", "SHAP values", """
    A machine-learning fit has no coefficients to read. SHAP values split each prediction into a base value (the
    average prediction) and one contribution per regressor: the Shapley values of a game whose players are the
    regressors and whose payoff is the prediction with only some of them known. They add up to the prediction
    exactly, a regressor the model ignores gets zero, and two regressors the model uses alike get the same. Averaged
    as mean |SHAP|, they rank the regressors by how much the predictions move with each, a companion to permutation
    importance.

    For trees (decision trees, random forests, extra trees, boosted trees, LightGBM, XGBoost), TreeSHAP computes
    them exactly from the trees themselves, with an absent regressor handled by following each split in proportion
    to the training observations that went each way. For other learners they come from the model's predictions, with
    absent regressors drawn from a background sample of the training periods: exactly, over every subset of
    regressors, when there are at most ten; otherwise from a seeded sample of orderings, whose seed and number of
    evaluations are recorded. Either way they describe the fitted model, not causal effects, and with correlated
    regressors the credit each gets depends on how absence is defined.
    """, ("Shapley, L. S. (1953). A value for n-person games. In Kuhn, H. W. and Tucker, A. W. (eds.), Contributions to the Theory of "
          "Games, volume 2, 307-317. Princeton University Press.",
          "Lundberg, S. M. and Lee, S.-I. (2017). A unified approach to interpreting model predictions. Advances in Neural Information "
          "Processing Systems 30, 4765-4774.",
          "Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N. and Lee, S.-I. "
          "(2020). From local explanations to global understanding with explainable AI for trees. Nature Machine Intelligence 2(1), 56-67."),
          ("conformal-prediction", "forecast-workflow"))
add_topic("shapley-r2", "Shapley decomposition of R-squared", """
    When regressors are correlated, the R-squared an equation gains from one of them depends on which others are
    already in it, so sequential sums of squares change with the order the regressors are written in. The Shapley
    decomposition, also called LMG after Lindeman, Merenda and Gold, or the Shapley-Owen decomposition, treats the
    regressors (or groups of them) as players of a game whose payoff is the R-squared of the regression on them. A
    group's contribution is its gain in R-squared on joining, averaged over every order in which the groups could be
    added. The contributions are non-negative, do not depend on the order of the regressors, and add up to the
    R-squared: shapley_r2(fit).summary() gives each group's contribution and share, with its R-squared alone and its
    gain when added last, the two extremes the average lies between.

    Regressors that belong together (lags of one variable, the dummies of a categorical) are best put in one group:
    groups={"prices": ["p", "p[-1]"]}. Controls, and absorbed fixed effects, are held in every regression; their own
    R-squared is reported on its own line, so the table still adds up to the full R-squared. Exact computation fits the
    regression on every subset of the p groups, 2^p of them, which is quick up to 15 groups; beyond that, draws=
    estimates the contributions from that many random orderings (the seed is recorded, with Monte Carlo standard
    errors). The decomposition describes how the explained variance is shared among correlated regressors; it is not
    a measure of causal effects, and differs from SHAP values, which split a machine-learning model's predictions.
    """, ("Lindeman, R. H., Merenda, P. F. and Gold, R. Z. (1980). Introduction to Bivariate and Multivariate Analysis. Scott, Foresman.",
          "Shapley, L. S. (1953). A value for n-person games. In Kuhn, H. W. and Tucker, A. W. (eds.), Contributions to the Theory of "
          "Games, volume 2, 307-317. Princeton University Press.",
          "Grömping, U. (2007). Estimators of relative importance in linear regression based on variance decomposition. The American "
          "Statistician 61(2), 139-147.",
          "Huettner, F. and Sunder, M. (2012). Axiomatic arguments for decomposing goodness of fit according to Shapley and Owen values. "
          "Electronic Journal of Statistics 6, 1239-1250."),
          ("least-squares", "shap-values"))
add_topic("selection-stability", "Selection stability of the lasso", """
    The lasso sets some coefficients exactly to zero, and it is tempting to read the regressors it keeps as the ones
    that matter. Two things make that reading fragile. Among highly correlated regressors the lasso tends to keep one
    and drop the others, almost arbitrarily; and the penalty, chosen by cross-validation, can move a lot when the data
    move a little, taking the selected set with it. selection_stability measures this by the bootstrap: it draws the
    observations with replacement (or in blocks of consecutive periods, for time series), chooses the penalty again by
    cross-validation in each draw, and records which regressors are kept and with what coefficients. A regressor kept in
    nearly every draw is a robust choice; one kept in half of them is interchangeable with something else.

    Following Byrne, Goodhead, McMahon and Parle (2023), each draw also re-estimates the equation by least squares on
    the regressors the lasso kept there (post-lasso OLS), and the distribution of its adjusted R-squared over the draws
    says how much explanatory power the selected regressors carry, net of the selection's own noise. Controls can be
    kept in every model and left unpenalised. The paper's choices are an elastic net with l1_ratio 0.99 (almost the
    lasso), 10-fold cross-validation and 500 draws. Its penalty follows R's glmnet, which divides the outcome by its
    standard deviation before penalising: for an elastic net this changes the ridge part, so scale_outcome=True
    reproduces glmnet's selections, while the default keeps the penalty of pymetrix's own Lasso and ElasticNet.
    """, ("Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. Journal of the Royal Statistical Society, Series B "
          "(Methodological) 58(1), 267-288. doi:10.1111/j.2517-6161.1996.tb02080.x",
          "Zou, H. and Hastie, T. (2005). Regularization and variable selection via the elastic net. Journal of the Royal Statistical "
          "Society, Series B (Statistical Methodology) 67(2), 301-320. doi:10.1111/j.1467-9868.2005.00503.x",
          "Belloni, A. and Chernozhukov, V. (2013). Least squares after model selection in high-dimensional sparse models. Bernoulli 19(2), "
          "521-547.",
          "Meinshausen, N. and Bühlmann, P. (2010). Stability selection. Journal of the Royal Statistical Society, Series B (Statistical "
          "Methodology) 72(4), 417-473.",
          "Byrne, D., Goodhead, R., McMahon, M. and Parle, C. (2023). The central bank crystal ball: temporal information in monetary "
          "policy communication. Central Bank of Ireland Research Technical Paper 1/RT/23."),
          ("bootstrap-bands", "forecast-workflow"))
add_topic("rounding-in-surveys", "Rounding in survey answers", """
    Asked for a number they are unsure of, many respondents give a round one: expected inflation of 5 or 10 per cent
    rather than 4.3. Rounding (heaping) is a signal in itself: it rises with uncertainty and with how complex the
    question feels, and falls as respondents gain experience with a survey. It also biases the average answer when the
    round numbers lie above the typical answer, as 5 and 10 per cent do for inflation. McMahon, Petersen and Rholes
    (2026) flag an answer as rounded at base x when it is an exact multiple of x, R = 1{value mod x = 0}, and compare
    rounders with the rest; Binder (2017) uses multiples of 5 to measure the uncertainty of inflation expectations.

    rounding_diagnostics(data, series, bases=(5, 10)) gives, for each base, the share of answers rounded, and the mean
    and median of all answers, of the non-rounders and of the rounders, with how far the rounders move the mean; by=
    gives the same by group or period, and tenure=True (panels) by each respondent's first, second, ... answer. The
    bases are in the answer's own units: in percent, 5 is five percentage points; in basis points it is a twentieth of
    one. scale= converts the answers first, and decimals are compared within a tolerance, since 0.3 is not exactly three
    times 0.1 in a computer. Zero is a multiple of every base, which inflates every rate and weakens comparisons:
    zeros="drop" leaves zero answers out. The 0/1 flags (rd.flags) can be added to the data and used with any
    estimator, such as a panel regression of the flag on tenure and volatility.
    """, ("McMahon, M., Petersen, L. and Rholes, R. (2026). Rounding up: complexity, satisficing, and bias in inflation expectations. "
          "CEPR Discussion Paper DP21374.",
          "Binder, C. C. (2017). Measuring uncertainty based on rounding: new method and application to inflation expectations. Journal "
          "of Monetary Economics 90, 1-12.",
          "Manski, C. F. and Molinari, F. (2010). Rounding probabilistic expectations in surveys. Journal of Business & Economic "
          "Statistics 28(2), 219-231."),
          ("distributions-and-moments",))
add_topic("conformal-prediction", "Conformal prediction intervals", """
    A conformal interval covers a new outcome with a chosen probability without assuming anything about the model:
    it is calibrated on the model's own errors. Split conformal holds back the last part of the sample, estimates the
    model on the rest, and takes the interval as the prediction plus or minus the k-th smallest absolute error of the
    n held-back periods, k = ceil((n + 1)(1 - alpha)). If the held-back periods and the new one are exchangeable, the
    interval covers with probability at least 1 - alpha, and no more than 1 - alpha + 1/(n + 1). Conformalised
    quantile regression calibrates the band between two quantile learners in the same way, so its width follows the
    learners' estimate of the spread.

    Exchangeability is the catch for time series: a trend, a break or changing volatility makes the past errors a
    poor guide to the next, and the coverage can fall short. Adaptive conformal inference moves the level after each
    outcome, alpha_t+1 = alpha_t + gamma (alpha - miss_t), so a run of misses widens the intervals until they cover
    again; over T periods the share of misses is within (max(alpha, 1 - alpha) + gamma) / (gamma T) of alpha whatever
    the data. That is coverage on average over time, not in each period, and the guarantee needs outcomes as they
    arrive: true forecasts beyond the data keep the last level.
    """, ("Vovk, V., Gammerman, A. and Shafer, G. (2005). Algorithmic Learning in a Random World. Springer.",
          "Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J. and Wasserman, L. (2018). Distribution-free predictive inference for "
          "regression. Journal of the American Statistical Association 113(523), 1094-1111.",
          "Romano, Y., Patterson, E. and Candès, E. (2019). Conformalized quantile regression. Advances in Neural Information Processing "
          "Systems 32, 3543-3553.",
          "Gibbs, I. and Candès, E. (2021). Adaptive conformal inference under distribution shift. Advances in Neural Information "
          "Processing Systems 34, 1660-1672."),
          ("shap-values", "forecast-workflow"))
add_topic("machine-learning-classifiers", "Machine-learning classifiers", """
    A classifier gives the probability of each class of an outcome: a recession or not, a crisis or not, a regime
    named in the data. pymetrix's classifiers are methods of an equation, as the regression learners are, each a
    class of its own (RandomForestClassifier beside RandomForest): Equation("recession ~ spread[-1] + pmi[-1]").fit(
    data, method=RandomForestClassifier()). The left-hand side holds the classes: 0/1, a few whole numbers,
    true/false or text, each distinct value a class, named as in the data and sorted; with two, the second (1, True,
    the later name) is the event. Logit and probit (Estimate → Equation…, family logit or probit) fit the log-odds
    as a linear index; the classifiers let it bend and interact, at the cost of coefficients to read.

    They are judged as the regression learners are, by expanding-window cross-validation: each window is fitted on
    the periods before it and gives probabilities for its own later periods, which the scores compare with what
    happened. A window whose training periods hold one class only is not scored. The log loss, -mean log p(observed
    class), punishes confident mistakes hardest; the Brier score is the mean squared gap between the probability and
    the 0/1 outcome (with more classes, summed over them); the ROC area is the chance that a period with the event
    gets a higher probability than one without (0.5: no better than chance). A confusion table counts hits and false
    alarms at a chosen threshold, with the rates the early-warning tools give. The in-sample scores are shown beside,
    labelled: a forest gets nearly every period of its own sample right, so only the cross-validated ones say how it
    would have done on periods it had not seen. The same scores of any probabilities, a logit's included, come from
    `classification_scores`.
    """, ("Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. Monthly Weather Review 78(1), 1-3.",
          "Fawcett, T. (2006). An introduction to ROC analysis. Pattern Recognition Letters 27(8), 861-874. doi:10.1016/j.patrec.2005.10.010",
          "Gneiting, T. and Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. Journal of the American "
          "Statistical Association 102(477), 359-378. doi:10.1198/016214506000001437",
          "Hastie, T., Tibshirani, R. and Friedman, J. (2009). The Elements of Statistical Learning, 2nd ed. Springer. doi:10.1007/978-0-387-84858-7"),
          ("learner-tuning", "forecast-workflow", "shap-values"))
add_topic("learner-tuning", "Searching a learner's settings", """
    A learner's settings (the size of its leaves, the depth of its trees, the penalty of a support vector machine)
    are not estimated with it. A settings search fits every combination of a grid of values and keeps the one with
    the best cross-validated score, the RMSE for a regression learner and the log loss (or Brier score, or ROC area)
    for a classifier. Every combination is judged on the same expanding windows, each trained on the periods before
    it and scored on its own later periods, with the same seed, so the differences between them are the settings'
    and not the draws'. The winner is then fitted on the whole sample.

    The winning score is optimistic: it is the smallest of several noisy estimates, and the more combinations are
    tried the more it understates the error the chosen settings will make on new periods. Keep the grid to settings
    that matter (the leaf size and the regressors per split of a forest, the depth and learning rate of boosting, C,
    epsilon and gamma of a support vector machine) and judge the tuned learner on periods the search did not see: a
    sample held back, or a backtest whose every origin refits it. In code: `tune_learner`; in the app: Estimate →
    Machine learning → Settings search….

    Expanding windows score each combination on few, late periods. Two resamplings use the whole sample instead,
    keeping runs of neighbouring periods together so that their dependence is kept: the circular block bootstrap
    (`block_bootstrap_splits`: each draw strings blocks together and scores the periods it left out) and held-out
    blocks (`block_holdout_splits`: each draw holds out a few blocks and trains on the rest, the resampling of the
    IMF's IMFNow). The block length is a number of periods, the cube root of the sample, or the Politis-White
    length (in IMFNow's version, at least 4 and at most a quarter of the sample).

    A learner race (`learner_race`; Forecast → Evaluate → Learner race…) backtests several learners, by default
    `default_learners` (least squares, the elastic net, a random forest, boosted trees and nearest neighbours), over
    the same origins, ranks them, and pools them; it can search each learner's settings at every origin with any of
    these resamplings. A Bayesian learner's posterior draws (`posterior_draws`, for BART) give its forecast
    densities, so the race can rank learners by CRPS or log score as well as by RMSE.
    """, ("Hastie, T., Tibshirani, R. and Friedman, J. (2009). The Elements of Statistical Learning, 2nd ed., chapter 7, \"Model "
          "assessment and selection\". Springer. doi:10.1007/978-0-387-84858-7",
          "Bergmeir, C. and Benítez, J. M. (2012). On the use of cross-validation for time series predictor evaluation. Information "
          "Sciences 191, 192-213. doi:10.1016/j.ins.2011.12.028",
          "Cawley, G. C. and Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance "
          "evaluation. Journal of Machine Learning Research 11, 2079-2107."),
          ("machine-learning-classifiers", "forecast-workflow"))
add_topic("shift-share", "Shift-share (Bartik) instruments", """
    A shift-share instrument combines regions' exposure to industries (the shares) with shocks to those industries
    (the shifts): regions exposed to industries that boomed get a large instrument. Identification can rest on the
    shocks being as good as randomly assigned across industries (Borusyak, Hull and Jaravel), checked and estimated
    in the equivalent regression across industries; or on the shares being exogenous (Goldsmith-Pinkham, Sorkin and
    Swift), where the Rotemberg weights show which industries' shares matter most. Either way, regions with similar
    shares have correlated instruments, so regional standard errors are too small: Adao, Kolesar and Morales's
    errors (AKM, and AKM0 with the null imposed) and the shock-level regression's errors allow for that. Region
    clusters (region_clusters=, a series such as the state) add errors clustered across groups of regions, for
    errors correlated within them (neighbouring regions) beside the shock-level ones; se="cluster" makes the
    coefficient carry them.
    """, ("Adao, R., Kolesar, M. and Morales, E. (2019). Shift-share designs: theory and inference. Quarterly Journal of Economics 134(4), "
          "1949-2010. doi:10.1093/qje/qjz025",
          "Borusyak, K., Hull, P. and Jaravel, X. (2022). Quasi-experimental shift-share research designs. Review of Economic Studies 89(1), "
          "181-213. doi:10.1093/restud/rdab030",
          "Goldsmith-Pinkham, P., Sorkin, I. and Swift, H. (2020). Bartik instruments: what, when, why, and how. American Economic Review "
          "110(8), 2586-2624. doi:10.1257/aer.20181047"), ("treatment-effects",))
add_topic("interactive-fixed-effects", "Interactive fixed effects", """
    Two-way fixed effects remove a level for each unit and a shock for each period that hits every unit alike.
    Interactive fixed effects let units respond differently to common shocks: a few unobserved factors F_t with
    loadings lambda_i, which may be correlated with the regressors (a recession that hits manufacturing regions harder,
    with their regressors moving too). Bai's estimator alternates between least squares given the factors and
    principal components of the residuals given the coefficients. The number of factors can be chosen by Bai and Ng's
    information criteria. It needs many units and many periods; with additive effects removed first and no factors it
    is the two-way fixed effects estimator.
    """, ("Bai, J. (2009). Panel data models with interactive fixed effects. Econometrica 77(4), 1229-1279. doi:10.3982/ECTA6135",
          "Bai, J. and Ng, S. (2002). Determining the number of factors in approximate factor models. Econometrica 70(1), 191-221. "
          "doi:10.1111/1468-0262.00273"), ("panel-data",))
add_topic("conditional-logit", "Conditional logit", """
    Two models share one likelihood. Chamberlain's fixed-effects logit conditions on each unit's number of ones,
    which removes the unit's own intercept, so the coefficients are consistent with a short panel, where a logit with
    unit dummies is biased (the incidental parameters problem); only units whose outcome changes contribute.
    McFadden's conditional logit models which of several alternatives each decision maker picks, from the
    alternatives' attributes: with exactly one choice per case it is the same likelihood, each case a group. Its
    probabilities assume the independence of irrelevant alternatives.

    Marginal effects (Next, Margins and marginal effects, with Margins of: every effect; or clogit_effects): after the choice model, how each alternative's
    probability moves with each attribute of each alternative (own effects negative for a cost, cross effects
    positive, each column summing to zero) and with each characteristic of the decision maker, as derivatives and
    elasticities, averaged over the cases or at the means, with delta-method standard errors. The fixed-effects
    logit's probabilities depend on the fixed effects it conditions away, so it has no marginal effects; it reports
    odds ratios, and, only if asked, effects for a unit with a fixed effect of a chosen value. For 0/1 variables,
    tick 0/1 variables for discrete changes (the change in the probabilities when the variable goes from 0 to 1), and
    list others under Changes (e.g. cost: 1) for the change when a variable rises by that amount.

    Margins at chosen values (Next, Margins and marginal effects, or choice_margins): the same effects, discrete changes
    or the probabilities themselves with variables set to chosen values, e.g. cost: 2 4 for the effects with every
    alternative's cost 2 and then 4 (or only one alternative's, naming it), the other variables as observed and
    averaged over the cases; Contrast adds the difference between profiles. They work after the nested and mixed
    logits too.

    The IIA test of Hausman and McFadden (Next, IIA test, or hausman_mcfadden): estimate the model again without one
    or more alternatives (and the cases that chose them). Under IIA the coefficients both fits share estimate the
    same thing, the full fit's more precisely; Hausman's statistic measures how far apart they are. In a sample the
    difference of the covariances need not be positive definite: the statistic then uses a generalised inverse, as
    Stata's hausman does, and says so; a negative statistic means the test's assumptions fail in these data, not
    that IIA holds.
    """, ("Chamberlain, G. (1980). Analysis of covariance with qualitative data. Review of Economic Studies 47(1), 225-238. doi:10.2307/2297110",
          "McFadden, D. (1974). Conditional logit analysis of qualitative choice behavior. In P. Zarembka (ed.), Frontiers in Econometrics, "
          "105-142. New York: Academic Press.",
          "Hausman, J. and McFadden, D. (1984). Specification tests for the multinomial logit model. Econometrica 52(5), 1219-1240. "
          "doi:10.2307/1910997"), ("maximum-likelihood",))
add_topic("nested-and-mixed-logit", "Nested and mixed logit", """
    The conditional logit assumes the independence of irrelevant alternatives: the odds between two alternatives do
    not depend on the others, so a new alternative draws from every other in proportion to its share. Two models
    relax it, for the same long data (one row per case and alternative).

    The nested logit groups alternatives in nests (bus and train in "public") whose unobserved utilities are
    correlated: IIA holds within a nest, not across nests. Each nest has a dissimilarity (log-sum) parameter lambda.
    pymetrix writes the model in McFadden's form consistent with random utility maximisation (Hensher and Greene's
    "RU2": utilities divided by their nest's lambda inside the nest's inclusive value). With every lambda 1 it is the
    conditional logit exactly; between 0 and 1 it is consistent with utility maximisation; near 0 the nest's
    alternatives are near-perfect substitutes; above 1 is a warning sign. A nest of one alternative has no lambda (it
    cancels), so it is fixed at 1; lambdas can be constrained equal. Estimation is full-information maximum
    likelihood, and the likelihood-ratio test of every lambda = 1 against the conditional logit is a test of IIA.

    The mixed (random-parameters) logit lets coefficients vary across decision makers, normal or lognormal (positive:
    enter the negative of a price), uncorrelated or correlated; with repeated choices by one decision maker (a
    panel), their choices share one draw of the coefficients. Its probabilities are integrals over the coefficients'
    distribution, simulated with Halton draws (deterministic), pseudo-random ones, or scrambled Halton or Sobol
    sequences (quasi-random, scrambled from the seed), and the simulated likelihood is maximised. Too few draws bias the estimates: estimate again with more and compare. Each decision maker's
    conditional mean of a coefficient, given their choices, describes where they lie in the distribution.

    Marginal effects (fit.marginal_effects()): derivatives and elasticities of each alternative's probability in
    each attribute of each alternative and each characteristic of the case, with delta-method standard errors, as
    after the conditional logit; unlike there, a column's cross elasticities differ. Discrete changes as after the
    conditional logit (dummy=, changes=), and effects at chosen values with choice_margins; the mixed logit's are
    simulated with the draws of the fit.

    Predictions (fit.predict(data)): the probabilities of each alternative for new choice data with the same
    attributes and alternatives among the fit's. The mixed logit makes its draws as the fit did (so the estimation
    data give the fitted probabilities back), or new pseudo-random ones from a seed.
    """, ("McFadden, D. (1978). Modelling the choice of residential location. In A. Karlqvist, L. Lundqvist, F. Snickars and J. W. Weibull (eds.), "
          "Spatial Interaction Theory and Planning Models, 75-96. Amsterdam: North-Holland.",
          "Hensher, D. A. and Greene, W. H. (2002). Specification and estimation of the nested logit model: alternative normalisations. "
          "Transportation Research Part B: Methodological 36(1), 1-17.",
          "McFadden, D. and Train, K. (2000). Mixed MNL models for discrete response. Journal of Applied Econometrics 15(5), 447-470.",
          'Train, K. E. (2009). Discrete Choice Methods with Simulation, 2nd ed., chapters 4 ("GEV"), 6 ("Mixed logit"), 9 ("Drawing from '
          'densities"), 10 ("Simulation-assisted estimation") and 11 ("Individual-level parameters"). Cambridge University Press.'),
          ("conditional-logit", "maximum-likelihood"))
add_topic("margins", "Marginal effects and margins", """
    In a logit, probit, count, Tobit, ordered or multinomial model the coefficients are effects on an index, not on
    the probability or the expected outcome; marginal effects translate them (Estimate > After estimation > Margins, or
    marginal_effects(fit)). The average marginal effect averages each observation's effect over the sample; the
    effect at the means evaluates it once, at the average person, who may not exist (the mean of a 0/1 variable is
    a share). A 0/1 variable's effect is the change from 0 to 1. Standard errors are by the delta method.

    At values (Stata's at()) gives effects at chosen values of some variables, e.g. age at 30, 40 and 50 with the
    other variables at their observed values (or their means): one row per combination, a profile. Predictive
    margins are the predicted outcome itself at each profile, such as the probability of working with 0, 1 or 2
    young children averaged over everyone else's characteristics. Contrast gives each profile less the first, with
    its standard error: the effect of x at z = 1 less at z = 0 says whether the effect differs between the groups.
    Changes gives discrete changes in place of derivatives: from one value to another, by an amount, or by one
    standard deviation.

    When a variable enters several terms (x and x^2, x*z, log(x)), its effect goes through all of them: the variable
    is changed and every term rebuilt from it, as Stata does with factor variables. The effect of x in y ~ x + x^2
    is b1 + 2 b2 x (for a linear equation), not b1. Each term on its own (terms=True) gives the old, term-by-term
    numbers, which mean little for x^2. A variable that is not a term on its own needs the estimation data. In a
    nonlinear model even y ~ x + z has an interaction in the probabilities: the effect of x depends on z, and the
    coefficient on x*z is not the interaction effect on the probability (Ai and Norton, 2003); compare the effects
    at chosen values instead. For a linear equation without such terms, the effects are the coefficients.
    """, ("Williams, R. (2012). Using the margins command to estimate and interpret adjusted predictions and marginal effects. "
          "The Stata Journal 12(2), 308-331.",
          "Ai, C. and Norton, E. C. (2003). Interaction terms in logit and probit models. Economics Letters 80(1), 123-129.",
          "Cameron, A. C. and Trivedi, P. K. (2005). Microeconometrics: Methods and Applications, section 5.2.4 (marginal effects). "
          "Cambridge University Press."),
          ("maximum-likelihood",))
add_topic("survival-analysis", "Survival analysis", """
    Durations, such as time to finding a job, to default or to relapse, are often censored: for some subjects the
    event has not happened when observation ends. The Kaplan-Meier estimator gives the probability of surviving past
    each time as a product over the event times of the share of those at risk who survive it; censored subjects count
    as at risk until they leave. Its intervals are pointwise (log-log by default, as Stata; log as R's survfit), from
    Greenwood's variance. The log-rank test compares the events seen in each group with those expected if survival
    were the same in every group; the Wilcoxon (Gehan-Breslow) and Tarone-Ware versions give early events more
    weight.

    Cox's proportional hazards model leaves the baseline hazard unspecified and estimates how regressors shift it:
    exp(coefficient) is the hazard ratio, the same at every time. The partial likelihood needs a rule for events at
    the same time: Breslow's (the default here, as in Stata and statsmodels) or Efron's (R's default, closer to the
    exact likelihood with many ties). Strata give each stratum its own baseline hazard; an entry time handles
    subjects observed only after some time at risk (left truncation: at risk after the entry time, up to and including
    the end, as R's coxph and Stata's stcox); robust standard errors are Lin and Wei's, from those risk sets. The
    proportional-hazards assumption is checked by Grambsch and Therneau's test: the scaled Schoenfeld residuals
    should not trend with time. Covariates that change over time are given in counting-process form: a row for each
    spell over which a subject's covariates are constant, from its start (the entry time) to its end, with the
    subject named; each spell is at risk after its start, up to and including its end. After the fit, survival
    curves at chosen regressor values come from Breslow's baseline hazard, S(t | x) = exp(-H0(t) exp(x'beta)), with
    pointwise intervals from the delta method over the coefficients and the baseline hazard (Tsiatis' variance).

    Next to the Kaplan-Meier curve, the Nelson-Aalen estimate of the cumulative hazard adds up the share of those at
    risk who fail at each event time; its standard error is Aalen's and its interval is on the log scale. A
    parametric duration model gives the duration a distribution: exponential (a constant hazard), Weibull (a hazard
    rising or falling steadily with time), log-normal or log-logistic (hazards that can rise and then fall). In the
    accelerated failure time form, log T = x'beta + sigma e, and exp(coefficient) stretches or shrinks the time to the
    event; the Weibull and the exponential are also proportional-hazards models, whose exp(coefficient) is a hazard
    ratio. They are fitted by maximum likelihood, censored subjects adding the probability of surviving past
    censoring and late entrants conditioned on surviving to entry, and give median and mean durations and hazards at
    any regressor values; AIC compares the distributions.

    With competing risks, a subject can leave for one of several reasons and the others can then no longer happen.
    One minus a Kaplan-Meier curve that treats the other causes as censoring then overstates a cause's probability;
    the Aalen-Johansen cumulative incidence function gives the probability of failing from each cause by each time,
    and the causes' incidences and the survival from every cause add to one. Its standard errors are the
    delta-method (Greenwood-type) ones of Marubini and Valsecchi.
    """, ("Kaplan, E. L. and Meier, P. (1958). Nonparametric estimation from incomplete observations. Journal of the American Statistical "
          "Association 53(282), 457-481.",
          "Mantel, N. (1966). Evaluation of survival data and two new rank order statistics arising in its consideration. Cancer Chemotherapy "
          "Reports 50(3), 163-170.",
          "Cox, D. R. (1972). Regression models and life-tables. Journal of the Royal Statistical Society, Series B (Methodological) 34(2), 187-220.",
          "Breslow, N. (1974). Covariance analysis of censored survival data. Biometrics 30(1), 89-99.",
          "Efron, B. (1977). The efficiency of Cox's likelihood function for censored data. Journal of the American Statistical Association "
          "72(359), 557-565.",
          "Lin, D. Y. and Wei, L. J. (1989). The robust inference for the Cox proportional hazards model. Journal of the American Statistical "
          "Association 84(408), 1074-1078.",
          "Grambsch, P. M. and Therneau, T. M. (1994). Proportional hazards tests and diagnostics based on weighted residuals. Biometrika 81(3), "
          "515-526.",
          "Tsiatis, A. A. (1981). A large sample study of Cox's regression model. The Annals of Statistics 9(1), 93-108.",
          "Kalbfleisch, J. D. and Prentice, R. L. (2002). The Statistical Analysis of Failure Time Data, 2nd ed. Wiley.",
          "Aalen, O. O. and Johansen, S. (1978). An empirical transition matrix for non-homogeneous Markov chains based on censored "
          "observations. Scandinavian Journal of Statistics 5(3), 141-150.",
          "Marubini, E. and Valsecchi, M. G. (1995). Analysing Survival Data from Clinical Trials and Observational Studies. Wiley.",
          "Andersen, P. K. and Gill, R. D. (1982). Cox's regression model for counting processes: a large sample study. The Annals of "
          "Statistics 10(4), 1100-1120."), ("maximum-likelihood",))
add_topic("general-to-specific", "General-to-specific selection and indicator saturation", """
    General-to-specific modelling starts from a general unrestricted model (GUM): an equation with enough lags of the
    dependent variable and of the regressors to capture the data's dynamics, which passes the diagnostic tests. It is
    then reduced by deleting what is insignificant, keeping only reductions the data accept. pymetrix's search
    follows Hendry and Doornik's Autometrics and Pretis, Reade and Sucarrat's R package gets: every insignificant term
    of the GUM starts a path; along a path the least significant term is deleted, one at a time, as long as the reduced
    model passes the encompassing test against the GUM (the F test that every coefficient deleted so far is zero, on
    the GUM's estimates) and the diagnostic checks (Breusch-Godfrey's F form, ARCH, and on request Jarque-Bera, White,
    Breusch-Pagan and RESET). A deletion that fails is undone and the term kept on that path. The paths' terminal
    models are compared by an information criterion (BIC by default). A diagnostic that the GUM fails is left out of
    the search, with a warning, as gets does. The target size, the t-test level, is the share of irrelevant terms kept
    by chance (the gauge); relevant terms are kept with about the power of a single t-test at that level (the potency).

    Indicator saturation uses the same search to find outliers and breaks. Impulse-indicator saturation (IIS) adds a
    dummy for every observation, step-indicator saturation (SIS) a step from every date; there are more indicators
    than observations, so they are searched in blocks (split-half: two), with the equation's own terms kept, and the
    indicators each block retains are searched together. Under no outliers or breaks about the target size times the
    number of indicators are retained by chance, so the target size is set near 1/T. The retained indicators are
    written into the final equation as pulse("date") and step("date") terms.
    """, ("Hendry, D. F. and Doornik, J. A. (2014). Empirical Model Discovery and Theory Evaluation. MIT Press.",
          "Pretis, F., Reade, J. J. and Sucarrat, G. (2018). Automated general-to-specific (GETS) regression modeling and indicator "
          "saturation for outliers and structural breaks. Journal of Statistical Software 86(3), 1-44. doi:10.18637/jss.v086.i03",
          "Hendry, D. F., Johansen, S. and Santos, C. (2008). Automatic selection of indicators in a fully saturated regression. "
          "Computational Statistics 23(2), 317-335.",
          "Castle, J. L., Doornik, J. A., Hendry, D. F. and Pretis, F. (2015). Detecting location shifts during model selection by "
          "step-indicator saturation. Econometrics 3(2), 240-264.",
          "Johansen, S. and Nielsen, B. (2009). An analysis of the indicator saturation estimator as a robust regression estimator. "
          "In Castle, J. L. and Shephard, N. (eds.), The Methodology and Practice of Econometrics. Oxford University Press."),
          ("diagnostic-tests", "least-squares"))
add_topic("specification-sensitivity", "Specification sensitivity and the specification curve", """
    An estimate comes from one specification among many that could be defended: another sample, more or fewer lags,
    a trend, another cointegration rank, another ordering of a VAR, other controls, robust standard errors. A
    conclusion that holds in only some of them rests on the choice, not on the data. Specification sensitivity fits
    the model again for every combination of the choices (Estimate → Model selection → Specification sensitivity…, or
    specification_grid in code) and reduces each fit to the same quantity: a coefficient, an impulse response at a
    horizon or its whole path, a long-run multiplier, a forecast at a date, or any function of the fit. Each
    specification's estimate comes with its standard error and interval where the fit gives one (a VAR's or VECM's
    response with bootstrap draws), its information criteria and diagnostics (Breusch-Godfrey for an equation, the
    portmanteau test and stability for a VAR).

    The specification curve (Simonsohn, Simmons and Nelson 2020) draws the estimates sorted by size, with their
    intervals, and below them which choice each specification makes: a curve that stays on one side of zero with the
    intervals clear of it is robust; one that crosses zero, or whose jumps line up with one choice, says which choice
    the conclusion rests on. The summary gives the share of specifications with the base's sign, the share
    significant, the median and range, and each dimension's share of the variance of the estimates (the variance of
    the means by its choices over the total): the largest moves the estimate most. For a response path, the paths of
    every specification are drawn together with the base's highlighted.

    The specification with the lowest information criterion is marked, but it is one specification among the others,
    not the answer: criteria compare models of the same variables on the same sample, and choosing by them is itself a
    specification choice. A failed specification (a rank the data reject, a regressor missing) keeps its error and the
    others are reported. Specifications run in parallel with Parallel processes (workers= in code).
    """, ("Simonsohn, U., Simmons, J. P. and Nelson, L. D. (2020). Specification curve analysis. Nature Human Behaviour 4, "
          "1208-1214. doi:10.1038/s41562-020-0912-z",
          "Leamer, E. E. (1983). Let's take the con out of econometrics. American Economic Review 73(1), 31-43.",
          "Steegen, S., Tuerlinckx, F., Gelman, A. and Vanpaemel, W. (2016). Increasing transparency through a multiverse "
          "analysis. Perspectives on Psychological Science 11(5), 702-712."), ("var", "general-to-specific"))
add_topic("interventions", "Interventions and transfer functions", """
    An intervention is an event at a known date: a tax change, a strike, a new policy. Its regressors are written from
    the date: pulse("2011Q1") is 1 in that period only, step("2011Q1") is 1 from that period on, ramp("2011Q1") rises
    by one a period from that date (ramp("2011Q1", "2011Q4") rises to 1 by the end date and stays there),
    temporary("2011Q1", decay=0.7) is 1, 0.7, 0.49... from the date (a pulse whose effect dies away), and
    seasonal_pulse("2011Q1") is 1 in that quarter of every year from 2011. They work in any formula and in
    SARIMA(..., interventions=[...]), a regression with ARIMA errors, and their values in forecast periods are known.

    A transfer function lets the data choose how the response unfolds (Box and Tiao 1975; Box and Jenkins, chapter 10):
    the effect of an input x is omega(L) / delta(L) applied to it, with a first-order delta the essential case. A step
    through omega / (1 - delta L) builds up from omega at impact to omega / (1 - delta) in the long run; a pulse through
    it is a temporary effect omega, omega delta, omega delta^2... Combining a step (the permanent part) and a decaying
    pulse at the same date (the temporary part) gives an overshoot or a gradual adjustment. The decays, omegas and the
    ARIMA disturbance are estimated jointly by exact maximum likelihood. The result reports the effect path into the
    forecast periods, its permanent and temporary parts and the cumulative effect, the counterfactual (the series
    without the interventions) and forecasts in which the effects carry on as they unwind.
    """, ("Box, G. E. P. and Tiao, G. C. (1975). Intervention analysis with applications to economic and environmental problems. "
          "Journal of the American Statistical Association 70(349), 70-79.",
          "Box, G. E. P., Jenkins, G. M., Reinsel, G. C. and Ljung, G. M. (2015). Time Series Analysis: Forecasting and Control, "
          "5th ed., chapters 11 and 13. Wiley."), ("forecast-workflow", "maximum-likelihood"))
add_topic("large-and-switching-vars","BVARs with stochastic volatility, FAVARs and Markov-switching VARs", """
    Three ways to let a VAR handle more. A Bayesian VAR with stochastic volatility keeps its coefficients fixed but
    lets each shock's size drift, which matters for forecast bands and for telling large shocks from changed
    dynamics. A factor-augmented VAR summarises a large panel of series by a few principal components and puts them in
    a VAR with the policy variable, so a policy shock's effect can be read on any series in the panel; the number of
    factors can be left to Bai and Ng's criteria, and the bands bootstrap the whole two-step procedure. A
    Markov-switching VAR lets the intercepts, the variances or everything change with an unobserved regime, such as
    recession and expansion, whose probabilities it estimates period by period. Its likelihood has local maxima:
    EM starts from regime paths read off the data (splits by levels and by residual variances, clustering,
    one-variable fits) as well as random ones, so clearly separated regimes are found; if the estimates change with
    Starts or the seed, keep the fit with the highest log likelihood.

    Their variance and historical decompositions are recursive. A BVAR with stochastic volatility splits the
    forecast-error variance with one date's volatilities, and the history draw by draw with each period's own impact
    matrix, so both come with bands over the posterior draws. A Markov-switching VAR splits the variance within a
    regime held fixed, and the history along its most likely regime path, that regime's intercepts in the baseline;
    its responses and decompositions get bands from Draws: draws of its parameters from the maximum-likelihood
    estimates' asymptotic normal distribution (the regime path held fixed in the historical decomposition). A
    quantile VAR splits the variance of its quantile system (quantile connectedness); it has no historical
    decomposition, since away from the median its residuals are not centred.
    """, ("Bernanke, B. S., Boivin, J. and Eliasz, P. (2005). Measuring the effects of monetary policy: a factor-augmented vector autoregressive (FAVAR) approach. Quarterly Journal of Economics 120(1), 387-422. doi:10.1162/0033553053327452",
          "Bai, J. and Ng, S. (2002). Determining the number of factors in approximate factor models. Econometrica 70(1), 191-221. doi:10.1111/1468-0262.00273",
          "Kilian, L. (1998). Small-sample confidence intervals for impulse response functions. Review of Economics and Statistics 80(2), 218-230. doi:10.1162/003465398557465",
          "Carriero, A., Clark, T. E. and Marcellino, M. (2019). Large Bayesian vector autoregressions with stochastic volatility and non-conjugate priors. Journal of Econometrics 212(1), 137-154. doi:10.1016/j.jeconom.2019.04.024",
          "Hamilton, J. D. (1989). A new approach to the economic analysis of nonstationary time series and the business cycle. Econometrica 57(2), 357-384. doi:10.2307/1912559",
          "Krolzig, H.-M. (1997). Markov-Switching Vector Autoregressions, chapter 2, \"The Markov-switching vector autoregressive model\". Springer. doi:10.1007/978-3-642-51684-9_2",
          "Ando, T., Greenwood-Nimmo, M. and Shin, Y. (2022). Quantile connectedness: modeling tail behavior in the topology of financial networks. Management Science 68(4), 2401-2431. doi:10.1287/mnsc.2021.3984",
          "Diebold, F. X. and Yilmaz, K. (2009). Measuring financial asset return and volatility spillovers, with application to global equity markets. Economic Journal 119(534), 158-171. doi:10.1111/j.1468-0297.2008.02208.x"), ("var", "bayesian-var", "tvp-var"))
add_topic("spectral-analysis", "Spectra and long memory", """
    The spectrum splits a series' variance by frequency: how much comes from slow swings, from business-cycle
    fluctuations and from quarter-to-quarter noise. The periodogram is its raw estimate; smoothing over neighbouring
    frequencies trades resolution for precision. The cross-spectrum's coherence measures how closely two series move
    together at each frequency, and its phase which leads. A long-memory series has a spectrum that rises without
    bound at frequency zero, like f(lambda) ~ lambda^-2d: d between 0 and 0.5 is stationary but persistent, between 0.5
    and 1 mean-reverting but not stationary. GPH and the local Whittle estimate d from the lowest frequencies; ARFIMA
    models it with short-run ARMA dynamics.
    """, ("Geweke, J. and Porter-Hudak, S. (1983). The estimation and application of long memory time series models. Journal of Time Series Analysis 4(4), 221-238. doi:10.1111/j.1467-9892.1983.tb00371.x",
          "Granger, C. W. J. and Joyeux, R. (1980). An introduction to long-memory time series models and fractional differencing. Journal of Time Series Analysis 1(1), 15-29. doi:10.1111/j.1467-9892.1980.tb00297.x",
          "Hamilton, J. D. (1994). Time Series Analysis, chapters 6 (\"Spectral analysis\") and 10 (\"Covariance-stationary vector processes\"). Princeton University Press. doi:10.2307/j.ctv14jx6sm",
          "Robinson, P. M. (1995). Gaussian semiparametric estimation of long range dependence. Annals of Statistics 23(5), 1630-1661. doi:10.1214/aos/1176324317"), ("unit-roots",))
add_topic("spatial", "Spatial econometrics", """
    Neighbouring regions, firms or households affect each other. A spatial weights matrix says who neighbours whom
    (here the k nearest, or any matrix supplied), usually scaled so each row sums to one. Moran's I measures whether
    neighbours' residuals are alike; Anselin's LM tests say whether a spatial lag (neighbours' outcomes feed into one's
    own: y = rho W y + X b + e) or a spatial error (neighbours share unobserved shocks) fits better. Both models are
    estimated by maximum likelihood; least squares on a spatial lag model is inconsistent.
    """, ("Anselin, L. (1988). Spatial Econometrics: Methods and Models. Kluwer. doi:10.1007/978-94-015-7799-1",
          "Anselin, L., Bera, A. K., Florax, R. and Yoon, M. J. (1996). Simple diagnostic tests for spatial dependence. Regional Science and Urban Economics 26(1), 77-104. doi:10.1016/0166-0462(95)02111-6",
          "Ord, K. (1975). Estimation methods for models of spatial interaction. Journal of the American Statistical Association 70(349), 120-126. doi:10.1080/01621459.1975.10480272"), ("least-squares", "maximum-likelihood"))
add_topic("tvp-var", "TVP-VARs with stochastic volatility", """
    A VAR assumes the economy's dynamics and the size of its shocks never change. A time-varying-parameter VAR lets
    its coefficients, the contemporaneous relations and the shocks' volatilities drift as random walks, so it can tell
    whether responses changed (did monetary policy's effect change?) or only the size of the shocks did (good policy
    or good luck?). It is estimated by Gibbs sampling, the priors from a training sample; responses come at any date.
    """, ("Del Negro, M. and Primiceri, G. E. (2015). Time varying structural vector autoregressions and monetary policy: a corrigendum. Review of Economic Studies 82(4), 1342-1345. doi:10.1093/restud/rdv024",
          "Kim, S., Shephard, N. and Chib, S. (1998). Stochastic volatility: likelihood inference and comparison with ARCH models. Review of Economic Studies 65(3), 361-393. doi:10.1111/1467-937x.00050",
          "Primiceri, G. E. (2005). Time varying structural vector autoregressions and monetary policy. Review of Economic Studies 72(3), 821-852. doi:10.1111/j.1467-937x.2005.00353.x"), ("var", "bayesian-var"))
add_topic("proxy-svar", "Proxy SVARs", """
    A proxy (or external-instrument) SVAR identifies one structural shock with a series from outside the VAR, such as
    the surprise in futures prices around policy announcements, or a narrative record of tax changes. If the proxy is
    correlated with that shock and with no other, the covariance of the VAR's residuals with it gives the shock's
    impact on every variable, without ordering them. Its responses are those of the VAR to that impact. At horizon 0
    they equal the LP-IV estimate with the same lags; beyond it, the VAR's dynamics extrapolate where LP-IV does not.

    Its historical decomposition splits each variable into the identified shock's contribution, the other shocks'
    contribution together (they are not identified one by one) and the baseline from the first observations; the
    shock is the part of the residuals along its impact column. Bands come from the same moving-block bootstrap.
    """, ("Jentsch, C. and Lunsford, K. G. (2019). The dynamic effects of personal and corporate income tax changes in the United States: comment. American Economic Review 109(7), 2655-2678. doi:10.1257/aer.20162011",
          "Mertens, K. and Ravn, M. O. (2013). The dynamic effects of personal and corporate income tax changes in the United States. American Economic Review 103(4), 1212-1247. doi:10.1257/aer.103.4.1212",
          "Stock, J. H. and Watson, M. W. (2018). Identification and estimation of dynamic causal effects in macroeconomics using external instruments. Economic Journal 128(610), 917-948. doi:10.1111/ecoj.12593"), ("var", "local-projections"))
add_topic("smooth-transition", "Smooth-transition autoregressions", """
    A smooth-transition autoregression lets a series follow one AR in one state and another in a second, moving
    between them smoothly as a lag of the series changes, rather than jumping at a threshold. The logistic form (LSTAR)
    suits recessions and expansions; the exponential form (ESTAR) suits mean reversion that strengthens far from
    equilibrium, as with real exchange rates. Test linearity first (Teräsvirta): the transition's speed and centre
    are not identified when there is none.

    When the fit leaves the transition all but flat over the sample (gamma at the bottom of its range), the two regimes
    cannot be told apart, and when it makes the transition a step that few observations fall within, its speed and
    centre cannot be pinned down: the parameters that can move together without changing the fit get no standard
    errors, and a warning says so. The estimates and the forecasts are unaffected.
    """, ("Teräsvirta, T. (1994). Specification, estimation, and evaluation of smooth transition autoregressive models. Journal of the American Statistical Association 89(425), 208-218. doi:10.1080/01621459.1994.10476462",
          "van Dijk, D., Teräsvirta, T. and Franses, P. H. (2002). Smooth transition autoregressive models: a survey of recent developments. Econometric Reviews 21(1), 1-47. doi:10.1081/etc-120008723"), ("forecast-workflow",))
add_topic("generalised-impulse-responses", "Generalised impulse responses of nonlinear models", """
    In a linear model a shock's effect is the same whenever it arrives, scaled by its size, and a negative shock's is
    the mirror image of a positive one's. In a threshold, smooth-transition or Markov-switching model none of this
    holds: the response depends on the state the shock arrives in, its size and its sign. Koop, Pesaran and Potter's
    generalised impulse response compares two futures from the same history: one where the shock hits, one where it
    does not, both simulated with the same future shocks (and regimes) and averaged over many draws. The difference,
    period by period, is the response to that shock given that history.

    Histories are grouped by the regime the shock arrives in, say recession and expansion, and averaged within each
    group; the difference between the groups is the state dependence. Shocks of +1 and -1 standard deviations show
    sign asymmetry, of 1 and 2 whether responses scale. With the regime evolving, a large shock may push the model into
    the other regime; holding it fixed gives that regime's linear responses, the comparison that isolates the
    switching. A Markov-switching model's regimes follow their own chain, which the shock does not move, so with lag
    coefficients common to the regimes the responses differ only through the shock's impact. The simulated futures
    share their shocks and come in mirrored pairs, so for a linear model the generalised response is the ordinary
    one exactly; bands come from draws of the parameters.
    """, ("Koop, G., Pesaran, M. H. and Potter, S. M. (1996). Impulse response analysis in nonlinear multivariate models. Journal of Econometrics 74(1), 119-147. doi:10.1016/0304-4076(95)01753-4",
          "Potter, S. M. (2000). Nonlinear impulse response functions. Journal of Economic Dynamics and Control 24(10), 1425-1446. doi:10.1016/s0165-1889(99)00013-5",
          "Kilian, L. and Lütkepohl, H. (2017). Structural Vector Autoregressive Analysis. Cambridge University Press. doi:10.1017/9781108164818"),
          ("smooth-transition", "markov-switching", "large-and-switching-vars"))
add_topic("at-risk", "At risk: growth, inflation and other variables at risk", """
    Growth at risk asks how bad growth could be, not only what it is expected to be. Quantile regressions of future
    growth on today's conditions show that tight financial conditions lower the low quantiles of growth much more
    than the median: downside risk moves, while the centre stays put. Matching each period's predicted quantiles with
    a skewed t gives a whole predictive distribution, its 5% quantile (growth at risk) and its expected shortfall.

    The same steps serve any variable: at_risk(data, outcome, regressors, horizons=(1, 4), tail="lower") is growth at
    risk with outcome "dlog(gdp)*400"; inflation at risk looks at both tails (tail="both"), with lagged inflation and
    expectations constrained to sum to one (restrictions="infl_lag + infl_exp = 1", bounds={"infl_lag": (0, 1)}), as
    López-Salido and Loria do; unemployment at risk at the upper tail (tail="upper", future="change"). future= is
    the outcome averaged over the next h periods ("average"), its value h periods ahead ("point") or its change. The
    tail only chooses what is shown first: the whole distribution is kept either way.

    For each period: the lower and upper at-risk quantiles; expected shortfall below the lower one and expected
    longrise above the upper one; downside and upside relative entropy, how much more probability the period's
    distribution puts in each half than the unconditional distribution does; the probability of falling below or
    rising above a threshold (P(inflation > 3%)); the mean, spread, skewness and kurtosis; and any of them by horizon
    (the term structure: near-term gains, medium-term losses). The skewed t can be replaced by the skew normal, the
    normal or the quantiles joined by a monotone spline (fit="interpolated"), which forces no one shape; the Fit view
    shows how far each period's fit misses the quantiles. Any four or more quantiles can be matched, such as the
    IMF's country tool's 10, 25, 75 and 90%.

    The 5% quantile rests on few observations: with 180 quarters, about nine below it. A block bootstrap
    (bootstrap="block", 999 draws) re-estimates every regression on resampled blocks of periods, giving bands for the
    coefficients, the quantiles and, for one period, the tail measures. Out of sample, gar.backtest(data, (first,
    last)) re-estimates at each origin and scores each forecast's whole distribution: its CRPS, log score and PIT,
    and the share of outturns below the 5% quantile (about one in twenty when the tail is right). Its hit tests
    (bt.quantile_hits(), the backtest window's Hit tests, or Forecast → Evaluate → Quantile hit tests…) count, for
    each quantile and horizon, the outturns below it (above it for a quantile above the median), with Kupiec's test
    of their share and Engle and Manganelli's dynamic quantile test of whether they can be predicted from their own
    past and the quantile. With a few dozen forecasts only a handful of hits are expected at 5%, so neither test has
    much power; beyond one step ahead the hits overlap and the dynamic quantile test rejects too often.

    On a panel (countries by quarter), the coefficients are common and each country has its own intercept at each
    quantile, its fixed effect, as in the IMF's panel growth at risk (Adrian, Grinberg, Liang and Malik). By default
    (fixed_effects="dummies") the effects come from one linear programme with a dummy per country, so countries can
    differ in tail risk as well as in mean growth; this suits the usual panel of 10 to 40 countries over 100 or more
    quarters. With short panels, penalty= shrinks the effects towards a common intercept (Koenker's penalty), and
    fixed_effects="canay" removes each country's mean effect before a pooled quantile regression (Canay's two-step:
    it assumes the effects shift the whole distribution equally). Each country's quantiles, distributions and
    measures follow from the common coefficients and its effects: gar.at_risk(4, entity="US"), gar.entity("US"),
    gar.by_entity(4) for every country at once, gar.fixed_effects(4) for the effects. The bootstrap draws the same
    blocks of quarters for every country, keeping the correlation across countries. Fitting the distributions takes
    about a tenth of a second for each country and quarter; workers= spreads the countries over processes.

    What drives the tail? gar.contributions(4) splits each period's predicted quantile (the 5% one by default) into
    each regressor's coefficient times its value, beside the intercept (a country's fixed effect on a panel);
    centred=True measures each from its mean, and plot_contributions draws the bars. With financial conditions indices
    as the regressors (Estimate → Factors → Financial conditions indices…), these are the IMF's bars of which group of
    indicators moves the lower tail.

    What if conditions tightened? A scenario holds the quantile regressions' coefficients, moves the conditions at one
    period (the latest by default) and fits the distribution again: gar.scenario(shift={"nfci": 1}) adds to a
    regressor, scale={"nfci": 0.5} multiplies it by 1.5 (the IMF tool's shock to a partition, X(1 + s), which moves an
    index away from zero: it eases one below its mean), and set={"nfci": 2} replaces it, with a number, a value by
    horizon ({1: 0.5, 4: 2}) or a series such as a forecast round's path, read at the period. Its risk() gives the
    measures by horizon with the probability below a threshold (below=0: a contraction), change() the same less the
    baseline (the conditions as they are), and plot() the two densities. covariance= ("sample": the regressors'
    covariance; or standard deviations by name) with draws= adds correlated shocks around the scenario and pools the
    draws' distributions as one mixture: the uncertainty about where conditions will be on top of the uncertainty
    about growth given them; each draw is one more fit, about a tenth of a second per draw and horizon for the skewed
    t. gar.scenarios({"tight": {"shift": {"nfci": 1}}, "easy": {"shift": {"nfci": -1}}}) runs several into a
    scenario set compared with a baseline, whose Impact, Densities and policy brief read them (Estimate → VARs and local
    projections → At-risk scenarios…, where "tight: nfci + 1; imf: nfci * 1.5; held: nfci = 0" types them).

    Is the quantile regression better than the alternatives? gar.benchmark(data, ("2005Q1", "2019Q4")) backtests a
    benchmark on the same target, predictors and horizons: kind="garch" (the default) is a regression of the target on
    the predictors with skewed-t GARCH errors, whose distribution moves only in location and scale; kind="bvar-sv" a
    VAR in the outcome and predictors with stochastic volatility (BVARSV), slow because every origin is a Gibbs run;
    kind="historical" the empirical quantiles of the target's own known past, the unconditional reading. Each keeps
    each forecast's distribution, and gar.calibration(4, backtest=bench) scores its hits and quantile loss as the
    model's. A backtest lists the origins that made no forecast in bt.exclusions (too little history, with the targets
    available and required by min_obs=; regressors missing), and each row its effective sample, so too little
    evidence is not read as low risk; vintages= and outcomes="first" score the targets against their first release.
    Compare them with the model's backtest by
    bt.compare(bench, "g", 1, loss="quantile", tau=0.05), the 5% quantile's tick loss (the tail), or loss="crps"
    (Estimate → VARs and local projections → At-risk benchmark…). at_risk(..., bayes=True) estimates the quantile
    regressions as Bayesian quantile regressions (BayesQuantile: the asymmetric Laplace likelihood, Kozumi and
    Kobayashi's Gibbs sampler), whose posterior draws give the bands in place of a bootstrap: Bayesian under that
    working likelihood, not frequentist intervals.
    """, ("Adrian, T., Boyarchenko, N. and Giannone, D. (2019). Vulnerable growth. American Economic Review 109(4), 1263-1289. doi:10.1257/aer.20161923",
          "Azzalini, A. and Capitanio, A. (2003). Distributions generated by perturbation of symmetry with emphasis on a multivariate skew t-distribution. Journal of the Royal Statistical Society, Series B (Statistical Methodology) 65(2), 367-389. doi:10.1111/1467-9868.00391",
          "Canay, I. A. (2011). A simple approach to quantile regression for panel data. Econometrics Journal 14(3), 368-386. doi:10.1111/j.1368-423x.2011.00349.x",
          "Chernozhukov, V., Fernández-Val, I. and Galichon, A. (2010). Quantile and probability curves without crossing. Econometrica 78(3), 1093-1125. doi:10.3982/ecta7880",
          "Koenker, R. (2004). Quantile regression for longitudinal data. Journal of Multivariate Analysis 91(1), 74-89. doi:10.1016/j.jmva.2004.05.006",
          "Koenker, R. and Ng, P. (2005). Inequality constrained quantile regression. Sankhyā 67(2), 418-440.",
          "López-Salido, D. and Loria, F. (2020). Inflation at risk. Finance and Economics Discussion Series 2020-013, Board of Governors of the Federal Reserve System. doi:10.17016/FEDS.2020.013",
          "Adrian, T., Grinberg, F., Liang, N. and Malik, S. (2018). The term structure of growth-at-risk. IMF Working Paper 18/180.",
          "Prasad, A., Elekdag, S., Jeasakul, P., Lafarguette, R., Alter, A., Feng, A. X. and Wang, C. (2019). Growth at risk: concept and application in IMF country surveillance. IMF Working Paper 19/36. doi:10.5089/9781484397015.001",
          "Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk measurement models. Journal of Derivatives 3(2), 73-84. doi:10.3905/jod.1995.407942",
          "Engle, R. F. and Manganelli, S. (2004). CAViaR: conditional autoregressive value at risk by regression quantiles. Journal of Business and Economic Statistics 22(4), 367-381. doi:10.1198/073500104000000370"),
          ("quantile-regression", "local-projections", "forecast-workflow", "financial-conditions"))
add_topic("financial-conditions", "Financial conditions indices", """
    A financial conditions index sums up many indicators (spreads, volatility, credit, house prices) in one number,
    higher when conditions are tighter. Growth at risk conditions on such indices, and the IMF's methodology builds
    them by partitions: the indicators are grouped by what they measure (the price of risk, leverage, external
    conditions), and each group becomes one index, its first principal component (Estimate → Factors → Financial
    conditions indices…; partitions(data, {"price_of_risk": [...], "leverage": [...]}) in code). Each index has mean 0
    and standard deviation 1.

    Indicators rarely start together. Rather than cut every group to its shortest series, the EM algorithm for
    principal components fills the missing values (Stock and Watson): each starts at its series' mean, is replaced by
    the first component's fit, and the component is recomputed until the filled values settle. An index then covers
    every period with at least one of its series, and the Observed tab says how many lie behind each period: the early
    periods rest on fewer series. A component's sign is arbitrary, so name a series each index rises with (a spread;
    -name for one it falls with, such as equity returns), and it keeps its meaning from one vintage to the next.

    On a panel each country's groups are reduced on its own data. Estimate → Factors → Global index… (global_index)
    takes the first principal component of one index across the countries, the IMF's Global FCI. Add the indices to the
    dataset (Data → Add results to dataset…, or fci.add_to(data)) and use them as regressors in Estimate → VARs and local projections → At risk…;
    the Contributions tabs then split each period's tail quantile into what each index adds, beta_j(q) x_j,t, which
    group drives the lower tail.

    The IMF's other reduction, linear discriminant analysis (Method: LDA; method="lda", outcome="gdp"), weighs each
    group's series to separate low-growth periods from the rest rather than to explain their variance. As the IMF's
    tool forms them, a period is low when GDP's annualized growth over the next four quarters (Horizon) is below its 30%
    quantile (Cutoff), each country's own on a panel; the Classes tab gives the threshold and the periods in each
    class, and the index rises as a period looks more like the low ones. Because growth chose the weights, an LDA index
    explains growth better in sample than it will out of sample: judge it by At risk's Backtest, not its fit.

    An index in the style of the Chicago Fed's NFCI is a dynamic factor of many indicators instead: in Estimate →
    Mixed frequency → Dynamic factor model (nowcasting)…, give the monthly indicators, one factor and Keep each
    series' full history (under Advanced settings), so that the months before an indicator starts are missing rather than cut; the Factors
    tab is the index. The adjusted form (the ANFCI) first regresses each indicator on current activity and inflation
    and takes the factor of the residuals, so that it measures conditions beyond the state of the economy. The task
    page Build a financial conditions index takes all of this step by step.
    """, ("Prasad, A., Elekdag, S., Jeasakul, P., Lafarguette, R., Alter, A., Feng, A. X. and Wang, C. (2019). Growth at risk: concept and application in IMF country surveillance. IMF Working Paper 19/36. doi:10.5089/9781484397015.001",
          "Stock, J. H. and Watson, M. W. (2002). Macroeconomic forecasting using diffusion indexes. Journal of Business and Economic Statistics 20(2), 147-162. doi:10.1198/073500102317351921",
          "Adrian, T., Boyarchenko, N. and Giannone, D. (2019). Vulnerable growth. American Economic Review 109(4), 1263-1289. doi:10.1257/aer.20161923"),
          ("at-risk", "factor-analysis", "nowcasting"))
add_topic("panel-var", "Panel VARs", """
    A panel VAR fits one VAR to many entities (firms, countries, regions), each with its own fixed effect. With few
    periods per entity, demeaning biases the lags towards zero (Nickell), so the standard estimator transforms each
    variable by forward orthogonal deviations, which removes the fixed effect without that bias, and instruments the
    transformed lags with their levels (GMM). More instrument lags than lags over-identify the model, and Hansen's J
    tests them. Granger tests, impulse responses and variance decompositions work as for a VAR.

    A historical decomposition is entity by entity: each entity's data split into the shocks' contributions and a
    baseline from its first observations and its fixed effect (its mean of the data less the lags' effect). The
    window shows one entity at a time; the dialog's Entity, or hd.select(entity), picks it.

    Bands for responses and historical decompositions come from draws of the coefficients from their estimated
    (clustered) distribution, with the residual covariance held at its estimate; bootstrap="pairs" instead resamples
    whole entities and estimates the panel VAR again on each draw, each with its own residual covariance.
    """, ("Abrigo, M. R. M. and Love, I. (2016). Estimation of panel vector autoregression in Stata. Stata Journal 16(3), 778-804. doi:10.1177/1536867x1601600314",
          "Arellano, M. and Bover, O. (1995). Another look at the instrumental variable estimation of error-components models. Journal of Econometrics 68(1), 29-51. doi:10.1016/0304-4076(94)01642-d",
          "Holtz-Eakin, D., Newey, W. and Rosen, H. S. (1988). Estimating vector autoregressions with panel data. Econometrica 56(6), 1371-1395. doi:10.2307/1913103",
          "Love, I. and Zicchino, L. (2006). Financial development and dynamic investment behavior: evidence from panel VAR. Quarterly Review of Economics and Finance 46(2), 190-210. doi:10.1016/j.qref.2005.11.007"), ("var",))
add_topic("bayesian-equations", "Bayesian estimation of an equation", """
    Bayesian estimation combines what the data say with what is known beforehand: a
    prior for each coefficient (and the error's standard deviation), stated here by
    its mean and standard deviation. The result is the posterior: a distribution for
    each coefficient, summarised by its mean, median, standard deviation and highest
    posterior density (HPD) interval, the shortest interval holding, say, 90% of it.
    A tight prior pulls an estimate towards its mean; a coefficient with no prior is
    left to the data (a flat prior), so with no priors at all the posterior mean is
    close to least squares.

    The posterior is explored by drawing from it. With normal (or no) priors on the
    coefficients of a linear equation, each step can be drawn exactly (Gibbs
    sampling); otherwise, and for logit, probit and Poisson equations, random-walk
    Metropolis-Hastings proposes moves and accepts some. The No-U-Turn sampler (NUTS,
    sampler "nuts") instead follows the posterior's slope, moving far at each step, so
    fewer draws carry as much information; its burn-in tunes its step size and scales,
    and a divergent transition warns that the draws near it may be biased. Its mass
    matrix (Metric) is diagonal by default; dense also undoes correlations between
    coefficients, and mode keeps the curvature at the posterior mode. Several chains started apart
    should agree: R-hat near 1 and large effective sample sizes suggest they do.
    Draws at the start of each chain (the burn-in) are discarded.

    The posterior mean of the draws is itself an estimate of the posterior mean, with a
    Monte Carlo standard error (MCSE): the posterior standard deviation over the square
    root of the effective sample size. Correlated draws are worth fewer independent ones,
    so their MCSE is larger. Draw more until it is small beside the standard deviation and
    the precision you report. A quantile (a band's edge) has an MCSE too, larger than the
    mean's: mcse() on a Bayesian equation, VAR or DSGE posterior gives both, from the
    effective sample size or from batch means (the means of consecutive blocks of draws).

    An equation with ARMA errors (AR and MA orders in the dialog) is sampled too, on the
    exact likelihood. Its AR and MA coefficients are drawn through their partial
    autocorrelations, each between -1 and 1, so every draw is stationary and invertible,
    and their priors (ar[1], ma[1]...) are on those: for one lag, the coefficient itself.
    The posterior predictive distribution, each future path from a posterior draw with
    its own shocks, gives density forecasts and fan charts that include parameter
    uncertainty; predictive checks compare the data's mean, spread and autocorrelations
    with those of samples replicated from the model.
    """, ("Hoffman, M. D. and Gelman, A. (2014). The No-U-Turn sampler: adaptively setting path lengths in Hamiltonian Monte Carlo. Journal of Machine Learning Research 15, 1593-1623.",
          "Betancourt, M. (2017). A conceptual introduction to Hamiltonian Monte Carlo. arXiv:1701.02434.",
          "Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A. and Rubin, D. B. (2013). Bayesian Data Analysis, 3rd ed. CRC Press. doi:10.1201/b16018",
          "Koop, G. (2003). Bayesian Econometrics. Wiley.",
          "Monahan, J. F. (1984). A note on enforcing stationarity in autoregressive-moving average models. Biometrika 71(2), 403-404. doi:10.1093/biomet/71.2.403",
          "Haario, H., Saksman, E. and Tamminen, J. (2001). An adaptive Metropolis algorithm. Bernoulli 7(2), 223-242. doi:10.2307/3318737"), ("bayesian-var", "least-squares"))
add_topic("bayesian-var", "Bayesian VARs", """
    A VAR has many coefficients for the data available: with 4 variables and 4 lags,
    each equation estimates 17. Least squares then fits noise, and forecasts suffer.
    A Bayesian VAR shrinks the coefficients towards a simple benchmark, by an amount
    the data can override.

    The Minnesota prior (Litterman) centres each equation on a random walk (each
    variable's own first lag 1, everything else 0; use 0 for growth rates), shrinks
    longer lags more, and scales each coefficient by the relative volatility of the
    two variables. (Litterman's original also shrinks other variables' lags more than
    a variable's own; the conjugate form cannot, the independent form can, see below.) Its tightness
    sets the strength:
    smaller values shrink more. The sum-of-coefficients prior and the single-unit-root
    (initial observation) prior, added as dummy observations, pull towards unit roots
    and cointegration, which helps forecasts of trending data.

    In its conjugate normal-inverse-Wishart form the posterior is known exactly, so
    draws are cheap and exact, and the marginal likelihood (how well the prior and
    model predicted the data) can be computed. Choosing the hyperparameters to maximise
    it lets the data decide how much to shrink (Giannone, Lenza and Primiceri). Impulse
    responses and forecasts from the posterior draws include parameter uncertainty;
    their bands are credible intervals. The conjugate form ties cross-variable
    shrinkage to own-variable shrinkage. The independent normal-Wishart form
    (NormalWishart) frees it: other variables' lags get their own tightness
    (cross_tightness), and each equation's prior no longer depends on the others' error
    variances. Its posterior is sampled by Gibbs, alternating the coefficients given
    the error covariance and the covariance given the coefficients; it has no closed-form
    marginal likelihood, but Chib's method estimates it from the draws, and its
    hyperparameters can be chosen by that estimate (more slowly).

    The hierarchical prior of Giannone, Lenza and Primiceri (GLP) treats the
    hyperparameters as unknowns with priors of their own: rather than one best
    tightness, it weighs each by how well it predicted the data and by how plausible
    it is beforehand. Its hyperparameters can be fixed at their most probable values
    or integrated over (MCMC), so that the bands also reflect doubt about how much
    to shrink. With decay_hyperprior=True how fast longer lags shrink (the lag decay)
    is estimated with them, under a gamma hyperprior centred on GLP's value of 1.
    """, ("Litterman, R. B. (1986). Forecasting with Bayesian vector autoregressions: five years of experience. Journal of Business and Economic Statistics 4(1), 25-38. doi:10.2307/1391384",
          "Doan, T., Litterman, R. and Sims, C. (1984). Forecasting and conditional projection using realistic prior distributions. Econometric Reviews 3(1), 1-100. doi:10.1080/07474938408800053",
          "Sims, C. A. and Zha, T. (1998). Bayesian methods for dynamic multivariate models. International Economic Review 39(4), 949-968. doi:10.2307/2527347",
          "Bańbura, M., Giannone, D. and Reichlin, L. (2010). Large Bayesian vector auto regressions. Journal of Applied Econometrics 25(1), 71-92. doi:10.1002/jae.1137",
          "Giannone, D., Lenza, M. and Primiceri, G. E. (2015). Prior selection for vector autoregressions. Review of Economics and Statistics 97(2), 436-451. doi:10.1162/rest_a_00483",
          "Chib, S. (1995). Marginal likelihood from the Gibbs output. Journal of the American Statistical Association 90(432), 1313-1321. doi:10.1080/01621459.1995.10476635",
          "Kadiyala, K. R. and Karlsson, S. (1997). Numerical methods for estimation and inference in Bayesian VAR models. Journal of Applied Econometrics 12(2), 99-132. doi:10.1002/(sici)1099-1255(199703)12:2<99::aid-jae429>3.0.co;2-a"),
          ("var",))
add_topic("cointegration", "Cointegration and VECMs", """
    Unit-root series are cointegrated when a combination of them is stationary: they
    share a long-run equilibrium. A vector error-correction model adds the deviations
    from that equilibrium to a VAR in differences; Johansen's trace and
    maximum-eigenvalue tests choose the number of cointegrating relations. A single relation can be estimated by
    fully modified OLS, canonical cointegrating regression or dynamic OLS, whose z statistics are standard normal
    (Estimate → VARs and local projections → Cointegrating regression; Start and End limit the sample, and a
    condition on the rows under Advanced leaves rows out, the rows kept then taken as consecutive periods). Their
    long-run covariance uses the Bartlett kernel with Newey and West's (1994) automatic bandwidth, as arch 9 and
    R's sandwich choose it. Gregory and Hansen's test allows the relation to break once. In panels with long time
    series, the mean group and pooled mean group estimators let each unit have its own dynamics, the latter with a common long run, and
    common correlated effects absorb factors common to all units (Test → Gregory-Hansen cointegration test, and
    Estimate → VARs and local projections → Panel mean group and CCE).

    Panel cointegration tests have the null of no cointegration. Pedroni's seven statistics test each unit's
    cointegrating regression residuals for a unit root: the four panel statistics pool them (a common autoregressive
    coefficient under the alternative), the three group statistics average them (each unit its own). Kao's tests pool
    one regression with unit constants and a common slope. Westerlund's tests ask whether each unit's error-correction
    coefficient is zero: Gt and Ga average the units' (the alternative: some units correct), Pt and Pa pool them (all
    do). All assume the units are independent; with a strong common factor, demean the data by period first.
    """, ("Johansen, S. (1995). Likelihood-Based Inference in Cointegrated Vector Autoregressive Models. doi:10.1093/0198774508.001.0001",
          "Gregory, A. W. and Hansen, B. E. (1996). Residual-based tests for cointegration in models with regime shifts. Journal of Econometrics 70(1), 99-126. doi:10.1016/0304-4076(69)41685-7",
          "Pesaran, M. H. (2006). Estimation and inference in large heterogeneous panels with a multifactor error structure. Econometrica 74(4), 967-1012. doi:10.1111/j.1468-0262.2006.00692.x",
          "Pesaran, M. H., Shin, Y. and Smith, R. P. (1999). Pooled mean group estimation of dynamic heterogeneous panels. Journal of the American Statistical Association 94(446), 621-634. doi:10.1080/01621459.1999.10474156",
          "Phillips, P. C. B. and Hansen, B. E. (1990). Statistical inference in instrumental variables regression with I(1) processes. Review of Economic Studies 57(1), 99-125. doi:10.2307/2297545",
          "Stock, J. H. and Watson, M. W. (1993). A simple estimator of cointegrating vectors in higher order integrated systems. Econometrica 61(4), 783-820. doi:10.2307/2951763",
          "Pedroni, P. (1999). Critical values for cointegration tests in heterogeneous panels with multiple regressors. Oxford Bulletin of Economics and Statistics 61(s1), 653-670. doi:10.1111/1468-0084.61.s1.14",
          "Pedroni, P. (2004). Panel cointegration: asymptotic and finite sample properties of pooled time series tests with an application to the PPP hypothesis. Econometric Theory 20(3), 597-625. doi:10.1017/s0266466604203073",
          "Kao, C. (1999). Spurious regression and residual-based tests for cointegration in panel data. Journal of Econometrics 90(1), 1-44. doi:10.1016/s0304-4076(98)00023-2",
          "Westerlund, J. (2007). Testing for error correction in panel data. Oxford Bulletin of Economics and Statistics 69(6), 709-748. doi:10.1111/j.1468-0084.2007.00477.x"), ("unit-roots", "var", "panel-data"))
add_topic("derived-series", "Derived series", """
    A derived series keeps the recipe that made it: a formula such as dlog(y), or a
    filter such as the HP trend of y. When a series it uses changes, it is recomputed,
    and so is anything derived from it. Plain series made with with_series keep their
    values (like EViews' genr); derived series follow their inputs (like its
    auto-updating series). Recipes are saved with the data. Two-sided filters revise
    their whole history when the series changes, just as they do when a new release
    arrives; results estimated on the old values are then flagged out of date. Taking
    a subset of a dataset, or converting its frequency, keeps the values but drops the
    recipes. Formulas can hold conditions, which give 1 where true and 0 where false
    (missing where a value is missing): comparisons (<, <=, >, >=, ==, !=) joined with
    and, or and not, as in recession = gy < 0. They make dummies, regressors written in
    an equation (c ~ y + (gy < 0)) and the shading of charts. Besides d(), dlog(),
    pch(), log(), exp() and the rest, formulas can use distribution functions such as
    normcdf(x) and tinv(p, df), and moving-window statistics such as movavg(x, 4) and
    movcorr(x, y, 12) (see Distribution functions and moments).

    - Rounding: round(x) and round(x, n) round to n decimals with halves away from zero, as MATLAB and Excel do
      (round(2.5) is 3); floor(x) and ceil(x) round down and up; log10(x) is the base-10 logarithm.
    - Missing values: na is the missing value, isna(x) is 1 where x is missing and 0 where not, and fillna(x, v) is v
      where x is missing.
    - iif(c, a, b) is a where the condition holds, b where not, and missing where the condition is:
      iif(gy > 0, gy, na).
    - From the data's rows: year(), quarter(), month() and day() of each period's first day, and obsnum(), the
      observation's number within each entity; normrnd(mu, sigma, seed=s) and unifrnd(a, b, seed=s) draw one number
      a row, seeded so the draws are the same each time and when the project is replayed.

    These work on data (Calculate series, data.eval, regressors
    written in an equation), not in models; random draws are values, so make them
    with Calculate series rather than as a derived series.
    """, (), ("trend-cycle-filters", "distributions-and-moments"))
add_topic("distributions-and-moments", "Distribution functions and moments", """
    Formulas (derived series, equations, measurement maps and model text) can use
    distribution functions named as in MATLAB and Dynare:

    - normpdf, normcdf and norminv (x, then optionally mu and sigma: normcdf(x) is the standard normal)
    - tpdf, tcdf and tinv (x, df)
    - chi2pdf, chi2cdf and chi2inv (x, df)
    - fpdf, fcdf and finv (x, d1, d2)
    - gampdf, gamcdf and gaminv (x, a, b: shape a and scale b, so the mean is a*b, as in MATLAB)
    - betapdf, betacdf and betainv (x, a, b)
    - lognpdf, logncdf and logninv (x, mu, sigma of log x)
    - unifpdf, unifcdf and unifinv (x, a, b, default 0 and 1)
    - exppdf, expcdf and expinv (x, mu: the mean, not the rate)
    - poisspdf and poisscdf (k, lambda)
    - binopdf and binocdf (k, n, p)
    - erf and erfc

    The inv
    functions are quantiles: norminv(0.975) is 1.96; poissinv (p, lambda) and binoinv
    (p, n, p) are MATLAB's, the smallest integer k with cdf(k) >= p, and have no
    derivative (a model cannot be linearised through them). Arguments may be expressions and
    parameters, and models using these functions are linearised with their exact
    derivatives; where no derivative is offered (in the degrees of freedom of t,
    chi-squared and F, the shape parameters of gamma and beta, a binomial's n),
    linearisation stops with a message rather than an approximation. Dynare and IRIS
    files can use normcdf, normpdf and erf; the others cannot be exported to them.

    Moving-window statistics look back over the last n periods, within each entity of a
    panel:

    - movavg(x, n), movsum, movsd, movvar, movmin and movmax
    - between two series, movcov(x, y, n), movcorr(x, y, n) and movbeta(y, x, n), the slope of a rolling regression
      of y on x

    They are missing until a full window of data is
    there, and variances use n - 1. Centred windows put the window around t:
    cmovavg(x, 5) uses x[+2] ... x[-2] (an even n one more lag than leads), and every
    moving function has one (cmovsum ... cmovbeta); a model reads their leads as
    leads. Expanding windows use every period up to t, within each entity: cumavg(x),
    cumsum, cumsd, cumvar, cummin, cummax, cumcov(x, y), cumcorr(x, y) and
    cumbeta(y, x), as pandas' expanding(); they work on data only, not in models.

    Where the latest value stands in its window, for surveillance charts and alerts:

    - movzscore(x, n) is (x - mean) / standard deviation over the last n periods
    - movrzscore(x, n) the robust form, (x - median) / (1.4826 x the median absolute deviation), which a single
      outlier in the window hardly moves
    - movpctrank(x, n) the percentile rank of x among the n values of its window, itself included, from 100/n for the
      smallest to 100 for the largest, tied values sharing the average of their ranks (100 (below + (equal + 1) / 2)
      / n)
    - movquantile(x, n, q) the q quantile of the window (0.5 the median)

    Like the other moving functions they are
    missing until the window is full or when a value in it is missing, and a constant
    window's z-score is missing. expzscore(x), exprzscore(x) and exppctrank(x) use
    every period up to t (data only). Against a fixed reference period, use
    pymetrix.heatmap.normalise(data, series, reference=("2010", "2019")).

    For a dataset:

    - describe() gives count, mean, standard deviation, percentiles, skewness and excess kurtosis (bias-corrected, as
      pandas and Excel compute them; 0 for a normal)
    - corr() Pearson, Spearman or Kendall correlations
    - cov() covariances
    - partial_corr() correlations holding other series constant
    - crosscorrelogram() the correlations of x(t) with y(t+k) at leads and lags
    - autocov() the autocovariances of a series
    """, ("Johnson, N. L., Kotz, S. and Balakrishnan, N. (1994). Continuous Univariate Distributions, 2nd ed.",
          "Joanes, D. N. and Gill, C. A. (1998). Comparing measures of sample skewness and kurtosis. The Statistician 47(1), 183-189.",
          "Box, G. E. P., Jenkins, G. M., Reinsel, G. C. and Ljung, G. M. (2015). Time Series Analysis, 5th ed., chapter 12 (cross-correlations)."),
          ("derived-series", "diagnostic-tests"))
add_topic("selections-and-loops", "Selections and loops", """
    A selection is an ordered set of series names: listed, chosen by pattern (*_cycle) or
    by metadata (units, adjustment), like column selectors in R, polars and Julia. Loops
    over a selection replace EViews' for %s loops: the dialogs (Derived series for each
    selected, Equation for each selected series, Test each selected series) and the
    selection methods (formulas, fit, test, map) use templates with {s} for the series
    name, and return results side by side. In Python, for name in selection: works
    as for any list, f-strings replace %s substitution, and ordinary variables replace !i
    scalars. Everything run in the Immediate or Code window is recorded, loops included.
    """, (), ("derived-series",))
add_topic("generate-for-each", "Calculate series for each", """
    Data > Calculate series makes one series from a formula; fill in For each and it
    makes one for each of several series. For each takes names (gdp cons inv),
    wildcards (*_sa, ip_*: * any run of characters, ? one character) or both; in a
    dataset's window, pick series in the series list and press Generate for each.
    Series and Formula are then templates: {x} is each series, so {x}_g with
    100*d(log({x})) makes gdp_g = 100*d(log(gdp)) and so on, and {1}, {2}... are the
    parts the wildcards matched, so ip_* with {1}_growth turns ip_us into us_growth
    (each * takes as much as it can, left first). {{ and }} are literal braces. The
    preview lists every new series and its formula before anything is made, and
    flags names that are not valid, formulas that do not parse or use series the
    dataset lacks, names made twice, and series that exist already: tick Replace to
    overwrite them, as for a single series. Keep updated makes them derived series.
    The step records the expansion as one ordinary call listing every new series,
    data = data.with_series(gdp_g="100*d(log(gdp))", cons_g=...), or derive with Keep
    updated, so the script says exactly what was made and replays the same whatever
    series are added later; reopening the step shows the templates again. In Python,
    data.with_each("gdp cons inv", "{x}_g", "100*d(log({x}))") does the same and is
    recorded the same way, and pymetrix.data.each.preview_each shows the rows. On a
    panel each series is computed within each entity, as for any formula.
    """, (), ("derived-series", "selections-and-loops"))
add_topic("samples", "Samples", """
    A sample chooses the rows a command uses: a span of periods, entities of a panel
    (country: DEU, FRA), a span per entity, and a condition on the data, in any
    combination. Name one with Data > Sample > Create named sample (Sample(...) in code) and make it a
    dataset's active sample with Data > Sample > Set active sample (data.with_sample(...)), the
    equivalent of EViews' smpl: estimation, tests, tables and graphs on that dataset
    then use it unless they are given another span. It belongs to the dataset, and the
    line that sets it is recorded, so scripts and projects replay it. A sample only
    selects rows: lags still reach back before it, never across entities, and generated
    series are computed over all the data. Conditions are kept as
    text and applied to the data each time; results record the sample they used. In
    code, samples combine with & (and), | (or) and ~ (not).

    To assign a series only within a sample, as EViews' smpl followed by y = ... does,
    give the sample under Within in Data > Calculate series (with_series(y="...",
    within=Sample(...)) in code): the sample's rows are assigned and the others keep
    their values, missing in a new series. A formula that uses the series it assigns,
    such as y[-1]*1.02, is then computed one period at a time, each period seeing the
    values just assigned, as in EViews. with_series(y=None) makes a series of missing
    values (EViews' series y). File > New dataset makes an empty dataset of a frequency
    from a first to a last period (Dataset.empty("Q", "1990Q1", "2030Q4"); EViews'
    wfcreate). Data with no dates, one row per period in order, are dated from a first
    period: File > Load data's Dates start at with a frequency, for a CSV or Excel file,
    or Dataset.from_frame(df, start="1990Q1", freq="Q") (R's ts(x, start = c(1990, 1),
    frequency = 4)). The start must begin a period: 1990-03 is not a quarter's start.

    A condition uses column names, numbers, text and dates in quotes (time >= '2000Q1'),
    comparisons, in [...] (country in ['DEU', 'FRA']), and, or, not, arithmetic and the
    functions abs, sqrt, exp, log, log10, log1p, expm1, floor, ceil, the trigonometric ones
    and arctan2. Anything else (@ references, attribute access with a dot, other functions)
    is refused before it runs, so a condition in someone else's project cannot run code.

    A missing value fails every comparison but !=: x != 4 keeps the rows where x is
    missing, as pandas does, where a formula's (x != 4) is missing there. Write
    x != 4 and x == x to drop them. A later release will drop those rows, as formulas do.
    """, (), ("selections-and-loops",))
add_topic("state-space", "State space and the Kalman filter", """
    A state-space model links observed series to unobserved states, such as potential
    output, the trend, the cycle or the neutral rate, that evolve with shocks. The Kalman
    filter estimates the states period by period from the data up to then (filtered,
    real-time estimates); the smoother uses all the data (smoothed, two-sided estimates).
    The likelihood from the filter gives maximum-likelihood estimates of the parameters,
    or the posterior mode when parameters have priors. Unit-root states such as trends
    start diffuse (unknown); stationary states such as cycles and gaps start from their
    stationary distribution. The HP filter is the smoothed trend of a smooth-trend model
    with signal-to-noise ratio 1/lambda.

    With diffuse states the log likelihood is the exact diffuse likelihood (Durbin and
    Koopman 2012, section 7.2.2): the first d periods, until the diffuse states are pinned
    down, each add -(log 2 pi + log F_inf)/2 per observation, the later ones the usual
    -(log 2 pi + log F + v^2/F)/2. statsmodels' UnobservedComponents and SARIMAX report by
    default the likelihood of the later periods given the first d (Harvey 1989), higher by
    d/2 log 2 pi + 1/2 sum log F_inf: 7.367 for a local linear trend with a quarterly
    seasonal (d = 5). Diffuse periods in the likelihood (Advanced; diffuse_terms="exclude"
    in code) reports that convention. Estimates and standard errors do not change, only
    the level of the log likelihood, AIC, BIC and HQ. Compare criteria across models only
    in one convention and with the same diffuse states; never compare one package's level
    with another's without checking which terms each counts.
    """, ("Durbin, J. and Koopman, S. J. (2012). Time Series Analysis by State Space Methods, 2nd ed. doi:10.1093/acprof:oso/9780199641178.001.0001",
          "Harvey, A. C. (1989). Forecasting, Structural Time Series Models and the Kalman Filter. doi:10.1017/cbo9781107049994",
          "Hamilton, J. D. (1994). Time Series Analysis, chapter 13, \"The Kalman filter\". Princeton University Press. doi:10.2307/j.ctv14jx6sm"), ("trend-cycle-filters",))
add_topic("custom-estimators", "Writing your own estimator or solver", """
    NumPy, pandas and SciPy are ready in the Immediate and Code windows as np, pd and
    sp, and pymetrix.toolkit has the building blocks PyMetrix's own estimators use.
    - toolkit.design(equation, data) turns a formula and a sample into arrays (y, X, names, rows used; lags, fixed
      effects and missing values handled)
    - toolkit.least_squares, toolkit.covariance (classic, white, hac, Cluster), toolkit.sandwich, toolkit.hessian and
      toolkit.gradient do the inference; give covariance and sandwich time=d.index for HAC lags in calendar periods,
      as PyMetrix's estimators count them (without it, lags are rows, which a gap in the sample makes wrong)
    - toolkit.result builds the fitted equation, with statistics and provenance

    An estimator is a frozen dataclass of settings with
    an estimate(eq, data, ...) method; a solver has solve_period(system). Register either
    with toolkit.register("methods", ...) or ("solvers", ...) and it appears in the
    dialogs and works in scripts, projects, group loops and side-by-side tables like a
    built-in one. The repository's examples folder has a ridge-regression estimator and
    a damped Newton solver; pymetrix.testing.check_entry checks yours.
    """, (), ("least-squares", "model-solution"))
add_topic("translation-framework", "Writing a translator for another language", """
    pymetrix.translation is the machinery behind the EViews plugin's program translator that is not about EViews,
    for a plugin that translates programs written for other software (R, Stata). It is a stable module (extension
    API 1.11). A front end reads its language; pymetrix.translation makes the three things a translation is, from
    one representation, so they cannot drift apart: the readable script, each line of the program a comment above
    the Python it became; the report, a row per line with text, with its status (translated, translated with a
    note, left out, error) and the reason; and steps mode, the same work run as recorded steps in a session.

    A front end does three things. It reads the program into a Source: its lines, its statements (each a Statement
    with its text, first and last line) and its comments. It gives each statement an Outcome: a status, a reason and
    the ops it becomes, from the intermediate representation:

    - Step (a recorded call of pymetrix's API, made with make_call: its function ID, the variable it is made on, the
      one it makes, and its arguments)
    - Cmd (a recorded command)
    - Code (Python that is not a step: a scalar, a string)
    - For, While, If, Def, Invoke and Jump for control flow

    Text is an expression with the program's variables in it: an f-string in the script, their values
    in steps mode. A statement that does not translate raises left(reason) or error(reason); left_reason(why,
    equivalent) writes a reason with pymetrix's equivalent. Then render writes the script's body, report_rows the
    report's rows, and a subclass of Translation, which names the language (the report's column), the steps' source
    (recorded_by) and the key the project keeps the script under (attachments), runs the steps.

    The repository's examples folder has a translator for a toy language of two statements,
    examples/translation_toy.py: years 2001 2005 makes an annual dataset, let y = 2 * t + 1 a series, and -- starts
    a comment; print is left out as display only, anything else is an error. Its translate_toy is the whole front
    end, about forty lines:

        t = translate_toy("years 2001 2005\\nlet t = obsnum()\\nlet y = 2 * t + 1\\nprint y\\n")
        print(t.script)         # data = Dataset.empty("Y", "2001", "2005") ... under each line as a comment
        t.report.summary()      # 3 translated, 1 left out, each with its reason
        t.run(session)          # the same work as three recorded steps

    In the app, translation_panel(PanelSpec(...)) makes the panel the EViews plugin (pymetrix-eviews) registers as
    View → EViews translation: a row per line in the status's colour, filters, the program beside the script, Copy, Copy script
    and Run as steps. PanelSpec says the language, where the session's translations are and which dialog makes them.

    For tests, pymetrix.translation.testing has assert_rows_cover (every line with text has exactly one row, every
    row left out or in error a reason), status_counts (fix them per fixture program, so any change in the
    translation shows) and assert_steps_equal_script (the script run as Python and the steps run in a session give
    equal objects). docs/design/plugins.md lists the module's names; docs/design/r-translator.md is the plan for R.
    """, (), ("custom-estimators",))
add_topic("local-projections", "Local projections", """
    Local projections estimate impulse responses directly: for each horizon h, regress the
    response at t+h on the shock at t and on lags of the variables; the coefficient on the
    shock is the response at horizon h. They need no model of the whole system, so they
    are robust to its misspecification, at the cost of less precision than a VAR. With the
    same lags and recursive ordering they reproduce a VAR's responses at impact, and the
    two estimate the same responses in large samples. Errors overlap across horizons, so
    standard errors use Newey-West with h+1 lags, or heteroskedasticity-robust errors
    after adding one more lag of every variable (lag augmentation). A state indicator
    gives state-dependent responses, e.g. in recessions and expansions.
    """, ("Jordà, Ò. (2005). Estimation and inference of impulse responses by local projections. American Economic Review 95(1), 161-182. doi:10.1257/0002828053828518",
          "Montiel Olea, J. L. and Plagborg-Møller, M. (2021). Local projection inference is simpler and more robust than you think. Econometrica 89(4), 1789-1823. doi:10.3982/ecta18756",
          "Plagborg-Møller, M. and Wolf, C. K. (2021). Local projections and VARs estimate the same impulse responses. Econometrica 89(2), 955-980. doi:10.3982/ecta17813",
          "Ramey, V. A. and Zubairy, S. (2018). Government spending multipliers in good times and in bad: evidence from US historical data. Journal of Political Economy 126(2), 850-901. doi:10.1086/696277"),
          ("var",))
add_topic("model-solution", "Solving models", """
    A model is a system of estimated equations and identities solved period by period
    for its endogenous variables. Newton's method solves all equations jointly using
    their derivatives; Gauss-Seidel updates each equation's own variable in turn and is
    cheaper per iteration but may need damping to converge. Models with expected future
    values need the forward-looking methods.

    By default a period has converged when every equation's residual is below the
    tolerance, a test in the equations' own units; the step test (Convergence: step)
    stops instead when no variable moves by more than the tolerance relative to its size,
    whatever the units. Newton's line search halves a step that would not reduce the
    residuals, for starting values far from the solution, and Refresh: period keeps one
    Jacobian a period while convergence is fast. Fallback retries a period the solver
    cannot solve with damped Gauss-Seidel, then Newton with a line search; Ordering:
    blocks solves the recursive equations once each, in order, and iterates only on the
    simultaneous blocks, much less work for a mostly recursive model.

    A stochastic simulation solves the model many times, each time with errors drawn for
    the estimated equations (normal, with their standard errors and correlations, or the
    residuals resampled), and perhaps their coefficients too. The spread of the draws
    shows how uncertain the paths are: quantiles give fan charts. For a nonlinear model
    the draws' mean can differ from the deterministic solution. A sample of residuals can
    be given instead (Error draws: The data's residuals): historical errors by equation, resampled a whole
    period at a time, as the Federal Reserve's stochastic simulations of FRB/US draw them.

    Add factors (Model > Solution > Add factors) are each equation's residual at the data over a
    span: solved with them, the model reproduces the data, so a scenario reads as a
    deviation from that baseline. Optimal control (Model > Policy > Optimal control) moves
    exogenous instruments, period by period, to minimise a discounted quadratic loss with
    the model solved as the constraint. Models in the FRB/US XML format, and EViews
    state-space objects, are read under Model > Import.

    A fixed or held variable can apply in some periods only (Scenario partial; in Model >
    Solution > Solve model, Hold only where given under Advanced, for holds): where its
    path has a value the variable is exogenous, elsewhere its equation determines it. Before solving, Model > Check model (or
    missing_inputs in code) lists each period, equation and input the solve would lack.
    A solution's Convergence view shows, period by period, the iterations and the largest
    residual left with its equation; a period that fails to converge stops the solve, and
    the error (its convergence table in code) names that period.

    In code, model.plan(data, span, scenario=..., solver=...) says what a solve would do
    without solving and without changing anything: period by period, the equation each
    hold or fix replaces, the free instrument, and the period the original equation
    resumes; and the problems it can find first (missing inputs by variable and period,
    holds no instrument can meet, leads the solver cannot take, Blanchard-Kahn for a
    first-order solution). Every convergence table has the same columns, whatever the
    solver: iterations, residual, the worst equation, converged, status (converged;
    solved, for a first-order solution, found without iterating; failed; or unknown:
    a diagnostic that is missing is never read as success), solver
    and fallback (a Fallback needed a solver after its first), then requested (the solver
    asked for first) and reason (the code it was left or failed with: empty when the
    solver asked for solved the period). A model's errors carry a
    stable reason code (error.code, such as missing_input, infeasible_hold or
    determinacy_indeterminate) and its facts (error.details: the variable, the period,
    the stable roots and predetermined variables), so a program need not read the
    message.
    """, ("Hall, S. G. and Henry, S. G. B. (1988). Macroeconomic Modelling. North-Holland.",
          "Fair, R. C. (1980). Estimating the expected predictive accuracy of econometric models. International Economic Review 21(2), 355-378. doi:10.2307/2526186"),
          ("howto-solve-a-large-backward-looking-model",))
add_topic("matrices", "Matrices with names", """
    A Matrix keeps names for its rows and columns, so matrix algebra checks that they meet: A @ B needs A's columns
    to be B's rows, in the same order, and a mistake in ordering is an error rather than a wrong number. The usual
    functions are methods (A.T, A.inv(), A.pinv(), A.chol(), A.power(2), A.svd(), A.eig(), A.kron(B)) or Matrix's
    (Matrix.cov(fit), Matrix.var_lag(var, 1), Matrix.lyapunov(F, Q), Matrix.hcat(A, B)).

    In the app, Model > Matrix makes a named matrix as a step:

    - from an expression in that syntax, using the session's objects by name ((X.T @ X).inv() @ X.T @ y)
    - from a fit's coefficients or covariance matrix, a VAR's lag matrix or error covariance, a dataset's series over
      a span, or a formula's regressors and dependent variable
    - or from numbers typed or pasted from Excel into a grid, with names for the rows and columns

    A matrix window's
    Matrix menu transposes, inverts, factors (Cholesky, lower or upper) and decomposes it (SVD, eigenvalues, QR, LU,
    Schur), raises it to a power and solves the Lyapunov equation X = A X A' + Q, each as a new named matrix; it
    also copies the matrix as LaTeX (a bmatrix, or a table with the names), CSV or tab-separated text, and exports
    it to Excel. A fitted result's right-click menu in the workspace offers it As matrix.

    Each step records one line, name = expression, which the script runs to give the same matrix; it is recomputed
    when the objects it uses change. The expression is checked before it runs: names, attribute access, calls,
    operators, indexing and literals only, using NumPy's numerical functions and the numerical attributes and methods
    of matrices, their factors and NumPy arrays; imports, lambda, attributes starting with an underscore and
    anything that reads or writes files are refused. The dialog checks it as you type, showing the problem (and keeping OK
    disabled) or, when it is cheap to compute, the result's shape and names. The user guide's section on matrices
    covers the methods in full.
    """, ("pymetrix user guide: Matrices with names. https://github.com/GeoffHeenan/pymetrix/blob/main/docs/guide.md#matrices-with-names",
          "Lütkepohl, H. (1996). Handbook of Matrices. Wiley.",
          "Magnus, J. R. and Neudecker, H. (2019). Matrix Differential Calculus with Applications in Statistics and Econometrics, 3rd ed. Wiley."),
          ("state-space",))
add_topic("forward-looking-models", "Forward-looking models", """
    When equations contain expected future values (x[+1]), today's outcome depends on
    tomorrow's, so periods cannot be solved one at a time. Two approaches:

    Perfect foresight (deterministic simulation) assumes agents know the whole future path
    of the exogenous variables. All periods are stacked into one system and solved jointly
    by Newton's method with a sparse Jacobian; values beyond the end of the span come from
    a terminal condition (the last value, the data, or the steady state). It keeps every
    non-linearity, so it suits large, anticipated policy changes.

    Linear rational expectations: linearise the model around its steady state, giving
    A0 E[x(t+1)] + A1 x(t) + A2 x(t-1) + B e(t) = 0, and find the unique stable solution
    x(t) = P x(t-1) + Q e(t) by the QZ (generalised Schur) decomposition. Blanchard and
    Kahn's condition: there must be exactly as many stable roots as predetermined
    variables. Too few, and no stable solution exists; too many, and the solution is not
    unique (indeterminacy, e.g. a Taylor rule responding less than one for one to
    inflation). The solution gives impulse responses (Model > Analysis > Impulse responses:
    one shock, its size and the horizon; in code, irf.paths["y <- e"] is the response of y
    to the shock e by horizon), stochastic simulations, and a state-space form
    for the Kalman filter, to estimate unobserved variables such as the output gap from
    observed data.

    Models written for Dynare can be read from their .mod files: variables, parameters,
    the model block (timing x(+1), model-local variables), steady-state guesses and shock
    standard deviations. Each equation is paired with a variable to solve for, and the
    model solves as any other. Model > Export model writes a model in pymetrix's, Dynare's,
    IRIS's or EViews's syntax, with notes on what does not carry across.

    Once a model is estimated, Model > Analysis > Shock decomposition splits the
    smoothed history of each variable into the contributions of the shocks and of the
    starting point; Data contributions splits it by observed series instead.
    """, ("Blanchard, O. J. and Kahn, C. M. (1980). The solution of linear difference models under rational expectations. Econometrica 48(5), 1305-1311. doi:10.2307/1912186",
          "Klein, P. (2000). Using the generalized Schur form to solve a multivariate linear rational expectations model. Journal of Economic Dynamics and Control 24(10), 1405-1423. doi:10.1016/s0165-1889(99)00045-7",
          "Uhlig, H. (1999). A toolkit for analysing nonlinear dynamic stochastic models easily. In Marimon, R. and Scott, A. (eds.), Computational Methods for the Study of Dynamic Economies, 30-61. Oxford University Press. doi:10.1093/0199248273.003.0003",
          "Juillard, M. (1996). Dynare: a program for the resolution and simulation of dynamic models with forward variables through the use of a relaxation algorithm. CEPREMAP.",
          "Galí, J. (2015). Monetary Policy, Inflation, and the Business Cycle, 2nd ed."),
          ("model-solution", "state-space"))
add_topic("qpm", "The quarterly projection model (QPM)", """
    The quarterly projection model of Berg, Karam and Laxton (2006), as the IMF uses it
    in forecasting and policy analysis systems (FPAS): templates.qpm(), or Model > Template
    model with Template: qpm. Four behavioural equations, in gaps from equilibrium:

    - IS curve: the output gap on its lead and lag, the lagged real interest-rate gap, the
      lagged real exchange-rate gap and the foreign output gap.
    - Phillips curve: quarterly inflation (annualised) on year-on-year inflation four
      quarters ahead (weight alpha_pild) and a quarter ago (1 - alpha_pild), the lagged
      output gap, and the change in the real exchange rate (imported inflation).
    - Uncovered interest parity in real terms, with an expected exchange rate that is
      partly model-consistent (delta_z) and partly last quarter's, and BKL's equilibrium
      risk premium, which keeps the real exchange rate on its equilibrium path when rates
      are at theirs. Its shock is a risk-premium shock.
    - The policy rule: the rate moves gradually (gamma_rslag) towards the neutral rate
      (equilibrium real rate plus year-on-year inflation) plus responses to expected
      inflation four quarters ahead less the target (gamma_pi) and to the output gap.

    The trends (potential output and its growth, the equilibrium real interest rate, the
    equilibrium real exchange rate and its trend, the inflation target) follow simple
    processes with shocks of their own; this is the block a multivariate filter can supply.
    The foreign output gap, inflation and interest rate are autoregressive. Real GDP, the
    CPI and the nominal exchange rate are levels (100 times their logs) on a balanced
    growth path, so the model is filtered from the levels as published: the Kalman filter
    gives the gaps and trends behind them, forecasts carry the levels on, and scenarios
    (a policy shock, a depreciation) are solved from the filtered state.

    The defaults are BKL's calibration for Canada (their how-to guide, Table 1); the trends'
    persistence and the shock sizes are pymetrix's, since BKL publish none. qpm(open=False)
    is the closed economy (no exchange rate, no foreign block). The open model with its
    exchange-rate and foreign weights set exactly to zero has no unique solution: nothing
    then pins the real exchange rate's level.

    With the multivariate filter's labour block: qpm(unemployment=True), or unemployment=1
    in Parameters, adds Okun's law (the unemployment gap on its lag and the output gap) and
    a NAIRU that drifts back to u_ss with a trend of its own, as in Blagrave et al.'s
    annual filter, a quarter at a time, and observes the unemployment rate (obs_u). The
    filtered output gap must then explain unemployment as well as GDP and inflation, and
    the NAIRU comes out with it. The labour block's values are pymetrix's quarterly
    translation of the annual ones (a long-run Okun coefficient of 0.4). Both models ship
    in IRIS's syntax: read_iris(templates.model_file("qpm"), growth=True), and
    model_file("qpm_unemployment").

    Differences from the papers, to keep the model balanced when the equilibrium real
    exchange rate trends: the Phillips curve takes the change in the real exchange rate
    less its trend (dz_bar/4 a quarter), and the backward-looking part of expectations in
    UIP extrapolates that trend over the two quarters (z[-1] + dz_bar/2). With no trend
    (dz_ss = 0, the default) both are BKL's equations exactly. Oil prices and core
    inflation, which BKL's Canadian model adds, are left out.
    """, ("Berg, A., Karam, P. and Laxton, D. (2006). A practical model-based approach to monetary policy analysis—overview. IMF Working Paper 06/80. International Monetary Fund.",
          "Berg, A., Karam, P. and Laxton, D. (2006). Practical model-based monetary policy analysis—a how-to guide. IMF Working Paper 06/81. International Monetary Fund."),
          ("forward-looking-models", "state-space"))
add_topic("policy-rules", "Monetary policy rule benchmarks", """
    The policy rate that simple rules prescribe, period by period, beside the actual rate,
    as the Federal Reserve's Monetary Policy Report and other central banks publish them:
    policy_rules(data, rate=..., inflation=..., gap=...), or Model > Policy > Policy rule
    benchmarks. With R the policy rate, r* the neutral real rate, pi four-quarter inflation,
    pi* the objective and gap the output gap, all in percent:

    - Taylor (1993): R = r* + pi + 0.5 (pi - pi*) + 0.5 gap.
    - Balanced approach: R = r* + pi + 0.5 (pi - pi*) + 1.0 gap, twice the response to slack.
    - Adjusted Taylor (1993): R = max(Taylor - Z, ELB), with an effective lower bound of
      0.125 (12.5 basis points). Z is the accommodation the lower bound denied, still to be
      made up (Reifschneider and Williams 2000): from the first period the Taylor rule is
      below the bound, Z[t+1] = max(0, Z[t] + R[t] - Taylor[t]), R the actual rate, until Z
      is back to zero. It grows while the rule is below the rate and falls while the rule is
      above it, so the rate is held at the bound for longer after a recession.
    - Inertial: R = 0.85 R[-1] + 0.15 (balanced approach); smoothing= sets 0.85.
    - First difference (Orphanides 2003): R = R[-1] + 0.5 (pi - pi*) + 0.5 (gap - gap a year
      earlier); with the unemployment rate, R[-1] + 0.5 (pi - pi*) - (u - u a year earlier).
    - Your own: custom={"name": {"inflation": a, "gap": b, "smoothing": rho}} gives
      R = rho R[-1] + (1 - rho)(r* + pi + a (pi - pi*) + b gap); "difference": True gives
      R[-1] + a (pi - pi*) + b times the change in the gap over the year.

    R[-1] is the actual rate a period earlier: each period's prescription takes the
    conditions of the time as given, as the Report's figures do, and is not the path the
    economy would have taken had policy followed the rule.

    Sources. The Taylor, adjusted Taylor, balanced-approach and first-difference rules are
    those of the Monetary Policy Report of July 2026 (Box 4, Table A), which writes slack as
    the unemployment gap, u* - u, with coefficients 1 (Taylor) and 2 (balanced approach):
    the output-gap rules above with Okun's law, gap = 2 (u* - u). unemployment= and
    long_run_unemployment= use that form (okun= changes the 2). The inertial rule is that of
    the Board's page "Policy rules and how policymakers use them" (Principles and Practice,
    March 2018), whose smoothing is on the balanced-approach prescription. The Report says Z
    is the cumulative sum of past deviations of the rate from the Taylor prescription when
    that rule is below the bound; the recursion above is how pymetrix reads it, and it
    reproduces the prescriptions the Report (Figure A) and the Board's page (Figure 1)
    publish to their rounding. Where the actual rate is missing (beyond the data), the
    adjusted prescription stands in for it.

    Inputs. rate and inflation are series of the dataset; inflation is four-quarter
    inflation (the Fed uses core PCE: derive it from the price index first). The target,
    the neutral rate and the longer-run unemployment rate are numbers or series: the Report
    uses survey estimates; a Laubach-Williams estimate, or a QPM's rr_bar and pi_tar, will do.
    The first-difference rule compares with a year earlier: 4 quarters or 12 months, from
    the data's frequency (per_year= otherwise).

    The result has prescriptions (a column per rule), range (the lowest, median and highest
    prescription each period), deviations (the actual rate less each rule: positive where
    policy is tighter) and inputs; plot() draws the actual rate with each rule and the shaded
    range (kind="lines" or "range" for one of them), and to_frame() gives them all by period.
    The provenance records each rule's formula and the sources of r* and pi*.

    Real time. vintages= (tables from read_vintages, one per input series, matched by name)
    give each period's prescription from the data as they stood then: by default each
    figure as first published (the vintage in which the period first appears, with the
    earlier periods as that vintage had them, so the change in the gap is within one
    vintage); vintage_lag=30 takes the vintage in force 30 days after the period ended.
    The vintages used are recorded in provenance.resolved. Orphanides (2001) shows how
    different the prescriptions are on the data policymakers had.

    From a QPM. The quarterly projection model's Kalman filter gives the gaps and trends the
    rules need: filtered = templates.qpm().system().filter(data), then
    policy_rules(filtered, rate="rs", inflation="pi4", gap="y_gap", inflation_target="pi_tar",
    neutral_rate="rr_bar"). The QPM's own rule reacts to expected inflation four quarters
    ahead and is smoothed (gamma_rslag); a custom rule with its coefficients compares it on
    current inflation.
    """, ("Taylor, J. B. (1993). Discretion versus policy rules in practice. Carnegie-Rochester Conference Series on Public Policy 39, 195-214.",
          "Taylor, J. B. (1999). A historical analysis of monetary policy rules. In Taylor, J. B. (ed.), Monetary Policy Rules, 319-341. University of Chicago Press.",
          "Reifschneider, D. and Williams, J. C. (2000). Three lessons for monetary policy in a low-inflation era. Journal of Money, Credit and Banking 32(4), 936-966.",
          "Orphanides, A. (2001). Monetary policy rules based on real-time data. American Economic Review 91(4), 964-985.",
          "Orphanides, A. (2003). Historical monetary policy analysis and the Taylor rule. Journal of Monetary Economics 50(5), 983-1022.",
          "Board of Governors of the Federal Reserve System (2026). Monetary Policy Report, July 2026, Box 4, \"Monetary policy rules in the current environment\".",
          "Board of Governors of the Federal Reserve System (2018). Policy rules and how policymakers use them. Monetary Policy: Principles and Practice."),
          ("qpm", "real-time-data", "forward-looking-models"))
add_topic("multivariate-filter", "Potential output with a multivariate filter", """
    A multivariate filter (MVF) estimates potential output and the output gap with a small
    model in which the gap must also explain inflation and unemployment, so the data on
    prices and the labour market pull the gap towards values consistent with them. pymetrix
    has the annual MVF of Blagrave, Garcia-Saltos, Laxton and Zhang (2015) as a template,
    templates.mvf(), or Model > Template model with Template: mvf, and the quarterly one of
    Benes et al. (2010), described below. In the annual one, data on real GDP
    (100 times its log), CPI inflation and the unemployment rate are observed; in percent:

    - Potential output grows at a rate that returns to its steady state g_ss at the speed
      theta, with shocks to its level and to its growth (equations 2-3).
    - The output gap, GDP less potential, is autoregressive (phi): demand shocks (1, 4).
    - A Phillips curve: inflation on next year's (weight lambda_) and last year's, and the
      gap (beta) (5).
    - Okun's law: the unemployment gap, the NAIRU less unemployment, on its lag (tau2) and the
      output gap (tau1), with a NAIRU that drifts back to u_ss and has a trend of its own
      (6-9).

    The defaults are the paper's: its priors (Table B1: beta 0.25, lambda 0.25, phi 0.6, theta
    0.1, tau1 and tau2 between 0.1 and 0.3) and its calibration (Table B2: tau3 and tau4 0.1,
    and the shock sizes, for advanced economies the middle of its ranges; emerging=1 in
    Parameters for its emerging-market values). Set g_ss and u_ss for the country, for
    instance to the averages of GDP growth and of unemployment. Estimating the template
    (Model > Estimation > Estimate model, or template.estimate(data)) frees what the paper
    estimates: theta, phi, lambda_, beta, tau1, tau2 and the size of the Phillips curve's
    shock. With the priors, the estimate is the posterior mode, which is the regularised
    maximum likelihood the paper uses; the other shock sizes stay calibrated, as the
    paper's are.

    The smoothed gap, potential output and growth and the NAIRU come from the Kalman
    smoother (Model > Analysis > Kalman filter, on the estimated model or a state-space
    form, or fit.filter() and system.filter(data)); Standard errors (se=True) adds the
    standard error of each, <variable>_se, from the smoother's variances at the parameter
    values (filter uncertainty, not parameter uncertainty). For bands with parameter
    uncertainty too, sample the posterior (fit.mcmc(...)) and call posterior.smoothed():
    at posterior draws the model is solved and smoothed again, and each variable's
    distributions at the draws are pooled; it gives the median and the 30, 60 and 90 per
    cent bands, y_gap_lo90 and y_gap_hi90 and so on, for fan charts. The unit roots (potential
    output, its growth with theta at 0, inflation) start diffuse in the year before the data,
    and the stationary parts (the gap, the unemployment gap, the NAIRU) from their
    distribution, so the first year is used in full.

    The Hodrick-Prescott filter is a special case: with inflation=0, unemployment=0, theta=0,
    phi=0 and no level shock to potential, the model is the HP filter's state-space form,
    with lambda the ratio of the gap's shock variance to the growth shock's; the smoothed
    potential output is then HP's trend, to rounding.

    Where pymetrix departs from the paper: GDP is observed as its level (100*log), not its
    growth rate, which is the same information plus the first year's level; the priors'
    dispersions are pymetrix's, since the paper gives only their centres; lambda_ is kept
    below 1/2, where the Phillips curve has a unique solution.

    Consensus forecasts (the paper's equations 10 and 11): with consensus="growth",
    "inflation" or "both" (consensus=1 in the dialog's Parameters), forecasts of growth and
    inflation are observations of what the model expects: obs_growth_c0 to obs_growth_c5,
    the growth forecast made in each year for that year and the five after it, and
    obs_pi_c0 and obs_pi_c1 for inflation, each with an error whose size is estimated.
    They pull the estimates at the end of the sample towards the forecasters' view without
    overriding the model. Consensus forecasts are proprietary: the series are your own;
    pymetrix neither ships nor downloads them. Leave a year blank where there is no
    forecast; often only the last year has one.

    The quarterly model of Benes et al. (2010): templates.mvf(variant="quarterly"), or
    Template: mvf_quarterly in the dialog. Quarterly data on real GDP (obs_l_gdp, 100 times
    its log), core inflation year on year (obs_pi4), unemployment (obs_u) and capacity
    utilisation (obs_c) are observed. Core inflation moves with the gap's level (beta) and
    its change (omega, a speed limit); Okun's law links the unemployment gap to the output
    gap, and a similar equation the capacity utilisation gap; the NAIRU has hysteresis (a
    positive gap lowers it, omega_u) and drifts back to u_ss; a rise in the NAIRU lowers
    potential output by the labour share theta at once and one for one after 20 quarters;
    and the gap closes when inflation is above long-term expectations. Their steady-state
    prior is in too: potential growth is observed as g_ss in every quarter with an error of
    ss_prior_sd, which they set to the standard deviation of GDP growth divided by 3. The
    long-term expectations are unobserved unless expectations=True, which observes
    obs_pi4_lte, a series you supply (the paper's are Consensus Economics'). The defaults
    are the paper's priors for the United States; estimating the template frees every
    parameter and shock size, as the paper does. capacity=False leaves capacity
    utilisation out.

    The same models, written in IRIS's syntax, ship with pymetrix:
    read_iris(templates.model_file("mvf_annual"), growth=True), and "mvf_quarterly".

    Into a QPM. The filter's potential growth can be judgement in the quarterly projection
    model's Kalman filter: Model > Analysis > Kalman filter on the QPM's state-space form,
    with Tunes g_bar[2024Q4]=3.25 (one a year, in its fourth quarter, so the annual estimate
    is not counted four times) and Tune standard deviations g_bar[2024Q4]=0.38 (the
    filter's standard error, so the quarterly data can disagree; without one a tune is
    exact); in code system.filter(data, tunes=..., tune_sd=...). Model > Analysis > Data
    contributions takes the same tunes, with a state-space form or a template and the
    data as well as an estimated model, and splits the gap into what each series and the
    tunes contributed. The how-to "Take a multivariate filter's potential output into a
    QPM forecast round" goes through it.

    A lab: Help > Exercises..., "Potential output: HP, the multivariate filter and real-time
    revisions" (the pymetrix-macro plugin's exercise pack), takes HP's end-point problem, the
    filter reduced to HP, the variance ratio, real-time revisions and a cyclically adjusted
    balance in turn, on a fictional country's simulated data.
    """, ("Blagrave, P., Garcia-Saltos, R., Laxton, D. and Zhang, F. (2015). A simple multivariate filter for estimating potential output. IMF Working Paper 15/79. International Monetary Fund.",
          "Benes, J., Clinton, K., Garcia-Saltos, R., Johnson, M., Laxton, D., Manchev, P. and Matheson, T. (2010). Estimating potential output with a multivariate filter. IMF Working Paper 10/285. International Monetary Fund.",
          "Hodrick, R. J. and Prescott, E. C. (1997). Postwar U.S. business cycles: an empirical investigation. Journal of Money, Credit and Banking 29(1), 1-16.",
          "Durbin, J. and Koopman, S. J. (2002). A simple and efficient simulation smoother for state space time series analysis. Biometrika 89(3), 603-616."),
          ("qpm", "state-space", "trend-cycle-filters"))
add_topic("real-time-gaps", "Real-time output gaps and their revisions", """
    The output gap policy uses is the one at the end of the sample, and that is where
    two-sided filters are least reliable: as data arrive the estimate is revised.
    real_time(method, data, ends) measures how much, for any trend-cycle method
    (Data → Statistics → Real-time output gaps… in the app). For each end period the
    method is run on the data as they were then, and its gap at that period is kept:
    the real-time estimate. The final estimate is the method on the full latest data;
    the revision is final less real time.

    Real time and quasi-real time. Without vintages, the latest data are cut at each
    end period (quasi-real time): only the method's own end-point problem shows. With
    vintages=, VintageTables from read_vintages or an imported archive, each vintaged
    series is as it was published on the day that end period's figures first came out
    (VintageTable.as_of), then cut at the end: real time, which adds the revisions of
    the data themselves. Series derived from the vintaged ones are recomputed from each
    vintage, and every derived series is recomputed from the cut data, so no later
    period enters a real-time estimate.

    Coverage. Only the vintaged series are dated. Every other input of the method
    (a model's inflation or consensus forecasts, say) is the latest data cut at the
    end, and a cut by period cannot leave out a later revision of an earlier period:
    a consensus forecast for the year updated a week after its GDP release moves an
    estimate labelled as of the GDP release. So each study reports its coverage, in
    the Estimates table's coverage column, the summary and the provenance (and a
    report's appendix): "obs_l_gdp vintaged; obs_pi, obs_growth_c1 from latest data".
    With any input from the latest data the study is partial real time, not real
    time. fixed= declares series known in advance and never revised (a target, a
    dummy); strict=True refuses a study unless every input with values has vintages
    or is declared fixed, and names those that are not.

        from pymetrix import HP, Dataset, Hamilton, real_time

        data = Dataset.example("sample_macro").derive(ly="100*log(y)")
        hp = real_time(HP(), data, ("2010Q1", "2024Q4"), variable="ly")
        hp.statistics()          # the revision statistics
        hp.plot()                # real-time against final estimates
        hp.compare(real_time(Hamilton(), data, ("2010Q1", "2024Q4"), variable="ly"))

    The methods. The filters (HP, Hamilton, Christiano-Fitzgerald, a trailing moving
    average) are run in full on each end's data; a two-sided Baxter-King filter or a
    centred average loses its last periods and so gives no real-time estimate. An
    UnobservedComponents specification is estimated once, on the full latest data, and
    its parameters held while the Kalman smoother runs at each end; a fitted state-space
    model keeps its own values. A model template, the multivariate filter
    (templates.mvf()) among them, runs at its own values; a model estimated from it
    keeps its estimates, and the gap is its y_gap (gap= names another). reestimate=True
    estimates the parameters again at each end instead (a template, or an unobserved-
    components specification). workers= runs the end periods in that many processes.

    The statistics are those Orphanides and van Norden (2002) report for each method,
    over the end periods with both estimates: the mean, standard deviation, root mean
    square, smallest and largest revision; the correlation of the real-time and final
    estimates; the noise-to-signal ratio, the standard deviation of the revisions over
    that of the final estimates (and, as a second form, their root mean square over
    it); and the share of periods in which the two have opposite signs. Standard
    deviations divide by n - 1. They found the end-of-sample problem, more than data
    revisions, to be the main source of unreliability, and multivariate methods using
    inflation no more reliable in their data; which method does better is an empirical
    question for each country and period.

    Other methods. A plugin's method joins the study through the real_time registry:
    register_real_time(cls, refilter, hold=None) from pymetrix.real_time_study, where
    refilter(method, data, run) gives the gap by period on other data and hold(method,
    data, run), if given, fixes the parameters on the full latest data first.
    """, ("Orphanides, A. and van Norden, S. (2002). The unreliability of output-gap estimates in real time. Review of Economics and Statistics 84(4), 569-583.",
          "Hamilton, J. D. (2018). Why you should never use the Hodrick-Prescott filter. Review of Economics and Statistics 100(5), 831-843. doi:10.1162/rest_a_00706",
          "Benes, J., Clinton, K., Garcia-Saltos, R., Johnson, M., Laxton, D., Manchev, P. and Matheson, T. (2010). Estimating potential output with a multivariate filter. IMF Working Paper 10/285. International Monetary Fund."),
          ("trend-cycle-filters", "multivariate-filter", "state-space"))
add_topic("dynare-files", "Dynare files: measurement errors, generalised priors and macros", """
    A Dynare file read with read_mod (Model > Import > Dynare file...) keeps Dynare's
    meaning in three places that are easy to miss.

    Measurement errors. In the shocks block, stderr or var on a varobs variable is the
    size of its measurement error, and corr y, c = 0.3 (or var y, c = covariance) on two
    varobs variables is the correlation of their errors. The Kalman filter's
    measurement-error covariance is then H = D C D, D the errors' standard deviations
    and C their correlations, as the shocks' covariance is built. In estimated_params,
    corr y, c, ... estimates that correlation, named corr_y_c (the two in varobs order),
    within (-1, 1). For a model of your own, MeasurementMap(..., error_corr={("y", "c"):
    0.3}); naming corr_y_c in estimate= estimates it.

    Generalised priors. A prior line's third and fourth numbers after the mean and
    standard deviation make Dynare's generalised distributions, and the mean and
    standard deviation are those of the generalised distribution: beta_pdf with 3 and 4
    is a beta on (3, 4) (GeneralisedBeta); gamma_pdf, inv_gamma_pdf and inv_gamma2_pdf
    with a third number are shifted to start there (ShiftedGamma, ShiftedInvGamma1,
    ShiftedInvGamma2); for normal_pdf the two are bounds. estimation(prior_trunc=p) keeps
    each parameter between its prior's p and 1 - p quantiles, as Dynare's estimation
    does; without the option no such bounds are set (Dynare's default is 1e-10, which
    matters only far in the tails). One difference: Dynare 6.0's shifted inv_gamma2_pdf
    takes its scale from the mean before the shift, so its mean is the mean given plus
    the shift; pymetrix keeps the mean given, as Dynare's manual describes the prior.

    Macros. Besides @#define, @#if, @#for and @#include, Dynare 6's operations on arrays
    work:

    - a | b (union: a, then what of b is not in it), a & b (intersection), a - b (difference), a * b and a ^ n
      (Cartesian product and power, arrays of tuples), with & binding tighter than |
    - the type tests isreal, isstring, isboolean, istuple and isarray
    - the casts (real), (string), (bool), (tuple) and (array)

    @{...} writes numbers
    to 15 significant digits and strings without quotes, as Dynare's preprocessor.
    @#line is accepted; problems are still reported at the model file's lines.
    """, ("Adjemian, S., Juillard, M., Karamé, F., Mutschler, W., Pfeifer, J., Ratto, M., Rion, N. and Villemot, S. (2024). Dynare: reference manual, version 6. Dynare Working Papers 80, CEPREMAP.",),
          ("model-solution", "state-space"))
add_topic("global-sensitivity", "Global sensitivity analysis: prior stability mapping", """
    Before estimating a forward-looking model, it is worth knowing where its priors put
    the parameters: in a region where the model has a unique stable solution, or partly
    where it has none or many. Ratto's (2008) prior stability mapping, Dynare's
    dynare_sensitivity, answers this by Monte Carlo filtering. Model > Analysis >
    Stability mapping draws the parameters from their priors, solves the model at each
    draw, and puts each draw in one class: determinate (a unique stable solution:
    Blanchard and Kahn's condition holds), indeterminate (more stable roots than
    predetermined variables), explosive (fewer), no steady state, or no solution (the
    roots count right but the stable roots do not pin down the predetermined variables).

    Then each parameter's values in the determinate draws are compared with its values
    in the others by the Smirnov test (the two-sample Kolmogorov-Smirnov test). Its
    statistic is the largest distance between the two cumulative distributions, drawn on
    the Graph tab. A parameter whose p-value is below 0.001 (Dynare's pvalue_ks) drives
    the model in or out of the determinate region: in a New Keynesian model, the
    inflation response of the Taylor rule, whose determinate draws all lie above one.
    A parameter whose two distributions coincide does not matter for stability on its
    own. The shares are Monte Carlo estimates: their standard error is
    sqrt(p (1 - p) / draws), shown with them. Draws are random from the session's
    generator and seed (Dynare's default is a quasi-random Sobol sequence), so the two
    agree within that error. Shock sizes and measurement errors are not drawn: they do
    not change whether the model solves.

    In code: stability_mapping(model, draws=2000, seed=1) from pymetrix.models, with a
    Dynare model (its estimated_params), a template or a model whose parameters carry
    priors, or priors={"phi_pi": Uniform(0, 3)}. The result's shares, smirnov and
    smirnov_by_class() hold the numbers; draws holds each draw and its class.
    """, ("Ratto, M. (2008). Analysing DSGE models with global sensitivity analysis. Computational Economics 31(2), 115-139.",
          "Saltelli, A., Ratto, M., Andres, T., Campolongo, F., Cariboni, J., Gatelli, D., Saisana, M. and Tarantola, S. (2008). Global Sensitivity Analysis: The Primer. Wiley.",
          "Smirnov, N. (1948). Table for estimating the goodness of fit of empirical distributions. Annals of Mathematical Statistics 19(2), 279-281.",
          "Adjemian, S., Juillard, M., Karamé, F., Mutschler, W., Pfeifer, J., Ratto, M., Rion, N. and Villemot, S. (2024). Dynare: reference manual, version 6. Dynare Working Papers 80, CEPREMAP."),
          ("model-solution", "dynare-files"))
add_topic("likelihood-gradient", "The gradient of a model's likelihood", """
    Estimating a linearised model means climbing its log likelihood (or log posterior) in
    the parameters, and the No-U-Turn sampler moves along its slope: both need the
    gradient. Differencing the likelihood costs two model solutions and Kalman filters per
    parameter and is accurate to about seven digits. pymetrix differentiates it exactly
    instead, for all parameters at once:

    - the steady state (by the implicit-function theorem on the static equations)
    - the linearised equations (second derivatives of the model's equations)
    - the solution x(t) = P x(t-1) + Q e(t) (a Sylvester-type equation from A0 P^2 + A1 P + A2 = 0, as in Iskrev's
      identification analysis)
    - the measurement equations
    - the shocks' covariance (sizes and correlations)
    - the measurement errors
    - the stationary initial variance (a Lyapunov equation)
    - and then each step of the Kalman filter

    The optimiser uses it through the transforms that keep parameters
    inside their bounds; the Hessian, and so the standard errors, come from differences of
    the exact gradient; NUTS takes it at every leapfrog step. The filter is differentiated
    backwards (its adjoint, as reverse-mode automatic differentiation would): one pass
    forwards, one back, whatever the number of parameters, so a gradient costs two to four
    likelihood evaluations (seven parameters of the New Keynesian template, 36 of Smets and
    Wouters 2007), not one per parameter. Where it does not apply
    (known-date regimes, the OccBin filter, DSGE-VARs, diffuse starts, growth models) central
    differences are used as before; Gradient in the dialogs chooses. With numba
    installed (pip install "pymetrix[fast]") the filter's loops run compiled, about twice
    as fast on small models. Which sampler? NUTS with a dense mass matrix (Metric, the
    default) undoes the correlations between parameters that DSGE posteriors have, and
    gave more effective draws a second than random-walk Metropolis-Hastings on the New
    Keynesian template and on Smets and Wouters; Metric mode keeps the curvature at the
    posterior mode (a short burn-in, good on nearly normal posteriors); with Workers its
    chains run at once in other processes. Where the gradient is by differences,
    Metropolis-Hastings is usually faster.
    """, ("Iskrev, N. (2010). Local identification in DSGE models. Journal of Monetary Economics 57(2), 189-202. doi:10.1016/j.jmoneco.2009.12.007",
          "Ratto, M. and Iskrev, N. (2011). Algorithms for identification analysis under the DYNARE environment: final version of the software. Joint Research Centre, European Commission.",
          "Harvey, A. C. (1989). Forecasting, Structural Time Series Models and the Kalman Filter. Cambridge University Press. doi:10.1017/cbo9781107049994",
          "Hoffman, M. D. and Gelman, A. (2014). The No-U-Turn sampler: adaptively setting path lengths in Hamiltonian Monte Carlo. Journal of Machine Learning Research 15, 1593-1623."),
          ("forward-looking-models", "particle-smoother"))
add_topic("particle-smoother", "The particle smoother", """
    The particle filter estimates a nonlinear model's state from the data up to each
    period; the smoother uses all of the data, as the Kalman smoother does for a linear
    model. pymetrix draws whole paths backwards (backward simulation): starting from a
    particle at the end of the sample, it picks the particle the period before in
    proportion to its filter weight times how well the later data fit when the model is
    run on from that particle with the path's shocks. A pruned second-order model moves
    deterministically once its shocks are known, so this is done in the shocks: each
    path is a start and a sequence of shocks, re-simulated, so it is a path the model
    can produce, with its smoothed shocks. Means and quantiles over the paths are the
    smoothed values (an estimate's smoothed variables when it was estimated with the
    particle filter). More paths reduce the noise; the cost grows with the square of the
    sample's length.
    """, ("Godsill, S. J., Doucet, A. and West, M. (2004). Monte Carlo smoothing for nonlinear time series. Journal of the American Statistical Association 99(465), 156-168. doi:10.1198/016214504000000151",
          "Lindsten, F. and Schön, T. B. (2013). Backward simulation methods for Monte Carlo statistical inference. Foundations and Trends in Machine Learning 6(1), 1-143. doi:10.1561/2200000045",
          "Herbst, E. and Schorfheide, F. (2015). Bayesian Estimation of DSGE Models. Princeton University Press. doi:10.1515/9781400873739"),
          ("forward-looking-models", "likelihood-gradient"))
add_topic("perturbation", "Second- and third-order solutions", """
    A first-order solution treats the future as if it were certain: risk does not change
    decisions, and responses to shocks are proportional to their size. Higher-order
    perturbation approximates the decision rules by a polynomial in last period's states,
    this period's shocks and the size of future uncertainty, from the model's exact
    derivatives at the steady state.

    Second order (Dynare's stoch_simul(order=2)) adds quadratic terms and a constant, the
    correction for risk: means differ from the steady state (precautionary saving, risk
    premia), and responses depend on the size and sign of a shock. Third order (order=3)
    adds cubic terms and corrections for risk to the responses themselves (ghxss, ghuss in
    Dynare's names): how strongly the economy reacts depends on how uncertain the future
    is. The shocks are taken to be normal, so the third-order constant is zero.

    Simulating the polynomial rule directly can explode, because its higher powers feed on
    themselves. Pruning keeps each order's terms acting on the lower-order parts of the
    state only (Kim, Kim, Schaumburg and Sims at second order; Andreasen,
    Fernández-Villaverde and Rubio-Ramírez at third), which keeps paths stable and gives a
    process with well-defined moments; pymetrix prunes by default, as Dynare does with
    its pruning option. The pruned third-order mean equals the pruned second-order mean.

    Impulse responses start from the stochastic steady state (where the model rests when
    shocks are expected but none occur) or from a given state. At third order they can be
    generalised responses: the mean difference, over draws of the other shocks, between
    paths with and without the impulse. Model > Solution > Second-order solution solves to
    order 2 or 3. Second-order solutions can be estimated with the particle filter; third-
    order ones cannot yet.
    """, ("Schmitt-Grohé, S. and Uribe, M. (2004). Solving dynamic general equilibrium models using a second-order approximation to the policy function. Journal of Economic Dynamics and Control 28(4), 755-775.",
          "Kim, J., Kim, S., Schaumburg, E. and Sims, C. A. (2008). Calculating and using second-order accurate solutions of discrete time dynamic equilibrium models. Journal of Economic Dynamics and Control 32(11), 3397-3414.",
          "Andreasen, M. M., Fernández-Villaverde, J. and Rubio-Ramírez, J. F. (2018). The pruned state-space system for non-linear DSGE models: theory and empirical applications. Review of Economic Studies 85(1), 1-49.",
          "Levintal, O. (2017). Fifth-order perturbation solution to DSGE models. Journal of Economic Dynamics and Control 80, 1-16.",
          "Koop, G., Pesaran, M. H. and Potter, S. M. (1996). Impulse response analysis in nonlinear multivariate models. Journal of Econometrics 74(1), 119-147."),
          ("forward-looking-models", "particle-smoother"))
add_topic("treatment-effects", "Treatment effects and policy evaluation", """
    What would the outcome have been without the policy? Difference-in-differences compares the change in treated
    units with the change in untreated ones, assuming they would have moved in parallel; an event study shows the
    effect period by period, and effects before adoption near zero support the assumption. Regression
    discontinuity compares those just above and just below a cutoff that decides treatment. Weighting on the
    propensity score balances treated and untreated on observed characteristics, assuming nothing unobserved
    drives both. Synthetic control builds one treated unit's counterfactual from a weighted mix of untreated units.
    """, ("Angrist, J. D. and Pischke, J.-S. (2009). Mostly Harmless Econometrics. Princeton University Press. doi:10.1515/9781400829828",
          "Cunningham, S. (2021). Causal Inference: The Mixtape. Yale University Press. doi:10.12987/9780300255881",
          "Abadie, A., Diamond, A. and Hainmueller, J. (2010). Synthetic control methods for comparative case studies: estimating the effect of California's tobacco control program. Journal of the American Statistical Association 105(490), 493-505. doi:10.1198/jasa.2009.ap08746",
          "Imbens, G. W. and Lemieux, T. (2008). Regression discontinuity designs: a guide to practice. Journal of Econometrics 142(2), 615-635. doi:10.1016/j.jeconom.2007.05.001"))

add_topic("diagnostic-tests", "Specification and diagnostic tests", """
    After estimating, test the assumptions behind the standard errors: serial correlation
    (Breusch-Godfrey, Ljung-Box), heteroskedasticity (Breusch-Pagan, White, ARCH),
    normality (Jarque-Bera), functional form (RESET) and stability (Chow, CUSUM).

    Breusch-Godfrey's auxiliary regression uses the equation's own regressors, so an
    equation without a constant has none there either, and its R-squared is uncentred
    (the score form, as Stata after regress, noconstant); statsmodels always adds one.
    Tick "Add a constant to the auxiliary regression" (auxiliary_constant=True) for
    statsmodels' number; with a constant in the equation the two agree. Its result gives
    the F form beside n R-squared (the lags' coefficients jointly zero in the auxiliary
    regression, as EViews and statsmodels report it), and "Presample residuals" set to
    drop (presample="drop") leaves out the first lags observations instead of setting
    their lagged residuals to zero, as Stata's estat bgodfrey, nomiss0.
    """, ("Greene, W. H. (2018). Econometric Analysis, 8th ed. Pearson.",))


def _terms_topic() -> None:
    """The help topic "Terms used in pymetrix": the glossary the app's words follow (``pymetrix.wording.GLOSSARY``)."""
    from .wording import glossary_markdown

    add_topic("terms", "Terms used in pymetrix", glossary_markdown())


_terms_topic()


def _coming_from_topics() -> None:
    """The help topics "Coming from EViews" and "Coming from MATLAB/IRIS and Dynare" (``pymetrix.coming_from``)."""
    from .coming_from import add_topics

    add_topics()


_coming_from_topics()


def _howto_topics() -> None:
    """The task pages ("How do I…", ``pymetrix.howto``): an index topic and a topic per page."""
    from .howto import add_topics

    add_topics()


_howto_topics()


def _start_here_topic() -> None:
    """"Start here": the Start window's tasks, each with its task page (``pymetrix.welcome``, no Qt), first in the
    help contents."""
    from .welcome import START_HERE, start_here_markdown

    add_topic(START_HERE, "Start here", start_here_markdown(), (), ("how-do-i",))


_start_here_topic()


def _exercises_topic() -> None:
    """The help topic on exercise packs (``pymetrix.exercises``)."""
    from .exercises import add_help_topic

    add_help_topic()


_exercises_topic()
