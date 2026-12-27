"""The API pages of the documentation site (https://docs.pymetrix.org/api/): one page per capability area and one per
first-party plugin, each name with its full docstring, signature and public methods, rendered by mkdocstrings.

scripts/build_docs_site.py calls ``write_pages`` while it assembles the site; this module only writes Markdown with
mkdocstrings' ``::: identifier`` blocks, which MkDocs (mkdocs.yml: plugins, mkdocstrings) fills in from the source by
griffe's static analysis. Nothing here is written by hand, so a new public name appears on its page by itself:

- **the areas** are the groups of the "Analytical tools" matrix (``GROUPS`` in scripts/make_capabilities.py), and a
  name goes to the area ``make_capabilities.group_of`` gives it, so the API pages and the matrix agree. The names are
  ``pymetrix.__all__``, the settings classes registered by pymetrix and its bundled plugins (the diagnostic tests
  ``test(...)`` runs), and the ``__all__`` of the public modules (``pymetrix._public.PUBLIC_MODULES``: the extension
  API's stable modules and the modules users are taught, docs/design/beta-plan.md, section 2). A
  name in no group goes to "Session, records and errors" (``CORE``) when ``pymetrix`` exports it, else to "Extension
  API" (``EXTENSION``). Each page has the classes a user sets up, the functions, the results calls return, then the
  rest (``SECTIONS``, by ``make_capabilities.classify``).
- **the plugins**: a page for each package in packages/, with the names in its ``__all__`` (read from its
  ``__init__.py``, so the plugin need not be installed to build the site), labelled as a plugin with its install line.
- **links**: each area page links to the help topics and How do I pages of its dialogs (``GROUPS[...].commands``: the
  topics their dialogs link to, and the How do I pages whose steps open them), the topics its classes name
  (``topics``) and its examples' topics.

Each object is given by the path where it is defined (``pymetrix.var.FittedVAR``, not ``pymetrix.FittedVAR``), so
griffe finds it in the source without importing anything and without following pymetrix's lazy exports
(``pymetrix.__getattr__``, ``pymetrix.extension.__getattr__``); its heading shows the name a user imports. A plugin's
names are given through the plugin's own package (``pymetrix_finance.copula``), whose imports griffe follows.
tests/test_api_pages.py fails when a public name has no docstring or is on no page.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import posixpath
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GITHUB = "https://github.com/GeoffHeenan/pymetrix"
API = "api"  # the pages' folder in the site
CORE = ("core", "Session, records and errors")
EXTENSION = ("extension", "Extension API")
# the page's sections, by what make_capabilities.classify says a name is
SECTIONS = (("counted-class", "Classes"), ("counted-function", "Functions"), ("result", "Results"),
            ("other", "Other names"))
# the extension API's stable modules that are about writing plugins, not analysis: their names, when no group takes
# them, go to the Extension API page (the others' to CORE)
EXTENSION_MODULES = ("pymetrix.extension", "pymetrix.commands", "pymetrix.translation", "pymetrix.disclosure")
# a plugin's names that are plumbing, listed last on its page
PLUMBING = ("PLUGIN", "register", "__version__")


@dataclass
class Entry:
    """One object on a page."""

    path: str  # the identifier mkdocstrings documents (and the heading's anchor)
    names: list[str]  # the public names it has, as a user imports them ("VAR", "pymetrix.extension.api")
    kind: str  # class, function, module or constant
    section: str = "other"  # one of SECTIONS' keys
    obj: object = None

    @property
    def heading(self) -> str:
        return self.names[0] + (f" (also {', '.join(self.names[1:])})" if len(self.names) > 1 else "")


@dataclass
class Page:
    key: str
    title: str
    entries: list[Entry] = field(default_factory=list)
    topics: list[str] = field(default_factory=list)  # help topic ids
    howtos: list[str] = field(default_factory=list)  # How do I page stems
    plugin: dict | None = None  # for a plugin's page: package, module, description, install

    @property
    def site_path(self) -> str:
        return f"{API}/{self.key}.md"


def _capabilities():
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_capabilities

    return make_capabilities


def _kind(obj) -> str:
    if inspect.ismodule(obj):
        return "module"
    if inspect.isclass(obj):
        return "class"
    if inspect.isfunction(obj) or inspect.ismethod(obj) or inspect.isbuiltin(obj):
        return "function"
    return "constant"


def object_path(obj, module: str, name: str) -> tuple[str, str]:
    """(identifier, kind): where a public name's object is defined, for griffe; a constant (or an instance) by the
    module that exports it."""
    kind = _kind(obj)
    if kind == "module":
        return obj.__name__, kind
    if kind in ("class", "function"):
        mod, qual = getattr(obj, "__module__", None), getattr(obj, "__qualname__", None)
        if isinstance(mod, str) and isinstance(qual, str) and "<" not in qual:
            return f"{mod}.{qual}", kind
    lazy = getattr(sys.modules.get(module), "_PUBLIC", {})  # pymetrix.extension's names, loaded on first use
    if isinstance(lazy, dict) and isinstance(lazy.get(name), tuple):
        return ".".join(lazy[name]), "constant"
    return f"{module}.{name}", "constant"


def core_names() -> dict[str, tuple[object, str]]:
    """pymetrix's public names: key -> (object, the module a user imports it from). The keys are as
    make_capabilities writes them (``OLS``; ``NeuralNetwork (test)`` for a registered class whose name is taken);
    a stable module's own name is ``module.name`` (``pymetrix.extension.api``)."""
    mc = _capabilities()
    import pymetrix
    from pymetrix._public import PUBLIC_MODULES
    from pymetrix.plugins import registry

    out: dict[str, tuple[object, str]] = {n: (getattr(pymetrix, n), "pymetrix") for n in pymetrix.__all__}
    seen = {id(o) for o, _ in out.values()}
    core = ("pymetrix", *mc.BUNDLED)
    for group in mc.SETTINGS_GROUPS:
        for entry in registry(group).entries():
            if entry.plugin.name not in core or id(entry.obj) in seen:
                continue
            name = entry.obj.__name__
            key = name if name not in out else f"{name} ({group.removesuffix('s')})"
            out[key] = (entry.obj, entry.obj.__module__)
            seen.add(id(entry.obj))
    for module_name in PUBLIC_MODULES:
        if module_name == "pymetrix":
            continue
        module = importlib.import_module(module_name)
        for n in getattr(module, "__all__", ()):
            obj = getattr(module, n)
            key = f"{module_name}.{n}"
            if id(obj) in seen and _kind(obj) != "constant":
                continue
            out[key] = (obj, module_name)
            seen.add(id(obj))
    return out


def _section(status: str, kind: str) -> str:
    if status == "counted":
        return "counted-class" if kind == "class" else "counted-function"
    return "result" if status == "a result" else "other"


def core_pages() -> list[Page]:
    """One page per capability area, then CORE and EXTENSION: pymetrix's own names."""
    mc = _capabilities()
    names = core_names()
    status = mc.classify(names)
    pages = {key: Page(key, group.title) for key, group in mc.GROUPS.items()}
    pages[CORE[0]] = Page(*CORE)
    pages[EXTENSION[0]] = Page(*EXTENSION)
    by_path: dict[str, Entry] = {}
    for key, (obj, module) in names.items():
        path, kind = object_path(obj, module, key.rpartition(".")[2])
        public = key.split(" ")[0] if module == "pymetrix" or "." not in key else key
        if path in by_path:
            by_path[path].names.append(public)
            continue
        groups = mc.group_of(key.rpartition(".")[2] if module in EXTENSION_MODULES else key, obj)
        area = groups[0] if groups else (EXTENSION[0] if module in EXTENSION_MODULES else CORE[0])
        entry = Entry(path, [public], kind, _section(status[key], kind), obj)
        by_path[path] = entry
        pages[area].entries.append(entry)
    for page in pages.values():
        page.entries.sort(key=lambda e: e.names[0].lower())
    _links(pages, mc)
    return [p for p in pages.values() if p.entries]


def _links(pages: dict[str, Page], mc) -> None:
    """Each area's help topics and How do I pages: the topics of its dialogs and classes (``topics``) and of its
    examples; the How do I pages most of whose dialogs are the area's (a page that loads data and fits a VAR is the
    VARs' page, not the data's)."""
    import pymetrix.commands.builtin  # noqa: F401 - the built-in dialogs register themselves
    from pymetrix.commands import COMMANDS
    from pymetrix.howto import PREFIX, SETUP_DIALOGS, dialogs
    from pymetrix.howto import pages as howto_pages

    area_of = {cid: key for key, group in mc.GROUPS.items() for cid in group.commands}
    howto_areas: dict[str, list[str]] = {}
    for howto in howto_pages():
        counts: dict[str, int] = {}
        for cid in dialogs(howto):
            if cid in area_of and cid not in SETUP_DIALOGS:
                counts[area_of[cid]] = counts.get(area_of[cid], 0) + 1
        if counts:
            top = max(counts.values())
            for key in (k for k, n in counts.items() if n == top):
                howto_areas.setdefault(key, []).append(howto.id)

    for key, group in mc.GROUPS.items():
        page = pages[key]
        topics: list[str] = []
        howtos: list[str] = []

        def add(topic: str) -> None:
            if topic.startswith(PREFIX):
                stem = topic[len(PREFIX):]
                if stem not in howtos:  # noqa: B023 (called within this iteration)
                    howtos.append(stem)  # noqa: B023 (called within this iteration)
            elif topic not in topics:  # noqa: B023 (called within this iteration)
                topics.append(topic)  # noqa: B023 (called within this iteration)

        for example in group.examples:
            if example.link.startswith("topic:"):
                add(example.link.removeprefix("topic:"))
        for cid in group.commands:
            info = COMMANDS.get(cid)
            for topic in (getattr(info.cls, "topics", ()) or ()) if info else ():
                add(topic)
        for howto_id in howto_areas.get(key, ()):
            add(howto_id)
        for entry in page.entries:
            if entry.kind == "class":
                for topic in vars(entry.obj).get("topics", ()) or ():
                    if isinstance(topic, str):
                        add(topic)
        page.topics, page.howtos = topics, howtos


# ------------------------------------------------------------------ the plugins


def plugin_packages() -> list[dict]:
    """The first-party plugins (packages/*): package, module, description, install line and public names (their
    ``__all__``, read from the source)."""
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    published = {d.split(">")[0].split("[")[0].strip() for d in extras.get("all", ())}
    out = []
    for folder in sorted((ROOT / "packages").iterdir()):
        project = folder / "pyproject.toml"
        if not project.is_file():
            continue
        meta = tomllib.loads(project.read_text(encoding="utf-8"))["project"]
        package = meta["name"]
        module = package.replace("-", "_")
        init = folder / "src" / module / "__init__.py"
        if not init.is_file():
            continue
        if package in published:
            install = f'python -m pip install --pre {package}'
        else:
            install = f"python -m pip install -e packages/{package}"
        out.append({"package": package, "module": module, "description": meta.get("description", ""),
                    "install": install, "published": package in published, "names": static_all(init),
                    "same_name": same_name_imports(init),
                    "readme": f"{GITHUB}/blob/main/packages/{package}/README.md" if (folder / "README.md").is_file() else None})
    return out


def same_name_imports(init: Path) -> set[str]:
    """The names a package's ``__init__.py`` imports from its submodule of the same name (``from .occbin import
    occbin``), read from the source."""
    tree = ast.parse(init.read_text(encoding="utf-8"))
    return {a.asname or a.name for node in tree.body if isinstance(node, ast.ImportFrom) and node.level == 1
            and node.module for a in node.names if (a.asname or a.name) == node.module}


def static_all(init: Path) -> list[str]:
    """A module's ``__all__``, from its source."""
    tree = ast.parse(init.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
            return list(ast.literal_eval(node.value))
    return []


def plugin_pages() -> list[Page]:
    out = []
    for p in plugin_packages():
        page = Page(f"plugin-{p['package'].removeprefix('pymetrix-')}", p["package"], plugin=p)
        # the plugin's own names, then its plumbing (what pymetrix's plugin loader and pip read)
        same = p.get("same_name", set())
        for n in sorted(p["names"], key=lambda n: (n in PLUMBING, n.lower())):
            # a name imported from the submodule of the same name (``from .occbin import occbin``) is given by its full
            # path: as ``pymetrix_macro.occbin`` griffe documents the submodule, so its classes would appear twice
            path = f"{p['module']}.{n}.{n}" if n in same else f"{p['module']}.{n}"
            page.entries.append(Entry(path, [n], "name", "other" if n in PLUMBING else "counted-class"))
        out.append(page)
    return out


# ------------------------------------------------------------------ the Markdown

def _directive(entry: Entry) -> str:
    """The mkdocstrings block of ``entry``. Its heading names its maturity tier when it has one of its own ("VAR —
    stable"): the API pages are built by static analysis, so the line ``@maturity`` adds to a function's docstring
    when pymetrix is imported does not reach them."""
    from pymetrix._maturity import tier_of

    tier = tier_of(entry.obj) if entry.obj is not None and entry.kind in ("class", "function") else ""
    heading = f"{entry.heading} — {tier}" if tier else entry.heading
    lines = [f"::: {entry.path}", "    options:", f"      heading: {_yaml_str(heading)}",
             f"      toc_label: {_yaml_str(entry.heading)}"]
    if entry.kind == "module":
        lines.append("      members: false")
    return "\n".join(lines) + "\n"


def _yaml_str(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def page_markdown(page: Page, topic_ids: set[str] | None = None, howto_stems: set[str] | None = None,
                  plugin_areas: dict[str, list[str]] | None = None,
                  class_pages: list[tuple[str, str]] | None = None) -> str:
    """A page's Markdown. ``topic_ids`` and ``howto_stems``: the help topics and How do I pages the site publishes (the
    links to others are left out); ``plugin_areas``: area key -> the plugin pages with names in that area;
    ``class_pages``: the page's classes' own pages in "API by object" (name, site path; scripts/make_class_pages.py)."""
    by_object = ("**By object:** each class here has a page of its own, with what returns it and what accepts it: "
                 + ", ".join(f"[`{n}`]({relative(p, page.site_path)})" for n, p in class_pages) + "."
                 if class_pages else None)
    out = ["---", f"description: {_yaml_str(_description(page))}", "---", "", f"# {page.title}", ""]
    if page.plugin:
        p = page.plugin
        out += ['!!! info "A plugin: a separate package"', "",
                f"    `{p['package']}` is a first-party plugin, installed on its own"
                + ("" if p["published"] else " (not yet on PyPI: from a clone of the repository)") + ":", "",
                "    ```", f"    {p['install']}", "    ```", ""]
        if p["description"]:
            out += [p["description"].rstrip(".") + ".", ""]
        out += [f"The names `{p['module']}` exports (its `__all__`), with their full documentation. "
                f"Import them from the plugin: `from {p['module']} import ...`."
                + (f" The plugin's [README]({p['readme']}) says more." if p["readme"] else ""), ""]
        if by_object:
            out += [by_object, ""]
        out += ["## Public names", ""] + [_directive(e) for e in page.entries if e.section != "other"]
        plumbing = [e for e in page.entries if e.section == "other"]
        if plumbing:
            out += ["## Plugin plumbing", "",
                    "What pymetrix's plugin loader reads (`PLUGIN`, `register`) and the plugin's version.", ""]
            out += [_directive(e) for e in plumbing]
        return "\n".join(out)
    out += [_intro(page), ""]
    links = []
    topics = [t for t in page.topics if topic_ids is None or t in topic_ids]
    howtos = [h for h in page.howtos if howto_stems is None or h in howto_stems]
    if topics:
        links.append("**Help topics:** " + ", ".join(f"[{_topic_title(t)}](../help/{t}.md)" for t in topics) + ".")
    if howtos:
        links.append("**How do I:** " + ", ".join(f"[{_howto_title(h)}](../how-do-i/{h}.md)" for h in howtos) + ".")
    for plugin_key in (plugin_areas or {}).get(page.key, []):
        package = "pymetrix-" + plugin_key.removeprefix("plugin-")
        links.append(f"**From a plugin:** [{package}]({plugin_key}.md) has more for this area.")
    if by_object:
        links.append(by_object)
    if links:
        out += ["\n\n".join(links), ""]
    for section, heading in SECTIONS:
        entries = [e for e in page.entries if e.section == section]
        if not entries:
            continue
        out += [f"## {heading}", ""]
        out += [_directive(e) for e in entries]
    return "\n".join(out)


def _description(page: Page) -> str:
    if page.plugin:
        return f"The API of the {page.title} plugin: every public name, with its documentation."
    return f"The {page.title} API: every public class and function, with its documentation."


def _intro(page: Page) -> str:
    if page.key == CORE[0]:
        return ("pymetrix's public names that are not analytical tools: the session's settings (random numbers, "
                "threads, themes), data and metadata records, errors, the plugin registry and modules. Import them "
                "from `pymetrix`.")
    if page.key == EXTENSION[0]:
        return ("What a plugin imports from pymetrix besides the names above: the extension API (`pymetrix.extension`) "
                "and the stable modules it names (`pymetrix.extension.STABLE`), each name under the module it is "
                "imported from. [Plugins](../design/plugins.md) describes how a plugin is made.")
    return (f"The classes and functions of the row \"{page.title}\" of [Analytical tools](../reference/capabilities.md), "
            "with what calls return (the results and their methods: forecasts, impulse responses, tests). Import them "
            "from `pymetrix` (`from pymetrix import ...`) unless a heading names another module. Parameters and return "
            "types are in each signature; the text says what each does. A heading names the tier of a class or function "
            "that has one (stable, beta or experimental: [Stability and versions](../stability.md)); a result takes "
            "the tier of what made it.")


def _topic_title(topic_id: str) -> str:
    from pymetrix.help import _TOPICS

    return _TOPICS[topic_id].title if topic_id in _TOPICS else topic_id


def _howto_title(stem: str) -> str:
    from pymetrix.howto import pages

    return next((p.title for p in pages() if p.path.stem == stem), stem)


def all_pages() -> list[Page]:
    return core_pages() + plugin_pages()


def plugin_areas(pages: list[Page]) -> dict[str, list[str]]:
    """Area key -> the plugin pages whose module a capability group names (``pymetrix_seasonal`` in "transform")."""
    mc = _capabilities()
    out: dict[str, list[str]] = {}
    for page in pages:
        if not page.plugin:
            continue
        for key, group in mc.GROUPS.items():
            if any(m == page.plugin["module"] or m.startswith(page.plugin["module"] + ".") for m in group.modules):
                out.setdefault(key, []).append(page.key)
    return out


def index_markdown(pages: list[Page], areas: dict[str, list[str]] | None = None) -> str:
    out = ["# API by area", "",
           "The full documentation of every public class and function: its signature, its docstring and, for a class, "
           "its public methods and properties (a fitted result's `.forecast`, `.irf`, `.test`). One page per row of "
           "[Analytical tools](../reference/capabilities.md), with the names that are not analytical tools and the "
           "extension API after them, then a page per first-party plugin. The pages are generated from the code when "
           "the site is built, so they list every public name. [The API reference](../reference/reference.md) is the "
           "index: a line per dialog, call and name, each name linking to its entry here. [API by object](../classes/index.md) "
           "is the same API by class: a page per public class, with what returns it and what accepts it.", "",
           "## By area", ""]
    keys = {p.key for p in pages}
    titles = {p.key: p.title for p in pages}
    for p in pages:
        if not p.plugin:
            out.append(f"- [{p.title}]({p.key}.md): {len(p.entries)} names")
    for key, group in _capabilities().GROUPS.items():  # a row all of whose names are a plugin's: its page
        if key not in keys:
            out += [f"- {group.title}: [{titles[k]}]({k}.md)" for k in (areas or {}).get(key, [])]
    out += ["", "## Plugins", "", "Separate packages, each installed on its own (its page gives the line).", ""]
    out += [f"- [{p.title}]({p.key}.md): {p.plugin['description']}" for p in pages if p.plugin]
    return "\n".join(out) + "\n"


def write_pages(write, topic_ids: set[str] | None = None, howto_stems: set[str] | None = None,
                pages: list[Page] | None = None,
                class_pages: dict[str, list[tuple[str, str]]] | None = None) -> tuple[list, dict]:
    """Write the pages with ``write(site_path, text)``. Returns the navigation (a list for mkdocs.yml's "API by area")
    and the anchors: public name -> site path#anchor, for the API reference's links. ``pages``: ``all_pages()``, if
    already made; ``class_pages``: area page site path -> its classes' pages in "API by object" (name, site path)."""
    pages = pages if pages is not None else all_pages()
    areas = plugin_areas(pages)
    write(f"{API}/index.md", index_markdown(pages, areas))
    anchors: dict[str, str] = {}
    for page in pages:
        write(page.site_path, page_markdown(page, topic_ids, howto_stems, areas, (class_pages or {}).get(page.site_path)))
        for e in page.entries:
            for n in e.names:
                anchors.setdefault(n if not page.plugin else f"{page.plugin['module']}.{n}", f"{page.site_path}#{e.path}")
    nav = [{"Overview": f"{API}/index.md"},
           *({p.title: p.site_path} for p in pages if not p.plugin),
           {"Plugins": [{p.title: p.site_path} for p in pages if p.plugin]}]
    return nav, anchors


def relative(site_path: str, here: str) -> str:
    return posixpath.relpath(site_path, posixpath.dirname(here) or ".")


if __name__ == "__main__":
    for p in all_pages():
        print(f"{p.site_path}: {len(p.entries)} names, {len(p.topics)} topics, {len(p.howtos)} How do I")
