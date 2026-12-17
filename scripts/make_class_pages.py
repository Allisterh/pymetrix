"""The "API by object" pages of the documentation site (https://docs.pymetrix.org/classes/): a page per public class,
grouped by family, with class diagrams per family and an index; a second way into the API that "API by area"
(scripts/make_api_pages.py) documents.

scripts/build_docs_site.py calls ``write_pages`` after ``make_api_pages.write_pages``. Nothing here is written by hand
per class, so a new public class gets its page by itself:

- **the classes** are the classes on the "API by area" pages (``make_api_pages.all_pages``): pymetrix's public names,
  the settings classes registered by pymetrix and its bundled plugins, the extension API's stable modules and each
  first-party plugin's ``__all__``. Each gets one page, ``classes/<name>.md``, with its documentation by mkdocstrings
  (``::: path``, as on its area page: signature, docstring, public methods and properties), a link back to its area
  page, what it inherits from, the public classes that inherit from it, and two lists worked out from the type
  annotations: **Returned by** (the public functions, methods and properties whose return annotation is or contains
  the class: ``X``, ``X | None``, ``list[X]``, ``tuple[X, Y]``) and **Accepted by** (those with a parameter annotated
  with it; a class's own constructor counts).
- **the families** (``FAMILIES``, by ``family_of``): settings classes and results by their area, dialogs, connectors
  and catalogues, session and records, errors, the extension API, and one family per plugin. Each family has a page
  (``classes/family-<key>.md``) with its class diagrams and a line per class; ``classes/index.md`` lists them all.
- **the diagrams** are Mermaid class diagrams (pymdownx.superfences' ``mermaid`` fence, which Material renders): per
  family, or per area within a family, the classes that inherit from a public class or return one, with those links;
  only public classes are drawn, and a diagram over ``MAX_NODES`` classes is left out (its list is still there).

Everything is read by griffe's static analysis, as mkdocstrings reads it: nothing is imported, and an annotation is
resolved where it is written (string annotations, ``from __future__ import annotations`` and imports under
``TYPE_CHECKING`` included). Functions without a return annotation cannot be placed; ``write_pages`` returns how many
there are, and ``python scripts/make_class_pages.py`` prints the counts. The class pages are not in the navigation
(mkdocs.yml: ``not_in_nav``) nor in the search index (the same text is on the area pages, which are): the index and
family pages are in both, and link to them.
"""

from __future__ import annotations

import ast
import builtins
import glob
import posixpath
import re
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = "classes"  # the pages' folder in the site
MAX_NODES = 40  # a diagram with more classes than this is too big to read: left out
# the families, in the order of the index: key -> (title, what it is). A plugin's family is "plugin-<name>"
FAMILIES: dict[str, tuple[str, str]] = {
    "settings": ("Settings classes", "What a user sets up and passes to a fit or a test: estimators, tests, filters, "
                                     "priors, identification schemes, figure marks. Grouped by area."),
    "results": ("Results", "What calls return: fitted models, forecasts, impulse responses, test results. Grouped by "
                           "area."),
    "connectors": ("Connectors and catalogues", "Reading data from outside: the catalogues of the Series browser and "
                                                "the classes that describe what they hold."),
    "records": ("Session and records", "pymetrix's records of data and metadata (datasets, samples, variables, "
                                       "provenance, vintages), the session's settings and the plugin registry's "
                                       "entries."),
    "dialogs": ("Dialogs", "The app's dialogs as classes (``pymetrix.commands``): each runs one step and records "
                           "it, so a session can be replayed as code."),
    "extension": ("Extension API", "What a plugin builds on: the extension API (``pymetrix.extension``) and the "
                                   "stable modules it names, such as code translation."),
    "errors": ("Errors", "The exceptions pymetrix raises, by what went wrong."),
}
PLUGINS_TITLE = "Plugins"
# the modules whose classes are connectors and catalogues, and those whose classes are records of data
CONNECTOR_MODULES = ("pymetrix.catalogues", "pymetrix.connectors", "pymetrix.ext.connectors", "pymetrix.io")
RECORD_MODULES = ("pymetrix.data", "pymetrix.metadata", "pymetrix.matrix")
_BUILTIN_ERRORS = {n for n in dir(builtins) if isinstance(getattr(builtins, n), type)
                   and issubclass(getattr(builtins, n), BaseException)}


# ------------------------------------------------------------------ the relations, from the source


@dataclass(frozen=True)
class Callable:
    """A public function, method or property, or a public class's constructor."""

    path: str  # where it is defined (pymetrix.var.FittedVAR.irf)
    owner: str | None  # the class it belongs to, or None for a function
    name: str
    kind: str  # "function", "method", "property" or "constructor"
    documented: bool = True  # has a docstring (mkdocstrings leaves a member without one out, so it has no anchor)


@dataclass
class Relations:
    """What ``relations`` works out: for each public class (by where it is defined), the callables that return or
    accept it, its public parents and children; and the callables without a return annotation."""

    returned_by: dict[str, list[Callable]] = field(default_factory=dict)
    accepted_by: dict[str, list[Callable]] = field(default_factory=dict)
    parents: dict[str, list[str]] = field(default_factory=dict)  # public ancestors (through private bases)
    children: dict[str, list[str]] = field(default_factory=dict)
    bases: dict[str, list[str]] = field(default_factory=dict)  # the bases as written
    callables: list[Callable] = field(default_factory=list)  # every callable looked at (constructors aside)
    unannotated: list[Callable] = field(default_factory=list)  # those with no return annotation


def load(packages: Iterable[str], search_paths: Iterable[str]):
    """A griffe modules collection with ``packages`` loaded from ``search_paths`` and their aliases resolved."""
    import griffe

    loader = griffe.GriffeLoader(search_paths=[str(p) for p in search_paths])
    for package in packages:
        loader.load(package)
    loader.resolve_aliases(implicit=False, external=False)
    return loader.modules_collection


def target(collection, path: str):
    """The object at ``path`` (aliases followed), or None."""
    try:
        obj = collection.get_member(path) if "." in path else collection[path]
        while obj.is_alias:
            obj = obj.final_target
        return obj
    except Exception:  # noqa: BLE001 - griffe raises several kinds for a path it cannot follow
        return None


def _names(expr, scope) -> Iterator[str]:
    """The canonical paths an annotation names, as written in ``scope`` (a module or a class): ``X | None`` names X,
    ``list[X]`` X, ``"X"`` X; ``type[X]`` names nothing (it is the class, not an instance)."""
    import griffe

    if expr is None:
        return
    if isinstance(expr, str):
        text = expr.strip()
        if len(text) > 1 and text[0] == text[-1] and text[0] in "'\"":  # a string annotation: parse it
            try:
                node = ast.parse(text[1:-1].strip(), mode="eval").body
            except SyntaxError:
                return
            yield from _names(griffe.safe_get_expression(node, scope, parse_strings=True, log_level=None), scope)
        return
    if isinstance(expr, griffe.ExprName | griffe.ExprAttribute):
        yield expr.canonical_path
        return
    if isinstance(expr, griffe.ExprSubscript):
        left = expr.left
        if isinstance(left, griffe.ExprName | griffe.ExprAttribute) and left.canonical_path in (
                "type", "typing.Type", "builtins.type"):
            return
    for child in expr.iterate(flat=False):
        if child is not expr:
            yield from _names(child, scope)


def _base_names(cls) -> Iterator[str]:
    """The canonical paths of a class's bases: ``Mapping[str, X]`` is a ``Mapping``, not an ``X``."""
    import griffe

    for base in cls.bases:
        head = base.left if isinstance(base, griffe.ExprSubscript) else base
        yield from _names(head, cls.parent)


def _members(cls) -> Iterator[tuple[str, object]]:
    """A class's own public functions and properties, and its constructor."""
    for name, member in cls.members.items():
        if member.is_alias or (name.startswith("_") and name != "__init__"):
            continue
        if member.is_function or (member.is_attribute and "property" in member.labels):
            yield name, member


def relations(collection, classes: Iterable[str], functions: Iterable[str]) -> Relations:
    """The relations between the public ``classes`` (paths where they are defined) through the public
    ``functions`` (paths) and the classes' own public methods, properties and constructors, from the type
    annotations as griffe reads them."""
    classes = list(classes)
    public = set(classes)
    out = Relations()
    cache: dict[str, str | None] = {}

    def resolve(path: str) -> str | None:
        if path not in cache:
            obj = target(collection, path)
            cache[path] = obj.path if obj is not None and obj.is_class else None
        return cache[path]

    def mentioned(expr, scope) -> list[str]:
        found = []
        for name in _names(expr, scope):
            path = resolve(name)
            if path in public and path not in found:
                found.append(path)
        return found

    def look(c: Callable, obj, scope) -> None:
        if c.kind == "property":
            returns = obj.annotation
            params = []
        else:
            returns = obj.returns
            params = [p for p in obj.parameters if p.name not in ("self", "cls")]
        if c.kind != "constructor":
            out.callables.append(c)
            if returns is None:
                out.unannotated.append(c)
            for path in mentioned(returns, scope):
                if path != c.owner or c.kind != "constructor":
                    out.returned_by.setdefault(path, []).append(c)
        for p in params:
            for path in mentioned(p.annotation, scope):
                if c not in out.accepted_by.setdefault(path, []):
                    out.accepted_by[path].append(c)

    for path in functions:
        obj = target(collection, path)
        if obj is not None and obj.is_function:
            look(Callable(path, None, path.rpartition(".")[2], "function", bool(obj.docstring)), obj, obj.parent)

    def public_parents(cls, seen: set[str]) -> list[str]:
        found = []
        for name in _base_names(cls):
            obj = target(collection, name)
            if obj is None or not obj.is_class or obj.path in seen:
                continue
            seen.add(obj.path)
            found += [obj.path] if obj.path in public else public_parents(obj, seen)
        return list(dict.fromkeys(found))

    for path in classes:
        cls = target(collection, path)
        if cls is None or not cls.is_class:
            continue
        out.bases[path] = [str(b) for b in cls.bases]
        out.parents[path] = public_parents(cls, {path})
        for parent in out.parents[path]:
            out.children.setdefault(parent, []).append(path)
        for name, member in _members(cls):
            if member.is_function and name == "__init__":
                kind = "constructor"
            else:
                kind = "property" if member.is_attribute else "method"
            look(Callable(f"{path}.{name}", path, name, kind, bool(member.docstring)), member, cls)
    return out


def is_error(collection, path: str, seen: set[str] | None = None) -> bool:
    """Whether the class at ``path`` derives from a built-in exception or warning (through any bases griffe can
    follow)."""
    seen = seen if seen is not None else set()
    cls = target(collection, path)
    if cls is None or not cls.is_class or cls.path in seen:
        return False
    seen.add(cls.path)
    for name in _base_names(cls):
        if name.rpartition(".")[2] in _BUILTIN_ERRORS and target(collection, name) is None:
            return True
        if is_error(collection, name, seen):
            return True
    return False


# ------------------------------------------------------------------ the classes and their families


@dataclass
class ClassPage:
    path: str  # where the class is defined: the mkdocstrings identifier
    heading: str  # as on its area page (``FittedVAR``; ``pymetrix.extension.VARArrays``)
    name: str  # the short name (``VARArrays``)
    family: str
    area: str  # the "API by area" page's key
    area_title: str
    area_page: str  # its site path
    stem: str = ""
    summary: str = ""  # the docstring's first sentence
    defined: str = ""  # where griffe finds it defined (``path`` with a plugin's alias followed)
    qualified: str = ""  # the name it is imported by: ``VAR``, ``pymetrix.translation.Var``, ``pymetrix_finance.Copula``

    @property
    def site_path(self) -> str:
        return f"{FOLDER}/{self.stem}.md"


def family_of(collection, path: str, heading: str, area: str, section: str, plugin: str | None,
              command_base: str | None) -> str:
    """The family a class belongs to, by these rules in order: a plugin's class, its plugin's; an exception, Errors;
    a dialog (a ``pymetrix.commands.Command``), Dialogs; one defined in ``CONNECTOR_MODULES``, Connectors and
    catalogues; one from the extension API's modules, Extension API; one defined in ``RECORD_MODULES`` or on
    "Session, records and errors", or one that is neither set up nor returned, Session and records; a result,
    Results; the rest, Settings classes."""
    if plugin:
        return plugin
    if is_error(collection, path):
        return "errors"
    if command_base and _derives(collection, path, command_base):
        return "dialogs"
    if any(path == m or path.startswith(m + ".") for m in CONNECTOR_MODULES):
        return "connectors"
    if area == "extension" or heading.startswith(("pymetrix.extension.", "pymetrix.commands.", "pymetrix.translation.",
                                                  "pymetrix.disclosure.")):
        return "extension"
    if area == "core" or section == "other" or any(path == m or path.startswith(m + ".") for m in RECORD_MODULES):
        return "records"
    return "results" if section == "result" else "settings"


def _derives(collection, path: str, base: str, seen: set[str] | None = None) -> bool:
    seen = seen if seen is not None else set()
    cls = target(collection, path)
    if cls is None or not cls.is_class or cls.path in seen:
        return False
    if cls.path == base:
        return True
    seen.add(cls.path)
    return any(_derives(collection, n, base, seen) for n in _base_names(cls))


def summary(docstring: str | None) -> str:
    """A docstring's first sentence, on one line."""
    text = " ".join((docstring or "").strip().split("\n\n")[0].split())
    match = re.search(r"(?<![A-Z]\.)(?<!e\.g)(?<!i\.e)(?<!etc)(?<!vs)\.(\s|$)", text)
    return text[:match.start() + 1] if match else text


def _stems(pages: list[ClassPage]) -> None:
    """Each page's file name, in lower case (so that two names differing only in case cannot collide on a
    case-insensitive file system): the class's short name; where classes share it, the one ``pymetrix`` itself exports
    keeps it and the others take the name they are imported by (``pymetrix.translation.var``), or failing that the
    path where they are defined."""
    short: dict[str, list[ClassPage]] = {}
    for p in pages:
        short.setdefault(p.name.lower(), []).append(p)
    for name, group in short.items():
        top = [p for p in group if "." not in p.qualified]
        for p in group:
            p.stem = name if len(group) == 1 or (len(top) == 1 and p is top[0]) else p.qualified.lower()
    taken: dict[str, list[ClassPage]] = {}
    for p in pages:
        taken.setdefault(p.stem, []).append(p)
    for group in taken.values():
        for p in group if len(group) > 1 else ():
            p.stem = p.path.lower()
    for p in pages:
        assert p.stem != "index" and not p.stem.startswith("family-"), p.stem


@dataclass
class Model:
    """Everything the pages are written from."""

    classes: list[ClassPage]
    functions: dict[str, tuple[str, str, str]]  # public function path -> (name shown, area page site path, anchor)
    relations: Relations
    families: dict[str, tuple[str, str]]  # key -> (title, description), in order
    area_order: list[str]  # the area keys, in the order of "API by area"

    @property
    def by_path(self) -> dict[str, ClassPage]:
        return {c.path: c for c in self.classes}


def build_model(api_pages: list | None = None, collection=None) -> Model:
    """The public classes, their families and relations, from the "API by area" pages."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_api_pages

    api_pages = api_pages if api_pages is not None else make_api_pages.all_pages()
    if collection is None:
        tops = sorted({e.path.split(".")[0] for p in api_pages for e in p.entries})
        collection = load(tops, [ROOT / "src", *glob.glob(str(ROOT / "packages" / "*" / "src"))])
    command = target(collection, "pymetrix.commands.registry.Command")
    families = dict(FAMILIES)
    classes: dict[str, ClassPage] = {}
    functions: dict[str, tuple[str, str, str]] = {}
    for page in api_pages:
        plugin = None
        if page.plugin:
            plugin = page.key
            families[plugin] = (page.title, page.plugin["description"])
        for e in page.entries:
            obj = target(collection, e.path)
            if obj is None:
                continue
            if obj.is_function:
                functions.setdefault(obj.path, (e.names[0], page.site_path, e.path))
                continue
            if not obj.is_class or obj.path in classes:
                continue
            heading = e.heading if not plugin else e.names[0]
            name = heading.split(" ")[0].rpartition(".")[2]
            fam = family_of(collection, obj.path, heading, page.key, e.section, plugin,
                            command.path if command is not None else None)
            # the identifier mkdocstrings documents is the entry's (a plugin's alias, followed by griffe)
            c = ClassPage(e.path, heading, name, fam, page.key, page.title, page.site_path,
                          summary=summary(obj.docstring.value if obj.docstring else ""), defined=obj.path,
                          qualified=f"{page.plugin['module']}.{name}" if plugin else heading.split(" ")[0])
            classes[obj.path] = c
    rel = relations(collection, classes, functions)
    # the relations are keyed by where each class is defined; the pages by the identifier mkdocstrings documents
    pages = list(classes.values())
    _stems(pages)
    order = [p.key for p in api_pages]
    return Model(pages, functions, _rekey(rel, {k: c.path for k, c in classes.items()}), families, order)


def _rekey(rel: Relations, key: dict[str, str]) -> Relations:
    """``rel`` with each class's definition path replaced by its page's identifier (they differ for a plugin's
    class: ``pymetrix_finance.Copula`` against ``pymetrix_finance.copula.Copula``)."""
    k = lambda p: key.get(p, p)
    c = lambda x: Callable(f"{k(x.owner)}.{x.name}" if x.owner else x.path, k(x.owner) if x.owner else None, x.name,
                           x.kind, x.documented)
    return Relations(
        {k(p): [c(x) for x in v] for p, v in rel.returned_by.items()},
        {k(p): [c(x) for x in v] for p, v in rel.accepted_by.items()},
        {k(p): [k(x) for x in v] for p, v in rel.parents.items()},
        {k(p): [k(x) for x in v] for p, v in rel.children.items()},
        {k(p): v for p, v in rel.bases.items()},
        [c(x) for x in rel.callables], [c(x) for x in rel.unannotated])


# ------------------------------------------------------------------ the Markdown


def _rel(target_path: str, here: str) -> str:
    return posixpath.relpath(target_path, posixpath.dirname(here) or ".")


def _callable_link(c: Callable, model: Model, here: str) -> str | None:
    """A Markdown link to a callable's entry: a method on its class's page (the page's top when the method has no
    docstring, as mkdocstrings then leaves it out), a function on its area page."""
    by_path = model.by_path
    if c.owner is not None:
        owner = by_path[c.owner]
        shown = f"{owner.name}(...)" if c.kind == "constructor" else f"{owner.name}.{c.name}"
        anchor = c.owner if c.kind == "constructor" or not c.documented else c.path
        return f"[`{shown}`]({_rel(owner.site_path, here)}#{anchor})"
    if c.path not in model.functions:
        return None
    name, page, anchor = model.functions[c.path]
    return f"[`{name.rpartition('.')[2]}`]({_rel(page, here)}#{anchor})"


def _class_link(path: str, model: Model, here: str) -> str:
    c = model.by_path[path]
    return f"[`{c.name}`]({_rel(c.site_path, here)})"


def _yaml_str(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _family_title(model: Model, key: str) -> str:
    return model.families[key][0]


def _family_page(key: str) -> str:
    return f"{FOLDER}/family-{key}.md"


def class_markdown(c: ClassPage, model: Model) -> str:
    here = c.site_path
    rel = model.relations
    title = _family_title(model, c.family)
    # out of the search index: the same documentation is on the area page, which search finds; the index and family
    # pages, which are searched, name the class and link here
    out = ["---", f"description: {_yaml_str(c.summary or f'The class {c.name}.')}", "search:", "  exclude: true", "---",
           "", f"# {c.name}", ""]
    out += [f"**Family:** [{title}]({_rel(_family_page(c.family), here)}). "
            f"**In API by area:** [{c.area_title}]({_rel(c.area_page, here)}#{c.path}).", ""]
    parents = [p for p in rel.parents.get(c.path, []) if p in model.by_path]
    children = [p for p in rel.children.get(c.path, []) if p in model.by_path]
    lines = []
    bases = [b for b in rel.bases.get(c.path, []) if b not in ("object",)]
    if parents:
        lines.append("**Inherits from:** " + ", ".join(_class_link(p, model, here) for p in parents) + ".")
    elif bases:
        lines.append("**Inherits from:** " + ", ".join(f"`{b}`" for b in bases) + " (not public classes of "
                     "pymetrix).")
    if children:
        lines.append("**Inherited by:** " + ", ".join(_class_link(p, model, here) for p in
                                                       sorted(children, key=lambda p: model.by_path[p].name.lower()))
                     + ".")
    for label, found in (("Returned by", rel.returned_by.get(c.path, [])),
                         ("Accepted by", rel.accepted_by.get(c.path, []))):
        links = [x for x in (_callable_link(f, model, here) for f in _sorted(found, model)) if x]
        if links:
            lines.append(f"**{label}:** " + ", ".join(dict.fromkeys(links)) + ".")
        else:
            lines.append(f"**{label}:** nothing in the public API, by its annotations.")
    out += ["\n\n".join(lines), ""]
    out += [f"::: {c.path}", "    options:", f"      heading: {_yaml_str(c.heading)}",
            f"      toc_label: {_yaml_str(c.name)}", "      heading_level: 2", ""]
    return "\n".join(out)


def _sorted(found: list[Callable], model: Model) -> list[Callable]:
    by_path = model.by_path

    def key(f: Callable):
        owner = by_path[f.owner].name if f.owner else ""
        return (owner == "", owner.lower(), f.name.lower())

    return sorted(found, key=key)


def _groups(model: Model, family: str) -> list[tuple[str | None, list[ClassPage]]]:
    """A family's classes: by area for settings and results, else all together; sorted by name."""
    members = sorted((c for c in model.classes if c.family == family), key=lambda c: c.name.lower())
    if family not in ("settings", "results"):
        return [(None, members)] if members else []
    out = []
    for area in model.area_order:
        group = [c for c in members if c.area == area]
        if group:
            out.append((area, group))
    return out


def diagram(model: Model, members: list[ClassPage]) -> str | None:
    """A Mermaid class diagram of ``members``: those that inherit from a public class, are inherited from, or return
    one (through a public method or property of their own), with those links; the classes at the other end are drawn
    too when they are in the same area or plugin. None when there is nothing to draw or it would be too big."""
    rel = model.relations
    by_path = model.by_path
    inside = {c.path for c in members}
    scope = {c.area for c in members}
    edges: list[tuple[str, str, str, str]] = []  # (from, arrow, to, label)
    for c in members:
        for p in rel.parents.get(c.path, []):
            if p in by_path and (p in inside or by_path[p].area in scope):
                edges.append((p, "<|--", c.path, ""))
    returns: dict[tuple[str, str], list[str]] = {}
    for path, found in rel.returned_by.items():
        if path not in by_path:
            continue
        for f in found:
            if f.owner and f.owner in inside and f.owner != path and (path in inside or by_path[path].area in scope):
                returns.setdefault((f.owner, path), []).append(f.name)
    for (src, dst), names in sorted(returns.items()):
        shown = ", ".join(sorted(set(names))[:2]) + (", ..." if len(set(names)) > 2 else "")
        edges.append((src, "..>", dst, shown))
    nodes = list(dict.fromkeys(p for e in edges for p in (e[0], e[2])))
    if not edges or len(nodes) > MAX_NODES:
        return None
    ids = {p: f"c{i}" for i, p in enumerate(sorted(nodes, key=lambda p: by_path[p].name.lower()))}
    # the classes as boxes with their names only: the members are on the class pages
    out = ["```mermaid", "---", "config:", "  class:", "    hideEmptyMembersBox: true", "---", "classDiagram",
           "  direction LR"]
    out += [f'  class {ids[p]}["{by_path[p].name}"]' for p in sorted(nodes, key=lambda p: ids[p])]
    for src, arrow, dst, label in edges:
        out.append(f"  {ids[src]} {arrow} {ids[dst]}" + (f" : {label}" if label else ""))
    out.append("```")
    return "\n".join(out)


def _lines(classes: list[ClassPage], here: str) -> list[str]:
    return [f"- [`{c.name}`]({_rel(c.site_path, here)})" + (f": {c.summary}" if c.summary else "") for c in classes]


def family_markdown(key: str, model: Model) -> str:
    here = _family_page(key)
    title, about = model.families[key]
    out = ["---", f"description: {_yaml_str(f'The {title} classes of the pymetrix API, with their diagrams.')}", "---",
           "", f"# {title}", "", about, ""]
    areas = {p: t for p, t in ((c.area, c.area_title) for c in model.classes)}
    groups = _groups(model, key)
    if key.startswith("plugin-"):
        out += [f"Its names on one page: [API by area: {title}]({_rel(f'api/{key}.md', here)}).", ""]
    drawn = 0
    for area, members in groups:
        if area is not None:
            out += [f"## {areas[area]}", "", f"In API by area: [{areas[area]}]({_rel(f'api/{area}.md', here)}).", ""]
        chart = diagram(model, members)
        if chart:
            drawn += 1
            out += [chart, ""]
        out += _lines(members, here) + [""]
    if drawn:
        out.insert(8, "The diagrams show inheritance (an arrow with a hollow head, from the parent) and what a class's "
                      "methods return (a dotted arrow, labelled with the methods), between the public classes; a "
                      "class with neither is in the list only.\n")
    return "\n".join(out)


def index_markdown(model: Model) -> str:
    here = f"{FOLDER}/index.md"
    out = ["---", "description: \"Every public class of pymetrix and its plugins, by family, each with a page of its "
           "own.\"", "---", "", "# API by object", "",
           "The same API as [API by area](../api/index.md), by class: a page per public class, with its signature, "
           "docstring, methods and properties, what it inherits from and what inherits from it, and two lists worked "
           "out from the type annotations: **Returned by** (the public functions and methods that return it) and "
           "**Accepted by** (those that take it as an argument). The classes are grouped into families; each family's "
           "page has class diagrams. The pages are generated from the code when the site is built.", ""]
    total = len(model.classes)
    rel = model.relations
    out += [f"{total} classes. The lists rest on annotations: of the {len(rel.callables)} public functions, methods "
            f"and properties, {len(rel.unannotated)} have no return annotation, so what they return is not listed.", ""]
    keys = [k for k in model.families if any(c.family == k for c in model.classes)]
    plugin_keys = [k for k in keys if k.startswith("plugin-")]
    for key in [k for k in keys if not k.startswith("plugin-")]:
        out += _index_family(key, model, here, "##")
    if plugin_keys:
        out += [f"## {PLUGINS_TITLE}", "", "Separate packages, each installed on its own.", ""]
        for key in plugin_keys:
            out += _index_family(key, model, here, "###")
    return "\n".join(out)


def _index_family(key: str, model: Model, here: str, level: str) -> list[str]:
    title = model.families[key][0]
    out = [f"{level} {title}", "", f"[The family's page]({_rel(_family_page(key), here)}), with its diagrams.", ""]
    for area, members in _groups(model, key):
        if area is not None:
            out += [f"**{members[0].area_title}**", ""]
        out += _lines(members, here) + [""]
    return out


def area_links(model: Model) -> dict[str, list[tuple[str, str]]]:
    """Area page site path -> [(class name, its class page site path)]: for the area pages' links to their classes'
    pages."""
    out: dict[str, list[tuple[str, str]]] = {}
    for c in sorted(model.classes, key=lambda c: c.name.lower()):
        out.setdefault(c.area_page, []).append((c.name, c.site_path))
    return out


def write_pages(write, model: Model | None = None) -> tuple[list, Model]:
    """Write the pages with ``write(site_path, text)``. Returns the navigation (a list for mkdocs.yml's "API by
    object": the index and the family pages; the class pages are linked from them) and the model."""
    model = model if model is not None else build_model()
    write(f"{FOLDER}/index.md", index_markdown(model))
    keys = [k for k in model.families if any(c.family == k for c in model.classes)]
    for key in keys:
        write(_family_page(key), family_markdown(key, model))
    for c in model.classes:
        write(c.site_path, class_markdown(c, model))
    nav = [{"Overview": f"{FOLDER}/index.md"},
           *({model.families[k][0]: _family_page(k)} for k in keys if not k.startswith("plugin-"))]
    plugins = [{model.families[k][0]: _family_page(k)} for k in keys if k.startswith("plugin-")]
    if plugins:
        nav.append({PLUGINS_TITLE: plugins})
    return nav, model


def report(model: Model) -> str:
    rel = model.relations
    families: dict[str, int] = {}
    for c in model.classes:
        families[c.family] = families.get(c.family, 0) + 1
    returned = sum(len(v) for v in rel.returned_by.values())
    accepted = sum(len(v) for v in rel.accepted_by.values())
    inherit = sum(len(v) for v in rel.parents.values())
    lines = [f"{len(model.classes)} classes in {len(families)} families: "
             + ", ".join(f"{k} {n}" for k, n in families.items()),
             f"{returned} 'returned by' links ({len(rel.returned_by)} classes), {accepted} 'accepted by' links "
             f"({len(rel.accepted_by)} classes), {inherit} public inheritance links",
             f"{len(rel.callables)} public functions, methods and properties; {len(rel.unannotated)} without a return "
             "annotation"]
    return "\n".join(lines)


if __name__ == "__main__":
    print(report(build_model()))
