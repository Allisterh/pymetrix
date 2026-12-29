"""An inventory of pymetrix's public surface, for planning the 0.1 beta (research/road-to-beta.md).

    python scripts/public_surface.py            # a Markdown summary
    python scripts/public_surface.py --json     # everything, as JSON
    python scripts/public_surface.py --pin      # rewrite the pin of names and signatures (tests/test_public_surface_pin.py)

What it measures:

- ``top_level``: the names ``pymetrix`` exports (``__all__``, and the plugins' names it hands on lazily), each with its
  kind (class, function, module, other), whether it is a result class (``Fitted*``, or a type with registered views)
  and its maturity tier (the class's own ``maturity``; functions carry none);
- ``modules``: every public module of the core (no part of its dotted name starting with ``_``), with the size of its
  ``__all__`` (or of its public names, where it has none), read from the source without importing it; whether it is one
  of the extension API's stable modules (``pymetrix.extension.STABLE``);
- ``commands``: the dialogs' stable identifiers (``pymetrix.commands.registry.COMMAND_IDS``), by plugin, schema
  version and tier;
- ``settings``: the registered settings classes (methods, tests, filters, variances, seasonal methods, systems,
  models, solvers), by group and plugin;
- ``extension``: the extension API's version, stable modules and public names, and how many of those names are
  aliases of private objects;
- ``project``: the project file format's version and the migrations that keep saved steps and calls opening;
- ``deprecated``: the public callables that still accept a renamed argument (``__renamed__``);
- ``imports``: what the first-party plugins (``packages/*/src``), the examples and the docs import from pymetrix,
  read from their source;
- ``changelog``: per release, the entries that remove something, are marked breaking or say that results change.

It imports pymetrix (and whatever plugins are installed, for the commands and settings), so run it in the development
environment. The first-party plugins' imports and the changelog are read from the files, installed or not. It changes
nothing, but ``--pin``, which rewrites the pin of names and signatures that tests/test_public_surface_pin.py compares
(docs/design/beta-plan.md, item 9).
"""

from __future__ import annotations

import ast
import enum
import importlib
import inspect
import json
import re
import sys
import typing
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "pymetrix"
TIERS = ("stable", "beta", "experimental")
# modules that are the desktop app, or run as programs, not imported by users: listed, but kept apart
APP_PARTS = ("ui", "app", "__main__")


# -- the top-level namespace -------------------------------------------------------------------------------------------


def _tier(obj: Any) -> str:
    found = getattr(obj, "maturity", "") if isinstance(obj, type) else ""
    return found if found in TIERS else ""


def _kind(obj: Any) -> str:
    if inspect.ismodule(obj):
        return "module"
    if isinstance(obj, type):
        return "class"
    if callable(obj):
        return "function"
    return "other"


def _result_types() -> set[type]:
    """The types with registered views (results, in the app's sense), core and installed plugins."""
    from pymetrix.plugins import registry

    out = set()
    for entry in registry("views").entries():
        if isinstance(entry.obj, type):
            out.add(entry.obj)
    return out


def top_level() -> dict[str, Any]:
    import pymetrix

    lazy = {"macro": list(pymetrix._MACRO), "seasonal": list(pymetrix._SEASONAL), "finance": list(pymetrix._FINANCE)}
    names = sorted(set(pymetrix.__all__) - {n for group in lazy.values() for n in group})
    results = _result_types()
    rows = []
    for name in names:
        obj = getattr(pymetrix, name)
        is_result = isinstance(obj, type) and (name.startswith("Fitted") or obj in results)
        rows.append({"name": name, "kind": _kind(obj), "result": is_result, "tier": _tier(obj),
                     "module": getattr(obj, "__module__", None) if not inspect.ismodule(obj) else obj.__name__})
    shadowed = sorted(n for group in lazy.values() for n in group if n in vars(pymetrix))
    return {"names": rows, "lazy": lazy, "shadowed": shadowed}


# -- modules -----------------------------------------------------------------------------------------------------------


def _module_names(path: Path) -> tuple[list[str] | None, list[str]]:
    """(``__all__`` as written, or None when there is none or it is not a literal; the public names defined)."""
    tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
    declared: list[str] | None = None
    defined: list[str] = []
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        for t in targets:
            if isinstance(t, ast.Name) and t.id == "__all__":
                try:
                    declared = [str(x) for x in ast.literal_eval(node.value)]
                except ValueError:
                    declared = None
            elif isinstance(t, ast.Name) and not t.id.startswith("_"):
                defined.append(t.id)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not node.name.startswith("_"):
            defined.append(node.name)
    return declared, defined


def modules() -> list[dict[str, Any]]:
    from pymetrix.extension import STABLE

    out = []
    for path in sorted(SRC.rglob("*.py")):
        rel = path.relative_to(SRC.parent).with_suffix("")
        parts = list(rel.parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        if any(p.startswith("_") for p in parts[1:]):
            continue
        name = ".".join(parts)
        declared, defined = _module_names(path)
        out.append({"module": name, "all": None if declared is None else len(declared), "defined": len(defined),
                    "stable": name in STABLE, "app": len(parts) > 1 and parts[1] in APP_PARTS})
    return out


def private_modules() -> list[str]:
    """The core's private modules (a part of the dotted name starting with ``_``, dunders aside)."""
    out = []
    for path in sorted(SRC.rglob("*.py")):
        parts = list(path.relative_to(SRC.parent).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        if any(p.startswith("_") and not p.startswith("__") for p in parts[1:]):
            out.append(".".join(parts))
    return out


# -- commands and settings ---------------------------------------------------------------------------------------------


def commands() -> list[dict[str, Any]]:
    from pymetrix.commands.registry import COMMAND_IDS
    from pymetrix.plugins import load

    load("commands")
    return [{"id": cid, "class": info.cls.__name__, "plugin": info.plugin, "schema": info.cls.schema_version,
             "menu": bool(info.menu), "tier": _tier(info.cls)} for cid, info in sorted(COMMAND_IDS.items())]


SETTINGS_GROUPS = ("methods", "tests", "filters", "variances", "seasonal", "systems", "models", "solvers")


def settings() -> list[dict[str, Any]]:
    from pymetrix.plugins import load_all, registry

    load_all()
    out = []
    for group in SETTINGS_GROUPS:
        for entry in registry(group).entries():
            cls = entry.obj if isinstance(entry.obj, type) else type(entry.obj)
            out.append({"group": group, "name": entry.name, "class": cls.__name__, "plugin": entry.plugin.name,
                        "tier": _tier(cls)})
    return out


# -- the extension API and the project format --------------------------------------------------------------------------


def extension() -> dict[str, Any]:
    from pymetrix import extension as ext
    from pymetrix.plugins import API, SUPPORTED_APIS

    public = ext._PUBLIC
    aliases = sorted(name for name, (module, attr) in public.items() if attr.startswith("_") or "._" in module)
    return {"api": API, "supported_majors": list(SUPPORTED_APIS), "stable_modules": list(ext.STABLE),
            "names": len(ext.__all__), "lazy_names": len(public), "private_aliases": aliases}


def project() -> dict[str, Any]:
    from pymetrix._api import _MIGRATIONS
    from pymetrix.commands.project import FORMAT_VERSION
    from pymetrix.commands.registry import COMMAND_IDS, MIGRATIONS

    return {"format_version": FORMAT_VERSION, "dialog_migrations": len(MIGRATIONS), "call_migrations": len(_MIGRATIONS),
            "dialogs_above_schema_1": sum(1 for info in COMMAND_IDS.values() if info.cls.schema_version > 1)}


# -- deprecated names --------------------------------------------------------------------------------------------------


def deprecated() -> list[dict[str, Any]]:
    """Every public function or method of the core's public modules that still takes a renamed argument."""
    found: dict[str, dict[str, Any]] = {}
    for row in modules():
        if row["app"]:
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mod = importlib.import_module(row["module"])
        except Exception:  # noqa: BLE001 - an optional dependency is missing
            continue
        for name, obj in vars(mod).items():
            if name.startswith("_") or getattr(obj, "__module__", None) != mod.__name__:
                continue
            members = [(name, obj)]
            if isinstance(obj, type):
                members += [(f"{name}.{m}", getattr(obj, m, None)) for m in vars(obj) if not m.startswith("_") or m == "__init__"]
            for where, fn in members:
                renamed = getattr(fn, "__renamed__", None)
                if renamed:
                    key = f"{mod.__name__}.{where}"
                    found[key] = {"where": key, "renamed": sorted(renamed)}
    return sorted(found.values(), key=lambda r: r["where"])


# -- what plugins, examples and docs import ----------------------------------------------------------------------------


def _imports_in_python(text: str, filename: str) -> list[tuple[str, str]]:
    out = []
    try:
        tree = ast.parse(text, filename)
    except SyntaxError:
        return out
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module and node.module.split(".")[0] == "pymetrix":
            out += [(node.module, a.name) for a in node.names]
        elif isinstance(node, ast.Import):
            out += [(a.name, "") for a in node.names if a.name.split(".")[0] == "pymetrix"]
    return out


_FROM = re.compile(r"^[ \t]*from[ \t]+(pymetrix(?:\.\w+)*)[ \t]+import[ \t]+(\([^)]*\)|[\w \t,]+)", re.M)


def _imports_in_text(text: str) -> list[tuple[str, str]]:
    """Imports of pymetrix in notebooks' and Markdown's code (a regular expression: good enough for counting)."""
    return [(m.group(1), n.split()[0]) for m in _FROM.finditer(text) for n in m.group(2).strip("()").split(",") if n.strip()]


def imports() -> dict[str, Any]:
    """{"plugins": {package: {module: [names]}}, "examples": {...}, "docs": {...}}: imports from pymetrix modules other
    than ``pymetrix`` itself, with names starting with ``_`` and modules outside ``STABLE`` flagged."""
    from pymetrix.extension import STABLE

    def add(table: dict[str, dict[str, set[str]]], where: str, pairs: list[tuple[str, str]]) -> None:
        for module, name in pairs:
            table.setdefault(where, {}).setdefault(module, set()).add(name)

    plugins: dict[str, dict[str, set[str]]] = {}
    for f in sorted((ROOT / "packages").glob("*/src/**/*.py")):
        add(plugins, f.relative_to(ROOT / "packages").parts[0], _imports_in_python(f.read_text(encoding="utf-8"), str(f)))
    examples: dict[str, dict[str, set[str]]] = {}
    for f in sorted((ROOT / "examples").rglob("*")):
        if f.suffix == ".py":
            add(examples, "examples", _imports_in_python(f.read_text(encoding="utf-8"), str(f)))
        elif f.suffix in (".ipynb", ".md"):
            add(examples, "examples", _imports_in_text(f.read_text(encoding="utf-8").replace("\\n", "\n")))
    docs: dict[str, dict[str, set[str]]] = {}
    for f in sorted((ROOT / "docs").rglob("*.md")):
        if f.relative_to(ROOT / "docs").parts[0] in ("design", "reference"):
            continue  # design notes cite pymetrix's internals on purpose; the reference is generated
        add(docs, "docs", _imports_in_text(f.read_text(encoding="utf-8")))

    def summarise(table: dict[str, dict[str, set[str]]]) -> dict[str, Any]:
        out = {}
        for where, mods in sorted(table.items()):
            out[where] = {m: {"names": sorted(n for n in names if n), "stable": m in STABLE,
                              "private": sorted(n for n in names if n.startswith("_") and not n.startswith("__"))}
                          for m, names in sorted(mods.items())}
        return out

    return {"plugins": summarise(plugins), "examples": summarise(examples), "docs": summarise(docs)}


# -- the changelog -----------------------------------------------------------------------------------------------------

_RELEASE = re.compile(r"^## (0\.1\.0a\d+)\b", re.M)


def changelog(path: Path = ROOT / "CHANGELOG.md", releases: int = 6) -> list[dict[str, Any]]:
    """For the latest ``releases`` releases: the bullets under a "Removed" heading, and the bullets anywhere in the
    release marked "(breaking)" or saying that results change (or that something is refused where it ran)."""
    text = path.read_text(encoding="utf-8")
    heads = list(_RELEASE.finditer(text))
    out = []
    for i, head in enumerate(heads[:releases]):
        body = text[head.end():heads[i + 1].start() if i + 1 < len(heads) else len(text)]
        bullets = re.split(r"\n(?=- )", body)
        removed = 0
        for section in re.split(r"\n(?=### )", body):
            if section.startswith("### Removed"):
                removed += len(re.findall(r"^- ", section, re.M))
        changes = sum(1 for b in bullets if b.startswith("- ") and re.search(r"results? change", b[:400], re.I))
        breaking = sum(1 for b in bullets if b.startswith("- ") and re.search(r"\(breaking\)|breaking:", b[:400], re.I))
        deprecated_ = sum(1 for b in bullets if b.startswith("- ") and re.search(r"DeprecationWarning", b, re.I))
        out.append({"release": head.group(1), "removed": removed, "results_change": changes, "breaking": breaking,
                    "deprecations": deprecated_})
    return out


# -- everything --------------------------------------------------------------------------------------------------------


def inventory() -> dict[str, Any]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {"top_level": top_level(), "modules": modules(), "private_modules": private_modules(),
                "commands": commands(), "settings": settings(), "extension": extension(), "project": project(),
                "deprecated": deprecated(), "imports": imports(), "changelog": changelog()}


def markdown(inv: dict[str, Any]) -> str:
    top = inv["top_level"]["names"]
    kinds = Counter(r["kind"] for r in top)
    lines = ["# pymetrix's public surface", "", f"pymetrix {__import__('pymetrix').__version__}", "",
             "## Top level", "", f"{len(top)} names: " + ", ".join(f"{n} {k}" for k, n in sorted(kinds.items())) + ".",
             f"Result classes: {sum(r['result'] for r in top)}. Lazily handed on from plugins: "
             + ", ".join(f"{k} {len(v)}" for k, v in inv["top_level"]["lazy"].items())
             + f"; shadowed by a core name: {', '.join(inv['top_level']['shadowed']) or 'none'}.", ""]
    classes = [r for r in top if r["kind"] == "class"]
    tiers = Counter(r["tier"] or "none" for r in classes)
    lines += ["Classes by tier: " + ", ".join(f"{t} {tiers.get(t, 0)}" for t in (*TIERS, "none")) + ".", ""]
    mods = [m for m in inv["modules"] if not m["app"]]
    lines += ["## Modules", "", f"{len(mods)} public modules outside the app ({sum(m['all'] is not None for m in mods)} with "
              f"`__all__`), {sum(m['app'] for m in inv['modules'])} in the app, {len(inv['private_modules'])} private.", ""]
    cmds = inv["commands"]
    lines += ["## Dialogs", "", f"{len(cmds)} command identifiers: "
              + ", ".join(f"{p} {n}" for p, n in sorted(Counter(c['plugin'] for c in cmds).items())) + ".",
              "Core by tier: " + ", ".join(f"{t} {n}" for t, n in sorted(Counter(c['tier'] or 'none' for c in cmds
                                                                               if c['plugin'] == 'pymetrix').items())) + ".", ""]
    sets = inv["settings"]
    lines += ["## Settings classes", "", f"{len(sets)} registered: "
              + ", ".join(f"{g} {n}" for g, n in Counter(s['group'] for s in sets).items()) + ".",
              "By tier: " + ", ".join(f"{t} {n}" for t, n in sorted(Counter(s['tier'] or 'none' for s in sets).items())) + ".", ""]
    ext = inv["extension"]
    lines += ["## Extension API", "", f"Version {ext['api']}; {len(ext['stable_modules'])} stable modules; {ext['names']} names "
              f"in `pymetrix.extension`, {len(ext['private_aliases'])} of them aliases of private objects.", ""]
    pj = inv["project"]
    lines += ["## Project format", "", f"Format version {pj['format_version']}; {pj['dialog_migrations']} dialog migrations, "
              f"{pj['call_migrations']} call migrations; {pj['dialogs_above_schema_1']} dialogs above schema 1.", ""]
    lines += ["## Deprecated", "", f"{len(inv['deprecated'])} callables still take a renamed argument.", ""]
    lines += ["## Changelog", "", "| Release | Removed | Breaking | Results change | Deprecations |", "| --- | --: | --: | --: | --: |"]
    lines += [f"| {r['release']} | {r['removed']} | {r['breaking']} | {r['results_change']} | {r['deprecations']} |" for r in inv["changelog"]]
    return "\n".join(lines) + "\n"


# -- the pin: names and signatures, which tests/test_public_surface_pin.py compares --------------------------------------

PIN = ROOT / "tests" / "fixtures" / "public_surface.txt"
PIN_CHANGES = ROOT / "tests" / "fixtures" / "public_surface_changes.json"
_SIMPLE = (type(None), bool, int, float, str)


def _default(value: Any) -> str:
    """A default as the pin writes it: literals as themselves, anything else as ``...`` (its repr can carry an
    address, or change with the library that makes it)."""
    if isinstance(value, _SIMPLE) or (isinstance(value, tuple) and all(isinstance(v, _SIMPLE) for v in value)):
        return repr(value)
    return "..."


def _signature(obj: Any) -> str:
    """Parameters by name, kind and default, without annotations (which carry help text and print differently from one
    Python to the next)."""
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return "(?)"
    parts: list[str] = []
    marked = False
    for p in sig.parameters.values():
        if p.kind is p.KEYWORD_ONLY and not marked:
            parts.append("*")
            marked = True
        if p.kind is p.VAR_POSITIONAL:
            marked = True
            parts.append(f"*{p.name}")
        elif p.kind is p.VAR_KEYWORD:
            parts.append(f"**{p.name}")
        else:
            parts.append(p.name if p.default is p.empty else f"{p.name}={_default(p.default)}")
        if p.kind is p.POSITIONAL_ONLY and (p is list(sig.parameters.values())[-1] or
                                            list(sig.parameters.values())[list(sig.parameters).index(p.name) + 1].kind
                                            is not p.POSITIONAL_ONLY):
            parts.append("/")
    return f"({', '.join(parts)})"


def _members(cls: type) -> list[tuple[str, str, Any]]:
    """A class's public methods and properties, its own and those it inherits from pymetrix's classes, as written in
    their bodies: not the generic verbs pymetrix attaches to result types (``to_frame``, ``coefficients``,
    pymetrix.views and pymetrix.results), which a plugin's views can attach to a core class too."""
    out: dict[str, tuple[str, Any]] = {}
    for klass in reversed(cls.__mro__):
        if not (getattr(klass, "__module__", "") or "").startswith("pymetrix"):
            continue
        for name, value in vars(klass).items():
            if name.startswith("_"):
                continue
            fn = value.fget if isinstance(value, property) else getattr(value, "__func__", value)
            if not (getattr(inspect.unwrap(fn), "__qualname__", "") or "").startswith(f"{klass.__qualname__}."):
                continue  # attached from outside the class body
            if isinstance(value, property):
                out[name] = ("property", None)
            elif isinstance(value, classmethod):
                out[name] = ("classmethod", value.__func__)
            elif isinstance(value, staticmethod):
                out[name] = ("staticmethod", value.__func__)
            elif inspect.isfunction(value):
                out[name] = ("method", value)
    return [(name, kind, fn) for name, (kind, fn) in sorted(out.items())]


def pin_lines() -> list[str]:
    """One line per public name (``pymetrix`` and each public module's ``__all__``) and per public method of a public
    class: ``name kind signature``. A class's members are listed once, where it is first public."""
    import pymetrix
    from pymetrix._public import PUBLIC_MODULES

    lazy = {n for group in (pymetrix._MACRO, pymetrix._SEASONAL, pymetrix._FINANCE) for n in group}
    lines: list[str] = []
    seen: set[int] = set()
    for module_name in ("pymetrix", *PUBLIC_MODULES):
        module = importlib.import_module(module_name)
        for name in sorted(set(getattr(module, "__all__", ())) - (lazy if module_name == "pymetrix" else set())):
            obj = getattr(module, name, None)
            where = f"{module_name}.{name}"
            home = obj.__name__ if inspect.ismodule(obj) else str(getattr(obj, "__module__", "") or "")
            if obj is None or home.startswith("pymetrix_"):
                continue  # a plugin's, handed on when it is installed: its own surface
            if home and home != "pymetrix" and not home.startswith("pymetrix.") and not isinstance(obj, _SIMPLE):
                lines.append(f"{where} other")  # another library's (a type alias): by name only, as its type's name
                # changes from one Python to the next (UnionType, Union)
                continue
            if inspect.ismodule(obj):
                lines.append(f"{where} module")
            elif isinstance(obj, type) and issubclass(obj, (BaseException, enum.Enum)):
                lines.append(f"{where} {'exception' if issubclass(obj, BaseException) else 'enum'}")  # by name only:
                # their signatures differ from one Python to the next
            elif isinstance(obj, type):
                lines.append(f"{where} class {_signature(obj)}")
                if id(obj) in seen:
                    continue
                seen.add(id(obj))
                for member, kind, fn in _members(obj):
                    lines.append(f"{where}.{member} {kind}" + ("" if fn is None else f" {_signature(fn)}"))
            elif callable(obj):
                lines.append(f"{where} function {_signature(obj)}")
            else:
                lines.append(f"{where} {type(obj).__name__}")
    return lines


def pin_changes(old: list[str], new: list[str]) -> list[str]:
    """The names removed, or whose kind or signature changed, from ``old`` to ``new`` (additions need no entry)."""
    before = {line.split(" ", 1)[0]: line for line in old}
    after = {line.split(" ", 1)[0]: line for line in new}
    return sorted(name for name, line in before.items() if after.get(name) != line)


def write_pin() -> list[str]:
    """Write the pin, and add the names it removes or changes to the changes file under "Unreleased" (each needs a
    CHANGELOG entry in that release's section; the release moves them under its version, as it does the CHANGELOG's)."""
    new = pin_lines()
    old = PIN.read_text(encoding="utf-8").splitlines() if PIN.exists() else []
    changed = pin_changes(old, new) if old else []
    log = json.loads(PIN_CHANGES.read_text(encoding="utf-8")) if PIN_CHANGES.exists() else {}
    if changed:
        log["Unreleased"] = sorted(set(log.get("Unreleased", [])) | set(changed))
    PIN.write_text("\n".join(new) + "\n", encoding="utf-8")
    PIN_CHANGES.write_text(json.dumps(log, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return changed



# -- the extension API's pin, per minor version (tests/test_extension_api.py) --------------------------------------

EXTENSION_PIN = ROOT / "tests" / "fixtures" / "extension_api.json"


def _parameters(obj: Any) -> list[str] | str:
    """A callable's parameters as the extension pin keeps them: ``name`` (required), ``name=`` (with a default),
    ``*name``, ``**name``, and ``*`` before keyword-only ones; ``"value"`` for anything not callable."""
    if typing.get_origin(obj) is not None:
        return "type alias"  # tuple[str, Any] and the like: their signatures differ between Pythons
    if not callable(obj) or (isinstance(obj, type) and issubclass(obj, (BaseException, enum.Enum))):
        return "value" if not callable(obj) else "class"
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return "class" if isinstance(obj, type) else "callable"
    out: list[str] = []
    for p in sig.parameters.values():
        if p.kind is p.KEYWORD_ONLY and "*" not in out and not any(x.startswith("*") for x in out):
            out.append("*")
        if p.kind is p.VAR_POSITIONAL:
            out.append(f"*{p.name}")
        elif p.kind is p.VAR_KEYWORD:
            out.append(f"**{p.name}")
        else:
            out.append(p.name + ("" if p.default is p.empty else "="))
    return out


def extension_pin() -> dict[str, Any]:
    """The extension API as the pin keeps it for its current minor version: each supported name with its parameters,
    and the provisional names."""
    import pymetrix.extension as ext

    return {"supported": {n: _parameters(getattr(ext, n)) for n in sorted(ext.SUPPORTED)},
            "provisional": sorted(ext.PROVISIONAL)}


def write_extension_pin() -> str:
    """Write the current minor version's entry (the others stay as they were); returns the version."""
    from pymetrix.plugins import API

    pins = json.loads(EXTENSION_PIN.read_text(encoding="utf-8")) if EXTENSION_PIN.exists() else {}
    pins[API] = extension_pin()
    EXTENSION_PIN.write_text(json.dumps(pins, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return API


def compatible(old: list[str] | str, new: list[str] | str) -> str:
    """Why ``new`` parameters break a call written for ``old`` ones ("" when they do not): an argument removed,
    moved or made required, or a new one without a default."""
    if isinstance(old, str) or isinstance(new, str):
        return "" if old == new or (old == "class" and new != "value") else f"was {old}, now {new}"
    def by_position(params: list[str]) -> list[str]:
        out = []
        for p in params:
            if p.startswith("*"):
                break
            out.append(p.rstrip("="))
        return out

    names_old = {p.lstrip("*").rstrip("=") for p in old if p != "*"}
    names_new = {p.lstrip("*").rstrip("="): p for p in new if p != "*"}
    gone = sorted(n for n in names_old if n not in names_new)
    if gone:
        return f"{', '.join(gone)} removed"
    if by_position(new)[:len(by_position(old))] != by_position(old):
        return "the arguments by position moved"
    required_old = {p for p in old if not p.endswith("=") and not p.startswith("*")}
    added = sorted(p for n, p in names_new.items() if n not in names_old and not p.endswith("=") and not p.startswith("*"))
    if added:
        return f"{', '.join(added)} added without a default"
    made_required = sorted(n for n in names_old if f"{n}=" in old and n in names_new and n not in required_old
                           and not names_new[n].endswith("=") and not names_new[n].startswith("*"))
    return f"{', '.join(made_required)} lost its default" if made_required else ""


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    return value


if __name__ == "__main__":
    if "--pin" in sys.argv[1:]:  # after a deliberate change to the surface: rewrite the pin (tests/test_public_surface_pin.py)
        for name in write_pin():
            print(f"changed or removed: {name} (give it a CHANGELOG entry)")
        print(f"extension API {write_extension_pin()} pinned")
        sys.exit(0)
    inv = inventory()
    if "--json" in sys.argv[1:]:
        print(json.dumps(_jsonable(inv), indent=1))
    else:
        print(markdown(inv))
