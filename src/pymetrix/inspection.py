"""What this installation can do, and what a saved project needs, read without running anything.

    pymetrix.capabilities()                     # versions, the extension API, plugins and model families, as data
    pymetrix.inspect_project("forecast.pymx")   # the project's format, the plugins and steps it needs, what is missing

``capabilities()`` is for a client's integration layer: it checks the installed set against the range or the pinned
set it was tested with before it starts (docs/design/client-integration.md, Versions). Everything it returns is
plain data (strings, numbers, booleans, lists and mappings), so it can be written as JSON and compared.

``inspect_project(path)`` reads a project's manifest and its list of steps and nothing else: it does not replay a step,
read a dataset, open a saved result or reach a file or service outside the project, and leaves the file's bytes as they
were (rule R5). It names each step this installation cannot run and why: its plugin is missing or disabled, the step
was removed from pymetrix (with what replaces it), or it was saved by a newer version.
"""

from __future__ import annotations

import json
import platform
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .errors import SpecificationError
from ._maturity import maturity

__all__ = ["CAPABILITIES_SCHEMA", "EXCHANGE_FLAGS", "FAMILY_GROUPS", "REMOVED_STEPS", "capabilities", "inspect_project"]

CAPABILITIES_SCHEMA = 1  # the layout of capabilities() and inspect_project(): raised when a key is renamed or removed
# the registries whose entries are model and estimation families
FAMILY_GROUPS = ("methods", "systems", "models", "variances")
# what a family supports for two-way exchange (docs/design/model-exchange.md): a class declares those it supports in a
# class attribute ``exchange`` (a mapping of these names to True); a family that declares none is not supported for
# exchange, and capabilities() says so rather than guess
EXCHANGE_FLAGS = ("inspect", "edit", "refit", "fixed_parameters", "forecast")
# steps and calls removed from pymetrix, with the release that removed them and what to do instead
REMOVED_STEPS: Mapping[str, tuple[str, str]] = {
    "pymetrix:growth_at_risk": ("0.1.0a31", "refit with at_risk(data, outcome, regressors, horizons=...); its defaults changed"),
    "pymetrix:fit_growth_at_risk": ("0.1.0a31", "refit with Estimate → At risk… (the step pymetrix:fit_at_risk); its defaults changed"),
}


def _exchange(obj: Any) -> dict[str, bool]:
    declared = getattr(obj, "exchange", None)
    declared = declared if isinstance(declared, Mapping) else {}
    return {flag: bool(declared.get(flag, False)) for flag in EXCHANGE_FLAGS}


def _plugin_status(info: Any) -> str:
    from .plugins import _PROBLEMS, is_disabled

    if is_disabled(info.name):
        return "disabled"
    if _PROBLEMS.get(info.name):
        return "not loaded"
    if not info.supported:
        return "unsupported extension API"
    return "available" if info.problem is None else "missing libraries"


@maturity("beta")
def capabilities() -> dict[str, Any]:
    """This installation, as data: the pymetrix version, the extension API version and the major versions it
    supports, the Python version, every plugin found (its version, the extension API it was written for, whether it
    is first-party and its status, with the problem where it cannot be used), plugins that failed to load, the model
    and estimation families (each registered method, system, model and variance model: its plugin, whether it is
    available, and its exchange flags), the recorded calls (stable ID and schema version) and the project format.

    Exchange flags (``inspect``, ``edit``, ``refit``, ``fixed_parameters``, ``forecast``) are those a family
    declares; ``exchange`` is true only when it declares all of them. A family that declares none is not supported for
    exchange. Nothing is run or fitted: the plugins are loaded, as opening the app would."""
    from ._api import API_CALLS
    from ._version import __version__
    from .commands.project import FORMAT_VERSION
    from .plugins import API, FIRST_PARTY, SUPPORTED_APIS, load_all, load_problems, plugins, registry

    load_all()
    from . import calls as _calls  # noqa: F401 - the recorded calls register as their modules import

    found = []
    for info in plugins():
        status = _plugin_status(info)
        found.append({"name": info.name, "version": info.version, "api": info.api, "first_party": info.name in FIRST_PARTY,
                      "status": status, "problem": None if status == "available" else (info.problem or status)})
    families = []
    for group in FAMILY_GROUPS:
        for entry in registry(group).entries():
            flags = _exchange(entry.obj)
            families.append({"group": group, "name": entry.name, "id": entry.qualified, "label": entry.label, "kind": entry.kind,
                             "plugin": entry.plugin.name, "plugin_version": entry.plugin.version, "available": entry.available,
                             "problem": entry.problem, "exchange": all(flags.values()), "exchange_flags": flags})
    calls = {cid: spec.version for cid, spec in sorted(API_CALLS.items())}
    return {"schema": CAPABILITIES_SCHEMA, "pymetrix": __version__, "extension_api": API, "supported_api_majors": list(SUPPORTED_APIS),
            "python": platform.python_version(), "plugins": found, "plugin_problems": dict(load_problems()),
            "families": families, "calls": calls, "project_format": FORMAT_VERSION}


def _installed_plugins() -> dict[str, Any]:
    from .plugins import plugins

    return {info.name: info for info in plugins()}


def _step(index: int, entry: Mapping[str, Any], manifest: Mapping[str, Any]) -> dict[str, Any]:
    """One saved step: what it is, whether this installation can run it, and if not why and what to do."""
    from ._api import API_CALLS
    from .commands.project import _LEGACY_COMMANDS, _missing_step
    from .commands.registry import COMMAND_IDS, COMMANDS

    cid = entry.get("id") or entry.get("command") or ""
    version = int(entry.get("version", 1))
    out: dict[str, Any] = {"index": index, "id": cid, "version": version, "status": "ok", "message": "", "remediation": ""}
    if entry.get("dead"):
        out["needed"] = False
    if cid == "pymetrix:call":
        fields = entry.get("fields") or {}
        function, call_version = str(fields.get("function", "")), int(fields.get("version", 1))
        out.update({"call": function, "call_version": call_version})
        if function in REMOVED_STEPS:
            release, instead = REMOVED_STEPS[function]
            return {**out, "status": "removed", "message": f"{function} was removed in pymetrix {release}", "remediation": instead}
        spec = API_CALLS.get(function)
        if spec is not None and call_version > spec.version:
            return {**out, "status": "newer", "message": f"{function} was recorded by a newer {spec.plugin} (schema {call_version}; "
                    f"installed: {spec.version})", "remediation": f"upgrade {spec.plugin}"}
    elif cid in REMOVED_STEPS:
        release, instead = REMOVED_STEPS[cid]
        return {**out, "status": "removed", "message": f"the step {cid} was removed in pymetrix {release}", "remediation": instead}
    elif "id" in entry and cid in COMMAND_IDS:
        info = COMMAND_IDS[cid]
        installed = int(getattr(info.cls, "schema_version", 1))
        if version > installed:
            return {**out, "status": "newer", "message": f"{cid} was saved by a newer {info.plugin} (step schema {version}; "
                    f"installed: {installed})", "remediation": f"upgrade {info.plugin}"}
        if version < installed:
            out.update({"status": "migrated", "message": f"saved at step schema {version}; migrated to {installed} on opening"})
    elif "id" not in entry and _LEGACY_COMMANDS.get(cid, cid) in COMMANDS:
        return {**out, "plugin": COMMANDS[_LEGACY_COMMANDS.get(cid, cid)].plugin or "pymetrix"}
    owner = API_CALLS.get(out.get("call", "")) if cid == "pymetrix:call" else COMMAND_IDS.get(cid)
    if owner is not None:
        out["plugin"] = owner.plugin
    missing = _missing_step(dict(entry), dict(manifest))
    if missing is not None:
        status = "disabled plugin" if "disabled" in missing.reason else "missing plugin"
        remediation = missing.reason.partition(": ")[2] if ": " in missing.reason else ""
        out.update({"status": status, "message": missing.reason, "remediation": remediation, "plugin": missing.plugin_name or None})
    return out


@maturity("beta")
def inspect_project(path: str | Path, *, execute: bool = False) -> dict[str, Any]:
    """What the project at ``path`` needs and whether this installation can open it, read without running it.

    Returns plain data: the file (``path``, ``sha256``), the project ``format`` and whether this pymetrix can read it,
    who saved it (``saved_by``: the pymetrix version, when, and the build of the last save), the datasets it holds and
    the files it refers to outside itself, the ``plugins`` it needs (each with the version it was saved with, the
    version installed or None, and its status), each step (``steps``: its stable ID and schema version, for a recorded
    call the function, and its status: ``ok``, ``migrated``, ``missing plugin``, ``disabled plugin``, ``removed`` or
    ``newer``, with a message and what to do), the saved results (whether this build would reuse them or compute them
    again), the ``problems`` in words, and ``ok`` when nothing stops it opening as saved.

    Only the archive's manifest and step list are read: no step is run, no dataset or saved result is read, nothing
    outside the project is reached and the file is not changed. ``execute`` must be False: to run the steps, open the
    project (``pymetrix.commands.load_project``)."""
    import hashlib

    from ._archive import open_archive
    from ._version import __version__
    from .commands.project import FORMAT_VERSION, _build

    if execute:
        raise SpecificationError("inspect_project never runs a project's steps; to run them, open it with load_project(path)")
    path = Path(path)
    if not path.is_file():
        from .errors import NotFoundError

        raise NotFoundError(f"no project file {path}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with open_archive(path) as z:
        names = set(z.namelist())
        if "manifest.json" not in names:
            raise SpecificationError(f"{path.name} is not a pymetrix project (no manifest.json)")
        manifest = json.loads(z.read("manifest.json"))
        commands = json.loads(z.read("commands.json")) if "commands.json" in names else []
    fmt = int(manifest.get("format_version", 1))
    readable = fmt <= FORMAT_VERSION
    saves = manifest.get("save_log") or []
    last = saves[-1] if saves else {}
    saved_by = {"pymetrix": manifest.get("package_version"), "saved": manifest.get("saved"),
                "build": {k: last.get(k) for k in ("commit", "dirty", "note") if k in last} or None}
    problems: list[str] = []
    if not readable:
        problems.append(f"{path.name} was saved by a newer pymetrix ({manifest.get('package_version', '?')}, project format {fmt}; "
                        f"this one reads up to {FORMAT_VERSION}): upgrade pymetrix to open it")

    from .plugins import installed_version, is_disabled

    present = _installed_plugins()
    steps = [_step(i, entry, manifest) for i, entry in enumerate(commands)] if readable else []
    wanted = dict(manifest.get("plugins") or {})
    for s in steps:  # the plugins that provide its steps now (a step can move to a plugin, as the DSGE layer did)
        if s.get("plugin"):
            wanted.setdefault(s["plugin"], "")
    needed = []
    for name, version in wanted.items():
        info = present.get(name)
        now = info.version if info is not None else (installed_version(name.replace("-", "_")) if name != "pymetrix" else __version__)
        if name == "pymetrix":
            now = __version__
        status = "disabled" if is_disabled(name) else ("installed" if now else "missing")
        needed.append({"name": name, "saved_version": version or None, "installed_version": now, "status": status,
                       "same_version": bool(now) and now == version})
    for s in steps:
        if s["status"] not in ("ok", "migrated"):
            problems.append(f"step {s['index']} ({s.get('call') or s['id']}): {s['message']}" + (f"; {s['remediation']}" if s["remediation"] else ""))
    cache = manifest.get("cache") or {}
    saved_results = {"count": len(cache.get("steps") or {}), "opened": len(manifest.get("opened") or {})}
    if cache:
        reusable = cache.get("package_version") == __version__ and cache.get("build") == _build()
        saved_results["reused"] = reusable
        saved_results["why"] = ("saved by this build: reused when this user saved them" if reusable else
                                f"saved by another build (pymetrix {cache.get('package_version')}): computed again on opening, never unpickled")
    references = {name: {k: v for k, v in dict(ref).items() if k in ("path", "format", "fingerprint", "sha256")}
                  for name, ref in dict(manifest.get("references") or {}).items()}
    return {"schema": CAPABILITIES_SCHEMA, "path": str(path), "sha256": digest, "format": fmt, "readable": readable,
            "saved_by": saved_by, "installed": __version__, "datasets": list(manifest.get("datasets") or []),
            "references": references, "sources": sorted(dict(manifest.get("sources") or {})),
            "plugins": needed, "steps": steps, "saved_results": saved_results, "problems": problems,
            "ok": readable and not problems}
