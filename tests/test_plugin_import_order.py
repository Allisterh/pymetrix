"""What pymetrix's own modules register is pymetrix's, whichever plugin imported them first.

pymetrix-fiscal and pymetrix-ha import their modules inside ``with plugin_context(PLUGIN):``; when one of them was
imported before pymetrix's commands (``import pymetrix_fiscal`` as a script's first line), every core command imported
under the block was registered as the plugin's: ``FitEquation.command_id`` was ``'fiscal:fit_equation'``, and a
project saved from that process said it needed the plugin and could not be opened where it was missing. The app and
the test suite load pymetrix first, so only a fresh process shows it: each check here runs in one.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

PLUGINS = ("pymetrix_fiscal", "pymetrix_ha", "pymetrix_finance", "pymetrix_eviews", "pymetrix_seasonal", "pymetrix_labbook",
           "pymetrix_guide", "pymetrix_assistant", "pymetrix_r", "pymetrix_timeseriesdesk", "pymetrix_official_stats",
           "pymetrix_text", "pymetrix_mixedfreq")

# imports the first-party plugins (and their app modules) after whatever came first, then lists what is registered
SNAPSHOT = textwrap.dedent("""
    import importlib, json, sys, warnings
    warnings.simplefilter("ignore")
    first = sys.argv[1:]
    try:
        for name in first:
            importlib.import_module(name)
    except ImportError as exc:  # an optional dependency the plugin needs is missing here
        print(json.dumps({"skipped": str(exc)}))
        raise SystemExit(0)
    import pymetrix, pymetrix.calls, pymetrix.commands
    for name in %r:
        for module in (name, name + ".app"):
            try:
                importlib.import_module(module)
            except ImportError:
                pass
    from pymetrix import help, plugins
    from pymetrix._api import API_CALLS
    from pymetrix.commands.registry import COMMAND_IDS
    print(json.dumps({
        "commands": {c: [i.cls.__module__ + "." + i.cls.__qualname__, i.plugin] for c, i in COMMAND_IDS.items()},
        "calls": {c: [s.function.__module__ + "." + s.function.__qualname__, s.plugin] for c, s in API_CALLS.items()},
        "entries": {g + "/" + e.qualified: e.plugin.name for g in plugins.GROUPS for e in plugins.registry(g)._entries.values()},
        "topics": help._TOPIC_PLUGINS,
        "core_topics_of_plugins": sorted(i for i, p in help._TOPIC_PLUGINS.items() if p and help._is_core_topic(i)),
    }))
""") % (PLUGINS,)


def _run(code: str, *args: str, cwd: Path | None = None) -> str:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p), "QT_QPA_PLATFORM": "offscreen"}
    done = subprocess.run([sys.executable, "-c", code, *args], capture_output=True, text=True, env=env, cwd=cwd, timeout=600)
    assert done.returncode == 0, done.stderr[-3000:]
    return done.stdout.strip().splitlines()[-1]


@pytest.fixture(scope="module")
def core_first() -> dict:
    return json.loads(_run(SNAPSHOT))


def _core(module_and_name: str) -> bool:
    return module_and_name == "pymetrix" or module_and_name.startswith("pymetrix.")


def test_core_first_ids_are_pymetrix_s(core_first):
    for cid, (where, plugin) in core_first["commands"].items():
        if _core(where):
            assert cid.startswith("pymetrix:") and plugin == "pymetrix", (cid, where, plugin)
    for cid, (where, plugin) in core_first["calls"].items():
        if _core(where):
            assert cid.startswith("pymetrix:") and plugin == "pymetrix", (cid, where, plugin)
    # pymetrix's help topics, some added by modules a plugin imports lazily, are not counted as a plugin's
    assert core_first["core_topics_of_plugins"] == []


@pytest.mark.parametrize("first", PLUGINS)
def test_a_plugin_imported_first_changes_no_id(first, core_first):
    """Every ID (and every registration's plugin) is what it is when pymetrix loads first: pymetrix's own commands and
    calls in pymetrix's namespace, and the plugins' as they always were."""
    found = json.loads(_run(SNAPSHOT, first))
    if "skipped" in found:
        pytest.skip(f"{first} cannot be imported here: {found['skipped']}")
    for key in ("commands", "calls", "entries", "topics"):
        moved = {k: (core_first[key].get(k), found[key].get(k)) for k in set(core_first[key]) | set(found[key])
                 if core_first[key].get(k) != found[key].get(k)}
        assert not moved, f"{key} differ when {first} is imported first: {dict(list(sorted(moved.items()))[:5])}"


PLUGIN_FIRST_SAVE = textwrap.dedent("""
    import sys
    import pymetrix_fiscal  # first, before any of pymetrix's commands
    from pymetrix.commands import FitEquation, LoadExample, Session, save_project
    assert FitEquation.command_id == "pymetrix:fit_equation", FitEquation.command_id
    s = Session()
    s.run(LoadExample())
    s.run(FitEquation("c ~ y", name="fit"))
    save_project(s, sys.argv[1])
    open(sys.argv[2], "w").write(s.script())
    print("saved")
""")

CORE_FIRST_OPEN = textwrap.dedent("""
    import json, sys, zipfile
    from pymetrix.commands import load_project
    with zipfile.ZipFile(sys.argv[1]) as z:
        manifest, steps = json.loads(z.read("manifest.json")), json.loads(z.read("commands.json"))
    assert list(manifest["plugins"]) == ["pymetrix"], manifest["plugins"]
    assert [s["id"] for s in steps] == ["pymetrix:load_example", "pymetrix:fit_equation"], steps
    s = load_project(sys.argv[1], trust=True)
    # a step that took EXPENSIVE seconds or more when saved (the first fit of a cold process on a slow runner can) is
    # deferred on opening in Manual mode rather than run: compute it, as the user would
    s.compute()
    assert "fit" in s.objects and s.history[-1].ok, [(r.ok, r.deferred, r.error, r.seconds) for r in s.history]
    space = {}
    exec(open(sys.argv[2]).read(), space)  # the session's script runs where the plugin is not imported
    assert "fit" in space
    print("opened")
""")


def test_a_project_saved_with_a_plugin_imported_first_opens_without_it(tmp_path):
    pytest.importorskip("pymetrix_fiscal")
    project, script = tmp_path / "saved.pymx", tmp_path / "saved.py"
    assert _run(PLUGIN_FIRST_SAVE, str(project), str(script), cwd=tmp_path) == "saved"
    assert "pymetrix_fiscal" not in script.read_text()
    assert _run(CORE_FIRST_OPEN, str(project), str(script), cwd=tmp_path) == "opened"


def test_registrations_in_a_plugin_context_stay_the_plugin_s():
    """The context still decides for the plugin's own code: a registration made in the block (of an instance of one
    of pymetrix's types too), and a module of pymetrix's already imported does not change that."""
    from pymetrix import plugins
    from pymetrix.commands.registry import COMMAND_IDS, COMMANDS, Command, command
    from pymetrix.plugins import PluginInfo, plugin_context

    info = PluginInfo("pymetrix-ordercheck", "0.1")
    try:
        with plugin_context(info):
            assert plugins.current_plugin().name == "pymetrix-ordercheck"

            @command(None)
            class OrderCheckStep(Command):
                def run(self, session):  # pragma: no cover - never run
                    return None

            plugins.register("report_notes", object(), name="ordercheck_note")
            import pymetrix.commands  # noqa: F401  (already imported: nothing re-registers)
        assert OrderCheckStep.command_id == "ordercheck:order_check_step"
        assert COMMAND_IDS["ordercheck:order_check_step"].plugin == "pymetrix-ordercheck"
        assert plugins.registry("report_notes").find("ordercheck_note").plugin.name == "pymetrix-ordercheck"
    finally:
        COMMAND_IDS.pop("ordercheck:order_check_step", None)
        COMMANDS.pop("OrderCheckStep", None)
        plugins.registry("report_notes")._entries.pop("ordercheck:ordercheck_note", None)
