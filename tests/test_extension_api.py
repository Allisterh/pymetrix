"""The extension API's promise to plugins (docs/design/beta-plan.md, decision 12 and item 10).

- Its names are supported or provisional (``pymetrix.extension.SUPPORTED`` and ``PROVISIONAL``). A supported name is
  only added to within major 1: never removed, renamed, made provisional, or changed so that a call written for an
  earlier minor version breaks (an argument removed, moved or made required, or a new one without a default). A
  provisional one may change in a minor version of pymetrix, with a CHANGELOG entry.
- tests/fixtures/extension_api.json keeps each minor version's names and parameters, as
  ``python scripts/public_surface.py --pin`` writes the current one. A new minor version (``pymetrix.plugins.API``)
  adds an entry, and every earlier entry's supported names must still be supported and compatible.
- A private definition behind a public alias says so where it is defined (``# public as pymetrix.extension.name``),
  so whoever changes it knows a plugin depends on it.
- The first-party plugins declare ``pymetrix>=<floor>,<0.2`` (decision 13), so a breaking 0.2 cannot install under
  them."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import json
import re
import tomllib
from pathlib import Path

import pytest

import pymetrix.extension as ext
from pymetrix.plugins import API

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def surface():
    spec = importlib.util.spec_from_file_location("public_surface", ROOT / "scripts" / "public_surface.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_each_name_is_supported_or_provisional():
    assert ext.SUPPORTED | ext.PROVISIONAL == set(ext.__all__) and not ext.SUPPORTED & ext.PROVISIONAL
    assert {"api", "register", "PluginInfo", "maturity", "positional", "figure_views"} <= ext.SUPPORTED
    assert {"dialog_values", "mcmc_chain", "eviews_statements"} <= ext.PROVISIONAL


def test_the_current_minor_version_is_pinned(surface):
    pins = json.loads(surface.EXTENSION_PIN.read_text(encoding="utf-8"))
    assert pins.get(API) == surface.extension_pin(), (
        f"the extension API {API} differs from its pin in tests/fixtures/extension_api.json: if it is meant (an "
        "addition, or a change to a provisional name), run python scripts/public_surface.py --pin; a new name raises "
        "the minor version (pymetrix.plugins.API)")


def test_every_earlier_minor_versions_supported_names_still_work(surface):
    pins = json.loads(surface.EXTENSION_PIN.read_text(encoding="utf-8"))
    now = surface.extension_pin()["supported"]
    broken = []
    for version, pin in pins.items():
        for name, params in pin["supported"].items():
            if name not in now:
                broken.append(f"{version}: {name} is no longer supported")
            elif why := surface.compatible(params, now[name]):
                broken.append(f"{version}: {name}: {why}")
    assert not broken, "a supported name only gains (a new major version may break):\n" + "\n".join(broken)


def test_compatible_says_what_breaks_a_call(surface):
    assert surface.compatible(["data", "span="], ["data", "span=", "*", "seed="]) == ""
    assert surface.compatible(["data", "span="], ["data"]) == "span removed"
    assert surface.compatible(["data", "span="], ["span=", "data"]) == "the arguments by position moved"
    assert surface.compatible(["data"], ["data", "span"]) == "span added without a default"
    assert surface.compatible(["data", "span="], ["data", "span"]) == "span lost its default"
    assert surface.compatible("value", ["x"]) == "was value, now ['x']"


def _private(module: str, attr: str) -> bool:
    return attr.startswith("_") or any(part.startswith("_") for part in module.split(".")[1:])


def test_a_private_definition_names_its_public_alias():
    missing = []
    for alias, (module, attr) in ext._PUBLIC.items():
        if not _private(module, attr):
            continue
        obj = getattr(importlib.import_module(module), attr)
        try:
            path = Path(inspect.getsourcefile(inspect.unwrap(obj)))
        except TypeError:  # a constant, or a wrapper with no source of its own: its module's
            path = Path(importlib.import_module(module).__file__)
        if f"# public as pymetrix.extension.{alias} " not in path.read_text(encoding="utf-8"):
            missing.append(f"{module}.{attr}: add '# public as pymetrix.extension.{alias} (...)' above it")
    assert not missing, "\n".join(missing)


def test_the_plugins_declare_a_floor_and_a_ceiling():
    wrong = []
    for project in sorted((ROOT / "packages").glob("*/pyproject.toml")):
        deps = tomllib.loads(project.read_text(encoding="utf-8"))["project"]["dependencies"]
        spec = next((d for d in deps if re.match(r"pymetrix\s*[<>=!~]", d)), "")
        if not re.fullmatch(r"pymetrix>=\S+,<0\.2", spec.split(";")[0].strip()):
            wrong.append(f"{project.parent.name}: {spec!r}")
    assert not wrong, "declare pymetrix>=<floor>,<0.2:\n" + "\n".join(wrong)
