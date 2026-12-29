"""Every deprecated name, with the version it goes in (docs/design/beta-plan.md, section 5, decisions 9 and 10).

tests/fixtures/deprecations.json lists each one: the release that deprecated it (``since``; "Unreleased" until the
release names it), the release that removes it (``removal``) and what to use instead. The test fails

- when a deprecation is found that is not listed: an argument renamed with ``renamed_arguments``, an attribute kept
  with ``deprecated_alias``, or a new place that warns ``DeprecationWarning`` (list it, and the CHANGELOG's Deprecated
  section names it with its removal version);
- when a listed name no longer warns (it was removed: take it off the list, keeping its migrations);
- when pymetrix reaches a name's removal version with the name still there;
- when a removal version breaks the policy: the 0.1.0a23 renames go in 0.1.0b1 (decision 10); anything deprecated
  later stays until the next minor version, 0.2, at the earliest (decision 9).

Removing a name never removes its migration: projects and recorded calls that use it keep opening (decision 11).
The first-party plugins are experimental, outside this list."""

from __future__ import annotations

import ast
import importlib
import inspect
import json
import re
from pathlib import Path

import numpy as np
import pytest
from packaging.version import Version

import pymetrix
from pymetrix._public import PUBLIC_MODULES
from pymetrix.results import deprecated_alias

ROOT = Path(__file__).resolve().parents[1]
LISTED = json.loads((ROOT / "tests" / "fixtures" / "deprecations.json").read_text(encoding="utf-8"))


def _found() -> dict[str, str]:
    """The renamed arguments (``name(old=)``) and kept attributes (``Class.old``) on the public surface."""
    seen: set[int] = set()
    out: dict[str, str] = {}

    def visit(where: str, obj: object) -> None:
        if id(obj) in seen:
            return
        seen.add(id(obj))
        renamed = getattr(obj, "__renamed__", None)
        if isinstance(renamed, dict):
            for old, new in renamed.items():
                out[f"{where}({old}=)"] = f"{new if isinstance(new, str) else new[0]}="
        if isinstance(obj, type) and (obj.__module__ or "").startswith("pymetrix."):
            for old, new in (getattr(obj.__init__, "__renamed__", None) or {}).items():  # a settings class's fields
                out[f"{where}({old}=)"] = f"{new if isinstance(new, str) else new[0]}="
            for name in dir(obj):
                value = inspect.getattr_static(obj, name, None)
                if isinstance(value, deprecated_alias):
                    out[f"{where}.{name}"] = f".{value.new}"
                elif not name.startswith("_") and callable(value) and getattr(value, "__renamed__", None):
                    visit(f"{where}.{name}", value)

    for module_name in ("pymetrix", *PUBLIC_MODULES):
        module = importlib.import_module(module_name)
        for name in getattr(module, "__all__", ()):
            obj = getattr(module, name, None)
            if obj is not None and not (getattr(obj, "__module__", "") or "").startswith("pymetrix_"):
                visit(f"{module_name}.{name}", obj)
    # the tests run by name (``data.test("cips", draws=...)``) take their options as keywords, whether or not the class
    # is in an __all__: pymetrix.stats imports them all
    from pymetrix.plugins import registry

    for entry in registry("tests").entries():
        if (entry.obj.__module__ or "").startswith("pymetrix."):
            visit(f"pymetrix.stats.{entry.obj.__name__}", entry.obj)
    return out


def _plain_test_result():
    from pymetrix.dml import DoubleMLSensitivity

    return DoubleMLSensitivity.__new__(DoubleMLSensitivity)


# the deprecations no scan finds, each with a call that warns while it stays
BY_HAND = {
    "pymetrix.simulation.Bootstrap": lambda: pymetrix.simulation.Bootstrap,
    "pymetrix.DoubleMLSensitivity.level": lambda: object.__setattr__(r := _plain_test_result(), "alpha", 0.05) or r.level,
    "pymetrix.Matrix.__pow__ (a square matrix to a whole power)": lambda: pymetrix.Matrix(np.eye(2)) ** 2,
    "pymetrix.errors.PlannedError": lambda: type("Mine", (pymetrix.errors.PlannedError,), {}),
    "arguments by position after a function's lead": lambda: pymetrix.diebold_mariano(
        np.linspace(-1, 1, 40), np.linspace(1, -1, 40) ** 3, 2),
}

# where pymetrix warns DeprecationWarning or FutureWarning: a module here either holds a deprecation listed by hand
# or is a mechanism the scan covers (renamed_arguments, deprecated_alias, renamed parameters, positional arguments)
SITES = {"_api.py", "_positional.py", "results.py", "estimation/params.py", "simulation.py", "dml.py", "matrix.py",
         "errors.py"}


def test_every_deprecated_name_is_listed():
    found = _found()
    listed = {name for name in LISTED if name not in BY_HAND}
    assert set(found) - listed == set(), (
        "deprecated but not in tests/fixtures/deprecations.json (add each, with since, removal and use, and a "
        f"CHANGELOG entry under Deprecated): {sorted(set(found) - listed)}")
    assert listed - set(found) == set(), (
        f"listed but no longer deprecated (removed? take them off the list, keeping their migrations): "
        f"{sorted(listed - set(found))}")
    wrong = {name: (LISTED[name]["use"], use) for name, use in found.items() if LISTED[name]["use"] != use}
    assert not wrong, f"the replacement differs from the list: {wrong}"


@pytest.mark.parametrize("name", sorted(BY_HAND))
def test_a_deprecation_listed_by_hand_still_warns(name):
    assert name in LISTED
    with pytest.warns(DeprecationWarning):
        BY_HAND[name]()


def test_nothing_outlives_its_removal_version():
    now = Version(pymetrix.__version__)
    due = sorted(name for name, entry in LISTED.items() if now >= Version(entry["removal"]))
    assert not due, (f"pymetrix {now} removes these (keep their migrations; the CHANGELOG lists them under Removed): "
                     f"{due}")


def test_each_removal_version_follows_the_policy():
    wrong = []
    for name, entry in LISTED.items():
        since, removal = entry["since"], Version(entry["removal"])
        if since == "0.1.0a23":
            if removal != Version("0.1.0b1"):
                wrong.append(f"{name}: the 0.1.0a23 renames go in 0.1.0b1 (decision 10)")
        elif since != "Unreleased" and Version(since) >= Version("0.1.0a23"):
            wrong.append(f"{name}: since {since}, which is neither 0.1.0a23 nor before it")
        elif removal < Version("0.2"):
            wrong.append(f"{name}: deprecated in 0.1, it stays until 0.2 at least (decision 9)")
    assert not wrong, "\n".join(wrong)


def test_every_place_that_warns_deprecation_is_known():
    src = ROOT / "src" / "pymetrix"
    places = set()
    for path in src.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) == "warn" and any(
                    isinstance(a, ast.Name) and a.id in ("DeprecationWarning", "FutureWarning")
                    for a in [*node.args, *(k.value for k in node.keywords)]):
                places.add(path.relative_to(src).as_posix())
    assert places - SITES == set(), (
        f"a new deprecation in {sorted(places - SITES)}: list it in tests/fixtures/deprecations.json (and BY_HAND "
        "here, with a call that warns), then add its module to SITES")
    assert SITES - places == set(), f"no longer warns: {sorted(SITES - places)}"


def test_each_entry_names_its_replacement():
    assert all(entry.keys() == {"since", "removal", "use"} and entry["use"] for entry in LISTED.values())


def test_the_release_script_finds_where_each_name_due_is_kept():
    """scripts/deprecations.py lists what the first beta removes and where (docs/releasing.md, the first beta)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("deprecations", ROOT / "scripts" / "deprecations.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    due = {name: entry for name, entry in script.due("0.1.0b1").items() if name not in BY_HAND}
    assert len(due) == sum(entry["removal"] == "0.1.0b1" for entry in LISTED.values()) - 2
    kept = "\n".join(script.places(due))
    missing = sorted(old for old in {script._old(name)[0] for name in due} if not re.search(rf"\b{old}\b", kept))
    assert not missing, f"no renamed_arguments or deprecated_alias found for {missing}"
    entry = script.changelog(script.due("0.1.0b1"), "0.1.0b1")
    assert "`alpha=` as `coverage=`" in entry and "`simulation.Bootstrap`" in entry
