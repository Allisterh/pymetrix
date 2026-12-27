"""scripts/public_surface.py, the inventory of the public surface behind research/road-to-beta.md: each part measures
what it says, so the audit's counts can be made again, and the script can grow into a test that pins the beta's
surface (docs/design/beta-plan.md)."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def surface():
    spec = importlib.util.spec_from_file_location("public_surface", ROOT / "scripts" / "public_surface.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_top_level_is_all_of_pymetrix_all(surface):
    import pymetrix

    top = surface.top_level()
    lazy = {n for names in top["lazy"].values() for n in names}
    names = [r["name"] for r in top["names"]]
    assert set(names) == set(pymetrix.__all__) - lazy
    assert set(top["shadowed"]) <= set(vars(pymetrix))
    by_name = {r["name"]: r for r in top["names"]}
    assert by_name["OLS"]["kind"] == "class" and by_name["OLS"]["tier"] == pymetrix.OLS.maturity
    assert by_name["ols"]["kind"] == "function" and by_name["ols"]["tier"] == ""
    assert by_name["FittedVAR"]["result"] and not by_name["VAR"]["result"]
    assert by_name["toolkit"]["kind"] == "module"


def test_modules_are_read_from_the_source(surface):
    from pymetrix.extension import STABLE

    mods = {m["module"]: m for m in surface.modules()}
    assert {m for m, row in mods.items() if row["stable"]} == set(STABLE)
    assert not any(part.startswith("_") for m in mods for part in m.split(".")[1:])
    assert mods["pymetrix.errors"]["all"] == len(importlib.import_module("pymetrix.errors").__all__)
    assert mods["pymetrix.ui"]["app"] and not mods["pymetrix.data"]["app"]
    assert "pymetrix._api" in surface.private_modules()


def test_commands_carry_their_stable_identifiers(surface):
    rows = surface.commands()
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)) and all(re.fullmatch(r"[a-z][a-z0-9_]*:[a-z][a-z0-9_]*", i) for i in ids)
    fit = next(r for r in rows if r["id"] == "pymetrix:fit_equation")
    assert fit["plugin"] == "pymetrix" and fit["schema"] >= 1 and fit["tier"] in ("stable", "beta", "experimental", "")


def test_the_extension_api_and_its_private_aliases(surface):
    from pymetrix import extension
    from pymetrix.plugins import API

    ext = surface.extension()
    assert ext["api"] == API and ext["stable_modules"] == list(extension.STABLE)
    assert set(ext["private_aliases"]) <= set(extension.__all__)
    assert "eviews_statements" in ext["private_aliases"]  # pymetrix.models.eviews._statements
    assert "register" not in ext["private_aliases"]  # pymetrix.plugins.register


def test_deprecated_callables_are_found_by_their_renames(surface):
    rows = {r["where"]: r["renamed"] for r in surface.deprecated()}
    assert "alpha" in rows["pymetrix.estimation.fitted.FittedEquation.forecast"]


def test_imports_are_read_from_python_notebooks_and_markdown(surface):
    text = "x = 1\nfrom pymetrix.stats import a, b as c\n  from pymetrix import (\n  D,\n  E)\nfrom pymetrix.io import scan\n\nprint(1)"
    assert surface._imports_in_text(text) == [("pymetrix.stats", "a"), ("pymetrix.stats", "b"), ("pymetrix", "D"),
                                              ("pymetrix", "E"), ("pymetrix.io", "scan")]
    code = "import pymetrix.io\nfrom pymetrix.models.eviews import _parse\nfrom pandas import DataFrame\n"
    assert surface._imports_in_python(code, "x.py") == [("pymetrix.io", ""), ("pymetrix.models.eviews", "_parse")]
    found = surface.imports()
    assert "pymetrix-finance" in found["plugins"]
    assert all(row["stable"] for mods in found["plugins"].values() for row in mods.values())  # tests/test_plugin_imports.py


def test_the_changelog_is_counted_per_release(surface, tmp_path):
    log = tmp_path / "CHANGELOG.md"
    log.write_text("# Changelog\n\n## 0.1.0a3: c\n\n### Removed (breaking)\n\n- **a** gone.\n- **b** gone.\n\n### Changed\n\n"
                   "- **c (results change).** x\n- **d** a `DeprecationWarning` names the new one.\n\n"
                   "## 0.1.0a2: b\n\n### Fixed\n\n- **e** (breaking): f\n\n## 0.1.0a1: a\n\n- **g**\n", encoding="utf-8")
    rows = surface.changelog(log, releases=2)
    assert rows == [{"release": "0.1.0a3", "removed": 2, "results_change": 1, "breaking": 0, "deprecations": 1},
                    {"release": "0.1.0a2", "removed": 0, "results_change": 0, "breaking": 1, "deprecations": 0}]
    assert surface.changelog()[0]["release"] == re.search(r"^## (0\.1\.0a\d+)", (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), re.M)[1]
