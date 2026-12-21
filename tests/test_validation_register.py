"""The validation register (docs/reference/validation-register.csv and .md, scripts/make_validation_register.py): every
public estimator is checked against something outside pymetrix in a test marked ``@pytest.mark.reference(...)``, or
says why not in the script's ``NO_REFERENCE``; and the register written in docs is the one the markers give."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("make_validation_register", ROOT / "scripts" / "make_validation_register.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def rows(script):
    return script.register()


def test_the_register_is_up_to_date(script, rows):
    folder = ROOT / "docs" / "reference"
    stale = "is out of date: run python scripts/make_validation_register.py"
    assert (folder / "validation-register.csv").read_text(encoding="utf-8") == script.as_csv(rows), f"the CSV {stale}"
    assert (folder / "validation-register.md").read_text(encoding="utf-8") == script.as_markdown(rows), f"the table {stale}"
    assert "reference/validation-register.md" in (ROOT / "docs" / "validation.md").read_text(encoding="utf-8")


@pytest.mark.macro  # the register names the DSGE layer's estimators
def test_every_public_estimator_has_a_reference_or_says_why_not(script, rows, capsys):
    import pymetrix

    estimators = script.public_estimators()
    checked = {r["estimator"] for r in rows if r["test"]}
    missing = [name for name in estimators if name not in checked and name not in script.NO_REFERENCE]
    assert not missing, (f"{missing}: mark a test that checks each against an outside reference with "
                         "@pytest.mark.reference(...), or add it to NO_REFERENCE in scripts/make_validation_register.py "
                         "with the reason")
    # the allow-list only shrinks: an estimator that gains a reference leaves it, and every entry is a public estimator
    assert not set(script.NO_REFERENCE) & checked, sorted(set(script.NO_REFERENCE) & checked)
    assert set(script.NO_REFERENCE) <= set(estimators), sorted(set(script.NO_REFERENCE) - set(estimators))
    assert all(reason.strip() for reason in script.NO_REFERENCE.values())
    assert set(script.NOT_ESTIMATORS) <= set(pymetrix.__all__), sorted(set(script.NOT_ESTIMATORS) - set(pymetrix.__all__))
    with capsys.disabled():
        covered = len([n for n in estimators if n in checked])
        print(f"\nvalidation register: {len(rows) - len(script.NO_REFERENCE)} checks; {covered} of {len(estimators)} public "
              f"estimators checked against an outside reference, {len(script.NO_REFERENCE)} without (NO_REFERENCE)")


def _public(name: str) -> bool:
    """A name in ``pymetrix.__all__``, a public method of one of its classes written with the class
    (``Dataset.fill_edge_cross``), or a first-party plugin's public name, written with its package
    (``pymetrix_text.tone``): in the package's ``__all__`` where the plugin is installed."""
    import importlib

    import pymetrix

    if name in pymetrix.__all__:
        return True
    package, _, attr = name.partition(".")
    if package in pymetrix.__all__ and isinstance(getattr(pymetrix, package), type):
        return not attr.startswith("_") and callable(getattr(getattr(pymetrix, package), attr, None))
    if not attr or not (ROOT / "packages" / package.replace("_", "-") / "src" / package).is_dir():
        return False
    if importlib.util.find_spec(package) is None:
        return True  # the plugin is not installed here: its own tests (and this check) run where it is
    return attr in getattr(importlib.import_module(package), "__all__", ())


@pytest.mark.macro  # the register names the DSGE layer's estimators
def test_markers_name_public_names_and_say_what_they_compare(script, rows):
    for r in rows:
        if r["test"]:
            assert _public(r["estimator"]), f"{r['test']}: {r['estimator']!r} is not a public name"
            assert r["reference"] and r["what"] and r["tolerance"], r["test"]
            assert r["reference"] != "none", r["test"]


def test_the_marker_is_registered_and_changes_nothing():
    """The marker is declared (pyproject.toml), so pytest does not warn; it carries data and no behaviour."""
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"reference(*estimators, ref, what, tol)' in text
    mark = pytest.mark.reference("OLS", ref="statsmodels OLS", what="coefficients", tol="default")

    @mark
    def f():
        return 1

    assert f() == 1 and f.pytestmark[0].name == "reference" and f.pytestmark[0].args == ("OLS",)
