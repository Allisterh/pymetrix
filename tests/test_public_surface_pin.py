"""The public surface is pinned (docs/design/beta-plan.md, item 9): every public name (``pymetrix`` and each public
module's ``__all__``, pymetrix._public) and every public method of a public class, with its kind and its parameters
(names, kinds, simple defaults), in tests/fixtures/public_surface.txt, written by ``scripts/public_surface.py``.

A change to the surface is deliberate: run ``python scripts/public_surface.py --pin`` to rewrite the pin. A name it
removes, or whose parameters change, is added to tests/fixtures/public_surface_changes.json under "Unreleased", and
the CHANGELOG's section for that release must mention it (an addition needs no entry here). At a release, its
"Unreleased" list moves under the version, as the CHANGELOG's entries do (docs/releasing.md)."""

from __future__ import annotations

import difflib
import importlib.util
import json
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


def test_the_public_surface_is_the_pinned_one(surface):
    pinned = surface.PIN.read_text(encoding="utf-8").splitlines()
    now = surface.pin_lines()
    if now != pinned:
        diff = list(difflib.unified_diff(pinned, now, "pinned", "now", lineterm="", n=0))
        shown = "\n".join(line for line in diff if not line.startswith("@@"))[:6000]
        pytest.fail("the public surface differs from tests/fixtures/public_surface.txt. If the change is meant, run "
                    "python scripts/public_surface.py --pin and give each name it reports a CHANGELOG entry:\n" + shown)


def _section(changelog: str, release: str) -> str:
    """The CHANGELOG's section for ``release`` ("Unreleased" or a version), up to the next release's heading."""
    heading = r"## Unreleased\b" if release == "Unreleased" else rf"## {re.escape(release)}\b"
    found = re.search(rf"^{heading}.*?(?=^## |\Z)", changelog, re.M | re.S)
    assert found, f"the CHANGELOG has no section for {release}"
    return found.group(0)


def _mentions(name: str) -> list[str]:
    """How the CHANGELOG may name a pinned name: in full, without ``pymetrix.``, as ``Class.member``, or, for a
    module's function or class, by its own name."""
    parts = name.split(".")
    out = [name, name.removeprefix("pymetrix.")]
    if parts[-2][:1].isupper():  # a class's member
        out.append(f"{parts[-2]}.{parts[-1]}")
    else:
        out.append(parts[-1])
    return out


def test_each_removed_or_changed_name_has_a_changelog_entry(surface):
    changes = json.loads(surface.PIN_CHANGES.read_text(encoding="utf-8"))
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    missing = []
    for release, names in changes.items():
        text = _section(changelog, release)
        missing += [f"{release}: {n}" for n in names
                    if not any(re.search(rf"(?<![\w.]){re.escape(m)}(?![\w])", text) for m in _mentions(n))]
    assert not missing, "name these in the CHANGELOG's section for their release:\n" + "\n".join(missing)


def test_the_pin_reads_signatures_without_annotations(surface):
    def f(data, span=None, *names, method: str = "ols", weights=(1, 2), cov={"a": 1}, **opts):  # noqa: B006
        return data

    assert surface._signature(f) == "(data, span=None, *names, method='ols', weights=(1, 2), cov=..., **opts)"
    assert surface.pin_changes(["a.f function (x)", "a.g function (y)", "a.h function (z)"],
                               ["a.f function (x, y=1)", "a.h function (z)", "a.k function ()"]) == ["a.f", "a.g"]
