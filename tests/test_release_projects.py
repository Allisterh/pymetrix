"""A project saved by each release opens in this one with the same results (docs/design/beta-plan.md, decision 11,
section 7 and item 12).

tests/fixtures/projects/release_<version>.pymx is a core project saved by that release from PyPI, and its .json the
numbers it gave then (tests/fixtures/projects/make_release.py makes both; docs/releasing.md adds one per release). Each
is opened here, its steps replayed, and its numbers compared. A result that changes on purpose is a CHANGELOG entry under
"Results that change": record the new value in the .json's "changed" (``{"key": {"since": version, "value": ...}}``),
keeping the release's own numbers as they were."""

from __future__ import annotations

import dataclasses

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from pymetrix.commands import load_project, save_project

FIXTURES = Path(__file__).parent / "fixtures" / "projects"
RELEASES = sorted(FIXTURES.glob("release_*.json"))


def _maker():
    spec = importlib.util.spec_from_file_location("make_release", FIXTURES / "make_release.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _expected(saved: dict) -> dict:
    out = dict(saved["results"])
    for key, change in saved.get("changed", {}).items():
        out[key] = change["value"]
    return out


def _compare(got: dict, expected: dict, where: str) -> None:
    assert got.keys() == expected.keys(), where
    assert got["steps"] == expected["steps"], f"{where}: the steps replayed differ"
    for key, value in expected.items():
        if key == "steps":
            continue
        if isinstance(value, dict):
            assert got[key].keys() == value.keys(), f"{where}, {key}: the names differ"
            got_values, values = list(got[key].values()), list(value.values())
        else:
            got_values, values = got[key], value
        np.testing.assert_allclose(got_values, values, rtol=1e-6, atol=1e-9, err_msg=f"{where}, {key}")


def test_there_is_a_project_from_the_latest_release():
    assert any(path.stem == "release_0.1.0a31" for path in RELEASES)
    for path in RELEASES:
        assert path.with_suffix(".pymx").exists(), path.name


@pytest.mark.parametrize("path", RELEASES, ids=[p.stem for p in RELEASES])
def test_a_releases_project_opens_with_the_same_results(path, tmp_path):
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert path.stem == f"release_{saved['version']}"
    numbers = _maker().numbers
    session = load_project(path.with_suffix(".pymx"), trust=True)  # its typed code is ours
    _compare(numbers(session), _expected(saved), path.stem)
    # the steps as quick ones: a slow runner can take EXPENSIVE seconds over a step as it opens, and the project saved
    # again would then be reopened (Manual) with that step deferred rather than computed
    session.history[:] = [dataclasses.replace(r, seconds=0.0) for r in session.history]
    save_project(session, tmp_path / "again.pymx")  # and it saves again, in this release's format, and reopens
    _compare(numbers(load_project(tmp_path / "again.pymx", trust=True)), _expected(saved), f"{path.stem}, saved again")
