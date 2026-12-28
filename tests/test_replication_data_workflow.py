"""The weekly replication-data workflow (.github/workflows/replication-data.yml) and its fetcher
(examples/replications/fetch_data.py), tested offline: the entries are exactly the gallery's notebooks that fetch
their data, each with its test; a source that cannot be reached is reported and its tests skip, while a pinned file
that comes back different fails; and the workflow runs weekly and by hand, reads the repository only, uses no
secrets, caches by the sources' files and runs the entries' tests. Nothing here touches the network."""

from __future__ import annotations

import importlib.util
import re
import sys
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "replication-data.yml"
FOLDER = ROOT / "examples" / "replications"


@pytest.fixture(scope="module")
def fetch_data():
    spec = importlib.util.spec_from_file_location("replication_fetch_data", FOLDER / "fetch_data.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclass looks its module up
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return module


def test_the_entries_are_the_notebooks_that_fetch(fetch_data):
    pytest.importorskip("nbformat")  # the notebook builder imports it; the no-extras job has no nbformat
    sys.path.insert(0, str(FOLDER))
    try:
        builder = importlib.import_module("make_notebooks")
    finally:
        sys.path.remove(str(FOLDER))
    fetching = sorted(name for name, nb in builder.NOTEBOOKS.items() if nb["network"])
    entries = fetch_data._entries()
    assert sorted(e.notebook for e in entries.values()) == fetching
    for entry in entries.values():
        assert (ROOT / entry.test).is_file() and entry.source and entry.pinned


def _fake(fetch_data, monkeypatch, behaviour):
    entry = fetch_data.Entry("nb", "tests/test_x.py", "somewhere", "the file", behaviour, lambda: False)
    monkeypatch.setattr(fetch_data, "_entries", lambda: {"x": entry})
    monkeypatch.setattr(fetch_data, "WAIT", 0.0)


def test_an_unreachable_source_is_reported_not_failed(fetch_data, monkeypatch):
    calls = []

    def down():
        calls.append(1)
        raise urllib.error.URLError("the site is down")

    _fake(fetch_data, monkeypatch, down)
    rows, failed = fetch_data.run([])
    assert not failed and rows[0][1] == "unavailable" and "the site is down" in rows[0][2]
    assert len(calls) == fetch_data.ATTEMPTS  # tried again before giving up
    assert "**unavailable** (its tests skip)" in fetch_data.report(rows)


def test_a_source_that_comes_back_is_fetched(fetch_data, monkeypatch):
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise ConnectionError("dropped")

    _fake(fetch_data, monkeypatch, flaky)
    rows, failed = fetch_data.run([])
    assert rows == [("x", "fetched", "")] and not failed


def test_a_changed_pinned_file_fails(fetch_data, monkeypatch, tmp_path):
    def changed():
        raise ValueError("https://example/x.csv is not the file this replication was checked with (its SHA-256 differs)")

    _fake(fetch_data, monkeypatch, changed)
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))
    assert fetch_data.main([]) == 1
    assert "**checksum failure** (an error)" in (tmp_path / "summary.md").read_text(encoding="utf-8")


def test_the_workflow():
    text = WORKFLOW.read_text(encoding="utf-8")
    cron = re.search(r'cron: "(\d+) (\d+) \* \* 1"', text)
    assert cron and cron.group(1) != "0" and cron.group(2) != "8" and "workflow_dispatch:" in text  # Mondays, off-hour
    assert re.search(r"^permissions:\n  contents: read\n", text, re.M)
    assert "secrets." not in text and "git push" not in text and "gh " not in text
    assert "actions/cache/restore@" in text and "actions/cache/save@" in text and "hashFiles(" in text
    for module in ("fetch_data", "cran", "stata_press", "greene", "jae", "haldane_mcmahon", "hansen_mcmahon_prat"):
        assert f"examples/replications/{module}.py" in text  # a source or pin changed: the cache key changes
    assert "python examples/replications/fetch_data.py\n" in text and "fetch_data.py --tests" in text
    assert "--run-slow" in text and "-p no:xdist" in text
