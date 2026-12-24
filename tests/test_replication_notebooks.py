"""The replication gallery's notebooks (examples/replications/*.ipynb) run from start to finish, offline, and are the
ones examples/replications/make_notebooks.py writes. Those that fetch data which may not be kept in the repository
(metadata replication.network) are only checked to be written by it; each replication's numbers are asserted in
tests/test_replication_<name>.py."""

import json
import sys
from pathlib import Path

import pytest

FOLDER = Path(__file__).resolve().parents[1] / "examples" / "replications"
NOTEBOOKS = sorted(FOLDER.glob("*.ipynb"))


def _code(notebook: Path) -> list[str]:
    return ["".join(c["source"]) for c in json.loads(notebook.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]


def test_there_are_notebooks():
    assert len(NOTEBOOKS) >= 8


@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda p: p.stem)
def test_the_notebook_runs(notebook, monkeypatch):
    meta = json.loads(notebook.read_text(encoding="utf-8"))["metadata"]
    if meta.get("replication", {}).get("network"):
        pytest.skip("fetches its data from the network")
    pytest.importorskip("pymetrix_finance") if "pymetrix_finance" in "".join(_code(notebook)) else None
    monkeypatch.chdir(FOLDER)
    monkeypatch.syspath_prepend(str(FOLDER))
    sys.modules.pop("gallery", None)
    ns: dict = {"__name__": "__main__"}
    for i, source in enumerate(_code(notebook)):
        try:
            exec(compile(source, f"{notebook.name}[{i}]", "exec"), ns)  # noqa: S102 - our own example
        except Exception as exc:  # pragma: no cover - shows which cell failed
            raise AssertionError(f"{notebook.name}, cell {i} failed: {exc}\n{source}") from exc


def test_the_notebooks_are_the_builders():
    """Each notebook's cells are the ones make_notebooks.py writes (edit the builder, then run it)."""
    nbformat = pytest.importorskip("nbformat")
    del nbformat
    monkeypatch_path = str(FOLDER)
    sys.path.insert(0, monkeypatch_path)
    try:
        import importlib

        builder = importlib.import_module("make_notebooks")
    finally:
        sys.path.remove(monkeypatch_path)
    assert sorted(builder.NOTEBOOKS) == [p.stem for p in NOTEBOOKS]
    for notebook in NOTEBOOKS:
        written = [("md" if c["cell_type"] == "markdown" else "code", "".join(c["source"]))
                   for c in json.loads(notebook.read_text(encoding="utf-8"))["cells"]]
        assert written == [(k, s) for k, s in builder.NOTEBOOKS[notebook.stem]["cells"]], notebook.name
