"""scripts/check_plugin_versions.py: a first-party plugin whose code changed since its last release tag, still under
that release's version, is reported (issue #21: a plugin's version is how a client tells which build it has)."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def _script():
    spec = importlib.util.spec_from_file_location("check_plugin_versions", ROOT / "scripts" / "check_plugin_versions.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false",
                    "-c", "tag.gpgsign=false", *args], cwd=root, check=True, capture_output=True)


def _plugin(root: Path, name: str, version: str, floor: str = "0.1.0a30") -> Path:
    module = name.replace("-", "_")
    folder = root / "packages" / name
    (folder / "src" / module).mkdir(parents=True, exist_ok=True)
    (folder / "tests").mkdir(exist_ok=True)
    (folder / "pyproject.toml").write_text(f'[project]\nname = "{name}"\ndependencies = ["pymetrix>={floor}"]\n', encoding="utf-8")
    (folder / "src" / module / "_version.py").write_text(f'__version__ = "{version}"\n', encoding="utf-8")
    (folder / "src" / module / "__init__.py").write_text("x = 1\n", encoding="utf-8")
    (folder / "tests" / "test_it.py").write_text("def test_it():\n    pass\n", encoding="utf-8")
    return folder


def test_each_kind_of_change_since_a_release_tag(tmp_path):
    script = _script()
    _git(tmp_path, "init", "-q")
    for name in ("pymetrix-code", "pymetrix-floor", "pymetrix-bumped", "pymetrix-tests", "pymetrix-new"):
        _plugin(tmp_path, name, "0.1.0a4")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "release")
    assert not script.have_tags(tmp_path)  # a clone without tags: nothing to compare
    for name in ("pymetrix-code", "pymetrix-floor", "pymetrix-bumped", "pymetrix-tests"):
        _git(tmp_path, "tag", f"{name}-v0.1.0a3")  # an older tag first: the newest one is compared
        _git(tmp_path, "tag", f"{name}-v0.1.0a4")
    assert script.have_tags(tmp_path)
    (tmp_path / "packages/pymetrix-code/src/pymetrix_code/__init__.py").write_text("x = 2\n", encoding="utf-8")
    _plugin(tmp_path, "pymetrix-floor", "0.1.0a4", floor="0.1.0a31")
    _plugin(tmp_path, "pymetrix-bumped", "0.1.0a5")
    (tmp_path / "packages/pymetrix-bumped/src/pymetrix_bumped/__init__.py").write_text("x = 3\n", encoding="utf-8")
    (tmp_path / "packages/pymetrix-tests/tests/test_it.py").write_text("def test_other():\n    pass\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "after the release")
    rows = {r["plugin"]: r for r in script.report(tmp_path)}
    assert {name: r["status"] for name, r in rows.items()} == {
        "pymetrix-code": "needs a new version", "pymetrix-floor": "requirements changed", "pymetrix-bumped": "new version",
        "pymetrix-tests": "unchanged", "pymetrix-new": "never released"}
    code = rows["pymetrix-code"]
    assert code["last_tag"] == "pymetrix-code-v0.1.0a4" and code["version"] == code["tag_version"] == "0.1.0a4"
    assert code["files"] == ["packages/pymetrix-code/src/pymetrix_code/__init__.py"]
    assert [c.split(" ", 1)[1] for c in code["commits"]] == ["after the release"]
    assert rows["pymetrix-floor"]["files"] == ["packages/pymetrix-floor/pyproject.toml"]


def test_this_checkout_in_report_mode():
    """The plugins in packages/ against their release tags, as the report the owner reads before a release; skipped in
    a clone without the tags (CI's shallow checkout)."""
    script = _script()
    try:
        tagged = script.have_tags()
    except subprocess.CalledProcessError:
        pytest.skip("not a git checkout")
    if not tagged:
        pytest.skip("no release tags in this clone (git fetch --tags)")
    rows = script.report()
    assert sorted(r["plugin"] for r in rows) == sorted(p.name for p in (ROOT / "packages").iterdir() if (p / "pyproject.toml").is_file())
    for r in rows:
        assert r["status"] in ("needs a new version", "requirements changed", "new version", "unchanged", "never released"), r
        if r["status"] == "needs a new version":
            assert r["version"] == r["tag_version"] and any("/src/" in f for f in r["files"]) and r["commits"], r
    assert script.main([]) == 0  # report mode never fails
