"""pymetrix.capabilities() and pymetrix.inspect_project(): the installed set, and what a saved project needs, read
without running anything (issue #21)."""

import json
import shutil
import zipfile
from pathlib import Path

import pytest

import pymetrix
from pymetrix.errors import SpecificationError

PROJECT = Path(__file__).parent / "fixtures" / "projects" / "macro_a25.pymx"


def test_capabilities_are_plain_data_about_this_installation():
    from pymetrix.plugins import API

    caps = pymetrix.capabilities()
    assert json.loads(json.dumps(caps)) == caps  # machine-readable: JSON as it is
    assert caps["pymetrix"] == pymetrix.__version__ and caps["extension_api"] == API and caps["schema"] == 1
    core = next(p for p in caps["plugins"] if p["name"] == "pymetrix")
    assert core["status"] == "available" and core["first_party"] and core["problem"] is None
    ols = next(f for f in caps["families"] if f["id"] == "pymetrix:ols" and f["group"] == "methods")
    assert ols["available"] and ols["exchange"] is False and set(ols["exchange_flags"]) == {"inspect", "edit", "refit", "fixed_parameters", "forecast"}
    assert {f["group"] for f in caps["families"]} >= {"methods", "systems", "models"}
    assert caps["calls"]["pymetrix:forecast_store.compare"] >= 1 and caps["project_format"] >= 2


def test_a_family_declares_its_exchange_support(monkeypatch):
    from pymetrix.plugins import registry

    entry = registry("methods").find("ols")
    monkeypatch.setattr(entry.obj, "exchange", {"inspect": True, "edit": True, "refit": True, "fixed_parameters": True,
                                                "forecast": True}, raising=False)
    ols = next(f for f in pymetrix.capabilities()["families"] if f["id"] == "pymetrix:ols" and f["group"] == "methods")
    assert ols["exchange"] is True


def _copy_with_steps(tmp_path, extra_steps, plugins=None):
    """The a25 fixture with ``extra_steps`` added to its steps (and ``plugins`` to its manifest)."""
    path = tmp_path / "project.pymx"
    with zipfile.ZipFile(PROJECT) as old, zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as new:
        for item in old.infolist():
            data = old.read(item.filename)
            if item.filename == "commands.json":
                data = json.dumps(json.loads(data) + extra_steps).encode()
            elif item.filename == "manifest.json" and plugins:
                manifest = json.loads(data)
                manifest["plugins"] = {**manifest.get("plugins", {}), **plugins}
                data = json.dumps(manifest).encode()
            new.writestr(item, data)
    return path


def _call(function, version=1):
    return {"id": "pymetrix:call", "version": 2, "command": "Call",
            "fields": {"function": function, "version": version, "receiver": None, "arguments": {}, "output": "x", "source": "script"}}


def test_inspection_names_what_is_missing_without_running_or_changing_anything(tmp_path, monkeypatch):
    import pymetrix.commands.project as project

    def refuse(*args, **kwargs):
        raise AssertionError("inspection ran the project")

    monkeypatch.setattr(project, "_replay", refuse)
    steps = [_call("pymetrix:growth_at_risk"),
             {"id": "mixedfreq:fit_imaginary", "version": 1, "command": "FitImaginary", "fields": {}},
             _call("pymetrix:forecast_store.compare", version=99)]
    path = _copy_with_steps(tmp_path, steps, plugins={"pymetrix-mixedfreq": "0.1.0a1"})
    before = path.read_bytes()
    report = pymetrix.inspect_project(path)
    assert path.read_bytes() == before  # the file is as it was
    assert json.loads(json.dumps(report)) == report
    assert report["readable"] and report["format"] == 2 and not report["ok"]
    statuses = [s["status"] for s in report["steps"]]
    assert statuses[-3] == "removed" and "at_risk" in report["steps"][-3]["remediation"]
    assert "0.1.0a31" in report["steps"][-3]["message"]
    assert statuses[-2] in ("missing plugin", "disabled plugin") and "pymetrix-mixedfreq" in report["steps"][-2]["message"]
    assert statuses[-1] == "newer" and "upgrade pymetrix" in report["steps"][-1]["remediation"]
    assert len(report["problems"]) == 3 and "growth_at_risk" in report["problems"][0]
    assert {p["name"] for p in report["plugins"]} >= {"pymetrix-mixedfreq"}
    assert report["saved_by"]["pymetrix"] and report["sha256"]


def test_the_fixture_opens_as_saved_where_its_plugin_is_installed(tmp_path):
    from pymetrix.plugins import is_disabled

    path = tmp_path / "copy.pymx"
    shutil.copy(PROJECT, path)
    report = pymetrix.inspect_project(path)
    macro = next(p for p in report["plugins"] if p["name"] == "pymetrix-macro")
    if macro["status"] == "installed" and not is_disabled("pymetrix-macro"):
        assert report["ok"] and all(s["status"] in ("ok", "migrated") for s in report["steps"])
    else:
        assert not report["ok"] and any("pymetrix-macro" in p for p in report["problems"])
    assert report["saved_results"]["count"] == 0 or report["saved_results"]["reused"] is False  # another build's: computed again


def test_inspection_never_executes_and_refuses_what_is_not_a_project(tmp_path):
    with pytest.raises(SpecificationError, match="never runs"):
        pymetrix.inspect_project(PROJECT, execute=True)
    other = tmp_path / "x.pymx"
    with zipfile.ZipFile(other, "w") as z:
        z.writestr("readme.txt", "hello")
    with pytest.raises(SpecificationError, match="not a pymetrix project"):
        pymetrix.inspect_project(other)
