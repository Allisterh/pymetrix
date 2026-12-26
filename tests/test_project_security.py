"""Opening a project: steps that write files never run on opening, saved results are used only when this user saved
them, the code approved is the code run, and archives are checked before they are read."""

import ast
import dataclasses
import inspect
import json
import pickle
import re
import textwrap
import warnings
import zipfile

import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from pymetrix import Dataset
from pymetrix import _archive
from pymetrix.commands import ExportReport, FitEquation, RunCode, Session, load_project, save_project
from pymetrix.commands import project as project_module
from pymetrix.commands.project import project_code
from pymetrix.commands.session import written_files
from pymetrix.errors import SpecificationError
from pymetrix.trust import code_fingerprint, forget


def _data():
    idx = pd.period_range("2000Q1", periods=40, freq="Q", name="time")
    rng = np.random.default_rng(1)
    x = rng.normal(size=40)
    return Dataset.from_frame(pd.DataFrame({"y": 0.5 + 2 * x + rng.normal(size=40), "x": x}, index=idx))


def _quiet_load(path, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return load_project(path, **kwargs)


def _rewrite(path, out, change, compression=zipfile.ZIP_DEFLATED):
    """A copy of the project at ``path`` with ``change(name, bytes) -> bytes`` applied to each member."""
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(out, "w", compression=compression) as dst:
        for item in src.infolist():
            dst.writestr(item.filename, change(item.filename, src.read(item)))
    return out


def _forget_everything(path):
    """As if received from someone else: nothing about it is remembered here."""
    with zipfile.ZipFile(path) as z:
        manifest = json.loads(z.read("manifest.json"))
        commands = json.loads(z.read("commands.json"))
    forget(code_fingerprint(project_module._code_steps(commands)))
    if "cache" in manifest:
        forget(manifest["cache"]["fingerprint"])
    from pymetrix.trust import _read, _write

    _write({k: v for k, v in _read().items() if "files its exports write" not in v.get("project", "")})


@pytest.fixture
def exported(tmp_path):
    """A project whose last step exported a report to a file outside it."""
    s = Session()
    s.objects["data"] = _data()
    s.run(FitEquation("y ~ x", name="fit"))
    report = tmp_path / "out" / "report.md"
    report.parent.mkdir()
    s.run(ExportReport("fit", path=str(report)))
    assert report.exists()
    report.unlink()
    return save_project(s, tmp_path / "exported.pymx"), report


def test_an_export_step_is_not_run_on_opening_and_stays_pending(exported):
    path, report = exported
    s = _quiet_load(path)
    assert not report.exists()
    held = s.held()
    assert [type(r.command).__name__ for r in held] == ["ExportReport"]
    assert held[0].deferred and not held[0].ok and "not run on opening: it writes report.md" in held[0].note
    assert "fit" in s.objects  # the steps that compute ran
    assert s.compute() == [] and not report.exists()  # Compute leaves it: only run_held writes
    # saved again, still kept, still not run on opening
    again = save_project(s, path.with_name("again.pymx"))
    assert _quiet_load(again).held() and not report.exists()


def test_running_a_held_export_writes_it(exported, tmp_path):
    path, report = exported
    s = _quiet_load(path)
    assert s.trusted_destinations  # saved here: run where it says
    done = s.run_held(s.held()[0])
    assert done.ok and report.exists() and not s.held()
    elsewhere = _quiet_load(path)
    target = tmp_path / "chosen.md"
    elsewhere.run_held(elsewhere.held()[0], str(target))
    assert target.exists() and elsewhere.history[-1].command.path == str(target)
    with pytest.raises(SpecificationError, match="not one held"):
        elsewhere.run_held(0)


def test_a_shared_projects_exports_are_not_trusted_destinations(exported):
    path, _ = exported
    _forget_everything(path)
    assert not _quiet_load(path).trusted_destinations


def test_a_recorded_figure_save_is_held_too(tmp_path):
    pytest.importorskip("matplotlib")
    from pymetrix.commands import SaveFigure

    s = Session()
    s.objects["data"] = _data()
    s.run(FitEquation("y ~ x", name="fit"))
    figure = tmp_path / "fit.png"
    s.run(SaveFigure("fit", path=str(figure)))
    assert figure.exists()
    figure.unlink()
    s.run(SaveFigure("fit", path=str(tmp_path / "call.png")).to_call())  # a recorded API call: figure_of(fit).save(...)
    assert type(s.history[-1].command).__name__ == "Call"
    (tmp_path / "call.png").unlink()
    reopened = _quiet_load(save_project(s, tmp_path / "fig.pymx"))
    assert not figure.exists() and not (tmp_path / "call.png").exists()
    assert [type(r.command).__name__ for r in reopened.held()] == ["SaveFigure", "Call"]


def _dump_csv(data, *, path: str) -> str:
    """A plugin's export, as a recorded call: the data written to ``path``."""
    data.frame.to_csv(path)
    return path


def test_a_plugins_writing_call_registered_through_the_extension_api_is_held(tmp_path, monkeypatch):
    """``register_writing_call`` (extension API 1.23): a plugin's call that writes a file is held on opening, run to
    the file it names or another, as the core's own exports are."""
    from pymetrix import calls
    from pymetrix.extension import api, make_call, Ref, register_writing_call

    monkeypatch.setattr(calls, "WRITING_CALLS", dict(calls.WRITING_CALLS))  # this test's registration only
    monkeypatch.setitem(calls.API_CALLS, "testplugin:dump_csv", None)  # (replaced by @api below; removed after)
    api("testplugin:dump_csv")(_dump_csv)
    out = tmp_path / "dump.csv"
    step = make_call("testplugin:dump_csv", data=Ref("data"), path=str(out))
    assert written_files(step) == ()  # not registered yet: an ordinary call
    register_writing_call("testplugin:dump_csv", "path")
    register_writing_call("testplugin:dump_csv", "path")  # again, the same: nothing changes
    assert written_files(step) == (str(out),) and written_files(step.with_destination("b.csv")) == ("b.csv",)
    s = Session()
    s.objects["data"] = _data()
    s.run(step)
    assert out.exists()
    out.unlink()
    reopened = _quiet_load(save_project(s, tmp_path / "dump.pymx"))
    assert [type(r.command).__name__ for r in reopened.held()] == ["Call"] and not out.exists()
    assert "dump.csv" in reopened.held()[0].note
    elsewhere = tmp_path / "elsewhere.csv"
    reopened.run_held(reopened.held()[0], str(elsewhere))
    assert elsewhere.exists() and not out.exists()
    with pytest.raises(SpecificationError, match="registered as writing to 'path'"):
        register_writing_call("testplugin:dump_csv", "$receiver")
    for bad in (("dump_csv", "path"), ("testplugin:dump_csv ", "path"), ("testplugin:other", "the file"),
                ("testplugin:other", "")):
        with pytest.raises(SpecificationError):
            register_writing_call(*bad)


def test_the_session_refuses_a_writing_step_while_opening(exported):
    _, report = exported
    s = Session()
    s.objects["data"] = _data()
    s.run(FitEquation("y ~ x", name="fit"))
    s._opening = True
    with pytest.raises(SpecificationError, match="writes report.md"):
        s.run(ExportReport("fit", path=str(report)))
    assert not report.exists()


def _slow_project(tmp_path):
    s = Session()
    s.objects["data"] = _data()
    s.run(FitEquation("y ~ x", name="slow"))
    s.history[0] = dataclasses.replace(s.history[0], seconds=project_module.EXPENSIVE + 1)
    object.__setattr__(s["slow"], "marker", "saved")  # only a restored result has it
    s.run(RunCode("z = 1", source="editor"))  # typed code: the project needs trust
    return save_project(s, tmp_path / "slow.pymx")


def test_trusting_the_code_does_not_admit_someone_elses_saved_results(tmp_path, monkeypatch):
    path = _slow_project(tmp_path)
    assert getattr(_quiet_load(path)["slow"], "marker", None) == "saved"  # saved here: restored
    _forget_everything(path)
    loads = []
    monkeypatch.setattr(pickle, "loads", lambda *a, **k: loads.append(a) or pytest.fail("unpickled a shared result"))
    opened = _quiet_load(path, trust=True, approved=project_code(path).fingerprint)
    assert loads == [] and opened["z"] == 1
    assert getattr(opened.objects.get("slow"), "marker", None) is None  # computed again, or waiting to be
    with zipfile.ZipFile(path) as z:
        fingerprint = json.loads(z.read("manifest.json"))["cache"]["fingerprint"]
    from pymetrix.trust import is_trusted

    assert not is_trusted(fingerprint)  # approving the code did not trust the results
    assert getattr(_quiet_load(path, trust=False).objects.get("slow"), "marker", None) is None


def test_the_code_approved_is_the_code_run(tmp_path):
    path = _slow_project(tmp_path)
    _forget_everything(path)
    shown = project_code(path)
    assert shown.needs_trust

    def change(name, blob):
        if name != "commands.json":
            return blob
        commands = json.loads(blob)
        for e in commands:
            if e.get("command") == "RunCode":
                e["fields"]["code"] = "z = 2"
        return json.dumps(commands).encode()

    swapped = _rewrite(path, tmp_path / "swapped.pymx", change)
    with pytest.raises(SpecificationError, match="not the code that was read"):
        load_project(swapped, trust=True, approved=shown.fingerprint)
    assert _quiet_load(path, trust=True, approved=shown.fingerprint)["z"] == 1


def test_archives_with_too_many_files_or_too_much_data_are_refused(tmp_path, monkeypatch):
    s = Session()
    s.objects["data"] = _data()
    path = save_project(s, tmp_path / "plain.pymx")
    monkeypatch.setattr(_archive, "MAX_MEMBERS", 2)
    with pytest.raises(SpecificationError, match="files, more than the 2"):
        project_code(path)
    with pytest.raises(SpecificationError, match="files, more than the 2"):
        load_project(path)
    monkeypatch.setattr(_archive, "MAX_MEMBERS", 20_000)
    monkeypatch.setattr(_archive, "MAX_MEMBER_SIZE", 100)
    with pytest.raises(SpecificationError, match="would unpack to"):
        load_project(path)
    monkeypatch.setattr(_archive, "MAX_MEMBER_SIZE", 2 * 1024**3)
    monkeypatch.setattr(_archive, "MAX_TOTAL_SIZE", 200)
    with pytest.raises(SpecificationError, match="more than 200 bytes in all"):
        load_project(path)
    monkeypatch.setattr(_archive, "MAX_TOTAL_SIZE", 4 * 1024**3)
    bomb = tmp_path / "bomb.pymx"
    monkeypatch.setattr(_archive, "RATIO_FROM", 1024)
    # packed far tighter than DEFLATE can (bzip2 packs a run of one byte some 50,000 times)
    _rewrite(path, bomb, lambda name, blob: blob + (b" " * 2_000_000 if name == "session.py" else b""), zipfile.ZIP_BZIP2)
    with pytest.raises(SpecificationError, match="times smaller than it unpacks"):
        load_project(bomb)
    (tmp_path / "junk.pymx").write_bytes(b"not a zip")
    with pytest.raises(SpecificationError, match="not a pymetrix file"):
        project_code(tmp_path / "junk.pymx")


def test_course_material_is_unpacked_through_its_own_staging_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("PYMETRIX_CACHE", str(tmp_path / "cache"))
    archive = tmp_path / "c.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("course/0/notes.md", "# notes")
        z.writestr("course/0/../../escape.txt", "no")
    with zipfile.ZipFile(archive) as z, pytest.raises(SpecificationError, match="unsafe path"):
        project_module._unpack_courses(z, [{"name": "c", "dir": "course/0"}])
    assert not (tmp_path / "escape.txt").exists()
    assert not list((tmp_path / "cache" / "courses").glob("*partial*"))  # the staging folder is removed


# -- every command that writes files says so ----------------------------------------------------------------------

_WRITES = re.compile(r"\.save\(|\.savefig\(|\.write\(|write_text\(|write_bytes\(|to_csv\(|to_excel\(|to_parquet\(|"
                     r"write_parquet\(|open\([^)]*['\"][wax]b?['\"]|save_export_program\(|export_script\(")


def _writes_in(source: str) -> bool:
    """Whether a class's code writes a file, or makes a call that does (``WRITING_CALLS``), or saves a figure."""
    from pymetrix.calls import WRITING_CALLS

    code = "\n".join(line.split("#", 1)[0] for line in source.splitlines())  # comments do not count
    try:
        tree = ast.parse(textwrap.dedent(source))
    except SyntaxError:
        tree = None
    if tree is not None:  # docstrings do not count either
        for node in ast.walk(tree):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and ast.get_docstring(node):
                code = code.replace(ast.get_docstring(node, clean=False), "")
    return bool(_WRITES.search(code) or any(f'"{cid}"' in code for cid in WRITING_CALLS) or '("save",' in code)


def test_every_command_that_writes_files_carries_the_marker():
    from pymetrix.commands.registry import COMMAND_IDS
    from pymetrix.plugins import load

    load("commands")
    unmarked = []
    for cid, info in sorted(COMMAND_IDS.items()):
        cls = info.cls
        if cls.__name__ in ("Call", "RunCode", "MissingStep"):  # Call: by its function; typed code: by trust
            continue
        try:
            source = inspect.getsource(cls)
        except (OSError, TypeError):
            continue
        if _writes_in(source) and not cls.writes_files:
            unmarked.append(cid)
    assert unmarked == [], f"commands that write files without writes_files = True: {unmarked}"
    marked = {cid for cid, info in COMMAND_IDS.items() if info.cls.writes_files}
    assert {"pymetrix:export_report", "pymetrix:save_figure", "pymetrix:save_round", "pymetrix:call"} <= marked


def test_every_api_call_that_writes_files_is_listed():
    from pymetrix.calls import API_CALLS, WRITING_CALLS
    from pymetrix.plugins import load

    load("commands")
    unlisted = []
    for cid, spec in sorted(API_CALLS.items()):
        try:
            source = inspect.getsource(spec.function)
        except (OSError, TypeError):
            continue
        if _writes_in(source) and cid not in WRITING_CALLS:
            unlisted.append(cid)
    assert unlisted == [], f"API calls that write files, missing from calls.WRITING_CALLS: {unlisted}"


def test_written_files_of_calls_and_dialogs(tmp_path):
    from pymetrix.commands import SaveRound
    from pymetrix.commands.figures import SaveFigure

    saved = SaveFigure("fit", path=str(tmp_path / "a.png"))
    assert written_files(saved) == (str(tmp_path / "a.png"),) and written_files(saved.to_call()) == (str(tmp_path / "a.png"),)
    moved = saved.to_call().with_destination("b.png")
    assert written_files(moved) == ("b.png",) and "b.png" in moved.to_code()
    store = SaveRound("r", folder="/somewhere/forecasts")
    folder = {"/somewhere/forecasts", str(Path("/somewhere/forecasts"))}  # as given, or as Windows writes it
    assert len(written_files(store)) == 1 and set(written_files(store)) <= folder
    assert len(written_files(store.to_call())) == 1 and set(written_files(store.to_call())) <= folder
    assert written_files(store.to_call().with_destination("mine")) == ("mine",)
    assert written_files(FitEquation("y ~ x", name="f")) == ()


def test_the_desktop_asks_where_to_write_for_a_project_saved_elsewhere(exported, tmp_path, monkeypatch):
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from pymetrix import plugins
    from pymetrix.ui.qt import main_window

    monkeypatch.setattr(plugins, "pending", lambda: [])  # no question about plugins installed in this environment
    path, report = exported
    _forget_everything(path)
    window = main_window(Session())
    try:
        window.switch(_quiet_load(path))
        asked = []
        chosen = tmp_path / "mine.md"
        monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                            staticmethod(lambda parent, title, start="", *a, **k: (asked.append(start), (str(chosen), ""))[1]))
        session = window.state["session"]
        window.run_held(session.held()[0])
        assert asked == ["report.md"]  # the file's name only, not the folder it was saved with
        assert chosen.exists() and not report.exists() and not window.state["session"].held()
    finally:
        window.state["session"].dirty = False
        window.close()
