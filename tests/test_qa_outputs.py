"""External QA of outputs and exports: held text written to Excel stays text (never a formula), a report's cautions
(out of date, not converged) are said again by its recorded script and by a reopened project, and a first Markdown
save that fails leaves no figures' folder behind."""

import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix.commands import ExportReport, FitEquation, LoadData, Session
from pymetrix.commands.data_edit import EditData
from pymetrix.figures import Figure, Line, Panel
from pymetrix.output import Table
from pymetrix.report import Report

openpyxl = pytest.importorskip("openpyxl")

FORMULAS = ["=3+4", "+1", "-2", "@SUM(A1)", "=HYPERLINK(\"http://x\",\"y\")"]


def _cells(path):
    book = openpyxl.load_workbook(path)
    return {c.value: c for ws in book.worksheets for row in ws.iter_rows() for c in row if c.value is not None}


# -- Excel: held strings are text ----------------------------------------------------------------------------------

def test_report_labels_headings_notes_and_title_stay_text(tmp_path):
    table = Table(["label", "value"], [["=3+4", 123.5], ["Épargne — 政策", 6.0], ["-2", 1.0]], title="=1+1 title",
                  notes=["=NOW() note"])
    report = Report("=A1 report").heading("=2+2 heading", 2).text("@text para").add(table, caption="=cap")
    cells = _cells(report.save(tmp_path / "report.xlsx"))
    for value in ["=3+4", "=1+1 title", "=NOW() note", "=A1 report", "=2+2 heading", "@text para", "-2"]:
        assert cells[value].data_type == "s", value
    assert cells["=3+4"].quotePrefix  # kept text if the cell is edited in Excel
    assert cells[123.5].data_type == "n" and cells[6.0].data_type == "n"  # numbers stay numbers


def test_dataset_excel_export_keeps_formula_like_strings_as_text(tmp_path):
    index = pd.period_range("2000Q1", periods=5, freq="Q", name="time")
    data = Dataset.from_frame(pd.DataFrame({"id": FORMULAS, "=col": np.arange(5.0)}, index=index))
    path = tmp_path / "data.xlsx"
    data.write(str(path))
    cells = _cells(path)
    for value in [*FORMULAS, "=col"]:
        assert cells[value].data_type == "s", value
    back = pd.read_excel(path)
    assert back["id"].tolist() == FORMULAS
    np.testing.assert_allclose(back["=col"], np.arange(5.0))


def test_csv_export_leaves_values_as_they_are(tmp_path):
    index = pd.period_range("2000Q1", periods=5, freq="Q", name="time")
    path = tmp_path / "data.csv"
    Dataset.from_frame(pd.DataFrame({"id": FORMULAS, "x": np.arange(5.0)}, index=index)).write(str(path))
    assert pd.read_csv(path)["id"].tolist() == FORMULAS  # data values are never altered


def test_frame_writer_used_by_result_and_matrix_exports(tmp_path):
    from pymetrix._excel import write_frame

    frame = pd.DataFrame({"=a": [1.5, 2.5]}, index=["=row", "+row"])
    write_frame(frame, tmp_path / "t.xlsx", sheet_name="=s")
    cells = _cells(tmp_path / "t.xlsx")
    assert all(cells[v].data_type == "s" for v in ["=a", "=row", "+row"])
    assert cells[1.5].data_type == "n"


# -- a report's cautions, again in its recorded script and a reopened project ----------------------------------------

@pytest.fixture
def stale_session(tmp_path):
    rng = np.random.default_rng(550)
    x = rng.normal(size=80)
    frame = pd.DataFrame({"x": x, "y": 4 + 1.8 * x + rng.normal(size=80)},
                         index=pd.period_range("2000Q1", periods=80, freq="Q", name="time"))
    source = tmp_path / "data.csv"
    frame.reset_index().to_csv(source, index=False)
    s = Session()
    s.set_mode("manual")
    s.run(LoadData(str(source), time="time", freq="Q"))
    s.run(FitEquation("y ~ x", name="fit"))
    s.run(EditData("data", '[["y", ["2000Q1"], 900]]'))
    assert "fit" in s.stale()
    # the steps as quick ones: timed as they ran, a slow runner's first load or fit can take EXPENSIVE seconds, and a
    # reopened Manual project then defers it (``compute`` first) rather than replaying it, which these tests are about
    s.history[:] = [replace(r, seconds=0.0) for r in s.history]
    return s


STALE = re.compile(r"Caution:.*fit is out of date", re.IGNORECASE)


def test_stale_caution_in_direct_export_script_replay_and_reopened_project(stale_session, tmp_path):
    from pymetrix.commands import load_project, save_project

    path = tmp_path / "report.md"
    stale_session.run(ExportReport("fit", path=str(path)))
    assert STALE.search(path.read_text())
    script = stale_session.script()
    assert "report.caution(" in script and "out of date" in script
    path.unlink()
    replay = Session()
    replay.run_code(script)
    assert STALE.search(path.read_text())
    np.testing.assert_allclose(replay["fit"].params.values, stale_session["fit"].params.values, rtol=1e-12)
    path.unlink()
    project = save_project(stale_session, tmp_path / "work")
    opened = load_project(project, trust=True)
    assert "fit" in opened.stale() and not path.exists()  # opening does not write the report
    opened.run_held(opened.held()[0])
    assert STALE.search(path.read_text())  # the export run after opening says it again
    opened.run(ExportReport("fit", path=str(tmp_path / "again.md")))
    assert STALE.search((tmp_path / "again.md").read_text())
    assert "out of date" in opened.script()


def test_caution_said_once_and_none_when_up_to_date(stale_session, tmp_path):
    path = tmp_path / "report.md"
    stale_session.run(ExportReport("fit", path=str(path)))
    assert len(STALE.findall(path.read_text())) == 1
    fresh = Session()
    fresh.objects["data"] = stale_session["data"]
    fresh.run(FitEquation("y ~ x", name="fit"))
    fresh.run(ExportReport("fit", path=str(path)))
    assert "Caution:" not in path.read_text()
    assert "report.caution(" not in fresh.script()


def test_convergence_caution_recorded_in_script_like_stale(tmp_path):
    from pymetrix.commands import FitStateSpace

    rng = np.random.default_rng(1)
    data = Dataset.from_frame(pd.DataFrame({"x": rng.normal(size=60)}, index=pd.period_range("2000Q1", periods=60, freq="Q")))
    s = Session()
    s.objects["data"] = data
    s.run(FitStateSpace("level", "level = rho*level[-1] + e", "x = level", "e = sd", params="rho, sd",
                        stationary="level", cov="none", max_iter=1, name="ss"))
    path = tmp_path / "report.md"
    s.run(ExportReport("ss", path=str(path)))
    assert re.search(r"Caution: ss:.*converge", path.read_text())
    assert re.search(r"report\.caution\('ss: .*converge", s.script())
    text = path.read_text()
    path.unlink()
    replay = Session()
    replay.objects["data"] = data
    replay.namespace["data"] = data
    replay.run_code(s.script())
    assert path.read_text().count("Caution:") == text.count("Caution:")


# -- Markdown: a failed first save leaves nothing behind -------------------------------------------------------------

def _figure_report(title):
    return Report(title).add(Figure((Panel((Line(pd.Series([1.0, 2.0])),)),)))


def _refuse_final_rename(monkeypatch, path):
    from pymetrix import _atomic

    original = _atomic.replace

    def fail(source, dst):
        if Path(dst) == path:
            raise OSError("refused final rename")
        return original(source, dst)

    monkeypatch.setattr(_atomic, "replace", fail)


def test_markdown_first_save_failure_leaves_no_orphan_figures(tmp_path, monkeypatch):
    path = tmp_path / "report.md"
    _refuse_final_rename(monkeypatch, path)
    with pytest.raises(OSError, match="refused final rename"):
        _figure_report("first").save(path)
    assert not list(tmp_path.iterdir()), [str(f.relative_to(tmp_path)) for f in tmp_path.rglob("*")]


def test_markdown_overwrite_failure_keeps_earlier_report_and_figures(tmp_path, monkeypatch):
    path = tmp_path / "report.md"
    _figure_report("first").save(path)
    before = {f.relative_to(tmp_path): f.read_bytes() for f in tmp_path.rglob("*") if f.is_file()}
    _refuse_final_rename(monkeypatch, path)
    with pytest.raises(OSError, match="refused final rename"):
        _figure_report("second").add(Figure((Panel((Line(pd.Series([3.0, 1.0])),)),))).save(path)
    after = {f.relative_to(tmp_path): f.read_bytes() for f in tmp_path.rglob("*") if f.is_file()}
    assert after == before
    assert sorted(f.name for f in tmp_path.iterdir()) == ["report.md", "report_files"]


def test_saved_copy_caution_in_replayed_direct_and_scripted_reports(stale_session, tmp_path):
    """A project reopened after its data file changed computes from its copy, and the load step says "Using the saved
    copy". A report on results made from that data now says it too: the report the reopened project writes again, a
    report exported after reopening, and that report's script; first, before the out-of-date cautions."""
    import os
    import runpy

    from pymetrix.commands import load_project, save_project
    from pymetrix.commands.script_export import export_script

    path = tmp_path / "report.md"
    stale_session.run(ExportReport("fit", path=str(path)))
    original = CAUTIONS.findall(path.read_text())
    assert original and not any("saved copy" in c for c in original)
    project = save_project(stale_session, tmp_path / "work")
    source = tmp_path / "data.csv"
    source.write_text(source.read_text().replace("\n2000Q2,", "\n2000Q2,7"), encoding="utf-8")  # another first digit
    stamp = source.stat().st_mtime + 60
    os.utime(source, (stamp, stamp))
    path.unlink()
    with pytest.warns(UserWarning, match="Using the saved copy"):
        opened = load_project(project, trust=True)
    assert not path.exists()  # opening does not write the report: running the held step does
    opened.run_held(opened.held()[0])
    replayed = CAUTIONS.findall(path.read_text())
    assert replayed[0].startswith("Using the saved copy: the source file has changed since import (data.csv")
    assert replayed[1:] == original  # and the out-of-date cautions as before
    again = tmp_path / "again.md"
    opened.run(ExportReport("fit", path=str(again)))
    assert CAUTIONS.findall(again.read_text()) == replayed
    assert "report.caution('Using the saved copy" in opened.script()
    again.unlink()
    path.unlink()
    runpy.run_path(str(export_script(opened, tmp_path / "exported")))  # reads its own copies of the inputs
    assert CAUTIONS.findall(again.read_text()) == replayed


def test_no_saved_copy_caution_when_the_source_is_unchanged(stale_session, tmp_path):
    from pymetrix.commands import load_project, save_project

    path = tmp_path / "report.md"
    stale_session.run(ExportReport("fit", path=str(path)))
    project = save_project(stale_session, tmp_path / "work")
    opened = load_project(project, trust=True)
    opened.run_held(opened.held()[0])
    assert not any("saved copy" in c for c in CAUTIONS.findall(path.read_text()))
    assert opened.source_cautions(["fit"]) == []


CAUTIONS = re.compile(r"^Caution: (.*)$", re.MULTILINE)
