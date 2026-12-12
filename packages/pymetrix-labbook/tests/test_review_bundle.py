"""A referee's review bundle, external preparation steps and the export preview: ``export_review_bundle`` writes one
deterministic zip (the workfile, its lab book, the deposit, REVIEW.md and REVIEW.html) that checks offline and names
no personal path or host; ``declare_external_step`` records a preparation run outside PyMetrix, which ``verify``
checks where its outputs are present; ``preview_submission`` lists what an export would write, writing nothing."""

import json
import re
import shutil
import socket
import zipfile
from pathlib import Path

import pytest
from pymetrix_labbook import (
    ReviewBundle,
    SubmissionPreview,
    declare_branches,
    declare_external_step,
    declare_output,
    export_review_bundle,
    export_submission,
    preview_submission,
    register,
    verify,
    verify_submission,
)
from pymetrix_labbook.audit import read_lab_book
from pymetrix_labbook.bundle import FIXED_TIME, REVIEW, REVIEW_HTML
from pymetrix_labbook.cli import main
from pymetrix_labbook.submission import INVENTORY

from pymetrix import Dataset
from pymetrix.commands import FitEquation, LoadData, Session, load_project, save_project

register()


@pytest.fixture
def home(tmp_path, monkeypatch):
    from pymetrix.commands import events

    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "profile"))
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.delenv("PYMETRIX_LABBOOK_AUTHOR", raising=False)
    monkeypatch.setattr(events, "INTERFACE", "python")
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def study(home):
    """A deposit: survey.csv prepared outside PyMetrix from survey-raw.csv (a declared external step), imported,
    fitted, a figure exported; the workfile saved in deposit/. Returns (deposit, workfile, raw)."""
    deposit = home / "deposit"
    deposit.mkdir()
    raw = home / "survey-raw.csv"
    Dataset.example("sample_macro").write(str(raw))
    prepared = deposit / "survey.csv"
    shutil.copy(raw, prepared)
    s = Session()
    declare_external_step(s, "clean the survey", command=f"stata -b do {home / 'prep' / 'prepare.do'}",
                          inputs=[raw], outputs=[prepared], note="dropped duplicate rows")
    s.run(LoadData(str(prepared), time="time", freq="Q"))
    s.run(FitEquation("c ~ y", name="fit", cov="hac", hac_lags=4))
    (home / "results").mkdir()
    s.run_code("figure_of(fit).save('results/fit.png', dpi=50)")
    return deposit, save_project(s, deposit / "study"), raw


def _listing(folder):
    return sorted((p.relative_to(folder).as_posix(), p.stat().st_mtime_ns, p.stat().st_size) for p in folder.rglob("*"))


# ---- external preparation steps


def test_an_external_step_is_recorded_by_file_name_and_sha256(study):
    deposit, path, raw = study
    (entry,) = [e for e in read_lab_book(path).entries if e["event"] == "external_step"]
    data = entry["data"]
    assert data["name"] == "clean the survey" and data["note"] == "dropped duplicate rows" and data["declared"] is True
    assert data["command"] == "stata -b do prepare.do"  # an absolute path is kept as its file name
    import hashlib

    digest = hashlib.sha256(raw.read_bytes()).hexdigest()
    assert data["inputs"] == [{"file": "survey-raw.csv", "sha256": digest, "bytes": raw.stat().st_size}]
    assert data["outputs"][0]["file"] == "survey.csv" and data["outputs"][0]["sha256"] == digest
    assert str(raw.parent) not in json.dumps(entry)
    with pytest.raises(ValueError, match="not a file"):
        declare_external_step(Session(), "gone", outputs=[deposit / "nowhere.csv"])
    with pytest.raises(ValueError, match="name"):
        declare_external_step(Session(), " ")


def test_verify_checks_a_declared_steps_outputs_where_present(study, tmp_path):
    deposit, path, _ = study
    result = verify(path)
    assert result.ok and result.complete and result.prepared == {"survey.csv": "matches"}
    text = str(result)
    assert "Prepared input matches declared step: survey.csv (SHA-256" in text
    assert "external step clean the survey (declared, entry 1, run outside PyMetrix): stata -b do prepare.do" in text
    assert "its preparation is declared as external step clean the survey (entry 1)" in text  # the input boundary
    assert result.headline == "Verified from prepared input · raw preparation outside this workfile"

    (deposit / "survey.csv").write_text("edited by hand afterwards\n")  # the prepared file changed since the step
    result = verify(path, replay=False)
    assert result.ok and result.prepared == {"survey.csv": "differs"}
    assert "Prepared input differs from declared step: survey.csv" in str(result)
    assert any("survey.csv is not the file" in w for w in result.warnings)
    assert "prepared input survey.csv differs from its declared step" in result.strict_problems

    (deposit / "survey.csv").unlink()  # absent: not checked, which is not a problem for --strict
    result = verify(path)
    assert result.ok and result.prepared == {"survey.csv": "not checked"}
    assert "Prepared input not checked: survey.csv is not present" in str(result)
    assert not any("prepared" in p for p in result.strict_problems)
    given = tmp_path / "elsewhere"
    given.mkdir()
    shutil.copy(tmp_path / "survey-raw.csv", given / "survey.csv")  # supplied with --source: matched by name
    assert verify(path, replay=False, sources=[given / "survey.csv"]).prepared == {"survey.csv": "matches"}


def test_declare_external_step_at_the_command_line(study, capsys):
    deposit, path, raw = study
    out = deposit / "weights.csv"
    out.write_text("id,w\n1,0.5\n")
    assert main(["declare-external-step", str(path), "build weights", "--command", "Rscript weights.R",
                 "--input", str(raw), "--output", str(out), "--author", "Ana"]) == 0
    printed = capsys.readouterr().out
    assert "External step build weights declared, 1 input(s) and 1 output(s)" in printed
    entries = read_lab_book(path).entries
    step = [e for e in entries if e["event"] == "external_step"][-1]
    assert step["data"]["command"] == "Rscript weights.R" and step["by"]["name"] == "Ana"
    assert main(["show", str(path)]) == 0
    assert "external step build weights, declared" in capsys.readouterr().out
    assert main(["verify", str(path), "--no-replay"]) == 0
    assert "Prepared input matches declared step: weights.csv" in capsys.readouterr().out


# ---- the export preview


def test_a_preview_lists_what_the_export_would_write_and_writes_nothing(study, capsys):
    deposit, path, _ = study
    (deposit / "results").mkdir()
    (deposit / "results" / "old-table.csv").write_text("model,term,coefficient\nfit,y,0.7\n")  # never declared
    before = _listing(deposit)
    preview = preview_submission(path, stage="revised")
    assert _listing(deposit) == before and isinstance(preview, SubmissionPreview)
    (figure,) = preview.files
    assert (figure["path"], figure["label"], figure["action"]) == ("results/fit.png", "Figure 1", "new")
    assert figure["bytes"] > 0 and figure["numbers"] > 0
    (cited,) = figure["citations"]
    assert re.fullmatch(r"fit · entry \d+ · hash [0-9a-f]{16} · terms const, y", cited)
    text = str(preview)
    assert text.startswith("Preview of the submission (revised) in ") and "nothing has been written" in text
    assert "SUBMISSION.json (" in text and "results/fit.png (" in text and "cites fit · entry" in text
    assert "results/old-table.csv is in the deposit but no inventory lists it" in text  # an undeclared output
    assert "survey.csv is a file of the declared external step clean the survey" in text  # data, not an output
    assert not (deposit / INVENTORY).exists()

    same = export_submission(path, stage="revised", dry_run=True)
    assert isinstance(same, SubmissionPreview) and str(same) == text and _listing(deposit) == before
    assert main(["submission", str(path), "--stage", "revised", "--dry-run"]) == 0
    assert capsys.readouterr().out.strip() == text and _listing(deposit) == before

    inventory = export_submission(path, stage="revised")  # the real export writes what the preview listed
    assert [o["path"] for o in inventory.outputs] == ["results/fit.png"]
    assert inventory.outputs[0]["bytes"] == figure["bytes"] and inventory.outputs[0]["sha256"] == figure["sha256"]
    declare_output(deposit, "results/old-table.csv", label="Table 1")
    (deposit / "results" / "old-table.csv").unlink()
    again = preview_submission(path, stage="revised")
    assert any("exists: the export would refuse to replace it" in w for w in again.warnings)
    assert any("Table 1 (results/old-table.csv), listed in the existing inventory, is missing" in w for w in again.warnings)
    assert again.files[0]["action"] == "unchanged: the same bytes are there"
    replacing = preview_submission(path, stage="revised", overwrite=True)
    assert any("replacing the inventory drops Table 1 (results/old-table.csv), declared by hand" in w
               for w in replacing.warnings)
    session = load_project(path)
    session.run(FitEquation("c ~ y + y[-1]", name="dynamic"))
    unsaved = preview_submission(path, session=session, overwrite=True)
    assert any(w.startswith("the session has unsaved changes") for w in unsaved.warnings)


# ---- the review bundle


def test_the_review_bundle_holds_everything_a_referee_needs_and_is_deterministic(study, tmp_path, capsys):
    deposit, path, _ = study
    export_submission(path, stage="revised")
    made = export_review_bundle(path)
    assert isinstance(made, ReviewBundle) and made.ok and made.path == deposit / "study-review.zip"
    assert made.headline == "Workfile verified. The publication file and its numbers match the revised submission."
    with zipfile.ZipFile(made.path) as z:
        names = z.namelist()
        assert names == sorted(names) == [REVIEW_HTML, REVIEW, INVENTORY, "labbook.jsonl", "results/fit.png",
                                              "study.pymx"]
        assert all(i.date_time == FIXED_TIME and i.external_attr >> 16 == 0o100644 for i in z.infolist())
        assert z.read("study.pymx") == path.read_bytes()
        with zipfile.ZipFile(path) as workfile:
            assert z.read("labbook.jsonl") == workfile.read("attachments/labbook/labbook.jsonl")
        review = z.read(REVIEW).decode("utf-8")
        page = z.read(REVIEW_HTML).decode("utf-8")
    assert review == made.review and page == made.html
    assert [n for n, _, _ in made.files] == names
    for heading in ("## Verification", "## Sessions and authors", "## Fits", "## Declared branches",
                    "## External preparation", "## Submission", "## Contents of this bundle", "## How to check this"):
        assert heading in review
    assert "**Workfile verified. The publication file and its numbers match the revised submission.**" in review
    assert "| fit | " in review and "matched: Fit coefficients, Covariance or standard errors, Actual sample" in review
    assert "**clean the survey**" in review and "Prepared input matches declared step: survey.csv" in review
    assert "pymetrix-labbook verify study.pymx" in review and "pymetrix-labbook verify-submission . --strict" in review
    assert "| Figure 1 | `results/fit.png` | figure | pymetrix export | matches | match (" in review
    # no personal path, home folder or host name
    assert str(tmp_path) not in review and str(Path.home()) not in review and str(deposit) not in review
    host = socket.gethostname()
    assert len(host) < 3 or host not in set(re.split(r"[^\w.-]+", review))
    assert not any(Path(n).is_absolute() or ".." in n for n in names)
    # the lab book reads survey.csv by its full path: hash-chained, so kept, and said without naming the folder
    assert made.warnings and "the lab book quotes the folders the work was done in" in made.warnings[0]
    assert "Note: the lab book quotes the folders" in review

    first = made.path.read_bytes()  # the same inputs, the same bytes
    assert export_review_bundle(path).path.read_bytes() == first
    out = tmp_path / "out"
    out.mkdir()
    assert main(["review-bundle", str(path), "-o", str(out)]) == 0
    assert (out / "study-review.zip").read_bytes() == first
    assert "Wrote " in capsys.readouterr().out

    unpacked = tmp_path / "referee"  # offline, from the bundle alone: the checks it names pass
    with zipfile.ZipFile(made.path) as z:
        z.extractall(unpacked)
    assert verify(unpacked / "study.pymx").ok
    checked = verify_submission(unpacked)
    assert checked.ok and checked.files == "match" and checked.numbers == "match", checked


def test_a_bundle_without_a_deposit_with_branches_and_a_failing_workfile(home, capsys):
    s = Session()
    s.objects["data"] = Dataset.example("sample_macro")
    s.run(FitEquation("c ~ y", name="fit"))
    declare_branches(s, ["study-k7.pymx", "study-gone.pymx"])
    path = home / save_project(s, "study")  # saved by a relative path: the lab book quotes no folder
    k7 = Session()
    k7.objects["data"] = Dataset.example("sample_macro")
    k7.run(FitEquation("c ~ y", name="fit"))
    save_project(k7, home / "study-k7")
    made = export_review_bundle(path, home / "review.zip", replay=False)
    with zipfile.ZipFile(made.path) as z:
        assert z.namelist() == [REVIEW_HTML, REVIEW, "labbook.jsonl", "study.pymx"]
    assert "- study-k7.pymx: " in made.review and "- study-gone.pymx: missing" in made.review
    assert "No submission inventory (SUBMISSION.json) names this workfile" in made.review
    assert "No preparation step run outside PyMetrix was declared" in made.review
    assert "verify-submission" not in made.review and "not run (record only)" in made.review
    assert made.warnings == []

    broken = home / "broken.pymx"  # a lab book edited after the fact: the bundle is written, and says so
    with zipfile.ZipFile(path) as z, zipfile.ZipFile(broken, "w") as out:
        for info in z.infolist():
            blob = z.read(info)
            if info.filename.endswith("labbook.jsonl"):
                blob = blob.replace(b"c ~ y", b"c ~ q", 1)
            out.writestr(info, blob)
    assert main(["review-bundle", str(broken), "--no-replay"]) == 1
    with zipfile.ZipFile(home / "broken-review.zip") as z:
        assert "**NOT VERIFIED: " in z.read(REVIEW).decode("utf-8")
        assert "<strong>NOT VERIFIED: " in z.read(REVIEW_HTML).decode("utf-8")
    with pytest.raises(ValueError, match="no such workfile"):
        export_review_bundle(home / "nowhere.pymx")


def test_review_html_is_the_same_report_as_a_self_contained_page(study, tmp_path):
    """REVIEW.html: REVIEW.md's content as one web page that reads offline (style inline, no script, no link out),
    with the same redaction, listed in the bundle's file table, and the same bytes from the same inputs."""
    deposit, path, _ = study
    export_submission(path, stage="revised")
    made = export_review_bundle(path)
    page = made.html
    assert page.startswith("<!DOCTYPE html>") and page.endswith("</html>\n") and "<style>" in page
    lowered = page.lower()
    for banned in ("<script", "javascript:", "http://", "https://", "//cdn", "<link", "<img", "<iframe", "src=",
                   "href=", "@import", "url("):
        assert banned not in lowered, banned
    for heading in ("Verification", "Sessions and authors", "Fits", "Declared branches", "External preparation",
                    "Submission", "Contents of this bundle", "How to check this"):
        assert f"<h2>{heading}</h2>" in page
    assert "<title>Review bundle: study.pymx</title>" in page and "<h1>Review bundle: study.pymx</h1>" in page
    assert ("<strong>Workfile verified. The publication file and its numbers match the revised submission.</strong>"
            in page)
    assert "<th>Result</th>" in page and "<td>fit</td>" in page and "<code>results/fit.png</code>" in page
    assert "pymetrix-labbook verify-submission . --strict" in page and "<pre><code>" in page
    # the file table lists REVIEW.html, in both forms of the report
    assert "| `REVIEW.html` | – | – (this report as a web page) |" in made.review
    assert "<td><code>REVIEW.html</code></td>" in page
    sizes = {n: (size, digest) for n, size, digest in made.files}
    assert f"| `{REVIEW}` |" not in made.review  # the report cannot hold its own digest
    assert f"| `study.pymx` | {sizes['study.pymx'][0]} | `{sizes['study.pymx'][1]}` |" in made.review
    # the same redaction as REVIEW.md: no personal path, home folder or host name
    assert str(tmp_path) not in page and str(Path.home()) not in page and str(deposit) not in page
    host = socket.gethostname()
    assert len(host) < 3 or host.lower() not in set(re.split(r"[^\w.-]+", page.lower()))
    assert "Note: the lab book quotes the folders" in page
    # deterministic: the same inputs, the same bytes, wherever the bundle goes (its name is in the commands)
    (tmp_path / "elsewhere").mkdir()
    again = export_review_bundle(path, tmp_path / "elsewhere")
    with zipfile.ZipFile(made.path) as a, zipfile.ZipFile(again.path) as b:
        assert a.read(REVIEW_HTML) == b.read(REVIEW_HTML) == page.encode("utf-8")
        info = a.getinfo(REVIEW_HTML)
        assert info.date_time == FIXED_TIME and info.external_attr >> 16 == 0o100644


def test_review_html_renders_the_reports_markdown():
    from pymetrix_labbook.bundle import _review_html

    page = _review_html("# Review bundle: a<b>.pymx\n\n## Part\n\nText with `x | y` and **bold** & more\n"
                        "continued.\n\n- one\n  - nested `<i>`\n- two\n\n| A | B |\n|---|---|\n"
                        "| p \\| q | `r` |\n\n```bash\necho <x> && y\n```\n")
    assert "<title>Review bundle: a&lt;b&gt;.pymx</title>" in page
    assert "<p>Text with <code>x | y</code> and <strong>bold</strong> &amp; more continued.</p>" in page
    assert "<ul><li>\none\n<ul><li>\nnested <code>&lt;i&gt;</code>\n</li></ul>\n</li><li>\ntwo\n</li></ul>" in page
    assert "<tr><th>A</th><th>B</th></tr>" in page and "<tr><td>p | q</td><td><code>r</code></td></tr>" in page
    assert "<pre><code>echo &lt;x&gt; &amp;&amp; y</code></pre>" in page
    assert "<i>" not in page and "<b>" not in page
