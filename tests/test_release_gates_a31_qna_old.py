"""Release gates for 0.1.0a31: the QNA round's two-step reconciliation and Denton with fewer than three years, and an
a30 project holding growth at risk opened after its removal.

The QNA journeys run three ways (tests/_three_ways.py): (a) through the Temporal disaggregation and Reconcile
components dialogs (offscreen Qt, each dialog filled in and accepted), (b) as the session's script in a fresh namespace
and (c) as the project saved and reopened; the paths must agree on the values, periods, labels, units, sample and
provenance.

Gate QNA-1: the IMF QNA Manual's two-step reconciliation (2017, Examples 6.7 and 6.8): two years of three quarterly
indicators and their total, each component benchmarked to its annual value by univariate proportional Denton (two
years, fewer than the three the regression methods need), then balanced by relative least squares
(``reconcile(method="relative")``) to the total and the annual values. The reconciled values are the Manual's within a
printed digit (its inputs are rounded; tests/test_qna_manual_examples.py has the details).

Gate QNA-2: Denton benchmarking, proportional and additive, with a single year; the regression methods (Chow-Lin) are
refused with fewer than three years, in words, not a traceback.

Gate OLD-1: projects saved by pymetrix 0.1.0a30 (tests/fixtures/projects/gar_*_a30.pymx, made by make_gar_a30.py with
0.1.0a30 from PyPI), one with the Growth at risk dialog's step (pymetrix:fit_growth_at_risk) and one with a recorded
``growth_at_risk`` call (pymetrix:growth_at_risk), both removed in 0.1.0a31 with no migration. They open, by
``load_project`` and by the desktop's File → Open: the removed step is kept in the History, marked as not run with a
message naming it and at_risk as its replacement (no traceback, no "install pymetrix"), the steps that need what it
made are kept unrun, the others run; the file's bytes are unchanged, and saving writes the removed step back as it was.

Run them with ``pytest -m release_gate``.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")

from _three_ways import agree, floats, qt_app, reopen, three_ways  # noqa: E402

from pymetrix.commands import LoadData, Session  # noqa: E402
from pymetrix.commands.disaggregation import Disaggregate, Reconcile  # noqa: E402
from pymetrix.commands.project import load_project, save_project  # noqa: E402

pytestmark = pytest.mark.release_gate

HERE = Path(__file__).parent
QNA = json.loads((HERE / "fixtures" / "reference" / "imf_qna_2017.json").read_text(encoding="utf-8"))["reconciliation"]
PROJECTS = HERE / "fixtures" / "projects"
NAMES = ("a", "b", "c")


# -- the data: the Manual's Example 6.5, as two CSV files -------------------------------------------------------------

def _csvs(root: Path, years: int = 2) -> tuple[Path, Path]:
    """The quarterly indicators (ia, ib, ic) and their total, and the annual values of a, b and c, as CSV files
    (``years`` of each). 2011's printed totals add to 119.8 against benchmarks adding to 119.9 (rounding in the
    Manual): they are scaled to 119.9, as tests/test_qna_manual_examples.py does."""
    quarters = pd.period_range(QNA["first_quarter"], periods=4 * years, freq="Q")
    frame = pd.DataFrame({f"i{c}": QNA["components"][c][:4 * years] for c in NAMES}, index=quarters)
    frame["total"] = QNA["total"][:4 * years]
    frame.loc[frame.index.year == 2011, "total"] *= 119.9 / 119.8
    annual = pd.DataFrame({c: QNA["annual"][c][:years] for c in NAMES}, index=pd.period_range(QNA["first_year"], periods=years, freq="Y"))
    q, a = root / "quarterly.csv", root / "annual.csv"
    frame.rename_axis("quarter").reset_index().assign(quarter=lambda f: f["quarter"].astype(str)).to_csv(q, index=False)
    annual.rename_axis("year").reset_index().assign(year=lambda f: f["year"].astype(str)).to_csv(a, index=False)
    return q, a


def _loads(q: Path, a: Path) -> list:
    return [LoadData(str(q), time="quarter", freq="Q", name="data"), LoadData(str(a), time="year", freq="Y", name="annual")]


def _prov(result) -> dict:
    p = result.provenance
    return {"nobs": int(p.nobs), "sample": list(p.sample), "method": dict(p.method), "spec": json.loads(json.dumps(p.spec, default=str)),
            "sample_source": p.sample_source, "fingerprint": p.data_fingerprint}


def _series(s: pd.Series) -> dict:
    return {"periods": [str(p) for p in s.index], "values": floats(s), "name": s.name}


def _variables(data, names) -> dict:
    """Each series' metadata (label, units, source, what it was derived from...), without when the file was read."""
    out = {}
    for n in names:
        meta = json.loads(json.dumps(data.variables[n].to_dict(), default=str))
        meta.pop("retrieved", None)
        out[n] = meta
    return out


# == Gate QNA-1: benchmark each component by Denton, then balance by relative least squares ============================

def qna1_steps(q: Path, a: Path) -> list:
    return [*_loads(q, a),
            *[Disaggregate(f"{c} ~ i{c}", low="annual", method="denton", name=f"bm_{c}") for c in NAMES],
            Reconcile("a, b, c", "total", low="annual", method="relative", name="rec")]


def qna1_summary(objects) -> dict:
    data, rec = objects["data"], objects["rec"]
    return {
        "data": {"periods": [str(p) for p in data.frame.index], **{c: floats(data.frame[c]) for c in (*NAMES, "total")},
                 "variables": _variables(data, (*NAMES, "total"))},
        **{f"bm_{c}": {**_series(objects[f"bm_{c}"].series), "provenance": _prov(objects[f"bm_{c}"])} for c in NAMES},
        "rec": {"method": rec.method, "components": list(rec.components), "total": _series(rec.total),
                **{c: _series(rec.series[c]) for c in NAMES}, "provenance": _prov(rec),
                "adjustments": {c: floats(rec.adjustments[c]) for c in NAMES}},
    }


@pytest.fixture(scope="module")
def qna1(tmp_path_factory):
    root = tmp_path_factory.mktemp("qna1")
    return three_ways(root, qna1_steps(*_csvs(root)), qna1_summary)


@pytest.mark.parametrize("path", ["b", "c"])
def test_qna1_paths_agree(qna1, path):
    agree(qna1["a"], qna1[path], path)
    assert qna1["c warnings"] == []
    assert all(r.ok for r in qna1["opened"].history)


def test_qna1_is_the_manuals_two_step_reconciliation(qna1):
    """Example 6.7's benchmarked and 6.8's reconciled values within a printed digit; the annual values and the
    quarterly total hold exactly; the script names the method."""
    two = QNA["two_step"]
    a = qna1["a"]
    for c in NAMES:
        np.testing.assert_allclose(a[f"bm_{c}"]["values"], two["benchmarked"][c], atol=0.1 + 1e-9, err_msg=c)
        rec = np.array(a["rec"][c]["values"])
        np.testing.assert_allclose(rec, two["reconciled"][c], atol=0.1 + 1e-9, err_msg=c)
        np.testing.assert_allclose(rec.reshape(2, 4).sum(axis=1), QNA["annual"][c], atol=1e-9)
        assert a["data"][c] == a["rec"][c]["values"]  # the dialog replaced the components in the data
        assert a[f"bm_{c}"]["provenance"]["nobs"] == 2 and a[f"bm_{c}"]["provenance"]["method"]["method"] == "denton"
    np.testing.assert_allclose(sum(np.array(a["rec"][c]["values"]) for c in NAMES), a["data"]["total"], atol=1e-9)
    assert a["rec"]["method"] == "relative" and a["rec"]["provenance"]["spec"]["method"] == "relative"
    assert "method='relative'" in qna1["script"] and "method='denton'" in qna1["script"]


# == Gate QNA-2: Denton with one year; the regression methods refused ================================================

def qna2_steps(q: Path, a: Path) -> list:
    return [*_loads(q, a),
            Disaggregate("a ~ ia", low="annual", method="denton", add_to_high=False, name="prop"),
            Disaggregate("a ~ ia", low="annual", method="denton-additive", add_to_high=False, name="add")]


def qna2_summary(objects) -> dict:
    return {k: {**_series(objects[k].series), "provenance": _prov(objects[k])} for k in ("prop", "add")}


@pytest.fixture(scope="module")
def qna2(tmp_path_factory):
    root = tmp_path_factory.mktemp("qna2")
    q, a = _csvs(root, years=1)
    out = three_ways(root, qna2_steps(q, a), qna2_summary)
    out["csv"] = (q, a)
    return out


@pytest.mark.parametrize("path", ["b", "c"])
def test_qna2_paths_agree(qna2, path):
    agree(qna2["a"], qna2[path], path)
    assert qna2["c warnings"] == [] and all(r.ok for r in qna2["opened"].history)


def test_qna2_denton_with_one_year_by_hand(qna2):
    """One year: proportional Denton scales the indicator by the year's ratio, additive Denton adds the year's gap
    spread equally (their first differences move as little as possible: not at all)."""
    ia = np.array(QNA["components"]["a"][:4], float)
    year = QNA["annual"]["a"][0]
    a = qna2["a"]
    assert a["prop"]["periods"] == ["2010Q1", "2010Q2", "2010Q3", "2010Q4"] and a["prop"]["provenance"]["nobs"] == 1
    np.testing.assert_allclose(a["prop"]["values"], ia * year / ia.sum(), rtol=1e-10)
    np.testing.assert_allclose(a["add"]["values"], ia + (year - ia.sum()) / 4, rtol=1e-10)


def test_qna2_regression_methods_need_three_years_and_say_so(qna2):
    """Chow-Lin estimates rho and a coefficient: with one year its dialog's OK refuses in words (an error box, which
    no step is recorded for), and the session's run raises the same SpecificationError."""
    from pymetrix.errors import SpecificationError

    s = Session()
    for step in _loads(*qna2["csv"]):
        s.run(step)
    step = Disaggregate("a ~ ia", low="annual", method="chow-lin", add_to_high=False, name="cl")
    with pytest.raises(SpecificationError, match="fewer than three low-frequency periods"):
        s.run(step)
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    from pymetrix.ui.qt import command_dialog

    qt_app()
    dialog = command_dialog(Disaggregate, s, initial=step)
    try:
        dialog.findChild(QtWidgets.QDialogButtonBox).accepted.emit()  # OK
        box = dialog.last_error
        assert "fewer than three low-frequency periods" in box.text().lower() and "denton" in box.text(), box.text()
        assert "Traceback" not in box.text()
    finally:
        box.close()
        dialog.close()
    assert "cl" not in s.objects and [r.ok for r in s.history] == [True, True, False, False]  # failed steps are kept, greyed, not saved


def test_denton_with_an_aggregation_matrix_needs_one_year_too():
    """With an aggregation matrix instead of the conversion, Denton also benchmarks to a single low-frequency value (it
    was refused below three until this release's checks), giving what the conversion gives; Chow-Lin still says why
    it needs three."""
    from pymetrix import Dataset, TemporalDisaggregation
    from pymetrix.errors import SpecificationError

    quarters = pd.period_range("2010Q1", periods=8, freq="Q")
    high = Dataset.from_frame(pd.DataFrame({"ia": QNA["components"]["a"]}, index=quarters))
    low = Dataset.from_frame(pd.DataFrame({"a": QNA["annual"]["a"][:1]}, index=pd.period_range("2010", periods=1, freq="Y")))
    matrix = pd.DataFrame([[1, 1, 1, 1, 0, 0, 0, 0]], index=["2010"], columns=[str(p) for p in quarters])
    for method in ("denton", "denton-additive"):
        spec = TemporalDisaggregation("a ~ ia", method=method)
        np.testing.assert_allclose(spec.fit(low, high, aggregation=matrix).series, spec.fit(low, high).series, rtol=1e-10)
    for kwargs in ({}, {"aggregation": matrix}):
        with pytest.raises(SpecificationError, match=r"\(1\): chow-lin estimates its parameters from them; Denton"):
            TemporalDisaggregation("a ~ ia", method="chow-lin").fit(low, high, **kwargs)


# == Gate OLD-1: a30 projects holding growth at risk ==================================================================

OLD = {"dialog": ("gar_dialog_a30.pymx", "pymetrix:fit_growth_at_risk", ["LoadExample", "GenerateSeries", "GenerateSeries", "MissingStep", "FitEquation"]),
       "call": ("gar_call_a30.pymx", "pymetrix:growth_at_risk", ["LoadExample", "GenerateSeries", "GenerateSeries", "MissingStep", "RunCode", "FitEquation"])}


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_fixtures_were_saved_by_a30_with_the_removed_steps():
    for name, removed, _ in OLD.values():
        with zipfile.ZipFile(PROJECTS / name) as z:
            manifest, steps = json.loads(z.read("manifest.json")), json.loads(z.read("commands.json"))
        assert "0.1.0a30" in json.dumps(manifest), manifest
        ids = [s.get("id") if s.get("id") != "pymetrix:call" else s["fields"]["function"] for s in steps]
        assert removed in ids


@pytest.mark.parametrize("kind", list(OLD))
@pytest.mark.parametrize("trust", [False, True])
def test_an_a30_growth_at_risk_project_opens_with_the_step_marked(kind, trust, tmp_path):
    name, removed, classes = OLD[kind]
    path = tmp_path / name
    shutil.copy(PROJECTS / name, path)
    before = _digest(path)
    s, said = reopen(path, trust=trust)
    assert _digest(path) == before  # opening never writes the file
    assert [type(r.command).__name__ for r in s.history] == classes
    marked = s.history[3]
    assert marked.skipped and not marked.ok
    for words in (removed, "was removed in pymetrix 0.1.0a31", "at_risk"):
        assert words in marked.error, marked.error
    assert "install" not in marked.error and "Traceback" not in marked.error
    assert s.removed_steps == {removed: marked.error.removeprefix("not run: ")} and s.missing_plugins == {}
    assert "gar" not in s.objects and s.history[-1].ok and "fit" in s.objects  # what does not need it runs
    if kind == "call":  # the code using its result is kept, not run, and says why
        assert s.history[4].skipped and "gar" in s.history[4].error
    script = s.script()
    assert "# not run (it made gar): " in script and "at_risk" in script
    assert "typed code is not trusted" not in script.split("at_risk")[0] or not trust
    with pytest.raises(Exception, match="was removed in pymetrix 0.1.0a31"):
        marked.command.run(s)
    assert marked.command.validate(s) == [marked.error.removeprefix("not run: ")]
    # saved again: the removed step is written back as it was, for whoever reads the file
    again = save_project(s, tmp_path / "again.pymx")
    with zipfile.ZipFile(path) as old, zipfile.ZipFile(again) as new:
        a, b = json.loads(old.read("commands.json")), json.loads(new.read("commands.json"))
    assert [(x.get("id"), x.get("fields")) for x in b] == [(x.get("id"), x.get("fields")) for x in a]
    assert _digest(path) == before
    reopened = load_project(again, trust=trust)
    assert reopened.removed_steps == s.removed_steps


@pytest.mark.parametrize("kind", list(OLD))
def test_the_desktop_opens_an_a30_growth_at_risk_project_and_says_why(kind, tmp_path, monkeypatch):
    """File → Open: no error box; one note naming the removed step and at_risk (not "Plugins needed"); the History
    holds the step marked as not run; the file is unchanged."""
    pytest.importorskip("PySide6.QtWidgets")
    from PySide6 import QtWidgets

    from pymetrix.ui import qt as ui

    qt_app()
    name, removed, classes = OLD[kind]
    path = tmp_path / name
    shutil.copy(PROJECTS / name, path)
    before = _digest(path)
    said: list = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", lambda *a, **k: said.append(a[1:3]))
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", lambda *a, **k: pytest.fail(f"an error box: {a[1:3]}"))
    monkeypatch.setattr(ui, "ask_trust", lambda *a, **k: True)  # the call project's typed code: trusted
    window = ui.main_window(Session())
    try:
        window.open_project(str(path))
        s = window.state["session"]
        assert [type(r.command).__name__ for r in s.history] == classes
        assert [t for t, _ in said] == ["Steps no longer in pymetrix"], said
        text = said[0][1]
        assert removed in text and "at_risk" in text and "0.1.0a31" in text and "plugin" not in text.split("\n\n")[1]
        problems = [what for _, what in window.problem_list]
        assert any(removed in p and "at_risk" in p for p in problems), problems
    finally:
        window.state["session"].dirty = False
        window.close()
    assert _digest(path) == before
