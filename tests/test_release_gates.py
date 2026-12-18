"""Release gates: two workflows run end to end three ways, which must agree before any release.

The biggest risk in a release is a plausible number from the wrong dates, vintage, sample or settings. Each gate runs
one workflow (a) through the desktop's commands, as the dialogs run them (and the key dialog itself, offscreen, where
PySide6 is installed), (b) as the Python script the session writes (``Session.script()`` in a fresh namespace, and
File > Export > Script with its inputs in a fresh process), and (c) as a saved project reopened with ``load_project``.
The three must agree on the values, the periods, the units, the effective sample (observations, start and end, rows
dropped), the vintage and outturn conventions and the cautions; and a few values are checked by hand on tiny data, so
the gate is not only self-consistent.

Gate 1: an Excel workbook, an equation on an active sample, a forecast, a forecast round, a fan chart and a report
(Markdown and Excel), with the data edited after fitting so the report must say the results are out of date; and the
project reopened after the workbook is deleted (its embedded copy) and after it is changed (the "Using the saved copy"
notice).

Gate 2: a vintage archive (long layout, a monthly indicator and a quarterly target, five releases), a bridge-equation
nowcast as of a day between releases, which observations it used, a later release that revises the outturn, and the
nowcast scored against the first release and the latest data (each recorded and reported; mixing them is refused).

Run them with ``pytest -m release_gate`` (docs/releasing.md, "Release gates").
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")
openpyxl = pytest.importorskip("openpyxl")

from pymetrix.commands import ExportReport, FitEquation, LoadData, MakeRound, Session  # noqa: E402
from pymetrix.commands.builtin import Forecast  # noqa: E402
from pymetrix.commands.code import RunCode  # noqa: E402
from pymetrix.commands.data_edit import EditData, SeriesInfo  # noqa: E402
from pymetrix.commands.forecasting import CompareBacktests, MakeFanChart  # noqa: E402
from pymetrix.commands.nowcast import CombineNowcasts, FitBridge  # noqa: E402
from pymetrix.commands.nowcast_evaluation import BacktestNowcasts  # noqa: E402
from pymetrix.commands.nowcast_tools import ImportVintages  # noqa: E402
from pymetrix.commands.project import load_project, save_project  # noqa: E402
from pymetrix.commands.samples import SetSample  # noqa: E402
from pymetrix.commands.script_export import export_script  # noqa: E402
from pymetrix.errors import SpecificationError  # noqa: E402
from pymetrix.script_inputs import InputFileChanged  # noqa: E402

pytestmark = pytest.mark.release_gate

CAUTION = re.compile(r"^Caution: (.*)$", re.MULTILINE)


# -- shared helpers --------------------------------------------------------------------------------------------------

def _floats(values) -> list:
    """Floats for JSON: NaN as None."""
    return [None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v) for v in np.asarray(values, float)]


def _agree(a, b, where: str = "") -> None:
    """``a`` and ``b`` agree: numbers to 1e-9 (relative), everything else exactly; ``where`` names the first difference."""
    if isinstance(a, dict) and isinstance(b, dict):
        assert sorted(a) == sorted(b), f"{where}: keys {sorted(a)} != {sorted(b)}"
        for k in a:
            _agree(a[k], b[k], f"{where}.{k}")
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        assert len(a) == len(b), f"{where}: {len(a)} items != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            _agree(x, y, f"{where}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        assert a is not None and b is not None and math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12), f"{where}: {a!r} != {b!r}"
    else:
        assert a == b, f"{where}: {a!r} != {b!r}"


def _run_script_in_process(script: Path, summary: str, out: Path) -> None:
    """Run an exported script in a fresh Python process (its own folder as the working directory), then write
    ``summary``'s view of the namespace it leaves to ``out`` as JSON."""
    code = ("import json, runpy, sys\n"
            f"ns = runpy.run_path({str(script)!r}, run_name='__main__')\n"
            "import test_release_gates as gates\n"
            f"json.dump(gates.{summary}(ns), open({str(out)!r}, 'w'))\n")
    paths = [str(Path(__file__).parent), *(p for p in sys.path if p)]  # this module, and pymetrix as this process finds it
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(paths), "QT_QPA_PLATFORM": "offscreen"}
    env.pop("PYMETRIX_SKIP_INPUT_CHECK", None)
    done = subprocess.run([sys.executable, "-c", code], cwd=script.parent, env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-4000:]


def _run_script_in_namespace(script: str) -> dict:
    """Run a session's script in a fresh namespace in this process (as the Code window's Run file would)."""
    namespace: dict = {"__name__": "__main__"}
    exec(compile(script, "<session script>", "exec"), namespace)  # noqa: S102 - the session's own script
    return namespace


def _excel_cells(path: Path) -> list[tuple[str, object, str]]:
    """Every non-empty cell of a workbook: (sheet, value, data type)."""
    book = openpyxl.load_workbook(path)
    return [(ws.title, c.value, c.data_type) for ws in book.worksheets for row in ws.iter_rows() for c in row if c.value is not None]


def _reopen(project: Path) -> tuple[Session, list[str]]:
    """The project opened again, with the warnings opening gave."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        opened = load_project(project, trust=True)
        for step in opened.held():  # exports are not run on opening: run them, as History's Run export... does
            opened.run_held(step)
    return opened, [str(w.message) for w in caught if issubclass(w.category, UserWarning)]


# == Gate 1: workbook -> forecast round -> report ======================================================================

G1_PERIODS = pd.period_range("2010Q1", periods=40, freq="Q")
G1_MISSING = "2014Q2"  # a blank cell inside the active sample: it and the next quarter (its lag) are dropped
G1_SAMPLE = ("2011Q1", "2018Q4")
G1_FORECAST = ("2020Q1", "2021Q4")
G1_DATE = "2026-11-30"  # the report's date, fixed so that the reports of the three paths can be compared as text
G1_MADE = "2026-11-30T09:00:00"


def gate1_values() -> pd.DataFrame:
    """y, an AR(1) to 3 decimals, with one blank; x a second series; 2010Q1 to 2019Q4."""
    rng = np.random.default_rng(20261130)
    y = np.empty(len(G1_PERIODS))
    y[0] = 2.5
    for t in range(1, len(y)):
        y[t] = 1.0 + 0.6 * y[t - 1] + rng.normal(scale=0.25)
    frame = pd.DataFrame({"y": np.round(y, 3), "x": np.round(rng.normal(size=len(y)), 3)}, index=G1_PERIODS)
    frame.loc[pd.Period(G1_MISSING, "Q"), "y"] = np.nan
    return frame


def gate1_workbook(path: Path, frame: pd.DataFrame) -> Path:
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "macro"
    sheet.append(["time", "y", "x"])
    for period, row in frame.iterrows():
        sheet.append([str(period), None if math.isnan(row["y"]) else float(row["y"]), float(row["x"])])
    notes = book.create_sheet("notes")  # a second sheet of text: Load data reads the first
    notes.append(["note"])
    notes.append(["y is in billions of US dollars"])
    book.save(path)
    return path


def gate1_by_hand(frame: pd.DataFrame) -> dict:
    """The equation y = a + b y[-1] by least squares on the active sample with the blank's rows dropped, and its
    dynamic forecast from the last observation."""
    y = frame["y"]
    rows = pd.DataFrame({"y": y, "lag": y.shift(1)}).loc[pd.Period(G1_SAMPLE[0], "Q"):pd.Period(G1_SAMPLE[1], "Q")].dropna()
    X = np.column_stack([np.ones(len(rows)), rows["lag"].to_numpy()])
    (a, b), *_ = np.linalg.lstsq(X, rows["y"].to_numpy(), rcond=None)
    path, last = [], float(y.iloc[-1])
    for _ in pd.period_range(*G1_FORECAST, freq="Q"):
        last = a + b * last
        path.append(last)
    return {"params": [a, b], "nobs": len(rows), "forecast": path}


def gate1_steps(book: Path, report: Path) -> list:
    """The workflow as the desktop records it: each step a dialog's command."""
    return [LoadData(str(book), time="time", freq="Q"),
            SeriesInfo("data", "y", json.dumps({"units": "USD", "scale": 9, "label": "Output"})),
            SetSample("data", start=G1_SAMPLE[0], end=G1_SAMPLE[1]),
            FitEquation("y ~ y[-1]", name="fit"),
            Forecast("fit", *G1_FORECAST, dynamic=True, name="fc"),
            MakeRound("fc", "baseline", as_name="y", name="rnd", made=G1_MADE),
            MakeFanChart("rnd", uncertainty_from="forecast", name="fan"),
            EditData("data", json.dumps([["y", ["2012Q1"], 9.0]])),  # after fitting: fit, fc, rnd and fan are out of date
            ExportReport("fit, rnd, fan", path=str(report.with_suffix(".md")), title="Forecast round", date=G1_DATE),
            ExportReport("fit, rnd, fan", path=str(report.with_suffix(".xlsx")), title="Forecast round", date=G1_DATE)]


def gate1_summary(objects) -> dict:
    """What the three paths must agree on, as JSON: values, periods, units, sample, conventions."""
    data, fit, fc, rnd, fan = (objects[k] for k in ("data", "fit", "fc", "rnd", "fan"))
    y = data.variables["y"]
    prov = fit.provenance
    fc_frame = fc.to_frame()
    return {
        "data": {"periods": [str(p) for p in data.frame.index], "y": _floats(data.frame["y"]), "x": _floats(data.frame["x"]),
                 "units": y.units, "scale": int(y.scale), "label": y.label, "policy": (data.meta.vintage or {}).get("policy")},
        "fit": {"names": list(fit.params.names), "params": _floats(fit.params.values), "se": _floats(np.sqrt(np.diag(fit.params.cov))),
                "nobs": int(prov.nobs), "sample": list(prov.sample), "dropped": int(prov.dropped),
                "dropped_rows": json.loads(json.dumps(prov.dropped_rows)), "sample_source": prov.sample_source,
                "sample_definition": dict(prov.sample_definition or {}), "labels": json.loads(json.dumps(prov.labels)),
                "policy": (prov.vintage_request or {}).get("policy"), "fingerprint": prov.data_fingerprint},
        "fc": {"periods": [str(p) for p in fc_frame.index], "forecast": _floats(fc_frame["forecast"]), "se": _floats(fc_frame["se"]),
               "lower": _floats(fc_frame["lower"]), "upper": _floats(fc_frame["upper"])},
        "rnd": {"name": rnd.name, "periods": [str(p) for p in rnd.paths.index], "y": _floats(rnd.paths["y"]), "data_end": str(rnd.data_end),
                "made": rnd.made, "labels": json.loads(json.dumps(dict(rnd.labels))), "adjustments": len(rnd.adjustments)},
        "fan": {"periods": [str(p) for p in fan.parameters.index], "mode": _floats(fan.parameters["mode"]),
                "uncertainty": _floats(fan.parameters["uncertainty"]), "source": fan.provenance.spec.get("uncertainty", "")
                if isinstance(getattr(fan.provenance, "spec", None), dict) else ""},
    }


def _gate1_reports(report: Path) -> dict:
    md = report.with_suffix(".md").read_text(encoding="utf-8")
    return {"md": md, "cautions": CAUTION.findall(md), "xlsx": _excel_cells(report.with_suffix(".xlsx"))}


def _remove_reports(report: Path) -> None:
    for suffix in (".md", ".xlsx"):
        report.with_suffix(suffix).unlink(missing_ok=True)
    shutil.rmtree(report.parent / f"{report.name}_files", ignore_errors=True)


@pytest.fixture(scope="module")
def gate1(tmp_path_factory):
    """The workflow run every way; each path's summary, reports and warnings."""
    root = tmp_path_factory.mktemp("gate1")
    frame = gate1_values()
    book = gate1_workbook(root / "macro.xlsx", frame)
    report = root / "out" / "round"
    report.parent.mkdir()
    out: dict = {"frame": frame, "book": book, "report": report}

    # (a) the desktop's commands, as the dialogs run them
    session = Session()
    session.set_mode("manual")  # as the app: an edit marks what depends on it out of date, it is not recomputed
    for step in gate1_steps(book, report):
        session.run(step)
    out["session"] = session
    out["a"] = gate1_summary(session.objects)
    out["a reports"] = _gate1_reports(report)
    out["stale"] = dict(session.stale())

    # (b1) the session's script, in a fresh namespace in this process
    _remove_reports(report)
    script = session.script()
    out["script"] = script
    out["b1"] = gate1_summary(_run_script_in_namespace(script))
    out["b1 reports"] = _gate1_reports(report)

    # (b2) File > Export > Script with its inputs, in a fresh process
    _remove_reports(report)
    exported = export_script(session, root / "exported")
    _run_script_in_process(exported, "gate1_summary", root / "b2.json")
    out["b2"] = json.loads((root / "b2.json").read_text())
    out["b2 reports"] = _gate1_reports(report)

    # (c) the project saved and opened again: as saved, with the workbook deleted, with it changed
    project = save_project(session, root / "round.pymx")
    _remove_reports(report)
    opened, out["c warnings"] = _reopen(project)
    out["c"], out["c reports"], out["c stale"] = gate1_summary(opened.objects), _gate1_reports(report), dict(opened.stale())
    out["opened"] = opened

    moved = book.with_name("moved.xlsx")
    book.rename(moved)
    _remove_reports(report)
    deleted, out["c deleted warnings"] = _reopen(project)
    out["c deleted"], out["c deleted reports"] = gate1_summary(deleted.objects), _gate1_reports(report)

    changed = frame.copy()
    changed["y"] = changed["y"] + 1.0  # every value differs: the project must not read them
    gate1_workbook(book, changed)
    stamp = moved.stat().st_mtime + 120
    os.utime(book, (stamp, stamp))
    _remove_reports(report)
    reread, out["c changed warnings"] = _reopen(project)
    out["c changed"], out["c changed reports"] = gate1_summary(reread.objects), _gate1_reports(report)
    out["c changed history"] = [c for step in reread.history for c in step.cautions]
    with pytest.raises(InputFileChanged):  # the plain script reads the workbook itself: it stops rather than compute others
        _run_script_in_namespace(script)
    return out


PATHS1 = ["b1", "b2", "c", "c deleted", "c changed"]


@pytest.mark.parametrize("path", PATHS1)
def test_gate1_paths_agree_on_values_periods_units_and_sample(gate1, path):
    _agree(gate1["a"], gate1[path], path)


def test_gate1_by_hand(gate1):
    """Least squares and the dynamic forecast computed by hand; the sample, the rows dropped and the round's periods."""
    a, hand = gate1["a"], gate1_by_hand(gate1["frame"])
    np.testing.assert_allclose(a["fit"]["params"], hand["params"], rtol=1e-10)
    assert a["fit"]["names"] == ["const", "y[-1]"]
    assert a["fit"]["nobs"] == hand["nobs"] == 30
    assert a["fit"]["sample"] == list(G1_SAMPLE) and a["fit"]["dropped"] == 2
    assert a["fit"]["dropped_rows"]["rows"] == [["2014Q2", "missing"], ["2014Q3", "lag"]]
    assert a["fit"]["sample_source"] == "active sample of the dataset"
    assert a["fit"]["sample_definition"] == {"start": G1_SAMPLE[0], "end": G1_SAMPLE[1]}
    np.testing.assert_allclose(a["fc"]["forecast"], hand["forecast"], rtol=1e-10)
    assert a["data"]["units"] == "USD" and a["data"]["scale"] == 9 and a["data"]["label"] == "Output"
    assert a["fit"]["labels"]["y"]["units"] == "USD" and a["rnd"]["labels"]["y"]["units"] == "USD"
    assert a["data"]["y"][G1_PERIODS.get_loc(pd.Period("2012Q1", "Q"))] == 9.0  # the edit is in the data
    assert a["data"]["policy"] == "file" and a["fit"]["policy"] == "file"


def test_gate1_round_starts_after_the_history(gate1):
    a = gate1["a"]
    periods = list(map(str, pd.period_range(*G1_FORECAST, freq="Q")))
    assert a["rnd"]["periods"] == a["fc"]["periods"] == a["fan"]["periods"] == periods
    assert a["rnd"]["data_end"] == "2019Q4" == str(G1_PERIODS[-1])
    assert pd.Period(a["rnd"]["periods"][0], "Q") == pd.Period(a["rnd"]["data_end"], "Q") + 1
    assert a["rnd"]["made"] == G1_MADE and a["rnd"]["adjustments"] == 0
    np.testing.assert_allclose(a["rnd"]["y"], a["fc"]["forecast"], rtol=1e-12)
    np.testing.assert_allclose(a["fan"]["mode"], a["rnd"]["y"], rtol=1e-12)
    np.testing.assert_allclose(a["fan"]["uncertainty"], a["fc"]["se"], rtol=1e-12)


def test_gate1_every_path_reports_the_results_out_of_date(gate1):
    """The data were edited after fitting: the session says the results are out of date, and so does every report,
    each caution once, whichever path wrote it."""
    assert set(gate1["stale"]) == {"fit", "fc", "rnd", "fan"}
    assert set(gate1["c stale"]) == set(gate1["stale"])
    expected = sorted(f"{name} is out of date: {why}" for name, why in gate1["stale"].items() if name in ("fit", "rnd", "fan"))
    for path in ["a", *PATHS1]:  # with the workbook changed, the saved-copy caution too (checked below)
        assert sorted(c for c in gate1[f"{path} reports"]["cautions"] if not c.startswith("Using the saved copy")) == expected, path
    assert gate1["script"].count("report.caution(") == 2 * len(expected)  # Markdown and Excel


def test_gate1_reports_agree_and_hold_the_results(gate1):
    """The Markdown report is the same text whichever path wrote it; its tables and the Excel report's are the result
    objects' values; the Excel report's text cells are text, its numbers numbers, and nothing is a formula."""
    base = gate1["a reports"]
    for path in ["b1", "b2", "c", "c deleted"]:  # "c changed" adds a caution: see the next tests
        assert gate1[f"{path} reports"]["md"] == base["md"], path
        assert gate1[f"{path} reports"]["xlsx"] == base["xlsx"], path
    a = gate1["a"]
    md = base["md"]
    for period, value in zip(a["rnd"]["periods"], a["rnd"]["y"]):
        assert f"| {period} | {value:.4f} |" in md
    for name, value in zip(("const", r"y\[-1\]"), a["fit"]["params"]):
        assert re.search(rf"\| {name} \| {value:.4f} \|", md)
    assert "Sample: 2011Q1 to 2018Q4, 30 observations (2 dropped)" in md
    assert "data to 2019Q4" in md

    cells = base["xlsx"]
    assert not [c for c in cells if c[2] == "f"]  # no formulas
    assert all(t == "s" for _, v, t in cells if isinstance(v, str)), [c for c in cells if isinstance(c[1], str) and c[2] != "s"]
    assert all(t == "n" for _, v, t in cells if isinstance(v, (int, float)) and not isinstance(v, bool))
    sheets = {s for s, _, _ in cells}
    assert {"3 baseline", "4 baseline", "5 Fan chart of y baseline"} <= sheets  # the round's table and graph, the fan's table
    round_sheet = "3 baseline"
    rows = [(v, t) for s, v, t in cells if s == round_sheet]
    periods = [v for v, _ in rows if isinstance(v, str) and re.fullmatch(r"\d{4}Q\d", v)]
    numbers = [v for v, t in rows if t == "n"]
    assert periods == a["rnd"]["periods"]  # the periods are text, as written
    np.testing.assert_allclose(numbers, a["rnd"]["y"], rtol=1e-12)
    fan_sheet = "5 Fan chart of y baseline"
    fan_numbers = [v for s, v, t in cells if s == fan_sheet and t == "n"]
    np.testing.assert_allclose(fan_numbers[1::6], a["fan"]["mode"], rtol=1e-12)  # horizon, mode, uncertainty, skew, mean, median
    assert {v for s, v, t in cells if s == "Contents" and str(v).startswith("Caution:")} == {f"Caution: {c}" for c in base["cautions"]}


def test_gate1_reopened_without_the_workbook_uses_its_copy(gate1):
    assert not gate1["c warnings"], gate1["c warnings"]
    assert not any("saved copy" in w for w in gate1["c deleted warnings"]), gate1["c deleted warnings"]


def test_gate1_reopened_with_a_changed_workbook_says_so(gate1):
    """The project computes from its copy of the workbook as read, and says so when the workbook has changed; the
    plain script refuses (the fixture checks it), and the exported one reads its own copy."""
    notice = "Using the saved copy: the source file has changed since import"
    assert any(notice in w for w in gate1["c changed warnings"]), gate1["c changed warnings"]
    assert any(notice in c for c in gate1["c changed history"])
    said = gate1["c changed reports"]["cautions"]
    assert said[0].startswith(f"{notice} (macro.xlsx") and said[1:] == gate1["a reports"]["cautions"]


def test_gate1_report_reopened_with_a_changed_workbook_has_the_same_numbers_and_the_caution(gate1):
    """The report the reopened project writes again is the original with the saved-copy caution first in its cautions
    block: the same numbers, tables and other cautions, in Markdown and in Excel."""
    base, changed = gate1["a reports"], gate1["c changed reports"]
    notice = changed["cautions"][0]
    first = f"Caution: {base['cautions'][0]}"
    assert changed["md"] == base["md"].replace(first, f"Caution: {notice}\n\n{first}", 1)
    caution_cell = ("Contents", f"Caution: {notice}", "s")
    assert caution_cell in changed["xlsx"]
    assert [c for c in changed["xlsx"] if c != caution_cell] == base["xlsx"]


def test_gate1_make_round_dialog_gives_the_same_round(gate1):
    """The key step through its dialog, offscreen: the preview names the round's periods and the data's end, and OK
    makes the round the command made."""
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    from pymetrix.ui.qt import command_dialog

    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    session = Session()
    for step in gate1_steps(gate1["book"].with_name("moved.xlsx"), gate1["report"])[:5]:
        session.run(step)
    preview = MakeRound("fc", "baseline", as_name="y").preview_rows(session)
    assert preview["ok"] and preview["summary"] == "The round will hold 8 periods, 2020Q1 to 2021Q4."
    assert ["Last observed y", "2019Q4"] in preview["rows"]
    dialog = command_dialog(MakeRound, session)
    assert dialog.editors["forecast"].get() == "fc"
    dialog.editors["round_name"].set("baseline")
    dialog.editors["as_name"].set("y")
    dialog.editors["name"].set("rnd")
    QtWidgets.QApplication.processEvents()
    dialog.findChild(QtWidgets.QDialogButtonBox).button(QtWidgets.QDialogButtonBox.StandardButton.Ok).click()
    QtWidgets.QApplication.processEvents()
    assert getattr(dialog, "last_error", None) is None
    made = session["rnd"]
    assert dialog.result_value is made and made.name == "baseline" and str(made.data_end) == "2019Q4"
    assert [str(p) for p in made.paths.index] == gate1["a"]["rnd"]["periods"]
    np.testing.assert_allclose(made.paths["y"], gate1["a"]["rnd"]["y"], rtol=1e-12)
    recorded = session.history[-1].command
    assert isinstance(recorded, MakeRound) and recorded.made  # the time it was made, fixed for replay
    dialog.close()


# == Gate 2: vintage archive -> as-of nowcast -> revised outturn ======================================================

G2_AS_OF = "2024-08-01"  # between the release of 2024-07-20 (June's indicator) and that of 2024-08-15 (2024Q2's first figure)
G2_TARGET = "2024Q2"
G2_DATE = "2024-12-01"
# release day, the last month of the indicator and the last quarter of the target it publishes (None: indicator only)
G2_RELEASES = [("2024-02-15", "2024-01", "2023Q4"), ("2024-05-15", "2024-04", "2024Q1"), ("2024-07-20", "2024-06", None),
               ("2024-08-15", "2024-07", "2024Q2"), ("2024-11-15", "2024-10", "2024Q3")]
G2_REVISION = {"ip": 0.1, "gdp": 0.25}  # each figure is revised once, by this much, in the series' release after its first


def gate2_values() -> tuple[pd.Series, pd.Series]:
    """The indicator ip (monthly) and the target gdp (quarterly) as first published."""
    rng = np.random.default_rng(20241201)
    months = pd.period_range("2019-01", "2024-10", freq="M")
    ip = pd.Series(np.round(rng.normal(size=len(months)), 2), index=months)
    quarters = pd.period_range("2019Q1", "2024Q3", freq="Q")
    means = ip.groupby(ip.index.asfreq("Q")).mean()[quarters].to_numpy()
    gdp = pd.Series(np.round(0.5 + 0.8 * means + rng.normal(scale=0.2, size=len(quarters)), 2), index=quarters)
    return ip, gdp


def gate2_release(base: pd.Series, name: str, k: int) -> pd.Series:
    """``name`` as of release k (0-based): every period its releases to then published, the periods its previous release
    already had revised once (by ``G2_REVISION``); empty when release k does not publish it."""
    column = 1 if name == "ip" else 2
    cuts = [r[column] for r in G2_RELEASES[: k + 1] if r[column] is not None]
    if G2_RELEASES[k][column] is None:
        return pd.Series(dtype=float)
    freq = base.index.freq
    published = base[base.index <= pd.Period(cuts[-1], freq)]
    if len(cuts) == 1:
        return published
    return published + np.where(published.index <= pd.Period(cuts[-2], freq), G2_REVISION[name], 0.0)


def gate2_as_of(base: pd.Series, name: str, day: str) -> pd.Series:
    """``name`` as known on ``day``: its latest release on or before it."""
    column = 1 if name == "ip" else 2
    k = max(i for i, r in enumerate(G2_RELEASES) if r[0] <= day and r[column] is not None)
    return gate2_release(base, name, k)


def gate2_workbook(path: Path, ip: pd.Series, gdp: pd.Series) -> Path:
    """The vintage file: a sheet per frequency, a row per series, period, release day and value (long layout)."""
    book = openpyxl.Workbook()
    for i, (sheet, name, base) in enumerate((("monthly", "ip", ip), ("quarterly", "gdp", gdp))):
        ws = book.active if i == 0 else book.create_sheet()
        ws.title = sheet
        ws.append(["series", "period", "released", "value"])
        for k, (day, _, _) in enumerate(G2_RELEASES):
            for period, value in gate2_release(base, name, k).items():
                ws.append([name, str(period), day, round(float(value), 4)])
    book.save(path)
    return path


def gate2_by_hand(ip: pd.Series, gdp: pd.Series) -> dict:
    """The data as known on the day, the bridge equation on them by least squares and its nowcast (all three months
    of the quarter are out, so no month is filled in), and the target's first and latest figures."""
    ip_known, gdp_known = gate2_as_of(ip, "ip", G2_AS_OF), gate2_as_of(gdp, "gdp", G2_AS_OF)
    means = ip_known.groupby(ip_known.index.asfreq("Q")).mean()
    X = np.column_stack([np.ones(len(gdp_known)), means[gdp_known.index].to_numpy()])
    (a, b), *_ = np.linalg.lstsq(X, gdp_known.to_numpy(), rcond=None)
    target = pd.Period(G2_TARGET, "Q")
    return {"ip": ip_known, "gdp": gdp_known, "params": [a, b], "nowcast": a + b * means[target],
            "first": float(gdp[target]), "latest": float(gdp[target]) + G2_REVISION["gdp"]}


def gate2_steps(book: Path, report: Path) -> list:
    path = str(book)
    return [ImportVintages(path, sheet="monthly", name="vm", when=G2_AS_OF, dataset="m_asof"),
            ImportVintages(path, sheet="quarterly", name="vq", when=G2_AS_OF, dataset="q_asof"),
            FitBridge("gdp ~ ip", low="q_asof", high="m_asof", name="bridge"),
            CombineNowcasts("bridge", low="q_asof", high="m_asof", name="nowcast"),
            RunCode("q_latest = vq.latest()\nm_latest = vm.latest()"),
            *[BacktestNowcasts("bridge", "gdp", G2_TARGET, G2_TARGET, low="q_latest", high="m_latest", before=0, after=32, step=32,
                               benchmark="none", vintages="vm, vq", outturn=outturn, name=f"bt_{outturn}")
              for outturn in ("first", "latest")],
            RunCode("b_first = bt_first.as_backtest()\nb_latest = bt_latest.as_backtest()"),
            ExportReport("nowcast, bridge, bt_first, bt_latest", path=str(report), title="Nowcast", date=G2_DATE)]


def _vintage_request(request) -> dict:
    """A data request as recorded, with the file named by its name only (an exported script reads its own copy)."""
    out = json.loads(json.dumps(dict(request or {}), default=str))
    if "file" in out:
        out["file"] = Path(out["file"]).name
    return out


def _refusal(objects) -> str:
    try:
        objects["b_first"].compare(objects["b_latest"], "gdp", 32)
    except SpecificationError as exc:
        return str(exc)
    return ""


def gate2_summary(objects) -> dict:
    out: dict = {}
    for name in ("m_asof", "q_asof", "q_latest", "m_latest"):
        data = objects[name]
        column = data.frame[data.names[0]]
        out[name] = {"periods": [str(p) for p in column.dropna().index], "values": _floats(column.dropna()),
                     "vintage": _vintage_request(data.meta.vintage),
                     "variable vintage": str(getattr(data.variables[data.names[0]].vintage, "released", None))}
    bridge = objects["bridge"]
    prov = bridge.provenance
    out["bridge"] = {"params": _floats(bridge.params.values), "se": _floats(np.sqrt(np.diag(bridge.params.cov))), "nobs": int(prov.nobs),
                     "sample": list(prov.sample), "dropped": int(prov.dropped), "dropped_rows": json.loads(json.dumps(prov.dropped_rows)),
                     "data_vintages": {k: str(getattr(v, "released", None)) for k, v in prov.data_vintages.items()},
                     "vintage_request": _vintage_request(prov.vintage_request), "fingerprint": prov.data_fingerprint}
    nc = objects["nowcast"]
    out["nowcast"] = {"periods": [str(p) for p in nc.index], "values": _floats(nc)}
    for name in ("bt_first", "bt_latest"):
        bt = objects[name]
        rows = bt.nowcasts
        out[name] = {"dates": [str(d.date()) for d in rows["date"]], "quarters": [str(q) for q in rows["quarter"]],
                     "days": [int(d) for d in rows["days"]], "stage": list(rows["stage"]), "nowcast": _floats(rows["nowcast"]),
                     "actual": _floats(rows["actual"]), "error": _floats(rows["error"]), "vintage": list(rows["vintage"]),
                     "spec": json.loads(json.dumps(bt.provenance.spec, default=str)), "method": bt.provenance.method["type"],
                     "notes": list(bt.summary().notes)}
    out["refusal"] = _refusal(objects)
    return out


@pytest.fixture(scope="module")
def gate2(tmp_path_factory):
    """The workflow run every way; each path's summary, report and warnings."""
    root = tmp_path_factory.mktemp("gate2")
    ip, gdp = gate2_values()
    book = gate2_workbook(root / "vintages.xlsx", ip, gdp)
    report = root / "out" / "nowcast.md"
    report.parent.mkdir()
    out: dict = {"ip": ip, "gdp": gdp, "book": book, "report": report}

    def read_report() -> str:
        text = report.read_text(encoding="utf-8")
        report.unlink()
        return text

    # (a) the desktop's commands
    session = Session()
    session.set_mode("manual")
    for step in gate2_steps(book, report):
        session.run(step)
    out["session"] = session
    out["a"], out["a report"] = gate2_summary(session.objects), read_report()
    with pytest.raises(SpecificationError) as refused:  # Forecast > Evaluate > Compare backtests on the two outturns
        session.run(CompareBacktests("b_first", "b_latest", "gdp", horizon=32))
    out["a refusal"] = str(refused.value)

    # (b) the session's script in a fresh namespace; the exported script in a fresh process
    script = session.script()
    out["script"] = script
    out["b1"], out["b1 report"] = gate2_summary(_run_script_in_namespace(script)), read_report()
    exported = export_script(session, root / "exported")
    _run_script_in_process(exported, "gate2_summary", root / "b2.json")
    out["b2"], out["b2 report"] = json.loads((root / "b2.json").read_text()), read_report()

    # (c) the project reopened, then reopened again without the vintage file
    project = save_project(session, root / "nowcast.pymx")
    report.unlink(missing_ok=True)
    opened, out["c warnings"] = _reopen(project)
    out["c"], out["c report"] = gate2_summary(opened.objects), read_report()
    with pytest.raises(SpecificationError) as refused:
        opened.run(CompareBacktests("b_first", "b_latest", "gdp", horizon=32))
    out["c refusal"] = str(refused.value)
    moved = book.rename(book.with_name("moved.xlsx"))
    deleted, out["c deleted warnings"] = _reopen(project)
    out["c deleted"], out["c deleted report"] = gate2_summary(deleted.objects), read_report()
    gate2_workbook(book, ip + 1.0, gdp + 1.0)  # a vintage file of other figures where the file was
    stamp = moved.stat().st_mtime + 120
    os.utime(book, (stamp, stamp))
    changed, out["c changed warnings"] = _reopen(project)
    out["c changed"], out["c changed report"] = gate2_summary(changed.objects), read_report()
    out["c changed history"] = [c for step in changed.history for c in step.cautions]
    return out


PATHS2 = ["b1", "b2", "c", "c deleted", "c changed"]
G2_SAVED_COPY = "Using the saved copy: the source file has changed since import (vintages.xlsx); import it again to use the new data"


@pytest.mark.parametrize("path", PATHS2)
def test_gate2_paths_agree_on_vintages_sample_nowcast_and_outturns(gate2, path):
    _agree(gate2["a"], gate2[path], path)
    report = gate2["a report"]
    if path == "c changed":  # the same report, with the saved-copy caution at the top
        report = report.replace(f"*{G2_DATE}*\n", f"*{G2_DATE}*\n\nCaution: {G2_SAVED_COPY}\n", 1)
    assert gate2[f"{path} report"] == report, path


def test_gate2_uses_only_what_was_published_by_the_day(gate2):
    """As of 2024-08-01: the indicator from the release of 2024-07-20 (to June, its earlier months revised), the target
    from that of 2024-05-15 (to 2024Q1); nothing published later (July's indicator, 2024Q2's figure, the revisions of
    2024-08-15 and 2024-11-15) is used."""
    a, hand = gate2["a"], gate2_by_hand(gate2["ip"], gate2["gdp"])
    assert a["m_asof"]["periods"] == [str(p) for p in hand["ip"].index] and a["m_asof"]["periods"][-1] == "2024-06"
    assert a["q_asof"]["periods"] == [str(p) for p in hand["gdp"].index] and a["q_asof"]["periods"][-1] == "2024Q1"
    np.testing.assert_allclose(a["m_asof"]["values"], hand["ip"].to_numpy(), atol=1e-12)
    np.testing.assert_allclose(a["q_asof"]["values"], hand["gdp"].to_numpy(), atol=1e-12)
    assert a["m_asof"]["vintage"]["vintages"] == {"ip": "2024-07-20"} and a["q_asof"]["vintage"]["vintages"] == {"gdp": "2024-05-15"}
    for name in ("m_asof", "q_asof"):
        assert a[name]["vintage"]["policy"] == "as_of" and a[name]["vintage"]["date"] == G2_AS_OF
        assert a[name]["vintage"]["file"] == "vintages.xlsx"
    assert a["q_latest"]["periods"][-1] == "2024Q3" and a["q_latest"]["vintage"]["vintages"] == {"gdp": "2024-11-15"}
    assert a["bridge"]["data_vintages"] == {"gdp": "2024-05-15", "ip": "2024-07-20"}
    assert a["bridge"]["sample"] == ["2019Q1", "2024Q1"] and a["bridge"]["nobs"] == 21 and a["bridge"]["dropped"] == 3
    assert a["bridge"]["dropped_rows"]["rows"] == [["2024Q2", "missing"], ["2024Q3", "missing"], ["2024Q4", "missing"]]
    assert a["bridge"]["vintage_request"]["date"] == G2_AS_OF
    np.testing.assert_allclose(a["bridge"]["params"], hand["params"], rtol=1e-10)
    assert a["nowcast"]["periods"] == [G2_TARGET]
    np.testing.assert_allclose(a["nowcast"]["values"], [hand["nowcast"]], rtol=1e-10)
    assert f"Data as published on {G2_AS_OF}: historical vintage from vintages.xlsx" in gate2["a report"]
    assert "nowcast = pymetrix.nowcast.combine(" in gate2["script"]  # the result named nowcast does not hide pymetrix's


def test_gate2_the_backtest_on_the_day_is_the_nowcast(gate2):
    """The real-time backtest's nowcast on 2024-08-01, from the vintages, is the nowcast made from the as-of data; on
    the quarter's last day the indicator's vintage is that of 2024-05-15."""
    a, hand = gate2["a"], gate2_by_hand(gate2["ip"], gate2["gdp"])
    for name in ("bt_first", "bt_latest"):
        bt = a[name]
        assert bt["dates"] == ["2024-06-30", G2_AS_OF] and bt["days"] == [0, 32] and bt["quarters"] == [G2_TARGET] * 2
        assert bt["vintage"] == ["gdp 2024-05-15; ip 2024-05-15", "gdp 2024-05-15; ip 2024-07-20"]
        np.testing.assert_allclose(bt["nowcast"][1], hand["nowcast"], rtol=1e-10)
        assert bt["method"].startswith("real-time")
    np.testing.assert_allclose(a["bt_first"]["nowcast"], a["bt_latest"]["nowcast"], rtol=1e-12)


def test_gate2_outturns_first_release_and_latest_are_explicit(gate2):
    """The later release revised 2024Q2: scored against its first release and against the latest data, each error is
    that figure less the nowcast; each backtest records and reports which figure it was scored against."""
    a, hand = gate2["a"], gate2_by_hand(gate2["ip"], gate2["gdp"])
    np.testing.assert_allclose(a["bt_first"]["actual"], [hand["first"]] * 2, atol=1e-12)
    np.testing.assert_allclose(a["bt_latest"]["actual"], [hand["latest"]] * 2, atol=1e-12)
    for name in ("bt_first", "bt_latest"):
        np.testing.assert_allclose(a[name]["error"], np.subtract(a[name]["actual"], a[name]["nowcast"]), rtol=1e-12)
    assert a["bt_first"]["spec"]["outturn"] == "first release of gdp, from its vintages"
    assert a["bt_latest"]["spec"]["outturn"] == "the latest data (gdp in the quarterly data)"
    assert "Scored against: first release of gdp, from its vintages" in a["bt_first"]["notes"]
    assert "Scored against: the latest data (gdp in the quarterly data)" in a["bt_latest"]["notes"]
    report = gate2["a report"]
    assert report.count("Scored against: first release of gdp, from its vintages") == 1
    assert report.count("Scored against: the latest data (gdp in the quarterly data)") == 1


def test_gate2_mixing_outturns_is_refused_in_every_path(gate2):
    message = gate2["a refusal"]
    assert "different outturns" in message and "2024Q2" in message
    for path in ["a", *PATHS2]:
        assert "different outturns" in gate2[path]["refusal"], path
    assert gate2["c refusal"] == message
    assert "CompareBacktests" not in gate2["script"] and ".compare(" not in gate2["script"]  # the refused step is not recorded


def test_gate2_reopened_with_the_file_deleted_or_changed(gate2):
    """The project reads its copy of the vintage file (the paths above agree, so the numbers are as saved); when the
    file has changed since, each import step says so, as a data load does."""
    assert not gate2["c warnings"], gate2["c warnings"]
    assert not any("saved copy" in w for w in gate2["c deleted warnings"]), gate2["c deleted warnings"]
    assert len([w for w in gate2["c changed warnings"] if G2_SAVED_COPY in w]) == 2, gate2["c changed warnings"]  # both sheets
    assert len([c for c in gate2["c changed history"] if G2_SAVED_COPY in c]) == 2
    assert "Caution:" not in gate2["a report"]  # said only when the file has changed


def test_gate2_import_dialog_gives_the_as_of_data(gate2):
    """The key step through its dialog, offscreen: the preview says which release each series comes from on the day,
    and OK keeps the same vintages and as-of data as the command."""
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    from pymetrix.ui.qt import command_dialog

    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    book = gate2_workbook(gate2["book"].with_name("dialog.xlsx"), gate2["ip"], gate2["gdp"])
    preview = ImportVintages(str(book), sheet="monthly", name="vm", when=G2_AS_OF, dataset="m_asof").preview_rows(Session())
    assert preview["ok"] and f"As of {G2_AS_OF} (historical vintage): ip from the release of 2024-07-20" in preview["summary"]
    session = Session()
    dialog = command_dialog(ImportVintages, session)
    for field, value in (("path", str(book)), ("sheet", "monthly"), ("name", "vm"), ("when", G2_AS_OF), ("dataset", "m_asof")):
        dialog.editors[field].set(value)
    QtWidgets.QApplication.processEvents()
    dialog.findChild(QtWidgets.QDialogButtonBox).button(QtWidgets.QDialogButtonBox.StandardButton.Ok).click()
    QtWidgets.QApplication.processEvents()
    assert getattr(dialog, "last_error", None) is None
    data = session["m_asof"]
    column = data.frame["ip"].dropna()
    assert [str(p) for p in column.index] == gate2["a"]["m_asof"]["periods"]
    np.testing.assert_allclose(column.to_numpy(), gate2["a"]["m_asof"]["values"], rtol=1e-12)
    assert _vintage_request(data.meta.vintage)["vintages"] == {"ip": "2024-07-20"}
    dialog.close()
