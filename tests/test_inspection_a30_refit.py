"""inspect_project on the real projects pymetrix 0.1.0a30 saved with growth at risk (tests/fixtures/projects/gar_*_a30.pymx,
made by make_gar_a30.py): the removed step's status and message, and explicit refit instructions written from the
step's own fields (the at_risk call, and what changed since 0.1.0a30), with nothing run or refitted and the files'
bytes unchanged (issue #21)."""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
from pathlib import Path

import pytest

import pymetrix
from pymetrix.inspection import _at_risk_refit

PROJECTS = Path(__file__).parent / "fixtures" / "projects"
# fixture -> (the removed step's index and identifier, the steps' statuses)
A30 = {"gar_dialog_a30.pymx": (3, "pymetrix:fit_growth_at_risk", ["ok", "ok", "ok", "removed", "ok"]),
       "gar_call_a30.pymx": (3, "pymetrix:growth_at_risk", ["ok", "ok", "ok", "removed", "blocked", "ok"])}
CALL = 'gar = at_risk(data, "dly", ["dly", "dli"], horizons=[1, 4])'


@pytest.fixture
def nothing_runs(monkeypatch):
    """Inspection must not replay a step, fit at risk or unpickle the saved result."""
    import pickle

    import pymetrix.commands.project as project
    import pymetrix.quantile_risk as quantile_risk

    def refuse(*args, **kwargs):
        raise AssertionError("inspection ran or refitted something")

    monkeypatch.setattr(project, "_replay", refuse)
    monkeypatch.setattr(quantile_risk, "at_risk", refuse)
    monkeypatch.setattr(pickle, "loads", refuse)


@pytest.mark.parametrize("name", list(A30))
def test_an_a30_growth_at_risk_project_is_inspected_with_the_refit_written_out(name, nothing_runs):
    index, removed, statuses = A30[name]
    path = PROJECTS / name  # the fixture itself, read in place: inspection never writes
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    report = pymetrix.inspect_project(path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before == report["sha256"]
    assert json.loads(json.dumps(report)) == report
    assert report["saved_by"]["pymetrix"] == "0.1.0a30" and report["readable"] and not report["ok"]
    assert [s["status"] for s in report["steps"]] == statuses
    step = report["steps"][index]
    assert step["id"] == removed or step.get("call") == removed
    assert step["message"].endswith("was removed in pymetrix 0.1.0a31") and removed in step["message"]
    refit = step["refit"]
    assert refit["code"] == CALL and refit["function"] == "pymetrix:at_risk" and refit["output"] == "gar"
    assert refit["arguments"] == {"data": "data", "outcome": "dly", "regressors": ["dly", "dli"], "horizons": [1, 4]}
    assert refit["changed_since"] == "0.1.0a30" and "pymetrix:fit_at_risk" in refit["dialog"]
    changes = {c["what"]: c for c in refit["changes"]}
    assert changes["the outcome's argument"]["was"] == "growth=" and changes["the outcome's argument"]["now"] == "outcome="
    assert '"at risk"' in changes["the quantile column of the result's at_risk()"]["now"]
    for what in ("the quantiles the skewed t is matched to", "the future outcome", "the tail at_risk() reports",
                 "the distribution fitted", "the skewed t's quantiles, distribution function and expected shortfall",
                 "each period's skewed-t fit"):
        assert what in changes and all(changes[what][k] for k in ("was", "now", "effect"))
    assert step["remediation"].startswith(f"refit with {CALL}") and "nothing was refitted" in step["remediation"]
    assert len(report["problems"]) == statuses.count("removed") + statuses.count("blocked") and CALL in report["problems"][0]
    assert report["saved_results"]["count"] == 0 or report["saved_results"]["reused"] is False


def test_the_written_call_is_one_at_risk_accepts():
    """The call parses, and binds to at_risk's signature as written (its arguments by name and position)."""
    from pymetrix import at_risk

    call = ast.parse(CALL).body[0].value
    assert isinstance(call, ast.Call) and call.func.id == "at_risk"
    args = [ast.literal_eval(a) if not isinstance(a, ast.Name) else a.id for a in call.args]
    kwargs = {k.arg: ast.literal_eval(k.value) for k in call.keywords}
    bound = inspect.signature(at_risk).bind(*args, **kwargs)
    assert bound.arguments["outcome"] == "dly" and bound.arguments["regressors"] == ["dly", "dli"]


def test_other_quantiles_keep_a30s_matched_four_and_a_dialog_step_without_its_call_is_read_from_its_fields():
    entry = {"id": "pymetrix:call", "fields": {"function": "pymetrix:growth_at_risk", "output": "risk",
             "arguments": {"data": {"$ref": "macro"}, "growth": "g", "regressors": ["nfci"], "horizons": [4],
                           "quantiles": {"$tuple": [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]}, "span": None}}}
    refit = _at_risk_refit(entry)
    assert refit["code"] == ('risk = at_risk(macro, "g", ["nfci"], horizons=[4], quantiles=[0.05, 0.1, 0.25, 0.5, 0.75, '
                             '0.9, 0.95], matched=[0.05, 0.25, 0.75, 0.95])')
    old_dialog = {"id": "pymetrix:fit_growth_at_risk", "command": "FitGrowthAtRisk",
                  "fields": {"growth": "dly", "predictors": "dly, dli", "data": "data", "horizons": "1, 4", "start": "2000Q1",
                             "end": "", "name": "gar", "quantiles": "0.05, 0.25, 0.5, 0.75, 0.95"}}
    refit = _at_risk_refit(old_dialog)
    assert refit["code"] == 'gar = at_risk(data, "dly", ["dly", "dli"], horizons=[1, 4], span=["2000Q1", None])'
    assert _at_risk_refit({"id": "pymetrix:fit_growth_at_risk", "fields": {}}) is None


def test_typed_code_using_the_removed_result_is_marked_blocked(nothing_runs):
    """gar_call_a30's ``risk = gar.at_risk()`` uses what the removed call made: blocked, naming it, the step behind it
    and the refit, as opening the project keeps it unrun."""
    report = pymetrix.inspect_project(PROJECTS / "gar_call_a30.pymx")
    step = report["steps"][4]
    assert step["id"] == "pymetrix:run_code" and step["status"] == "blocked"
    assert step["needs"] == ["gar"] and step["blocked_by"] == [3]
    assert step["message"] == "it uses gar, made by step 3, which cannot run here"
    assert step["remediation"].startswith(f"refit step 3 first with {CALL}") and '"at risk"' in step["remediation"]
    assert report["steps"][5]["status"] == "ok"  # dly ~ dli does not use gar


@pytest.mark.parametrize("name", list(A30))
def test_inspection_and_opening_agree_on_what_cannot_run(name, tmp_path):
    import shutil

    from pymetrix.commands import load_project

    path = tmp_path / name
    shutil.copy(PROJECTS / name, path)
    report = pymetrix.inspect_project(path)
    opened = load_project(path, trust=True)
    assert [s["status"] not in ("ok", "migrated") for s in report["steps"]] == [r.skipped for r in opened.history]


def _project(tmp_path, extra):
    """The a30 call project with ``extra`` steps after it."""
    import zipfile

    path = tmp_path / "chain.pymx"
    with zipfile.ZipFile(PROJECTS / "gar_call_a30.pymx") as old, zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as new:
        for item in old.infolist():
            data = old.read(item.filename)
            if item.filename == "commands.json":
                data = json.dumps(json.loads(data) + extra).encode()
            new.writestr(item, data)
    return path


def _code(code, outputs):
    return {"id": "pymetrix:run_code", "version": 1, "command": "RunCode", "fields": {"code": code, "source": "script"},
            "outputs": outputs}


def test_a_chain_is_traced_to_the_step_behind_it_and_a_steps_own_reason_comes_first(tmp_path, nothing_runs):
    extra = [_code("worst = risk.min()", ["worst"]),            # 6: uses risk, which uses gar
             _code("garden = 1", ["garden"]),                   # 7: a longer name is not gar
             {"id": "pymetrix:call", "version": 2, "command": "Call", "outputs": ["mf"],
              "fields": {"function": "mixedfreq:imaginary", "version": 1, "receiver": None, "output": "mf",
                         "arguments": {"low": {"$ref": "worst"}}}},  # 8: its own plugin is missing, and it uses worst
             _code("x = mf", ["x"])]                            # 9: uses what step 8 would have made
    report = pymetrix.inspect_project(_project(tmp_path, extra))
    steps = report["steps"]
    assert steps[6]["status"] == "blocked" and steps[6]["needs"] == ["risk"] and steps[6]["blocked_by"] == [3]
    assert steps[7]["status"] == "ok"
    assert steps[8]["status"] == "missing plugin" and "needs" not in steps[8]
    assert steps[9]["status"] == "blocked" and steps[9]["needs"] == ["mf"] and steps[9]["blocked_by"] == [8]
    assert steps[9]["remediation"].startswith("make step 8 run first (") and "mixedfreq" in steps[9]["remediation"]
