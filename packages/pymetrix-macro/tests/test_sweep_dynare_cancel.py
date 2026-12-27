"""Dynare timing and deterministic shocks, optimiser convergence and cancellation, from an independent QA pass.

- ``predetermined_variables``: Dynare's timing shift (``k`` read as ``k(-1)``, ``k(+1)`` as ``k``), checked against the
  same model written in end-of-period timing; an undeclared name is refused naming the declaration.
- Deterministic shocks (``periods`` and ``values``) kept as ``shock_schedule``, usable as a ``Scenario`` and solved by
  ``perfect_foresight()``: the analytical path of tests/fixtures/dynare/deterministic_shock.mod, and Dynare 6.0's
  recorded perfect-foresight paths of tests/fixtures/dynare/nk_zlb_pf.mod (tests/fixtures/dynare-occbin-zlb.json).
  Clauses that cannot be carried over are import notes, shown with the commands and in Problems.
- ``Provenance.converged``: True or False whenever an optimiser ran, None when nothing was estimated; "Optimizer did
  not converge" in the result's summary, its step's History cautions, Problems and the default report.
- Cancel: the process scheduler starts nothing once cancelled and stops and reaps what runs (a parallel nowcast
  backtest, a parallel sweep); a late Cancel (during the last forecast origin) leaves the previous result, its version
  and History as they were.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, progress
from pymetrix.commands import BacktestNowcasts, ExportReport, FitBridge, FitEquation, FitStateSpace, RunBacktest, Session
from pymetrix.metadata import NOT_CONVERGED, is_result_caution, result_cautions
from pymetrix_macro.dynare import read_mod
from pymetrix.models.solvers import ModelError, PerfectForesight
from pymetrix.testing import fingerprint

CORE_TESTS = Path(__file__).resolve().parents[3] / "tests"  # the core tests' fixtures and helpers

FIXTURES = CORE_TESTS / "fixtures"
DYNARE = FIXTURES / "dynare"


def quarterly(**values):
    n = len(next(iter(values.values())))
    return Dataset.from_frame(pd.DataFrame(values, index=pd.period_range("1990Q1", periods=n, freq="Q")))


def session_with(**objects):
    s = Session()
    s.objects.update(objects)
    return s


@pytest.fixture(scope="module")
def ar_data():
    rng = np.random.default_rng(814)
    x, y = np.zeros((2, 144))
    for t in range(1, len(x)):
        x[t] = 0.73 * x[t - 1] + rng.normal(scale=0.4)
        y[t] = 0.25 * x[t - 1] + 0.52 * y[t - 1] + rng.normal(scale=0.4)
    return quarterly(x=x, y=y)


# --- predetermined_variables ------------------------------------------------------------------------------------------

def test_predetermined_timing_matches_the_end_of_period_model():
    shifted = read_mod(DYNARE / "predetermined_timing.mod")
    assert shifted.predetermined == ("k",)
    assert shifted.equations == ("k ~ rho*k[-1] + e", "y = k[-1]")
    control_text = (DYNARE / "predetermined_timing.mod").read_text().replace("predetermined_variables k;", "")
    control_text = control_text.replace("k(+1) = rho*k + e;", "k = rho*k(-1) + e;").replace("y = k;", "y = k(-1);")
    control = read_mod(control_text)
    a = shifted.solve().irf(3, shock_sd=shifted.shock_sd)
    b = control.solve().irf(3, shock_sd=control.shock_sd)
    np.testing.assert_allclose(a["y", "e"], [0.0, 1.0, 0.7, 0.49], atol=1e-12)  # inherited capital: no move on impact
    for v in ("k", "y"):
        np.testing.assert_allclose(a[v, "e"], b[v, "e"], atol=1e-12)


def test_predetermined_shift_reaches_leads_lags_and_model_locals():
    text = """var c k;
predetermined_variables k;
varexo e;
parameters a b;
a = 0.5; b = 0.2;
model(linear);
# kk = k(+1);
kk = a*k + b*k(-1) + e;
c = k + 0.5*c(+1);
end;
"""
    assert read_mod(text).equations == ("(k) ~ a*k[-1] + b*k[-2] + e", "c = k[-1] + 0.5*c[+1]")


def test_predetermined_name_not_declared_is_refused():
    text = (DYNARE / "predetermined_timing.mod").read_text().replace("predetermined_variables k;", "predetermined_variables q;")
    with pytest.raises(ModelError, match=r"predetermined_variables q.*x\(-1\)"):
        read_mod(text)


# --- deterministic shocks -----------------------------------------------------------------------------------------------

def test_deterministic_schedule_is_kept_and_solved():
    model = read_mod(DYNARE / "deterministic_shock.mod")
    assert model.shock_schedule == {"e": {1: 1.0, 2: 1.0}}
    assert model.import_notes == ()
    assert model.simulation_periods() == 4
    path = model.perfect_foresight().solved().frame["x"].to_numpy()
    np.testing.assert_allclose(path, [1.0, 1.7, 1.19, 0.833], atol=1e-10)
    # the schedule as a Scenario, dated, on data of one's own: the same path
    scenario = model.scenario("2020Q1")
    assert list(scenario.set["e"].index.astype(str)) == ["2020Q1", "2020Q2"]
    data = Dataset.from_frame(pd.DataFrame({"x": 0.0, "e": 0.0}, index=pd.period_range("2019Q1", "2021Q4", freq="Q")))
    solved = model.model.solve(data, ("2020Q1", "2020Q4"), scenario=scenario, solver=PerfectForesight(terminal="data"))
    np.testing.assert_allclose(solved.solved().frame["x"], [1.0, 1.7, 1.19, 0.833], atol=1e-10)


@pytest.mark.reference("read_mod", ref="Dynare perfect_foresight (recorded)", what="simulated paths", tol="1e-9")
@pytest.mark.parametrize("bound, key", [("false", "perfect_foresight_linear"), ("true", "perfect_foresight_floor")])
def test_schedule_of_the_zero_lower_bound_file_equals_dynare(bound, key):
    reference = json.loads((FIXTURES / "dynare-occbin-zlb.json").read_text(encoding="utf-8"))
    text = (DYNARE / "nk_zlb_pf.mod").read_text().replace("@#if withbound", f"@#define withbound = {bound}\n@#if withbound")
    model = read_mod(text)
    assert model.shock_schedule == {"ey": {1: -2.5, 2: -2.5, 3: -2.5, 4: -2.5}}
    frame = model.perfect_foresight().solved().frame[reference["variables"]].to_numpy()[:20]
    np.testing.assert_allclose(frame, np.array(reference[key]), atol=1e-9)


def test_schedule_clauses_lists_ranges_expressions_and_vectors():
    text = (DYNARE / "deterministic_shock.mod").read_text().replace(
        "values 1;", "values 1;\nvar e;\nperiods 3, 5:6 8;\nvalues (2*rho) [1 2] -0.5;")
    model = read_mod(text)
    assert model.shock_schedule == {"e": {1: 1.0, 2: 1.0, 3: 1.4, 5: 1.0, 6: 2.0, 8: -0.5}}
    assert model.import_notes == ()


def test_clauses_that_cannot_be_carried_over_are_said_at_import():
    from pymetrix.views import view_sections

    text = (DYNARE / "deterministic_shock.mod").read_text().replace(
        "values 1;", "values 1;\nvar e;\nperiods 3:4;\nvalues [1 2 3];\nend;\nmshocks;\nvar e;\nperiods 9;\nvalues 1.1;")
    text = text.replace("initval;", "endval;\n  x = 1;\nend;\ninitval;")
    model = read_mod(text)
    assert model.shock_schedule == {"e": {1: 1.0, 2: 1.0}}  # the readable clause kept
    notes = model.import_notes
    assert any("'periods 3:4; values [1 2 3]' for e" in n and "3 values for the 2 periods" in n for n in notes), notes
    assert any(n.startswith("mshocks: 'periods 9'") for n in notes), notes
    assert any(n.startswith("endval: 'x = 1'") for n in notes), notes
    commands = dict(view_sections(model))["Commands"]
    assert any("Not imported: shocks: 'periods 3:4" in n for n in commands.notes)
    assert "Shock schedule" in dict(view_sections(model))
    # the import step records them (History), and Problems lists them by model (result_cautions)
    assert result_cautions(model) == tuple(f"Not imported: {n}" for n in notes)


def test_import_step_records_the_import_notes(tmp_path):
    from pymetrix.commands.builtin import ImportDynare

    path = tmp_path / "pf.mod"
    path.write_text((DYNARE / "deterministic_shock.mod").read_text().replace("values 1;", "values 1;\nvar e;\nperiods 3:4;\nvalues [1 2 3];"))
    s = Session()
    model = s.run(ImportDynare(str(path), name="pf"))
    assert model.shock_schedule == {"e": {1: 1.0, 2: 1.0}}
    record = s.producer("pf")
    assert any(c.startswith("pf: Not imported: shocks: 'periods 3:4; values [1 2 3]' for e") for c in record.cautions), record.cautions


def test_learnt_in_option_is_a_note():
    text = (DYNARE / "deterministic_shock.mod").read_text().replace("shocks;", "shocks(learnt_in=2);")
    model = read_mod(text)
    assert model.shock_schedule == {"e": {1: 1.0, 2: 1.0}}
    assert any("learnt_in" in n for n in model.import_notes)


# --- convergence ---------------------------------------------------------------------------------------------------------

def _state_space(**kwargs):
    return FitStateSpace("s", "s = rho*s[-1] + e", "x = s", "e = sd", params="rho, sd", stationary="s", cov="none", **kwargs)


@pytest.fixture(scope="module")
def optimised(ar_data):
    s = session_with(data=ar_data)
    short = s.run(_state_space(max_iter=1, name="short"))
    long = s.run(_state_space(max_iter=250, name="long"))
    return s, short, long


def test_state_space_convergence_is_true_or_false_when_optimised(optimised):
    s, short, long = optimised
    assert (short.provenance.converged, long.provenance.converged) == (False, True)
    assert result_cautions(short) == (NOT_CONVERGED,) and result_cautions(long) == ()
    assert NOT_CONVERGED in short.summary().notes and NOT_CONVERGED not in long.summary().notes


def test_fixed_calibration_has_no_convergence(ar_data):
    """Every parameter fixed (nothing optimised), or filtered at given values: converged is None, and no caution."""
    s = session_with(data=ar_data)
    command = _state_space(fixed="rho=0.7, sd=0.4", name="fixed")
    fixed = s.run(command)
    filtered = command._spec().filter(ar_data, {"rho": 0.7, "sd": 0.4})
    for fit in (fixed, filtered):
        assert fit.provenance.converged is None and result_cautions(fit) == () and "converged" not in fit.stats
    assert not any(is_result_caution(c) for c in s.producer("fixed").cautions)


def test_non_convergence_reaches_history_views_and_the_report(optimised, tmp_path):
    from pymetrix.views import view_sections

    s, short, long = optimised
    record, good = s.producer("short"), s.producer("long")
    assert f"short: {NOT_CONVERGED}" in record.cautions and is_result_caution(record.cautions[-1])
    assert not any(is_result_caution(c) for c in good.cautions)
    first = next(v for _, v in view_sections(short) if hasattr(v, "notes"))
    assert NOT_CONVERGED in first.notes
    path = tmp_path / "report.md"
    s.run(ExportReport("short, long", path=str(path)))
    text = path.read_text()
    assert f"Caution: short: {NOT_CONVERGED}" in text and "long: Optimizer" not in text


def test_problems_panel_lists_the_fit_that_did_not_converge(optimised, tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication, QDockWidget

    from pymetrix.ui.qt import main_window

    s, _, _ = optimised
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = main_window(s)
    try:
        problems = window.findChild(QDockWidget, "problems").widget()
        rows = [(problems.topLevelItem(i).text(0), problems.topLevelItem(i).text(1)) for i in range(problems.topLevelItemCount())]
        assert ("short", NOT_CONVERGED) in rows and not any(subject == "long" for subject, _ in rows), rows
        assert not any(message.startswith("used short:") for _, message in rows)  # by result, not as a used input
    finally:
        window.deleteLater()
        app.processEvents()


def test_iterated_gmm_says_whether_it_settled():
    from pymetrix import GMM, Equation

    rng = np.random.default_rng(3)
    n = 400
    z1, z2, w, v = rng.normal(size=(4, n))
    x = 0.8 * z1 + 0.5 * z2 + 0.3 * w + v
    y = 1.0 + 2.0 * x - 0.5 * w + (0.6 * v + rng.normal(size=n)) * (1 + 0.5 * np.abs(z1))
    data = Dataset.from_frame(pd.DataFrame({"id": range(n), "y": y, "x": x, "w": w, "z1": z1, "z2": z2}), entity="id")
    eq = Equation("y ~ x + w")
    one = eq.fit(data, method=GMM(instruments=["w", "z1", "z2"], steps="iterated", max_iter=1))
    full = eq.fit(data, method=GMM(instruments=["w", "z1", "z2"], steps="iterated"))
    two = eq.fit(data, method=GMM(instruments=["w", "z1", "z2"]))
    assert (one.provenance.converged, full.provenance.converged, two.provenance.converged) == (False, True, True)
    from pymetrix.views import view_sections

    first = next(v for _, v in view_sections(one) if hasattr(v, "notes"))
    assert first.notes[0] == NOT_CONVERGED  # whichever estimator: the shared note on the result's summary
    assert NOT_CONVERGED not in next(v for _, v in view_sections(full) if hasattr(v, "notes")).notes


def test_markov_switching_var_and_factor_analysis_record_convergence():
    from pymetrix import FactorModel
    from pymetrix.ms_var import MSVAR

    rng = np.random.default_rng(5)
    regime = (np.arange(200) // 50) % 2
    y = np.where(regime, 2.0, -1.0)[:, None] + rng.normal(size=(200, 2))
    data = quarterly(a=y[:, 0], b=y[:, 1])
    fit = MSVAR(["a", "b"], regimes=2, lags=0).fit(data, starts=2, seed=1)
    assert isinstance(fit.provenance.converged, bool)
    f = rng.normal(size=(300, 1))
    frame = f @ np.array([[0.9, 0.8, 0.7, 0.6]]) + 0.5 * rng.normal(size=(300, 4))
    fa = FactorModel([f"s{i}" for i in range(4)], factors=1).fit(quarterly(**{f"s{i}": frame[:, i] for i in range(4)}))
    assert fa.provenance.converged is True


# --- the process scheduler and cancellation -----------------------------------------------------------------------------

def _spawn_cancelling(monkeypatch, task, after=1):
    from pymetrix import _processes

    original = _processes.subprocess.Popen
    children = []

    def spawn(*args, **kwargs):
        child = original(*args, **kwargs)
        children.append(child)
        if len(children) == after:
            task.cancel()
        return child

    monkeypatch.setattr(_processes.subprocess, "Popen", spawn)
    return children


def test_scheduler_starts_nothing_more_once_cancelled_and_reaps_what_runs(monkeypatch):
    from pymetrix._processes import run_in_processes

    started = time.perf_counter()
    with progress.task() as task:
        children = _spawn_cancelling(monkeypatch, task)
        with pytest.raises(progress.Cancelled):
            run_in_processes([(time.sleep, (20,))] * 4, 2, what="sleep")
    assert len(children) == 1  # the second was never started
    assert all(c.poll() is not None for c in children)  # stopped and reaped
    assert time.perf_counter() - started < 15


def test_scheduler_stops_the_others_when_the_progress_callback_raises():
    from pymetrix import _processes

    seen = []
    original = _processes.subprocess.Popen

    class Boom(RuntimeError):
        pass

    def done(j, value):
        raise Boom("stop")

    def spawn(*args, **kwargs):
        child = original(*args, **kwargs)
        seen.append(child)
        return child

    _processes.subprocess.Popen = spawn
    try:
        with pytest.raises(Boom):
            _processes.run_in_processes([(abs, (-1,)), (time.sleep, (20,))], 2, done, what="mixed")
    finally:
        _processes.subprocess.Popen = original
    assert len(seen) == 2 and all(c.poll() is not None for c in seen)


def _nowcast_session():
    q = Dataset.example("sample_macro").derive(gy="400*dlog(y)")
    m = Dataset.example("sample_monthly").derive(gr="1200*dlog(retail)")
    s = session_with(quarterly=q, monthly=m)
    s.run(FitBridge("gy ~ gr + pmi", "quarterly", high="monthly"))
    return s


def _nowcasts(workers):
    return BacktestNowcasts("bridge", "gy", "2023Q3", "2023Q4", low="quarterly", high="monthly", before=40, after=0, step=40,
                            benchmark="none", workers=workers)


def test_parallel_nowcast_backtest_cancel_keeps_the_previous_result(monkeypatch):
    s = _nowcast_session()
    command = _nowcasts(2)
    old = s.run(_nowcasts(1))
    history, versions = len(s.history), dict(s.versions)
    with monkeypatch.context() as patch, progress.task() as task:
        children = _spawn_cancelling(patch, task)
        with pytest.raises(progress.Cancelled):
            s.run(command)
    assert len(children) == 1 and all(c.poll() is not None for c in children)
    assert s[command.name] is old and len(s.history) == history and s.versions == versions
    retry = s.run(command)
    pd.testing.assert_frame_equal(retry.nowcasts, old.nowcasts)
    assert len(s.history) == history + 1


def test_parallel_sweep_cancel_starts_no_more_runs(monkeypatch):
    from pymetrix import sweep, templates

    nk = templates.new_keynesian()
    with progress.task() as task:
        children = _spawn_cancelling(monkeypatch, task)
        with pytest.raises(progress.Cancelled):
            sweep(nk, {"phi_pi": [1.2, 1.5, 2.0, 2.5]}, what="irf", periods=4, workers=2)
    assert len(children) == 1 and all(c.poll() is not None for c in children)


class _CancelAt:
    """Cancel the task at the ``at``-th progress message starting with ``prefix``, just after it is reported."""

    def __init__(self, monkeypatch, task, prefix, at):
        self.seen = []
        original = progress.report

        def report(fraction=None, message=""):
            original(fraction, message)
            if message.startswith(prefix):
                self.seen.append(message)
                if len(self.seen) == at:
                    task.cancel()

        monkeypatch.setattr(progress, "report", report)


@pytest.mark.parametrize("at", [1, 2, 4], ids=["early", "middle", "last origin"])
def test_backtest_cancel_keeps_the_previous_result(ar_data, monkeypatch, at):
    s = session_with(data=ar_data)
    s.run(FitEquation("x ~ x[-1]", name="fit"))
    command = RunBacktest("fit", "2013Q1", "2013Q4", horizon=2)  # four origins
    existing = s.run(command)
    history, versions = len(s.history), dict(s.versions)
    with monkeypatch.context() as patch, progress.task() as task:
        hook = _CancelAt(patch, task, "forecast origin ", at)
        with pytest.raises(progress.Cancelled):
            s.run(command)
    assert len(hook.seen) == at
    assert s[command.name] is existing and len(s.history) == history and s.versions == versions
    assert fingerprint(s.run(command)) == fingerprint(existing)


def test_late_cancel_is_caught_by_the_session_before_publishing(ar_data, monkeypatch):
    """The session's last check: a step that reported, cancelled after its last report, is taken back, whatever the
    command (here the backtest's own final check is taken away)."""
    s = session_with(data=ar_data)
    s.run(FitEquation("x ~ x[-1]", name="fit"))
    command = RunBacktest("fit", "2013Q1", "2013Q4", horizon=2)
    existing = s.run(command)
    history = len(s.history)
    monkeypatch.setattr(progress, "check", lambda: None)  # the loop's own last check, gone
    with monkeypatch.context() as patch, progress.task() as task:
        _CancelAt(patch, task, "forecast origin ", 4)
        with pytest.raises(progress.Cancelled):
            s.run(command)
    assert s[command.name] is existing and len(s.history) == history


def test_a_step_that_never_reports_still_finishes_and_is_recorded(ar_data):
    s = session_with(data=ar_data)
    with progress.task() as task:
        task.cancel()  # pressed while a step that cannot stop runs: it finishes, and is recorded (as before)
        fit = s.run(FitEquation("x ~ x[-1]", name="fit"))
    assert s["fit"] is fit and s.history[-1].ok
