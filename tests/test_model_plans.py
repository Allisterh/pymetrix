"""Model plans and structured solver failures (issue #22): ``Model.plan`` says, period by period and without solving,
which equation each hold or fix replaces, which instrument is free and when the original equation resumes;
``Solution.convergence`` has standard columns whatever the solver, and a missing diagnostic never reads as success;
``ModelError.code`` and ``ModelError.details`` are the stable reasons an application reads instead of the message."""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest

import pymetrix
from pymetrix import Dataset, Equation, Fallback, FirstOrder, GaussSeidel, Model, Newton, PerfectForesight, Scenario
from pymetrix.errors import MODEL_ERROR_CODES, ModelError
from pymetrix.models.model import CONVERGENCE_COLUMNS, REASON_COLUMNS, standard_convergence
from pymetrix.models.model_plan import ModelPlan

SPAN = ("2021Q1", "2021Q4")


def _model():
    return Model([Equation("c = 0.5*y + 0.3*c[-1] + z", name="cons"), Equation("y = c + g", name="gdp")])


def _data(changes=None):
    index = pd.period_range("2020Q1", periods=12, freq="Q", name="time")
    frame = pd.DataFrame({"c": 1.0, "y": 2.0, "g": 1.0, "z": 0.1}, index=index)
    for (name, period), value in (changes or {}).items():
        frame.loc[period, name] = value
    return Dataset.from_frame(frame)


def _codes_are_documented(*errors):
    for e in errors:
        assert e.code in MODEL_ERROR_CODES


# 1. a partial hold for two periods; the original equation resumes on the third


def test_a_two_period_hold_resumes_its_equation_on_the_third_and_the_solve_agrees():
    model, data = _model(), _data()
    before = data.frame.copy()
    scenario = Scenario(hold={"c": {"2021Q1": 1.5, "2021Q2": 1.6}}, free=["z"], partial=True)
    plan = model.plan(data, SPAN, scenario=scenario)
    assert isinstance(plan, ModelPlan) and plan.ok and plan.solver == "Newton()"
    assert plan.changes.to_dict("records") == [{"variable": "c", "kind": "hold", "replaces": "cons", "instrument": "z",
                                                "first": "2021Q1", "last": "2021Q2", "resumes": "2021Q3"}]
    assert list(plan.periods["held"]) == ["c", "c", "", ""]
    assert list(plan.periods["instruments"]) == ["z", "z", "", ""]
    assert list(plan.periods["replaced"]) == ["cons", "cons", "", ""]
    assert list(plan.periods["resumes"]) == ["", "", "cons", ""]
    assert list(plan.periods["equations"]) == list(plan.periods["unknowns"]) == [2, 2, 2, 2]
    pd.testing.assert_frame_equal(data.frame, before)  # the plan changes nothing

    solved = model.solve(data, SPAN, scenario=scenario).frame
    held = plan.periods.index[plan.periods["held"] == "c"]
    free = plan.periods.index[plan.periods["held"] == ""]
    assert np.allclose(solved.loc[held, "c"], [1.5, 1.6])  # held where the plan says...
    assert not np.allclose(solved.loc[held, "z"], 0.1)  # ...with z the instrument that moves
    assert np.allclose(solved.loc[free, "z"], 0.1)  # from the third period z is the data's again...
    for p in free:  # ...and the consumption equation determines c
        c, y, lag = solved.loc[p, "c"], solved.loc[p, "y"], solved.loc[p - 1, "c"]
        assert c == pytest.approx(0.5 * y + 0.3 * lag + 0.1, abs=1e-10)


def test_the_plans_periods_are_the_realised_solves_periods_equation_by_equation():
    """Effective dated equations: in each period the plan's replaced equation is off, its instrument moves and the
    equations it says are solved hold in the realised solve; from the third period the original equation is back."""
    model, data = _model(), _data()
    scenario = Scenario(hold={"c": {"2021Q1": 1.5, "2021Q2": 1.6}}, free=["z"], partial=True)
    plan = model.plan(data, SPAN, scenario=scenario)
    solution = model.solve(data, SPAN, scenario=scenario)
    table = solution.convergence
    assert list(plan.periods.index) == list(table.index)
    assert set(table["status"]) == {"converged"} and set(table["requested"]) == set(table["solver"]) == {plan.solver}
    assert list(table["reason"]) == [""] * 4
    solved = solution.frame
    for period, row in plan.periods.iterrows():
        c, y, z = (solved.loc[period, v] for v in ("c", "y", "z"))
        lag = solved.loc[period - 1, "c"]
        cons = c - (0.5 * y + 0.3 * lag + z)
        assert y == pytest.approx(c + 1.0, abs=1e-10)  # gdp: never replaced
        if row["replaced"] == "cons":  # replaced: the hold determines c, the instrument z closes cons
            assert row["held"] == "c" and row["instruments"] == "z"
            assert c == pytest.approx({"2021Q1": 1.5, "2021Q2": 1.6}[str(period)])
            assert z != pytest.approx(0.1) and cons == pytest.approx(0.0, abs=1e-10)
        else:  # in force: cons determines c with z the data's
            assert row["held"] == row["instruments"] == "" and z == pytest.approx(0.1)
            assert cons == pytest.approx(0.0, abs=1e-10)
    assert list(plan.periods["resumes"]) == ["", "", "cons", ""]


def test_a_fix_drops_its_equation_and_the_plan_says_so():
    plan = _model().plan(_data(), SPAN, scenario=Scenario(fix={"c": {"2021Q2": 1.2}}, partial=True))
    row = plan.changes.iloc[0]
    assert (row["kind"], row["replaces"], row["instrument"], row["first"], row["resumes"]) == ("fix", "cons", "", "2021Q2", "2021Q3")
    assert list(plan.periods["equations"]) == [2, 1, 2, 2]


# 2. missing inputs and infeasible targets, by variable and period; leads refused before solving


def test_a_missing_input_is_named_by_variable_and_period_in_the_plan_and_the_solve():
    model, data = _model(), _data({("g", "2021Q3"): np.nan})
    plan = model.plan(data, SPAN)
    [issue] = plan.issues
    assert (issue.code, issue.details["variable"], issue.details["period"], issue.details["role"]) == \
        ("missing_input", "g", "2021Q3", "exogenous")
    assert list(plan.periods["issues"]) == ["", "", "missing_input", ""]
    with pytest.raises(ModelError) as info:
        model.solve(data, SPAN)
    assert (info.value.code, info.value.details["variable"], info.value.details["period"]) == ("missing_input", "g", "2021Q3")
    assert list(info.value.convergence["status"]) == ["converged", "converged", "failed"]


def test_a_held_variable_without_a_value_is_a_missing_input():
    with pytest.raises(ModelError) as info:
        _model().solve(_data({("c", "2021Q1"): np.nan, ("c", "2021Q2"): np.nan}), ("2021Q1", "2021Q2"), scenario=Scenario(hold={"c": {"2021Q1": 1.5}}, free=["z"]))
    assert info.value.code == "missing_input"
    assert (info.value.details["variable"], info.value.details["period"], info.value.details["role"]) == ("c", "2021Q2", "held")
    assert info.value.details["periods"] == ["2021Q2"]


def test_a_hold_whose_instrument_does_not_enter_is_infeasible_before_solving():
    # z enters only lagged: in the period held, nothing it can move reaches c
    model = Model([Equation("c = 0.5*y + 0.3*c[-1]", name="cons"), Equation("y = c + g + z[-1]", name="gdp")])
    data = _data()
    scenario = Scenario(hold={"c": {"2021Q2": 1.5}}, free=["z"], partial=True)
    plan = model.plan(data, SPAN, scenario=scenario)
    [issue] = plan.issues
    assert issue.code == "infeasible_hold"
    assert {k: issue.details[k] for k in ("variable", "instrument", "period", "equation", "reason")} == \
        {"variable": "c", "instrument": "z", "period": "2021Q2", "equation": "cons", "reason": "structural"}
    with pytest.raises(ModelError) as info:
        model.solve(data, SPAN, scenario=scenario)
    assert info.value.code == "infeasible_hold" and info.value.details["period"] == "2021Q2"
    assert not hasattr(info.value, "convergence")  # refused before any period was solved


def test_a_target_out_of_the_instruments_reach_is_infeasible_at_its_period():
    model = Model([Equation("s = exp(u)", name="supply"), Equation("y = s + g", name="gdp")])
    index = pd.period_range("2020Q1", periods=12, freq="Q", name="time")
    data = Dataset.from_frame(pd.DataFrame({"s": 1.0, "y": 2.0, "g": 1.0, "u": 0.0}, index=index))
    scenario = Scenario(hold={"s": {"2021Q2": -1.0}}, free=["u"], partial=True)
    assert model.plan(data, SPAN, scenario=scenario).ok  # the instrument enters: only the solve can tell
    with pytest.raises(ModelError) as info:
        model.solve(data, SPAN, scenario=scenario)
    details = info.value.details
    assert info.value.code == "infeasible_hold"
    assert (details["variable"], details["instrument"], details["period"], details["reason"]) == ("s", "u", "2021Q2", "no_solution")
    assert details["solver_code"] in MODEL_ERROR_CODES and details["solver"] == "Newton()"
    assert list(info.value.convergence["status"]) == ["converged", "failed"]


def test_a_solver_that_cannot_hold_is_refused_before_solving():
    scenario = Scenario(hold={"c": {"2021Q3": 1.5}}, free=["z"], partial=True)
    plan = _model().plan(_data(), SPAN, scenario=scenario, solver=GaussSeidel())
    assert plan.codes == ["solver_cannot_hold"] and plan.issues[0].details["period"] == "2021Q3"
    with pytest.raises(ModelError) as info:
        _model().solve(_data(), SPAN, scenario, solver=GaussSeidel())
    assert info.value.code == "solver_cannot_hold" and not hasattr(info.value, "convergence")
    assert _model().plan(_data(), SPAN, scenario=scenario, solver=Fallback(GaussSeidel(), Newton())).ok


def _forward():
    return Model([Equation("x = 0.5*x[+1] + 0.2*x[-1] + e", name="x_eq")])


def _forward_data(end="2021Q4"):
    index = pd.period_range("2020Q1", end, freq="Q", name="time")
    return Dataset.from_frame(pd.DataFrame({"x": 0.0, "e": 0.0}, index=index))


def test_leads_with_a_period_by_period_solver_are_refused_before_solving():
    model, data = _forward(), _forward_data()
    plan = model.plan(data, SPAN, solver=Newton())
    assert plan.codes == ["leads_need_forward_solver"] and plan.issues[0].details["leads"] == ["x[+1]"]
    with pytest.raises(ModelError) as info:
        model.solve(data, SPAN, solver=Newton())
    assert info.value.code == "leads_need_forward_solver" and not hasattr(info.value, "convergence")
    assert model.plan(data, SPAN, solver=PerfectForesight()).ok


def test_terminal_data_beyond_the_data_is_refused_before_solving():
    model, data = _forward(), _forward_data()
    solver = PerfectForesight(terminal="data")
    [issue] = model.plan(data, SPAN, solver=solver).issues
    assert (issue.code, issue.details) == ("terminal_data_missing", {"variable": "x", "lead": 1, "period": "2022Q1"})
    with pytest.raises(ModelError) as info:
        model.solve(data, SPAN, solver=solver)
    assert info.value.code == "terminal_data_missing" and info.value.details["period"] == "2022Q1"
    assert model.plan(_forward_data("2022Q4"), SPAN, solver=solver).ok


# 3. fallback and failed convergence; missing diagnostics are never success


def _nonlinear():
    model = Model([Equation("c = 0.5*y + 0.3*c[-1] + 0.1*log(w)", name="cons"), Equation("y = c + g", name="gdp"),
                   Equation("w = 0.9*w[-1] + 0.1*y", name="wage")])
    index = pd.period_range("2020Q1", periods=12, freq="Q", name="time")
    return model, Dataset.from_frame(pd.DataFrame({"c": 1.0, "y": 2.0, "w": 1.0, "g": 1.0}, index=index))


def test_convergence_has_the_standard_columns_whatever_the_solver():
    model, data = _nonlinear()
    for solver in (Newton(), GaussSeidel(), Fallback(GaussSeidel(), Newton())):
        table = model.solve(data, SPAN, solver=solver).convergence
        assert tuple(table.columns[:len(CONVERGENCE_COLUMNS)]) == CONVERGENCE_COLUMNS
    forward = _forward().solve(_forward_data(), SPAN, solver=PerfectForesight())
    assert tuple(forward.convergence.columns) == (*CONVERGENCE_COLUMNS, *REASON_COLUMNS)
    assert set(forward.convergence["solver"]) == {"PerfectForesight()"} and forward.status == "converged"


def test_newton_fallback_is_reported_period_by_period():
    model, data = _nonlinear()
    solved = model.solve(data, SPAN, solver=Fallback(GaussSeidel(max_iter=2), Newton()))
    table = solved.convergence
    assert table["fallback"].all() and set(table["solver"]) == {"Newton()"}
    assert set(table["status"]) == {"converged"} and solved.status == "converged"
    easy = model.solve(data, SPAN, solver=Fallback(Newton(), GaussSeidel())).convergence
    assert not easy["fallback"].any() and set(easy["solver"]) == {"Newton()"}


def test_a_fallback_keeps_the_solver_asked_for_and_why_it_left_it():
    model, data = _nonlinear()
    asked = Fallback(GaussSeidel(max_iter=2), Newton())
    table = model.solve(data, SPAN, solver=asked).convergence
    assert tuple(table.columns[:9]) == (*CONVERGENCE_COLUMNS, *REASON_COLUMNS)
    assert set(table["requested"]) == {"GaussSeidel(max_iter=2)"} and set(table["solver"]) == {"Newton()"}
    assert set(table["reason"]) == {"no_convergence"}
    assert list(table.attrs["attempts"]) == [str(p) for p in table.index]
    [attempt] = table.attrs["attempts"]["2021Q1"]
    assert (attempt["solver"], attempt["code"], attempt["iterations"]) == ("GaussSeidel(max_iter=2)", "no_convergence", 2)
    nested = model.solve(data, SPAN, solver=Fallback(Fallback(GaussSeidel(max_iter=1), GaussSeidel(max_iter=2)),
                                                     Newton())).convergence
    assert set(nested["requested"]) == {"GaussSeidel(max_iter=1)"} and set(nested["reason"]) == {"no_convergence"}
    assert [a["solver"] for a in nested.attrs["attempts"]["2021Q1"]] == ["GaussSeidel(max_iter=1)", "GaussSeidel(max_iter=2)"]
    blocks = model.solve(data, SPAN, solver=asked, ordering="blocks").convergence
    assert set(blocks["requested"]) == {"GaussSeidel(max_iter=2)"} and set(blocks["reason"]) == {"no_convergence"}
    plain = model.solve(data, SPAN).convergence  # nothing to fall back from
    assert set(plain["requested"]) == {"Newton()"} and set(plain["reason"]) == {""} and "attempts" not in plain.attrs


def test_failed_convergence_carries_its_code_period_and_worst_equation():
    model, data = _nonlinear()
    with pytest.raises(ModelError) as info:
        model.solve(data, SPAN, solver=Newton(max_iter=1))
    exc = info.value
    assert exc.code == "no_convergence"
    assert (exc.details["period"], exc.details["iterations"], exc.details["solver"]) == ("2021Q1", 1, "Newton(max_iter=1)")
    assert exc.details["equation"] in {"cons", "gdp", "wage"} and exc.details["residual"] > 0
    assert list(exc.convergence["status"]) == ["failed"] and exc.convergence["equation"].iloc[0] == exc.details["equation"]
    assert list(exc.convergence["reason"]) == ["no_convergence"]
    assert list(exc.convergence["requested"]) == ["Newton(max_iter=1)"]
    with pytest.raises(ModelError) as every:
        model.solve(data, SPAN, solver=Fallback(GaussSeidel(max_iter=1), Newton(max_iter=1)))
    assert every.value.code == "fallback_exhausted"
    assert [a["code"] for a in every.value.details["attempts"]] == ["no_convergence", "no_convergence"]
    assert every.value.convergence["fallback"].iloc[-1]
    assert every.value.convergence["reason"].iloc[-1] == "fallback_exhausted"
    assert every.value.convergence["requested"].iloc[-1] == "GaussSeidel(max_iter=1)"
    _codes_are_documented(exc, every.value)


def test_missing_diagnostics_never_read_as_success():
    model, data = _model(), _data()
    solved = model.solve(data, SPAN)
    assert solved.status == "converged"
    from dataclasses import replace

    assert replace(solved, convergence=None).status == "unknown"  # no table (saved before it was recorded): not success
    old = solved.convergence[["iterations", "residual", "equation", "converged"]]  # saved before the standard columns
    assert list(standard_convergence(old)["status"]) == ["converged"] * 4
    unreported = old.assign(residual=np.nan)  # said to converge, residual not known
    assert set(standard_convergence(unreported)["status"]) == {"unknown"}
    assert replace(solved, convergence=unreported).status == "unknown"
    bare = old.drop(columns="converged")  # a plugin's table that does not say
    assert set(standard_convergence(bare)["status"]) == {"unknown"}
    assert standard_convergence(bare)["fallback"].isna().all()
    assert standard_convergence(bare)["reason"].isna().all()  # not recorded: NA, not "" (no reason)
    assert tuple(standard_convergence(bare).columns) == (*CONVERGENCE_COLUMNS, *REASON_COLUMNS)


# 4. determinacy: unique, explosive and indeterminate linear models; codes and counts, not wording


def _linear(k_root, pi_lead):
    return Model([Equation(f"k = {k_root}*k[-1] + e", name="k_eq"), Equation(f"pi = {pi_lead}*pi[+1] + k", name="pi_eq")])


@pytest.mark.parametrize("k_root, pi_lead, status, stable", [(0.9, 0.5, "unique", 1), (1.5, 0.5, "explosive", 0),
                                                             (0.9, 2.0, "indeterminate", 2)])
def test_determinacy_codes_and_counts(k_root, pi_lead, status, stable):
    model = _linear(k_root, pi_lead)
    index = pd.period_range("2020Q1", periods=12, freq="Q", name="time")
    data = Dataset.from_frame(pd.DataFrame({"k": 0.0, "pi": 0.0, "e": 0.0}, index=index))
    plan = model.plan(data, SPAN, solver=FirstOrder())
    assert plan.determinacy == {"status": status, "stable": stable, "predetermined": 1}
    if status == "unique":
        assert plan.ok
        solved = model.solve(data, SPAN, solver=FirstOrder())
        table = solved.convergence  # solved without iterating: its own status, neither converged nor unknown
        assert tuple(table.columns) == (*CONVERGENCE_COLUMNS, *REASON_COLUMNS) and set(table["status"]) == {"solved"}
        assert set(table["requested"]) == {"FirstOrder()"} and set(table["reason"]) == {""}
        backend = solved.provenance.backend  # the plugin that solved it, beside pymetrix's own version
        from pymetrix.plugins import plugins

        macro = {p.name: p.version for p in plugins()}["pymetrix-macro"]
        assert backend == {"name": "pymetrix-macro", "version": macro, "wraps": "FirstOrder()"}
        assert solved.provenance.package_version == pymetrix.__version__
        assert _model().solve(_data(), SPAN).provenance.backend is None  # pymetrix's own solver: no plugin
        assert (table["iterations"] == 0).all() and set(table["solver"]) == {"FirstOrder()"}
        assert solved.status == "solved"
        return
    with pytest.raises(ModelError) as info:
        model.linearize().solve()
    exc = info.value
    assert exc.code == f"determinacy_{status}" and exc.details == {"stable": stable, "predetermined": 1}
    assert plan.codes == [exc.code]
    # rewording the message (and a round trip through pickle) leaves the code and counts as they were
    exc.args = ("reworded entirely",)
    again = pickle.loads(pickle.dumps(exc))
    assert str(again) == "reworded entirely"
    assert (again.code, again.details) == (f"determinacy_{status}", {"stable": stable, "predetermined": 1})


def test_a_model_error_without_a_code_says_so():
    exc = ModelError("something")
    assert exc.code == "model_error" and exc.details == {} and "model_error" in MODEL_ERROR_CODES
    assert isinstance(exc, ValueError)


def test_a_singular_linear_system_is_determinacy_singular_with_its_counts():
    # k is explosive (root 2) and predetermined; y's stable root lies on y alone, so it cannot determine k
    model = Model([Equation("k = 2*k[-1] + e", name="cap"), Equation("y = 2*y[+1]", name="fwd")])
    index = pd.period_range("2020Q1", periods=12, freq="Q", name="time")
    data = Dataset.from_frame(pd.DataFrame({"k": 0.0, "y": 0.0, "e": 0.0}, index=index))
    plan = model.plan(data, SPAN, solver=FirstOrder())
    assert plan.determinacy == {"status": "singular", "stable": 1, "predetermined": 1}
    assert plan.codes == ["determinacy_singular"]
    with pytest.raises(ModelError) as info:
        model.solve(data, SPAN, solver=FirstOrder())
    assert info.value.code == "determinacy_singular" and info.value.details == {"stable": 1, "predetermined": 1}
    _codes_are_documented(info.value)


def test_partial_holds_with_leads_are_refused_with_their_code():
    model = Model([Equation("c = 0.5*c[+1] + 0.3*c[-1] + z", name="cons")])
    index = pd.period_range("2020Q1", periods=12, freq="Q", name="time")
    data = Dataset.from_frame(pd.DataFrame({"c": 1.0, "z": 0.2}, index=index))
    scenario = Scenario(hold={"c": {"2021Q1": 1.5, "2021Q2": 1.6}}, free=["z"], partial=True)
    plan = model.plan(data, SPAN, scenario=scenario, solver=PerfectForesight())
    assert plan.codes == ["partial_hold_with_leads"] and plan.issues[0].details == {"holds": ["c"]}
    with pytest.raises(ModelError) as info:
        model.solve(data, SPAN, scenario, solver=PerfectForesight())
    assert info.value.code == "partial_hold_with_leads" and info.value.details == {"holds": ["c"]}
    assert not hasattr(info.value, "convergence")  # refused before solving
    _codes_are_documented(info.value)


def test_the_solve_receipt_example_records_requested_actual_and_reason_codes():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / "examples" / "model_solve_receipt.py"
    spec = importlib.util.spec_from_file_location("model_solve_receipt", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    steps = module.receipt()
    assert [s["step"] for s in steps] == [1, 2, 3, 4]
    assert [(s["status"], s["reason"]) for s in steps] == [("converged", ""), ("converged", "no_convergence"),
                                                          ("failed", "infeasible_hold"), ("failed", "no_convergence")]
    assert [(s["requested"], s["actual"]) for s in steps] == [
        ("Newton()", "Newton()"), ("GaussSeidel(max_iter=2)", "Newton()"), ("Newton()", "Newton()"),
        ("Newton(max_iter=1)", "Newton(max_iter=1)")]
    assert [s["period"] for s in steps] == [None, None, "2021Q2", "2021Q1"]
    assert all(s["versions"]["pymetrix"] == pymetrix.__version__ and s["span"] == SPAN for s in steps)
    assert steps[1]["details"]["fallback"] and steps[1]["details"]["attempts"]["2021Q1"][0]["code"] == "no_convergence"
    assert steps[2]["details"]["reason"] == "no_solution" and steps[2]["details"]["variable"] == "s"
    assert all(s["reason"] in MODEL_ERROR_CODES for s in steps if s["reason"])

