"""Model plans: what a solve would do, period by period, worked out without solving.

    plan = model.plan(data, ("2025Q1", "2026Q4"), scenario=Scenario(hold={"i": {...}}, free=["ei"], partial=True))
    plan.periods        # by period: the solver, the equations and unknowns, what is held or fixed, what resumes
    plan.changes        # by held or fixed spell: the equation it replaces, the free instrument, when the equation resumes
    plan.issues         # what would make the solve fail, found before it: ModelErrors with their codes and details
    plan.ok             # no issues

``Model.plan`` applies the scenario as ``Model.solve`` would (its fixed and held paths, partial holds, free
instruments) and checks what can be checked before solving: missing inputs by variable and period, holds that no
instrument can meet (an instrument that does not enter the equations solved), a solver that cannot solve for an
instrument (Gauss-Seidel), a model with leads given a period-by-period solver, leads beyond the span the data do not
give (``terminal="data"``), and, for a first-order solution, the Blanchard-Kahn conditions (``determinacy``). It
changes nothing: neither the data nor the model nor the scenario. A hold that the instrument enters but cannot meet
(a target outside what the equation can reach) shows only when the solve fails, as an ``infeasible_hold`` error.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..errors import ModelError
from ..output import Table

__all__ = ["ModelPlan", "plan_model"]


@dataclass(frozen=True, eq=False)
class ModelPlan:
    """What ``Model.solve`` would do over a span, period by period, worked out without solving (``Model.plan``).

    ``periods``: one row per period of the span, with the solver, the number of equations and unknowns, the variables
    held and fixed (``held``, ``fixed``), the free instruments (``instruments``), the equations replaced (``replaced``)
    and those that resume their own variable that period (``resumes``), the inputs missing and the codes of the issues
    that start there. ``changes``: one row per spell of a held or fixed variable: ``variable``, ``kind`` (hold or fix),
    the equation it ``replaces``, its free ``instrument`` (a hold), the ``first`` and ``last`` period of the spell, and
    the period the original equation ``resumes`` (empty when the spell lasts to the end of the span). ``issues``: what
    would make the solve fail, as ``ModelError`` objects with their ``code`` and ``details``, each found before solving.
    ``determinacy``: for a first-order solution, the stable roots and predetermined variables (Blanchard-Kahn) and
    ``status`` (unique, explosive, indeterminate or singular); None otherwise."""

    periods: pd.DataFrame
    changes: pd.DataFrame
    issues: tuple[ModelError, ...] = ()
    solver: str = ""
    scenario: str = "baseline"
    span: tuple[str, str] | None = None
    missing: pd.DataFrame | None = field(default=None, repr=False)
    determinacy: Mapping[str, Any] | None = None
    provenance: Any = field(default=None, repr=False)

    @property
    def ok(self) -> bool:
        """No issue found: the solve can start (it may still fail to converge)."""
        return not self.issues

    @property
    def codes(self) -> list[str]:
        """The issues' reason codes, in the order found."""
        return [e.code for e in self.issues]

    def issues_table(self) -> pd.DataFrame:
        """The issues, one row each: ``code``, ``variable``, ``period`` and the message (the codes and details are the
        stable part; the message's wording may change)."""
        rows = [{"code": e.code, "variable": str(e.details.get("variable", "") or ""),
                 "period": str(e.details.get("period", "") or ""), "message": str(e)} for e in self.issues]
        return pd.DataFrame(rows, columns=["code", "variable", "period", "message"])

    def table(self) -> Table:
        """The held and fixed spells as a table, with the issues found counted in the title."""
        cols = ["kind", "replaces", "instrument", "first", "last", "resumes"]
        rows = [[str(r[c]) for c in cols] for r in self.changes.to_dict("records")]
        status = "no issues" if self.ok else f"{len(self.issues)} issue(s): {', '.join(dict.fromkeys(self.codes))}"
        return Table(cols, rows, index=[str(v) for v in self.changes["variable"]],
                     title=f"Model plan, {self.solver}, scenario {self.scenario!r}: {status}")

    def summary(self) -> Table:
        """The plan as ``table()`` gives it."""
        return self.table()

    def __repr__(self) -> str:
        span = f"{self.span[0]} to {self.span[1]}" if self.span else "?"
        state = "ok" if self.ok else ", ".join(dict.fromkeys(self.codes))
        return f"<ModelPlan {span}, {self.solver}, {len(self.changes)} change(s): {state}>"

    def _repr_html_(self) -> str:
        return self.table()._repr_html_()


def plan_model(model: Any, data: Any, span: Any, scenario: Any = None, solver: Any = None) -> ModelPlan:
    """``Model.plan``."""
    from .._capture import data_fingerprint
    from .._serial import to_jsonable
    from .._version import __version__
    from ..metadata import Provenance
    from .model import _held_at, _prepare, hold_issues, leads_error, missing_inputs
    from .perfect_foresight import lead_issues
    from .scenario import Scenario
    from .solvers import FirstOrder, Newton, PerfectForesight, describe

    if getattr(model, "over", None):
        raise ModelError("plan one entity's time series at a time: model.plan(data.entity(key, by=...), span)")
    if data.kind != "time_series":
        raise ModelError("a model is planned on a single time series")
    if span is None:
        raise ModelError("give the simulation span, e.g. span=('2025Q1', '2030Q4')")
    solver = solver or Newton()
    sc = scenario or Scenario(name="baseline")
    issues: list[ModelError] = []
    first_order = isinstance(solver, FirstOrder)
    forward = isinstance(solver, PerfectForesight)
    if model.has_leads and not (first_order or forward):
        issues.append(leads_error(model, solver))

    prep = None
    if not first_order:
        try:
            prep = _prepare(model, data, span, sc)
        except ModelError as exc:
            issues.append(exc)
            try:
                prep = _prepare(model, data, span, sc, lenient=True)
            except ModelError:
                prep = None
    if prep is not None:
        positions = np.flatnonzero(prep.rows)
        issues += hold_issues(model, prep, sc, solver, positions)
        if forward:
            issues += lead_issues(model, prep, sc, solver)
    missing = None
    if not first_order:
        try:
            missing = missing_inputs(model, data, span, sc)
        except ModelError:
            missing = None
        if missing is not None and len(missing):
            issues += _missing_issues(model, missing, issues)

    determinacy = _determinacy(model, solver, issues) if first_order else None
    name = describe(solver)
    if prep is not None:
        periods, changes = _nonlinear(model, prep, sc, name, positions, _held_at)
    else:
        periods, changes = _from_scenario(model, data, span, sc, name)
    starts: dict[str, list[str]] = {}
    for e in issues:
        starts.setdefault(str(e.details.get("period", "") or ""), []).append(e.code)
    counts = missing.groupby(missing["period"].astype(str)).size() if missing is not None and len(missing) else {}
    periods["missing"] = pd.array([int(counts.get(str(p), 0)) for p in periods.index], dtype="Int64")
    periods["issues"] = [", ".join(dict.fromkeys(starts.get(str(p), []))) for p in periods.index]
    first, last = (str(periods.index[0]), str(periods.index[-1])) if len(periods) else (None, None)
    provenance = Provenance(
        data_vintages={v: data.variables[v].vintage for v in model.exogenous if v in data.variables},
        spec={"equations": [e.name for e in model.model_equations], "scenario": sc.name},
        method={"plan": to_jsonable(solver)}, sample=(first, last) if first else None, nobs=len(periods), dropped=0,
        package_version=__version__, data_fingerprint=data_fingerprint(data))
    return ModelPlan(periods, changes, tuple(issues), name, sc.name, (first, last) if first else None, missing,
                     determinacy, provenance)


def _missing_issues(model: Any, missing: pd.DataFrame, found: Sequence[ModelError]) -> list[ModelError]:
    """One ``missing_input`` issue for each variable ``missing_inputs`` reports, with its first period and all of them
    (a variable an earlier issue already reports as missing is not reported twice)."""
    known = {(e.code, e.details.get("variable")) for e in found}
    out: list[ModelError] = []
    by_variable: dict[str, list[tuple[Any, str, str]]] = {}
    for period, equation, given in missing.itertuples(index=False):
        name = given.split("[")[0]  # an input as the solve names it: x or x[-1]
        by_variable.setdefault(name, []).append((period, equation, given))
    for name, rows in by_variable.items():
        if ("missing_input", name) in known:
            continue
        period, equation, given = rows[0]
        lag = given[len(name):]
        role = "exogenous" if name in model.exogenous else "lagged" if lag.startswith("[-") else \
            "fixed or held" if given == name and name in model.endogenous else "endogenous"
        periods = list(dict.fromkeys(str(p) for p, _, _ in rows))
        out.append(ModelError(f"{period}: {equation!r} lacks {given}" + (f" (and {len(rows) - 1} more)" if len(rows) > 1 else ""),
                              code="missing_input", details={"variable": name, "period": str(period), "periods": periods,
                                                             "equation": equation, "input": given, "role": role}))
    return out


def _determinacy(model: Any, solver: Any, issues: list[ModelError]) -> dict[str, Any]:
    """The Blanchard-Kahn counts of the model's first-order solution, found by solving it (the model is not changed):
    ``status`` unique, explosive, indeterminate or singular; a failure also goes to ``issues``."""
    codes = {"determinacy_explosive": "explosive", "determinacy_indeterminate": "indeterminate",
             "determinacy_singular": "singular"}
    try:
        linear = model.linearize(model.steady_state(growth=solver.growth), shocks=model.exogenous)
        solution = linear.solve()
    except ModelError as exc:
        issues.append(exc)
        if exc.code in codes:
            return {"status": codes[exc.code], "stable": exc.details.get("stable"),
                    "predetermined": exc.details.get("predetermined")}
        return {"status": "unknown", "stable": None, "predetermined": None}
    return {"status": "unique", "stable": int(solution.n_stable), "predetermined": int(solution.n_predetermined)}


def _spells(on: np.ndarray) -> list[tuple[int, int]]:
    """The runs of True in ``on``: (first, last) positions."""
    out, start = [], None
    for k, v in enumerate(on):
        if v and start is None:
            start = k
        if not v and start is not None:
            out.append((start, k - 1))
            start = None
    if start is not None:
        out.append((start, len(on) - 1))
    return out


def _tables(model: Any, index: pd.PeriodIndex, held: list[dict[str, str]], fixed: list[set[str]],
            counts: list[tuple[int, int]], solver: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The plan's tables, from each period's held variables (with their instruments), fixed variables and counts of
    equations and unknowns."""
    equation_of = {e.dependent: e.name for e in model.model_equations}
    T = len(index)
    rows = []
    names = list(dict.fromkeys([*(v for h in held for v in h), *(v for f in fixed for v in sorted(f))]))
    for name in names:
        for kind, on in (("hold", np.array([name in h for h in held], dtype=bool)),
                         ("fix", np.array([name in f for f in fixed], dtype=bool))):
            for a, b in _spells(on):
                instruments = list(dict.fromkeys(held[k][name] for k in range(a, b + 1))) if kind == "hold" else []
                rows.append({"variable": name, "kind": kind, "replaces": equation_of.get(name, ""),
                             "instrument": ", ".join(i for i in instruments if i), "first": str(index[a]),
                             "last": str(index[b]), "resumes": str(index[b + 1]) if b + 1 < T else ""})
    changes = pd.DataFrame(rows, columns=["variable", "kind", "replaces", "instrument", "first", "last", "resumes"])
    resumes: dict[str, list[str]] = {}
    for r in rows:
        if r["resumes"]:
            resumes.setdefault(r["resumes"], []).append(r["replaces"])
    periods = pd.DataFrame({
        "solver": [solver] * T,
        "equations": pd.array([c[0] for c in counts], dtype="Int64"),
        "unknowns": pd.array([c[1] for c in counts], dtype="Int64"),
        "held": [", ".join(h) for h in held],
        "instruments": [", ".join(i for i in h.values() if i) for h in held],
        "fixed": [", ".join(sorted(f)) for f in fixed],
        "replaced": [", ".join(equation_of.get(v, "") for v in [*h, *sorted(f)]) for h, f in zip(held, fixed)],
        "resumes": [", ".join(resumes.get(str(p), [])) for p in index],
    }, index=pd.PeriodIndex(index, name=index.name or "time"))
    return periods, changes


def _nonlinear(model: Any, prep: Any, sc: Any, solver: str, positions: np.ndarray, held_at: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The plan of a nonlinear solve (period by period, or perfect foresight), from the layouts the solve would use."""
    all_eqs = {e.dependent for e in model.model_equations}
    held, fixed, counts = [], [], []
    for pos in positions:
        eqs, unknowns, _ = prep.at(int(pos))
        held.append(held_at(prep, sc, int(pos)))
        fixed.append(all_eqs - {e.dependent for e in eqs})
        counts.append((len(eqs), len(unknowns)))
    return _tables(model, prep.full[positions], held, fixed, counts, solver)


def _from_scenario(model: Any, data: Any, span: Any, sc: Any, solver: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The plan of a first-order solution (or of a solve the scenario could not be applied to): a variable is held or
    fixed where its path gives a value (a first-order solution holds only there), each hold paired with its free shock
    in order (a least-norm plan names every free shock)."""
    from .._calendar import as_period, span_end
    from ..data.sample import as_span
    from .model import _path

    freq = data.frame.index.freq
    first, last = as_span(span)
    index = pd.period_range(as_period(first, freq), span_end(last, freq), freq=freq, name=data.frame.index.name)
    pairs = dict(zip(sc.hold, sc.free)) if len(sc.hold) == len(sc.free) else {v: ", ".join(sc.free) for v in sc.hold}
    frame = data.frame.reindex(index)

    def given(v: str, value: Any) -> np.ndarray:
        p = _path(value, index)
        if value is None and v in frame.columns:
            p = frame[v].to_numpy(float)
        return np.isfinite(p)

    hold_on = {v: given(v, value) for v, value in sc.hold.items()}
    fix_on = {v: given(v, value) for v, value in sc.fix.items()}
    held = [{v: pairs.get(v, "") for v, on in hold_on.items() if on[k]} for k in range(len(index))]
    fixed = [{v for v, on in fix_on.items() if on[k]} for k in range(len(index))]
    n = len(model.model_equations)
    counts = [(n - len(f), n - len(f)) for f in fixed]
    return _tables(model, index, held, fixed, counts, solver)
