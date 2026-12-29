"""Simulation plans for linear(ised) models: anticipated and unanticipated shocks, exogenize and endogenize.

    sol = model.linearize().solve()                      # or a template's or a fitted model's solution
    path = sol.solve(data, ("2025Q1", "2026Q4"), Scenario(
        set={"ei": {"2025Q1": 0.25}},                    # a shock path (anticipated unless named below)
        hold={"i": {"2025Q1": 1.0, "2025Q2": 1.0}},      # hold the policy rate for two quarters...
        free=["ei"],                                     # ...with the policy shock (exogenize i, endogenize ei)
        unanticipated=["ey"],                            # surprises: known only when they happen
    ))
    model.solve(data, span, scenario, solver=FirstOrder())   # the same, linearising the model first

The solution ``x(t) = P x(t-1) + Q e(t)`` holds when nothing is known about future shocks. A shock path known in
advance (anticipated) moves the economy before it happens: with ``A0 E x(t+1) + A1 x(t) + A2 x(t-1) + B e(t) = 0``,

    x(t) = P x(t-1) + sum_k F^k Q a(t+k) + Q u(t),        F = -(A0 P + A1)^-1 A0

where ``a`` are the anticipated shocks, known from the first simulated period, and ``u`` the unanticipated ones,
known only in their own period. The sum is computed backwards, ``w(t) = Q a(t) + F w(t+1)``.

Targets (exogenize) are paths of endogenous variables, with missing values where a variable is free to move. Each
target is paired, in order, with a ``free`` shock (endogenize), which takes whatever values put its variable on the
target in those periods; an anticipated free shock is known from the start, an unanticipated one only in its
period. The model is linear, so the free shock values solve one linear system. Values are in levels: the steady
state is added and subtracted.

A least-norm conditional forecast instead, when the free shocks are not one per hold or ``hold_sd``/``free_sd`` is
given: every free shock is free in each period up to the last held one, and the plan takes the smallest shocks, in
units of ``free_sd`` (default 1), that meet the holds,

    min sum (z / free_sd)^2 + sum over soft holds ((x - hold) / hold_sd)^2    subject to the exact holds,

as Waggoner and Zha's (1999) conditional forecasts with soft conditions. A hold with a standard deviation is soft:
met more closely the smaller it is; none, or 0, is exact.

Ranges (``hold_lower`` and ``hold_upper``) keep a variable within bounds in the periods given: the same problem with
the inequality constraints ``lower <= x <= upper`` added, a convex quadratic programme solved by sequential least
squares (SLSQP) from the solution without them. A range that does not bind leaves the plan as it was; one that does
moves the free shocks only as far as needed, so the variable ends on the bound. This is the deterministic
counterpart of a VAR's range conditions, which draw from the truncated distribution instead. Shocks after the last held period stay as given. Starting values (the periods before the span) come from ``data``, in levels, or are
the steady state when no data are given; ``start=`` asks for one or the other explicitly, or gives the state (``START``).

Diagnostics and failures (experimental). A plan with holds records in ``provenance.resolved["conditioning"]`` the
method (exact pairing or least norm), the number of exact held values and of free shock values, the rank of the
held values' responses to the free shocks, the condition number of its rank-r part (in units of ``free_sd``), the
held values that are redundant (a combination of earlier ones, in the order given, and consistent with them) or
inconsistent, and the largest residual of the exact holds. A least-norm plan meets redundant held values and lists
them; an exact pairing refuses them, since its free shocks are then not determined. Failures are ``ModelError``s with
a code (``pymetrix.errors.MODEL_ERROR_CODES``): ``infeasible_hold`` with ``details["reason"]`` ``underidentified`` (no
free shock a held variable may use moves it, or an exact pairing with redundant holds), ``inconsistent`` or
``before_surprise`` (only a surprise may move it, and a surprise cannot move it before it occurs); ``hold_pairing``,
``unknown_name``, ``missing_input`` (role ``initial_state``), ``misdated_input``, and ``unsupported_timing`` for a shock
known from a later date, which is not modelled: anticipated free shocks are solved with every other shock in view,
so they carry a later surprise into the periods before it.

``Scenario(free_for={held: [free shocks]})`` (least norm) says which free shocks each held variable may use: each is
free up to the last held period of the variables that list it, then released, while the plan is solved jointly.

Replaying a plan. The path's shock columns hold the implied shocks (and the given ones) in levels, labelled with the
model's labels where the data give none: ``frozen = path.solved().keep(*sol.shocks)`` is a dated ``Dataset`` the
caller can keep (``frozen.write("shocks.parquet")``, ``Dataset.read``). Released holds and the frozen shocks set as
fixed inputs with the same timing, ``Scenario(set={s: frozen[s] for s in frozen.names}, unanticipated=...)``, give
the conditioned path back. Dropping a shock moves the path by that shock's response; another timing is another path.
The caller owns the policy rule and the other equations, the calibration, the judgement (what is held, on which
paths, by which shocks, at what cost and with what timing) and which frozen baseline is adopted.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ._layer import layer
from .solvers import ModelError

if TYPE_CHECKING:
    from ..data import Dataset
    from .linear import LinearSolution
    from .scenario import Scenario
    from .solution import Solution


# public as pymetrix.extension.plan_periods (provisional: may change in a minor version)
def _periods(span: tuple[Any, Any], freq: Any = None) -> pd.PeriodIndex:
    """The periods of a span (``1990Q1:2019Q4`` or a pair), refused when it ends before it starts."""
    from ..data.sample import as_span
    span = as_span(span)  # '1990Q1:2019Q4' or a pair
    start = pd.Period(str(span[0]), freq=freq) if freq is not None else pd.Period(str(span[0]))
    from .._calendar import span_end
    end = span_end(span[1], start.freq)
    if end < start:
        raise ModelError(f"the span ends ({end}) before it starts ({start})")
    return pd.period_range(start, end, freq=start.freq, name="time")


# public as pymetrix.extension.plan_path (provisional: may change in a minor version)
def _path(value: Any, periods: pd.PeriodIndex) -> np.ndarray:
    """A path over the periods: a number (every period), a Series, or a mapping of periods to values."""
    if value is None:
        return np.full(len(periods), np.nan)
    if isinstance(value, Mapping) and not isinstance(value, pd.Series):
        value = pd.Series({pd.Period(str(k), freq=periods.freq): float(v) for k, v in value.items()})
    if isinstance(value, pd.Series):
        s = value
        if not isinstance(s.index, pd.PeriodIndex):
            s = pd.Series(s.to_numpy(float), index=pd.PeriodIndex(s.index.astype(str), freq=periods.freq))
        outside = [str(p) for p in s.dropna().index if p not in periods]
        if outside:
            raise ModelError(f"values for periods outside the span: {', '.join(outside[:4])}")
        return s.reindex(periods).to_numpy(float)
    return np.full(len(periods), float(value))


def forward(sol: LinearSolution) -> np.ndarray:
    """``F = -(A0 P + A1)^-1 A0``: how news about next period's shocks enters today's variables."""
    lin = sol.model
    return -np.linalg.solve(lin.A0 @ sol.P + lin.A1, lin.A0)


def paths(sol: LinearSolution, x0: np.ndarray, anticipated: np.ndarray, unanticipated: np.ndarray,
          F: np.ndarray | None = None) -> np.ndarray:
    """Deviations from the steady state, period by period (T x variables), given the starting state, the
    anticipated shocks (T x shocks, known from the first period) and the unanticipated ones (known when they occur)."""
    F = forward(sol) if F is None else F
    T = anticipated.shape[0]
    w = np.zeros((T + 1, len(x0)))
    for t in range(T - 1, -1, -1):
        w[t] = sol.Q @ anticipated[t] + F @ w[t + 1]
    out = np.empty((T, len(x0)))
    x = x0
    for t in range(T):
        x = sol.P @ x + w[t] + sol.Q @ unanticipated[t]
        out[t] = x
    return out


def solve_plan(sol: LinearSolution, data: Dataset | None, span: tuple[Any, Any], scenario: Scenario | None = None,
               regimes: Any = None, *, start: Any = None) -> Solution:
    """The path over ``span`` under ``scenario`` (see the module docstring), with known-date ``regimes`` if any (see
    ``pymetrix.models.regimes``), from the state ``start`` says (see ``START``)."""
    return _solve_plan(sol, data, span, scenario, regimes, start=start)[0]


START = """Where a path starts (``start=``, keyword-only, experimental): ``None`` (the default, as before) the data's values
in the periods before the span when data are given, else the steady state; ``"data"`` the data's values, refused with
``missing_input`` (role ``initial_state``, naming each variable and period) when there are no data or a state the
solution needs is missing, so a required state never becomes a steady-state exercise; ``"steady_state"`` the steady
state even when data are given (the data then give only the shock paths); or a mapping of variables to levels, a
number for the period before the span or a mapping of periods to values for longer lags. The state used and where it
came from are recorded in ``provenance.resolved["start"]``."""


# public as pymetrix.extension.solve_plan (provisional: may change in a minor version)
def _solve_plan(sol: LinearSolution, data: Dataset | None, span: tuple[Any, Any], scenario: Scenario | None = None,
                regimes: Any = None, *, start: Any = None) -> tuple[Solution, Any, Any]:
    """``solve_plan``, with the solution it used (that of the regime in force before the first period) and the regimes'
    plan (None without a regime change in the span)."""
    from .._capture import data_fingerprint
    from .._version import __version__
    from ..data import Dataset
    from ..errors import SpecificationError
    from ..metadata import Provenance
    from .scenario import Scenario
    from .solution import Solution

    sc = scenario or Scenario(name="baseline")
    if sc.fix or sc.adjust:
        raise ModelError("fix= and adjust= need a nonlinear solver; with a first-order solution, hold a variable with "
                         "hold= and a free= shock")
    if isinstance(sc.unanticipated, Mapping):  # {shock: date known}: news that arrives part-way is not modelled
        known = {str(k): str(v) for k, v in sc.unanticipated.items()}
        raise ModelError("a shock known from a later date (unanticipated= as a mapping of shocks to dates) is not supported: "
                         "a first-order plan's shocks are either anticipated (known from the first period) or "
                         "unanticipated (known in their own period); split the simulation at that date instead",
                         code="unsupported_timing", details={"shocks": list(known), "known_from": known,
                                                             "supported": ["anticipated", "unanticipated"]})
    if start is not None and not isinstance(start, Mapping) and start not in ("data", "steady_state"):
        raise SpecificationError(f"start= is 'data', 'steady_state' or a mapping of variables to levels, not {start!r}")
    plan = None
    if regimes:
        regime_plan = layer("regimes", "regime_plan")

        freq = data.frame.index.freq if data is not None and isinstance(data.frame.index, pd.PeriodIndex) else None
        sol, plan = regime_plan(sol, regimes, _periods(span, freq))
    variables, shocks, observed = list(sol.variables), list(sol.shocks), list(sol.model.observed)
    steady = dict(sol.model.steady.values)
    trend = dict(getattr(sol.model.steady, "growth", {}) or {})  # a balanced growth path: levels move each period

    def check(names: Any, allowed: list[str], what: str, kind: str) -> None:
        bad = [v for v in names if v not in allowed]
        if bad:
            raise ModelError(f"{what}: {', '.join(bad)} are not {kind} of this solution ({', '.join(allowed)})",
                             code="unknown_name", details={"field": what.rstrip("="), "names": bad, "role": kind})

    check(sc.set, shocks, "set=", "shocks")
    check(sc.shift, shocks, "shift=", "shocks")
    check(sc.free, shocks, "free=", "shocks")
    check(sc.unanticipated, shocks, "unanticipated=", "shocks")
    check(sc.hold, observed, "hold=", "variables")
    check(sc.hold_sd, list(sc.hold), "hold_sd=", "held variables")
    check(sc.free_sd, list(sc.free), "free_sd=", "free shocks")
    check(sc.hold_lower, observed, "hold_lower=", "variables")
    check(sc.hold_upper, observed, "hold_upper=", "variables")
    free_for = {v: list(dict.fromkeys(ss)) for v, ss in (getattr(sc, "free_for", None) or {}).items()}
    check(free_for, list(sc.hold), "free_for=", "held variables")
    check([s for ss in free_for.values() for s in ss], list(sc.free), "free_for=", "free shocks")
    if free_for:
        unmapped = [v for v in sc.hold if v not in free_for or not free_for[v]]
        unused = [s for s in sc.free if not any(s in ss for ss in free_for.values())]
        if unmapped or unused:
            raise ModelError(f"free_for= gives each held variable the free shocks it may use: "
                             f"{', '.join(unmapped) or 'none'} have none, and {', '.join(unused) or 'none'} are used by none",
                             code="hold_pairing", details={"holds": list(sc.hold), "free": list(sc.free),
                                                           "unmapped": unmapped, "unused": unused})
    holding = bool(sc.hold) or sc.ranges
    least_norm = bool(sc.hold_sd or sc.free_sd or sc.ranges or free_for) or len(sc.free) != len(sc.hold)
    if holding != bool(sc.free):
        raise ModelError(f"{len(sc.hold)} held variables but {len(sc.free)} free shocks; pair each hold= with one free= shock, "
                         "in order (or give more free shocks than holds, for a least-norm plan)", code="hold_pairing",
                         details={"holds": list(sc.hold), "free": list(sc.free)})
    if any(not np.isfinite(float(w)) or float(w) <= 0 for w in sc.free_sd.values()):
        raise ModelError("free_sd= values are positive numbers")

    # periods: the span, after any history in the data
    freq = data.frame.index.freq if data is not None and isinstance(data.frame.index, pd.PeriodIndex) else None
    periods = _periods(span, freq)
    if data is not None:
        if not isinstance(data.frame.index, pd.PeriodIndex):
            raise ModelError("solving over a span needs a dataset with a time axis")
        idx = data.frame.index
        full = pd.period_range(min(idx.min(), periods[0]), max(idx.max(), periods[-1]), freq=periods.freq, name=idx.name or "time")
        frame = data.frame.reindex(full)
    else:
        full = pd.period_range(periods[0] - 4, periods[-1], freq=periods.freq, name="time")
        frame = pd.DataFrame(index=full)
    t0 = int(full.get_loc(periods[0]))
    T = len(periods)

    # the starting state, in deviations from the steady state
    needed = np.any(np.abs(sol.P) > 0, axis=0) if plan is None else plan.needed
    states = [(j, *_state_of(v, observed)) for j, v in enumerate(variables)]
    states = [(j, base, lag) for j, base, lag in states if base is not None and needed[j]]
    first = periods[0]
    x0, record, given = _start_state(start, data, frame, full, t0, first, states, len(variables), observed, steady, trend)
    for (base, period), value in given.items():  # a given state is written into the path's history
        if period not in full:
            full = pd.period_range(period, full[-1], freq=full.freq, name=full.name)
            frame, t0 = frame.reindex(full), int(full.get_loc(first))
        if base not in frame.columns:
            frame[base] = np.nan
        frame.loc[period, base] = value

    # shock paths (levels in the data or the scenario; deviations below)
    level = np.zeros((T, len(shocks)))
    for k, s in enumerate(shocks):
        if s in frame.columns:
            level[:, k] = np.nan_to_num(frame[s].iloc[t0:t0 + T].to_numpy(float), nan=steady.get(s, 0.0))
        else:
            level[:, k] = steady.get(s, 0.0)
        if s in sc.set:
            p = _path(sc.set[s], periods)
            level[:, k] = np.where(np.isfinite(p), p, level[:, k])
        if s in sc.shift:
            level[:, k] += np.nan_to_num(_path(sc.shift[s], periods))
    dev = level - np.array([steady.get(s, 0.0) for s in shocks])
    surprise = np.array([s in sc.unanticipated for s in shocks])
    F = forward(sol)

    def run(devs: np.ndarray, start: np.ndarray, constant: bool = True) -> np.ndarray:
        if plan is not None:  # time-varying rules through the regimes; without their constants for responses
            return plan.paths(start, devs * ~surprise, devs * surprise, constant)
        return paths(sol, start, devs * ~surprise, devs * surprise, F)

    def news(devs: np.ndarray) -> np.ndarray:
        """The responses to ``devs`` as if every shock were known from the first period."""
        if plan is not None:
            return plan.paths(np.zeros_like(x0), devs, np.zeros_like(devs), False)
        return paths(sol, np.zeros_like(x0), devs, np.zeros_like(devs), F)

    # exogenize/endogenize: free shock values in the target periods, from the responses of the targets
    conditions: list[tuple[int, int, float]] = []  # (period, variable, target deviation)
    unknowns: list[tuple[int, int]] = []  # (period, shock)
    for (v, path), s in zip(sc.hold.items(), sc.free):
        p = _path(path, periods)
        for t in np.flatnonzero(np.isfinite(p)):
            conditions.append((int(t), variables.index(v), float(p[t]) - steady[v] - trend.get(v, 0.0) * int(t)))
            unknowns.append((int(t), shocks.index(s)))
    diagnostics: dict[str, Any] | None = None
    context = _Context(sc, periods, variables, shocks, surprise, news)
    if least_norm and holding:
        dev, diagnostics = _least_norm(sc, periods, variables, shocks, steady, trend, dev, x0, run, free_for, context)
        conditions = []
    if conditions:
        base = run(dev, x0)
        M = np.empty((len(conditions), len(unknowns)))
        for c, (t, k) in enumerate(unknowns):
            unit = np.zeros_like(dev)
            unit[t, k] = 1.0
            response = run(unit, np.zeros_like(x0), constant=False)
            M[:, c] = [response[tt, j] for tt, j, _ in conditions]
        gap = np.array([target - base[tt, j] for tt, j, target in conditions])
        rows = [(tt, j) for tt, j, _ in conditions]
        diagnostics = _rank_record(M, gap, rows, context, "exact pairing", unknowns)
        diagnostics["_hard"] = conditions
        instruments = {variables[j]: shocks[k] for (_, j, _), (_, k) in zip(conditions, unknowns)}
        every = [shocks.index(f) for f in sc.free]  # paired shocks are solved jointly: any of them may meet a hold
        _refuse(diagnostics, M, rows, unknowns, context, {j: every for _, j, _ in conditions}, instruments)
        if diagnostics["rank"] < len(unknowns):
            raise ModelError("the free shocks cannot put the targets on their paths (the responses are not independent): "
                             "some held values are redundant, so the paired free shocks are not determined; drop them, "
                             "or ask for a least-norm plan (free_sd=)", code="infeasible_hold",
                             details=_failure("underidentified", diagnostics["redundant"], diagnostics, sc,
                                              list(dict.fromkeys(instruments[c["variable"]] for c in diagnostics["redundant"])),
                                              instruments))
        z = np.linalg.solve(M, gap)
        for (t, k), value in zip(unknowns, z):
            dev[t, k] += value
    x = run(dev, x0)
    if diagnostics is not None:  # how closely the exact holds are met, in the variables' units
        hard = diagnostics.pop("_hard")
        diagnostics["residual"] = float(max((abs(x[t, j] - target) for t, j, target in hard), default=0.0))

    out = frame.copy()
    for j, v in enumerate(observed):
        column = out[v].to_numpy(float, copy=True) if v in out.columns else np.full(len(full), np.nan)
        column[t0:t0 + T] = x[:, variables.index(v)] + steady[v] + trend.get(v, 0.0) * np.arange(T)
        out[v] = column
    for k, s in enumerate(shocks):
        column = out[s].to_numpy(float, copy=True) if s in out.columns else np.full(len(full), np.nan)
        column[t0:t0 + T] = dev[:, k] + steady.get(s, 0.0)
        out[s] = column
    method = {"type": "first-order rational expectations", "expectations": "anticipated unless named unanticipated",
              **({"conditioning": "least norm"} if least_norm and holding else {}),
              **({"ranges": "least-norm free shocks within the bounds (SLSQP)"} if sc.ranges else {})}
    if plan is not None:
        method["regimes"] = plan.spells(T)
    held = _held_record(sc, periods, x, dev, variables, shocks, steady, trend, least_norm and holding)
    if held:
        method["conditions"] = held["conditions"]
    from .._capture import model_record
    from .._lineage import recording, release_vintages, solution_record

    recorded = recording()  # not for the draws of a loop that keeps only the path's numbers
    if data is not None and recorded:  # what the path started from: the data's cutoff, release dates and, for a filter's estimates, its tunes
        method["forecast"] = solution_record(data, observed, shocks, periods, "LinearSolution.solve")
    request = getattr(getattr(data, "meta", None), "vintage", None)
    provenance = Provenance(
        data_vintages={**{v: data.variables[v].vintage for v in data.names if v in data.variables}, **release_vintages(data)}
        if data is not None and recorded else {},
        vintage_request=(dict(request) if request else {"policy": "unknown"}) if data is not None else None,
        spec={"variables": observed, "shocks": shocks, "scenario": sc.name, "unanticipated": list(sc.unanticipated),
              "targets": list(sc.hold), "free": list(sc.free),
              **({"held": held["held"], "implied shocks": held["implied"]} if held else {}),
              **({"ranges": sorted({*sc.hold_lower, *sc.hold_upper})} if sc.ranges else {}),
              "model": model_record(getattr(sol, "model", sol))},
        method=method,
        sample=(str(periods[0]), str(periods[-1])), nobs=T, dropped=0, package_version=__version__,
        data_fingerprint=data_fingerprint(data) if recorded else None,
        resolved={"start": record, **({"conditioning": diagnostics} if diagnostics is not None else {})},
        labels=_labels(sol, data, [*observed, *shocks]) or None,
    )
    shell = Dataset.from_frame(out) if data is None else data
    variables_meta = {k: v for k, v in shell.variables.items() if k in out.columns}
    for name, label in (provenance.labels or {}).items():  # the model's labels where the data give none, so the
        # implied shocks taken out of the path (solution.solved().keep(*shocks)) keep what each shock is
        if name in out.columns:
            variables_meta[name] = _labelled(variables_meta.get(name), name, label)
    from .model import solved_frame

    return Solution(out, shell.axes, variables_meta, meta=shell.meta, model=sol, scenario=sc, converged=True, iterations=0,
                    provenance=provenance, convergence=solved_frame(periods)), sol, plan


def _labels(sol: Any, data: Dataset | None, names: list[str]) -> dict[str, dict[str, str]]:
    """What the variables and shocks are, for charts: the model's labels, then the data's (``series_labels``)."""
    from ..metadata import normalised_labels, series_labels

    found = {k: v for k, v in normalised_labels(getattr(sol, "labels", None) or {}).items() if k in names}
    return {**found, **(series_labels(data, names) if data is not None else {})}


def _labelled(variable: Any, name: str, label: Mapping[str, str]) -> Any:
    """``variable`` (a ``Variable``, or None) with ``label``'s label and units where it has none."""
    import dataclasses

    from ..metadata import Variable

    found = variable if variable is not None else Variable(name)
    changes = {k: label[k] for k in ("label", "units") if label.get(k) and not getattr(found, k, "")}
    return dataclasses.replace(found, **changes) if changes else found


def _held_record(sc: Scenario, periods: pd.PeriodIndex, x: np.ndarray, dev: np.ndarray, variables: list[str], shocks: list[str],
                 steady: Mapping[str, float], trend: Mapping[str, float], least_norm: bool) -> dict[str, Any]:
    """What a scenario's provenance records of its holds: each held variable with its target path and the shock freed
    for it (paired in order; all free shocks together for a least-norm plan), a condition for each held period (the
    target, the value achieved and, when paired, the freed shock's value there), and the free shocks' implied paths
    over the held periods."""
    if not sc.hold:
        return {}
    held, conditions, implied = [], [], {}
    pairs = list(zip(sc.hold.items(), [None] * len(sc.hold) if least_norm else sc.free))
    last = -1
    for (v, path), s in pairs:
        p = _path(path, periods)
        at = np.flatnonzero(np.isfinite(p))
        held.append({"variable": v, "freed shock": s if s is not None else list(sc.free),
                     "path": {str(periods[t]): float(p[t]) for t in at}})
        j = variables.index(v)
        for t in at:
            row: dict[str, Any] = {"target": v, "period": str(periods[t]), "value": float(p[t]),
                                   "achieved": float(x[t, j] + steady[v] + trend.get(v, 0.0) * int(t))}
            if s is not None:
                row.update({"freed shock": s, "implied shock": float(dev[t, shocks.index(s)] + steady.get(s, 0.0))})
            conditions.append(row)
        last = max(last, int(at.max()) if len(at) else -1)
    for s in sc.free:
        k = shocks.index(s)
        implied[s] = {str(periods[t]): float(dev[t, k] + steady.get(s, 0.0)) for t in range(last + 1)}
    return {"held": held, "conditions": conditions, "implied": implied}


class _Context:
    """What the rank diagnostics and refusals of a plan need: its scenario, periods, names, which shocks are surprises,
    and the responses to shocks as if anticipated (``news``)."""

    def __init__(self, sc: Scenario, periods: pd.PeriodIndex, variables: list[str], shocks: list[str], surprise: np.ndarray,
                 news: Any) -> None:
        self.sc, self.periods, self.variables, self.shocks, self.surprise, self.news = sc, periods, variables, shocks, surprise, news

    def label(self, row: tuple[int, int]) -> dict[str, str]:
        return {"variable": self.variables[row[1]], "period": str(self.periods[row[0]])}


def _rank_record(A: np.ndarray, g: np.ndarray, rows: list[tuple[int, int]], ctx: _Context, method: str,
                 unknowns: list[tuple[int, int]]) -> dict[str, Any]:
    """The rank diagnostics of the exact holds ``A u = g`` (one row per held value, in the order given: variable, then
    period): the rank, the condition number of its rank-r part, and which held values are redundant (a combination of
    earlier ones, and consistent with them, or moved by no free shock and already met), inconsistent (a combination of
    earlier ones with a different value) or unreachable (moved by no free shock, and not met). Row indices of the last
    three are kept under ``_flags`` for ``_refuse``."""
    n, m = A.shape
    sing = np.linalg.svd(A, compute_uv=False) if n and m else np.zeros(0)
    top = float(sing[0]) if len(sing) else 0.0
    cut = 1e-10 * max(1.0, top)
    rank = int(np.sum(sing > cut))
    tol = 1e-8 * max(1.0, float(np.max(np.abs(g))) if n else 1.0)
    flags: dict[str, list[int]] = {"redundant": [], "inconsistent": [], "unreachable": []}
    kept: list[int] = []
    basis = np.zeros((0, m))
    for r in range(n):  # rows in order, kept when they add to the span of those kept before (Gram-Schmidt, twice)
        a = A[r]
        rest = a - basis.T @ (basis @ a)
        rest = rest - basis.T @ (basis @ rest)
        size = float(np.linalg.norm(rest))
        if size > cut:
            basis = np.vstack([basis, rest / size])
            kept.append(r)
        elif float(np.linalg.norm(a)) <= cut:
            flags["redundant" if abs(g[r]) <= tol else "unreachable"].append(r)
        else:
            c = np.linalg.lstsq(A[kept].T, a, rcond=None)[0]
            flags["redundant" if abs(g[r] - c @ g[kept]) <= tol else "inconsistent"].append(r)
    return {"method": method, "holds": list(ctx.sc.hold), "free": list(ctx.sc.free), "n_conditions": n, "n_unknowns": m,
            "rank": rank, "condition_number": float(top / sing[rank - 1]) if rank else None,
            **{k: [ctx.label(rows[r]) for r in v] for k, v in flags.items()}, "_flags": flags}


def _refuse(record: dict[str, Any], A: np.ndarray, rows: list[tuple[int, int]], unknowns: list[tuple[int, int]], ctx: _Context,
            permitted: Mapping[int, list[int]], instruments: Mapping[str, str] | None) -> None:
    """Raise ``infeasible_hold`` for the held values the free shocks cannot meet: one that none of the shocks it may use
    moves (``before_surprise`` when one of them, a surprise, would move it if it were known in advance from a later
    period; ``underidentified`` otherwise), then any inconsistent with the others (``inconsistent``)."""
    flags = record.pop("_flags")
    cut = 1e-10 * max(1.0, float(np.max(np.abs(A))) if A.size else 1.0)
    stuck = []
    for r, (t, j) in enumerate(rows):
        cols = [c for c, (_, k) in enumerate(unknowns) if k in permitted.get(j, [])]
        if r in flags["redundant"] and r not in flags["unreachable"] and float(np.max(np.abs(A[r]), initial=0.0)) <= cut:
            continue  # moved by nothing, but already met
        if float(np.max(np.abs(A[r, cols]), initial=0.0)) <= cut:
            stuck.append(r)
    if stuck:
        late = []
        for r in stuck:
            t, j = rows[r]
            for k in permitted.get(j, []):
                if ctx.surprise[k] and any(abs(ctx.news(_unit(len(ctx.periods), len(ctx.shocks), tau, k))[t, j]) > cut
                                           for tau in range(t + 1, len(ctx.periods))):
                    late.append(r)
                    break
        reason = "before_surprise" if late else "underidentified"
        which = late or stuck
        names = list(dict.fromkeys(ctx.shocks[k] for r in which for k in permitted.get(rows[r][1], [])))
        text = ("a surprise (unanticipated) free shock is asked to move a held value before it occurs" if late else
                "no free shock it may use moves a held value")
        raise ModelError(f"the free shocks cannot put the targets on their paths: {text} "
                         f"({_where([ctx.label(rows[r]) for r in which])})",
                         code="infeasible_hold", details=_failure(reason, [ctx.label(rows[r]) for r in which], record, ctx.sc,
                                                                 names, instruments))
    if flags["inconsistent"]:
        bad = [ctx.label(rows[r]) for r in flags["inconsistent"]]
        raise ModelError("the free shocks cannot meet the exact holds: some held values contradict others "
                         f"({_where(bad)}); hold fewer values, or make some "
                         "soft with hold_sd=", code="infeasible_hold",
                         details=_failure("inconsistent", bad, record, ctx.sc, list(ctx.sc.free), instruments))


def _where(conditions: list[dict[str, str]]) -> str:
    return ", ".join(f"{c['variable']} in {c['period']}" for c in conditions)


def _unit(T: int, n: int, t: int, k: int) -> np.ndarray:
    unit = np.zeros((T, n))
    unit[t, k] = 1.0
    return unit


def _failure(reason: str, conditions: list[dict[str, str]], record: Mapping[str, Any], sc: Scenario, shocks: list[str],
             instruments: Mapping[str, str] | None) -> dict[str, Any]:
    """The details of an ``infeasible_hold`` refusal: the reason, the first held value and every one concerned, the
    held variables, the free shocks concerned, and the rank diagnostics."""
    first = conditions[0] if conditions else {"variable": "", "period": ""}
    return {"reason": reason, "variable": first["variable"], "period": first["period"],
            "periods": list(dict.fromkeys(c["period"] for c in conditions)), "conditions": conditions,
            "holds": list(sc.hold), "free": list(sc.free), "shocks": shocks,
            **({"instrument": instruments.get(first["variable"], "")} if instruments else {}),
            "rank": record["rank"], "n_conditions": record["n_conditions"], "n_unknowns": record["n_unknowns"]}


def _start_state(start: Any, data: Dataset | None, frame: pd.DataFrame, full: pd.PeriodIndex, t0: int, first: pd.Period,
                 states: list[tuple[int, str, int]], n: int, observed: list[str], steady: Mapping[str, float],
                 trend: Mapping[str, float]) -> tuple[np.ndarray, dict[str, Any], dict[tuple[str, pd.Period], float]]:
    """The starting state in deviations from the steady state (``start``: see ``START``), the record of it for
    ``provenance.resolved["start"]`` (what was asked, where it came from, and each state's level by period), and the
    levels a given state supplies, to write into the path's history."""
    x0 = np.zeros(n)
    requested = "default" if start is None else "given" if isinstance(start, Mapping) else str(start)
    origin = ("data" if data is not None else "steady_state") if start is None else requested
    need = [(j, base, lag, first - 1 - lag) for j, base, lag in states]
    levels: dict[str, dict[str, float]] = {}
    given: dict[tuple[str, pd.Period], float] = {}

    def refuse(missing: list[tuple[str, pd.Period]], text: str) -> None:
        inputs = [f"{b}[{p}]" for b, p in missing]
        raise ModelError(f"starting values are missing for {', '.join(f'{b} in {p}' for b, p in missing)}; {text}",
                         code="missing_input", details={
                             "role": "initial_state", "variable": missing[0][0], "period": str(missing[0][1]),
                             "variables": list(dict.fromkeys(b for b, _ in missing)), "periods": [str(p) for _, p in missing],
                             "inputs": inputs, "input": inputs[0], "start": requested})

    def ref(base: str, lag: int) -> float:
        return steady[base] + trend.get(base, 0.0) * (-1 - lag)  # the path's reference is the first period

    if origin == "steady_state":
        for j, base, lag, period in need:
            levels.setdefault(base, {})[str(period)] = float(ref(base, lag))
    elif origin == "data":
        missing = []
        for j, base, lag, period in need:
            pos = t0 - 1 - lag
            value = frame[base].iloc[pos] if data is not None and base in frame.columns and pos >= 0 else np.nan
            if not np.isfinite(value):
                missing.append((base, period))
                continue
            x0[j] = float(value) - ref(base, lag)
            levels.setdefault(base, {})[str(period)] = float(value)
        if missing:
            refuse(missing, "give them in the data (a fitted model's smoothed variables have them), or no data to start "
                            "from the steady state" if start is None else
                            "give them in the data, or start='steady_state' or a mapping of levels to start elsewhere")
    else:
        unknown = [str(k) for k in start if k not in observed]
        if unknown:
            raise ModelError(f"start=: {', '.join(unknown)} are not variables of this solution", code="unknown_name",
                             details={"field": "start", "names": unknown, "role": "variables"})
        table: dict[str, dict[pd.Period, float]] = {}
        for base, value in start.items():
            if isinstance(value, (Mapping, pd.Series)):
                items = value.items()
                table[base] = {pd.Period(str(p), freq=first.freq): float(v) for p, v in items}
            else:
                table[base] = {first - 1: float(value)}
        late = [(b, p) for b, d in table.items() for p in d if p >= first]
        if late:
            raise ModelError(f"start=: a starting value is dated in or after the span's first period ({first}): "
                             f"{', '.join(f'{b} in {p}' for b, p in late)}", code="misdated_input",
                             details={"field": "start", "variable": late[0][0], "period": str(late[0][1]),
                                      "periods": [str(p) for _, p in late], "first": str(first), "role": "initial_state"})
        missing = []
        for j, base, lag, period in need:
            value = table.get(base, {}).get(period, np.nan)
            if not np.isfinite(value):
                missing.append((base, period))
                continue
            x0[j] = float(value) - ref(base, lag)
            levels.setdefault(base, {})[str(period)] = float(value)
        if missing:
            refuse(missing, "give each a level in start= (a number for the period before the span, or a mapping of "
                            "periods to values for longer lags)")
        given = {(b, p): v for b, d in table.items() for p, v in d.items() if np.isfinite(v)}
    record = {"requested": requested, "origin": origin, "period": str(first - 1), "state": levels}
    return x0, record, given


def _least_norm(sc: Scenario, periods: pd.PeriodIndex, variables: list[str], shocks: list[str], steady: Mapping[str, float],
                trend: Mapping[str, float], dev: np.ndarray, x0: np.ndarray, run: Any, free_for: Mapping[str, list[str]],
                context: _Context) -> tuple[np.ndarray, dict[str, Any]]:
    """The free shocks of a least-norm conditional forecast, added to ``dev``, and the plan's rank diagnostics: each free
    shock is free in every period up to the last held one (with ``free_for``, the last held period of the variables
    that may use it); minimise sum (z / free_sd)^2 + sum over soft holds ((value - target) / hold_sd)^2, subject to the
    exact holds. The exact holds are met by the minimum-norm solution, the soft ones then traded off against the size
    of the shocks in the space the exact ones leave free."""
    hard: list[tuple[int, int, float]] = []
    soft: list[tuple[int, int, float, float]] = []
    last_of: dict[str, int] = {}  # each held variable's last held period
    for v, path in sc.hold.items():
        p = _path(path, periods)
        sd = _path(sc.hold_sd.get(v), periods)
        for t in np.flatnonzero(np.isfinite(p)):
            target = float(p[t]) - steady[v] - trend.get(v, 0.0) * int(t)
            s = float(sd[t]) if np.isfinite(sd[t]) else 0.0
            if s < 0:
                raise ModelError(f"hold_sd= for {v} is negative in {periods[t]}: give zero (exact) or a positive number")
            if s == 0:
                hard.append((int(t), variables.index(v), target))
            else:
                soft.append((int(t), variables.index(v), target, s))
            last_of[v] = max(last_of.get(v, -1), int(t))
    ranged: list[tuple[int, int, float, float]] = []  # (period, variable, lower, upper) in deviations
    for v in dict.fromkeys([*sc.hold_lower, *sc.hold_upper]):
        lo, hi = _path(sc.hold_lower.get(v), periods), _path(sc.hold_upper.get(v), periods)
        for t in np.flatnonzero(np.isfinite(lo) | np.isfinite(hi)):
            ref = steady[v] + trend.get(v, 0.0) * int(t)
            low = float(lo[t]) - ref if np.isfinite(lo[t]) else -np.inf
            high = float(hi[t]) - ref if np.isfinite(hi[t]) else np.inf
            if low > high:
                raise ModelError(f"the range for {v} in {periods[t]} has its lower bound above its upper bound")
            ranged.append((int(t), variables.index(v), low, high))
    last = max(t for t, *_ in (*hard, *soft, *ranged))
    window = {s: last for s in sc.free}  # the last period each free shock is free in
    if free_for:
        last_ranged = max((t for t, *_ in ranged), default=-1)  # ranges may use every free shock
        window = {s: max([last_ranged, *(last_of.get(v, -1) for v, ss in free_for.items() if s in ss)]) for s in sc.free}
    unknowns = [(t, shocks.index(s)) for s in sc.free for t in range(window[s] + 1)]
    weight = np.array([float(sc.free_sd.get(shocks[k], 1.0)) for _, k in unknowns])
    base = run(dev, x0)
    responses = np.empty((len(unknowns), *base.shape))
    for c, (t, k) in enumerate(unknowns):
        unit = np.zeros_like(dev)
        unit[t, k] = 1.0
        responses[c] = run(unit, np.zeros_like(x0), constant=False)  # without the regimes' constants
    # in scaled shocks u = z / free_sd: the conditions are A u = g
    A_h = np.array([responses[:, t, j] * weight for t, j, _ in hard]).reshape(len(hard), len(unknowns))
    g_h = np.array([target - base[t, j] for t, j, target in hard])
    A_s = np.array([responses[:, t, j] * weight / s for t, j, _, s in soft]).reshape(len(soft), len(unknowns))
    g_s = np.array([(target - base[t, j]) / s for t, j, target, s in soft])
    rows = [(t, j) for t, j, _ in hard]
    record = _rank_record(A_h, g_h, rows, context, "least norm", unknowns)
    record.update({"soft": len(soft), "ranges": len(ranged), "free_for": {v: list(ss) for v, ss in free_for.items()} or None,
                   "free_until": {s: str(periods[w]) for s, w in window.items()}, "_hard": hard})
    permitted = {variables.index(v): [shocks.index(s) for s in free_for.get(v, sc.free)] for v in sc.hold}
    _refuse(record, A_h, rows, unknowns, context, permitted, None)
    if hard:
        u = np.linalg.lstsq(A_h, g_h, rcond=None)[0]  # the minimum-norm shocks that meet the exact holds
        if not np.allclose(A_h @ u, g_h, atol=1e-8 * max(1.0, float(np.max(np.abs(g_h))))):
            bad = [context.label(rows[r]) for r in np.flatnonzero(np.abs(A_h @ u - g_h) > 1e-8 * max(1.0, float(np.max(np.abs(g_h)))))]
            raise ModelError("the free shocks cannot meet the exact holds: free more shocks, hold fewer values, or make "
                             "some holds soft with hold_sd= (an unanticipated shock cannot move a variable before it occurs)",
                             code="infeasible_hold", details=_failure("inconsistent", bad, record, sc, list(sc.free), None))
        _, sing, vt = np.linalg.svd(A_h)
        rank = int(np.sum(sing > 1e-10 * max(1.0, float(sing[0]) if len(sing) else 1.0)))
        N = vt[rank:].T  # what the exact holds leave free
    else:
        u, N = np.zeros(len(unknowns)), np.eye(len(unknowns))
    if soft and N.shape[1]:
        lhs = np.vstack([N, A_s @ N])
        rhs = np.concatenate([-u, g_s - A_s @ u])
        u = u + N @ np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    if ranged:
        u = _within(u, ranged, responses, base, weight, A_h, g_h, A_s, g_s)
    out = dev.copy()
    for (t, k), value in zip(unknowns, u * weight):
        out[t, k] += value
    return out, record


def _within(u: np.ndarray, ranged: list[tuple[int, int, float, float]], responses: np.ndarray, base: np.ndarray, weight: np.ndarray,
            A_h: np.ndarray, g_h: np.ndarray, A_s: np.ndarray, g_s: np.ndarray) -> np.ndarray:
    """The least-norm scaled shocks ``u`` with the ranges added: minimise |u|^2 + |A_s u - g_s|^2 subject to the exact
    holds and lower <= base + A_r u <= upper, from the solution without the ranges (optimal when it meets them)."""
    from scipy import optimize

    A_r = np.array([responses[:, t, j] * weight for t, j, _, _ in ranged]).reshape(len(ranged), len(u))
    level = np.array([base[t, j] for t, j, _, _ in ranged])
    lower = np.array([lo for *_, lo, _ in ranged]) - level
    upper = np.array([hi for *_, hi in ranged]) - level
    scale = max(1.0, float(np.max(np.abs(np.concatenate([lower[np.isfinite(lower)], upper[np.isfinite(upper)], [0.0]])))))
    tol = 1e-8 * scale
    x = A_r @ u
    if np.all(x >= lower - tol) and np.all(x <= upper + tol):
        return u
    constraints = []
    if len(g_h):
        constraints.append({"type": "eq", "fun": lambda v: A_h @ v - g_h, "jac": lambda v: A_h})
    lo_rows, hi_rows = np.isfinite(lower), np.isfinite(upper)
    if lo_rows.any():
        constraints.append({"type": "ineq", "fun": lambda v: A_r[lo_rows] @ v - lower[lo_rows], "jac": lambda v: A_r[lo_rows]})
    if hi_rows.any():
        constraints.append({"type": "ineq", "fun": lambda v: upper[hi_rows] - A_r[hi_rows] @ v, "jac": lambda v: -A_r[hi_rows]})

    def objective(v: np.ndarray) -> tuple[float, np.ndarray]:
        r = A_s @ v - g_s
        return float(v @ v + r @ r), 2 * v + 2 * A_s.T @ r

    found = optimize.minimize(objective, u, jac=True, method="SLSQP", constraints=constraints,
                              options={"ftol": 1e-14, "maxiter": 1000})
    v = found.x
    x = A_r @ v
    met = np.all(x >= lower - 1e-6 * scale) and np.all(x <= upper + 1e-6 * scale) and (
        not len(g_h) or np.allclose(A_h @ v, g_h, atol=1e-6 * max(1.0, float(np.max(np.abs(g_h))))))
    if not met:
        raise ModelError("the free shocks cannot keep the variables within the ranges (and meet the exact holds): free more "
                         "shocks, widen the ranges, or hold fewer values")
    return v


# public as pymetrix.extension.plan_state_of (provisional: may change in a minor version)
def _state_of(name: str, observed: list[str]) -> tuple[str | None, int]:
    """The variable and lag a state stands for: ``x`` is x at t-1 (lag 0 beyond the one in the state), ``x_lag2`` is
    x two periods further back; leads are not states."""
    if name in observed:
        return name, 0
    base, _, tail = name.rpartition("_")
    if base in observed and tail.startswith("lag") and tail[3:].isdigit():
        return base, int(tail[3:])
    return None, 0
