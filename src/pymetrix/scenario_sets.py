"""Scenario lists: a model solved under several named scenarios, compared with one of them, the baseline.

    c = scenarios(fit, {"baseline": Scenario(), "tight": Scenario(shift={"ei": {"2025Q1": 1.0}})}, ("2025Q1", "2027Q4"))
    c.table("y"); c.difference("tight", "baseline"); c.plot(["y", "pi"])
    c.impact(["y", "pi"], at="average")   # a scenario per row: how far each is from the baseline
    c.plot(["y", "pi"], deviations=True)  # each scenario less the baseline
    Report.from_template("policy_brief", {"Monetary policy options": c})
    c = compare_solutions(baseline=sol1, tight=sol2)    # solutions already computed (Model > Solve model)

A scenario that fails to solve is kept with its error rather than stopping the others. ``workers=n`` solves the
scenarios in ``n`` processes (``pymetrix._processes``); each process starts by importing pymetrix (about a second),
so this pays for scenarios that each take a while.

Parameter sweeps (``sweep``, ``SweepResult``) are in ``pymetrix.sweeps``, which runs its jobs through ``_run_all``
here and still exports these names. Scenario sets are the core's (``pymetrix-fiscal`` and the semi-structural models
use them): docs/design/plugin-split.md, "`pymetrix-macro`: a staged plan", stage 1.
"""

from __future__ import annotations

import pickle
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from ._api import api
from .errors import NotFoundError, SpecificationError
from .output import Table
from ._maturity import maturity

__all__ = ["ScenarioSet", "compare_solutions", "scenarios"]


# --- running jobs, in this process or several -----------------------------------------------------------

# public as pymetrix.extension.run_scenarios (provisional: may change in a minor version)
def _run_all(job: Callable[..., Any], args: list[tuple], workers: int | None) -> list[tuple[Any, str | None]]:
    """(result, error) for each job's arguments; in ``workers`` processes when more than one (``pymetrix._processes``:
    Cancel starts no further run and stops those running)."""
    from .progress import report

    if workers and workers > 1 and len(args) > 1:
        try:
            pickle.dumps((job, args[0]))
        except Exception as exc:  # noqa: BLE001 - say what cannot go to another process
            raise SpecificationError(f"these runs cannot be sent to other processes ({exc}); use workers=1, or define the function "
                                     "at the top level of a module rather than as a lambda") from None
        from ._processes import run_in_processes

        finished = [0]

        def progress(k: int, result: Any) -> None:
            finished[0] += 1
            report(finished[0] / len(args), f"run {finished[0]} of {len(args)} done")

        out = run_in_processes([(_guarded, (job, *a)) for a in args], int(workers), progress, what="run")
        if out is not None:
            return out
    from .threads import blas_threads

    out = []
    with blas_threads():
        for k, a in enumerate(args):
            report(k / len(args), f"run {k + 1} of {len(args)}")  # outside the guard: Cancel stops the sweep
            out.append(_guarded(job, *a))
    return out


# public as pymetrix.extension.scenario_guarded (provisional: may change in a minor version)
def _guarded(job: Callable[..., Any], *args: Any) -> tuple[Any, str | None]:
    """A job run, its error kept as text: (result, None), or (None, "Error: message") when it failed."""
    try:
        return job(*args), None
    except Exception as exc:  # noqa: BLE001 - one failed run must not stop the others
        return None, f"{type(exc).__name__}: {exc}"


# --- scenario lists -------------------------------------------------------------------------------------

def _scenario_job(source: Any, scenario: Any, span: Any, data: Any) -> Any:
    if getattr(type(source), "_scenarios_forecast", False):  # an estimated model (FittedModel): forecast from its data
        return source.forecast(span, scenario=scenario, data=data)
    return source.solve(data, span, scenario)


@dataclass(frozen=True, eq=False)
class ScenarioSet:
    """Model paths under several named scenarios, compared with one of them, the baseline: see the module docstring.

    ``baseline`` is the scenario the others are measured against: the one given, else one named "baseline", else the
    first. ``deviations``, ``impact`` and ``plot(deviations=True)`` show each scenario less the baseline, which is
    what a policy brief reports (``Report.from_template("policy_brief", {...: set})``). ``with_loss`` sets a
    quadratic loss to rank the scenarios by (``losses``): as optimal control's, the sum over the periods solved and the
    variables weighted of discount^t * weight * (value - desired)^2."""

    solutions: Mapping[str, Any]  # name -> Solution (None where it failed)
    errors: Mapping[str, str | None] = field(default_factory=dict)
    baseline: str = ""  # the scenario the others are compared with ("": one named "baseline", else the first)
    loss: Mapping[str, float] = field(default_factory=dict)  # variable -> weight of its squared gap (with_loss)
    desired: Mapping[str, float] = field(default_factory=dict)  # variable -> the value its gap is measured from (0)
    discount: float = 1.0  # the loss's discount factor per period; 1: none
    shown: tuple[str, ...] = ()  # the variables its charts and tables show first (showing); empty: the model's order
    labels: Mapping[str, str] = field(default_factory=dict)  # scenario -> its name in words, for the charts' legends (showing)
    densities: Mapping[str, Mapping[int, Any]] = field(default_factory=dict)  # scenario -> horizon -> predictive distribution (at-risk scenarios)
    provenance: Any = field(default=None, repr=False)  # the baseline's (model, data, span), with the scenarios under its method (pymetrix.metadata.Provenance)

    def __post_init__(self) -> None:
        if self.baseline and self.baseline not in self.solutions:
            raise NotFoundError(f"no scenario {self.baseline!r} to use as the baseline; the scenarios are {', '.join(self.solutions)}")
        if not self.baseline and self.solutions:
            object.__setattr__(self, "baseline", "baseline" if "baseline" in self.solutions else next(iter(self.solutions)))

    def __getitem__(self, name: str) -> Any:
        if self.errors.get(name):
            raise SpecificationError(f"the scenario {name!r} failed: {self.errors[name]}")
        return self.solutions[name]

    @property
    def names(self) -> list[str]:
        return list(self.solutions)

    @property
    def alternatives(self) -> list[str]:
        """The scenarios other than the baseline that solved."""
        return [n for n, sol in self.solutions.items() if n != self.baseline and sol is not None]

    def with_baseline(self, name: str) -> ScenarioSet:
        """The same scenarios, compared with ``name``."""
        return replace(self, baseline=name)

    @api()
    def showing(self, variables: Sequence[str] | str = (), labels: Mapping[str, str] | None = None) -> ScenarioSet:
        """The same scenarios, their charts and tables showing ``variables`` first (the policy rate, inflation and the
        gap, say, rather than the model's first variables), and their legends naming each scenario in words
        (``labels``: ``{"rate_held": "Policy rate held at 2.75%"}``)."""
        names = [v.strip() for v in variables.split(",")] if isinstance(variables, str) else [str(v) for v in variables]
        names = [v for v in names if v]
        unknown = [v for v in names if v not in self.variables]
        if unknown:
            raise NotFoundError(f"no {', '.join(map(repr, unknown))} in the scenarios' paths; they have {', '.join(self.variables[:12])}...")
        stray = [n for n in (labels or {}) if n not in self.solutions]
        if stray:
            raise NotFoundError(f"no scenario {stray[0]!r} to label; the scenarios are {', '.join(self.solutions)}")
        return replace(self, shown=tuple(names) or self.shown, labels={**self.labels, **{k: str(v) for k, v in (labels or {}).items()}})

    def label(self, variable: str) -> str:
        """A variable's description, from its solutions' model (its ``labels``) or data, or "" when none has one."""
        for sol in self.solutions.values():
            if sol is None:
                continue
            found = (getattr(getattr(sol, "model", None), "labels", None) or {}).get(variable)
            if isinstance(found, Mapping):
                found = found.get("label")
            if not found and variable in (getattr(sol, "variables", None) or {}):
                found = sol.variables[variable].label
            if found:
                return str(found)
        return ""

    @api()
    def with_loss(self, loss: Mapping[str, float], desired: Mapping[str, float] | None = None, discount: float = 1.0) -> ScenarioSet:
        """The same scenarios with a loss to rank them by (``losses``, the window's Loss tab, the policy brief):
        ``loss`` the weight on each variable's squared gap (``{"pi": 1, "ygap": 0.5}``), ``desired`` the value each gap
        is measured from (``{"pi": 2}``; 0 otherwise), ``discount`` per period (1: none), as optimal control's."""
        weights = {str(k): float(v) for k, v in dict(loss).items()}
        goals = {str(k): float(v) for k, v in dict(desired or {}).items()}
        if not weights:
            raise SpecificationError("give the loss's weights, e.g. {'pi': 1, 'ygap': 0.5}")
        if any(w < 0 or not np.isfinite(w) for w in weights.values()):
            raise SpecificationError("the loss's weights are numbers of zero or more")
        if not 0 < float(discount) <= 1:
            raise SpecificationError(f"the discount factor is above 0 and at most 1; got {discount!r}")
        extra = sorted(set(goals) - set(weights))
        if extra:
            raise SpecificationError(f"desired values for {', '.join(extra)}, which are not in the loss")
        missing = sorted(set(weights) - set(self.variables))
        if missing:
            raise NotFoundError(f"no variable {', '.join(missing)} in the scenarios; they have {', '.join(self.variables[:12])}")
        return replace(self, loss=weights, desired=goals, discount=float(discount))

    def losses(self) -> Table:
        """Each scenario's loss (``with_loss``): a row per scenario that solved, a column per variable's part, the
        total, and the total less the baseline's (negative: better than the baseline)."""
        if not self.loss:
            raise SpecificationError("set the loss first: with_loss({'pi': 1, 'ygap': 0.5}, desired={'pi': 2})")
        rows = {}
        for name, sol in self.solutions.items():
            if sol is None:
                continue
            paths = self._paths(sol)
            weights = self.discount ** np.arange(len(paths))
            parts = {v: float(w * np.nansum(weights * (paths[v].to_numpy(float) - self.desired.get(v, 0.0)) ** 2))
                     for v, w in self.loss.items()}
            rows[name] = {**parts, "loss": sum(parts.values())}
        frame = pd.DataFrame.from_dict(rows, orient="index")
        frame.index.name = "scenario"
        if self.baseline in frame.index:
            frame["less baseline"] = frame["loss"] - frame.loc[self.baseline, "loss"]
        terms = " + ".join(f"{w:g}·({v}{f' − {self.desired[v]:g}' if self.desired.get(v) else ''})²" for v, w in self.loss.items())
        when = f", discounted by {self.discount:g} a period" if self.discount != 1 else ""
        return Table.from_frame(frame, title=f"Loss: the sum over the periods of {terms}{when}")

    @staticmethod
    def _paths(sol: Any) -> pd.DataFrame:
        return sol.solved().frame if hasattr(sol, "solved") else sol.frame

    @property
    def variables(self) -> list[str]:
        """The variables every scenario that solved has, in the first's order."""
        frames = [self._paths(s) for s in self.solutions.values() if s is not None]
        return [] if not frames else [c for c in frames[0].columns if all(c in f.columns for f in frames[1:])]

    def frame(self, variable: str) -> pd.DataFrame:
        """``variable`` in each scenario, side by side (the periods the scenarios solved)."""
        cols = {}
        for name, sol in self.solutions.items():
            if sol is None:
                continue
            if variable not in sol.frame.columns:
                raise NotFoundError(f"no variable {variable!r} in scenario {name!r}")
            cols[name] = self._paths(sol)[variable]
        return pd.DataFrame(cols)

    def table(self, variable: str) -> Table:
        return Table.from_frame(self.frame(variable), title=f"{variable} by scenario")

    def difference(self, scenario: str, baseline: str | None = None, variables: Sequence[str] | None = None) -> Table:
        """Each variable in ``scenario`` less ``baseline`` (the set's baseline if not given), period by period."""
        baseline = baseline or self.baseline
        a, b = self[scenario], self[baseline]
        part_a, part_b = self._paths(a), self._paths(b)
        names = list(variables) if variables else [c for c in part_a.columns if c in part_b.columns]
        diff = part_a[names] - part_b[names]
        return Table.from_frame(diff, title=f"{scenario} less {baseline}")

    def deviations(self, variable: str, percent: bool = False) -> pd.DataFrame:
        """``variable`` in each scenario less the baseline, side by side; ``percent``: as a percentage of the
        baseline (for levels, not rates)."""
        both = self.frame(variable)
        if self.baseline not in both.columns:
            raise SpecificationError(f"the baseline {self.baseline!r} failed: {self.errors.get(self.baseline)}")
        base = both[self.baseline]
        others = both[[n for n in both.columns if n != self.baseline]]
        return others.sub(base, axis=0).div(base, axis=0) * 100 if percent else others.sub(base, axis=0)

    def impact(self, variables: Sequence[str] | str | None = None, at: Any = "average", percent: bool = False) -> Table:
        """A scenario per row and a variable per column: how far each scenario is from the baseline. ``at``:
        ``"average"`` over the periods solved, ``"end"`` (the last period), ``"peak"`` (the largest departure, with
        its sign) or a period."""
        names = [variables] if isinstance(variables, str) else list(variables or self.variables[:8])
        if not self.alternatives:
            raise SpecificationError("no scenario besides the baseline solved: nothing to compare")
        cols = {}
        for v in names:
            dev = self.deviations(v, percent)
            if at == "average":
                cols[v] = dev.mean()
            elif at == "end":
                cols[v] = dev.iloc[-1]
            elif at == "peak":
                cols[v] = dev.apply(lambda c: c.loc[c.abs().idxmax()] if c.notna().any() else np.nan)
            else:
                key = pd.Period(str(at), freq=dev.index.freq) if isinstance(dev.index, pd.PeriodIndex) else at
                if key not in dev.index:
                    raise NotFoundError(f"no period {at!r} among those solved ({dev.index[0]} to {dev.index[-1]})")
                cols[v] = dev.loc[key]
        frame = pd.DataFrame(cols)
        frame.index.name = "scenario"
        when = {"average": "on average", "end": "at the end", "peak": "at the largest departure"}.get(str(at), f"in {at}")
        unit = "per cent of the baseline" if percent else "difference"
        return Table.from_frame(frame, title=f"Each scenario less {self.baseline}, {when} ({unit})")

    def plot(self, variables: Sequence[str] | str | None = None, deviations: bool = False) -> Any:
        """Each variable in a panel, a line per scenario (the baseline first); ``deviations``: each scenario less the
        baseline, with a zero line."""
        from .figures import Figure, Line, Panel

        names = [variables] if isinstance(variables, str) else list(variables or self.shown or self.variables[:6])
        panels = []
        for v in names:
            frame = self.deviations(v) if deviations else self.frame(v)
            order = [n for n in frame.columns if n == self.baseline] + [n for n in frame.columns if n != self.baseline]
            label = self.label(v)
            named = f"{label} ({v})" if label else v
            named_as = getattr(self, "labels", None) or {}  # (a set saved before labels has none)
            panels.append(Panel(tuple(Line(frame[n], named_as.get(n, n)) for n in order), title=named if label else f"{v} less {self.baseline}" if deviations else v))
        title = f"Scenarios less {self.baseline}" if deviations else "Scenarios"
        return Figure(tuple(panels), title=title, columns=min(2, len(panels)))

    @property
    def density_horizons(self) -> list[int]:
        """The horizons every scenario has a predictive distribution for (at-risk scenarios)."""
        sets = [set(d) for d in (getattr(self, "densities", None) or {}).values()]
        return sorted(set.intersection(*sets)) if sets else []

    def plot_densities(self, horizon: int | None = None) -> Any:
        """The scenarios' predictive distributions at ``horizon`` (default: the longest) overlaid, the baseline first:
        the picture of how far each scenario moves the tail (at-risk scenarios, ``AtRisk.scenarios``)."""
        from .figures import Figure, Line, Panel

        hs = self.density_horizons
        if not hs:
            raise SpecificationError("these scenarios have no predictive distributions: they come from AtRisk.scenarios")
        h = hs[-1] if horizon is None else int(horizon)
        if h not in hs:
            raise NotFoundError(f"no densities at horizon {h}; the horizons are {', '.join(map(str, hs))}")
        dists = {n: d[h] for n, d in self.densities.items() if self.solutions.get(n) is not None}
        lo = min(float(d.quantile(0.001)) for d in dists.values())
        hi = max(float(d.quantile(0.999)) for d in dists.values())
        x = np.linspace(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo), 400)
        order = [n for n in dists if n == self.baseline] + [n for n in dists if n != self.baseline]
        named_as = getattr(self, "labels", None) or {}
        lines = tuple(Line(pd.Series(np.asarray(dists[n].pdf(x), float), index=pd.Index(x)), named_as.get(n, n)) for n in order)
        return Figure((Panel(lines, title=f"Predictive densities by scenario, {h} periods ahead"),))

    def summary(self) -> Table:
        rows = [[name, "baseline" if name == self.baseline else "", "ok" if not self.errors.get(name) else self.errors[name]]
                for name in self.solutions]
        if self.loss:
            ranked = self.losses().to_frame()["loss"]
            return Table(["scenario", "role", "status", "loss"],
                         [[*r, float(ranked[r[0]]) if r[0] in ranked.index else float("nan")] for r in rows],
                         title=f"{len(self.solutions)} scenarios, compared with {self.baseline}")
        return Table(["scenario", "role", "status"], rows, title=f"{len(self.solutions)} scenarios, compared with {self.baseline}")

    def __repr__(self) -> str:
        return f"<ScenarioSet: {', '.join(self.solutions)}; baseline {self.baseline}>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


@maturity("beta")
@api("pymetrix:scenarios")
def scenarios(source: Any, scenarios: Mapping[str, Any] | Sequence[Any], span: tuple[Any, Any], data: Any = None,
              workers: int | None = None, baseline: str | None = None) -> ScenarioSet:
    """Solve ``source`` (an estimated model, forecast from the end of its data, or a rational-expectations solution
    with ``data``) under each scenario over ``span``: see the module docstring. ``baseline``: the scenario the others
    are compared with (default: one named "baseline", else the first)."""
    items = list(scenarios.items()) if isinstance(scenarios, Mapping) else [(getattr(s, "name", f"scenario {i + 1}"), s)
                                                                             for i, s in enumerate(scenarios)]
    if not items:
        raise SpecificationError("give the scenarios to compare")
    if len({n for n, _ in items}) != len(items):
        raise SpecificationError("give each scenario its own name")
    runs = _run_all(_scenario_job, [(source, s, span, data) for _, s in items], workers)
    out = ScenarioSet({n: r for (n, _), (r, _) in zip(items, runs)}, {n: e for (n, _), (_, e) in zip(items, runs)},
                      baseline=baseline or "")
    return replace(out, provenance=_scenarios_provenance(out, getattr(source, "provenance", None)))


def _scenarios_provenance(out: ScenarioSet, base: Any = None) -> Any:
    """The provenance of a set of scenarios: the baseline solution's (else the first solved one's, else ``base``),
    with the scenarios, the baseline and any failures under its method."""
    from ._capture import derived_provenance

    solved = [out.solutions.get(out.baseline)] + [s for s in out.solutions.values()]
    first = next((getattr(s, "provenance", None) for s in solved if getattr(s, "provenance", None) is not None), base)
    return derived_provenance(first, scenarios={"type": "scenarios compared with a baseline", "scenarios": list(out.solutions),
                              "baseline": out.baseline, "failed": [n for n, e in out.errors.items() if e] or None})


@maturity("beta")
@api("pymetrix:compare_solutions")
def compare_solutions(**solutions: Any) -> ScenarioSet:
    """Solutions already computed (e.g. by Model > Solve model, one per scenario), side by side; the baseline is the
    one named "baseline", else the first (``.with_baseline(name)`` for another)."""
    if len(solutions) < 2:
        raise SpecificationError("give at least two solutions to compare")
    out = ScenarioSet(dict(solutions), {n: None for n in solutions})
    return replace(out, provenance=_scenarios_provenance(out))
