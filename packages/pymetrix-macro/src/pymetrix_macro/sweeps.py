"""Parameter sweeps and scenario lists: many runs of a model as one step, side by side, optionally in parallel.

    s = sweep(nk, {"phi_pi": [1.2, 1.5, 2.0], "kappa": [0.05, 0.1]}, "irf", periods=20)  # every combination
    s = sweep(nk, {"phi_pi": [1.2, 1.5], "kappa": [0.05, 0.1]}, "moments", grid="zip")     # pairwise
    s.table("y", "ei", horizon=4)      # one value per run: the response of y to ei after 4 periods
    s.plot("y", "ei")                  # the responses of all runs, overlaid
    sweep(nk, {"phi_pi": [1.2, 3.0]}, response="y", shock="epi")   # plot() (and the app's graph) shows this pair first
    s[{"phi_pi": 1.5, "kappa": 0.1}]   # one run's result

    c = scenarios(fit, {"baseline": Scenario(), "tight": Scenario(shift={"ei": {"2025Q1": 1.0}})}, ("2025Q1", "2027Q4"))
    c.table("y"); c.difference("tight", "baseline"); c.plot(["y", "pi"])
    c.impact(["y", "pi"], at="average")   # a scenario per row: how far each is from the baseline
    c.plot(["y", "pi"], deviations=True)  # each scenario less the baseline
    Report.from_template("policy_brief", {"Monetary policy options": c})
    c = compare_solutions(baseline=sol1, tight=sol2)    # solutions already computed (Model > Solve model)

``what`` is what each run of a sweep computes: ``"irf"``, ``"moments"``, ``"fevd"``, ``"steady_state"``,
``"solution"``, ``"occbin"`` (the piecewise-linear path after ``shocks=``, as ``occbin``: how long a constraint such as
a lower bound binds, run by run), or a function of the model with the run's values (``lambda m: m.solve().irf(8)``).

    s = sweep(nk_zlb, {"rho_d": [0.8, 0.9, 0.95]}, "occbin", shocks={"ey": {1: -0.6}}, periods=40, response="rate")
    s.table()                          # each run: the periods each constraint binds, the response's lowest value Parameters are
the model's calibrated parameters, or shock sizes as ``sd_<shock>``. A run that fails (no steady state, no unique
stable solution) is kept with its error rather than stopping the others.

``workers=n`` runs the sweep or scenario list in ``n`` processes. Each process starts by importing pymetrix (about
a second), so this pays for runs that each take a while (estimation, long simulations); templates, models,
solutions and scenarios can all be sent to other processes, but a function given as ``what`` must be defined at
the top level of a module (not a lambda) to run in parallel.

Scenario lists (``ScenarioSet``, ``scenarios``, ``compare_solutions``) are the core's, in ``pymetrix.scenario_sets``;
this module still exports them.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from pymetrix.extension import api
from pymetrix.errors import NotFoundError, SpecificationError
from pymetrix.output import Table
from pymetrix import ScenarioSet, compare_solutions, scenarios  # noqa: F401 - the core's
from pymetrix.extension import run_scenarios as _run_all
from ._beta import maturity

__all__ = ["ScenarioSet", "SweepResult", "compare_solutions", "scenarios", "sweep"]

_WHAT = ("irf", "moments", "fevd", "steady_state", "solution", "occbin")


# --- parameter sweeps -----------------------------------------------------------------------------------

def _with_values(obj: Any, values: Mapping[str, float]) -> Any:
    """A template, Dynare model or model with some parameters (and shock sizes, sd_<shock>) set to ``values``."""
    from pymetrix import Model

    model = obj if isinstance(obj, Model) else getattr(obj, "model", None)
    if not isinstance(model, Model):
        raise TypeError(f"sweep a template, a Dynare or IRIS model, or a Model, not {type(obj).__name__}")
    structural = {k: v for k, v in values.items() if not k.startswith("sd_")}
    sizes = {k[3:]: v for k, v in values.items() if k.startswith("sd_")}
    known = set(model.parameters.names)
    unknown = [k for k in structural if k not in known]
    shock_sd = dict(getattr(obj, "shock_sd", {}) or {})
    unknown += [f"sd_{s}" for s in sizes if s not in shock_sd]
    if unknown:
        raise NotFoundError(f"{', '.join(unknown)} are not parameters or shock sizes of this model; it has "
                       f"{', '.join(sorted(known))}" + (f" and {', '.join('sd_' + s for s in shock_sd)}" if shock_sd else ""))
    new_model = Model(model.equations, params=model.parameters.with_values(structural), roles=model.roles) if structural else model
    if isinstance(obj, Model):
        return new_model
    changes: dict[str, Any] = {"model": new_model}
    if sizes:
        changes["shock_sd"] = {**shock_sd, **sizes}
    return replace(obj, **changes)


def _compute(obj: Any, what: Any, options: Mapping[str, Any]) -> Any:
    if callable(what):
        return what(obj)
    shock_sd = getattr(obj, "shock_sd", None) or None
    if what == "steady_state":
        return obj.steady_state()
    if what == "occbin":
        from .occbin import occbin

        if not options.get("shocks"):
            raise SpecificationError("a sweep of OccBin paths needs the shocks, e.g. shocks={'ey': {1: -3}}")
        return occbin(obj, options["shocks"], periods=int(options.get("periods", 40)), anticipated=bool(options.get("anticipated", False)))
    solution = obj.solve()
    if what == "solution":
        return solution
    if what == "irf":
        return solution.irf(int(options.get("periods", 20)), shock_sd=shock_sd)
    if what == "moments":
        return solution.moments(shock_sd, int(options.get("lags", 4)))
    if what == "fevd":
        return solution.fevd(int(options.get("periods", 20)), shock_sd)
    raise SpecificationError(f"what= is one of {', '.join(_WHAT)} or a function, not {what!r}")


def _sweep_job(obj: Any, values: dict[str, float], what: Any, options: dict[str, Any]) -> Any:
    return _compute(_with_values(obj, values), what, options)


@dataclass(frozen=True, eq=False)
class SweepResult:
    """The runs of a parameter sweep: see the module docstring."""

    names: tuple[str, ...]  # the parameters swept
    points: tuple[tuple[float, ...], ...]  # their values in each run
    results: tuple[Any, ...]  # each run's result (None where it failed)
    errors: tuple[str | None, ...]
    what: str = "irf"
    grid: str = "product"
    options: Mapping[str, Any] = field(default_factory=dict)
    provenance: Any = field(default=None, repr=False)  # the model, the values swept and what each run computed (pymetrix.metadata.Provenance)

    def __len__(self) -> int:
        return len(self.points)

    def __getitem__(self, values: Mapping[str, float] | tuple) -> Any:
        point = tuple(values[n] for n in self.names) if isinstance(values, Mapping) else tuple(values)
        for p, r, e in zip(self.points, self.results, self.errors):
            if np.allclose(p, point):
                if e:
                    raise SpecificationError(f"the run at {dict(zip(self.names, p))} failed: {e}")
                return r
        raise NotFoundError(f"no run at {dict(zip(self.names, point))}")

    def label(self, point: tuple[float, ...]) -> str:
        return ", ".join(f"{n}={v:g}" for n, v in zip(self.names, point))

    def _index(self) -> pd.MultiIndex | pd.Index:
        if len(self.names) == 1:
            return pd.Index([p[0] for p in self.points], name=self.names[0])
        return pd.MultiIndex.from_tuples(self.points, names=list(self.names))

    def values(self, extract: Callable[[Any], Any]) -> pd.DataFrame:
        """``extract(result)`` for every run (a number, or a dict of numbers), one row per run; NaN where a run failed."""
        rows = []
        for r, e in zip(self.results, self.errors):
            out = extract(r) if e is None else np.nan
            rows.append(out if isinstance(out, Mapping) else {"value": out})
        return pd.DataFrame(rows, index=self._index())

    def table(self, *args: Any, horizon: int | None = None, statistic: str = "std. dev.") -> Table:
        """One value per run. For impulse responses: ``table(response, shock, horizon=h)`` (every horizon without
        ``horizon``); steady states: ``table(variable)``; moments: ``table(variable, statistic="std. dev.")`` (or
        "autocorr. 1" ...)."""
        if self.what == "occbin":
            return self._occbin_table(*args)
        if self.what == "irf":
            response, shock = args
            frame = self.values(lambda r: dict(enumerate(r[response, shock].to_numpy())))
            frame.columns = [f"h={c}" for c in frame.columns]
            if horizon is not None:
                frame = frame[[f"h={horizon}"]]
            title = f"Response of {response} to {shock}"
        elif self.what == "steady_state":
            (variable,) = args
            frame = self.values(lambda r: {variable: float(r[variable])})
            title = f"Steady state of {variable}"
        elif self.what == "moments":
            (variable,) = args
            frame = self.values(lambda r: {f"{statistic} of {variable}": float(r.summary().to_frame().loc[variable, statistic])})
            title = f"{statistic} of {variable}"
        else:
            raise SpecificationError("table() works for sweeps of irf, steady_state or moments; use values(function) for others")
        return _table(frame, title, self)

    def _occbin_table(self, response: str | None = None) -> Table:
        """Each run's OccBin path: the periods each constraint binds (how many, and when), and the response's lowest
        value with the constraints and without them."""
        from .occbin import _spells

        response = response or self.options.get("response")

        def row(path: Any) -> dict[str, Any]:
            out: dict[str, Any] = {}
            for name in path.constraints:
                periods = [int(p) for p in path.binding.index[path.binding[name]]]
                out[f"{name}: periods"] = len(periods)
                out[f"{name}: binds in"] = _spells(periods) or "never"
            if response:
                with_, without = _occbin_series(path, response)
                out[f"lowest {response}"], out[f"lowest {response} without"] = float(with_.min()), float(without.min())
            return out

        frame = self.values(row)
        return _table(frame, "Occasionally binding constraints, run by run" + (f"; {response}" if response else ""), self)

    def summary(self) -> Table:
        rows = [[self.label(p), "ok" if e is None else e] for p, e in zip(self.points, self.errors)]
        failed = sum(e is not None for e in self.errors)
        return Table(["run", "status"], rows, title=f"Sweep of {', '.join(self.names)} ({self.what})",
                     notes=[f"{len(self)} runs ({self.grid} of the values); {failed} failed" if failed else f"{len(self)} runs ({self.grid} of the values)"])

    def plot(self, response: str | None = None, shock: str | None = None) -> Any:
        """Impulse responses of every run, overlaid (by default the pair the sweep was given, else the first response
        and shock)."""
        from pymetrix.figures import Figure, Line, Panel

        if self.what == "occbin":
            return self._occbin_plot(response)
        if self.what != "irf":
            raise SpecificationError("plot() draws sweeps of impulse responses; for others, plot the values in a table")
        first = next((r for r in self.results if r is not None), None)
        if first is None:
            raise SpecificationError("every run failed")
        response = response or self.options.get("response") or list(first.responses)[0]
        shock = shock or self.options.get("shock") or list(first.shocks)[0]
        lines = tuple(Line(r[response, shock], self.label(p)) for p, r in zip(self.points, self.results) if r is not None)
        return Figure((Panel(lines, title=f"{response}, shock to {shock}", xlabel="periods"),), title="Parameter sweep")

    def _occbin_plot(self, response: str | None = None) -> Any:
        """Each run's OccBin path of ``response`` (by default the sweep's, else the first variable), overlaid: with
        the constraints (solid)."""
        from pymetrix.figures import Figure, Line, Panel

        first = next((r for r in self.results if r is not None), None)
        if first is None:
            raise SpecificationError("every run failed")
        response = response or self.options.get("response") or list(first.frame.columns)[0]
        lines = tuple(Line(_occbin_series(r, response)[0], self.label(p)) for p, r in zip(self.points, self.results) if r is not None)
        labels = dict(getattr(first, "labels", {}) or {})
        words = (labels.get(response) or {}).get("label") if isinstance(labels.get(response), Mapping) else None
        return Figure((Panel(lines, title=f"{words or response} ({response}), with the constraints", xlabel="periods"),),
                      title="Parameter sweep: OccBin paths")

    def __repr__(self) -> str:
        return f"<SweepResult: {len(self)} runs of {self.what} over {', '.join(self.names)}>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


def _occbin_series(path: Any, name: str) -> tuple[pd.Series, pd.Series]:
    """A variable of an OccBin path, or one of a template's observed series (``rate``), with and without the constraints."""
    for with_, without in ((path.frame, path.linear), (path.measured, path.measured_linear)):
        if with_ is not None and name in with_.columns:
            return with_[name], without[name]
    known = list(path.frame.columns) + (list(path.measured.columns) if path.measured is not None else [])
    raise NotFoundError(f"no variable {name!r} in the OccBin paths; they have {', '.join(known)}")


def _table(frame: pd.DataFrame, title: str, sweep: SweepResult) -> Table:
    index = [sweep.label(p) for p in sweep.points]
    return Table([str(c) for c in frame.columns], frame.to_numpy().tolist(), index=index, title=title,
                 notes=[f"{sum(e is not None for e in sweep.errors)} runs failed (blank)"] if any(sweep.errors) else [])


def _points(values: Mapping[str, Sequence[float]], grid: str) -> list[tuple[float, ...]]:
    lists = [list(np.atleast_1d(np.asarray(v, dtype=float))) for v in values.values()]
    if grid == "product":
        return [tuple(float(x) for x in p) for p in itertools.product(*lists)]
    if grid == "zip":
        if len({len(v) for v in lists}) != 1:
            raise SpecificationError("grid='zip' pairs the values in order: give each parameter the same number of values")
        return [tuple(float(x) for x in p) for p in zip(*lists)]
    raise SpecificationError("grid is 'product' (every combination) or 'zip' (the values in order, pairwise)")


@maturity("experimental")
@api("pymetrix:sweep")
def sweep(obj: Any, values: Mapping[str, Sequence[float]], what: Any = "irf", grid: str = "product",
          workers: int | None = None, response: str | None = None, shock: str | None = None, **options: Any) -> SweepResult:
    """Run ``obj`` (a template, a Dynare or IRIS model, a Model) once for each set of parameter values: see the
    module docstring. ``response`` and ``shock``: the impulse response ``plot()`` draws by default."""
    if not values:
        raise SpecificationError("give the parameters to sweep and their values, e.g. {'phi_pi': [1.2, 1.5, 2.0]}")
    from pymetrix import Model

    if isinstance(obj, Model) and not callable(what) and what != "steady_state":
        raise SpecificationError(f"a Model on its own has no shocks to solve with for {what!r}: sweep its template (or Dynare or "
                         "IRIS model), or give what= a function of the model")
    names = tuple(values)
    points = _points(values, grid)
    _with_values(obj, dict(zip(names, points[0])))  # unknown names fail now, not once per run
    runs = _run_all(_sweep_job, [(obj, dict(zip(names, p)), what, dict(options)) for p in points], workers)
    label = what if isinstance(what, str) else getattr(what, "__name__", "function")
    if what == "occbin" and response:
        first = next((r for r, e in runs if e is None), None)
        if first is not None:
            _occbin_series(first, response)  # a variable or observed series of the paths, or the error says what they have
        options["response"] = response
    elif response or shock:
        if what != "irf":
            raise SpecificationError("response= and shock= choose the impulse response to draw: for what='irf'")
        first = next((r for r, e in runs if e is None), None)
        if first is not None:
            if response and response not in first.responses:
                raise NotFoundError(f"no response {response!r}; the responses are {', '.join(first.responses)}")
            if shock and shock not in first.shocks:
                raise NotFoundError(f"no shock {shock!r}; the shocks are {', '.join(first.shocks)}")
        options.update({k: v for k, v in (("response", response), ("shock", shock)) if v})
    from pymetrix.extension import input_provenance, model_record

    prov = input_provenance({"model": model_record(getattr(obj, "model", obj)), "values": {k: [float(v) for v in vals] for k, vals in values.items()},
                             "what": label, "grid": grid, "options": {k: str(v) for k, v in options.items()} or None},
                            {"type": "parameter sweep", "what": label, "grid": grid, "runs": len(points),
                             "failed": sum(e is not None for _, e in runs)}, wraps="pymetrix.sweep")
    return SweepResult(names, tuple(points), tuple(r for r, _ in runs), tuple(e for _, e in runs), label, grid, dict(options), prov)
