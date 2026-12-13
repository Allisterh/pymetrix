"""The views of the DSGE layer's results: the tabs of their windows (rational-expectations solutions and steady states,
templates and measurement maps, calibrations, estimates, posteriors and identification, DSGE-VARs, OccBin paths and
filters, higher-order solutions, particle filters, optimal policy, stability mapping, sweeps, imported Dynare models,
translations and optimal control).

``register_model_views`` registers them with ``register_view``, as a plugin's ``pymetrix.views`` entry point does;
``pymetrix.views`` calls it when it is first imported. They were in ``views._register_late`` until 0.1.0a25 and are
kept apart so they can move with the layer to pymetrix-macro (docs/design/plugin-split.md, stage 1, item 5).
"""

from __future__ import annotations

__all__ = ["register_model_views"]


def register_model_views() -> None:
    """Register the views of the DSGE layer's results (each result type's tabs, in the order its window shows them)."""
    import pandas as pd

    from pymetrix.output import Table
    from .sweeps import SweepResult
    from pymetrix.extension import (DYNARE_COMMANDS_NOTE, DYNARE_COMMANDS_TITLE, DYNARE_SCHEDULE_NOTE,
                                    ViewSection as Section, figure_views as _figure, frame_table as _frame_table,
                                    provenance_view as _provenance, register_view)
    from .bayes import Identification, Posterior
    from .calibrate import Calibration
    from .control import OptimalControl
    from .dsge_var import FittedDSGEVAR
    from .dynare import DynareModel
    from .estimation import FittedModel
    from .linear import LinearSolution, SteadyState
    from .measurement import MeasurementMap
    from .moments import Moments
    from .occbin import OccBinPath
    from .occbin_filter import OccBinFilter
    from .particle import ParticleFilter
    from .perturbation import SecondOrderSolution
    from .policy import OptimalPolicy, OSRResult
    from .sensitivity import StabilityMapping
    from .templates import Template
    from .third_order import ThirdOrderSolution
    from .writers import Translation

    @register_view(DynareModel)
    def _(obj: DynareModel) -> list[Section]:
        equations = Table(["equation"], [[e] for e in obj.equations], title=f"Model: {len(obj.endogenous)} equations")
        params = Table(["value"], [[v] for v in obj.params.values()], index=list(obj.params), title="Parameters")
        out: list[Section] = [("Equations", equations), ("Parameters", params)]
        if obj.shock_sd:
            out.append(("Shocks", Table(["standard deviation"], [[v] for v in obj.shock_sd.values()], index=list(obj.shock_sd), title="Shocks")))
        schedule = getattr(obj, "shock_schedule", None) or {}
        if schedule:  # deterministic shocks (periods and values): a Scenario with obj.scenario(), solved by obj.perfect_foresight()
            rows = [[shock, t, v] for shock, by_period in schedule.items() for t, v in sorted(by_period.items())]
            out.append(("Shock schedule", Table(["shock", "period", "value"], rows, title="Deterministic shocks (periods and values)",
                                                notes=(DYNARE_SCHEDULE_NOTE,))))
        notes = tuple(getattr(obj, "import_notes", ()) or ())
        if obj.commands or notes:
            out.append(("Commands", Table(["command (read, not run)"], [[c] for c in obj.commands], title=DYNARE_COMMANDS_TITLE,
                                          notes=(DYNARE_COMMANDS_NOTE, *(f"Not imported: {n}" for n in notes)))))
        return out


    @register_view(MeasurementMap)
    def _(obj: MeasurementMap) -> list[Section]:
        return [("Measurement", obj.table())]


    @register_view(Calibration)
    def _(obj: Calibration) -> list[Section]:
        return [("Summary", obj.summary()), ("Steady state", obj.steady.table()), ("Parameters", obj.model.parameters.table()), *_provenance(obj)]


    @register_view(Moments)
    def _(obj: Moments) -> list[Section]:
        return [("Moments", obj.summary()), ("Variance decomposition", obj.table()),
                ("Correlations", _frame_table(obj.correlation, "Correlations")), *_provenance(obj)]


    @register_view(SweepResult)
    def _(obj: SweepResult) -> list[Section]:
        out: list[Section] = [("Runs", obj.summary())]
        first = next((r for r in obj.results if r is not None), None)
        if obj.what == "irf" and first is not None:
            out += _figure(obj.plot)
            pairs = [(r, s) for s in list(first.shocks)[:4] for r in list(first.responses)[:4]]
            chosen = (obj.options.get("response"), obj.options.get("shock"))
            if chosen in pairs:  # the pair the graph shows, first
                pairs.remove(chosen)
                pairs.insert(0, chosen)
            for response, shock in pairs:
                out.append((f"{response}, shock to {shock}", obj.table(response, shock)))
        elif obj.what == "occbin" and first is not None:
            out += _figure(obj.plot)
            out.append(("Constraints", obj.table()))
        elif obj.what == "steady_state" and first is not None:
            out.append(("Steady states", _frame_table(obj.values(lambda r: {v: float(x) for v, x in r.values.items()}), "Steady state of each run")))
        elif obj.what == "moments" and first is not None:
            out.append(("Standard deviations", _frame_table(obj.values(lambda r: r.std.to_dict()), "Standard deviation of each variable, by run")))
        return [*out, *_provenance(obj)]


    @register_view(SecondOrderSolution)
    def _(obj: SecondOrderSolution) -> list[Section]:
        steady = pd.Series({v: obj.steady.values[v] for v in obj.endogenous})
        mean = obj.mean()
        table = pd.DataFrame({"steady state": steady, "ergodic mean": mean, "risk correction": mean - steady})
        out: list[Section] = [("Decision rules", obj.rules()),
                              ("Means", _frame_table(table, "The steady state, and the mean once risk is taken into account"))]
        irf = obj.irf(20)
        out += _figure(irf.plot)
        out.append(("First order", obj.first.rules()))
        return [*out, *_provenance(obj)]


    @register_view(ThirdOrderSolution)
    def _(obj: ThirdOrderSolution) -> list[Section]:
        steady = pd.Series({v: obj.steady.values[v] for v in obj.endogenous})
        mean = obj.mean()
        table = pd.DataFrame({"steady state": steady, "ergodic mean": mean, "risk correction": mean - steady})
        out: list[Section] = [("Decision rules", obj.rules()),
                              ("Means", _frame_table(table, "The steady state, and the mean once risk is taken into account")),
                              ("Moments", obj.moments(periods=20_000, burn=500))]
        out += _figure(obj.irf(20).plot)
        out.append(("First order", obj.first.rules()))
        return [*out, *_provenance(obj)]


    @register_view(ParticleFilter)
    def _(obj: ParticleFilter) -> list[Section]:
        diagnostics = pd.DataFrame({"effective sample size": obj.ess, "resampled": obj.resampled.astype(int),
                                    "log likelihood": obj.loglike_path})
        return [("Summary", obj.summary()),
                ("Filtered", _frame_table(obj.filtered.frame, "Filtered means (data up to each period), levels and fitted observables")),
                ("Quantiles", _frame_table(obj.quantiles.set_axis([f"{v} q{q:g}" for q, v in obj.quantiles.columns], axis=1),
                                           "Weighted quantiles of the filtered particles")),
                ("Diagnostics", _frame_table(diagnostics, "Effective sample size, resampling and each period's log likelihood"))]


    @register_view(OptimalPolicy)
    def _(obj: OptimalPolicy) -> list[Section]:
        m = obj.moments()
        return [("Summary", obj.summary()), *_figure(lambda: obj.irf(20).plot()),
                ("Moments", m.summary()), ("Decision rules", obj.solution.rules()), *_provenance(obj)]


    @register_view(OSRResult)
    def _(obj: OSRResult) -> list[Section]:
        return [("Optimal rule", obj.summary()), ("Decision rules", obj.template.solve().rules()), *_provenance(obj)]


    @register_view(OccBinPath)
    def _(obj: OccBinPath) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot),
                ("Paths", _frame_table(obj.frame, "Levels with the constraints")),
                ("Without constraints", _frame_table(obj.linear, "Levels of the linear solution (the reference regime throughout)")),
                ("Binding", _frame_table(obj.binding.astype(int), "1 where the constraint binds")),
                ("Shocks", _frame_table(obj.shocks, "Shocks, period by period")), *_provenance(obj)]


    @register_view(OccBinFilter)
    def _(obj: OccBinFilter) -> list[Section]:
        shocks = [c for c in obj.smoothed.frame.columns if c not in obj.filtered.columns and not c.endswith("_fitted")]
        import pandas as pd

        parts = [obj.binding.astype(int)]
        if obj.smoother == "iterated":
            parts.append(obj.regimes.astype(int).rename(columns=lambda c: f"{c} (smoothed)"))
        parts.append(obj.ex_post.astype(int).rename(columns=lambda c: f"{c} (ex post)"))
        both = pd.concat(parts, axis=1)
        return [("Summary", obj.summary()), *_figure(obj.plot),
                ("Smoothed", _frame_table(obj.smoothed.frame.drop(columns=shocks), "Smoothed estimates (levels) and fitted observables")),
                ("Filtered", _frame_table(obj.filtered, "Filtered estimates (levels), from data up to each period")),
                ("Binding", _frame_table(both, "1 where the constraint binds: the filter's regimes, the smoother's when iterated, and on the smoothed path (ex post)")),
                ("Shocks", _frame_table(obj.smoothed.frame[shocks], "Smoothed shocks")), *_provenance(obj)]


    @register_view(Posterior)
    def _(obj: Posterior) -> list[Section]:
        def responses() -> object:  # with posterior bands: the model solved at 200 draws, once (kept with the posterior)
            if "irf" not in obj._cache:
                try:
                    obj._cache["irf"] = obj.irf(20)
                except Exception as exc:  # noqa: BLE001 - a posterior whose model gives no responses: no tab
                    raise ValueError(str(exc)) from None
            return obj._cache["irf"].plot()

        irf = _figure(responses)
        return [("Summary", obj.summary()), *_figure(obj.plot), *[("Chains", s) for _, s in _figure(obj.trace)],
                *[("Impulse responses", f) for _, f in irf], ("Monte Carlo errors", obj.mcse()),
                ("Draws", _frame_table(obj.to_frame().set_index(["chain", "draw"]), "Kept draws, with the log posterior"))]


    @register_view(Identification)
    def _(obj: Identification) -> list[Section]:
        return [("Identification", obj.summary()), *_provenance(obj)]


    @register_view(StabilityMapping)
    def _(obj: StabilityMapping) -> list[Section]:  # Model → Analysis → Stability mapping…
        by_class = [(f"Against {name}", _frame_table(frame, f"Smirnov tests: determinate against {name} draws"))
                    for name, frame in obj.smirnov_by_class().items()]
        return [("Summary", obj.summary()), ("Smirnov tests", obj.table()), *_figure(obj.plot), *by_class,
                ("Draws", _frame_table(obj.draws, "Each draw's parameter values and class")), *_provenance(obj)]


    @register_view(FittedModel)
    def _(obj: FittedModel) -> list[Section]:
        smoothed = obj.smoothed.frame
        moments = []
        try:  # a model with a unit root has no unconditional moments
            m = obj.moments()
            moments = [("Moments", m.summary()), ("Variance decomposition", m.table())]
        except Exception:  # noqa: BLE001 - a view must open whatever the model
            pass
        return [("Summary", obj.summary()), ("Parameters", obj.parameters.table()), *moments,
                ("Shock sizes", Table(["standard deviation"], [[v] for v in obj.shock_sd.values()], index=list(obj.shock_sd), title="Shocks")),
                ("Smoothed variables", _frame_table(smoothed, "The model's variables estimated from the data (Kalman smoother)")),
                ("Measurement", obj.measurement.table()), ("Decision rules", obj.solution.rules()), *_provenance(obj)]


    @register_view(FittedDSGEVAR)
    def _(obj: FittedDSGEVAR) -> list[Section]:
        out: list[Section] = [("Summary", obj.summary())]
        if obj.grid is not None:
            out += [("Marginal density by lambda", obj.lambdas()), *[("Graph: lambda", s) for _, s in _figure(obj.lambda_plot)]]
        try:  # the model's rotation needs as many shocks as observables
            irf = obj.irf(20, draws=200 if obj.posterior is not None else 0, seed=0)
            out += [*_figure(irf.plot), ("Responses", irf.table()), ("Model's own responses", obj.dsge_irf(20).table()),
                    ("Variance decomposition", obj.fevd(20).table())]
        except Exception:  # noqa: BLE001 - a view must open whatever the model
            pass
        prior, _ = obj.var_prior()
        mean, sigma = obj.var_posterior()
        out += [("VAR prior (the model's VAR)", _frame_table(prior, "Phi*: the model's VAR approximation, the prior's mean")),
                ("VAR posterior", _frame_table(mean, "Posterior mean of the VAR's coefficients given the mode")),
                ("Residual covariance", _frame_table(sigma, "Sigma~: the posterior scale of the residual covariance given the mode"))]
        if obj.posterior is not None:
            out += [*[("Chains", s) for _, s in _figure(obj.posterior.trace)], ("Monte Carlo errors", obj.posterior.mcse()),
                    ("Draws", _frame_table(obj.posterior.to_frame().set_index(["chain", "draw"]), "Kept draws, with the log posterior"))]
        return [*out, *_provenance(obj)]


    @register_view(Template)
    def _(obj: Template) -> list[Section]:
        system = obj.model.compile()
        sources = dict(getattr(obj, "sources", None) or {})  # where each value comes from (Template.with_sources)
        params = system.parameters.table()
        if sources:  # a Source column beside each value
            params = Table([*params.columns, "source"], [[*row, sources.get(name, "")] for name, row in zip(params.index, params.rows)],
                           index=params.index, title="Parameters, with where each value comes from")
        out: list[Section] = [("Equations", system.equations_table()), ("Parameters", params)]
        if obj.measurement is not None:
            out.append(("Measurement", obj.measurement.table()))
            constants = [k for k in obj.measurement.params if k in sources]
            if constants:  # the measurement equations' constants with where each comes from
                out.append(("Measurement constants", Table(["value", "source"], [[obj.measurement.params[k], sources[k]] for k in constants],
                                                           index=constants, title="Measurement constants, with where each value comes from")))
        shocks = list(obj.shock_sd)
        if sources:
            out.append(("Shocks", Table(["standard deviation", "source"], [[obj.shock_sd[s], sources.get(f"sd_{s}", "")] for s in shocks],
                                        index=shocks, title="Shocks, with where each size comes from")))
        else:
            out.append(("Shocks", Table(["standard deviation"], [[v] for v in obj.shock_sd.values()], index=shocks, title="Shocks")))
        return out


    @register_view(LinearSolution)
    def _(obj: LinearSolution) -> list[Section]:
        return [("Decision rules", obj.rules()), *_figure(obj.plot), ("Steady state", obj.model.steady.table()), ("Roots", obj.roots()), *_provenance(obj)]


    @register_view(SteadyState)
    def _(obj: SteadyState) -> list[Section]:
        return [("Steady state", obj.table()), *_provenance(obj)]


    @register_view(Translation)
    def _(obj: Translation) -> list[Section]:
        lines = obj.text.splitlines()
        return [("Notes", obj.summary()),
                ("Text", Table(["line", "text"], [[i + 1, line] for i, line in enumerate(lines)],
                               title=f"The model in {obj.syntax}'s syntax: {len(lines)} lines"))]


    @register_view(OptimalControl)
    def _(obj: OptimalControl) -> list[Section]:
        names = [v for v in obj.weights if v in obj.solution.frame.columns]
        solved, baseline = obj.solution.solved().frame, obj.baseline.solved().frame  # the solved periods: the loss's span
        paths = pd.concat({"optimal": solved[names], "baseline": baseline[names]}, axis=1)
        return [("Summary", obj.summary()), ("Moves", _frame_table(obj.moves, "The instruments' optimal moves, added to their paths")),
                ("Paths", _frame_table(paths, "The loss's variables with the optimal moves and without them")),
                ("Gradient", _frame_table(obj.gradient, "The loss's derivatives in the moves, at the optimum")), *_provenance(obj)]
