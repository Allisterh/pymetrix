"""Next steps: from a result's window to the next stage of the work, with the result filled in.

The stages connect through their objects more than through menus: a dataset is explored and estimated on, a fitted
equation is tested, plotted, forecast with and backtested, a VAR gives impulse responses, a model is estimated and
analysed. Each result window's **Next** menu offers those steps; choosing one opens its dialog with the result filled
in, in the workspace of that stage (unless All is in use). ``NEXT_STEPS`` is the table, by type. A dialog that fills in
more than the one field from the result says how (its command's ``next_from(session, name)``: Compare with a saved
round… fills in the round's store and the round saved before it), and is offered only where it can (None: a round not
saved yet); ``next_values`` gives those values.

Below a separator, the same menu offers the task pages ("How do I…", ``pymetrix.howto``) that carry on from that
type of result: ``NEXT_PAGES``, by type, opens each in the help.
"""

from __future__ import annotations

import dataclasses
from typing import Any

__all__ = ["NEXT_PAGES", "NEXT_STEPS", "next_values", "pages_for", "prefilled", "steps_for"]

# result type -> (label, command class, the field that takes the result, workspace)
NEXT_STEPS: dict[str, tuple[tuple[str, str, str, str], ...]] = {
    "Dataset": (("Plot series…", "PlotSeries", "data", "explore"), ("Check data…", "CheckData", "data", "explore"),
                ("Select series…", "SelectSeries", "data", "explore"), ("Seasonal adjustment…", "SeasonalAdjust", "data", "explore"),
                ("Test each series…", "TestEach", "data", "explore"), ("Estimate an equation…", "FitEquation", "data", "estimate")),
    "FittedEquation": (("Test…", "RunTest", "source", "estimate"), ("Coefficient plot…", "CoefficientPlot", "results", "estimate"),
                       ("Forecast…", "Forecast", "fit", "forecast"), ("Backtest…", "RunBacktest", "fit", "forecast"),
                       ("Solve as a model…", "SolveModel", "equations", "model"), ("As a matrix…", "MatrixFrom", "result", "estimate"),
                       ("Margins…", "Margins", "fit", "estimate"), ("Omitted variables…", "OmittedVariablesTest", "fit", "estimate"),
                       ("General to specific…", "GeneralToSpecific", "fit", "estimate"),
                       ("Indicator saturation…", "SaturateIndicators", "fit", "estimate"),
                       ("Specification sensitivity…", "SpecificationSensitivity", "fit", "estimate"),
                       ("Bootstrap intervals…", "BootstrapIntervals", "fit", "estimate"),
                       ("Shapley R-squared…", "ShapleyDecomposition", "fit", "estimate"),
                       ("Selection stability…", "LassoStability", "fit", "estimate")),
    "FittedVAR": (("Impulse responses…", "ImpulseResponse", "var", "estimate"),
                  ("Variance decomposition…", "VarianceDecomposition", "var", "estimate"),
                  ("Historical decomposition…", "HistoricalDecomposition", "var", "estimate"), ("Test…", "RunTest", "source", "estimate"),
                  ("Forecast…", "Forecast", "fit", "forecast"), ("Conditional forecast…", "ConditionalForecast", "fit", "forecast"),
                  ("Backtest…", "RunBacktest", "fit", "forecast"), ("As a matrix…", "MatrixFrom", "result", "estimate"),
                  ("Specification sensitivity…", "SpecificationSensitivity", "fit", "estimate")),
    "FittedVECM": (("Impulse responses…", "ImpulseResponse", "var", "estimate"),
                   ("Variance decomposition…", "VarianceDecomposition", "var", "estimate"),
                   ("Historical decomposition…", "HistoricalDecomposition", "var", "estimate"), ("Test…", "RunTest", "source", "estimate"),
                   ("VECM restrictions and stability…", "VECMRestrictionTest", "vecm", "estimate"),
                   ("Forecast…", "Forecast", "fit", "forecast"), ("As a matrix…", "MatrixFrom", "result", "estimate"),
                   ("Specification sensitivity…", "SpecificationSensitivity", "fit", "estimate")),
    "FittedPanelVAR": (("Impulse responses…", "ImpulseResponse", "var", "estimate"),
                       ("Historical decomposition…", "HistoricalDecomposition", "var", "estimate")),
    "FittedLocalProjection": (("Specification sensitivity…", "SpecificationSensitivity", "fit", "estimate"),),
    # more VAR types: their own (recursive) responses and decompositions; a threshold VAR's linearity test
    "FittedBVARSV": (("Impulse responses…", "ImpulseResponse", "var", "estimate"),
                     ("Variance decomposition…", "VarianceDecomposition", "var", "estimate"),
                     ("Historical decomposition…", "HistoricalDecomposition", "var", "estimate")),
    "FittedMSVAR": (("Impulse responses…", "ImpulseResponse", "var", "estimate"),
                    ("Nonlinear impulse responses…", "GeneralisedImpulseResponses", "fit", "estimate"),
                    ("Variance decomposition…", "VarianceDecomposition", "var", "estimate"),
                    ("Historical decomposition…", "HistoricalDecomposition", "var", "estimate")),
    "FittedThresholdAR": (("Nonlinear impulse responses…", "GeneralisedImpulseResponses", "fit", "estimate"),),
    "FittedQuantileVAR": (("Impulse responses…", "ImpulseResponse", "var", "estimate"),
                          ("Variance decomposition…", "VarianceDecomposition", "var", "estimate")),
    "FittedThresholdVAR": (("Threshold VAR linearity (Tsay)…", "ThresholdLinearityTest", "tvar", "estimate"),
                           ("Nonlinear impulse responses…", "GeneralisedImpulseResponses", "fit", "estimate")),
    "Equation": (("Check…", "CheckModel", "equations", "model"), ("Solve…", "SolveModel", "equations", "model"),
                 ("Rational expectations…", "SolveRationalExpectations", "equations", "model")),
    "Template": (("Estimate model…", "EstimateModel", "source", "model"), ("State-space form…", "StateSpaceForm", "source", "model"),
                 ("Parameter sweep…", "ParameterSweep", "source", "model"), ("Export model…", "ExportModel", "source", "model")),
    "DynareModel": (("Estimate model…", "EstimateModel", "source", "model"), ("Parameter sweep…", "ParameterSweep", "source", "model"),
                    ("Export model…", "ExportModel", "source", "model")),
    "EViewsXmlModel": (("Add factors…", "AddFactors", "equations", "model"), ("Solve…", "SolveModel", "equations", "model"),
                       ("Optimal control…", "OptimalControlCommand", "equations", "model")),
    "FittedModel": (("Forecast…", "ForecastModel", "source", "model"), ("Data contributions…", "DataContributions", "source", "model"),
                    ("Shock decomposition…", "ShockDecomposition", "source", "model"),
                    ("Identification…", "CheckIdentification", "source", "model"), ("Metropolis-Hastings…", "RunMCMC", "source", "model")),
    "Posterior": (("Forecast with parameter uncertainty…", "ForecastModel", "source", "model"),),
    "StateSpaceSystem": (("Kalman filter…", "KalmanFilter", "system", "model"),),
    "Solution": (("Make a forecast round…", "MakeRound", "forecast", "forecast"),
                 ("Compare scenarios…", "CompareScenarios", "solutions", "model")),
    "ForecastRound": (("Adjust round…", "AdjustRound", "round", "forecast"), ("Fan chart…", "MakeFanChart", "forecast", "forecast"),
                      ("Save round…", "SaveRound", "round", "forecast"),
                      ("Compare with a saved round…", "CompareRounds", "new", "forecast"),
                      ("Revisions from another round…", "RoundRevisions", "new", "forecast"),
                      ("Score against the outturns…", "ScoreRound", "round", "forecast")),
    # nowcasting and factors
    "FittedBridge": (("Combine nowcasts…", "CombineNowcasts", "models", "estimate"),
                     ("Nowcast with bands…", "NowcastBands", "model", "estimate")),
    "FittedDynamicFactor": (("Combine nowcasts…", "CombineNowcasts", "models", "estimate"),
                            ("Nowcast with bands…", "NowcastBands", "model", "estimate")),
    "AtRisk": (("At-risk backtest…", "BacktestAtRisk", "model", "forecast"),
               ("At-risk benchmark…", "BenchmarkAtRisk", "model", "forecast"),
               ("At-risk scenarios…", "AtRiskScenarios", "model", "forecast")),
    "FittedQuantileBridge": (("Quantile nowcast and growth at risk…", "NowcastQuantiles", "model", "estimate"),
                             ("Nowcast backtest by release day…", "BacktestNowcasts", "model", "estimate")),
    "FittedTargetedPredictors": (("Nowcast backtest by release day…", "BacktestNowcasts", "model", "estimate"),),
    "FittedComponentBridge": (("Component nowcast…", "NowcastComponents", "model", "estimate"),
                              ("Nowcast backtest by release day…", "BacktestNowcasts", "model", "estimate"),
                              ("Track a nowcast…", "TrackNowcast", "model", "estimate")),
    "NowcastBacktest": (("Nowcast with bands from these errors…", "NowcastBands", "backtest", "estimate"),),
    "VintageTable": (("Revision analysis…", "AnalyseRevisions", "vintages", "estimate"),),
    "VintageArchive": (("Nowcast backtest by release day…", "BacktestNowcasts", "vintages", "estimate"),
                       ("Revision analysis…", "AnalyseRevisions", "vintages", "estimate")),
    "FittedPCA": (("Add components to a dataset…", "AddToDataset", "source", "explore"),),
    "KMeansClusters": (("Surveillance heatmap with these clusters…", "MakeSurveillanceHeatmap", "clusters", "explore"),),
    "FittedFactorModel": (("Add factor scores to a dataset…", "AddToDataset", "source", "explore"),),
    "Partitions": (("Add an index to a dataset…", "AddToDataset", "source", "explore"),),
}


# steps added with the dialogs of 1 November 2026 (forecast evaluation; forecasts from smooth-transition models)
NEXT_STEPS["Backtest"] = (("Plot forecasts and outturns…", "PlotBacktests", "backtests", "forecast"),
                          ("Superior predictive ability…", "SuperiorPredictiveAbility", "benchmark", "forecast"),
                          ("Compare backtests…", "CompareBacktests", "first", "forecast"))
NEXT_STEPS["FittedSmoothTransitionAR"] = (("Forecast…", "Forecast", "fit", "forecast"),
                                          ("Nonlinear impulse responses…", "GeneralisedImpulseResponses", "fit", "estimate"))
# a forecast (pymetrix.forecasting.Forecast, or data with forecast intervals): the round and fan chart it is made
# for first, then what any data offers
NEXT_STEPS["Forecast"] = (("Make forecast round…", "MakeRound", "forecast", "forecast"),
                          ("Fan chart…", "MakeFanChart", "forecast", "forecast"), *NEXT_STEPS["Dataset"])
# a solved linear (rational-expectations) model: its impulse responses (Model > Analysis > Impulse responses)
NEXT_STEPS["LinearSolution"] = (("Impulse responses…", "ModelImpulseResponses", "solution", "model"),)

# result type -> the task pages that carry on from it (their file names in pymetrix/howto), most likely first
NEXT_PAGES: dict[str, tuple[str, ...]] = {
    "Dataset": ("estimate-and-test-an-equation", "estimate-a-var", "seasonally-adjust-a-series",
                "cointegration-in-a-short-sample", "reconcile-components-to-a-total"),
    "FittedEquation": ("estimate-and-test-an-equation", "check-a-forecasts-record", "make-a-report"),
    "FittedVAR": ("estimate-a-var", "check-whether-a-result-survives", "run-a-forecast-round", "check-a-forecasts-record"),
    "SpecificationResults": ("check-whether-a-result-survives",),
    "TestResult": ("cointegration-in-a-short-sample",),
    "Equation": ("bring-in-an-eviews-model", "solve-a-large-backward-looking-model"),
    "EViewsXmlModel": ("solve-a-large-backward-looking-model",),
    "Template": ("bring-in-an-iris-or-dynare-model",),
    "DynareModel": ("bring-in-an-iris-or-dynare-model",),
    "Solution": ("run-a-forecast-round", "solve-a-large-backward-looking-model"),
    "ForecastRound": ("run-a-forecast-round",),
    "Forecast": ("run-a-forecast-round",),
    "Backtest": ("check-a-forecasts-record",),
    "SurveillanceHeatmap": ("make-a-surveillance-heatmap",),
    "KMeansClusters": ("make-a-surveillance-heatmap",),
    "KMeansChoice": ("make-a-surveillance-heatmap",),
    "EarlyWarning": ("evaluate-early-warning-signals",),
    "FittedDynamicFactor": ("nowcast-gdp",),
    "IndicatorSaturation": ("estimate-the-effect-of-a-policy-change",),
    "FittedTransferFunction": ("estimate-the-effect-of-a-policy-change",),
    "DiD": ("estimate-a-policy-effect-with-treated-and-comparison-groups",),
    "EventStudy": ("estimate-a-policy-effect-with-treated-and-comparison-groups",),
    "StaggeredDiD": ("estimate-a-policy-effect-with-treated-and-comparison-groups",),
}


def _kinds(obj: Any) -> list[str]:
    """The names ``obj``'s Next menu is looked up by, most specific first: its type and base types, with "Forecast"
    first for data that hold a forecast's intervals (a forecast saved or made without its lineage)."""
    names = [c.__name__ for c in type(obj).__mro__]
    frame = getattr(obj, "frame", None)
    if "Forecast" not in names and "Dataset" in names and frame is not None:
        columns = [str(c) for c in frame.columns]
        if any(c.endswith("_lower") for c in columns) and any(c.endswith("_upper") for c in columns):
            names.insert(0, "Forecast")
    return names


def pages_for(obj: Any) -> list[tuple[str, str]]:
    """The task pages for ``obj``'s Next menu: (title, help link), by its type (or a base type's)."""
    from ..help import link
    from ..howto import PREFIX, pages

    known = {p.id: p.title for p in pages()}
    for kind in _kinds(obj):
        if kind in NEXT_PAGES:
            return [(known[PREFIX + n], link("topic", PREFIX + n)) for n in NEXT_PAGES[kind] if PREFIX + n in known]
    return []


def steps_for(obj: Any) -> list[tuple[str, type, str, str]]:
    """The next steps for ``obj``: (label, command class, field, workspace), by its type (or a base type's)."""
    from ..commands import COMMANDS

    by_class = {i.cls.__name__: i.cls for i in COMMANDS.values()}
    own = getattr(type(obj), "next_steps", None)  # a plugin's result says its own
    if own:
        return [(label, by_class[cls], fld, ws) for label, cls, fld, ws in own if cls in by_class]
    for kind in _kinds(obj):
        if kind in NEXT_STEPS:
            return [(label, by_class[cls], field, ws) for label, cls, field, ws in NEXT_STEPS[kind] if cls in by_class]
    return []


def source_steps(session: Any, name: str) -> list[tuple[str, str, Any]]:
    """Steps that go back to what a result was made from, as (label, what, value): for a data check, "Open source
    dataset" (``"open"``, the dataset's name) and "Run checks again" (``"rerun"``, the step's command, to run as it was,
    on the dataset as it is now). Empty for other results, or when the step that made it is not in the history."""
    obj = session.objects.get(name)
    if type(obj).__name__ != "Validation":
        return []
    record = next((r for r in reversed(session.history) if r.ok and name in r.outputs), None)
    data = getattr(getattr(record, "command", None), "data", None)
    if record is None or not isinstance(data, str) or not data:
        return []
    steps: list[tuple[str, str, Any]] = []
    if data in session.objects:
        steps.append(("Open source dataset", "open", data))
        steps.append(("Run checks again", "rerun", record.command))
    return steps


def next_values(session: Any, cls: type, field: str, name: str) -> dict[str, Any] | None:
    """The values the Next menu fills ``cls``'s dialog in with for the result ``name``: the result in ``field``, or what
    the command's ``next_from`` says (None: the step does not apply to this result, and the menu leaves it out)."""
    own = getattr(cls, "next_from", None)
    if callable(own):
        try:
            return own(session, name)
        except Exception:  # noqa: BLE001 - a step that cannot say: left out
            return None
    return {field: name}


def prefilled(cls: type, **values: Any) -> Any:
    """The dialog's command with ``values`` filled in and its other required fields empty, to finish in the dialog;
    None if it cannot be made that way."""
    filled: dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        if not f.init:
            continue
        if f.name in values:
            filled[f.name] = values[f.name]
        elif f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
            filled[f.name] = ""  # a required field: left for the dialog
    try:
        command = cls(**filled)
    except Exception:  # noqa: BLE001 - a command that will not take empty fields: the dialog opens unfilled
        return None
    object.__setattr__(command, "_prefilled", frozenset(values))  # the dialog may suggest the rest (Command.preferred)
    return command
