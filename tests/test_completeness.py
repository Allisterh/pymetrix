"""Completeness: every public result type, function, dialog and dialog field has what the others have.

- every result type (types with views, and ``Fitted*`` classes) has ``provenance``, ``summary()``, at least one view,
  an example in the window gallery (tests/_gallery.py or the demo projects, which tests/test_result_windows.py opens)
  and an icon of its kind (``pymetrix.ui.icons``);
- every dialog names help topics (``topics=``) that exist, and its help page's example compiles (tests/test_help_examples.py
  runs every one);
- every public function has help: a dialog that records a call to it (docs/reference/commands.csv) and names topics,
  or a help topic or help example that shows it;
- every dialog field has help text (its ``Widget(help=...)`` or the argument's line in the docstring).

What is missing today is in the allow-lists below, each name with a one-line reason. The lists can only shrink: a name
that is no longer missing fails until it is taken off. The counts print with each run (``-s`` not needed)."""

from __future__ import annotations

import csv
import importlib.util
import inspect
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIRST_PARTY = ("pymetrix_finance", "pymetrix_eviews", "pymetrix_seasonal", "pymetrix_labbook", "pymetrix_guide")

# Types with views that are not results: data, output, matrices and model specifications. No check applies to them.
NOT_RESULTS = {
    "Dataset": "data", "Solution": "data (a model's solved paths)", "Sample": "a sample of periods",
    "Selection": "a list of series names", "ReleaseCalendar": "data (release dates)", "VintageTable": "data (vintages)",
    "Table": "output: a table is its own view", "Figure": "output: a figure is its own view",
    "Matrix": "a matrix", "LU": "a matrix decomposition", "QR": "a matrix decomposition", "QZ": "a matrix decomposition",
    "SVD": "a matrix decomposition", "Schur": "a matrix decomposition", "Eig": "a matrix decomposition",
    "Equation": "a specification", "Template": "a model template", "ModelSystem": "a model specification",
    "DynareModel": "a model read from a file", "EViewsXmlModel": "a model read from a file",
    "StateSpace": "a model specification", "StateSpaceSystem": "a model specification",
    "MeasurementMap": "part of a model specification", "ParameterSet": "a model's parameters",
    "Translation": "a model written as another program's file", "SavedResult": "a saved result read back, of its own kind",
}

# Results shown by the demo projects rather than a builder in tests/_gallery.py (test_result_windows.py opens both)
FROM_DEMOS = {"Decomposition", "FittedEquation", "FittedModel", "ForecastRound", "Identification", "OSRResult",
              "OccBinPath", "OptimalPolicy", "Posterior", "SecondOrderSolution", "SweepResult"}
# gallery builders that need a library beyond the core (tests/_gallery.py leaves them out without it): the HA plugin's
# results come only from a solve by sequence-jacobian, which imports numba (_gallery._HA_READY)
_HA_NEEDS = ("sequence_jacobian", "numba")
GALLERY_NEEDS: dict[str, str | tuple[str, ...]] = {
    "FittedLearner": "sklearn", "FittedClassifier": "sklearn", "LearnerTuning": "sklearn", "FittedCausalForest": "sklearn",
    "ShapValues": "shap", "SelectionStability": "sklearn",
    "HASteadyState": _HA_NEEDS, "HALinear": _HA_NEEDS, "HADecomposition": _HA_NEEDS, "HATransition": _HA_NEEDS}

# provenance is being added type by type (docs/notes/api-conventions.md, section 6)
NO_PROVENANCE: dict[str, str] = {
    "Results": "a collection of results by name (Selection.fit, Results.map): each member carries its own provenance "
               "(results[name].provenance); the collection computes nothing of its own",
}
NO_SUMMARY: dict[str, str] = {
    "SecondOrderSolution": "no summary() yet",
    "TestResult": "no summary() yet",
    "ThirdOrderSolution": "no summary() yet",
}
NO_VIEW: dict[str, str] = {
    "FittedGMM": "no view registered",
}
NO_GALLERY: dict[str, str] = {
    "FittedBVAR": "no builder in tests/_gallery.py",
    "FittedBayesEquation": "no builder in tests/_gallery.py",
    "FittedGMM": "no builder in tests/_gallery.py",
}
NO_ICON: dict[str, str] = {
    "AbnormalReturns": "the finance plugin's result: the generic icon",
    "BaconDecomposition": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "BlackLittermanPosterior": "the finance plugin's result: the generic icon",
    "CDSCurve": "the finance plugin's result: the generic icon",
    "CoefficientBootstrap": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "CointegratingRegression": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "ConditionalLogitEffects": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "ConformalIntervals": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "CoxSurvivalCurves": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "CrossSpectrum": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "DiD": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "DoubleMLSensitivity": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "DurationCurves": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "EventStudy": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "FactorModel": "the finance plugin's result: the generic icon",
    "FittedCopula": "the finance plugin's result: the generic icon",
    "FittedDCCCopula": "the finance plugin's result: the generic icon",
    "FittedDNS": "the finance plugin's result: the generic icon",
    "FittedHAR": "the finance plugin's result: the generic icon",
    "FittedMGARCH": "the finance plugin's result: the generic icon",
    "FittedTVCopula": "the finance plugin's result: the generic icon",
    "FittedVine": "the finance plugin's result: the generic icon",
    "FittedVolSurface": "the finance plugin's result: the generic icon",
    "GetsSelection": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "IndicatorSaturation": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "KernelDensity": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "KernelRegression": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "MertonModel": "the finance plugin's result: the generic icon",
    "MinimumDistance": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "Moments": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "News": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "OccBinFilter": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "OptionValuation": "the finance plugin's result: the generic icon",
    "PanelDecomposition": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "Paths": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "PathAggregation": "the generic icon (not in ui.icons.CLASS_KINDS), as Paths",
    "PanelMeanGroup": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "PartiallyLinear": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "Performance": "the finance plugin's result: the generic icon",
    "PooledMeanGroup": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "Portfolio": "the finance plugin's result: the generic icon",
    "QuantileProcess": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "RDD": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "Reconciliation": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "RiskContributions": "the finance plugin's result: the generic icon",
    "RiskForecast": "the finance plugin's result: the generic icon",
    "SemiparametricGARCH": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "SeriesModel": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "ShapValues": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "SimulationEstimate": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "SpatialModel": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "SpecificationResults": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "Spectrum": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "StabilityMapping": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "StaggeredDiD": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "StrategyBacktest": "the finance plugin's result: the generic icon",
    "StructuralBreaks": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "StructuralEstimate": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "SyntheticControl": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "SyntheticDiD": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "TreatmentEffect": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "Validation": "the generic icon (not in ui.icons.CLASS_KINDS)",
    "VolatilitySmile": "the finance plugin's result: the generic icon",
    "YieldCurve": "the finance plugin's result: the generic icon",
}
NO_TOPICS: dict[str, str] = {
    "AddToDataset": "a data-editing step: no background topic yet",
    "AnnotateFigure": "a figure-editing step: no background topic yet",
    "ArrangeStyles": "a figure-editing step: no background topic yet",
    "Call": "a file or session step: no background topic yet",
    "CallAxesMethod": "a figure-editing step: no background topic yet",
    "ChangeStyle": "a figure-editing step: no background topic yet",
    "CoefficientPlot": "a figure dialog: no background topic yet",
    "CopyStyle": "a figure-editing step: no background topic yet",
    "DropSeries": "a data-editing step: no background topic yet",
    "EditData": "a data-editing step: no background topic yet",
    "FigureOptions": "a figure-editing step: no background topic yet",
    "FreezeSeries": "a data-editing step: no background topic yet",
    "LoadExample": "a file or session step: no background topic yet",
    "MarkChange": "a figure-editing step: no background topic yet",
    "OpenResult": "a file or session step: no background topic yet",
    "PlotSeries": "a figure dialog: no background topic yet",
    "RenameSeries": "a data-editing step: no background topic yet",
    "RunCode": "a file or session step: no background topic yet",
    "SaveFigure": "a figure-editing step: no background topic yet",
    "SeriesInfo": "a data-editing step: no background topic yet",
    "SetProperties": "a figure-editing step: no background topic yet",
    "StyleFigure": "a figure-editing step: no background topic yet",
    "TableHeatmap": "a figure dialog: no background topic yet",
    "UseHouseStyle": "a figure-editing step: no background topic yet",
}
NO_FUNCTION_HELP: dict[str, str] = {
    "acd": "an estimator or test with no dialog and no help topic yet",
    "ach": "an estimator or test with no dialog and no help topic yet",
    "aggregation_matrix": "a data helper: no dialog or help topic yet",
    "apply_tcodes": "a data helper: no dialog or help topic yet",
    "as_dataset": "a data helper: no dialog or help topic yet",
    "as_selection": "a data helper: no dialog or help topic yet",
    "coefficient_figure": "a figure helper; its dialog has no topic yet",
    "dataset": "a data helper: no dialog or help topic yet",
    "demo": "a session, app or plugin setting: documented in the guide, no help topic yet",
    "demos": "a session, app or plugin setting: documented in the guide, no help topic yet",
    "diebold_mariano": "an estimator or test with no dialog and no help topic yet",
    "diffusion": "an estimator or test with no dialog and no help topic yet",
    "efficient_method_of_moments": "an estimator or test with no dialog and no help topic yet",
    "eviews_series": "input and output: no dialog or help topic yet",
    "figure_of": "a figure helper; its dialog has no topic yet",
    "fit_each": "runs another estimator or test series by series: no help topic yet",
    "forecast_accuracy": "an estimator or test with no dialog and no help topic yet",
    "garch_in_mean": "an estimator or test with no dialog and no help topic yet",
    "get_blas_threads": "a session, app or plugin setting: documented in the guide, no help topic yet",
    "get_random_generator": "a session, app or plugin setting: documented in the guide, no help topic yet",
    "get_theme": "a session, app or plugin setting: documented in the guide, no help topic yet",
    "heatmap_figure": "a figure helper; its dialog has no topic yet",
    "house_style": "a session, app or plugin setting: documented in the guide, no help topic yet",
    "inar": "an estimator or test with no dialog and no help topic yet",
    "indirect_inference": "an estimator or test with no dialog and no help topic yet",
    "intervention": "a data helper: no dialog or help topic yet",
    "knn_weights": "a data helper: no dialog or help topic yet",
    "minimum_distance": "an estimator or test with no dialog and no help topic yet",
    "model_confidence_set": "an estimator or test with no dialog and no help topic yet",
    "nonparametric_autoregression": "an estimator or test with no dialog and no help topic yet",
    "nowcast_refresh": "an estimator or test with no dialog and no help topic yet",
    "parse_regimes": "input and output: no dialog or help topic yet",
    "partially_linear": "an estimator or test with no dialog and no help topic yet",
    "particle_filter": "an estimator or test with no dialog and no help topic yet",
    "plugin_table": "a session, app or plugin setting: documented in the guide, no help topic yet",
    "poisson_autoregression": "an estimator or test with no dialog and no help topic yet",
    "random_generator": "a session, app or plugin setting: documented in the guide, no help topic yet",
    "read_tcodes": "input and output: no dialog or help topic yet",
    "recession_series": "a data helper: no dialog or help topic yet",
    "recessions": "a data helper: no dialog or help topic yet",
    "regime_filter": "an estimator or test with no dialog and no help topic yet",
    "register_sdmx_provider": "input and output: no dialog or help topic yet",
    "registry": "a session, app or plugin setting: documented in the guide, no help topic yet",
    "report_templates": "a session, app or plugin setting: documented in the guide, no help topic yet",
    "second_order": "an estimator or test with no dialog and no help topic yet",
    "select_predictors": "an estimator or test with no dialog and no help topic yet",
    "semiparametric_garch": "an estimator or test with no dialog and no help topic yet",
    "set_blas_threads": "a session, app or plugin setting: documented in the guide, no help topic yet",
    "set_house_style": "a session, app or plugin setting: documented in the guide, no help topic yet",
    "set_random_generator": "a session, app or plugin setting: documented in the guide, no help topic yet",
    "set_theme": "a session, app or plugin setting: documented in the guide, no help topic yet",
    "show": "a session, app or plugin setting: documented in the guide, no help topic yet",
    "simulated_moments": "an estimator or test with no dialog and no help topic yet",
    "spatial_diagnostics": "an estimator or test with no dialog and no help topic yet",
    "spatial_regression": "an estimator or test with no dialog and no help topic yet",
    "surface_figure": "a figure helper; its dialog has no topic yet",
    "tcode_transform": "a data helper: no dialog or help topic yet",
    "terasvirta": "an estimator or test with no dialog and no help topic yet",
    "test_each": "runs another estimator or test series by series: no help topic yet",
    "themes": "a session, app or plugin setting: documented in the guide, no help topic yet",
    "third_order": "an estimator or test with no dialog and no help topic yet",
}
NO_FIELD_HELP: dict[str, str] = {
    "Filter.settings": "a sub-form of the chosen setting's own fields, each with its own help",
    "FitEach.method_settings": "a sub-form of the chosen setting's own fields, each with its own help",
    "FitEquation.method_settings": "a sub-form of the chosen setting's own fields, each with its own help",
    "FitEquation.variance_settings": "a sub-form of the chosen setting's own fields, each with its own help",
    "FitSystem.method_settings": "a sub-form of the chosen setting's own fields, each with its own help",
    "RunTest.options": "a sub-form of the chosen setting's own fields, each with its own help",
    "SeasonalAdjust.settings": "a sub-form of the chosen setting's own fields, each with its own help",
    "SolveModel.solver_settings": "a sub-form of the chosen setting's own fields, each with its own help",
    "TestEach.options": "a sub-form of the chosen setting's own fields, each with its own help",
}


def _loaded() -> None:
    from pymetrix import help as hp
    from pymetrix import views
    from pymetrix.plugins import load_all

    load_all()
    hp._load_all()
    views._attach_all()


def result_types() -> list[type]:
    """Every first-party type with views, and every ``Fitted*`` class in a loaded first-party module."""
    from pymetrix.views import sections

    _loaded()
    found = {t for t in sections.registry if t is not object and t.__module__.split(".")[0].startswith("pymetrix")}
    for name, module in list(sys.modules.items()):
        if name.split(".")[0].startswith("pymetrix") and module is not None:
            found |= {o for n, o in vars(module).items() if inspect.isclass(o) and n.startswith("Fitted")
                      and o.__name__ == n and o.__module__.split(".")[0].startswith("pymetrix")}
    return sorted(found, key=lambda c: (c.__name__, c.__module__))


def _has_provenance(cls: type) -> bool:
    return any("provenance" in getattr(b, "__annotations__", {}) or "provenance" in vars(b) for b in cls.__mro__)


def _has_view(cls: type) -> bool:
    from pymetrix.views import sections

    return any(b in sections.registry for b in cls.__mro__ if b is not object)


def _in_gallery(cls: type) -> bool:
    sys.path.insert(0, str(ROOT / "tests"))
    import _gallery

    needs = GALLERY_NEEDS.get(cls.__name__, ())
    if any(importlib.util.find_spec(m) is None for m in ((needs,) if isinstance(needs, str) else needs)):
        return True  # its builder needs a library not installed here (as in test_result_windows.py)
    return cls.__name__ in _gallery.BUILDERS or cls.__name__ in FROM_DEMOS


def _icon_kind(cls: type) -> str:
    """As ``icons.kind_of`` for an instance: the first class in the MRO named in CLASS_KINDS, else by its name."""
    from pymetrix.ui import icons

    for b in cls.__mro__:
        if b.__name__ in icons.CLASS_KINDS:
            return icons.CLASS_KINDS[b.__name__]
    return icons.kind_of_name(cls.__name__, core=cls.__module__.split(".")[0] == "pymetrix")


def result_checks() -> dict:
    return {"provenance": _has_provenance, "summary": lambda c: callable(getattr(c, "summary", None)),
            "view": _has_view, "gallery": _in_gallery, "icon": lambda c: _icon_kind(c) != "generic"}


def commands() -> dict:
    from pymetrix.commands import COMMANDS

    _loaded()
    return dict(COMMANDS)


def command_topics(command_id: str) -> tuple[str, ...]:
    return tuple(getattr(commands()[command_id].cls, "topics", ()) or ())


def functions_without_help() -> list[str]:
    """Public functions with no dialog that records a call to them (and names topics), and no help topic or help
    example that shows them (``name(`` or `` `name` ``)."""
    import pymetrix
    from pymetrix import help as hp
    from pymetrix.plugins import registry

    _loaded()
    with_topics = {info.cls.__name__ for info in commands().values() if getattr(info.cls, "topics", ())}
    dialog = set()
    for row in csv.DictReader((ROOT / "docs" / "reference" / "commands.csv").open(encoding="utf-8")):
        if row["command"] in with_topics:
            dialog |= {c.strip().removeprefix("dataset.") for c in row["api_calls"].split(",")}
    shown = " ".join([t.text for t in hp._TOPICS.values()]
                     + [getattr(e.obj, "example", "") or "" for g in hp.HELP_GROUPS for e in registry(g).entries()])
    functions = [n for n in pymetrix.__all__ if callable(getattr(pymetrix, n)) and not inspect.isclass(getattr(pymetrix, n))]
    return [n for n in functions if n not in dialog and not re.search(rf"\b{n}\(|`{n}`", shown)]


def fields_without_help() -> list[str]:
    from pymetrix.commands import form_spec

    return sorted({f"{info.cls.__name__}.{spec.name}" for info in commands().values() for spec in form_spec(info.cls)
                   if not (spec.help or "").strip()})


def _complete_install() -> bool:
    """The bundled plugins are importable, so every allow-listed name should exist."""
    return all(importlib.util.find_spec(p) is not None for p in ("pymetrix_finance", "pymetrix_ha", "PySide6"))


def _check(what: str, missing: set[str], allowed: dict[str, str], known: set[str], capsys) -> None:
    new = sorted(missing - set(allowed))
    assert not new, f"{what}: {new} are missing it; add it (or, if it truly cannot, an allow-list entry with the reason)"
    fixed = sorted((set(allowed) & known) - missing)
    assert not fixed, f"{what}: {fixed} have it now; take them off the allow-list"
    if _complete_install():
        assert set(allowed) <= known, f"{what}: {sorted(set(allowed) - known)} no longer exist; take them off"
    assert all(reason.strip() for reason in allowed.values())
    with capsys.disabled():
        print(f"\ncompleteness, {what}: {len(known) - len(missing)} of {len(known)} have it; "
              f"{len(missing)} allow-listed")


@pytest.fixture(scope="module")
def types():
    return [c for c in result_types() if c.__name__ not in NOT_RESULTS]


@pytest.mark.macro  # the whole product's lists, the DSGE layer's dialogs and results among them
@pytest.mark.parametrize("check, allowed", [("provenance", NO_PROVENANCE), ("summary", NO_SUMMARY), ("view", NO_VIEW),
                                            ("gallery", NO_GALLERY)], ids=["provenance", "summary", "view", "gallery"])
def test_every_result_type_has(types, check, allowed, capsys):
    has = result_checks()[check]
    missing = {c.__name__ for c in types if not has(c)}
    _check(f"result types with {check}", missing, allowed, {c.__name__ for c in types}, capsys)


@pytest.mark.macro  # the whole product's lists, the DSGE layer's dialogs and results among them
def test_every_result_type_has_an_icon(types, capsys):
    has = result_checks()["icon"]
    _check("result types with an icon", {c.__name__ for c in types if not has(c)}, NO_ICON, {c.__name__ for c in types}, capsys)


@pytest.mark.macro  # the whole product's lists, the DSGE layer's dialogs and results among them
def test_the_lists_name_result_types():
    names = {c.__name__ for c in result_types()}
    if _complete_install():
        assert set(NOT_RESULTS) <= names, sorted(set(NOT_RESULTS) - names)
        assert FROM_DEMOS <= names, sorted(FROM_DEMOS - names)
    sys.path.insert(0, str(ROOT / "tests"))
    import _gallery

    assert not FROM_DEMOS & set(_gallery.BUILDERS), "built in tests/_gallery.py now: take it off FROM_DEMOS"


def test_every_dialog_names_help_topics_that_exist(capsys):
    from pymetrix import help as hp

    every = commands()
    unknown = [(k, t) for k in every for t in command_topics(k) if t not in hp._TOPICS]
    assert not unknown, unknown
    _check("dialogs with help topics", {k for k in every if not command_topics(k)}, NO_TOPICS, set(every), capsys)
    examples = 0
    for k, info in every.items():
        page = hp.help_page(info.cls)
        if page.example:
            compile(page.example, f"<example of {k}>", "exec")  # tests/test_help_examples.py runs each
            examples += 1
    with capsys.disabled():
        print(f"\ncompleteness, dialogs with an example in their help: {examples} of {len(every)}")


@pytest.mark.macro  # the whole product's lists, the DSGE layer's dialogs and results among them
def test_every_public_function_has_help(capsys):
    import pymetrix

    functions = {n for n in pymetrix.__all__ if callable(getattr(pymetrix, n)) and not inspect.isclass(getattr(pymetrix, n))}
    _check("public functions with help", set(functions_without_help()), NO_FUNCTION_HELP, functions, capsys)


def test_every_dialog_field_has_help(capsys):
    from pymetrix.commands import form_spec

    known = {f"{info.cls.__name__}.{spec.name}" for info in commands().values() for spec in form_spec(info.cls)}
    _check("dialog fields with help text", set(fields_without_help()), NO_FIELD_HELP, known, capsys)
