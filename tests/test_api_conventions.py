"""The public API uses one name per concept (docs/notes/api-conventions.md).

Three checks:

- no public argument or dialog field takes a name the conventions rule out (``NEVER``, ``BY_ROLE``), except the
  deliberate exceptions in ``ALLOWED``, each with its reason, and the renames the note proposes that have not landed
  yet (``PROPOSED`` rows whose group is not in ``LANDED``). New code with a non-canonical name fails;
- every group in ``LANDED`` is done: the callable takes the new name, its signature no longer shows the old one, and
  the old one still works as a deprecated alias (``pymetrix._api.renamed_arguments``, which records its renames);
- every ``ALLOWED`` exception still exists, so the list does not outlive what it excuses.

``violations(pending=False)`` lists every rule hit, landed or not.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import pkgutil
import warnings

import pytest


# -- the conventions ---------------------------------------------------------------------------------------------------

# Names that are never canonical, whatever they are on: the name to use instead.
NEVER = {
    "n_boot": "draws", "n_draws": "draws", "ndraws": "draws", "replications": "draws", "nsim": "draws",
    "n_sim": "draws", "random_state": "seed", "rng_seed": "seed", "n_jobs": "workers", "jobs": "workers",
    "nahead": "horizon", "steps_ahead": "horizon", "conf": "coverage", "ci": "coverage", "confidence": "coverage",
    "covariates": "controls", "predictors": "regressors", "impulse": "shock", "burnin": "burn", "burn_in": "burn",
}

# Names whose canonical form depends on what the callable makes: (callable names, or None for any; old; new).
PATH_OR_PREDICTION = {"irf", "fevd", "girf", "generalised_irf", "historical_decomposition", "proxy_svar", "forecast",
                      "conditional_forecast", "nowcast_density", "fit", "fit_smooth"}
BY_ROLE = [
    (PATH_OR_PREDICTION, "alpha", "coverage"),  # bands and prediction intervals say what they cover
    (PATH_OR_PREDICTION, "level", "coverage"),
    ({"girf", "generalised_irf"}, "horizons", "periods"),  # a response path's length, as FittedVAR.girf
    ({"forecast", "irf"}, "h", "horizon"),  # steps ahead
    (None, "reps", "draws"),  # resamples and simulated draws
]

# Deliberate exceptions, by "module.Qualname" (or "dialog Name") and argument, each with its reason.
ALLOWED: dict[tuple[str, str], str] = {
    ("pymetrix.ml_conformal.conformal", "alpha"): "conformal prediction states its guarantee as 1 - alpha",
    ("pymetrix.ext.sklearn.FittedLearner.conformal", "alpha"): "conformal prediction: 1 - alpha",
    ("pymetrix.simulation.MonteCarlo", "reps"): "replications of a simulation study, each a full estimation",
    ("pymetrix.disaggregation_study.pseudo_disaggregation", "replications"): "repeats of a scenario, each a full set of fits; "
                                                                             "draws are a Paths' simulated histories",
    ("pymetrix.disaggregation_study.DisaggregationStudy", "replications"): "the study's repeats of each scenario (see pseudo_disaggregation)",
    ("pymetrix_mixedfreq.experiment.recovery_experiment", "replications"): "replications of a simulation study, each a "
                                                                           "full set of fits; draws are Chow-Lin paths within one",
    ("pymetrix.ext.sklearn.Bagging", "reps"): "models in the ensemble, not draws of a statistic",
    ("pymetrix.ext.sklearn.FittedLearner.importance", "reps"): "permutation repeats (scikit-learn's n_repeats)",
    ("pymetrix.ext.classifiers.FittedClassifier.importance", "reps"): "permutation repeats (scikit-learn's n_repeats), as a learner's",
    ("pymetrix.causal_forest.FittedCausalForest.blp", "covariates"): "effect modifiers of the best linear projection",
    # a variance's forecast hook (FittedEquation.forecast calls it positionally with the size): a plugin's hook keeps
    # its meaning; FittedEquation.forecast itself takes coverage
    ("pymetrix.estimation.timeseries.forecast", "alpha"): "the variance hook's protocol, called with the size",
    ("pymetrix.estimation.timeseries.GARCH.forecast", "alpha"): "the variance hook's protocol, called with the size",
    ("pymetrix.ext.arch.forecast", "alpha"): "the variance hook's protocol, called with the size",
}

# The renames docs/notes/api-conventions.md proposes: (group, where, old, new). A group joins LANDED when it is done.
LANDED: set[str] = {"I1", "I2", "I3", "I4", "I5", "I6", "H1", "H2", "H3", "S1", "S2", "S3", "S4", "S5", "R1", "R2", "R3", "R4"}
PROPOSED = [
    ("I1", "pymetrix.var.FittedVAR.irf", "alpha", "coverage"),
    ("I1", "pymetrix.var.FittedVAR.fevd", "alpha", "coverage"),
    ("I1", "pymetrix.var.FittedVAR.girf", "alpha", "coverage"),
    ("I1", "pymetrix.var.FittedVAR.historical_decomposition", "alpha", "coverage"),
    ("I1", "pymetrix.var.FittedVAR.proxy_svar", "alpha", "coverage"),
    ("I1", "pymetrix.var.FittedVAR.conditional_forecast", "alpha", "coverage"),
    ("I1", "pymetrix.vecm.FittedVECM.irf", "alpha", "coverage"),
    ("I1", "pymetrix.bvar.FittedBVAR.irf", "alpha", "coverage"),
    ("I1", "pymetrix.bvar.FittedBVAR.conditional_forecast", "alpha", "coverage"),
    ("I1", "pymetrix.favar.FittedFAVAR.irf", "alpha", "coverage"),
    ("I1", "pymetrix.panelvar.FittedPanelVAR.irf", "alpha", "coverage"),
    ("I1", "pymetrix.panelvar.FittedPanelVAR.historical_decomposition", "alpha", "coverage"),
    ("I1", "pymetrix.proxy.ProxySVAR.historical_decomposition", "alpha", "coverage"),
    ("I1", "pymetrix.projections.LocalProjection.fit", "alpha", "coverage"),
    ("I1", "pymetrix.projections.LocalProjection.fit_smooth", "alpha", "coverage"),
    ("I1", "pymetrix.smooth_lp.fit_smooth", "alpha", "coverage"),
    ("I1", "pymetrix.proxy.proxy_svar", "alpha", "coverage"),
    ("I2", "pymetrix.var.FittedVAR.forecast", "alpha", "coverage"),
    ("I2", "pymetrix.vecm.FittedVECM.forecast", "alpha", "coverage"),
    ("I2", "pymetrix.bvar.FittedBVAR.forecast", "alpha", "coverage"),
    ("I2", "pymetrix.estimation.fitted.FittedEquation.forecast", "alpha", "coverage"),
    ("I2", "pymetrix.estimation.bayes_arma.FittedBayesARMA.forecast", "alpha", "coverage"),
    ("I2", "pymetrix.statespace.FittedStateSpace.forecast", "alpha", "coverage"),
    ("I2", "pymetrix.ets.FittedExponentialSmoothing.forecast", "alpha", "coverage"),
    ("I2", "pymetrix.arima.FittedSARIMA.forecast", "alpha", "coverage"),
    ("I2", "pymetrix.arima.FittedTheta.forecast", "alpha", "coverage"),
    ("I2", "pymetrix.arima.FittedSTLForecast.forecast", "alpha", "coverage"),
    ("I2", "pymetrix.bma.FittedBMA.forecast", "alpha", "coverage"),
    ("I2", "pymetrix.nonlinear.FittedThresholdAR.forecast", "alpha", "coverage"),
    ("I2", "pymetrix.smooth_transition.FittedSmoothTransitionAR.forecast", "alpha", "coverage"),
    ("I2", "pymetrix.interventions.FittedTransferFunction.forecast", "alpha", "coverage"),
    ("I2", "pymetrix.ext.sklearn.FittedLearner.forecast", "alpha", "coverage"),
    ("I2", "pymetrix.models.dsge_var.FittedDSGEVAR.forecast", "alpha", "coverage"),
    ("I3", "pymetrix.nowcast.FittedBridge.nowcast_density", "level", "coverage"),
    ("I3", "pymetrix.nowcast.FittedDynamicFactor.nowcast_density", "level", "coverage"),
    ("I3", "pymetrix.midas.FittedMIDAS.nowcast_density", "level", "coverage"),
    ("I3", "pymetrix.mfbvar.FittedMixedFrequencyBVAR.nowcast_density", "level", "coverage"),
    ("I3", "pymetrix.nowcast_targeted.FittedTargetedPredictors.nowcast_density", "level", "coverage"),
    ("I3", "pymetrix.mfbvar.FittedMixedFrequencyBVAR.monthly", "level", "coverage"),
    ("I3", "pymetrix.nowcast.NowcastDensity", "level", "coverage"),
    ("I3", "pymetrix.nowcast.NowcastDensity.interval", "level", "coverage"),
    ("I4", "pymetrix.figures.coefficient_figure", "level", "alpha"),
    ("I4", "pymetrix.dml.dml_sensitivity", "level", "alpha"),
    ("I4", "pymetrix.dml.FittedDoubleML.sensitivity", "level", "alpha"),
    ("I4", "pymetrix.dml.DoubleMLSensitivity", "level", "alpha"),
    ("I5", "pymetrix_finance.vines.vine_copula", "level", "alpha"),
    ("I6", "pymetrix.sensitivity.specification_grid", "level", "diagnostics_alpha"),
    ("I6", "pymetrix.sensitivity.SpecificationResults", "level", "diagnostics_alpha"),
    ("H1", "pymetrix.girf.generalised_irf", "horizons", "periods"),
    ("H1", "pymetrix.ms_var.FittedMSVAR.girf", "horizons", "periods"),
    ("H1", "pymetrix.nonlinear.FittedThresholdAR.girf", "horizons", "periods"),
    ("H1", "pymetrix.nonlinear_extra.FittedThresholdVAR.girf", "horizons", "periods"),
    ("H1", "pymetrix.smooth_transition.FittedSmoothTransitionAR.girf", "horizons", "periods"),
    ("H2", "pymetrix_finance.realized.FittedHAR.forecast", "h", "horizon"),
    ("H2", "pymetrix_finance.termstructure.FittedDNS.forecast", "h", "horizon"),
    ("H2", "pymetrix_finance.yields.YieldCurve.forecast", "h", "horizon"),
    ("H3", "pymetrix.sensitivity.irf", "h", "horizon"),
    ("S1", "pymetrix.stats.evaluation.spa", "reps", "draws"),
    ("S1", "pymetrix.stats.evaluation.model_confidence_set", "reps", "draws"),
    ("S1", "pymetrix.stats.evaluation.stepm", "reps", "draws"),
    ("S1", "pymetrix.forecasting.Backtest.spa", "reps", "draws"),
    ("S1", "pymetrix.cointegrating_regression.gregory_hansen", "reps", "draws"),
    ("S1", "pymetrix.nonlinear.FittedThresholdAR.linearity_test", "reps", "draws"),
    ("S1", "pymetrix.treatment.treatment_effect", "reps", "draws"),
    ("S1", "pymetrix.treatment.TreatmentEffect", "reps", "draws"),
    ("S2", "pymetrix_finance.copulas.copula", "n_boot", "draws"),
    ("S2", "pymetrix_finance.copulas.compare_copulas", "n_boot", "draws"),
    ("S2", "pymetrix_finance.copulas.FittedCopula.goodness_of_fit", "n_boot", "draws"),
    ("S2", "pymetrix_finance.vines.vine_copula", "n_boot", "draws"),
    ("S2", "pymetrix_finance.vines.FittedVine.goodness_of_fit", "n_boot", "draws"),
    ("S2", "pymetrix_finance.copulas.gof_test", "n_boot", "draws"),
    ("S2", "pymetrix_finance.copulas.multiplier_test", "n_boot", "draws"),
    ("S2", "pymetrix_finance.vines.vine_gof_test", "n_boot", "draws"),
    ("S4", "pymetrix.stats.panel_cointegration.Pedroni", "replications", "draws"),
    ("S4", "pymetrix.stats.panel_cointegration.Westerlund", "replications", "draws"),
    ("S4", "pymetrix.stats.panel_tests.CIPS", "replications", "draws"),
    ("S4", "pymetrix.stats.panel_tests.ImPesaranShin", "replications", "draws"),
    ("S5", "pymetrix.stats.unit_root_extra.PerronBreak", "reps", "draws"),
    ("S5", "pymetrix.stats.unit_root_extra.perron_simulated", "reps", "draws"),
    ("S3", "pymetrix.models.third_order.ThirdOrderSolution.irf", "replications", "draws"),
    ("R1", "pymetrix.cointegrating_regression.cointegrating_regression", "y", "outcome"),
    ("R1", "pymetrix.cointegrating_regression.gregory_hansen", "y", "outcome"),
    ("R1", "pymetrix.nonparametric.kernel_regression", "y", "outcome"),
    ("R1", "pymetrix.panel_time_series.mean_group", "y", "outcome"),
    ("R1", "pymetrix.panel_time_series.pooled_mean_group", "y", "outcome"),
    ("R1", "pymetrix.panel_time_series.cce", "y", "outcome"),
    ("R1", "pymetrix.spatial.spatial_regression", "y", "outcome"),
    ("R1", "pymetrix.spatial.spatial_diagnostics", "y", "outcome"),
    ("R2", "pymetrix.cointegrating_regression.cointegrating_regression", "x", "regressors"),
    ("R2", "pymetrix.cointegrating_regression.gregory_hansen", "x", "regressors"),
    ("R2", "pymetrix.nonparametric.kernel_regression", "x", "regressors"),
    ("R2", "pymetrix.panel_time_series.mean_group", "x", "regressors"),
    ("R2", "pymetrix.panel_time_series.pooled_mean_group", "x", "regressors"),
    ("R2", "pymetrix.panel_time_series.cce", "x", "regressors"),
    ("R2", "pymetrix.spatial.spatial_regression", "x", "regressors"),
    ("R2", "pymetrix.spatial.spatial_diagnostics", "x", "regressors"),
    ("R3", "pymetrix.treatment.treatment_effect", "covariates", "controls"),
    ("R3", "pymetrix.treatment.TreatmentEffect", "covariates", "controls"),
    ("R3", "pymetrix.staggered.staggered_did", "covariates", "controls"),
    ("R4", "pymetrix.growth_at_risk.growth_at_risk", "predictors", "regressors"),
    ("R4", "pymetrix.growth_at_risk.GrowthAtRisk", "predictors", "regressors"),
    ("V1", "pymetrix.count_series.acd", "variable", "series"),
    ("V1", "pymetrix.count_series.ach", "variable", "series"),
    ("V1", "pymetrix.count_series.inar", "variable", "series"),
    ("V1", "pymetrix.count_series.poisson_autoregression", "variable", "series"),
    ("V1", "pymetrix.count_series.SeriesModel", "variable", "series"),
    ("V1", "pymetrix.diffusion.diffusion", "variable", "series"),
    ("V1", "pymetrix.garch_in_mean.garch_in_mean", "variable", "series"),
    ("V1", "pymetrix.nonlinear_extra.bilinear", "variable", "series"),
    ("V1", "pymetrix.nonparametric.kde", "variable", "series"),
    ("V1", "pymetrix.nonparametric.KernelDensity", "variable", "series"),
    ("V1", "pymetrix.nonparametric.nonparametric_autoregression", "variable", "series"),
    ("V1", "pymetrix.nonparametric.semiparametric_garch", "variable", "series"),
    ("V1", "pymetrix.nonparametric.SemiparametricGARCH", "variable", "series"),
    ("V1", "pymetrix.spectral.arfima", "variable", "series"),
    ("V1", "pymetrix.spectral.gph", "variable", "series"),
    ("V1", "pymetrix.spectral.local_whittle", "variable", "series"),
    ("V1", "pymetrix.spectral.periodogram", "variable", "series"),
    ("V1", "pymetrix.spectral.spectrum", "variable", "series"),
    ("V1", "pymetrix.spectral.Spectrum", "variable", "series"),
    ("P1", "pymetrix.estimation.methods.OLS", "start", "start_params"),
    ("P1", "pymetrix.estimation.ml.ML", "start", "start_params"),
    ("P1", "pymetrix.estimation.gmm.GMM", "start", "start_params"),
    ("P1", "pymetrix.estimation.gmm.MomentGMM", "start", "start_params"),
    ("P1", "pymetrix.statespace.StateSpace.fit", "start", "start_params"),
    ("I1", "dialog FitLocalProjection", "alpha", "coverage"),
    ("I1", "dialog ProxySVARCommand", "alpha", "coverage"),
    ("I4", "dialog CoefficientPlot", "level", "alpha"),
    ("I4", "dialog DoubleMLSensitivityAnalysis", "level", "alpha"),
    ("H1", "dialog GeneralisedImpulseResponses", "horizons", "periods"),
    ("S1", "dialog CompareManyForecasts", "reps", "draws"),
    ("S1", "dialog SuperiorPredictiveAbility", "reps", "draws"),
    ("S1", "dialog GregoryHansenTest", "reps", "draws"),
    ("S1", "dialog PropensityWeighting", "reps", "draws"),
    ("R1", "dialog FitCointegratingRegression", "y", "outcome"),
    ("R1", "dialog FitKernelRegression", "y", "outcome"),
    ("R1", "dialog FitPanelMeanGroup", "y", "outcome"),
    ("R1", "dialog GregoryHansenTest", "y", "outcome"),
    ("R2", "dialog FitCointegratingRegression", "x", "regressors"),
    ("R2", "dialog FitKernelRegression", "x", "regressors"),
    ("R2", "dialog FitPanelMeanGroup", "x", "regressors"),
    ("R2", "dialog GregoryHansenTest", "x", "regressors"),
    ("R3", "dialog FitStaggeredDiD", "covariates", "controls"),
    ("R3", "dialog PropensityWeighting", "covariates", "controls"),
    ("R4", "dialog FitGrowthAtRisk", "predictors", "regressors"),
    ("V1", "dialog FitBilinear", "variable", "series"),
    ("V1", "dialog FitKernelDensity", "variable", "series"),
    ("V1", "dialog LongMemory", "variable", "series"),
    ("V1", "dialog SpectralAnalysis", "variable", "series"),
]

# -- the public surface ------------------------------------------------------------------------------------------------


def _modules():
    import pymetrix
    from pymetrix import plugins, views

    plugins.load_all()
    views._attach_all()
    roots = [pymetrix] + [importlib.import_module(m.name) for m in pkgutil.iter_modules() if m.name.startswith("pymetrix_")]
    for root in roots:
        yield root
        for info in pkgutil.walk_packages(root.__path__, root.__name__ + "."):
            parts = info.name.split(".")[1:]
            if any(p.startswith("_") for p in parts) or parts[:1] in (["commands"], ["tests"]):
                continue  # private modules; dialogs are checked by their fields
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    yield importlib.import_module(info.name)
            except Exception:  # noqa: BLE001 - an optional dependency is missing: that module is not public here
                continue


def public_callables():
    """(where, callable name, function) for every public function, class and method of pymetrix and its installed
    plugins: every public module, not only ``__all__``. Result classes (``Fitted*``) are made by fits, not by users,
    so their constructors are left out; their methods are in."""
    seen: set[str] = set()
    for mod in _modules():
        for name, obj in vars(mod).items():
            if name.startswith("_") or getattr(obj, "__module__", None) != mod.__name__:
                continue
            items = []
            if inspect.isfunction(obj):
                items.append((f"{mod.__name__}.{name}", name, obj))
            elif inspect.isclass(obj):
                if not name.startswith("Fitted"):
                    items.append((f"{mod.__name__}.{name}", name, obj))
                for mname, member in vars(obj).items():
                    if not mname.startswith("_") and (inspect.isfunction(member) or isinstance(member, (classmethod, staticmethod))):
                        items.append((f"{mod.__name__}.{name}.{mname}", mname, getattr(obj, mname)))
            for where, cname, fn in items:
                if where not in seen:
                    seen.add(where)
                    yield where, cname, fn


def _parameters(fn) -> list[str]:
    try:
        return [p for p in inspect.signature(fn).parameters if p not in ("self", "cls")]
    except (TypeError, ValueError):
        return []


def dialog_fields():
    from pymetrix.commands import COMMANDS
    from pymetrix.commands.registry import form_spec

    for cname, info in COMMANDS.items():
        yield f"dialog {cname}", [f.name for f in form_spec(info.cls)]


def canonical(callable_name: str | None, param: str) -> str | None:
    """The canonical name for ``param`` on a callable named ``callable_name`` (None: a dialog), or None if it is one."""
    if param in NEVER:
        return NEVER[param]
    for names, old, new in BY_ROLE:
        if param == old and (names is None or (callable_name is not None and callable_name in names)):
            return new
    return None


def violations(pending: bool = True) -> list[str]:
    """Every non-canonical name, as 'where: old -> new'. ``pending=True`` leaves out proposed renames not landed yet."""
    waiting = {(w, old) for g, w, old, _ in PROPOSED if g not in LANDED} if pending else set()
    found = []
    for where, name, fn in public_callables():
        for p in _parameters(fn):
            new = canonical(name, p)
            if new and (where, p) not in ALLOWED and (where, p) not in waiting:
                found.append(f"{where}: {p} -> {new}")
    for where, fields in dialog_fields():
        for f in fields:
            new = canonical(None, f)
            if new and (where, f) not in ALLOWED and (where, f) not in waiting:
                found.append(f"{where}: {f} -> {new}")
    return sorted(set(found))


def _resolve(where: str):
    mod, _, rest = where.partition(".")
    parts = rest.split(".")
    for i in range(len(parts), -1, -1):  # the longest module prefix that imports
        try:
            obj = importlib.import_module(".".join([mod, *parts[:i]]))
        except ImportError:
            continue
        for p in parts[i:]:
            obj = getattr(obj, p)
        return obj
    raise LookupError(where)


# -- the tests ---------------------------------------------------------------------------------------------------------


def test_no_non_canonical_names_in_new_code():
    left = violations()
    assert not left, f"{len(left)} non-canonical names: rename them, or allow one with its reason:\n" + "\n".join(left)


_LANDED_ROWS = [r for r in PROPOSED if r[0] in LANDED]


@pytest.mark.skipif(not _LANDED_ROWS, reason="no proposed group has landed yet")
@pytest.mark.parametrize("group, where, old, new", _LANDED_ROWS or [PROPOSED[0]])
def test_a_landed_rename_keeps_the_old_name_as_a_deprecated_alias(group, where, old, new):
    if where.startswith("dialog "):
        fields = dict(dialog_fields())[where]
        assert new in fields and old not in fields
        return  # old saved steps open through the dialog's registry.migration, as in tests/test_target_renames.py
    if where.startswith("pymetrix_") and importlib.util.find_spec(where.partition(".")[0]) is None:
        pytest.skip(f"{where.partition('.')[0]} is not installed")
    obj = _resolve(where)
    params = _parameters(obj)
    assert new in params and old not in params, f"{where}: expected {new!r} and no {old!r}, got {params}"
    fn = obj.__init__ if inspect.isclass(obj) else obj
    alias = getattr(fn, "__renamed__", {}).get(old)  # recorded by renamed_arguments (the note's phase 0)
    assert alias == new or (isinstance(alias, tuple) and alias[0] == new), f"{where}: {old!r} is not an alias of {new!r}"


def test_every_allowed_exception_still_exists():
    present = {(w, p) for w, _, fn in public_callables() for p in _parameters(fn)}
    present |= {(w, f) for w, fields in dialog_fields() for f in fields}
    def importable(where: str) -> bool:  # an optional dependency's module (ext.arch, ext.sklearn) may be missing here
        try:
            _resolve(where)
            return True
        except Exception:  # noqa: BLE001
            return where.startswith("dialog ")

    stale = sorted(k for k in ALLOWED if k not in present and importable(k[0]))
    assert not stale, f"allowed exceptions that no longer exist (delete them): {stale}"
