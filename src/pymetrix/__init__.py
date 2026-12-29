"""pymetrix: econometrics and economic modelling.

Four verbs cover the package: ``fit`` (specification + data -> fitted object),
``solve`` (model + data -> Solution), ``predict``/``forecast``, and
``linearize``/``steady_state``.

Only working features are exported here, each with a maturity tier (stable, beta or
experimental; its help shows it): docs/features.md lists them, and docs/stability.md
says what each tier promises.
"""

from ._version import __version__
from .data import CodeList, Dataset, EntityAxis, Sample, TimeAxis
from .estimation import (
    ARMA,
    GARCH,
    GMM,
    FittedGMM,
    MomentGMM,
    IV,
    ML,
    OLS,
    Bayes,
    Cluster,
    Draws,
    Equation,
    FittedEquation,
    Heckman,
    Logit,
    Multinomial,
    NegativeBinomial,
    PanelNegativeBinomial,
    PanelPoisson,
    OrderedLogit,
    OrderedProbit,
    CLogLog,
    OrderedCLogLog,
    PointEstimate,
    Poisson,
    Probit,
    BayesQuantile,
    Quantile,
    RobustLS,
    Tobit,
    ZeroInflatedPoisson,
    marginal_effects,
    predictive_margins,
    RollingFit,
    quantile_process,
)
from .filters import HP, BaxterKing, ChristianoFitzgerald, Hamilton, MovingAverage
from .seasonal import STL, Classical
from .forecasting import Backtest, ForecastRound, ForecastStore, backtest, backtest_figure, combine_forecasts, diebold_mariano, forecast_confidence_set
from .report import Report, report_templates
from .demos import demo, demos
from .themes import Theme, get_theme, set_theme, themes
from .threads import get_blas_threads, set_blas_threads
from ._random import get_random_generator, random_generator, set_random_generator
from .disaggregation import FittedDisaggregation, TemporalDisaggregation, aggregation_matrix
from .constraints import Constraints
from .paths import Paths
from .path_aggregation import PathAggregation, aggregate_paths
from .revision_decomposition import decompose_revision
from .reverse_stress import FeedbackIteration, ReverseStress, iterate_feedback, reverse_stress
from .tail_evaluation import JointTailFrequencies, TailModelEvaluation, evaluate_tail_models, joint_tail_frequencies
from .disaggregation_average import DisaggregationAverage, average_disaggregations
from .disaggregation_study import (DisaggregationStudy, PathSensitivity, Scarcity, disaggregation_metrics, indicator_overlap,
                                   pseudo_disaggregation)
from .reconciliation import Reconciliation, reconcile, reconcile_paths, shrinkage_covariance
from .disaggregation_joint import FittedJointDisaggregation, JointDisaggregation
from .indexnumbers import (chain_link, contributions_to_growth, deflate, implicit_deflator, link_factor, price_index, price_update_weights,
                           quantity_index, rebase, splice, with_chain_linked, with_contributions, with_index)
from .models.eviews import eviews_series, read_eviews, read_eviews_sspace, read_eviews_xml
from .scenario_sets import ScenarioSet, compare_solutions, scenarios
from .errors import DataError, NotFoundError, PlannedError, PyMetrixError, SpecificationError
from .stats.breaks import StructuralBreaks, bai_perron
from .treatment import DiD, RDD, EventStudy, SyntheticControl, TreatmentEffect, did, event_study, rdd, synthetic_control, treatment_effect
from .estimation import priors
from .midas import MIDAS, FittedMIDAS
from .nowcast import Bridge, DynamicFactor, FittedBridge, FittedDynamicFactor, News, NowcastDensity
from . import nowcast  # nowcast.combine and the ragged-edge tools, as scripts name them
from .nowcast_backtest import NowcastBacktest, nowcast_backtest
from .real_time_study import RealTimeEstimates, real_time
from .nowcast_tracking import NowcastTracking, nowcast_tracking
from .nowcast_quantile import FittedQuantileBridge, QuantileBridge, QuantileNowcast
from .nowcast_targeted import FittedTargetedPredictors, TargetedPredictors, select_predictors
from .nowcast_components import ComponentBridge, ComponentNowcast, FittedComponentBridge
from .nowcast_weekly import weekly_to_monthly
from .mfbvar import FittedMixedFrequencyBVAR, MixedFrequencyBVAR, SteadyStatePrior
from .release_calendar import ReleaseCalendar
from .vintages import RevisionAnalysis, VintageTable, read_vintages, revision_analysis
from .vintage_files import VintageArchive, VintageFileError, read_vintage_file
from .heatmap import SurveillanceHeatmap, SurveillanceSpec, surveillance_heatmap
from .chart_data import PlotData, plot_data, plot_kinds
from .clusters import KMeansChoice, KMeansClusters, kmeans, kmeans_k
from .tcodes import apply_tcodes, read_tcodes, tcode_transform
from .stationarity import StationarityTable, stationarity_table
from .learner_race import LearnerRace, default_learners, learner_race
from .nowcast_refresh import NowcastRefresh, nowcast_refresh
from .factors import PCA, FactorModel, FittedFactorModel, FittedPCA
from .ardl import ARDL, FittedARDL
from .markov import FittedMarkovSwitching, MarkovSwitching
from .metadata import Adjustment, DatasetMeta, Measure, Param, Prices, Provenance, Role, Status, Variable, Vintage
from .models import Fallback, GaussSeidel, Model, ModelCheck, ModelError, ModelSystem, Newton, Parameter, ParameterSet, PerfectForesight, FirstOrder, Scenario, Solution
from .statespace import StateSpaceSystem
from .systems import FIML
from .systems import SUR, FittedSystem, System, SystemOLS, ThreeSLS, TwoSLS
from .bvar import FittedBVAR, Minnesota, NormalWishart
from .var_conditions import Bounds
from .bvar_hierarchical import GLP
from .statespace import FittedStateSpace, StateSpace, UnobservedComponents
from .ets import ExponentialSmoothing, FittedExponentialSmoothing
from .matrix import Matrix
from .arima import SARIMA, STLForecast, Theta, FittedSARIMA, FittedSTLForecast, FittedTheta
from .bma import BMA, FittedBMA
from .nonlinear import FittedThresholdAR, ThresholdAR, terasvirta
from .smooth_transition import FittedSmoothTransitionAR, SmoothTransitionAR
from .proxy import ProxySVAR
from .tvpvar import TVPVAR, FittedTVPVAR
from .bvar_sv import BVARSV, FittedBVARSV
from .favar import FittedFAVAR, favar
from .ms_var import MSVAR, FittedMSVAR
from .quantile_var import FittedQuantileVAR, QuantileVAR
from .spatial import SpatialModel, knn_weights, spatial_diagnostics, spatial_regression
from .spectral import CrossSpectrum, FittedARFIMA, Spectrum, arfima, cross_spectrum, gph, local_whittle, periodogram, spectrum
from .structural import AB, StructuralEstimate
from .identification_extra import HeteroskedasticitySVAR, MaxShare
from .estimation.direct import ols
from .estimation.twostep import murphy_topel
from .estimation.vuong import vuong
from .estimation.regression_extras import CochraneOrcutt, MultiplicativeHeteroskedasticity, PraisWinsten, StochasticFrontier, cox_test, j_test
from .stats.omitted import omitted_variables
from .gets import GetsSelection, IndicatorSaturation, gets, isat
from .sensitivity import EstimateOf, ForecastAt, LongRunEffect, ResponseAt, SpecificationResults, Windows, specification_grid
from .interventions import FittedTransferFunction, Transfer, TransferFunction, intervention
from .nonparametric import (KernelDensity, KernelRegression, PartiallyLinear, SemiparametricGARCH, kde, kernel_regression,
                            nonparametric_autoregression, partially_linear, semiparametric_garch)
from .count_series import SeriesModel, acd, ach, inar, poisson_autoregression
from .garch_in_mean import garch_in_mean
from .nonlinear_extra import FittedThresholdVAR, bilinear, threshold_var
from .girf import GeneralisedIRF
from .varma import FittedVARMA, varma
from .synthdid import SyntheticDiD, synthetic_did
from .cointegrating_regression import CointegratingRegression, cointegrating_regression, gregory_hansen
from .panel_time_series import PanelMeanGroup, PooledMeanGroup, cce, mean_group, pooled_mean_group
from .diffusion import diffusion
from .estimation.gmm import MinimumDistance, anderson_rubin, anderson_rubin_set, c_test, conditional_lr, conditional_lr_set, minimum_distance, stock_wright, tf_interval
from .simulation import MonteCarlo, MonteCarloResult
from .bootstrap import Bootstrap, BootstrapReport
from .simulation_estimators import SimulationEstimate, efficient_method_of_moments, indirect_inference, simulated_moments
from .staggered import BaconDecomposition, StaggeredDiD, bacon_decomposition, staggered_did
from .dml import DoubleMLSensitivity, FittedDoubleML, dml_sensitivity, double_ml
from .causal_forest import FittedCausalForest, causal_forest
from .shiftshare import FittedShiftShare, shift_share
from .interactive_fe import FittedInteractiveFE, interactive_fe
from .clogit import FittedConditionalLogit, choice_logit, conditional_logit
from .clogit_effects import ConditionalLogitEffects, clogit_effects
from .nested_logit import FittedNestedLogit, nested_logit
from .mixed_logit import FittedMixedLogit, mixed_logit
from .choice_margins import choice_margins
from .iia import hausman_mcfadden
from .survival import (CoxSurvivalCurves, FittedCoxPH, FittedCumulativeIncidence, FittedKaplanMeier, cox_ph, cox_survival_curves,
                       cumulative_incidence, kaplan_meier)
from .parametric_survival import DurationCurves, FittedDurationModel, duration_model
from .projections import FittedLocalProjection, LocalProjection
from .smooth_lp import FittedSmoothLocalProjection
from .fci import Partitions, global_index, partitions
from .quantile_risk import AtRisk, at_risk
from .risk_scenarios import ScenarioDensity
from .fan_charts import FanChart, TwoPieceNormal, fan_chart
from .var import FEVD, IRF, VAR, Cholesky, FittedVAR, LongRun, Restricted, SignRestrictions
from .vecm import VECM, FittedVECM, JohansenResult, johansen
from .output import Figure, Table, show
from .data.coerce import as_dataset
from .selection import as_selection, fit_each, test_each
from .figures import coefficient_figure, figure_defaults, heatmap_figure, house_style, set_figure_defaults, set_house_style, surface_figure
from .saved import SavedResult, load_result, save_result
from .stats import TestResult, binary_scores, compare, forecast_accuracy, model_confidence_set, spa
from .stats.signals import (ClassificationTable, EarlyWarning, ROCAnalysis, ThresholdChoice, choose_threshold, classification_table, early_warning,
                            event_windows, roc_analysis, roc_compare, roc_test)
from .policy_rules import PolicyRules, policy_rules
from .plugins import PluginInfo, plugin_table, registry
from .inspection import capabilities, inspect_project
from .selection import Results, Selection
from . import toolkit

# bundled reference plugins (they register their methods, variances and tests on import)
from .ext.arch import APARCH, EGARCH, FIGARCH, TARCH
from .ext.linearmodels import IVGMM, LIML, Between, FamaMacBeth, FirstDifference, FixedEffects, RandomEffects
from .ext.sklearn import (Bagging, DecisionTree, ElasticNet, ExtraTrees, FittedLearner, GradientBoosting, Lasso, NearestNeighbours, NeuralNetwork,
                          PLS, RandomForest, Ridge, SupportVectorMachine)
from .ext.classifiers import (DecisionTreeClassifier, ExtraTreesClassifier, FittedClassifier, GradientBoostingClassifier,
                              NearestNeighboursClassifier, RandomForestClassifier, SupportVectorClassifier, classification_scores)
from .ext.boosting import LightGBM, LightGBMClassifier, XGBoost, XGBoostClassifier
from .ext.bart import BART, posterior_draws
from .ml_tuning import LearnerTuning, block_bootstrap_splits, block_holdout_splits, tune_learner
from .ml_conformal import ConformalIntervals, conformal
from .ml_explain import ShapValues, shap_values
from .relative_importance import ShapleyR2, shapley_r2
from .inequality import FittedInequality, FittedMobility, inequality, mobility, mobility_indices
from .markov_chains import FittedTransitionMatrix, MarkovChain, rouwenhorst, tauchen, tauchen_hussey, tauchen_var, transition_matrix
from .selection_stability import SelectionStability, selection_stability
from .rounding import RoundingDiagnostics, rounding_diagnostics
from .ext.connectors import register_sdmx_provider  # and the fred://, worldbank:// and sdmx:// readers
from .views import _attach_all, figure_of
from .recessions import recession_series, recessions
from .cycles import CycleDating, concordance, date_cycles
from .feedback import report_problem
from .usage import clear_usage, count_usage, usage_summary

dataset = as_dataset  # pymetrix.dataset(df): a plain DataFrame as a Dataset

_attach_all()  # every result type with views: to_frame(view) and a notebook display (pymetrix.views)
del _attach_all

from .usage import start_from_environment as _count_if_asked

_count_if_asked()  # PYMETRIX_USAGE=1: count usage in Python too (pymetrix.usage; off by default outside the app)
del _count_if_asked

__all__ = [
    "FittedDoubleML", "double_ml", "FittedCausalForest", "causal_forest", "FittedShiftShare", "shift_share", "FittedInteractiveFE", "interactive_fe", "FittedConditionalLogit", "DoubleMLSensitivity", "dml_sensitivity",
    "choice_logit", "conditional_logit", "ConditionalLogitEffects", "clogit_effects",
    "FittedNestedLogit", "nested_logit", "FittedMixedLogit", "mixed_logit", "choice_margins", "hausman_mcfadden", "FittedKaplanMeier", "kaplan_meier", "FittedCoxPH", "cox_ph",
    "NowcastBacktest", "nowcast_backtest", "NowcastTracking", "nowcast_tracking", "RealTimeEstimates", "real_time",
    "QuantileBridge", "FittedQuantileBridge", "QuantileNowcast", "TargetedPredictors", "FittedTargetedPredictors", "select_predictors",
    "weekly_to_monthly", "MixedFrequencyBVAR", "FittedMixedFrequencyBVAR", "SteadyStatePrior", "ComponentBridge", "FittedComponentBridge", "ComponentNowcast",
    "ReleaseCalendar", "VintageTable", "read_vintages", "VintageArchive", "VintageFileError", "read_vintage_file", "RevisionAnalysis", "revision_analysis", "SurveillanceHeatmap", "SurveillanceSpec", "surveillance_heatmap", "PlotData", "plot_data", "plot_kinds",
    "KMeansChoice", "KMeansClusters", "kmeans", "kmeans_k", "apply_tcodes", "read_tcodes", "tcode_transform", "StationarityTable", "stationarity_table", "LearnerRace", "default_learners", "learner_race",
    "NowcastRefresh", "nowcast_refresh",
    "ClassificationTable", "EarlyWarning", "ROCAnalysis", "ThresholdChoice", "choose_threshold", "classification_table", "early_warning", "event_windows",
    "roc_analysis", "roc_compare", "roc_test", "PolicyRules", "policy_rules",
    "CycleDating", "concordance", "date_cycles",
    "ShapleyR2", "shapley_r2", "FittedInequality", "FittedMobility", "inequality", "mobility", "mobility_indices", "FittedTransitionMatrix", "MarkovChain", "rouwenhorst", "tauchen", "tauchen_hussey", "tauchen_var", "transition_matrix",
    "SelectionStability", "selection_stability", "RoundingDiagnostics", "rounding_diagnostics",
    "CoxSurvivalCurves", "cox_survival_curves", "FittedCumulativeIncidence", "cumulative_incidence", "DurationCurves", "FittedDurationModel", "duration_model",
    "VECM", "FittedVECM", "JohansenResult", "johansen", "FEVD", "IRF", "Cholesky", "FittedVAR", "LongRun", "Restricted", "SignRestrictions", "HP", "ARDL", "FittedARDL", "Matrix", "SARIMA", "FittedSARIMA", "Theta", "FittedTheta", "STLForecast", "FittedSTLForecast", "MarkovSwitching", "FittedMarkovSwitching", "MIDAS", "FittedMIDAS", "Bridge", "FittedBridge", "DynamicFactor", "FittedDynamicFactor", "News", "NowcastDensity", "nowcast", "PCA", "FittedPCA", "FactorModel", "FittedFactorModel", "read_eviews", "read_eviews_xml", "read_eviews_sspace", "eviews_series", "priors", "scenarios", "compare_solutions", "ScenarioSet", "PyMetrixError", "DataError", "NotFoundError", "SpecificationError", "PlannedError", "Quantile", "quantile_process", "RobustLS", "Report", "report_templates", "demo", "demos", "Theme", "get_theme", "set_theme", "themes", "get_blas_threads", "set_blas_threads", "get_random_generator", "set_random_generator", "random_generator", "TemporalDisaggregation", "FittedDisaggregation", "aggregation_matrix", "reconcile", "Reconciliation", "reconcile_paths", "shrinkage_covariance", "JointDisaggregation", "FittedJointDisaggregation", "Constraints", "Paths", "PathAggregation", "aggregate_paths", "decompose_revision", "ReverseStress", "reverse_stress", "FeedbackIteration", "iterate_feedback", "TailModelEvaluation", "evaluate_tail_models", "JointTailFrequencies", "joint_tail_frequencies", "DisaggregationAverage", "average_disaggregations", "DisaggregationStudy", "PathSensitivity", "Scarcity", "disaggregation_metrics", "indicator_overlap", "pseudo_disaggregation", "rebase", "splice", "link_factor", "deflate", "implicit_deflator", "price_index", "price_update_weights", "quantity_index", "chain_link", "contributions_to_growth", "with_index", "with_chain_linked", "with_contributions", "register_sdmx_provider", "Backtest", "ForecastRound", "ForecastStore", "backtest", "backtest_figure", "combine_forecasts", "diebold_mariano", "forecast_confidence_set", "FanChart", "TwoPieceNormal", "fan_chart", "ExponentialSmoothing", "FittedExponentialSmoothing", "BMA", "FittedBMA", "ThresholdAR", "FittedThresholdAR", "terasvirta", "Bagging", "ElasticNet", "FittedLearner", "GradientBoosting", "Lasso", "NearestNeighbours", "NeuralNetwork", "RandomForest", "Ridge", "LightGBM", "XGBoost", "DecisionTree", "ExtraTrees", "SupportVectorMachine", "DecisionTreeClassifier", "RandomForestClassifier", "ExtraTreesClassifier", "GradientBoostingClassifier", "NearestNeighboursClassifier", "SupportVectorClassifier", "LightGBMClassifier", "XGBoostClassifier", "FittedClassifier", "classification_scores", "tune_learner", "LearnerTuning", "shap_values", "ShapValues", "conformal", "ConformalIntervals", "STL", "Classical", "BaxterKing", "ChristianoFitzgerald", "Hamilton", "MovingAverage", "PLS", "BART", "posterior_draws", "block_bootstrap_splits", "block_holdout_splits", "BayesQuantile",
    "APARCH", "ARMA", "EGARCH", "FIGARCH", "TARCH", "GARCH", "IVGMM", "LIML", "FixedEffects", "RandomEffects", "Between", "FirstDifference", "FamaMacBeth", "IV", "GMM", "MomentGMM", "FittedGMM", "ML", "OLS", "ols", "bai_perron", "StructuralBreaks", "did", "DiD", "event_study", "EventStudy", "rdd", "RDD", "treatment_effect", "TreatmentEffect", "synthetic_control", "SyntheticControl", "Heckman", "Multinomial", "NegativeBinomial", "PanelNegativeBinomial", "PanelPoisson", "OrderedLogit", "OrderedProbit", "CLogLog", "OrderedCLogLog", "Tobit", "ZeroInflatedPoisson", "marginal_effects", "predictive_margins", "VAR", "Bounds", "Adjustment", "Bayes", "Cluster",
    "as_dataset", "dataset", "as_selection", "fit_each", "test_each", "CodeList", "Dataset", "DatasetMeta", "Sample", "Draws", "EntityAxis", "Equation", "Figure", "figure_of", "coefficient_figure", "heatmap_figure", "surface_figure", "house_style", "set_house_style", "figure_defaults", "set_figure_defaults", "recessions", "recession_series", "FittedEquation", "SavedResult", "load_result", "save_result", "Fallback", "GaussSeidel", "Logit", "Measure", "Model", "ModelCheck", "ModelError", "ModelSystem", "Parameter", "ParameterSet", "StateSpaceSystem",
    "Newton", "Param", "PerfectForesight", "FirstOrder", "PointEstimate", "Poisson", "Prices", "Probit",
    "Provenance", "Role", "RollingFit", "Scenario", "Solution", "StateSpace", "FittedStateSpace", "UnobservedComponents", "LocalProjection", "FittedLocalProjection", "FittedSmoothLocalProjection", "SmoothTransitionAR", "FittedSmoothTransitionAR", "ProxySVAR", "TVPVAR", "FittedTVPVAR", "BVARSV", "FittedBVARSV", "FittedFAVAR", "favar", "MSVAR", "FittedMSVAR", "FittedQuantileVAR", "QuantileVAR", "SpatialModel", "knn_weights", "spatial_diagnostics", "spatial_regression", "CrossSpectrum", "FittedARFIMA", "Spectrum", "arfima", "cross_spectrum", "gph", "local_whittle", "periodogram", "spectrum", "AB", "StructuralEstimate", "MaxShare", "HeteroskedasticitySVAR", "CochraneOrcutt", "PraisWinsten", "MultiplicativeHeteroskedasticity", "StochasticFrontier", "j_test", "vuong", "murphy_topel", "cox_test", "omitted_variables", "GetsSelection", "IndicatorSaturation", "gets", "isat", "specification_grid", "SpecificationResults", "Windows", "EstimateOf", "ResponseAt", "LongRunEffect", "ForecastAt", "FittedTransferFunction", "Transfer", "TransferFunction", "intervention", "KernelDensity", "KernelRegression", "PartiallyLinear", "SemiparametricGARCH", "kde", "kernel_regression", "nonparametric_autoregression", "partially_linear", "semiparametric_garch", "SeriesModel", "acd", "ach", "inar", "poisson_autoregression", "garch_in_mean", "FittedThresholdVAR", "bilinear", "threshold_var", "FittedVARMA", "varma", "SyntheticDiD", "synthetic_did", "CointegratingRegression", "cointegrating_regression", "gregory_hansen", "PanelMeanGroup", "PooledMeanGroup", "cce", "mean_group", "pooled_mean_group", "diffusion", "MonteCarlo", "MonteCarloResult", "Bootstrap", "BootstrapReport", "SimulationEstimate", "MinimumDistance", "minimum_distance", "c_test", "anderson_rubin", "anderson_rubin_set", "conditional_lr", "conditional_lr_set", "tf_interval", "stock_wright", "indirect_inference", "simulated_moments", "efficient_method_of_moments", "staggered_did", "StaggeredDiD", "bacon_decomposition", "BaconDecomposition", "at_risk", "AtRisk", "partitions", "global_index", "Partitions", "Status", "System", "FittedSystem", "SUR", "ThreeSLS", "FIML", "TwoSLS", "SystemOLS", "Minnesota", "NormalWishart", "GLP", "FittedBVAR", "Table", "GeneralisedIRF", "ScenarioDensity",
    "Selection", "PluginInfo", "toolkit", "show", "Results", "TestResult", "TimeAxis", "plugin_table", "registry", "capabilities", "inspect_project", "Variable", "Vintage", "compare", "forecast_accuracy", "model_confidence_set", "spa", "binary_scores", "report_problem", "usage_summary", "clear_usage", "count_usage", "__version__",
]


# the finance plugin's names, when it is installed (pip install "pymetrix[finance]"): from pymetrix import value_at_risk.
# Not FactorModel: pymetrix.FactorModel is the core's factor analysis (pymetrix.factors), and the plugin's CAPM and
# Fama-French factor model is pymetrix_finance.FactorModel (docs/design/beta-plan.md, decision 16)
_FINANCE = ('AbnormalReturns', 'BlackLittermanPosterior', 'CDSCurve', 'FittedCopula', 'FittedDCCCopula', 'FittedDNS', 'FittedHAR', 'FittedMGARCH', 'FittedTVCopula', 'FittedVine', 'FittedVolSurface', 'MertonModel', 'OptionValuation', 'Performance', 'Portfolio', 'RiskContributions', 'RiskForecast', 'StrategyBacktest', 'VolatilitySmile', 'YieldCurve', 'abnormal_returns', 'backtest_strategy', 'black_litterman', 'bond_measures', 'cds_curve', 'compare_copulas', 'copula', 'dcc_copula', 'dynamic_nelson_siegel', 'factor_model', 'har', 'heston_price', 'implied_volatility', 'merton', 'merton_point', 'mgarch', 'optimize_portfolio', 'option_price', 'performance', 'realized_measures', 'returns', 'risk_contributions', 'risk_parity_weights', 'tv_copula', 'value_at_risk', 'vine_copula', 'vol_surface', 'yield_curve')


_SEASONAL = ("TramoSeats", "X13")  # the pymetrix-seasonal plugin's methods: X-13ARIMA-SEATS and TRAMO-SEATS

# the pymetrix-macro plugin's names (the DSGE layer; to install it: _macro.INSTALL): from pymetrix import read_mod. Where
# it is installed they are in __all__, so their classes keep their pymetrix:Name type names in saved projects
# (codec.type_name) and "from pymetrix import *" gives them; without it, asking for one says how to install it
from ._macro import NAMES as _MACRO, installed as _macro_installed  # noqa: E402

if _macro_installed():
    __all__ += [n for n in _MACRO if n not in __all__]
del _macro_installed


def __getattr__(name: str):
    if name in _MACRO:
        from . import _macro

        value = _macro.name_in(_MACRO, "pymetrix", name)
        globals()[name] = value
        return value
    if name in _SEASONAL:
        try:
            import pymetrix_seasonal
        except ImportError:
            raise AttributeError(f'pymetrix.{name} is in the seasonal-adjustment plugin: pip install "pymetrix-seasonal[jdemetra]"') from None
        return getattr(pymetrix_seasonal, name)
    if name in _FINANCE:
        try:
            import pymetrix_finance
        except ImportError:
            raise AttributeError(f'pymetrix.{name} is in the finance plugin: pip install "pymetrix[finance]"') from None
        return getattr(pymetrix_finance, name)
    raise AttributeError(f"module 'pymetrix' has no attribute {name!r}")
