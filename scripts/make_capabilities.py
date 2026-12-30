"""Build the capabilities matrix (docs/reference/capabilities.md, .csv and .json) from the code itself.

    python scripts/make_capabilities.py              # into docs/reference
    python scripts/make_capabilities.py <folder>     # elsewhere

One row per functional group: a basic, a mid-level and a cutting-edge example, the number of functions in the group
and the number of the app's menu dialogs, counted from the code (a test fails when the files fall behind it):

- the **functions** are the public API's functions and the classes a user sets up or fits, each counted once:
  the names in ``pymetrix.__all__``, the settings classes registered in the plugin registries but not exported (the
  diagnostic tests, X-13 and TRAMO-SEATS), and the public names of the first-party plugins (``PLUGINS``). Left out:
  what calls return (``Fitted*`` classes, and any class a public call is annotated to return, unless ``KEEP`` says it
  is also built by hand; ``RESULTS`` lists results the annotations miss), exceptions and warnings, modules and
  constants, and ``NOT_COUNTED`` (data records, session settings, plugin plumbing), each with its reason. Methods of
  fitted results (``.irf``, ``.forecast``, ``.test``) are not counted separately.
- the **dialogs** are the commands in the app's menus (``COMMANDS`` with a menu path), the first-party plugins' too.

Each function goes to the group whose ``names`` list it, else to the group with the longest matching module prefix in
``modules``; each dialog to the group whose ``commands`` list its id. The three examples a row shows are editorial
(``Group.examples``). tests/test_capabilities.py fails when the files differ from what this writes, when a function or
dialog lands in no group or in two, and when an example names nothing in the API or a help topic that does not exist.
Run it with the first-party plugins installed (as CI does).
"""

from __future__ import annotations

import csv
import importlib
import inspect
import io
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# the first-party plugins whose public names count, and the plugin names their registrations carry
PLUGINS = ("pymetrix_finance", "pymetrix_eviews", "pymetrix_r", "pymetrix_seasonal", "pymetrix_ha", "pymetrix_timeseriesdesk",
           "pymetrix_labbook", "pymetrix_guide", "pymetrix_assistant", "pymetrix_text", "pymetrix_official_stats",
           "pymetrix_fiscal", "pymetrix_mixedfreq")
# ... and the plugins bundled in pymetrix itself (pymetrix.ext), which register when their library is installed
BUNDLED = ("pymetrix-arch", "pymetrix-linearmodels", "pymetrix-sklearn", "pymetrix-lightgbm", "pymetrix-xgboost",
           "pymetrix-connectors")
FIRST_PARTY = ("pymetrix", "pymetrix-macro", *BUNDLED, *(p.replace("_", "-") for p in PLUGINS))  # pymetrix-macro: the DSGE layer, counted as pymetrix's
# what the counts depend on beyond the core install: without one of these, the matrix comes out smaller
NEEDS = ("arch", "linearmodels", "sklearn", "lightgbm", "xgboost", "sequence_jacobian", "pymetrix_macro", *PLUGINS)
# the plugin registries whose classes are settings a user chooses (as scripts/make_api_reference.py lists them)
SETTINGS_GROUPS = ("methods", "variances", "systems", "models", "tests", "filters", "seasonal", "solvers")

# classes a public call returns that a user also builds by hand: counted
KEEP = ("Model", "Matrix", "Sample", "Regime", "Report", "ReleaseCalendar", "MinimumDistance", "MeasurementMap")
# results the return annotations do not show: not counted
RESULTS = ("Solution", "StructuralEstimate", "BootstrapReport", "ModelCheck", "StateSpaceSystem", "PointEstimate",
           "pymetrix_ha.HADecomposition", "pymetrix_ha.HALinear", "pymetrix_ha.HASteadyState",
           "pymetrix_ha.HATransition", "pymetrix_eviews.TranslationReport", "pymetrix_text.ComplexityResult",
           "pymetrix_text.ConceptualComplexityResult", "pymetrix_text.SimilarityResult", "pymetrix_text.ToneResult",
           "pymetrix_text.TextMeasures")
# public names that are not analytical functions, with the reason
_RECORD = "a data or metadata record"
_SESSION = "session setting"
_PLUMBING = "plugin plumbing"
NOT_COUNTED: dict[str, str] = {
    **dict.fromkeys(("Adjustment", "DatasetMeta", "Measure", "Prices", "Role", "Status", "Variable", "Vintage",
                     "Provenance", "Param", "Parameter", "ParameterSet", "CodeList", "EntityAxis", "TimeAxis",
                     "pymetrix_text.Document"), _RECORD),
    **dict.fromkeys(("get_random_generator", "set_random_generator", "random_generator", "get_blas_threads",
                     "set_blas_threads", "get_theme", "set_theme", "themes", "show"), _SESSION),
    **dict.fromkeys(("plugin_table", "registry", "PluginInfo", "capabilities", "inspect_project",
                     *(f"{p}.register" for p in PLUGINS if p != "pymetrix_finance")), _PLUMBING),
    "demo": "demo projects", "demos": "demo projects",
    "pymetrix_assistant.serve": "the MCP server that gives agents the app's calls (an interface, not a function)",
    **dict.fromkeys(("pymetrix_guide.case_studies", "pymetrix_guide.course_folders", "pymetrix_guide.load_courses",
                     "pymetrix_guide.IntroPage", "pymetrix_guide.Step", "pymetrix_guide.build_command",
                     "pymetrix_guide.check_case_study", "pymetrix_guide.parse", "pymetrix_guide.read",
                     "pymetrix_guide.parse_check", "pymetrix_guide.walkthroughs"),
                    "course material (the guide plugin's case studies and How do I walkthroughs)"),
}


@dataclass(frozen=True)
class Example:
    label: str  # what it does, as an economist would say it
    name: str  # the API name it is (``Dataset.as_of`` for a method; ``pymetrix_finance.mgarch`` for a plugin's)
    link: str  # a help topic (``topic:<id>``) or a docs page, relative to docs/reference/


@dataclass(frozen=True)
class Group:
    title: str
    modules: tuple[str, ...] = ()  # module prefixes (``pymetrix.var``; ``pymetrix_finance``)
    names: tuple[str, ...] = ()  # names placed here whatever their module
    commands: tuple[str, ...] = ()  # dialog ids
    examples: tuple[Example, ...] = ()  # basic, mid-level, cutting edge


GROUPS: dict[str, Group] = {
    "data": Group(
        "Data & connectors",
        modules=("pymetrix.data", "pymetrix.selection", "pymetrix.vintages", "pymetrix.vintage_files", "pymetrix.release_calendar",
                 "pymetrix.recessions", "pymetrix.rounding", "pymetrix.ext.connectors", "pymetrix.matrix", "pymetrix.models.eviews",
                 "pymetrix_timeseriesdesk", "pymetrix_eviews.bundle"),
        names=("read_tcodes", "pymetrix_r.read_dta"),
        commands=("AddToDataset", "AddSeriesFrom", "AggregateEntities", "BalancePanel", "CheckData", "Correlations",
                  "DescriptiveStatistics", "RoundingCheck", "NewSample", "Slice", "PanelStatistics", "ToWide", "PivotTable",
                  "PlotSeries", "SelectSeries", "SetSample", "ToLong", "LoadData", "LoadExample", "LoadFromConnector",
                  "NewDataset", "ImportEViews", "DataAsOf", "ReadVintages", "ImportVintages", "AnalyseRevisions",
                  "ReleaseCalendarFromTable", "EnterMatrix", "DefineMatrix", "MatrixFrom"),
        examples=(Example("Load CSV, Excel, Parquet, FRED, World Bank or SDMX data", "Dataset", "topic:data-connectors"),
                  Example("Real-time vintages from ALFRED", "read_vintages", "topic:real-time-data"),
                  Example("Pseudo-real-time data: the dataset as known on a day", "Dataset.as_of",
                          "topic:real-time-data"))),
    "transform": Group(
        "Transformations & seasonal adjustment",
        modules=("pymetrix.filters", "pymetrix.seasonal", "pymetrix_seasonal", "pymetrix.aggregation", "pymetrix.disaggregation", "pymetrix.indexnumbers",
                 "pymetrix.reconciliation", "pymetrix.constraints", "pymetrix.paths", "pymetrix.path_aggregation", "pymetrix.disaggregation_study", "pymetrix.disaggregation_average", "pymetrix.disaggregation_joint", "pymetrix.nowcast_weekly", "pymetrix.tcodes", "pymetrix.real_time_study"),
        commands=("ApplyTransformCodes", "CalendarRegressors", "ConvertFrequency",
                  "GenerateSeries", "Filter", "Reconcile", "SeasonalAdjust", "Disaggregate", "WeeklyToMonthly",
                  "IndexNumbers", "RealTimeGaps"),
        examples=(Example("Hodrick-Prescott filter", "HP", "topic:trend-cycle-filters"),
                  Example("X-13ARIMA-SEATS seasonal adjustment", "X13", "topic:seasonal-adjustment"),
                  Example("Hamilton (2018) regression filter", "Hamilton", "topic:trend-cycle-filters"))),
    "single": Group(
        "Single equations & tests",
        modules=("pymetrix.estimation", "pymetrix.stats", "pymetrix.gets", "pymetrix.sensitivity",
                 "pymetrix.bootstrap", "pymetrix.simulation", "pymetrix.nonparametric", "pymetrix.relative_importance",
                 "pymetrix.selection_stability", "pymetrix.inequality"),
        names=("NeuralNetwork (test)",),
        commands=("FitEquation", "FitEach", "EquationLagSearch", "BootstrapIntervals", "CoefficientPlot", "FitRolling",
                  "GeneralToSpecific", "SaturateIndicators", "QuantileProcessPlot", "SpecificationSensitivity",
                  "FitKernelDensity", "FitKernelRegression", "RunTest", "TestEach", "Hausman", "NonNestedTest",
                  "OmittedVariablesTest", "FindBreaks", "ShapleyDecomposition", "LassoStability",
                  "MeasureInequality", "MeasureMobility"),
        examples=(Example("OLS with robust and clustered standard errors", "OLS", "topic:least-squares"),
                  Example("Multiple structural breaks (Bai-Perron)", "bai_perron", "topic:diagnostic-tests"),
                  Example("Indicator saturation for outliers and breaks", "isat", "topic:general-to-specific"))),
    "iv": Group(
        "Systems, IV & GMM",
        modules=("pymetrix.estimation.gmm", "pymetrix.systems", "pymetrix.simulation_estimators"),
        names=("IV", "IVGMM", "LIML", "FirstStage", "HansenJ", "Sargan", "Endogeneity"),
        commands=("FitSystem", "InstrumentTests"),
        examples=(Example("Two-stage least squares", "IV", "topic:instrumental-variables"),
                  Example("Efficient two-step GMM", "GMM", "topic:instrumental-variables"),
                  Example("Weak-instrument-robust Anderson-Rubin confidence sets", "anderson_rubin_set",
                          "topic:instrumental-variables"))),
    "micro": Group(
        "Panels & microeconometrics",
        modules=("pymetrix.estimation.families", "pymetrix.estimation.limited", "pymetrix.estimation.margins",
                 "pymetrix.estimation.dynpanel", "pymetrix.ext.linearmodels", "pymetrix.clogit",
                 "pymetrix.clogit_effects", "pymetrix.choice_margins", "pymetrix.mixed_logit", "pymetrix.nested_logit",
                 "pymetrix.iia", "pymetrix.survival", "pymetrix.parametric_survival", "pymetrix.panel_time_series",
                 "pymetrix.interactive_fe", "pymetrix.spatial", "pymetrix.stats.panel_tests",
                 "pymetrix.stats.panel_cointegration"),
        names=("StochasticFrontier",),
        commands=("FitChoiceLogit", "IIATest", "ChoiceMargins", "FitCumulativeIncidence", "FitConditionalLogit",
                  "FitCoxPH", "CoxCurves", "FitInteractiveFE", "FitKaplanMeier", "Margins",
                  "FitMixedLogit", "FitNestedLogit", "FitPanelMeanGroup", "FitDurationModel"),
        examples=(Example("Probit and logit with marginal effects", "Probit", "topic:margins"),
                  Example("Arellano-Bond dynamic panel GMM", "ArellanoBond", "topic:dynamic-panels"),
                  Example("Interactive fixed effects (Bai 2009)", "interactive_fe", "topic:interactive-fixed-effects"))),
    "causal": Group(
        "Causal inference & treatment effects",
        modules=("pymetrix.treatment", "pymetrix.staggered", "pymetrix.synthdid", "pymetrix.shiftshare"),
        commands=("BaconDecompose", "DifferenceInDifferences", "FitEventStudy", "PropensityWeighting",
                  "RegressionDiscontinuity", "ShiftShareIV", "FitStaggeredDiD", "FitSyntheticDiD",
                  "FitSyntheticControl"),
        examples=(Example("Difference-in-differences", "did", "topic:treatment-effects"),
                  Example("Synthetic control", "synthetic_control", "topic:treatment-effects"),
                  Example("Synthetic difference-in-differences", "synthetic_did", "topic:synthetic-did"))),
    "ts": Group(
        "Time series: ARIMA, volatility, state space, local projections",
        modules=("pymetrix.arima", "pymetrix.ets", "pymetrix.estimation.timeseries", "pymetrix.ext.arch",
                 "pymetrix.garch_in_mean", "pymetrix.statespace", "pymetrix.markov", "pymetrix.smooth_transition",
                 "pymetrix.nonlinear", "pymetrix.count_series", "pymetrix.spectral", "pymetrix.ardl",
                 "pymetrix.cointegrating_regression", "pymetrix.interventions", "pymetrix.stats.data_tests",
                 "pymetrix.stats.unit_root_extra", "pymetrix.diffusion", "pymetrix.projections", "pymetrix.smooth_lp",
                 "pymetrix.cycles", "pymetrix.stationarity", "pymetrix.markov_chains"),
        names=("nonparametric_autoregression", "semiparametric_garch", "bilinear"),
        commands=("FitARDL", "SelectOrder", "FitBilinear", "FitCointegratingRegression", "FitExponentialSmoothing",
                  "FitLocalProjection", "LongMemory", "FitMarkovSwitching", "FitSTLForecast", "FitSARIMA",
                  "FitSmoothTransitionAR", "FitStateSpace", "FitTheta", "FitThresholdAR", "FitTransferFunction",
                  "FitUnobservedComponents", "Correlogram", "CrossCorrelogram", "GregoryHansenTest",
                  "SpectralAnalysis", "DateBusinessCycles", "UnitRootTable", "FitTransitionMatrix", "DiscretiseAR"),
        examples=(Example("Seasonal ARIMA", "SARIMA", "../guide.md#seasonal-arima-the-theta-method-and-stl-forecasting"),
                  Example("GARCH volatility models", "GARCH", "topic:garch"),
                  Example("Smooth local projections and LP-IV", "LocalProjection", "topic:local-projections"))),
    "var": Group(
        "VARs & structural identification",
        modules=("pymetrix.var", "pymetrix.vecm", "pymetrix.varma", "pymetrix.structural",
                 "pymetrix.identification_extra", "pymetrix.proxy", "pymetrix.girf", "pymetrix.favar",
                 "pymetrix.ms_var", "pymetrix.quantile_var", "pymetrix.var_conditions", "pymetrix.stats.var_tests",
                 "pymetrix.nonlinear_extra"),
        names=("threshold_var", "EngleGranger", "PhillipsOuliaris"),
        commands=("FitFAVAR", "GeneralisedImpulseResponses", "HistoricalDecomposition", "ImpulseResponse", "FitMSVAR",
                  "FitPanelVAR", "ProxySVARCommand", "FitQuantileVAR", "IdentifyStructuralVAR", "FitThresholdVAR",
                  "VARLagOrder", "FitVAR", "FitVARMA", "FitVECM", "VarianceDecomposition", "Johansen",
                  "ThresholdLinearityTest", "VECMRestrictionTest"),
        examples=(Example("VAR with impulse responses and variance decompositions", "VAR", "topic:var"),
                  Example("Johansen cointegration and VECMs", "VECM", "topic:cointegration"),
                  Example("Sign-restricted SVAR with narrative restrictions", "SignRestrictions",
                          "topic:structural-var"))),
    "bayes": Group(
        "Bayesian methods",
        modules=("pymetrix.bvar", "pymetrix.bvar_hierarchical", "pymetrix.bvar_sv", "pymetrix.tvpvar", "pymetrix.bma"),
        names=("Bayes",),
        commands=("FitBVARSV", "FitBMA", "FitTVPVAR"),
        examples=(Example("Bayesian regression with conjugate priors", "Bayes", "topic:bayesian-equations"),
                  Example("Minnesota-prior Bayesian VAR", "Minnesota", "topic:bayesian-var"),
                  Example("Hierarchical BVAR prior (Giannone, Lenza and Primiceri 2015)", "GLP",
                          "topic:bayesian-var"))),
    "forecast": Group(
        "Forecasting & forecast evaluation",
        modules=("pymetrix.forecasting", "pymetrix.stats.evaluation", "pymetrix.stats.forecast", "pymetrix.stats.signals",
                 "pymetrix.quantile_risk", "pymetrix.fan_charts", "pymetrix.fci",
                 "pymetrix.risk_scenarios", "pymetrix.reverse_stress",
                 "pymetrix.tail_evaluation", "pymetrix.revision_decomposition"),
        commands=("AdjustRound", "RunBacktest", "CombineForecasts", "CompareBacktests",
                  "CompareManyForecasts", "CompareRounds", "ConditionalForecast", "Forecast", "MakeFanChart", "MakeRound", "RoundRevisions", "SaveRound", "ScoreRound",
                  "SuperiorPredictiveAbility", "FitAtRisk", "BacktestAtRisk", "QuantileHitTests", "EvaluateEarlyWarning", "PlotBacktests",
                  "EvaluateProbabilityForecasts", "DensityCalibration", "BuildPartitions", "BuildGlobalIndex",
                  "AtRiskScenarios", "BenchmarkAtRisk"),
        examples=(Example("Forecast accuracy (RMSE, MAE, bias)", "forecast_accuracy", "topic:forecast-workflow"),
                  Example("Diebold-Mariano test of equal accuracy", "diebold_mariano", "topic:forecast-workflow"),
                  Example("Growth, inflation or unemployment at risk: quantile projections with skewed-t densities",
                          "at_risk", "topic:at-risk"))),
    "nowcast": Group(
        "Nowcasting & mixed frequency",
        modules=("pymetrix.nowcast", "pymetrix.nowcast_backtest", "pymetrix.nowcast_components",
                 "pymetrix.nowcast_quantile", "pymetrix.nowcast_refresh", "pymetrix.nowcast_targeted",
                 "pymetrix.nowcast_tracking", "pymetrix.midas", "pymetrix.mfbvar", "pymetrix.heatmap"),
        commands=("FitBridge", "CombineNowcasts", "FitComponentBridge", "NowcastComponents", "FitDynamicFactor",
                  "FillEdge", "FitMIDAS", "FitMixedFrequencyBVAR", "BacktestNowcasts", "FitQuantileBridge",
                  "NowcastQuantiles", "RaggedEdge", "RealignEdge", "FitTargetedPredictors", "TrackNowcast", "NowcastBands",
                  "MakeSurveillanceHeatmap"),
        examples=(Example("Bridge equations", "Bridge", "topic:nowcasting-models"),
                  Example("Dynamic factor nowcasts with news decompositions", "DynamicFactor", "topic:nowcasting"),
                  Example("Targeted-predictor factor nowcasts", "TargetedPredictors", "topic:nowcasting-models"))),
    "dsge": Group(
        "DSGE & model solution",
        modules=("pymetrix_macro.linear", "pymetrix_macro.perturbation", "pymetrix_macro.third_order",
                 "pymetrix_macro.occbin", "pymetrix_macro.occbin_filter", "pymetrix_macro.particle",
                 "pymetrix_macro.regimes", "pymetrix_macro.bayes", "pymetrix_macro.sensitivity",
                 "pymetrix_macro.dynare", "pymetrix_macro.iris", "pymetrix_macro.inspection", "pymetrix_macro.measurement", "pymetrix_ha",
                 "pymetrix_macro.estimation", "pymetrix_macro.dsge_var"),
        names=("FirstOrder",),
        commands=("EstimateDSGEVAR", "EstimateModel", "ForecastModel", "HeterogeneousAgentModel", "CheckIdentification",
                  "ImportDynare", "ImportIris", "ModelImpulseResponses", "KalmanFilter", "RunMCMC",
                  "OccBinFilterCommand", "OccasionallyBinding", "SolveRationalExpectations", "SolveSecondOrder", "RunSMC",
                  "ShockDecomposition", "MapStability", "StateSpaceForm", "LoadTemplate", "DataContributions"),
        examples=(Example("First-order solution of a Dynare model", "FirstOrder", "topic:dynare-files"),
                  Example("Bayesian estimation: Metropolis-Hastings, SMC or NUTS", "Posterior",
                          "topic:likelihood-gradient"),
                  Example("Estimation through the OccBin filter (occasionally binding constraints)", "occbin_filter",
                          "topic:forward-looking-models"))),
    "large": Group(
        "Large models & policy simulation",
        modules=("pymetrix.models.model", "pymetrix.models.solvers", "pymetrix.models.system",
                 "pymetrix.models.scenario", "pymetrix_macro.control", "pymetrix_macro.policy", "pymetrix_macro.sweeps",
                 "pymetrix.scenario_sets", "pymetrix_macro.source", "pymetrix.models.source_check", "pymetrix_macro.writers",
                 "pymetrix_macro.links", "pymetrix.models.solution", "pymetrix.policy_rules",
                 "pymetrix.models.model_plan", "pymetrix.models.innovations"),
        names=("read_eviews_xml", "read_eviews_sspace"),
        commands=("AddFactors", "Calibrate", "CheckModel", "CompareScenarios", "DefineEquation", "ExportModel",
                  "ImportEViewsStateSpace", "ImportFRBUS", "OptimalControlCommand", "SolveOptimalPolicy",
                  "OptimalSimpleRule", "ParameterSweep", "DefineModel", "SolveModel", "PolicyRuleBenchmarks"),
        examples=(Example("Solve a backward-looking model (Gauss-Seidel)", "GaussSeidel",
                          "topic:howto-solve-a-large-backward-looking-model"),
                  Example("Forward-looking models solved by stacked-time Newton", "PerfectForesight",
                          "topic:forward-looking-models"),
                  Example("Optimal policy under commitment and discretion", "optimal_policy", "topic:model-solution"))),
    "ml": Group(
        "Machine learning",
        modules=("pymetrix.ext.sklearn", "pymetrix.ext.classifiers", "pymetrix.ext.boosting", "pymetrix.ml_conformal", "pymetrix.ml_explain",
                 "pymetrix.ml_tuning", "pymetrix.ext.bart", "pymetrix.learner_race", "pymetrix.clusters", "pymetrix.factors", "pymetrix.dml", "pymetrix.causal_forest"),
        commands=("FitCausalForest", "DoubleMLSensitivityAnalysis", "DoubleMachineLearning", "ConformalForecast",
                  "FitFactorModel", "FitKMeans", "ChooseKMeansClusters", "FitPCA", "ExplainLearner", "TuneLearner",
                  "RaceLearners"),
        examples=(Example("Lasso", "Lasso", "../features.md#machine-learning"),
                  Example("Gradient boosting (XGBoost)", "XGBoost", "../features.md#machine-learning"),
                  Example("Double machine learning", "double_ml", "topic:double-ml"))),
    "finance": Group(
        "Finance (plugin)",
        modules=("pymetrix_finance",),
        commands=("BlackLitterman", "BondMeasures", "BootstrapCDS", "CompareCopulas", "CopulaPortfolioVaR", "FitCopula",
                  "FitDCCCopula", "FitDynamicNelsonSiegel", "StudyEvents", "FactorRegression", "FitHAR",
                  "HestonOptionPrice", "ImpliedVolatility", "MertonPoint", "MertonDistance", "FitMGARCH", "PriceOption",
                  "MeasurePerformance", "OptimizePortfolio", "RealizedVolatility", "Returns", "DecomposeRisk",
                  "BacktestStrategy", "FitTVCopula", "ValueAtRisk", "FitVineCopula", "FitVolSurface", "FitYieldCurve"),
        examples=(Example("Value at risk with backtests", "pymetrix_finance.value_at_risk", "../features.md#finance-plugin"),
                  Example("Multivariate GARCH (DCC)", "pymetrix_finance.mgarch", "../features.md#finance-plugin"),
                  Example("Vine copulas", "pymetrix_finance.vine_copula", "../features.md#finance-plugin"))),
    "fiscal": Group(
        "Fiscal (plugin)",
        modules=("pymetrix_fiscal",),
        commands=("CyclicallyAdjustedBalance", "DebtHistory", "DebtProfileDialog", "DebtStressTests", "DebtSustainability"),
        examples=(Example("Debt dynamics: the change in the debt ratio decomposed", "pymetrix_fiscal.DSA",
                          "topic:debt-sustainability"),
                  Example("Cyclically adjusted and structural balances", "pymetrix_fiscal.cyclically_adjusted_balance",
                          "topic:cyclically-adjusted-balance"),
                  Example("Stress tests: shocks to growth, interest rates and the primary balance", "pymetrix_fiscal.Shock",
                          "topic:debt-sustainability"))),
    "official": Group(
        "Official statistics (plugin)",
        modules=("pymetrix_official_stats",),
        commands=("CompilePriceIndex", "CompareQNARounds", "CompileQNA", "DefineQNARound", "LinkPriceIndices",
                  "ReadClassification", "ReadWeights", "SetQualityAdjustment", "WriteSdmx"),
        examples=(Example("Elementary price indices (Jevons, Dutot, Carli)", "pymetrix_official_stats.elementary_index",
                          "topic:price-index-compilation"),
                  Example("A consumer price index by Lowe or Young aggregation",
                          "pymetrix_official_stats.price_index", "topic:price-index-compilation"),
                  Example("Quarterly national accounts: benchmarking, chain-linking and revisions triangles",
                          "pymetrix_official_stats.compile_qna", "topic:quarterly-national-accounts"))),
    "text": Group(
        "Text as data (plugin)",
        modules=("pymetrix_text",),
        commands=("CleanCorpus", "LoadCorpus", "LoadExampleCorpus", "PseudonymiseCorpus", "SelectDocuments",
                  "SplitSentences", "TextCompareTopics", "TextComplexity", "TextConceptualComplexity",
                  "TextDocumentTerms", "TextLabelTopics", "TextSimilarity", "TextToSeries", "TextTone", "TextTopicModel",
                  "TextTopicShares"),
        examples=(Example("Dictionary tone of statements, as a time series", "pymetrix_text.tone",
                          "topic:text-tone-and-dictionaries"),
                  Example("Readability and jargon", "pymetrix_text.complexity", "topic:text-complexity"),
                  Example("Topic models (LDA) with coherence and held-out perplexity", "pymetrix_text.TopicModel",
                          "topic:text-topic-models"))),
    "mixedfreq": Group(
        "Mixed-frequency econometrics (plugin, experimental)",
        modules=("pymetrix_mixedfreq",),
        commands=("FitMixedFrequencyRegression", "FitMixedFrequencyECM", "FitAnnualTargetDFM",
                  "FitMultiCountryBVAR"),
        examples=(Example("A quarterly dynamic regression estimated from annual data",
                          "pymetrix_mixedfreq.MixedFrequencyRegression", "topic:mixed-frequency-regression"),
                  Example("Quarterly GDP components never measured quarterly, from a factor model",
                          "pymetrix_mixedfreq.AnnualTargetDFM", "topic:mixed-frequency-regression"),
                  Example("A VAR per country, pooled by an exchangeable prior", "pymetrix_mixedfreq.MultiCountryBVAR",
                          "topic:mixed-frequency-regression"))),
    "report": Group(
        "Reporting, reproducibility & translation",
        modules=("pymetrix.report", "pymetrix.figures", "pymetrix.chart_data", "pymetrix.views", "pymetrix.saved", "pymetrix.output",
                 "pymetrix.feedback", "pymetrix.usage", "pymetrix_labbook",
                 "pymetrix_eviews", "pymetrix_r"),
        names=("pymetrix_eviews.compare_estimates", "pymetrix_eviews.export_program",
               "pymetrix_eviews.save_export_program"),
        commands=("ExportReport", "OpenResult", "TranslateEViewsProgram"),
        examples=(Example("Reports to Excel, Word, HTML or Markdown", "Report", "topic:reports"),
                  Example("EViews programs translated to Python", "pymetrix_eviews.translate_program",
                          "topic:howto-translate-an-eviews-program"),
                  Example("A hash-chained research lab book, verified by replay", "pymetrix_labbook.verify",
                          "../../packages/pymetrix-labbook/README.md"))),
}


# ------------------------------------------------------------------ what is counted


def _load():
    import pymetrix
    import pymetrix.commands.builtin  # the built-in dialogs register themselves
    from pymetrix.plugins import load_all

    load_all()
    return pymetrix


def _returned_names(objects) -> set[str]:
    """The names in the return annotations of these functions and of these classes' public methods."""
    names: set[str] = set()

    def add(fn) -> None:
        try:
            r = inspect.signature(fn).return_annotation
        except (TypeError, ValueError):
            return
        if r is not inspect.Signature.empty:
            names.update(re.findall(r"[A-Za-z_]\w*", r if isinstance(r, str) else getattr(r, "__name__", str(r))))

    for obj in objects:
        if inspect.isclass(obj):
            for attr, value in vars(obj).items():
                if not attr.startswith("_") and callable(getattr(obj, attr, None)) or isinstance(value, (classmethod, staticmethod)):
                    add(getattr(obj, attr))
        elif callable(obj):
            add(obj)
    return names


def public_names() -> dict[str, tuple[object, str]]:
    """Every public name, each object once: key -> (object, where). Keys are the names as written: ``OLS``;
    ``pymetrix_finance.copula`` for a plugin's; ``NeuralNetwork (test)`` where a registered class's name is taken."""
    pymetrix = _load()
    from pymetrix.plugins import registry

    out: dict[str, tuple[object, str]] = {n: (getattr(pymetrix, n), "pymetrix") for n in pymetrix.__all__}
    seen = {id(o) for o, _ in out.values()}
    for group in SETTINGS_GROUPS:
        for entry in registry(group).entries():
            if entry.plugin.name not in FIRST_PARTY or id(entry.obj) in seen:
                continue
            name = entry.obj.__name__
            key = name if name not in out else f"{name} ({group.removesuffix('s')})"
            out[key] = (entry.obj, f"{group} registry ({entry.plugin.name})")
            seen.add(id(entry.obj))
    for plugin in PLUGINS:
        module = importlib.import_module(plugin)
        for n in module.__all__:
            obj = getattr(module, n)
            if id(obj) not in seen:
                out[f"{plugin}.{n}"] = (obj, plugin.replace("_", "-"))
                seen.add(id(obj))
    return out


def classify(names: dict[str, tuple[object, str]]) -> dict[str, str]:
    """Each public name -> "counted" or the reason it is not."""
    from pymetrix.plugins import registry

    returned = _returned_names(o for o, _ in names.values())
    registered = {id(e.obj) for g in SETTINGS_GROUPS for e in registry(g).entries()}
    out = {}
    for key, (obj, _) in names.items():
        short = key.rpartition(".")[2].split(" ")[0]
        if key in NOT_COUNTED:
            out[key] = NOT_COUNTED[key]
        elif inspect.ismodule(obj) or not callable(obj):
            out[key] = "a module or a constant"
        elif inspect.isclass(obj) and issubclass(obj, (BaseException, Warning)):
            out[key] = "an exception or warning"
        elif short.startswith("Fitted") or key in RESULTS or (
                inspect.isclass(obj) and short in returned and key not in KEEP and id(obj) not in registered
                and not callable(getattr(obj, "fit", None))):
            out[key] = "a result"
        else:
            out[key] = "counted"
    return out


def group_of(key: str, obj: object) -> list[str]:
    """The groups a name lands in: those that list it, else the one with the longest module prefix (a list, so that
    the test can see a name listed twice)."""
    listed = [g for g, grp in GROUPS.items() if key in grp.names]
    if listed:
        return listed
    module = getattr(obj, "__module__", "") or ""
    plugin = key.partition(".")[0]
    if plugin in PLUGINS and not module.startswith(plugin):
        module = plugin  # a plugin's name defined elsewhere (in the library it wraps): by the plugin
    matches = [(len(m), g) for g, grp in GROUPS.items() for m in grp.modules
               if module == m or module.startswith(m + ".")]
    return [max(matches)[1]] if matches else []


def dialogs() -> dict[str, str]:
    """The menu dialogs: id -> menu path (first-party only)."""
    _load()
    from pymetrix.commands import COMMANDS
    from pymetrix.commands.menus import shown

    return {cid: " → ".join(shown(info.menu).split("/")) for cid, info in COMMANDS.items()
            if info.menu and (info.plugin or "pymetrix") in FIRST_PARTY}


def dialog_groups(cid: str) -> list[str]:
    return [g for g, grp in GROUPS.items() if cid in grp.commands]


def _validated() -> set[str]:
    """The names the validation register checks against an outside reference."""
    path = ROOT / "docs" / "reference" / "validation-register.csv"
    return {r["estimator"] for r in csv.DictReader(path.open(encoding="utf-8")) if r["test"]}


def _resolve(name: str):
    """The object an example names (``ArellanoBond``; ``Dataset.as_of``; ``pymetrix_finance.mgarch``), or None."""
    names = public_names()
    if name in names:
        return names[name][0]
    head, _, rest = name.partition(".")
    if head not in names:
        return None
    obj = names[head][0]
    for part in rest.split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj


# ------------------------------------------------------------------ the matrix


def build() -> dict:
    """The matrix and the assignments behind it."""
    names = public_names()
    status = classify(names)
    validated = _validated()
    items = []
    for key, (obj, where) in sorted(names.items(), key=lambda kv: kv[0].lower()):
        if status[key] != "counted":
            continue
        groups = group_of(key, obj)
        items.append({"name": key, "type": "class" if inspect.isclass(obj) else "function", "from": where,
                      "group": GROUPS[groups[0]].title if len(groups) == 1 else " / ".join(groups) or "(none)",
                      "validated": "yes" if key in validated else ""})
    menus = dialogs()
    for cid, menu in sorted(menus.items()):
        groups = dialog_groups(cid)
        items.append({"name": cid, "type": "dialog", "from": menu,
                      "group": GROUPS[groups[0]].title if len(groups) == 1 else " / ".join(groups) or "(none)",
                      "validated": ""})
    rows = []
    for key, grp in GROUPS.items():
        mine = [i for i in items if i["group"] == grp.title]
        functions = [i for i in mine if i["type"] != "dialog"]
        rows.append({
            "group": grp.title,
            "functions": len(functions),
            "dialogs": len(mine) - len(functions),
            "validated": sum(1 for i in functions if i["validated"]),
            **{level: {"label": ex.label, "name": ex.name,
                       "help_topic": ex.link.removeprefix("topic:") if ex.link.startswith("topic:") else None,
                       "page": None if ex.link.startswith("topic:") else ex.link}
               for level, ex in zip(("basic", "mid", "cutting_edge"), grp.examples)}})
    not_counted: dict[str, int] = {}
    for key, reason in status.items():
        if reason != "counted":
            not_counted[reason] = not_counted.get(reason, 0) + 1
    return {"rows": rows, "items": items,
            "totals": {"functions": sum(r["functions"] for r in rows), "dialogs": sum(r["dialogs"] for r in rows),
                       "groups": len(rows), "validated": sum(r["validated"] for r in rows),
                       "public_names": len(names)},
            "not_counted": dict(sorted(not_counted.items()))}


COUNT_DEFINITION = (
    "**Functions** are the public API's functions and the classes a user sets up or fits (an estimator, a test, a "
    "filter, an identification scheme, a solver), each counted once: the names in `pymetrix.__all__`, the settings "
    "classes registered in the plugin registries but not exported (the diagnostic tests that `test(...)` runs, X-13 "
    "and TRAMO-SEATS), and the public names of the first-party plugins (pymetrix-finance, -eviews, -r, -seasonal, -ha, "
    "-timeseriesdesk, -labbook, -guide, -assistant, -text, -official-stats and -fiscal). Not counted: what calls return (fitted results, test results, tables, figures), the methods "
    "of results (`.irf`, `.forecast`, `.test`), exceptions, constants, data and metadata records, session settings and "
    "plugin plumbing. **Dialogs** are the commands in the app's menus, the plugins' menus included (not the buttons "
    "and panels that edit a figure or a series).")


def as_json(matrix: dict) -> str:
    out = {"title": "Analytical tools", "count_definition": re.sub(r"\*\*|`", "", COUNT_DEFINITION),
           "totals": matrix["totals"], "rows": matrix["rows"], "not_counted": matrix["not_counted"],
           "generated_by": "scripts/make_capabilities.py"}
    return json.dumps(out, indent=2, ensure_ascii=False) + "\n"


def as_csv(matrix: dict) -> str:
    out = io.StringIO()
    writer = csv.DictWriter(out, ("group", "name", "type", "from", "validated"), lineterminator="\n")
    writer.writeheader()
    order = {g.title: i for i, g in enumerate(GROUPS.values())}
    writer.writerows(sorted(matrix["items"], key=lambda i: (order.get(i["group"], len(order)), i["type"] == "dialog",
                                                              i["name"].lower())))
    return out.getvalue()


def _link(example: dict) -> str:
    target = f"pymetrix:topic/{example['help_topic']}" if example["help_topic"] else example["page"]
    return f"[{example['label']}]({target}) (`{example['name']}`)"


def as_markdown(matrix: dict) -> str:
    t = matrix["totals"]
    out = ["# Analytical tools", "",
           "<!-- Written by scripts/make_capabilities.py from the code: edit the script's groups, then rerun it. -->", "",
           (f"{t['functions']} functions in {t['groups']} groups, with {t['dialogs']} dialogs in the app's menus; "
           f"{t['validated']} of the functions are checked against another library, another program's output, a "
           "published table or a closed form (the [validation register](validation-register.md) lists each check). "
           "Each row gives one example of what every course teaches, one standard professional tool and one method "
           "from the recent literature, all of them in the code. The counts come from the code: a test fails when "
           "this page falls behind it."), "",
           "| Group | Basic | Mid-level | Cutting edge | Functions | Dialogs |",
           "| --- | --- | --- | --- | ---: | ---: |"]
    for r in matrix["rows"]:
        out.append(f"| {r['group']} | {_link(r['basic'])} | {_link(r['mid'])} | {_link(r['cutting_edge'])} | "
                   f"{r['functions']} | {r['dialogs']} |")
    out.append(f"| **Total** | | | | **{t['functions']}** | **{t['dialogs']}** |")
    nc = matrix["not_counted"]
    out += ["", "## What is counted", "", COUNT_DEFINITION, "",
            f"Of {t['public_names']} public names, {sum(nc.values())} are not counted: "
            + "; ".join(f"{reason} ({n})" for reason, n in nc.items()) + ".", "",
            ("Each function belongs to one group, by the module it is defined in or by name where the module's "
            "group is not the right one (the instrument tests sit with IV and GMM, the panel unit-root tests with "
            "panels); each dialog belongs to one group by its id. [capabilities.csv](capabilities.csv) lists every "
            "function and dialog with its group, and whether the validation register checks it; "
            "[capabilities.json](capabilities.json) is this table as data. "
            "The groups and examples are in `scripts/make_capabilities.py`; tests/test_capabilities.py fails when "
            "this page is out of date, when a function or dialog is in no group or in two, or when an example names "
            "something the code does not have.")]
    return "\n".join(out) + "\n"


def main(argv: list[str]) -> None:
    target = Path(argv[1]) if len(argv) > 1 else ROOT / "docs" / "reference"
    target.mkdir(parents=True, exist_ok=True)
    matrix = build()
    (target / "capabilities.md").write_text(as_markdown(matrix), encoding="utf-8")
    (target / "capabilities.csv").write_text(as_csv(matrix), encoding="utf-8")
    (target / "capabilities.json").write_text(as_json(matrix), encoding="utf-8")
    t = matrix["totals"]
    print(f"{t['functions']} functions and {t['dialogs']} dialogs in {t['groups']} groups -> {target}")


if __name__ == "__main__":
    main(sys.argv)
