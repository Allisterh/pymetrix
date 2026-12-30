from .builtin import AddToDataset, ConditionalForecast, ForecastModel, Correlogram, DefineEquation, DeriveSeries, Filter, FitEquation, FitRolling, FitVAR, FitVECM, Forecast, Hausman, Johansen, VECMLagOrder, ImpulseResponse, VARLagOrder, EquationLagSearch, FitFAVAR, VarianceDecomposition, HistoricalDecomposition, LoadData, LoadExample, OpenResult, RunTest, SelectOrder, SolveModel, CheckModel
from .code import RunCode
from .. import calls as _calls  # noqa: F401 - registers Call, the command that replays API calls
from .selection import DeriveEach, FitEach, SelectSeries, TestEach
from .statespace import FitBMA, FitExponentialSmoothing, FitStateSpace, FitThresholdAR, FitUnobservedComponents
from .projections import FitLocalProjection
from . import nonparametric as _nonparametric  # noqa: F401 - registers the dialogs
from .arima import FitSARIMA, FitSTLForecast, FitTheta
from .model_selection import FitTransferFunction, GeneralToSpecific, SaturateIndicators
from .specification import SpecificationSensitivity
from .breaks import FindBreaks
from . import micro as _micro  # noqa: F401 - registers the dialogs
from .learners import ConformalForecast, ExplainLearner, TuneLearner  # noqa: F401 - Estimate > Machine learning
from .relative_importance import LassoStability, ShapleyDecomposition  # noqa: F401 - Estimate: on a fitted equation
from .survey import RoundingCheck  # noqa: F401 - Data > Statistics > Rounding in survey answers
from .treatment import DifferenceInDifferences, FitEventStudy, FitSyntheticControl, PropensityWeighting, RegressionDiscontinuity
from .systems import FitSystem
from .panel import AddSeriesFrom, BalancePanel, PanelStatistics, PivotTable, Slice, ToLong, ToWide
from .seasonal import CalendarRegressors, SeasonalAdjust
from .forecasting import AdjustRound, CombineForecasts, RaceLearners, CompareBacktests, CompareManyForecasts, CompareRounds, MakeFanChart, MakeRound, PlotBacktests, RoundRevisions, RunBacktest, SaveRound, ScoreRound
from .report import ExportReport
from .disaggregation import Disaggregate, Reconcile
from .index_numbers import IndexNumbers  # noqa: F401 - Data > Transform > Index numbers
from .midas import FitMIDAS
from .nowcast import CombineNowcasts, DataAsOf, FillEdge, FitBridge, FitDynamicFactor, RaggedEdge, RealignEdge
from .nowcast_evaluation import BacktestNowcasts, NowcastBands, TrackNowcast  # Estimate > Mixed frequency: nowcast backtests, tracking and bands
from .nowcast_tools import (AnalyseRevisions, ApplyTransformCodes, FitMixedFrequencyBVAR, FitQuantileBridge,  # noqa: F401 - the newer
                            FitTargetedPredictors, ImportVintages, NowcastQuantiles, ReadVintages, ReleaseCalendarFromTable,  # nowcasting tools
                            ReleaseCalendarFromFred, ReleaseCalendarFromRules, ReleaseCalendarFromVintages, WeeklyToMonthly)
from .component_bridges import FitComponentBridge, NowcastComponents  # noqa: F401 - Estimate > Mixed frequency: component bridges
# data and nowcasting dialogs: frequency conversion, aggregation, connectors, factors (with the ragged-edge tools above)
from .data_tools import AggregateEntities, ConvertFrequency, LoadFromConnector
from .factors import BuildGlobalIndex, BuildPartitions, FitFactorModel, FitPCA
from .surveillance import ChooseKMeansClusters, FitKMeans, MakeSurveillanceHeatmap  # Data > Surveillance heatmap; Estimate > Clusters
from .ardl import FitARDL
from .markov import FitMarkovSwitching
from .markov_chains import DiscretiseAR, FitTransitionMatrix  # noqa: F401 - Estimate > Time series
from .inequality import MeasureInequality, MeasureMobility  # noqa: F401 - Data > Statistics
from .figures import (AnnotateFigure, MarkChange, ArrangeStyles, CallAxesMethod, ChangeStyle, CoefficientPlot, CopyStyle, FigureOptions,
                      PlotSeries, SaveFigure, SetProperties, StyleFigure, TableHeatmap, UseHouseStyle, FigureDefaults)
from .samples import CheckData, NewSample, SetSample
from .model_tools import AddFactors, ImportEViewsStateSpace, ImportFRBUS, ShockDecomposition  # model dialogs (Model menu)
from .matrices import DefineMatrix, EnterMatrix, MatrixFrom
from .var_extra import (FitBilinear, FitBVARSV, FitMSVAR, GeneralisedImpulseResponses, FitQuantileVAR, FitThresholdVAR, FitVARMA, LongMemory,  # noqa: F401 - more VAR
                        SpectralAnalysis, ThresholdLinearityTest, VECMRestrictionTest)  # and time-series dialogs (dlg/var)
from .data_edit import DropSeries, EditData, FreezeSeries, GenerateSeries, RenameSeries, SeriesInfo
# dialogs added 1 November 2026: weak-instrument, non-nested and Gregory-Hansen tests, the quantile process, panel mean
# group and CCE; superior predictive ability and binary forecast scores
from .inference import FitPanelMeanGroup, GregoryHansenTest, InstrumentTests, NonNestedTest, OmittedVariablesTest, QuantileProcessPlot
from .forecast_evaluation import (BinaryForecastScores, DensityCalibration, EvaluateEarlyWarning, EvaluateProbabilityForecasts, QuantileHitTests,
                                  SuperiorPredictiveAbility)
from .cycles import DateBusinessCycles, RealTimeGaps  # business-cycle dating and real-time output gaps (Data → Statistics)
from .registry import COMMANDS, Command, CommandInfo, FieldSpec, Widget, command, form_spec, option_string
from .project import load_project, save_project
from .script_export import export_script
from .session import CommandError, CommandRecord, Session

__all__ = [
    "COMMANDS", "AddToDataset", "ConditionalForecast", "ForecastModel", "MakeFanChart", "load_project", "save_project", "Command", "Correlogram", "FitLocalProjection", "FitStateSpace", "FitSystem", "FitARDL", "FitMarkovSwitching", "FitMIDAS", "FitBridge", "FitDynamicFactor", "RaggedEdge", "DataAsOf", "FillEdge", "RealignEdge", "CombineNowcasts", "ConvertFrequency", "AggregateEntities", "LoadFromConnector", "FitPCA", "FitFactorModel", "MakeSurveillanceHeatmap", "FitKMeans", "ChooseKMeansClusters", "Disaggregate", "Reconcile", "ExportReport", "AdjustRound", "CombineForecasts", "RaceLearners", "CompareBacktests", "CompareManyForecasts", "CompareRounds", "RoundRevisions", "ScoreRound", "MakeRound", "PlotBacktests", "RunBacktest", "SaveRound", "CalendarRegressors", "SeasonalAdjust", "AddSeriesFrom", "BalancePanel", "PanelStatistics", "PivotTable", "Slice", "ToLong", "ToWide", "FitUnobservedComponents", "FitExponentialSmoothing", "FitBMA", "FitThresholdAR", "DeriveEach", "DeriveSeries", "FitEach", "AnnotateFigure", "MarkChange", "ArrangeStyles", "CallAxesMethod", "ChangeStyle", "CoefficientPlot", "CopyStyle", "FigureOptions", "PlotSeries", "SaveFigure", "SetProperties", "StyleFigure", "TableHeatmap", "UseHouseStyle", "FigureDefaults", "SelectSeries", "TestEach", "DropSeries", "EditData", "FreezeSeries", "GenerateSeries", "RenameSeries", "SeriesInfo", "Filter", "FitRolling", "FitVAR", "FitVECM", "Hausman", "Johansen", "VECMLagOrder", "ImpulseResponse", "VARLagOrder", "EquationLagSearch", "FitFAVAR", "VarianceDecomposition", "HistoricalDecomposition", "SelectOrder", "CommandError", "CommandInfo", "CommandRecord", "DefineEquation", "DefineMatrix", "EnterMatrix", "MatrixFrom", "BuildPartitions", "BuildGlobalIndex",
    "FieldSpec", "FitEquation", "LoadData", "LoadExample", "OpenResult", "RunCode", "RunTest", "Session", "SolveModel", "CheckModel", "Widget",
    "command", "form_spec", "option_string",
    "AddFactors", "ImportEViewsStateSpace", "ImportFRBUS", "ShockDecomposition",
    "FitPanelMeanGroup", "GregoryHansenTest", "InstrumentTests", "NonNestedTest", "OmittedVariablesTest", "QuantileProcessPlot", "BinaryForecastScores", "DensityCalibration", "QuantileHitTests", "EvaluateEarlyWarning", "EvaluateProbabilityForecasts", "DateBusinessCycles", "RealTimeGaps",
    "SuperiorPredictiveAbility", "FitTransferFunction", "GeneralToSpecific", "SaturateIndicators",
    "SpecificationSensitivity", "export_script",
]

# the DSGE dialogs are the pymetrix-macro plugin's (to install it: pymetrix._macro.INSTALL), registered by its entry point; they
# are still found here (from pymetrix.commands import LoadTemplate), and without the plugin each says how to install it
from .._macro import DIALOG_NAMES as _MACRO_DIALOGS, installed as _macro_installed  # noqa: E402

if _macro_installed():  # those this module listed before they moved
    __all__ += ["LoadTemplate", "StateSpaceForm", "KalmanFilter", "EstimateModel", "Calibrate", "ExportModel", "OptimalControlCommand"]
del _macro_installed


def __getattr__(name: str):
    if name in _MACRO_DIALOGS:
        from .. import _macro

        value = _macro.name_in(_MACRO_DIALOGS, "pymetrix.commands", name)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'pymetrix.commands' has no attribute {name!r}")
