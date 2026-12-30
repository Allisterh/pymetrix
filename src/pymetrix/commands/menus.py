"""The order of the app's menus: commands grouped by task, with separators and submenus.

Each command names its menu in its decorator (``@command(menu="Data/Filter...")``); this layout says where in that
menu it goes, so related steps sit together in the order they are used. A command the layout does not list (a
plugin's, or a new one) is added at the end of its menu, after a separator, so nothing is ever left out.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

__all__ = ["ACTION_LABELS", "MENU_LAYOUT", "MENU_TOPS", "SEARCH_TERMS", "Also", "MenuEntry", "access_key", "menu_entries", "menu_order",
           "search_terms", "with_access_keys"]

MENU_TOPS = ("File", "Data", "Estimate", "Test", "Model", "Forecast")  # the menu bar, left to right; plugins' menus follow

SEPARATOR = None
SPREADSHEET = "@spreadsheet"  # the app's spreadsheet editor: an action of the window, not a command
GET_DATA = "@get-data"  # Data → Get data…: browse and search catalogues; what it reads is a Load from connector step
REFRESH_DATA = "@refresh-data"  # File → Refresh data…: reads loaded datasets again (Session.refresh), not a command
SAVE_RESULT = "@save-result"  # File → Save result…: writes a result to a file; not a step (replaying it would write files)
OPEN_DEMO = "@open-demo"  # File → Examples → Open demo project…: a new session built by the demo's own steps
RELOAD_DEMO = "@reload-demo"  # File → Examples → Reload demo project: the current demo again, as it first was
# File → Export: the app's ways of writing work out to files, beside the Export report step; not steps themselves
# (replaying them would write files)
EXPORT_SCRIPT = "@export-script"  # the session as a Python script
EXPORT_SCRIPT_INPUTS = "@export-script-inputs"  # the script in a folder with the files it reads
EXPORT_DATA = "@export-data"  # a dataset as Excel, CSV or Parquet
SAVE_CHART = "@save-chart"  # the active window's chart as PNG, SVG or PDF

# the lines of the app actions a layout places (the spreadsheet and Refresh data label their own)
ACTION_LABELS = {GET_DATA: "Get data...", SAVE_RESULT: "Save result...", OPEN_DEMO: "Open demo project...",
                 RELOAD_DEMO: "Reload demo project", EXPORT_SCRIPT: "Script...", EXPORT_SCRIPT_INPUTS: "Script with its inputs...", EXPORT_DATA: "Data...",
                 SAVE_CHART: "Chart..."}



@dataclass(frozen=True)
class Also:
    """A command whose place is in another menu, offered here too under its own ``label`` (Forecast → Nowcasting →
    Estimate a nowcast… opens Estimate → Mixed frequency → Dynamic factor model (nowcasting)…). It opens the same
    dialog and records the same step; lists of the commands (``menu_order``) give only its own place. ``terms``:
    words Find anything finds it by besides its label (as ``SEARCH_TERMS``)."""

    name: str  # the command's class name
    label: str
    terms: tuple[str, ...] = ()


# An entry is a command's class name, SEPARATOR, an app action ("@..."), (submenu title, [entries]), or ``Also``. A
# command's label is its own (the part of its menu path after the "/"), unless given as (class name, label).
MENU_LAYOUT: dict[str, list[Any]] = {
    # the ways data comes in together, the examples in a submenu, a saved result's Open beside its Save (0.1.0a30)
    # (Browse series… was in File until 0.1.0a30: Data → Get data… finds series in every store, countries and codes included)
    "File": ["LoadData", "LoadFromConnector", REFRESH_DATA, "NewDataset",
             ("Examples", [OPEN_DEMO, RELOAD_DEMO, SEPARATOR, "LoadExample"]), SEPARATOR,
             "OpenResult", SAVE_RESULT, SEPARATOR,
             # every export in one submenu: as five lines of File (until 0.1.0a25) they left File more lines than letters
             ("Export", [EXPORT_SCRIPT, EXPORT_SCRIPT_INPUTS, SEPARATOR, EXPORT_DATA, SAVE_CHART, ("ExportReport", "Report...")])],
    "Data": [
        GET_DATA, SEPARATOR,
        "PlotSeries", SPREADSHEET, SEPARATOR,
        "SelectSeries", "GenerateSeries", "AddToDataset", SEPARATOR,
        "CheckData", ("Sample", ["SetSample", "NewSample"]), ("Statistics", ["DescriptiveStatistics", "Correlations", "RoundingCheck", "MeasureInequality", "MeasureMobility", "DateBusinessCycles", "RealTimeGaps", "MakeSurveillanceHeatmap"]), SEPARATOR,
        ("Transform", [("Filter", "Filter (trend and cycle)..."), "SeasonalAdjust", "CalendarRegressors", "ConvertFrequency", "Disaggregate", "Reconcile", "IndexNumbers",
                       "ApplyTransformCodes"]),
        ("Panel", ["PanelStatistics", "BalancePanel", "Slice", "ToWide", "ToLong", "PivotTable", "AggregateEntities", "AddSeriesFrom"]), SEPARATOR,
        # data as it was known on each day: vintages and their revisions, release days, and a nowcast's ragged edge
        # (in Estimate → Mixed frequency until 0.1.0a30)
        ("Real-time data", ["ReadVintages", "ImportVintages", "AnalyseRevisions", "ReleaseCalendarFromTable", SEPARATOR,
                            "DataAsOf", "RaggedEdge", "FillEdge", "RealignEdge"]),
    ],
    "Estimate": [
        "FitEquation", "FitEach", "FitSystem", "FitRolling", "FitBMA", SEPARATOR,
        ("Model selection", ["GeneralToSpecific", "SaturateIndicators", "SpecificationSensitivity", "LassoStability"]),
        ("Time series", ["SelectOrder", "EquationLagSearch", "FitARDL", "FitSARIMA", "FitTransferFunction", "FitExponentialSmoothing", "FitTheta", "FitSTLForecast", "FitUnobservedComponents", "FitStateSpace", "LongMemory", SEPARATOR,
                         "FitTransitionMatrix", "DiscretiseAR"]),
        ("Nonlinear", ["FitMarkovSwitching", "FitThresholdAR", "FitSmoothTransitionAR", "FitThresholdVAR", "FitBilinear"]),
        ("Nonparametric", ["FitKernelDensity", "FitKernelRegression"]),
        ("Mixed frequency", [("FitMIDAS", "MIDAS..."), "FitBridge", "FitDynamicFactor", "FitQuantileBridge", "NowcastQuantiles",
                             "FitTargetedPredictors", "FitMixedFrequencyBVAR", "FitComponentBridge", "NowcastComponents", SEPARATOR,
                             "WeeklyToMonthly", SEPARATOR, "CombineNowcasts",
                             "BacktestNowcasts", "TrackNowcast", "NowcastBands"]),
        ("Factors", ["FitPCA", "FitFactorModel", SEPARATOR, "BuildPartitions", "BuildGlobalIndex"]),
        ("Clusters", ["FitKMeans", "ChooseKMeansClusters"]),
        ("Treatment effects", ["DifferenceInDifferences", "FitEventStudy", "FitStaggeredDiD", "BaconDecompose",
                               "RegressionDiscontinuity", "PropensityWeighting", "FitSyntheticControl", "FitSyntheticDiD"]),
        ("Microeconometrics", ["DoubleMachineLearning", "DoubleMLSensitivityAnalysis", "FitCausalForest", "ShiftShareIV", "FitInteractiveFE", "FitConditionalLogit", "FitChoiceLogit", "ChoiceMargins", "IIATest",
                               "FitNestedLogit", "FitMixedLogit", SEPARATOR, "FitKaplanMeier", "FitCoxPH", "CoxCurves", "FitDurationModel", "FitCumulativeIncidence"]),
        ("Machine learning", ["TuneLearner", "ExplainLearner", "ConformalForecast"]),  # after a learner from Estimate → Equation…
        # estimation first (reduced-form VARs, then cointegrated systems, then local projections), then identification
        # and what an identified VAR shows (responses, decompositions), then the lag-order searches
        ("VARs and local projections", ["FitVAR", "FitPanelVAR", "FitPanelMeanGroup", "FitFAVAR", "FitBVARSV", "FitTVPVAR",
                                        "FitMSVAR", "FitQuantileVAR", "FitVARMA", SEPARATOR,
                                        "FitVECM", "FitCointegratingRegression", SEPARATOR,
                                        "FitLocalProjection", "FitAtRisk", "BacktestAtRisk", "BenchmarkAtRisk", "AtRiskScenarios", SEPARATOR,
                                        "IdentifyStructuralVAR", "ProxySVARCommand", "ImpulseResponse", "GeneralisedImpulseResponses", "VarianceDecomposition",
                                        "HistoricalDecomposition", SEPARATOR,
                                        "VARLagOrder"]),
        SEPARATOR,
        # what to do with an estimate once made (in Estimate itself until 0.1.0a30)
        ("After estimation", ["CoefficientPlot", "QuantileProcessPlot", "Margins", "BootstrapIntervals", "ShapleyDecomposition"]),
    ],
    "Test": [
        "RunTest", "TestEach", "UnitRootTable", "FindBreaks", "InstrumentTests", "NonNestedTest", "OmittedVariablesTest", SEPARATOR,
        "Correlogram", "CrossCorrelogram", "SpectralAnalysis", "Johansen", "GregoryHansenTest", "VECMRestrictionTest", "ThresholdLinearityTest",
        "Hausman",
    ],
    # the modelling workflow, top to bottom: write the model, check and solve it, estimate it, analyse it, use it
    # for policy and scenarios; each stage a submenu named by a noun ("Model → Estimation → Estimate model…"), so a
    # path never reads like the Estimate menu's
    "Model": [
        "DefineModel", "DefineEquation", "LoadTemplate",
        ("Import", [("ImportDynare", "Dynare file..."), ("ImportIris", "IRIS file..."), ("ImportFRBUS", "FRB/US XML file..."),
                    ("ImportEViewsStateSpace", "EViews state-space object...")]),
        "ExportModel", SEPARATOR,
        "CheckModel",
        ("Solution", ["SolveModel", "AddFactors", SEPARATOR, "SolveRationalExpectations", "SolveSecondOrder", SEPARATOR,
                      "OccasionallyBinding", "OccBinFilterCommand"]),
        SEPARATOR,
        ("Estimation", ["Calibrate", SEPARATOR, "EstimateModel", "RunMCMC", "RunSMC", SEPARATOR, "EstimateDSGEVAR"]),
        ("Analysis", [("ModelImpulseResponses", "Impulse responses..."), SEPARATOR, "CheckIdentification", "MapStability", SEPARATOR, "StateSpaceForm", "KalmanFilter",
                      "DataContributions", "ShockDecomposition", SEPARATOR, "ForecastModel"]),
        SEPARATOR,
        ("Policy", ["SolveOptimalPolicy", "OptimalSimpleRule", "OptimalControlCommand", SEPARATOR, "PolicyRuleBenchmarks"]),
        ("Scenarios", ["ParameterSweep", "CompareScenarios"]),
        SEPARATOR,
        ("Matrix", [("DefineMatrix", "Expression..."), ("MatrixFrom", "From data or a result..."), ("EnterMatrix", "Enter values...")]),
    ],
    "Forecast": [  # a forecast from an estimated model first, then forecast rounds, then the evaluation of forecasts
        "Forecast", "ConditionalForecast", SEPARATOR,
        "MakeRound", "AdjustRound", "MakeFanChart", "SaveRound", "CompareRounds", "RoundRevisions", "ScoreRound", SEPARATOR,
        # the evaluation of forecasts (in Forecast itself until 0.1.0a30)
        ("Evaluate", ["RunBacktest", "PlotBacktests", "CombineForecasts", "RaceLearners", "CompareBacktests", "CompareManyForecasts",
                      "SuperiorPredictiveAbility", "EvaluateProbabilityForecasts", "DensityCalibration", "QuantileHitTests",
                      "EvaluateEarlyWarning"]), SEPARATOR,
        # where a nowcast starts: dialogs of Data → Real-time data and Estimate → Mixed frequency (which keep their own places)
        ("Nowcasting", [Also("DataAsOf", "Prepare as-of data...", ("as of", "as-of", "snapshot", "vintage", "data as known")),
                        Also("FitDynamicFactor", "Estimate a nowcast...", ("nowcast", "nowcasting", "dynamic factor")),
                        ("Update and evaluate", [Also("TrackNowcast", "Track a nowcast (news by indicator)...",
                                                      ("news", "update a nowcast", "news flow")),
                                                 Also("BacktestNowcasts", "Backtest nowcasts by release day...",
                                                      ("nowcast backtest", "evaluate nowcasts")),
                                                 Also("CombineNowcasts", "Combine nowcasts..."),
                                                 Also("NowcastBands", "Nowcast with bands...",
                                                      ("nowcast band", "nowcast interval", "past errors", "density"))])]),
    ],
}


# Words Find anything (Ctrl+K) finds a menu item by besides its label, by command class name or app action ("@..."):
# another name for it, a former label (so a renamed item is still found by the name people know), or what it is
# for. An item found by one of its terms ranks as if it were named so (``pymetrix.ui.palette.rank``).
SEARCH_TERMS: dict[str, tuple[str, ...]] = {
    # Browse series…, in File until 0.1.0a30, when Get data took over its countries and its search of a dataflow's codes
    GET_DATA: ("get data", "find series", "catalogue", "browse data", "search data", "fred", "sdmx", "timeseriesdesk", "psets", "browse series",
               "series browser", "world bank countries", "find codes"),
    # "Generate series" its label until 0.1.0a25, "Calculate series (fixed values)" until 0.1.0a30; since 0.1.0a30 it
    # also does what Create derived series and Derived series for each selected series did
    "GenerateSeries": ("generate series", "new series", "compute a series", "calculate series (fixed values)",
                       "create derived series (keeps formula)", "create derived series", "derived series", "derive",
                       "keep updated", "derived series for each selected series", "derived series for each"),
    "SetSample": ("set sample", "smpl"),
    # File's lines that are not steps: Examples' since 0.1.0a30, and Save result beside Open result
    OPEN_DEMO: ("demo", "demo project", "example project", "open demo"),
    RELOAD_DEMO: ("reload demo", "start the demo again"),
    SAVE_RESULT: ("save result", "pymxr", "freeze"),
    # Generalised impulse responses… until 0.1.0a30, when Impulse responses' Generalised scheme had the same name
    "GeneralisedImpulseResponses": ("generalised impulse responses", "girf", "koop pesaran potter", "threshold responses"),
    "VARLagOrder": ("vecm lag selection", "vecm lag order", "lag length", "lag order"),
    "ChoiceMargins": ("conditional logit marginal effects", "clogit effects", "elasticities", "odds ratios"),
    "DensityCalibration": ("pit histogram", "pit test", "knuppel", "rossi sekhposyan", "calibration test", "weighted crps",
                           "tail crps", "threshold-weighted crps", "density forecast evaluation"),
    "QuantileHitTests": ("kupiec", "dynamic quantile test", "dq test", "hit test", "var backtest", "growth at risk backtest",
                         "quantile forecast evaluation", "tail coverage"),
    "EvaluateProbabilityForecasts": ("binary forecast scores", "brier score", "roc area", "score probability forecasts"),
    # one dialog since 0.1.0a30, with a Source; each source was a dialog of its own: their labels find it
    "ReleaseCalendarFromTable": ("release calendar from a table", "release calendar from fred", "release calendar from rules",
                                 "release calendar from vintages", "release days", "publication dates"),
    "ShapleyDecomposition": ("relative importance", "dominance analysis", "lmg", "shapley-owen", "r-squared decomposition"),
    "LassoStability": ("lasso bootstrap", "selection frequency", "post-lasso", "elastic net stability"),
    "RoundingCheck": ("heaping", "round numbers", "rounders", "survey expectations"),
    "NewSample": ("new sample", "name a sample"),
    "DataAsOf": ("as of", "as-of", "snapshot", "vintage", "real time"),
    # File → Export: each line's name until 0.1.0a25 ("Export script…", "Save chart…") finds it first
    "@export-script": ("export script", "save script", "python script", "session script"),
    "@export-script-inputs": ("export script with its inputs", "script with inputs", "replication package"),
    "ExportReport": ("export report", "write report"),
    "@export-data": ("export data", "export dataset", "excel", "xlsx", "csv", "parquet", "write data", "save data"),
    "@save-chart": ("export chart", "save chart", "export figure", "save figure", "save graph", "png", "svg", "pdf",
                    "image"),
}


def search_terms(key: str) -> tuple[str, ...]:
    """The words Find anything finds the item ``key`` (a command's class name, or "@" and an app action) by."""
    return SEARCH_TERMS.get(key, ())


@dataclass
class MenuEntry:
    """One line of a menu: a command (``info``) with its ``label``, a separator, an app ``action``, or a submenu
    (``label`` and its ``entries``)."""

    kind: str  # "command", "separator", "action" or "submenu"
    label: str = ""
    info: Any = None
    action: str = ""
    entries: list[MenuEntry] = field(default_factory=list)
    terms: tuple[str, ...] = ()  # what Find anything finds it by besides its label (SEARCH_TERMS)
    also: bool = False  # a command offered here as well as at its own place (``Also``)

    def __post_init__(self) -> None:
        self.label = shown(self.label)


def shown(label: str) -> str:
    """A menu label as the menus show it: a trailing "..." (as commands and plugins write their menu paths) becomes
    the ellipsis "…", so every entry that opens a dialog ends the same way."""
    return label[:-3].rstrip() + "…" if label.endswith("...") else label


def _label(info: Any) -> str:
    return info.menu.partition("/")[2] or info.menu


def menu_entries(top: str, infos: list[Any]) -> list[MenuEntry]:
    """The menu ``top`` as laid out: the commands of ``infos`` whose menu path starts with it, in the layout's order,
    then any the layout does not list, after a separator. Separators never start, end or double up."""
    mine = [i for i in infos if i.menu and i.menu.partition("/")[0] == top]
    by_name = {i.cls.__name__: i for i in mine}
    anywhere = {i.cls.__name__: i for i in infos if i.menu}
    placed: set[str] = set()

    def build(entries: list[Any]) -> list[MenuEntry]:
        out: list[MenuEntry] = []
        for entry in entries:
            if entry is SEPARATOR:
                out.append(MenuEntry("separator"))
            elif isinstance(entry, str) and entry.startswith("@"):
                out.append(MenuEntry("action", ACTION_LABELS.get(entry, ""), action=entry[1:], terms=search_terms(entry)))
            elif isinstance(entry, Also):
                info = anywhere.get(entry.name)
                if info is not None:
                    out.append(MenuEntry("command", entry.label, info, terms=entry.terms, also=True))
            elif isinstance(entry, tuple) and isinstance(entry[1], list):
                inner = build(entry[1])
                if any(e.kind == "command" for e in inner):
                    out.append(MenuEntry("submenu", entry[0], entries=_tidy(inner)))
            else:
                name, label = entry if isinstance(entry, tuple) else (entry, None)
                info = by_name.get(name)
                if info is not None:
                    placed.add(name)
                    out.append(MenuEntry("command", label or _label(info), info, terms=search_terms(name)))
        return out

    laid_out = build(MENU_LAYOUT.get(top) or _plugin_layout(top))
    rest = [MenuEntry("command", _label(i), i, terms=search_terms(i.cls.__name__)) for i in mine if i.cls.__name__ not in placed]
    return _tidy(laid_out + ([MenuEntry("separator")] + rest if rest else []))


def _plugin_layout(top: str) -> list[Any]:
    """A plugin's layout of its own top menu (``menus`` registrations; the core menus keep theirs)."""
    from ..plugins import registry

    for entry in registry("menus").entries(available=True):
        if getattr(entry.obj, "top", None) == top and top not in MENU_LAYOUT:
            return list(entry.obj.entries)
    return []


def _tidy(entries: list[MenuEntry]) -> list[MenuEntry]:
    out: list[MenuEntry] = []
    for entry in entries:
        if entry.kind == "separator" and (not out or out[-1].kind == "separator"):
            continue
        out.append(entry)
    while out and out[-1].kind == "separator":
        out.pop()
    return out


def menu_order(infos: list[Any]) -> list[tuple[Any, str]]:
    """Every menu command of ``infos`` with its place written out ("Data → Transform → Seasonal adjustment..."), menu
    by menu in the app's order, for lists of the commands (the notebook's and the help's)."""
    tops = [t for t in MENU_TOPS if any(i.menu and i.menu.partition("/")[0] == t for i in infos)]
    tops += [t for t in dict.fromkeys(i.menu.partition("/")[0] for i in infos if i.menu) if t not in tops]
    out: list[tuple[Any, str]] = []

    def walk(entries: list[MenuEntry], path: str) -> None:
        for e in entries:
            if e.kind == "command" and not e.also:  # each command at its own place only
                out.append((e.info, f"{path} → {e.label}"))
            elif e.kind == "submenu":
                walk(e.entries, f"{path} → {e.label}")

    for top in tops:
        walk(menu_entries(top, infos), top)
    return out


# Words an access key avoids when the label has a better one: "Data contributions" takes D or C, not the "of" of
# "Measure of fit"
_MINOR_WORDS = {"a", "an", "and", "as", "at", "by", "for", "from", "in", "into", "of", "on", "or", "per", "the", "to",
                "vs", "with"}
_WORD = re.compile(r"[A-Za-z0-9]+")


def access_key(text: str) -> str:
    """The access key ``text`` marks with "&" (lower case), or "" when it marks none ("&&" is a literal "&")."""
    plain = text.replace("&&", "")
    at = plain.find("&")
    return plain[at + 1].lower() if 0 <= at < len(plain) - 1 else ""


def _key_places(text: str) -> list[int]:
    """Where in ``text`` an access key may go, best first: the first letter of each significant word, then of the
    minor words, then the other letters and digits, left to right."""
    words = [m for m in _WORD.finditer(text) if not (m.start() and text[m.start() - 1] == "&")]
    first = [m.start() for m in words if m.group().lower() not in _MINOR_WORDS]
    minor = [m.start() for m in words if m.group().lower() in _MINOR_WORDS]
    rest = [m.start() + i for m in words for i in range(1, len(m.group()))]
    return first + minor + rest


def with_access_keys(texts: list[str], taken: str = "") -> list[str]:
    """``texts`` (one menu's lines, top to bottom) each with an access key ("&Kalman filter…"), every key used once in
    the menu. A line that marks its own keeps it; the others take, in order, the first free letter of their first
    significant word, then of the next word, and so on, then any free letter of theirs. When a line finds none free,
    an earlier line gives up its letter for its next choice if that frees one (so a long menu still keys every line
    it can); a line no rearrangement can serve is left as it is. ``taken``: letters already used (by lines not
    passed)."""
    used = set(taken.lower()) | {access_key(t) for t in texts} - {""}
    choices = {n: list(dict.fromkeys(t[i].lower() for i in _key_places(t))) for n, t in enumerate(texts) if not access_key(t)}
    owner: dict[str, int] = {}  # letter -> the line given it
    given: dict[int, str] = {}

    def place(n: int, seen: set[str]) -> bool:
        free = [c for c in choices[n] if c not in used and c not in owner]
        if free:
            owner[free[0]], given[n] = n, free[0]
            return True
        for c in choices[n]:  # take a letter whose line can move to another of its own
            if c in used or c in seen:
                continue
            seen.add(c)
            if place_other(owner[c], c, seen):
                owner[c], given[n] = n, c
                return True
        return False

    def place_other(m: int, losing: str, seen: set[str]) -> bool:
        free = [c for c in choices[m] if c != losing and c not in used and c not in owner]
        if free:
            owner[free[0]], given[m] = m, free[0]
            return True
        for c in choices[m]:
            if c == losing or c in used or c in seen:
                continue
            seen.add(c)
            if place_other(owner[c], c, seen):
                owner[c], given[m] = m, c
                return True
        return False

    for n in choices:
        place(n, set())
    out = []
    for n, text in enumerate(texts):
        if n in given:
            at = next(i for i in _key_places(text) if text[i].lower() == given[n])
            text = text[:at] + "&" + text[at:]
        out.append(text)
    return out
