"""The task pages' steps in the app, as the dialogs' commands: one table for the tests and the walkthroughs.

Each page's "In the app" section is a numbered list of steps that name menus, dialogs and fields ("Estimate →
Equation…, with Formula: `dlog(c) ~ dlog(y)` and Save as: fit"). ``STEPS`` writes each page's steps as the commands
they make: the dialog (a command class name), its fields by the labels the dialog shows, with the values as the page
writes them, and the fields of its settings sub-form (Test settings, Method settings, Newton's) the same way.
``"{folder}"`` stands for the folder of the page's own files (its ``text <file name>`` blocks). A step that is not a
dialog (code typed in View → Immediate, the model editor, the Report panel) is ``"@name"``, described in ``RAW``.

Two things are built from the table:

- ``tests/test_how_do_i.py`` runs each page's steps as commands (``command``) and checks that they give the results of
  the page's code, and that the page names each field as the dialog shows it;
- ``walkthrough(page)`` makes the page a walkthrough for the Guide panel (the ``pymetrix-guide`` plugin, View → Guide
  → How do I): its "Before you start" as the introduction, each step in the app as a guide step, with its dialog and
  settings, the check that the step's result exists, and the page's own text on what to look for. A page that cannot
  be followed this way (it needs the network, or its steps are not dialogs) is in ``SKIPPED``, with the reason.
"""

from __future__ import annotations

import ast
import os
import re
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..errors import SpecificationError

__all__ = ["DEFAULTS", "RAW", "SKIPPED", "STEPS", "Raw", "Walkthrough", "WalkthroughStep", "app_items", "command",
           "command_class", "field_values", "files", "files_folder", "placement", "run_raw", "walkthrough",
           "walkthrough_pages", "write_files"]

EXAMPLE = ("LoadExample", {"Example dataset": "sample_macro", "Save as": "data"}, {})
SENSITIVITY = {"Base specification": "var", "Variable or coefficient": "gap", "Shock": "rate", "Lags to compare": "1, 2, 3, 4, bic",
               "Samples": ":; 2005Q1:; :2019Q4", "Cholesky orderings": "gap, infl, rate; rate, gap, infl"}
GROWTH = [("GenerateSeries", {"Data": "data", "New series name": "dly", "Formula": "100*dlog(y)"}, {}),
          ("GenerateSeries", {"Data": "data", "New series name": "dli", "Formula": "100*dlog(i)"}, {})]
ECM = ("FitEquation", {"Formula": "dlog(c) ~ dlog(y) + log(c)[-1] + log(y)[-1]", "Save as": "ecm"}, {})
MVF_TUNES = "g_bar[2022Q4]=2.84, g_bar[2023Q4]=3.03, g_bar[2024Q4]=3.25"  # the annual filter's potential growth, as typed
MVF_TUNE_SD = "g_bar[2022Q4]=0.30, g_bar[2023Q4]=0.33, g_bar[2024Q4]=0.38"  # and its standard errors

# page (its file name less .md) -> its steps in the app, in order: (dialog, {label: value}, {settings label: value});
# True for a box the page says is ticked, False for one it says is unticked
STEPS: dict[str, list[tuple[str, dict[str, Any], dict[str, Any]]]] = {
    "estimate-and-test-an-equation": [
        EXAMPLE,
        ("FitEquation", {"Formula": "dlog(c) ~ dlog(y) + dlog(c)[-1]", "Method": "OLS", "Save as": "fit"}, {}),
        ("RunTest", {"Object to test": "fit", "Test": "breusch_godfrey", "Save as": "bg"}, {"Lags": "4"}),
        ("FitEquation", {"Formula": "dlog(c) ~ dlog(y) + log(c)[-1] + log(y)[-1]", "Save as": "ecm"}, {}),
        ("FitEquation", {"Formula": "dlog(c) ~ dlog(y) + log(c)[-1] + log(y)[-1]", "Standard errors": "White (HC1)",
                         "Save as": "ecm_white"}, {}),
    ],
    "load-data-with-browse-series": [
        ("LoadFromConnector", {"Data service": "fred", "Series codes": "GDPC1", "Save as": "gdp"}, {}),
        ("LoadFromConnector", {"Data service": "worldbank", "Series codes": "NY.GDP.MKTP.CD",
                               "Other parameters": "country=WSM;TON", "Save as": "wb"}, {}),
    ],
    "estimate-a-var": [
        EXAMPLE, *GROWTH,
        ("FitVAR", {"Series": "dly, dli", "Lags": "bic", "Deterministic terms": "Constant", "Save as": "var"}, {}),
        ("ImpulseResponse", {"Estimated VAR": "var", "Horizon": "12", "Identification": "Cholesky", "Save as": "irf"}, {}),
        ("Forecast", {"Estimated model": "var", "Forecast start": "2025Q1", "Forecast end": "2026Q4", "Save as": "fc"}, {}),
    ],
    "bring-in-an-iris-or-dynare-model": [
        ("ImportIris", {"IRIS file": "{folder}/nk.model", "Parameters": "phi=1.5", "Save as": "nk"}, {}),
        ("SolveRationalExpectations", {"Equations": "nk", "Save as": "sol"}, {}),
        ("ImportDynare", {"Dynare file": "{folder}/nk.mod", "Save as": "mod"}, {}),
        ("SolveRationalExpectations", {"Equations": "mod", "Save as": "dyn"}, {}),
    ],
    "run-a-forecast-round": [
        EXAMPLE, *GROWTH,
        ("FitVAR", {"Series": "dly, dli", "Lags": "1", "Save as": "var"}, {}),
        ("Forecast", {"Estimated model": "var", "Forecast start": "2025Q1", "Forecast end": "2026Q4", "Save as": "fc"}, {}),
        ("MakeRound", {"Forecast or solution": "fc", "Round name": "2025Q1 baseline",
                       "Notes": "VAR(1) in output and investment growth", "Save as": "baseline"}, {}),
        ("ConditionalForecast", {"Estimated VAR": "var", "Forecast start": "2025Q1", "Forecast end": "2026Q4",
                                 "Conditions": "dli[2025Q1:2025Q4]=-2", "Save as": "weak"}, {}),
        ("MakeRound", {"Forecast or solution": "weak", "Round name": "2025Q1 weak investment", "Save as": "scenario"}, {}),
        ("AdjustRound", {"Round": "baseline", "Variable": "dly", "Changes by period": "2025Q1=-0.3, 2025Q2=-0.1",
                         "Reason": "a strike in January", "Adjust by": "Add to the path"}, {}),
        ("AdjustRound", {"Round": "scenario", "Variable": "dly", "Changes by period": "2025Q1=-0.3, 2025Q2=-0.1",
                         "Reason": "a strike in January", "Adjust by": "Add to the path"}, {}),
        ("SaveRound", {"Round": "baseline", "Store folder": "forecasts"}, {}),
        ("SaveRound", {"Round": "scenario", "Store folder": "forecasts"}, {}),
        ("CompareRounds", {"Round store": "forecasts", "Earlier round": "2025Q1 baseline",
                           "Later round": "2025Q1 weak investment", "Save as": "revisions"}, {}),
        ("ExportReport", {"Results": "baseline, scenario", "Write to": "round.html", "Report title": "Forecast round 2025Q1",
                          "Views": "forecast_round"}, {}),
    ],
    "save-and-share-a-project": [EXAMPLE, ECM, ("@typed", {}, {})],
    "cointegration-in-a-short-sample": [
        EXAMPLE,
        ("ConvertFrequency", {"Data": "data", "New frequency": "Annual", "Save as": "annual",
                              "Combine periods by": "By measure (each series' metadata)"}, {}),
        ("GenerateSeries", {"Data": "annual", "New series name": "lc", "Formula": "log(c)"}, {}),
        ("GenerateSeries", {"Data": "annual", "New series name": "ly", "Formula": "log(y)"}, {}),
        ("RunTest", {"Object to test": "annual", "Test": "adf", "Save as": "adf_ly"},
         {"Series": "ly", "Deterministic terms": "Constant and trend", "Critical values": "Simulated for this sample",
          "Maximum lags": "1"}),
        ("RunTest", {"Object to test": "annual", "Test": "engle_granger", "Save as": "eg"},
         {"Series": "lc, ly", "Deterministic terms": "Constant and trend", "Critical values": "Simulated for this sample",
          "Maximum lags": "1"}),
        ("RunTest", {"Object to test": "annual", "Test": "engle_granger", "Save as": "eg_mackinnon"},
         {"Series": "lc, ly", "Deterministic terms": "Constant and trend", "Critical values": "MacKinnon (asymptotic)",
          "Maximum lags": "1"}),
    ],
    "seasonally-adjust-a-series": [
        ("LoadData", {"Data file": "{folder}/sales.csv", "Time column": "quarter", "Frequency": "Quarterly", "Save as": "data"}, {}),
        ("SeasonalAdjust", {"Series": "sales", "Data": "data", "Method": "STL", "Keep up to date": True}, {"Seasonal": "7", "Robust": True}),
    ],
    "bring-in-an-eviews-model": [
        EXAMPLE,
        ("GenerateSeries", {"Data": "data", "New series name": "cons", "Formula": "c"}, {}),
        ("GenerateSeries", {"Data": "data", "New series name": "inv", "Formula": "i"}, {}),
        ("@model_editor", {}, {}),
        ("CheckModel", {"Equations": "macro", "Data": "data", "Start": "2020Q1", "End": "2024Q4"}, {}),
        ("SolveModel", {"Equations": "macro", "Start": "2020Q1", "End": "2024Q4", "Save as": "base"}, {}),
        ("SolveModel", {"Equations": "macro", "Start": "2020Q1", "End": "2024Q4", "Add": "g=5", "Save as": "more_g"}, {}),
    ],
    "make-a-report": [EXAMPLE, ECM, ("@outline", {}, {})],
    "check-a-forecasts-record": [
        EXAMPLE, *GROWTH,
        ("FitVAR", {"Series": "dly, dli", "Lags": "1", "Save as": "var"}, {}),
        ("FitEquation", {"Formula": "dly ~ dly[-1]", "Save as": "ar"}, {}),
        ("RunBacktest", {"Estimated model": "var", "Start": "2015Q1", "End": "2022Q4", "Longest horizon": "4",
                         "Save as": "bt_var"}, {}),
        ("RunBacktest", {"Estimated model": "ar", "Start": "2015Q1", "End": "2022Q4", "Longest horizon": "4",
                         "Save as": "bt_ar"}, {}),
        ("CompareBacktests", {"First backtest": "bt_var", "Second backtest": "bt_ar", "Variable forecast": "dly",
                              "Horizon": "1", "Test": "Diebold-Mariano", "Loss": "Squared", "Save as": "dm"}, {}),
    ],
    "solve-a-large-backward-looking-model": [
        ("@first_block", {}, {}),
        ("CheckModel", {"Equations": "model", "Data": "data", "Start": "2001Q1", "End": "2010Q4"}, {}),
        ("SolveModel", {"Equations": "model", "Start": "2001Q1", "End": "2010Q4", "Solver": "Newton", "Save as": "solution",
                        "Ordering": "Blocks", "Fallback": True}, {"Convergence": "Step", "Refresh": "Period"}),
    ],
    "reconcile-components-to-a-total": [
        ("LoadData", {"Data file": "{folder}/quarterly.csv", "Time column": "quarter", "Frequency": "Quarterly", "Save as": "q"}, {}),
        ("LoadData", {"Data file": "{folder}/annual.csv", "Time column": "year", "Frequency": "Annual", "Save as": "annual"}, {}),
        ("Reconcile", {"Components": "cons, inv, gov", "Total (high frequency)": "gdp", "High-frequency data": "q",
                       "Low-frequency totals": "annual", "Components held fixed": "gov", "Method": "Denton (proportional)",
                       "Conversion": "Sum (flows)", "Save as": "rec"}, {}),
    ],
    "nowcast-gdp": [
        ("LoadExample", {"Example dataset": "sample_macro", "Save as": "data"}, {}),
        ("LoadExample", {"Example dataset": "sample_monthly", "Save as": "monthly"}, {}),
        ("GenerateSeries", {"Data": "data", "New series name": "gy", "Formula": "400*dlog(y)"}, {}),
        ("GenerateSeries", {"Data": "monthly", "New series name": "gr", "Formula": "1200*dlog(retail)"}, {}),
        ("GenerateSeries", {"Data": "monthly", "New series name": "gip", "Formula": "1200*dlog(ip)"}, {}),
        ("GenerateSeries", {"Data": "monthly", "New series name": "gemp", "Formula": "1200*dlog(emp)"}, {}),
        ("DataAsOf", {"On the day": "2025-02-15", "Data": "monthly", "Save as": "feb"}, {}),
        ("FitDynamicFactor", {"Monthly series": "gr, gip, gemp, pmi", "Monthly data": "feb", "Quarterly series": "gy",
                              "Quarterly data": "data", "Save as": "dfm",
                              "Factor blocks": "Global: gr, gip, gemp, pmi, gy; Real: gr, gip, gemp, gy; Soft: pmi"}, {}),
        ("DataAsOf", {"On the day": "2025-04-15", "Data": "monthly", "Save as": "apr"}, {}),
        ("@news", {}, {}),
        ("TrackNowcast", {"Nowcasting model": "dfm", "Series to nowcast": "gy", "Quarter": "2025Q1", "Quarterly data": "data",
                          "Monthly data": "monthly", "Days before the quarter's end": "90", "Save as": "flow"}, {}),
        ("ImportVintages", {"Vintage file": "{folder}/gdp_vintages.csv", "Preview as of": "2024-08-15", "Save the as-of data as": "aug",
                            "Save as": "archive"}, {}),
    ],
    "translate-an-eviews-program": [
        ("TranslateEViewsProgram", {"Program": "{folder}/consumption.prg", "Workfile data": "{folder}/macro.csv",
                                    "Date column": "obs", "Frequency": "Quarterly"}, {}),
        ("@run_as_steps", {}, {}),
    ],
    "estimate-the-effect-of-a-policy-change": [
        EXAMPLE,
        ("GenerateSeries", {"Data": "data", "New series name": "infl",
                            "Formula": '2 + 0.6*step("2021Q1") + 2*temporary("2021Q1", decay=0.85) + 0.25*normrnd(seed=1)',
                            "Keep up to date": False}, {}),
        ("FitEquation", {"Formula": "infl ~ 1", "Save as": "eq"}, {}),
        ("SaturateIndicators", {"Equation": "eq", "Step indicators (breaks)": True, "Target size (t-test level)": "0.01",
                                "Save as": "sat"}, {}),
        ("FitTransferFunction", {"Series": "infl", "Inputs (interventions or series)": 'step("2021Q1"), pulse("2021Q1")',
                                 "Inputs whose effect decays": 'pulse("2021Q1")', "Disturbance order (p, d, q)": "1, 0, 0",
                                 "Save as": "tf"}, {}),
        ("Forecast", {"Estimated model": "tf", "Forecast start": "2025Q1", "Forecast end": "2026Q4", "Save as": "fc"}, {}),
    ],
    "make-a-surveillance-heatmap": [
        ("LoadExample", {"Example dataset": "sample_macro", "Save as": "data"}, {}),
        ("LoadExample", {"Example dataset": "sample_monthly", "Save as": "monthly"}, {}),
        ("GenerateSeries", {"Data": "data", "New series name": "gy", "Formula": "400*dlog(y)"}, {}),
        ("GenerateSeries", {"Data": "monthly", "New series name": "gr", "Formula": "1200*dlog(retail)"}, {}),
        ("GenerateSeries", {"Data": "monthly", "New series name": "gip", "Formula": "1200*dlog(ip)"}, {}),
        ("GenerateSeries", {"Data": "monthly", "New series name": "gemp", "Formula": "1200*dlog(emp)"}, {}),
        ("ChooseKMeansClusters", {"Series": "gip, gr, gemp, pmi", "Data": "monthly", "Most clusters": "6", "Save as": "choice"}, {}),
        ("FitKMeans", {"Series": "gip, gr, gemp, pmi", "Data": "monthly", "Number of clusters": "3", "Save as": "regimes"}, {}),
        ("MakeSurveillanceHeatmap", {"Indicators": "gip, gr, gy, gemp, pmi", "Data": "monthly", "Data of another frequency": "data",
                                     "Colour by": "Percentile rank (0 to 100)", "Window (periods)": "60",
                                     "Higher is better for": "gip, gr, gy, gemp, pmi",
                                     "Groups of indicators": "activity: gip gr gy; labour: gemp; surveys: pmi",
                                     "Order of rows": "By clustering", "Show the last (periods)": "36",
                                     "K-means clusters as a band": "regimes", "Save as": "heatmap"}, {}),
    ],
    "build-a-qpm-forecast": [
        ("LoadExample", {"Example dataset": "sample_open_economy", "Save as": "data"}, {}),
        ("LoadTemplate", {"Template": "Quarterly projection model (open economy)", "Save as": "qpm"}, {}),
        ("StateSpaceForm", {"Model": "qpm", "Save as": "system"}, {}),
        ("KalmanFilter", {"State-space model": "system", "Data": "data", "Save as": "filtered"}, {}),
        ("SolveRationalExpectations", {"Equations": "qpm", "Save as": "sol"}, {}),
        ("@qpm_scenarios", {}, {}),
        ("CompareScenarios", {"Model": "sol", "Scenarios": "baseline, tighter", "Data": "filtered", "Start": "2025Q1",
                              "End": "2027Q4", "Save as": "comparison"}, {}),
        ("MakeRound", {"Forecast or solution": "fc", "Round name": "2025Q1 QPM baseline",
                       "Data used for this forecast": "filtered", "Variables": "y_gap, pi4, rs, z_gap", "Save as": "qpm_round"}, {}),
    ],
    "take-potential-output-into-a-qpm-round": [
        ("LoadExample", {"Example dataset": "sample_open_economy", "Save as": "data"}, {}),
        ("ConvertFrequency", {"Data": "data", "New frequency": "Annual", "Combine periods by": "Average", "Save as": "annual"}, {}),
        ("GenerateSeries", {"Data": "annual", "New series name": "obs_pi", "Formula": "obs_l_cpi - obs_l_cpi[-1]"}, {}),
        ("LoadTemplate", {"Template": "Multivariate filter (potential output, annual)", "Parameters": "unemployment=0, g_ss=3",
                          "Save as": "mvf"}, {}),
        ("EstimateModel", {"Model": "mvf", "Data": "annual", "Save as": "mvf_fit"}, {}),
        ("LoadTemplate", {"Template": "Quarterly projection model (open economy)", "Save as": "qpm"}, {}),
        ("StateSpaceForm", {"Model": "qpm", "Save as": "system"}, {}),
        ("SolveRationalExpectations", {"Equations": "qpm", "Save as": "sol"}, {}),
        ("KalmanFilter", {"State-space model": "mvf_fit", "Data": "annual", "Standard errors": True, "Save as": "potential"}, {}),
        ("KalmanFilter", {"State-space model": "system", "Data": "data", "Tunes": MVF_TUNES, "Tune standard deviations": MVF_TUNE_SD,
                          "Tune sources": "g_bar=potential", "Save as": "filtered"}, {}),
        ("DataContributions", {"Model": "system", "Data": "data", "Tunes": MVF_TUNES, "Tune standard deviations": MVF_TUNE_SD,
                               "Tune sources": "g_bar=potential", "Save as": "moved"}, {}),
        ("@qpm_forecast", {}, {}),
        ("MakeRound", {"Forecast or solution": "fc", "Round name": "2025Q1 QPM, MVF potential",
                       "Data used for this forecast": "filtered",
                       "Variables": "y_gap, pi4, rs, g_bar", "Save as": "qpm_round"}, {}),
        ("SaveRound", {"Round": "qpm_round", "Store folder": "rounds"}, {}),
    ],
    "evaluate-early-warning-signals": [
        ("LoadExample", {"Example dataset": "crisis_panel", "Save as": "panel"}, {}),
        ("EvaluateEarlyWarning", {"Indicators": "credit_gap, dsr, house_gap, reserves, spread", "Events": "crisis", "Data": "panel",
                                  "Horizon (periods)": "8", "Post-event periods left out": "4", "Weight on missed events (mu)": "0.9",
                                  "Save as": "ew"}, {}),
    ],
    "build-a-financial-conditions-index": [
        ("LoadExample", {"Example dataset": "fci_panel", "Save as": "panel"}, {}),
        ("BuildPartitions", {"Groups of series": "price_of_risk: corp_spread, bank_spread, equity_vol, sov_spread, equity_ret; leverage: credit_gap, "
                                       "house_gap; external: vix, fx_vol", "Data": "panel",
                             "Rises with": "price_of_risk: corp_spread; leverage: credit_gap; external: vix", "Save as": "fci"}, {}),
        ("AddToDataset", {"From": "fci", "Result to add": "index:price_of_risk", "Add to": "panel", "Name of the new series": "price_of_risk"}, {}),
        ("AddToDataset", {"From": "fci", "Result to add": "index:leverage", "Add to": "panel", "Name of the new series": "leverage"}, {}),
        ("AddToDataset", {"From": "fci", "Result to add": "index:external", "Add to": "panel", "Name of the new series": "external"}, {}),
        ("BuildGlobalIndex", {"Series": "price_of_risk", "Data": "panel", "Save as": "world"}, {}),
        ("FitAtRisk", {"Variable at risk": "growth", "Predictors": "price_of_risk, leverage, external", "Data": "panel",
                       "Horizons (periods)": "1, 4", "Distribution": "Interpolated", "Save as": "gar"}, {}),
        ("AtRiskScenarios", {"Model": "gar", "Scenarios": "stress: price_of_risk + 2; imf: price_of_risk * 1.5", "Entity": "C03",
                             "Save as": "what_if"}, {}),
        ("LoadExample", {"Example dataset": "fci_monthly", "Save as": "monthly"}, {}),
        ("FitDynamicFactor", {"Monthly series": "corp_spread, hy_spread, ted_spread, mortgage_spread, equity_vol, vix, cp_spread, bank_cds, "
                                                "repo_spread, broker_leverage", "Monthly data": "monthly", "Keep each series' full history": True,
                              "Save as": "nfci"}, {}),
    ],
    "check-whether-a-result-survives": [
        EXAMPLE,
        ("GenerateSeries", {"Data": "data", "New series name": "er", "Formula": "0.5*normrnd(seed=1)", "Keep up to date": False}, {}),
        ("GenerateSeries", {"Data": "data", "New series name": "ey", "Formula": "0.5*normrnd(seed=2)", "Keep up to date": False}, {}),
        ("GenerateSeries", {"Data": "data", "New series name": "ep", "Formula": "0.3*normrnd(seed=3)", "Keep up to date": False}, {}),
        ("GenerateSeries", {"Data": "data", "New series name": "gap", "Formula": "ey + 0.7*ey[-1] + 0.4*ey[-2] - 0.6*er[-1] - 0.8*er[-2] - 0.5*er[-3] - 0.2*er[-4]"}, {}),
        ("GenerateSeries", {"Data": "data", "New series name": "infl", "Formula": "2 + ep + 0.5*ep[-1] + 0.2*gap[-1]"}, {}),
        ("GenerateSeries", {"Data": "data", "New series name": "rate", "Formula": "2 + 1.5*(infl - 2) + 0.5*gap + er"}, {}),
        ("FitVAR", {"Series": "gap, infl, rate", "Lags": "bic", "Save as": "var"}, {}),
        ("SpecificationSensitivity", {**SENSITIVITY, "Quantity compared": "Response at a horizon", "Horizon": "2",
                                      "Bootstrap draws": "200", "Save as": "grid"}, {}),
        ("SpecificationSensitivity", {**SENSITIVITY, "Quantity compared": "Response path", "Horizon": "12", "Save as": "paths"}, {}),
    ],
    "estimate-a-policy-effect-with-treated-and-comparison-groups": [
        ("LoadExample", {"Example dataset": "policy_panel", "Save as": "data"}, {}),
        ("DifferenceInDifferences", {"Outcome": "y", "Treatment": "d", "Save as": "dd"}, {}),
        ("FitEventStudy", {"Outcome": "y", "Treatment": "d", "Save as": "event"}, {}),
        ("FitStaggeredDiD", {"Outcome": "y", "Treatment": "d", "Method": "Callaway and Sant'Anna",
                             "Comparison group": "Never treated", "Save as": "cs"}, {}),
        ("FitStaggeredDiD", {"Outcome": "y", "Treatment": "d", "Method": "Sun and Abraham", "Save as": "sa"}, {}),
        ("SetSample", {"Data": "data", "End": "2014"}, {}),
        ("DifferenceInDifferences", {"Outcome": "y", "Treatment": "d", "Save as": "dd_2014"}, {}),
        ("ExportReport", {"Results": "dd, cs, dd_2014", "Write to": "did.html", "Report title": "Policy effect"}, {}),
    ],
}

DEFAULTS = {("Save as", "dyn")}  # what a page leaves at its default, so does not name

# pages that are not walkthroughs, and why
SKIPPED: dict[str, str] = {
    "assess-debt-sustainability": "its dialogs are the pymetrix-fiscal plugin's own (Fiscal → Debt profile…, Debt "
                                  "sustainability…, Stress tests…), not core dialogs",
    "measure-central-bank-communication": "its dialogs are the pymetrix-text plugin's own (Text → Tone…, Topic model…, "
                                          "Conceptual complexity…, Text to time series…), not core dialogs",
    "load-data-with-browse-series": "its steps read from the data services (the ECB, FRED, the World Bank) over the "
                                    "network, and its first steps are in Data → Get data…, which is not a dialog "
                                    "with fields",
    "run-a-script-in-the-app": "its steps are done in a Code window (open a script file, ▶ Run, Run selection, Save), "
                               "not in dialogs",
    "translate-an-eviews-program": "its dialog is the pymetrix-eviews plugin's own, and its later steps are done in the "
                                   "EViews translation panel (Run as steps), not in dialogs",
}


# -- the steps that are not dialogs --------------------------------------------------------------------------------------

def _code_blocks(text: str) -> list[str]:
    return re.findall(r"^```python\n(.*?)^```", text, flags=re.M | re.S)


def _page(stem: str):
    from . import pages

    return next(p for p in pages() if p.path.stem == stem)


@dataclass(frozen=True)
class Raw:
    """A step in the app that is not a dialog: code typed in View → Immediate or run from a Code window, the model
    editor, the Report panel. ``item`` is the page's step (from 1) it is done in."""

    title: str
    item: int
    check: str  # what shows it is done, in the guide's check grammar ("object speed exists")
    code: Callable[[], tuple[str, ...]] = lambda: ()  # code typed or run, a statement each (a recorded step each)
    source: str = "immediate"  # where the code is run: "immediate" (View → Immediate) or "editor" (a Code window)
    command: str = ""  # the dialog that does it, when there is one (the model editor: DefineModel)
    settings: Callable[[Path], dict[str, Any]] = lambda folder: {}  # its fields, by name
    run: Callable[[Any, Path], None] | None = None  # what the step does, where it is not the code or the command


def _outline(session: Any, folder: Path) -> None:  # Add to report, the Report panel's Heading…, Text…, a caption; Export…
    from ..commands import ExportReport

    session.add_to_report("ecm")
    session.add_to_report("ecm", "Diagnostics", caption="Tests of the residuals")
    session.add_report_heading("The consumption function")
    session.move_report_item(2, 0)  # Up, twice: the heading first
    session.add_report_text("Consumption returns to its long-run ratio to output.")
    session.run(ExportReport.from_outline(session, path="consumption.html", title="Consumption", author="Forecasting team"))


def _run_as_steps(session: Any, folder: Path) -> None:  # the EViews translation panel's Run as steps
    from pymetrix_eviews.app import translations

    (cmd, translation), = translations(session)
    translation.run(session)


RAW: dict[str, Raw] = {
    "@typed": Raw("Type the speed of adjustment", 2, "object speed exists",
                  code=lambda: ("speed = -float(ecm.params['log(c[-1])'])",)),
    "@model_editor": Raw("Model editor: macro", 2, "object macro exists", command="DefineModel",
                         settings=lambda folder: {"text": files(_page("bring-in-an-eviews-model"))["macro.txt"],
                                                  "syntax": "eviews", "name": "macro"}),
    "@outline": Raw("Export the report outline", 4, "step ExportReport ran", run=_outline),
    "@first_block": Raw("Run the first block in a Code window", 1, "object model exists and object data exists",
                        code=lambda: (_code_blocks(_page("solve-a-large-backward-looking-model").text)[0],), source="editor"),
    "@news": Raw("Type the update and its news", 7, "object april exists and object news exists",
                 code=lambda: ("april = dfm.update(data, apr)", 'news = april.news(dfm, "gy")')),
    "@run_as_steps": Raw("Run as steps", 5, "object eq_c exists", run=_run_as_steps),
    "@qpm_scenarios": Raw("Type the scenarios and the baseline forecast", 6,
                          "object baseline exists and object tighter exists and object fc exists",
                          code=lambda: ("baseline = Scenario()",
                                        'tighter = Scenario(shift={"e_rs": {"2025Q1": 1.0}}, unanticipated=["e_rs"])',
                                        'fc = sol.solve(filtered, ("2025Q1", "2027Q4")).solved()')),
    "@qpm_forecast": Raw("Type the forecast from the filtered state", 12, "object fc exists",
                         code=lambda: ('fc = sol.solve(filtered, ("2025Q1", "2027Q4")).solved()',)),
}


def run_raw(name: str, session: Any, folder: Path) -> None:
    """Do the step ``name`` (``"@typed"``) in ``session`` as the page says: its code, its dialog's command, or its own."""
    raw = RAW[name]
    if raw.run is not None:
        raw.run(session, folder)
    elif raw.command:
        session.run(command_class(raw.command)(**raw.settings(folder)))
    else:
        for code in raw.code():
            session.run_code(code, raw.source)


# -- the dialogs' commands, from the fields as the page names them ------------------------------------------------------

class StepError(SpecificationError):
    """A step whose fields are not the dialog's."""


def command_class(name: str) -> type:
    """A dialog's command class by its class name (``FitEquation``); a plugin's (the EViews translation) when installed."""
    from ..commands import COMMANDS

    if name in COMMANDS:
        return COMMANDS[name].cls
    if name == "TranslateEViewsProgram":
        from pymetrix_eviews.app import TranslateEViewsProgram

        return TranslateEViewsProgram
    from .._macro import DIALOG_NAMES, INSTALL

    if name in DIALOG_NAMES:  # Import IRIS file…, Model editor…: the DSGE dialogs, where the plugin is not installed
        raise StepError(f"no dialog {name!r}: it is in the pymetrix-macro plugin ({INSTALL})")
    raise StepError(f"no dialog {name!r}")


def _value(spec: Any, shown: Any) -> Any:
    """A field's value from what the dialog shows: a fixed choice by its words, a number field's number, a ticked box,
    else the text typed."""
    if isinstance(shown, bool):
        if spec.kind != "checkbox":
            raise StepError(f"{spec.label} is not a box to tick")
        return shown
    if spec.choices:
        found = [c for c in spec.choices if spec.display(c) == shown]
        if not found:
            raise StepError(f"{spec.label}: {shown!r} is not one of {[spec.display(c) for c in spec.choices]}")
        return found[0]
    if spec.kind == "number":
        return float(shown) if "." in shown else int(shown)
    return shown


def field_values(cls: type, fields: dict[str, Any], sub: dict[str, Any], folder: Path | str = ".") -> dict[str, Any]:
    """The command's arguments, by name, from its fields as the dialog labels them (``{"Save as": "fit"}``) and those
    of its settings sub-form, which become the one text field the dialog writes them to (``"lags=4"``)."""
    from ..forms import form_spec
    from ..plugins import registry

    specs = {s.label: s for s in form_spec(cls)}
    values: dict[str, Any] = {}
    for label, shown in fields.items():
        if label not in specs:
            raise StepError(f"{cls.__name__} has no field {label!r}")
        values[specs[label].name] = _value(specs[label], shown.format(folder=Path(folder).as_posix()) if isinstance(shown, str) else shown)
    if sub:  # the settings sub-form of the choice made (the test, the method, the solver)
        options = next(s for s in specs.values() if s.kind == "options")
        chosen = values.get(options.depends_on, next(s for s in specs.values() if s.name == options.depends_on).default)
        owner = registry(options.source or "tests").get(chosen).obj
        subspecs = {s.label: s for s in form_spec(owner)}
        parts = []
        for label, shown in sub.items():
            if label not in subspecs:
                raise StepError(f"{owner.__name__} has no setting {label!r}")
            parts.append(f"{subspecs[label].name}={_value(subspecs[label], shown)!r}")
        values[options.name] = ", ".join(parts)
    return values


def command(name: str, fields: dict[str, Any], sub: dict[str, Any], folder: Path | str = ".") -> Any:
    """A step of ``STEPS`` as its dialog's command."""
    cls = command_class(name)
    return cls(**field_values(cls, fields, sub, folder))


# -- the page: its files, its numbered steps, and which of them each command is ------------------------------------------

def files(page: Any) -> dict[str, str]:
    """The files the page shows in ```text <name> blocks (indented in a list item or not), as written."""
    out = {}
    for m in re.finditer(r"^([ \t]*)```text ([^\s`]+)[ \t]*\n(.*?)^\1```", page.text, flags=re.M | re.S):
        out[m.group(2)] = textwrap.dedent(m.group(3))
    return out


def write_files(page: Any, folder: Path | str) -> list[Path]:
    """Write the page's files into ``folder`` (made if need be); returns their paths."""
    folder = Path(folder)
    out = []
    for name, content in files(page).items():
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(content, encoding="utf-8")
        out.append(folder / name)
    return out


def files_folder(page: Any) -> Path:
    """Where a walkthrough keeps the page's files: ``howto/<page>`` in ``~/.pymetrix`` (or ``$PYMETRIX_HOME``)."""
    base = os.environ.get("PYMETRIX_HOME") or os.path.join(Path.home(), ".pymetrix")
    return Path(base) / "howto" / page.path.stem


def _section(page: Any, title: str) -> str:
    found = re.search(rf"^## {re.escape(title)}\n(.*?)(?=^## |\Z)", page.text, re.MULTILINE | re.DOTALL)
    return found.group(1).strip() if found else ""


def app_items(page: Any) -> list[str]:
    """The numbered steps of the page's "In the app" section, each as one paragraph of Markdown."""
    items: list[list[str]] = []
    for line in _section(page, "In the app").splitlines():
        m = re.match(r"^\d+\.\s+(.*)$", line)
        if m:
            items.append([m.group(1)])
        elif items and line.startswith((" ", "\t")) and line.strip():
            items[-1].append(line.strip())
        elif items and not line.strip():
            items.append([])  # a blank line ends the item
    return [" ".join(i) for i in items if i]


def _flat(text: str) -> str:
    """Prose as one line, without Markdown's backticks and bold: for finding what it names."""
    return re.sub(r"\s+", " ", text.replace("`", "").replace("**", ""))


def said(label: str, shown: Any) -> str:
    """What the page writes for a field: "Label: value", "Label ticked" or "Label unticked" ("" for a field left at its
    default)."""
    if isinstance(shown, bool):
        return f"{label} {'ticked' if shown else 'unticked'}"
    if (label, shown) in DEFAULTS:
        return ""
    return f"{label}: {Path(shown).name if str(shown).startswith('{folder}') else shown}"


_KEYS = ("Save as", "New series name")  # a field whose value names what the step makes: it places the step


def placement(stem: str) -> list[int]:
    """For each of the page's ``STEPS``, the numbered step of the page (from 0) it is done in: the one that names its
    result ("Save as: fit"), else the one that names most of its fields, never before the step before it."""
    page = _page(stem)
    items = [_flat(t) for t in app_items(page)]
    out: list[int] = []
    for name, fields, sub in STEPS[stem]:
        start = out[-1] if out else 0
        if name.startswith("@"):
            out.append(RAW[name].item - 1)
            continue
        key = next((said(k, fields[k]) for k in _KEYS if k in fields and said(k, fields[k])), "")
        where = [i for i in range(start, len(items)) if key and re.search(re.escape(key) + r"(?!\w)", items[i])]
        if not where:
            texts = [s for s in (said(k, v) for k, v in {**fields, **sub}.items()) if s]
            counts = [(sum(t in items[i] for t in texts), -i) for i in range(start, len(items))]
            where = [-max(counts)[1]] if counts and max(counts)[0] else []
        if not where:
            raise StepError(f"{stem}: no step of the page names {name} with {fields}")
        out.append(where[0])
    return out


# -- walkthroughs --------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class WalkthroughStep:
    """A step of a walkthrough: what to do (the page's words), the dialog and its fields by name, and its check."""

    title: str
    text: str
    item: int  # the page's numbered step (from 1)
    command: str = ""  # a dialog's command class name ("" for a step that only reads a result)
    settings: dict[str, Any] = field(default_factory=dict)  # its fields, by name
    check: str = ""  # in the guide's check grammar ("" for a step that only reads a result)
    why: str = ""
    look: str = ""


@dataclass(frozen=True)
class Walkthrough:
    """A task page as a walkthrough: an introduction, its steps in the app, and the page's checks of the result."""

    page: Any  # the pymetrix.howto.Page
    intro: tuple[tuple[str, str], ...]  # (title, Markdown) pages before step 1
    steps: tuple[WalkthroughStep, ...]
    closing: str
    files: dict[str, str] = field(default_factory=dict)  # the page's files: name -> text, written to ``folder``
    folder: Path | None = None

    @property
    def title(self) -> str:
        return self.page.title


def walkthrough_pages() -> list:
    """The pages that are walkthroughs, in their order (those with steps in ``STEPS``, less ``SKIPPED``)."""
    from . import pages

    return [p for p in pages() if p.path.stem in STEPS and p.path.stem not in SKIPPED]


_LINK = re.compile(r"\[([^\]]*)\]\(([^)\s]+)\)")


def _plain_links(text: str) -> str:
    """Links as their text (the guide's text shows no help or repository links), web links kept."""
    return _LINK.sub(lambda m: m.group(0) if m.group(2).startswith(("http://", "https://")) else m.group(1), text)


def _sentences(text: str) -> list[str]:
    """A paragraph's sentences: split after ". " (or ".) ") before a capital, never inside a code span."""
    out, buf, code = [], [], False
    i = 0
    while i < len(text):
        ch = text[i]
        buf.append(ch)
        if ch == "`":
            code = not code
        elif (not code and ch in ".)" and text[i - 1:i + 1] != ".." and i + 2 < len(text) and text[i + 1] == " "
              and (text[i] == "." or text[i - 1] == ".") and (text[i + 2].isupper() or text[i + 2] in "▶(")):
            out.append("".join(buf).strip())
            buf = []
        i += 1
    if "".join(buf).strip():
        out.append("".join(buf).strip())
    return out


def _check(cls: type, name: str, fields: dict[str, Any], values: dict[str, Any], made: list[str]) -> str:
    """The check that the step's result exists: its object, its new series, or the step itself run on its object."""
    if fields.get("Save as"):
        return f"object {fields['Save as']} exists"
    if fields.get("New series name") and fields.get("Data"):
        return f"series {fields['New series name']} in {fields['Data']}"
    on = next((v for v in values.values() if isinstance(v, str) and v in made), "")
    return f"step {name} ran" + (f" on {on}" if on else "")


def _title_of(cls: type, fields: dict[str, Any], values: dict[str, Any]) -> str:
    from ..commands import COMMANDS
    from ..wording import dialog_title

    info = COMMANDS.get(cls.__name__)  # the menu's words, as the page writes them ("Equation", "Forecast")
    title = info.menu.rsplit("/", 1)[-1].rstrip(".… ") if info and info.menu else dialog_title(cls)
    what = next((fields[k] for k in ("Save as", "New series name", "Write to") if fields.get(k)), "") or next(
        (Path(v).name for v in fields.values() if isinstance(v, str) and v), "")
    return f"{title}: {what}" if what else title


def _short(text: str, width: int = 56) -> str:
    """A step's title from its text: the first clause, shortened at a word."""
    first = re.split(r"(?<=[.:])\s", _flat(text), maxsplit=1)[0].rstrip(".:")
    first = first[0].upper() + first[1:] if first else first
    if len(first) <= width:
        return first
    return first[:width].rsplit(" ", 1)[0].rstrip(",;") + "…"


def _results(page: Any) -> list[str]:
    """The bullets of the page's "Check the result", each as one line."""
    bullets: list[list[str]] = []
    for line in _section(page, "Check the result").splitlines():
        if line.startswith("- "):
            bullets.append([line[2:]])
        elif bullets and line.strip():
            bullets[-1].append(line.strip())
    return [" ".join(b) for b in bullets]


def _mentions(bullet: str, name: str) -> bool:
    """The bullet names the object in code: `ecm`, `bg.reject(0.05)`, `baseline.data_end`."""
    return any(re.match(rf"{re.escape(name)}($|[.\[(])", span) for span in re.findall(r"`([^`]+)`", bullet))


def walkthrough(page: Any, folder: Path | str | None = None) -> Walkthrough:
    """The page as a walkthrough. Its files (``text <name>`` blocks) are named in ``folder`` (by default
    ``files_folder(page)``), where the guide writes them before a step needs them."""
    from . import pages

    if isinstance(page, str):
        page = next(p for p in pages() if p.path.stem == page or p.id == page)
    stem = page.path.stem
    if stem in SKIPPED or stem not in STEPS:
        raise StepError(f"{page.title}: no walkthrough ({SKIPPED.get(stem, 'no steps in the app are written for it')})")
    folder = Path(folder) if folder is not None else files_folder(page)
    page_files = files(page)
    items = app_items(page)
    where = placement(stem)
    by_item: dict[int, list[int]] = {}
    for k, i in enumerate(where):
        by_item.setdefault(i, []).append(k)
    results = _results(page)
    used: set[int] = set()
    steps: list[WalkthroughStep] = []
    made: list[str] = []
    for i, item in enumerate(items):
        item = _plain_links(item)
        mine = by_item.get(i, [])
        if not mine:  # a step that reads the result, or is done outside the dialogs
            steps.append(WalkthroughStep(_short(item), item, i + 1))
            continue
        sentences = _sentences(item)
        flat = [_flat(s) for s in sentences]
        last = -1  # the sentence that named the step before
        planned = []
        keys = []  # the sentence that names each step's result, where one does
        for k in mine:
            name, fields, sub = STEPS[stem][k]
            key = next((said(f, fields[f]) for f in _KEYS if f in fields and said(f, fields[f])), "")
            keys.append(next((j for j in range(len(flat)) if key and re.search(re.escape(key) + r"(?!\w)", flat[j])), None))
        for k in mine:
            name, fields, sub = STEPS[stem][k]
            if name.startswith("@"):  # the whole of what is left of the paragraph
                planned.append((k, last + 1 if last + 1 < len(sentences) else max(last, 0), len(sentences) - 1))
                last = len(sentences) - 1
                continue
            texts = [s for s in (said(f, v) for f, v in {**fields, **sub}.items()) if s]
            key = next((said(f, fields[f]) for f in _KEYS if f in fields and said(f, fields[f])), "")
            here = [j for j in range(max(last, 0), len(flat)) if key and re.search(re.escape(key) + r"(?!\w)", flat[j])]
            if not here:
                counts = [(sum(t in flat[j] for t in texts), -j) for j in range(max(last, 0), len(flat))]
                here = [-max(counts)[1]] if counts else [max(last, 0)]
            b = here[0]
            stop = next((j for j in keys[mine.index(k) + 1:] if j is not None and j > b), len(flat))
            b = max([b] + [j for j in range(b + 1, stop) if any(t in flat[j] for t in texts)])  # its fields named after
            if last < 0:  # the first: from the first sentence that names a menu or one of its fields
                a = next((j for j in range(b + 1) if "→" in flat[j] or any(t in flat[j] for t in texts)), b)
            else:
                a = last + 1 if b > last else b
            planned.append((k, a, b))
            last = b
        lead = " ".join(sentences[:planned[0][1]])  # before the first instruction: why it is done
        tail = " ".join(sentences[last + 1:])  # after the last: what the result shows
        for n, (k, a, b) in enumerate(planned):
            name, fields, sub = STEPS[stem][k]
            text = " ".join(sentences[a:b + 1])
            why = lead if n == 0 else ""
            look = tail if n == len(planned) - 1 else ""
            if name.startswith("@"):
                raw = RAW[name]
                codes = raw.code()
                made += re.findall(r"object (\w+) exists", raw.check)
                if raw.command:
                    steps.append(WalkthroughStep(raw.title, item, i + 1, raw.command, raw.settings(folder), raw.check, why, look))
                elif codes:
                    for c, code in enumerate(codes):
                        names = sorted({t.id for node in ast.walk(ast.parse(code)) if isinstance(node, ast.Assign)
                                        for t in node.targets if isinstance(t, ast.Name)})
                        check = raw.check if len(codes) == 1 else " and ".join(f"object {x} exists" for x in names) or raw.check
                        where_ = "in View → Immediate" if raw.source == "immediate" else "in a Code window (File → New script), then ▶ Run"
                        shown = f"{item}\n\nThe code, to type or paste {where_}:\n\n```python\n{code.rstrip()}\n```"
                        steps.append(WalkthroughStep(raw.title if len(codes) == 1 else f"Type {names[0] if names else 'the code'}",
                                                     shown, i + 1, "RunCode", {"code": code, "source": raw.source}, check,
                                                     why if c == 0 else "", look if c == len(codes) - 1 else ""))
                else:
                    steps.append(WalkthroughStep(raw.title, item, i + 1, "", {}, raw.check, why, look))
                continue
            cls = command_class(name)
            values = field_values(cls, fields, sub, folder)
            check = _check(cls, name, fields, values, made)
            saved = fields.get("Save as") or ""
            notes = [r for r in range(len(results)) if r not in used and saved and _mentions(results[r], saved)
                     and not any(_mentions(results[r], STEPS[stem][later][1].get("Save as", "") or "\x00")
                                 for later in range(k + 1, len(STEPS[stem])))]
            used |= set(notes)
            look = " ".join([look] + [_plain_links(results[r]) for r in notes]).strip()
            steps.append(WalkthroughStep(_title_of(cls, fields, values), text, i + 1, cls.__name__, values, check, why, look))
            if saved or fields.get("New series name"):
                made.append(saved or fields["New series name"])
    lead = re.split(r"^## ", page.text.split("\n", 1)[1] if page.text.startswith("#") else page.text, maxsplit=1, flags=re.M)[0]
    intro = [("What you will do", _plain_links(lead.strip()))]
    before = _plain_links(_section(page, "Before you start"))
    if page_files:
        before += (f"\n\nThe files this page uses ({', '.join(f'`{n}`' for n in page_files)}) are written to `{folder.as_posix()}` "
                   "when a step needs them.")
    before += ("\n\nEach step names its dialog and the fields to fill in. **Open…** opens the dialog filled in: look at "
               "it, change it or not, and press OK. **Show me** runs the step as written. A step is ticked once its "
               "result is in the workspace; Undo takes the tick back.")
    intro.append(("Before you start", before.strip()))
    closing = _plain_links(_section(page, "Check the result"))
    closing = ("## Check the result\n\n" + closing + "\n\n" if closing else "") + (
        f"The whole page, with the same steps in code and what goes wrong: Help → How do I… → {page.title}. "
        "View → Script shows the steps you ran as code.")
    return Walkthrough(page, tuple(intro), tuple(steps), closing, page_files, folder if page_files else None)
