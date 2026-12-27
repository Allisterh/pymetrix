"""Demo projects: a session built step by step from the app's own commands, ready to explore.

    s = pymetrix.demo("forecast_round")      # File > Examples > Open demo project in the app
    s.script()                               # every step as Python
    demos()                                  # the names

Each demo runs the same commands as its course material, so its history, generated script, views and
provenance are those of a real session, and it can be saved, reopened and replayed like any project.
"""

from __future__ import annotations

import json
from typing import Any

from .errors import NotFoundError, SpecificationError
from ._maturity import maturity

__all__ = ["demo", "demos", "headline", "missing", "needs", "title"]

_DEMOS = {
    "forecast_round": "Where are US growth and inflation heading over the next two years, and what does judgement add? Lab 3 "
                      "on US data (FRED, as published by 11 December 2026): a VAR in GDP growth, PCE inflation and the federal "
                      "funds rate (estimated on 1985Q1-2019Q4) forecasts 2026Q4-2028Q3 with a fan; the 2026Q3 round adds an "
                      "illustrative judgement with its reason and source; the round made four quarters earlier, its "
                      "revisions and its scores against the outturns; the report's outline. pymetrix.demo(\"forecast_round\", "
                      "live=True) reads FRED.",
    "forecast_comparison": "Can we tell which forecast of US inflation is best? The forecasting course's labs F1-F4 on US "
                           "data (FRED, as published by 11 December 2026): four rival forecasts of PCE inflation one "
                           "quarter ahead (the prevailing mean, an AR(4), the AR(4) with the output gap, simple "
                           "exponential smoothing), each re-estimated on an expanding window and scored on 2000Q1-2019Q4; "
                           "Diebold-Mariano and Clark-West tests, which disagree on the nested pair; an equal-weight "
                           "combination; and the densities' PITs, Berkowitz and coverage tests. A class built on it: "
                           "https://docs.pymetrix.org/teaching-forecasting/. pymetrix.demo(\"forecast_comparison\", "
                           "live=True) reads FRED.",
    "consumption": "How much of an extra dollar of income do US households spend? Lecture 1 on US data (FRED, 1960Q1-2026Q3, "
                   "as published by 11 December 2026): a static consumption function and its diagnostics (Breusch-Godfrey, "
                   "White, CUSUM), a dynamic one and an error-correction model with wealth (short- and long-run marginal "
                   "propensities to consume), the propensity over 40-quarter rolling windows, and a forecast of spending "
                   "since 2020 from income. pymetrix.demo(\"consumption\", live=True) reads FRED.",
    "nk_estimation": "How strongly has the Fed responded to inflation? A New Keynesian model estimated on US data (FRED, "
                     "1985Q1-2019Q4, as published by 11 December 2026): the CBO output gap, PCE inflation and the federal "
                     "funds rate; AR(1) demand and cost-push shocks, priors from Smets and Wouters (2007) with their sources; "
                     "the posterior mode, Metropolis-Hastings (3000 draws, 2 chains), the posterior of the response to "
                     "inflation against its prior, identification, each observed series' contribution and impulse responses "
                     "with posterior bands. pymetrix.demo(\"nk_estimation\", live=True) reads FRED.",
    "policy_and_nonlinear": "Monetary policy at the zero lower bound: how long does a demand shock the size of 2008-09 keep "
                            "the policy rate at the floor? A calibrated New Keynesian model with a lower bound on the rate "
                            "(OccBin), a source for every value, beside the federal funds rate and PCE inflation of 2006-2016 "
                            "(FRED): the shock sized so the rate without the bound falls as far as the Fed's cut of 2007-09, "
                            "its cost with and without the bound, optimal policy under commitment and discretion, the best "
                            "simple rule, the time at the floor as the shock's persistence varies, and a growth model at "
                            "second order. An illustrative calibration, not an estimate of the episode. "
                            "pymetrix.demo(\"policy_and_nonlinear\", live=True) reads FRED.",
    "capital_inflows": "Which emerging markets saw unusual capital inflows? IMF balance of payments data for 56 emerging markets "
                       "(the IMF's emerging market and middle-income economies with quarterly data, 2000Q1-2026Q2): how many of "
                       "four published rules flag a surge, or a sudden stop, in each country, in gross inflows and in net flows; one "
                       "reading traced back to its four rules; each country's inflows against its own history, by region, and the "
                       "group's inflows by type. Rerun it all in Python from History or Script.",
    "debt_sustainability": "Public debt sustainability of Brazil, India, Italy, Japan and South Africa (IMF World Economic "
                           "Outlook, 2000-2031), with the pymetrix-fiscal plugin: what drove each country's debt since 2000, "
                           "the WEO's baseline to 2031 with each assumption's source, the Debt Dynamics Tool's stress "
                           "tests, and the cyclically adjusted and structural balances.",
    "treasury_curve": "How unusual was the US Treasury curve's inversion of 2022-25, and what does the curve say now? "
                      "Constant-maturity Treasury yields, 3 months to 30 years (the Federal Reserve's H.15 via FRED, "
                      "monthly, 1982-2026), with the pymetrix-finance plugin: the 10-year less 3-month spread beside the "
                      "NBER's recessions (the longest run of inversion since 1982, its depth, and what followed the "
                      "earlier ones), the Nelson-Siegel level, slope and curvature of every month's curve, and a dynamic "
                      "Nelson-Siegel model estimated by the Kalman filter on 2000-2026 with its forecast of the curve a "
                      "year ahead. pymetrix.demo(\"treasury_curve\", live=True) reads FRED.",
    "gdp_nowcast": "A real-time nowcast of US real GDP growth in 2025Q2 from five monthly indicators (payrolls, industrial "
                   "production, retail sales, housing starts, real consumption): bridge equations (linear; and with an "
                   "interaction of payrolls and consumption, its missing months forecast by a VAR of the indicators together) "
                   "and a dynamic factor model; the quarter's nowcast tracked release by release on the data as published "
                   "each day (ALFRED's vintages, each figure on its actual release day) with order-free (Shapley) news by "
                   "release, exploratory real-time backtests of 2022Q1-2025Q1 up to the day before GDP's first release, "
                   "scored against it, and the nowcast's band from the backtest's past errors. The data are snapshots of "
                   "FRED and ALFRED installed with pymetrix (pymetrix.demo(\"gdp_nowcast\", live=True) reads them live).",
    "qpm": "A quarterly projection model (QPM) for Canada, from Statistics Canada's and FRED's data to 2026Q3: Berg, Karam "
           "and Laxton's model with the multivariate filter's labour block (Okun's law and a NAIRU), calibrated with a "
           "source for every value (the Bank of Canada's potential growth and "
           "neutral rate), its four main shock sizes estimated; the Kalman filter's output gap, neutral real rate and "
           "trend real exchange rate, with the multivariate filter's potential growth as soft tunes; a forecast to 2029 "
           "with a fan chart and a judgemental balance of risks; a policy rate held at 2.48% in 2026Q4 and 2.75% in "
           "2027Q1 (the Bank's decisions to December 2026) against the rule's baseline; and policy-rule benchmarks. It "
           "opens on the question: how much slack did Canada have in 2026Q3?",
}

_HEADLINES = {  # the windows the app opens with a demo, the last on top, each on the view that shows the work; a note
    "forecast_round": ((("var", "Summary"), ("forecast_round", "Judgement"), ("outlook", "Figure")),
                       "US growth and inflation to 2028Q3; behind: judgement, VAR; see revisions, scores"),
    "forecast_comparison": ((("dm_mean_ar", "Result"), ("cw_mean_ar", "Result"), ("forecasts", "Figure")),
                            "forecasts and outturns, 2000-19; behind: Clark-West (cw_mean_ar), dm_mean_ar"),
    "consumption": ((("static", "Diagnostics"), ("ecm", "Summary"), ("extra_dollar", "Figure")),
                    "how much of an extra dollar US households spend; behind: ecm, and static's Diagnostics"),
    "nk_estimation": ((("identification", "Identification"), ("posterior", "Summary"), ("fed_response", "Figure")),
                      "how strongly the Fed responded to inflation; behind: posterior, identification"),
    "policy_and_nonlinear": ((("runs", "Graph"), ("cost", "Figure"), ("floor", "Figure")),
                             "how long at the floor (illustrative); behind it: cost, runs (persistence)"),
    "capital_inflows": ((("surges_heatmap", "Latest"),),
                        ("the latest surge signals are open: how many of four published rules flag a surge of gross inflows "
                         "in each country now; Graph is their history (Graph: <region>, one region's), and the notes under "
                         "the table say where to go next")),
    "debt_sustainability": ((("stress_ZAF", "Stress tests"), ("rg_heatmap", "Graph"), ("debt_paths", "Figure")),
                            ("debt paths open; behind them: why does South Africa's debt rise under the growth shock? "
                             "(stress_ZAF, growth_ZAF)")),
    "treasury_curve": ((("dns", "Forecast"), ("curve", "Graph"), ("inversion", "Figure")),
                       "the longest inversion since 1982; behind: curve (level, slope), dns (a year ahead)"),
    "gdp_nowcast": ((("nowcast_bt", "Graph"), ("nowcast_bands", "Graph"), ("tracking", "Waterfall")),
                    ("what moved the US GDP nowcast for 2025Q2 is open: each release's order-free (Shapley) contribution, "
                     "on the data as published each day. Next: the tracking's News (each figure's release day, month, "
                     "first-published reading, expected reading and contribution in GDP points) and News flow; "
                     "nowcast_bands, the eve's nowcast with its 80% band from 13 past errors; nowcast_bt, the exploratory "
                     "backtest against an AR(1) (linear_bt, the linear bridge on the same days)")),
    "qpm": ((("slack", "Figure"),),  # short enough for the status bar at 1366 pixels; the chart's footnote says the rest
            "how much slack in 2026Q3 (revised data); its footnote gives the tunes and where to go next"),
}

_TITLES = {  # each demo's name for people (the Start window's Demos task); the id is what code uses
    "forecast_round": "Forecast round",
    "forecast_comparison": "Comparing forecasts",
    "consumption": "Consumption function",
    "nk_estimation": "New Keynesian estimation",
    "policy_and_nonlinear": "Monetary policy at the zero lower bound",
    "capital_inflows": "Capital inflows to emerging markets",
    "debt_sustainability": "Debt sustainability",
    "treasury_curve": "Treasury yield curve",
    "gdp_nowcast": "Real-time GDP nowcast",
    "qpm": "Quarterly projection model for Canada",
}

_NEEDS = {  # the dialogs (pymetrix.commands names) each demo's steps run: missing() checks they can be had
    "forecast_round": ("LoadData", "LoadFromConnector", "ConvertFrequency", "AddSeriesFrom", "GenerateSeries", "SeriesInfo",
                       "FitVAR", "Forecast", "MakeRound", "AdjustRound", "RoundRevisions", "ScoreRound", "FigureOptions"),
    "forecast_comparison": ("LoadData", "LoadFromConnector", "ConvertFrequency", "AddSeriesFrom", "GenerateSeries", "SeriesInfo",
                            "FitEquation", "FitExponentialSmoothing", "RunBacktest", "CompareBacktests", "CombineForecasts",
                            "PlotBacktests"),
    "consumption": ("LoadData", "LoadFromConnector", "ConvertFrequency", "AddSeriesFrom", "GenerateSeries", "SeriesInfo",
                    "FitEquation", "RunTest", "FitRolling", "AddToDataset", "PlotSeries", "Forecast"),
    "nk_estimation": ("LoadData", "LoadFromConnector", "ConvertFrequency", "AddSeriesFrom", "GenerateSeries", "SeriesInfo",
                      "LoadTemplate", "EstimateModel", "RunMCMC", "FigureOptions", "CheckIdentification", "DataContributions"),
    "policy_and_nonlinear": ("LoadData", "LoadFromConnector", "ConvertFrequency", "GenerateSeries", "SeriesInfo", "PlotSeries",
                             "LoadTemplate", "OccasionallyBinding", "AddToDataset", "SolveOptimalPolicy", "OptimalSimpleRule",
                             "ParameterSweep", "SolveSecondOrder"),
    "capital_inflows": ("LoadExample", "LoadFromConnector", "AddSeriesFrom", "GenerateSeries", "ToWide", "MakeSurveillanceHeatmap",
                        "AggregateEntities", "Filter"),
    "debt_sustainability": ("LoadExample", "LoadFromConnector", "GenerateSeries", "SeriesInfo", "Slice", "ToWide", "RenameSeries", "PlotSeries",
                            "MakeSurveillanceHeatmap", "DebtProfileDialog", "DebtHistory", "DebtSustainability",
                            "DebtStressTests", "CyclicallyAdjustedBalance"),
    "treasury_curve": ("LoadExample", "LoadFromConnector", "RenameSeries", "GenerateSeries", "SeriesInfo", "PlotSeries",
                       "SetSample", "FitYieldCurve", "FitDynamicNelsonSiegel"),
    "gdp_nowcast": ("LoadData", "LoadFromConnector", "ImportVintages", "ReadVintages", "GenerateSeries", "SeriesInfo", "ReleaseCalendarFromVintages",
                    "DataAsOf", "FitBridge", "FitDynamicFactor", "BacktestNowcasts", "NowcastBands", "TrackNowcast"),
    "qpm": ("LoadExample", "LoadFromConnector", "ConvertFrequency", "AddSeriesFrom", "GenerateSeries", "SeriesInfo", "LoadTemplate",
            "SolveRationalExpectations", "ModelImpulseResponses", "EstimateModel", "KalmanFilter", "PlotSeries", "ForecastModel", "MakeFanChart", "CompareScenarios", "PolicyRuleBenchmarks"),
}

# dialogs a plugin gives (not pymetrix.commands names): the plugin, the module that defines them and how to install it
_PLUGIN_DIALOGS = {name: "fiscal" for name in ("DebtProfileDialog", "DebtHistory", "DebtSustainability", "DebtStressTests",
                                               "CyclicallyAdjustedBalance")}
_PLUGIN_DIALOGS.update({name: "finance" for name in ("FitYieldCurve", "FitDynamicNelsonSiegel")})
_PLUGINS = {"fiscal": ("pymetrix-fiscal", "pymetrix_fiscal.app", 'python -m pip install "pymetrix[fiscal]" (in a clone of '
                                                                  "pymetrix: python -m pip install -e packages/pymetrix-fiscal)")}
_PLUGINS["finance"] = ("pymetrix-finance", "pymetrix_finance.app", 'python -m pip install "pymetrix[finance]" (in a clone of '
                                                                    "pymetrix: python -m pip install -e packages/pymetrix-finance)")

# The 56 of em_capital_flows by the WEO's regions: the IMF's emerging market and middle-income economies (World Economic
# Outlook, April 2026, statistical appendix Table E) whose quarterly gross inflows are complete from 2014Q4 to 2025Q4
_EM = {"Emerging and Developing Asia": "CHN IDN IND LKA MNG MYS PHL THA WSM",
       "Emerging and Developing Europe": "ALB BGR BIH BLR HUN KOS MKD MNE POL ROU RUS SRB TUR UKR",
       "Latin America and the Caribbean": "ABW ARG BOL BRA CHL COL CRI DOM ECU GTM JAM MEX PAN PER PRY SLV URY VEN",
       "Middle East and Central Asia": "ARM AZE EGY GEO IRQ JOR KAZ LBN PAK QAT",
       "Sub-Saharan Africa": "AGO CPV NAM SYC ZAF"}
_COVERED = 0.95  # totals over the countries: in a quarter those reporting have at least this share of the group's GDP
# how the capital inflows demo's heatmaps are made, for their About views (paragraphs separated by blank lines)
_ABOUT = """Data. The IMF's balance of payments (quarterly, US dollars) and the World Economic Outlook's GDP in US dollars
(annual, the year's GDP in each of its quarters), read through the IMF's SDMX data service. Opened as a demo, the two
reads are snapshots installed with pymetrix (their Provenance says when they were read and when the IMF last updated
them), so the demo opens without the network; pymetrix.demo("capital_inflows", live=True) reads the IMF instead, and
File > Refresh data... then brings every result up to date (countries=[...] for other economies).

Gross inflows are non-residents' net incurrence of liabilities (direct, portfolio debt, portfolio equity and other
investment), less the IMF's SDR allocations of 2009 and 2021, which are official, not market flows: foreigners' flows.
Net flows are inflows less residents' outflows (their net acquisition of assets abroad), reserves and derivatives left
out. Both are 4-quarter sums, % of GDP.

Four published rules, adapted: Forbes and Warnock (2012): the year-on-year change in 4-quarter inflows more than two
standard deviations above its mean over the last 20 quarters; Ghosh, Qureshi, Kim and Zalduendo (2014): inflows % of
GDP in the top 30% of both the country's own readings and all the countries' (threshold), and in the highest of three
k-means clusters of the country's readings (clusters); Hamilton's (2018) regression filter: the cycle more than one of
the country's standard deviations above trend. Sudden stops are the same rules at the other end. Each rule is applied
to each country's own data from 2000; a count is blank until all four can be applied.

Historical flags, not monitoring at the time: Ghosh et al.'s rules and the Hamilton filter use the whole sample, so a
quarter's flags can change when later quarters arrive, even if no old reading is revised; Forbes and Warnock's use only
the quarters up to it.

Agreement, not severity: a count says how many rules agree, not how large the inflow is; the inflows heatmap shows how
far each reading is from the country's own 2008Q4-2019Q4 average, in its standard deviations. The rules share the data
(Ghosh et al.'s two most of all), and a country with a short history has few readings to be unusual against."""
_US_MONTHLY = {"payems": "payrolls", "indpro": "ip", "rsafs": "retail", "houst": "starts", "pcec96": "consumption"}  # FRED ID -> growth
_US_TRACKED, _US_AS_OF, _US_EVE = "2025Q2", "2025-07-30", "2025-07-29"  # the quarter, its GDP's advance estimate, the day before
_US_BACKTEST = ("2022Q1", "2025Q1")  # the quarters the backtest nowcasts: after the pandemic, up to the one before
_US_RELEASES = ("Payrolls (BLS): payems; Industrial production (Fed): indpro; Retail sales (Census): rsafs; "
                "Housing starts (Census): houst; Real consumption (BEA): pcec96; GDP (BEA): gdpc1")  # the releases, named
_US_LABELS = {"nowcast_bt": "bridge with interaction and VAR fill (exploratory: chosen on these quarters)",
              "linear_bt": "linear bridge, AR fill"}  # the backtests' models, as their tables and graphs name them
_GY_INFO = {"label": "Real GDP growth", "units": "% a year (400 x log change)"}
_US_LAST_DAY = 24  # the backtest's last day after the quarter: before every first release of GDP it scores (the earliest, day 25)
_US_LAGS = "gdpc1=30"  # the advance estimate of GDP: about 30 days after the quarter (where the calendar has no day)
_US_MASK = "2020-03 to 2021-06"  # the pandemic's months, left out of estimation
_US_INTERACTION = "payrolls*consumption"  # the bridge equation's nonlinear term: jobs and spending moving together
_US_COVERAGE = 0.8  # the band from past errors: 13 backtest quarters allow 80% (90% needs 19)
_Z_AGAINST = ("2008Q4", "2019Q4")  # the reference span of the z-scores: the first full 4-quarter sum to the eve of COVID
_SURGES_FROM = "2007Q1"
_RULES = {"forbes_warnock": "Forbes and Warnock", "ghosh_threshold": "Ghosh et al., threshold",
          "ghosh_clusters": "Ghosh et al., clusters", "hamilton": "Hamilton filter"}  # the four surge rules, as the rows name them
_TRACED = ("2009Q1", "2012Q4")  # why_brazil's quarters: Brazil's surge of 2010-2011 and either side  # the surge heatmap's first column: Forbes-Warnock's rule needs 27 quarters of history (from 2000Q1)

# The QPM demo (_qpm): Canada, data to 2026Q3 (the last quarter of GDP), forecast to 2029Q4
_CA_END, _CA_FORECAST, _CA_ESTIMATE = "2026Q3", ("2026Q4", "2029Q4"), ("2000Q1", "2019Q4")
_CA_READS = (  # dataset, connector, codes, first period, last period: what the snapshots ca_quarterly, ca_monthly, ca_daily hold
    ("quarterly", "statcan", "v62305752", "1999Q1", "2026Q3"), ("quarterly", "fred", "GDPC1,GDPPOT", "1999Q1", "2026Q3"),
    ("monthly", "statcan", "v41690914,v2062815", "1999-01", "2026-09"), ("monthly", "fred", "CPIAUCSL,FEDFUNDS", "1999-01", "2026-09"),
    ("daily", "statcan", "v39079", "1999-01-01", "2026-09-30"), ("daily", "fred", "DEXCAUS", "1999-01-01", "2026-09-30"))
_CA_OBSERVED = {  # the QPM's observed series: formula, label, units
    "obs_l_gdp": ("100*log(v62305752)", "Real GDP, Canada (100 x log)",
                  "100 x log of millions of chained 2017 dollars, seasonally adjusted at annual rates"),
    "obs_l_cpi": ("100*log(v41690914)", "Consumer price index, Canada (100 x log)",
                  "100 x log of the index (2002=100), seasonally adjusted, average of the quarter's months"),
    "obs_rs": ("v39079", "Policy rate, Bank of Canada (target for the overnight rate)",
               "percent a year, average of the quarter's business days"),
    "obs_l_s": ("100*log(dexcaus)", "Canadian dollars per US dollar (100 x log)",
                "100 x log, average of the quarter's business days; up: the Canadian dollar depreciates"),
    "obs_y_gap_rw": ("100*log(gdpc1/gdppot)", "US output gap (real GDP against the CBO's potential)",
                     "percent of potential (100 x log of the ratio)"),
    "obs_l_cpi_rw": ("100*log(cpiaucsl)", "Consumer price index, United States (100 x log)",
                     "100 x log of the index (1982-84=100), seasonally adjusted, average of the quarter's months"),
    "obs_rs_rw": ("fedfunds", "Federal funds rate, effective", "percent a year, average of the quarter's months"),
    "obs_u": ("v2062815", "Unemployment rate, Canada (Labour Force Survey, 15 years and over)",
              "percent of the labour force, seasonally adjusted, average of the quarter's months"),
}
_MPR = "Bank of Canada, Monetary Policy Report, April 2026, Appendix"
_BKL = "Berg, Karam and Laxton (2006, IMF Working Paper 06/81), Table 1: their calibration for Canada"
_PYMETRIX = "the template's value (pymetrix): BKL publish none"
_CA_G_SS = 1.5  # potential growth in the steady state, percent a year: the Bank of Canada's for 2028 (_CA_SOURCES)
_CA_U_SS = 7.0  # the NAIRU's anchor, percent: Canada's average unemployment rate, 2000-2019 (_CA_SOURCES)
_CA_VALUES = f"pi_ss=2, g_ss={_CA_G_SS:g}, rr_bar_ss=0.75, pi_rw_ss=2, rr_bar_rw_ss=1, dz_ss=0, unemployment=1, u_ss={_CA_U_SS:g}"
_U_SS_SOURCE = ("assumption: Canada's average unemployment rate over 2000-2019, 7.0% (Statistics Canada, Labour Force Survey, "
                "v2062815); the Bank of Canada publishes no level for the NAIRU. Only the anchor the NAIRU drifts back to "
                "slowly: the NAIRU itself is filtered from the data")  # the rest: the template's (BKL's)
_CA_SOURCES = {  # where every value of the calibration comes from (LoadTemplate's Sources; qpm's Parameters and Shocks)
    "pi_ss": "Bank of Canada: the 2% inflation-control target, the midpoint of its 1-3% range",
    "g_ss": f"{_MPR}, Table A-1: potential output growth of 1.5% in 2028, the end of its projection (1.2% in 2026, 1.3% in 2027)",
    "rr_bar_ss": f"{_MPR}: Canada's nominal neutral rate 2.25%-3.25%; the midpoint, 2.75%, less the 2% target",
    "rr_bar_rw_ss": f"{_MPR}: the US nominal neutral rate 2.5%-3.5% (the Bank's estimate); the midpoint, 3%, less 2%",
    "pi_rw_ss": "Federal Open Market Committee, Statement on Longer-Run Goals: 2% (for PCE prices; the model's US inflation is "
                "the CPI's, which has run a little above)",
    "dz_ss": "assumption: no trend in the real exchange rate, with the same 2% inflation target in both countries",
    **{p: _BKL for p in ("beta_ld", "beta_lag", "beta_rrgap", "beta_zgap", "beta_rw", "alpha_pild", "alpha_ygap", "alpha_z",
                         "delta_z", "gamma_rslag", "gamma_pi", "gamma_ygap")},
    **{p: _PYMETRIX for p in ("rho_g", "rho_rr_bar", "rho_pi_tar", "rho_dz_bar", "rho_pi_rw", "rho_rs_rw", "rho_rr_bar_rw")},
    "rho_y_rw": "Berg, Karam and Laxton (2006), Table 2: the lag of the US output gap",
    **{p: "the template's quarterly translation (pymetrix) of Blagrave, Garcia-Saltos, Laxton and Zhang (2015), eqs. 6-8: "
          "Okun's law with a long-run coefficient of 0.4, and the NAIRU's annual speeds of 0.1 as 0.025 a quarter"
       for p in ("tau1", "tau2", "tau3", "tau4")},
    "u_ss": _U_SS_SOURCE,
    **{f"sd_{s}": f"estimated: Model > Estimate model (qpm_fit), maximum likelihood, {_CA_ESTIMATE[0]}-{_CA_ESTIMATE[1]}; "
                  "this value is only the start" for s in ("e_y_gap", "e_pi", "e_rs", "e_z")},
    **{f"sd_{s}": _PYMETRIX for s in ("e_l_gdp_bar", "e_g_bar", "e_rr_bar", "e_pi_tar", "e_z_bar", "e_dz_bar", "e_y_gap_rw",
                                      "e_pi_rw", "e_rs_rw", "e_rr_bar_rw", "e_u_gap", "e_u_bar", "e_g_u_bar")},
}
_BLAGRAVE = "Blagrave, Garcia-Saltos, Laxton and Zhang (2015, IMF Working Paper 15/79)"
_MVF_SOURCES = {  # the multivariate filter's values: estimated with Blagrave et al.'s priors, or their calibration
    **{p: f"estimated: Model > Estimate model (mvf_fit), posterior mode with {_BLAGRAVE}'s Table B1 prior; this value is "
          "only the prior's mean" for p in ("theta", "phi", "lambda_", "beta", "tau1", "tau2")},
    **{p: f"{_BLAGRAVE}, Table B2: their calibration" for p in ("tau3", "tau4")},
    "u_ss": _U_SS_SOURCE,
    "sd_e_pi": "estimated: Model > Estimate model (mvf_fit), posterior mode; this value is only the start",
    "g_ss": f"{_MPR}, Table A-1: potential output growth of 1.5% in 2028, as the QPM's",
    **{f"sd_{s}": f"{_BLAGRAVE}, Table B2: their calibration for advanced economies"
       for s in ("e_y_gap", "e_l_gdp_bar", "e_g_bar", "e_u_gap", "e_u_bar", "e_g_u_bar")},
}
_MVF_YEARS = ("2023", "2024", "2025")  # the filter's potential growth in the last three complete years, as soft tunes
# the Bank of Canada's actual rate after the data: 2.25% to 28 October 2026, 2.5% to 9 December, 2.75% since (its press
# releases of 28 October and 9 December 2026; Valet's V39079): 2026Q4's business-day average, 2.75% carried to the year's end
_CA_BANK_PATH = "rs[2026Q4]=2.48, rs[2027Q1]=2.75"
# the scenario in words: the data end in 2026Q3, the rate decisions are those to 9 December 2026 (2.75% carried to the
# quarter's end), 2027Q1's 2.75% is assumed, and the path is known in advance (anticipated) in the model
# the balance of risks to inflation: upside over the next five quarters (judgement: the Bank's statement of 9 December 2026
# expects producer and import price inflation to push consumer prices up in the months ahead), balanced after
_CA_SKEW = "2026Q4=0.2, 2027Q1=0.2, 2027Q2=0.2, 2027Q3=0.2, 2027Q4=0.2"


@maturity("beta")
def demos() -> dict[str, str]:
    """The demo projects: name -> what it shows."""
    return dict(_DEMOS)


def headline(name: str) -> tuple[tuple[tuple[str, str], ...], str]:
    """What a demo shows first: its result windows, as (object, view) pairs to open in order (the last on top), and a
    note on what is open and where to go next. Nothing for an unknown demo."""
    return _HEADLINES.get(name, ((), ""))


def title(name: str) -> str:
    """A demo's title for people ("Forecast round"); a demo without one (a plugin's) is called by its id."""
    return _TITLES.get(name, name)


def needs(name: str) -> tuple[str, ...]:
    """The dialogs a demo's steps run (their ``pymetrix.commands`` names); nothing for an unknown demo."""
    return _NEEDS.get(name, ())


def missing(name: str) -> dict[str, str]:
    """What a demo needs that this installation cannot give: dialog name -> why (a plugin's install line, from the
    name's own message), empty when the demo can be opened. Checked by importing each dialog as the demo's steps do,
    so a plugin is found however it was installed; nothing is run."""
    from . import commands

    out = {}
    for dialog in needs(name):
        try:
            _dialog(dialog) if dialog in _PLUGIN_DIALOGS else getattr(commands, dialog)
        except AttributeError as exc:  # a plugin's dialog without the plugin: its message says how to install it
            out[dialog] = str(exc)
    return out


def unavailable(name: str) -> str:
    """Why a demo cannot be opened in this installation (the first dialog it needs that cannot be had, with its
    plugin's install line), or "" when it can: ``demo`` and ``pymetrix-gui --demo`` say this before running a step."""
    gone = missing(name)
    return f"the {name} demo cannot be opened: {next(iter(gone.values()))}" if gone else ""


def _dialog(name: str) -> Any:
    """A plugin's dialog (``_PLUGIN_DIALOGS``), or an AttributeError saying which plugin it is in and how to install it."""
    import importlib

    package, module, install = _PLUGINS[_PLUGIN_DIALOGS[name]]
    try:
        return getattr(importlib.import_module(module), name)
    except ImportError as exc:
        why = "is not installed" if getattr(exc, "name", "") and module.startswith(str(exc.name)) else f"could not be imported: {exc}"
        raise AttributeError(f"{name} is in the {package} plugin, which {why}: {install}") from None


def imf_reads(countries: Any) -> tuple[str, str]:
    """The capital inflows demo's two reads, as SDMX codes for File → Load from connector… (provider sdmx): the
    balance of payments (gross inflows and outflows by type and the SDR allocations, quarterly, US dollars) and the
    WEO's GDP in US dollars, for ``countries`` (ISO codes)."""
    codes = "+".join(sorted(str(c).upper() for c in countries))
    return (f"IMF/IMF.STA,BOP/{codes}.L_NIL_T+A_NFA_T.D_F+P_F3+P_F5+O_F+O_F12_S1N+P_F.USD.Q", f"IMF/IMF.RES,WEO/{codes}.NGDPD.A")


def weo_read(countries: Any) -> str:
    """The debt sustainability demo's read, as an SDMX code for File → Load from connector… (provider sdmx): the IMF
    World Economic Outlook's general government debt and balances and GDP (``_WEO_SERIES``), annual, for
    ``countries`` (ISO codes)."""
    codes = "+".join(sorted(str(c).upper() for c in countries))
    return f"IMF/IMF.RES,WEO/{codes}.{'+'.join(_WEO_SERIES)}.A"


@maturity("beta")
def demo(name: str = "forecast_round", *, live: bool = False, countries: Any = None) -> Any:
    """A new session with the demo's steps already run. The capital inflows and debt sustainability demos can instead
    read the IMF (``live=True``: the same steps on the data as they are today, which File → Refresh data… brings up to
    date), for their countries or for others (``countries``, ISO codes); the GDP nowcast demo, FRED and ALFRED
    (``live=True``: the same steps, the vintages read through ALFRED, which needs a FRED API key, ``FRED_API_KEY``); the
    QPM demo, Statistics Canada and FRED (``live=True``: the same periods as published today; no key); the consumption,
    forecast round, forecast comparison and New Keynesian estimation demos, FRED (``live=True``: the same ALFRED vintage
    read again; no key); the zero-lower-bound demo (policy_and_nonlinear), FRED for its data context (``live=True``: the federal funds rate
    and the PCE price index, the same ALFRED vintage; no key); the Treasury curve demo (treasury_curve), FRED
    (``live=True``: the ten H.15 yields for the same months, as published today; no key). Every demo reads its data
    live."""
    from .commands import Session

    if name not in _DEMOS:
        raise NotFoundError(f"no demo {name!r}; demos: {', '.join(_DEMOS)}")
    why = unavailable(name)  # a plugin's demo without the plugin: say which, not "cannot import name" from a step
    if why:
        raise AttributeError(why)
    s = Session()
    s.demo = name
    if countries is not None and name not in ("capital_inflows", "debt_sustainability"):
        raise SpecificationError("only the capital_inflows and debt_sustainability demos take countries=...")
    if name == "policy_and_nonlinear":
        _zlb(s, live)
        s.dirty = False
        return s
    if name == "nk_estimation":
        _nk_estimation(s, live)
        s.dirty = False
        return s
    if name == "qpm":
        _qpm(s, live)
        s.dirty = False
        return s
    if name == "consumption":
        _consumption(s, live)
        s.dirty = False
        return s
    if name == "forecast_comparison":
        _forecast_comparison(s, live)
        s.dirty = False
        return s
    if name == "gdp_nowcast":
        _gdp_nowcast(s, live)
        s.dirty = False
        return s
    if name == "treasury_curve":
        _treasury_curve(s, live)
        s.dirty = False
        return s
    if name in ("capital_inflows", "debt_sustainability"):
        (_capital_inflows if name == "capital_inflows" else _debt_sustainability)(s, live or countries is not None, countries)
        s.dirty = False
        return s
    _forecast_round(s, live)
    s.dirty = False  # as opened: nothing changed yet
    return s


def _capital_inflows(s: Any, live: bool = False, countries: Any = None) -> None:
    """Capital flows to emerging markets: each step a dialog command, on the IMF's balance of payments and WEO GDP.

    Offline (the default) the two reads are the snapshots em_capital_flows and em_gdp, which are exactly what the
    SDMX connector returned for them; live, they are read from the IMF, so the same steps give today's data, for the
    56 countries or for others, and File > Refresh data... reads them again and brings every result up to date. Each
    country's data are as the IMF has them, gaps included: the Hamilton filter uses each country's last unbroken
    stretch, and totals over the countries are taken over those that report, when they have at least 95% of the
    group's GDP (blank otherwise).

    Inflows are non-residents' net incurrence of liabilities (direct, portfolio debt, portfolio equity and other
    investment), less the IMF's SDR allocations of 2009 and 2021, which sit in other investment but are official, not
    market flows: foreigners' flows. Net flows are inflows less residents' outflows (their net acquisition of direct,
    portfolio and other investment abroad), reserves and derivatives left out: positive when more comes in than goes
    out. Both as 4-quarter sums, % of GDP. Gross inflows show what foreigners do; net flows, the financing the
    economy gets on balance, which residents' outflows can offset (a surge of inflows matched by outflows adds little).

    The surge heatmap counts, for each country and quarter, how many of four published rules flag a surge, each
    applied to the country's own data from 2000:

    - Forbes and Warnock (2012, "Capital flow waves", Journal of International Economics 88(2)): the year-on-year
      change in the 4-quarter sum of inflows (US dollars) more than two standard deviations above its mean over the
      last 20 quarters (the quarter itself included). Their episodes also take in the quarters either side above one
      standard deviation; this flags only the core quarters;
    - Ghosh, Qureshi, Kim and Zalduendo (2014, "Surges", Journal of International Economics 92(2); IMF Working Paper
      12/22), two rules: inflows as % of GDP in the top 30% of both the country's own readings and those of all the
      countries (threshold); and in the highest of three k-means clusters of the country's own readings (clusters:
      surges, normal flows and outflows; the formula kmeans(inflows, 3, COUNTRY)). They use net flows, annually, less
      official loans to government and exceptional financing; this applies their rules to gross flows less SDR
      allocations, quarterly;
    - Hamilton's regression filter (2018, Review of Economics and Statistics 100(5)): inflows as % of GDP more than one
      standard deviation (the country's) above the filter's trend, the part of the reading that could not be
      predicted two years earlier. Hamilton proposes the filter, not this rule, which is the one the HP-filter
      literature uses (a deviation from trend of more than one standard deviation).

    Ghosh et al.'s rules and the Hamilton fit use the whole sample, so a quarter's flags can change when later
    quarters arrive (a refresh), as revisions to the data can change any of them; Forbes and Warnock's use only the
    quarters up to it.

    The same four rules are applied to net flows, Ghosh et al.'s own measure (the change rule on net flows is close to
    the one Calvo, Izquierdo and Mejia (2004) use for sudden stops, which Forbes and Warnock adapted to gross flows).

    The count is 0 to 4, blank until all four rules can be applied. Agreement is evidence, not proof: the rules share
    the data (the two of Ghosh et al. most of all), and a country with a short history has few readings to be unusual
    against.

    The sudden-stop heatmap counts the same rules read at the other end: Forbes and Warnock's stops (the change more
    than two standard deviations below its mean); Ghosh et al.'s outflows (the bottom 30% of both distributions, and
    the lowest of the three clusters); and the Hamilton cycle more than one standard deviation below trend. Gross
    inflows measure foreigners' flows, so these are stops in foreign financing (Forbes and Warnock's "stops"), not
    the falls in net flows of the sudden-stop literature that follows Calvo: the net-flow heatmaps show those.

    The two inflow heatmaps colour each reading by its z-score against the same series' own 2008Q4-2019Q4 mean and
    standard deviation: +2 is two of that period's standard deviations above its average, a level, not a change (as
    the surge rules' are), and not a probability (flows are fat-tailed). The heatmap counts higher as worse, so red
    marks a surge of inflows (the risk of overheating and credit booms) and blue a fall towards a sudden stop (the risk
    of a financing squeeze); both ends are watched. Totals over the countries are summed over those that report in each quarter, when their
    GDP is at least 95% of the group's (from 2008, when China and India have joined, to the last quarter nearly all
    have reported); a country that starts late enters them then. The countries joined after 2008 (Uruguay, Egypt,
    Qatar and others, complete from 2014Q4 at the latest) have shorter histories: their z-scores use the part of
    the reference span they report, and the rules start when each has the history it needs.
    """
    from .commands import (AddSeriesFrom, AggregateEntities, Filter, GenerateSeries, LoadExample, LoadFromConnector,
                           MakeSurveillanceHeatmap, ToWide)

    def gen(series: str, formula: str, **options: Any) -> None:
        s.run(GenerateSeries(series, formula, data="flows", **options, keep_updated=False))

    countries = sorted(str(c).upper() for c in (countries or " ".join(_EM.values()).split()))
    regions = {region: [c for c in members.split() if c in countries] for region, members in _EM.items()}
    others = [c for c in countries if not any(c in members for members in regions.values())]
    regions = {r: m for r, m in {**regions, "Other": others}.items() if m}
    if live:  # the IMF's data as they are today; File > Refresh data... reads them again and recomputes the rest
        bop, weo = imf_reads(countries)
        s.run(LoadFromConnector("sdmx", bop, start="2000-Q1", options="entity=COUNTRY", name="flows"))
        s.run(LoadFromConnector("sdmx", weo, start="2000", options="entity=COUNTRY&name=gdp", name="gdp"))
    else:  # snapshots of the IMF's data installed with pymetrix (live=True reads the IMF: see _ABOUT)
        s.run(LoadExample("em_capital_flows", name="flows"))
        s.run(LoadExample("em_gdp", name="gdp"))
    s.run(GenerateSeries("group_gdp", "sum(gdp, time)", data="gdp", keep_updated=False))  # the group's GDP each year, every country in it
    s.run(AddSeriesFrom(data="flows", other="gdp", series="gdp, group_gdp"))  # annual GDP in each quarter of its year
    gen("fdi", "l_nil_t_d_f")  # gross inflows by type, US dollars
    gen("pdebt", "l_nil_t_p_f3")
    gen("pequity", "l_nil_t_p_f5")
    gen("other", "l_nil_t_o_f - fillna(l_nil_t_o_f12_s1n, 0)")  # SDR allocations out (blank: none)
    gen("total", "fdi + pdebt + pequity + other")
    gen("net", "total - a_nfa_t_d_f - a_nfa_t_p_f - a_nfa_t_o_f")  # less gross outflows: net non-reserve flows
    gen("inflows", "100*movsum(total, 4)/gdp")  # 4-quarter sums, % of GDP
    gen("net_gdp", "100*movsum(net, 4)/gdp")
    s.run(ToWide(data="flows", series="inflows", name="by_country"))
    groups = "; ".join(f"{region}: {' '.join(f'inflows_{c}' for c in members)}" for region, members in regions.items())
    rows = ", ".join(f"inflows_{c}" for members in regions.values() for c in members)
    start, end = _Z_AGAINST
    s.run(MakeSurveillanceHeatmap(rows, data="by_country", normalise="zscore", groups=groups, order="group", reference_start=start,
                                  reference_end=end, start=start, name="inflows_heatmap", about=_ABOUT,
                                  labels="; ".join(f"inflows_{c}: {c}" for members in regions.values() for c in members),
                                  note="Red: inflows high for the country, as in a surge; blue: low, as in a sudden stop.",
                                  title=f"Gross capital inflows, 4-quarter sum, % of GDP: z-score against each country's {start}-{end}"))
    # the group's inflows by type: totals over the countries each quarter (on every country's row), as % of their GDP
    gen("reporting", "1 - isna(total)")  # 1 in a quarter the country's four inflows are all in
    gen("em_{x}", f"iif(sum(reporting*gdp, time) >= {_COVERED}*group_gdp, sum(iif(reporting == 1, {{x}}, 0), time), na)",
        for_each="fdi pdebt pequity other gdp")  # over those reporting, when they have 95% of the group's GDP
    gen("em_{x}_gdp", "100*movsum(em_{x}, 4)/em_gdp", for_each="fdi pdebt pequity other")
    gen("em_total_gdp", "em_fdi_gdp + em_pdebt_gdp + em_pequity_gdp + em_other_gdp")
    s.run(AggregateEntities(data="flows", by="time", how="mean", name="em"))  # one row a quarter (the group's are the same in each)
    s.run(MakeSurveillanceHeatmap("em_total_gdp, em_fdi_gdp, em_pdebt_gdp, em_pequity_gdp, em_other_gdp", data="em",
                                  normalise="zscore", reference_start=start, reference_end=end, start=start, name="types_heatmap",
                                  labels="em_total_gdp: Total; em_fdi_gdp: Direct investment; em_pdebt_gdp: Portfolio debt; "
                                         "em_pequity_gdp: Portfolio equity; em_other_gdp: Other investment", about=_ABOUT,
                                  note=f"Totals over the countries reporting, when they have at least {_COVERED:.0%} of the group's GDP.",
                                  title=f"Gross inflows to the {len(countries)} by type, 4-quarter sum, % of their GDP: z-score against {start}-{end}"))
    # four published surge rules, each a 0/1 series per country (see the docstring), their mirror images for sudden
    # stops, and how many agree; for gross inflows (inflows, of total) and net flows (net_gdp, of net)
    for prefix, level, flow in (("", "inflows", "total"), ("net_", "net_gdp", "net")):
        gen(f"{prefix}change", f"movsum({flow}, 4) - movsum({flow}, 4)[-4]")
        gen(f"{prefix}forbes_warnock", f"movzscore({prefix}change, 20) > 2")
        gen(f"{prefix}forbes_warnock_stop", f"movzscore({prefix}change, 20) < -2")
        gen(f"{prefix}ghosh_threshold", f"(rank({level}, COUNTRY) > 0.7*count({level}, COUNTRY)) and (rank({level}) > 0.7*count({level}))")
        gen(f"{prefix}ghosh_threshold_stop", f"(rank({level}, COUNTRY) <= 0.3*count({level}, COUNTRY)) and "
                                             f"(rank({level}) <= 0.3*count({level}))")
        gen(f"{prefix}ghosh_clusters", f"kmeans({level}, 3, COUNTRY) == 3")  # the highest of three clusters
        gen(f"{prefix}ghosh_clusters_stop", f"kmeans({level}, 3, COUNTRY) == 1")  # the lowest
        s.run(Filter(level, data="flows", method="Hamilton", gaps="last"))
        gen(f"{prefix}hamilton", f"{level}_cycle > sd({level}_cycle, COUNTRY)")
        gen(f"{prefix}hamilton_stop", f"{level}_cycle < -sd({level}_cycle, COUNTRY)")
        for what, end_ in (("surges", ""), ("stops", "_stop")):
            rules = " + ".join(f"{prefix}{rule}{end_}" for rule in ("forbes_warnock", "ghosh_threshold", "ghosh_clusters", "hamilton"))
            gen(f"{prefix}{what}", rules)
    s.run(ToWide(data="flows", series="surges, stops, net_surges, net_stops", name="counts"))
    traced = "BRA" in countries  # one reading traced back to its four rules: Brazil's surge of gross inflows in 2010Q4
    if traced:
        s.run(ToWide(data="flows", series=", ".join(_RULES), name="rules"))
        first, last = _TRACED
        s.run(MakeSurveillanceHeatmap(", ".join(f"{rule}_BRA" for rule in _RULES), data="rules", normalise="level", composite="none",
                                      start=first, end=last, name="why_brazil", colours="Reds", annotate=True,
                                      legend="the rule flags a surge (1) or not (0)",
                                      labels="; ".join(f"{rule}_BRA: {words}" for rule, words in _RULES.items()), about=_ABOUT,
                                      note=("The surge heatmap's count for Brazil is the sum of these four rows: 3 of 4 in 2010Q4, "
                                            "say, when all but Forbes and Warnock's flag it. Brazil's gross inflows themselves are "
                                            "in inflows_heatmap: its Readings (% of GDP) and Normalised (z-score) views, row "
                                            "inflows_BRA."),
                                      title=f"Brazil, {first}-{last}: which of the four rules flag a surge of gross inflows"))
    start_here = ("Latest: where each country stands now; Graph: their history (Graph: <region>, one region's). "
                  + ("why_brazil traces one reading, Brazil in 2010Q4, to its four rules. " if traced else "")
                  + "net_surges_heatmap counts the same rules on net flows: what changes when residents' outflows are included.")
    for what, title in (("net_stops", "Sudden stops of net capital flows"), ("net_surges", "Surges of net capital flows"),
                        ("stops", "Sudden stops of gross capital inflows"), ("surges", "Surges of gross capital inflows")):
        groups = "; ".join(f"{region}: {' '.join(f'{what}_{c}' for c in members)}" for region, members in regions.items())
        rows = ", ".join(f"{what}_{c}" for members in regions.values() for c in members)
        kind = "surge" if what.endswith("surges") else "sudden stop"
        s.run(MakeSurveillanceHeatmap(rows, data="counts", normalise="level", thresholds="0.5, 1.5, 2.5, 3.5", groups=groups,
                                      order="group", composite="none", start=_SURGES_FROM, name=f"{what}_heatmap",
                                      colours="Reds" if what.endswith("surges") else "Blues",  # surges red, stops blue
                                      legend=f"rules that flag a {kind} (0 to 4)", about=_ABOUT,
                                      labels="; ".join(f"{what}_{c}: {c}" for members in regions.values() for c in members),
                                      note=("Hatched: too little history for all four rules. "
                                            + (start_here if what == "surges" else "")).strip(),
                                      title=f"{title}: how many of four published rules flag one (0 to 4)"))


_DSA_COUNTRIES = ("ITA", "JPN", "BRA", "ZAF", "IND")  # the default: see _debt_sustainability's docstring
_COUNTRY_NAMES = {"BRA": "Brazil", "IND": "India", "ITA": "Italy", "JPN": "Japan", "ZAF": "South Africa"}
_WEO_SERIES = ("GGXWDG_NGDP", "GGXWDG", "GGR_NGDP", "GGX_NGDP", "GGXCNL_NGDP", "GGXONLB_NGDP", "GGSB_NPGDP", "NGDP", "NGDP_R",
               "NGDP_RPCH", "NGDP_D")
_HISTORY_TO = "2025"  # the last year of history; the WEO's later years are its projections, the DSA's baseline
_WEO = "IMF World Economic Outlook"
_ZAF_SCENARIO = "Growth 1 point lower in 2027, other flows held at the WEO's"
_DRIVERS = {  # the DSA's inputs from the WEO: layout column -> (formula, where it comes from)
    "debt": ("ggxwdg_ngdp", f"{_WEO}: GGXWDG_NGDP, general government gross debt, % of GDP"),
    "growth": ("ngdp_rpch", f"{_WEO}: NGDP_RPCH, real GDP growth, per cent"),
    "inflation": ("100*(ngdp_d/ngdp_d[-1] - 1)", f"{_WEO}: NGDP_D, the change in the GDP deflator, per cent"),
    "primary_balance": ("ggxonlb_ngdp", f"{_WEO}: GGXONLB_NGDP, general government primary net lending/borrowing, % of GDP"),
    "net_interest": ("ggxonlb_ngdp - ggxcnl_ngdp", f"{_WEO}: GGXONLB_NGDP less GGXCNL_NGDP, net interest paid, % of GDP"),
    "interest": ("net_interest*ngdp/ggxwdg[-1]", f"{_WEO}: net interest paid (GGXONLB_NGDP less GGXCNL_NGDP, times NGDP) "
                                                 "over the year before's gross debt (GGXWDG): the effective interest rate, per cent"),
    "other_flows": ("debt - debt[-1]*(1 + interest/100)/((1 + growth/100)*(1 + inflation/100)) + primary_balance",
                    f"{_WEO}: the stock-flow adjustment its own debt projection (GGXWDG_NGDP) implies, the part of the "
                    "change in debt the identity leaves, % of GDP"),
}


def _debt_sustainability(s: Any, live: bool = False, countries: Any = None) -> None:
    """Public debt sustainability on the IMF's World Economic Outlook, with the pymetrix-fiscal plugin: each step a
    dialog command.

    The countries: five market-access economies with a clear debt story, two advanced and three emerging, in Europe,
    Asia, Latin America and Africa, of high, upper-middle and lower-middle income (World Bank groups), whose
    general government data the WEO gives in full from 2001 (Brazil's balances start then). In the WEO of October
    2026, 2025 and 2031:

    - Italy, 137% and 136% of GDP: a high-debt euro-area economy. Since 2001 real interest has added about 44 points
      to its debt and growth taken off only 14, so the ratio rose despite primary surpluses on average;
    - Japan, 205% and 189%: the highest of the advanced economies, built by primary deficits (4.3% of GDP a year on
      average, about 108 points since 2001) at very low interest rates; the baseline falls as inflation returns;
    - Brazil, 93% and 105%: debt rising in the baseline with a primary balance near zero, from high real interest
      rates, and a large residual: flows outside the balance, such as lending to public banks;
    - South Africa, 78% (24% in 2007) and 80%: primary deficits in all but one year since 2009, weak growth,
      interest above it, and a large residual (flows outside the balance, the revaluation of its foreign-currency
      debt among them);
    - India, 84% and 75%: primary deficits of 3.3% of GDP a year on average, but growth fast enough to take off
      about 115 points since 2001, so its debt has barely risen and falls in the baseline.

    All five borrow mostly in their own currency, and the WEO's debt ratio has no currency composition, so the
    identity runs without a foreign-currency share; the revaluation of debt in other currencies falls in the
    residual. Each is a market-access country, the countries the Debt Dynamics Tool and the SRDSF are
    for (low-income countries use the LIC DSF, not in the plugin yet).

    The data. One read of the WEO (``weo_read``): offline the snapshot weo_fiscal, exactly what the SDMX connector
    returned (scripts/make_weo_fiscal.py; its meta says which WEO and when); live, read from the IMF, so the same
    steps give today's WEO, for these countries or others. Each series of the DSA is generated from the WEO's and
    described by SeriesInfo with its source (``_DRIVERS``), which the assumptions keep:

    - debt: gross debt, % of GDP; history to 2025, the WEO's projection after it;
    - growth and inflation: real GDP growth and the change in the GDP deflator;
    - the primary balance: the WEO's primary net lending/borrowing (net interest left out);
    - the effective interest rate: net interest paid over the year before's gross debt. The WEO gives net, not gross,
      interest, so the rate is low where governments earn much on their assets (Japan's above all);
    - other flows (the projection only): the stock-flow adjustment the WEO's own debt projection implies, so the
      baseline is the WEO's path, explained by its drivers.

    The steps, for each country: a panel slice (weo_XXX); Fiscal > Debt profile..., history 2000 to 2025
    (profile_XXX); Fiscal > Debt history..., the identity on that history (history_XXX: what drove the debt, and the
    residual, the stock-flow adjustments history leaves: bank support, privatisation, valuation, coverage);
    Fiscal > Debt sustainability... with the WEO's years after 2025 as the assumptions (dsa_XXX: the baseline to the
    WEO's last year); Fiscal > Stress tests..., the Debt Dynamics Tool's scenarios (stress_XXX: the historical
    scenario, the constant primary balance and shocks of one historical standard deviation to the primary balance,
    growth and the interest rate, in 2027-2028; the exchange rate shock is reported as not evaluated, since the WEO
    gives no foreign-currency share); and Fiscal > Cyclically adjusted balance... (cab_XXX), the IMF's method (revenue
    elasticity 1, expenditure 0) with the output gap from an HP filter on real GDP over 2000 to the WEO's last year:
    the gap, so the CAB, of recent years leans on the WEO's GDP projections, which temper the filter's end-point
    problem. The WEO has no one-offs, so the structural balance is the cyclically adjusted one; the WEO's own
    structural balance (ggsb_npgdp: IMF staff's gaps and one-offs) is in the data to compare. The WEO gives no
    amortisation or short-term debt, so the financing needs shown are partial: the primary deficit, interest and
    other flows; every view says so.

    Stressing the baseline is not rebuilding it. The baseline's other flows are what the WEO's debt path implies;
    a test changes a driver and holds those flows as they are, so the change shows in the debt. Recomputing them
    against the WEO's path after changing growth would only absorb the shock. For South Africa, a scenario of one's
    own shows this (Fiscal > Stress tests..., growth[2027] += -1: growth_ZAF, real growth a point lower in 2027 and
    the other flows held at the WEO's).

    Across the countries: the debt ratios, history and the WEO's projections (debt_paths, each line named by its
    country and ISO code), and a heatmap of the interest-growth differential, the effective net interest rate less
    nominal growth (rg_heatmap, a row per country: red where interest outruns growth, so debt grows unless the
    primary balance is in surplus). The steps have no typed code, so a project opened without trusting code computes
    in full; the live read is ``pymetrix.demo("debt_sustainability", live=True)``.

    The results are PyMetrix's implementation of the published methods, not IMF products.
    """
    import json

    from .commands import (GenerateSeries, LoadExample, LoadFromConnector, MakeSurveillanceHeatmap, PlotSeries, RenameSeries,
                           SeriesInfo, Slice, ToWide)

    fiscal = {n: _dialog(n) for n in ("DebtProfileDialog", "DebtHistory", "DebtSustainability", "DebtStressTests",
                                      "CyclicallyAdjustedBalance")}  # the plugin's, or an error that says how to install it
    order = [str(c).upper() for c in (countries or _DSA_COUNTRIES)]
    if live:  # the WEO as it is today; File > Refresh data... reads it again and recomputes the rest
        s.run(LoadFromConnector("sdmx", weo_read(order), start="2000", options="entity=COUNTRY", name="weo"))
    else:  # the snapshot installed with pymetrix (its meta says which WEO and when it was read): no typed code, so a
        s.run(LoadExample("weo_fiscal", name="weo"))  # project opened without trusting code still computes
    for series, (formula, source) in _DRIVERS.items():
        s.run(GenerateSeries(series, formula, data="weo", keep_updated=False))
        s.run(SeriesInfo(data="weo", series=series, info=json.dumps({"source": source})))
    s.run(GenerateSeries("r_g", "interest - 100*((1 + growth/100)*(1 + inflation/100) - 1)", data="weo", keep_updated=False))
    for c in order:
        data, profile = f"weo_{c}", f"profile_{c}"
        s.run(Slice(data="weo", entity=c, name=data))
        s.run(fiscal["DebtProfileDialog"]("debt", data=data, growth="growth", inflation="inflation",
                                          primary_balance="primary_balance", interest="interest", end=_HISTORY_TO,
                                          name=profile))
        s.run(fiscal["DebtHistory"](profile, name=f"history_{c}"))
        s.run(fiscal["DebtSustainability"](profile, data=data, name=f"dsa_{c}"))
        s.run(fiscal["DebtStressTests"](profile, data=data, name=f"stress_{c}"))
        s.run(fiscal["CyclicallyAdjustedBalance"](data, revenue="ggr_ngdp", expenditure="ggx_ngdp", interest="net_interest",
                                                  gap_from="Real GDP, HP filter", real_gdp="ngdp_r", name=f"cab_{c}"))
    if "ZAF" in order:  # a scenario of one's own: 2027's growth a point lower, the WEO's other flows held as they are
        s.run(fiscal["DebtStressTests"]("profile_ZAF", data="weo_ZAF", preset="None", scenario="growth[2027] += -1",
                                        scenario_name=_ZAF_SCENARIO, name="growth_ZAF"))
    s.run(ToWide(data="weo", series="debt, r_g", name="by_country"))
    last = s["by_country"].frame.index.max()  # the WEO's last projection year
    for c in order:  # each line named by its country, with its ISO code
        s.run(RenameSeries("by_country", f"debt_{c}", c))
        s.run(SeriesInfo(data="by_country", series=c, info=json.dumps({"label": _COUNTRY_NAMES.get(c, c)})))
    first = int(_HISTORY_TO) + 1
    s.run(PlotSeries(", ".join(order), data="by_country", shade=f"{first}:{last}={first}-{last} WEO projections",
                     line_labels=True, title="General government gross debt, % of GDP", name="debt_paths",
                     subtitle=f"History to {_HISTORY_TO}; then the WEO's projections, the DSA's baseline",
                     footnote=f"Source: {_WEO}."))
    labels = "; ".join(f"r_g_{c}: {_COUNTRY_NAMES.get(c, c)}" for c in order)
    s.run(MakeSurveillanceHeatmap(", ".join(f"r_g_{c}" for c in order), data="by_country", normalise="level",
                                  thresholds="-4, -2, 0, 2, 4", composite="none", start="2001", labels=labels, name="rg_heatmap",
                                  title="Effective net interest rate less nominal growth, percentage points"))


# The Treasury curve demo (_treasury_curve): the finance plugin's yield-curve tools on the H.15 yields it ships
_T_YIELDS = (("m3", "GS3M", 0.25), ("m6", "GS6M", 0.5), ("y1", "GS1", 1), ("y2", "GS2", 2), ("y3", "GS3", 3), ("y5", "GS5", 5),
             ("y7", "GS7", 7), ("y10", "GS10", 10), ("y20", "GS20", 20), ("y30", "GS30", 30))  # series, FRED id, years
_T_SPAN = ("1982-01", "2026-09")  # the snapshot treasury_yields (packages/pymetrix-finance/scripts/make_datasets.py)
_T_DNS_FROM = "2000-01"  # the dynamic model's sample: see _treasury_curve's docstring
_T_JOIN = 6  # runs of inversion this many months apart or fewer are one episode (1989, 2019-20 and 2022-25 have gaps)
_T_SOURCE = "Board of Governors of the Federal Reserve System, H.15: constant-maturity yields, monthly averages, via FRED"
_T_QUESTION = "How unusual was the Treasury curve's inversion of 2022-25?"
_T_EVENTS = ("2020-03=Fed funds to 0-0.25%, 2022-03=first rise, 2023-07=last rise (5.25-5.5%), "
             "2024-09=first cut")  # the FOMC's statements of 15 March 2020, 16 March 2022, 26 July 2023, 18 September 2024


def treasury_numbers(s: Any) -> dict[str, Any]:
    """The Treasury curve demo's headline numbers from its session: the 10-year less 3-month spread's runs of
    inversion (the longest, the longest before it), its episodes (runs at most ``_T_JOIN`` months apart) and how long
    after each earlier one's first month an NBER recession began, the last episode's inverted months and its deepest
    reading, the latest spread; once they are in the session, the Nelson-Siegel factors before and during the
    tightening and the dynamic model's forecast a year ahead."""
    import pandas as pd

    from .recessions import recessions

    spread = s["treasury"].frame["spread"].dropna()
    inverted = spread < 0
    runs = []  # (first, last) periods of each unbroken run of inverted months
    for period, flag in inverted.items():
        if flag and runs and runs[-1][1] == period - 1:
            runs[-1] = (runs[-1][0], period)
        elif flag:
            runs.append((period, period))
    length = [(last - first).n + 1 for first, last in runs]
    longest = max(range(len(runs)), key=lambda k: length[k])
    before = max(range(longest), key=lambda k: length[k])
    episodes = [list(runs[0])]
    for first, last in runs[1:]:
        if (first - episodes[-1][1]).n - 1 <= _T_JOIN:
            episodes[-1][1] = last
        else:
            episodes.append([first, last])
    starts = [pd.Period(first, "M") for first, _, _ in recessions("nber", freq="M")]
    lead = {}  # an earlier episode's first month -> months until the next NBER recession began (None: none yet)
    for first, _ in episodes:
        after = [r for r in starts if r > first]
        lead[str(first)] = (after[0] - first).n if after else None
    first, last = episodes[-1]
    window = spread.loc[first:last]
    out = {"longest": length[longest], "longest_from": str(runs[longest][0]), "longest_to": str(runs[longest][1]),
           "before": length[before], "before_from": str(runs[before][0]), "before_to": str(runs[before][1]),
           "episodes": [(str(a), str(b)) for a, b in episodes], "lead": lead,
           "last_from": str(first), "last_to": str(last), "last_months": len(window), "last_inverted": int((window < 0).sum()),
           "deepest": float(window.min()), "deepest_at": str(window.idxmin()),
           "latest": float(spread.iloc[-1]), "latest_at": str(spread.index[-1])}
    frame = s["treasury"].frame
    for key, at in (("deepest", out["deepest_at"]), ("latest", out["latest_at"])):
        out[f"m3_{key}"], out[f"y10_{key}"] = (float(frame.loc[pd.Period(at, "M"), c]) for c in ("m3", "y10"))
    if "curve" in s.objects:
        factors = s["curve"].factors
        tight = factors.loc["2022-01":]
        higher = factors.index[:-1][factors["level"].iloc[:-1] >= factors["level"].iloc[-1]]
        out.update({"lam": float(s["curve"].lam), "level_before": float(factors.loc["2021-12", "level"]),
                    "slope_before": float(factors.loc["2021-12", "slope"]), "level_latest": float(factors["level"].iloc[-1]),
                    "level_highest_since": str(higher[-1]) if len(higher) else "",
                    "level_peak": float(tight["level"].max()), "level_peak_at": str(tight["level"].idxmax()),
                    "slope_peak": float(tight["slope"].max()), "slope_peak_at": str(tight["slope"].idxmax())})
    if "dns" in s.objects:
        ahead = s["dns"].forecast(12)
        out.update({"ahead_at": str(ahead.index[-1]), "ahead_m3": float(ahead["m3"].iloc[-1]),
                    "ahead_y10": float(ahead["y10"].iloc[-1])})
    return out


def _treasury_curve(s: Any, live: bool = False) -> None:
    """How unusual was the US Treasury curve's inversion of 2022-25, and what does the curve say now? Each step a
    dialog command; the yield-curve steps are the pymetrix-finance plugin's (Finance > Yield curve... and Finance >
    Dynamic Nelson-Siegel...).

    The data. Constant-maturity Treasury yields at ten maturities, 3 months to 30 years, monthly averages, 1982-01 to
    2026-09: the Federal Reserve Board's H.15 release, public domain, via FRED. Offline, the snapshot treasury_yields
    the plugin ships (File > Examples > Load example data; packages/pymetrix-finance/scripts/make_datasets.py); live, the same ten
    FRED series (GS3M to GS30) for the same months, read again (no key; H.15's yields are not revised), renamed as
    the snapshot's. The 20-year is missing from 1987 to 1993 and the 30-year from 2002 to 2006, when the Treasury
    did not issue them; each month's curve is fitted on the maturities it has, and the Kalman filter takes the gaps.

    The steps. (1) The spread: the 10-year less the 3-month yield, the measure of Estrella and Mishkin (1998) and the
    New York Fed's recession model, and a 0/1 series of the months it is negative. (2) The tightening: the 3-month,
    2-year, 10-year and 30-year yields since 2019 with the FOMC's decisions marked (rates). (3) The question
    (inversion): the spread since 1982 beside the NBER's recessions, its footnote's numbers from the data
    (``treasury_numbers``). (4) Nelson-Siegel (1987) level, slope and
    curvature of each month's curve, the decay estimated over the whole sample (curve; Diebold and Li 2006): the
    slope is the short end less the long, so it is positive when the curve is inverted. (5) The dynamic Nelson-Siegel
    model (Diebold, Rudebusch and Aruoba 2006), the factors' VAR(1), their shocks and each maturity's error estimated
    together by the Kalman filter, on 2000-2026 (the yields read again as since_2000, its sample set from 2000-01,
    so that the results that read treasury do not go out of date): on the whole sample the level's estimated mean is about
    9%, the disinflation of the 1980s and 1990s, which a stationary VAR(1) reads as a mean to return to; and its
    forecast of every maturity a year ahead (dns, Forecast).

    What it shows: the spread was negative for 25 months in a row, 2022-11 to 2024-11, the longest run since 1982
    (the longest before it 10 months, 2006-08 to 2007-05), and in 30 of the 34 months to 2025-08; at its deepest
    -1.74 points (2023-05: 3-month 5.31%, 10-year 3.57%). Each of the four earlier inversions was followed by an NBER
    recession, 9 to 17 months after its first month (in 2020 the pandemic's); none is dated after this one to the
    data's end (the NBER dates recessions months after they begin). In 2026-09 the spread was +0.90 points (3-month
    4.09%, 10-year 4.99%): the inversion ended because short yields fell, not long ones. In Nelson-Siegel terms the
    slope, the short end over the long, rose from -2.1 points in 2021-12 to +2.0 (2023-06), and the level, the long
    end, from 2.0% to 5.4% in 2026-09, its highest since 2004-08. The dynamic model's forecast is the factors returning
    towards their 2000-2026 means: a statistical benchmark, not the market's expectation (forward rates carry term
    premia) nor a policy forecast. The curves are smooth fits, not arbitrage-free.

    References: Diebold, F. X. and Li, C. (2006), "Forecasting the term structure of government bond yields", Journal
    of Econometrics 130(2); Diebold, F. X., Rudebusch, G. D. and Aruoba, S. B. (2006), "The macroeconomy and the yield
    curve: a dynamic latent factor approach", Journal of Econometrics 131(1-2); Estrella, A. and Mishkin, F. S. (1998),
    "Predicting U.S. recessions: financial variables as leading indicators", Review of Economics and Statistics 80(1);
    Nelson, C. R. and Siegel, A. F. (1987), "Parsimonious modeling of yield curves", Journal of Business 60(4).
    """
    from .commands import (GenerateSeries, LoadExample, LoadFromConnector, PlotSeries, RenameSeries, SeriesInfo,
                           SetSample)

    finance = {n: _dialog(n) for n in ("FitYieldCurve", "FitDynamicNelsonSiegel")}  # the plugin's, or an error to install it

    def read(name: str) -> None:
        if live:  # FRED's ten H.15 series for the snapshot's months, renamed as the snapshot's
            first, last = _T_SPAN
            s.run(LoadFromConnector("fred", ",".join(fred for _, fred, _ in _T_YIELDS), start=first, end=last, name=name))
            for series, fred, _ in _T_YIELDS:
                s.run(RenameSeries(name, fred.lower(), series))
        else:  # the snapshot the plugin ships (public domain): no typed code, so a project opened without trust computes
            s.run(LoadExample("treasury_yields", name=name))

    read("treasury")
    # (1) the spread, and the months it is negative
    s.run(GenerateSeries("spread", "y10 - m3", data="treasury", keep_updated=False))
    s.run(SeriesInfo("treasury", "spread", json.dumps({"label": "10-year less 3-month Treasury yield", "units": "percentage points",
                                                       "source": _T_SOURCE})))
    s.run(GenerateSeries("inverted", "spread < 0", data="treasury", keep_updated=False))
    s.run(SeriesInfo("treasury", "inverted", json.dumps({"label": "Curve inverted (10-year below 3-month)", "units": "1 or 0",
                                                         "source": _T_SOURCE})))
    # (2) the tightening
    s.run(PlotSeries("m3, y2, y10, y30", data="treasury", start="2019-01", name="rates", events=_T_EVENTS, line_labels=True,
                     title="Treasury yields through the tightening of 2022-23",
                     subtitle="3-month, 2-year, 10-year and 30-year constant-maturity yields, % a year, monthly averages",
                     footnote="FOMC decisions marked. Source: Federal Reserve Board, H.15, via FRED."))
    # (3) the question: the spread since 1982 beside the NBER's recessions; the footnote's numbers from the data
    n = treasury_numbers(s)
    earlier = [lead for start, lead in n["lead"].items() if start != n["last_from"]]
    s.run(PlotSeries("spread", data="treasury", start=_T_SPAN[0], name="inversion", shade="nber", reference="0=inverted below",
                     title=_T_QUESTION, subtitle="10-year less 3-month Treasury yield, percentage points; NBER recessions shaded",
                     footnote=f"Inverted {n['longest']} months in a row ({n['longest_from']} to {n['longest_to']}), the longest "
                              f"since 1982 (before: {n['before']}, {n['before_from']} to {n['before_to']}); {n['last_inverted']} "
                              f"of {n['last_months']} months to {n['last_to']}; deepest {n['deepest']:.2f} ({n['deepest_at']}).\n"
                              f"The {len(earlier)} earlier inversions: an NBER recession began {min(earlier)} to {max(earlier)} "
                              f"months after each first inverted; none dated since this one. {n['latest_at']}: "
                              f"{n['latest']:+.2f}.\nSource: Federal Reserve Board, H.15, via FRED; NBER."))
    # (4) Nelson-Siegel level, slope and curvature of every month's curve, the decay estimated over the whole sample
    yields = "; ".join(f"{series}: {years:g}" for series, _, years in _T_YIELDS)
    s.run(finance["FitYieldCurve"](yields, data="treasury", name="curve"))
    # (5) the dynamic Nelson-Siegel model on 2000-2026, and its forecast a year ahead: the yields read again as
    # since_2000, whose sample is set, so the results above, which read treasury, do not go out of date
    read("since_2000")
    s.run(SetSample("since_2000", start=_T_DNS_FROM))
    s.run(finance["FitDynamicNelsonSiegel"](yields, data="since_2000", name="dns"))


def us_snapshot_file(name: str) -> str:
    """Where one of the GDP nowcast demo's two FRED snapshots is installed (us_activity or us_gdp, Parquet), for File →
    Load data…: read as a file, a project and an exported script keep a copy of it."""
    from .datasets import path

    return str(path(name))


def us_vintages_file() -> str:
    """Where the GDP nowcast demo's vintages are installed: us_nowcast_vintages.csv, every ALFRED vintage of its six
    series from mid-2021 to the demo's day, for File → Import vintages… (scripts/make_us_nowcast.py builds it)."""
    from pathlib import Path

    from . import datasets

    return str(Path(datasets.__file__).with_name("us_nowcast_vintages.csv"))


def _gdp_nowcast(s: Any, live: bool = False) -> None:
    """A real-time nowcast of US real GDP growth: each step a dialog command, on FRED's and ALFRED's data.

    Offline (the default) the data are snapshots installed with pymetrix: the five monthly indicators and real GDP as
    ALFRED has them on 30 July 2025, the day the Bureau of Economic Analysis published its advance estimate of
    2025Q2's GDP (us_activity, us_gdp: what the FRED connector returns for fred://...?vintage=2025-07-30), and every
    vintage of the six series published from June 2021 to that day (us_nowcast_vintages.csv). Live, the same reads go
    to FRED and ALFRED (the vintages through ALFRED's API, which needs a FRED API key).

    The indicators, all public domain: payroll employment (BLS), industrial production (Federal Reserve Board), retail
    and food services sales (Census Bureau), housing starts (Census Bureau) and real personal consumption
    expenditures (BEA), each as its monthly growth, 100 times the change in its log; GDP growth is 400 times the
    change in real GDP's log, an annual rate. The growth rates are kept updated (derived series), so the data as known
    on a day, and each vintage, recompute them from the levels then published.

    Release calendar… with Source: vintages dates each figure by the day ALFRED's vintages first hold it, its actual release
    day (June 2025's payrolls on 3 July, the day before the holiday). A vintage that only revised earlier figures
    dates nothing: the calendar holds first releases, and revisions stay in the vintages, where the backtests and the
    tracking read them on the day they came out. Figures published before June 2021 are all dated by the archive's
    first vintage; every day the demo uses is later. GDP's figures (and growth, derived from them) are dated by the
    same calendar; its 30-day publication lag dates any the calendar does not list, and the eve's quarterly data.

    The bridge equations regress GDP growth on the quarterly means of the five growth rates. The main one (bridge)
    has an interaction of payrolls and consumption besides, and forecasts the quarter's missing months with a VAR(2)
    of the five indicators together, given every figure already out (Fill months: indicators together), so a
    payroll figure moves the forecast of the same month's consumption; linear_bridge has neither, each indicator's
    months forecast by its own AR(2). The dynamic factor model has one factor common to the five and GDP. All start
    in 2007, when monthly real consumption starts (since BEA's 2023 comprehensive update), leave the pandemic's months
    out of estimation (March 2020 to June 2021), and are estimated on the data as known on 29 July 2025 (Data as known
    on a day...). The interaction is negative: when jobs and spending grow fast together GDP grows by less than the
    two alone say (they carry the same news), and when both fall together by more. It has the same coefficient on
    2007-2019 alone (-25, p = 0.08, and Akaike's criterion prefers it there); on 2007-2025 its p-value is 0.007 and
    both Akaike's and Schwarz's criteria prefer it. It and the VAR were chosen on data that include the backtest's
    quarters (of the four combinations, this one did best), so the backtest flatters them somewhat; the
    coefficients are re-estimated each quarter on the data as then known.

    The backtests are real time and exploratory: each quarter from 2022Q1 to 2025Q1, nowcast every 12 days from 84
    days before its end to 24 days after, each day from the vintages published by then and dated by the calendar
    (the parameters re-estimated once a quarter), and scored against GDP's first release, beside an AR(1) on the same
    days. Day 24 is the last before every one of the 13 first releases (the earliest came 25 days after its quarter,
    the latest 30), so every nowcast scored is made before its quarter's figure is out; the test checks it. With 13
    quarters, and a specification chosen on them, the comparison is exploratory (the backtest's graph says so). After
    the quarter's end the main bridge equation beats the AR(1) (RMSE 1.2 and 1.4 against 1.7, 12 and 24 days after;
    Diebold-Mariano's p-values 0.03 and 0.03); the linear one does not (2.8 at 24 days). Within the quarter neither
    does better than the AR(1). The largest misses are the first half of 2022, when GDP's first estimates fell while
    payrolls boomed (both since revised up).

    Nowcast with bands makes the band of the nowcast on 29 July 2025, the eve of the advance estimate, from the
    backtest's errors 24 days after the quarter's end (the nearest it has to the eve's 29; 13 errors, all from days
    before their quarter's figure), with no normal assumption: 13 errors allow an 80% band (the smallest and largest
    error; 90% needs 19), -1.8 to 4.2 around 1.8, its lower tail longer than the normal 80% band's (-0.4 to 4.0), as
    the errors' largest are misses on the downside. It holds the advance estimate. The factor model's window shows its
    own nowcast and the 90% band from its standard error.

    Track a nowcast follows the bridge equation's nowcast of 2025Q2 from the quarter's start, on each release day of
    the calendar, until the advance estimate, each day on the vintages published by then (Vintages, under Advanced):
    a figure enters as first published (April's payrolls on 2 May at 0.111%, not the 0.099% of the 30 July
    vintage), and a later revision counts on the day it came out. Each day's change is split into each release's news
    and the revisions (the parameters held fixed, as estimated on the first day), with Order of releases order-free,
    each release's Shapley value over every order the day's releases and revisions could have come in. Industrial
    production and retail sales came out on the same day in April, May and June 2025, and with the VAR each moves the
    forecast of the other's and the others' missing months, so the order matters: over the quarter industrial
    production's news is +0.01 order-free and -0.18 in the order published, retail sales' -2.11 and -1.90 (with each
    indicator's months forecast alone, the two splits would be the same). The tracking's charts name each release by
    its source and GDP growth by its units (Series info).

    The story: the nowcast moved from 2.1% at the quarter's start to 1.9% on 18 July, after the last release before
    the figure: strong payrolls (+2.3) against weak retail sales (-2.1) and real consumption (-0.5), each also moving
    the VAR's forecast of the others' missing months. Three numbers differ: the tracking's last nowcast (1.86 on 18
    July, its parameters as estimated on 31 March), the eve's nowcast (1.81 on 29 July, the equation estimated on that
    day's data: Nowcast with bands), and the advance estimate published on 30 July (2.93), all GDP growth at an annual
    rate, 400 times the log change (3.0% at BEA's compound annual rate). The rebound came from imports falling back
    after the first quarter's tariff-driven surge, which no monthly activity indicator here measures. The band from
    past errors holds it.
    """
    import pandas as pd

    from .commands import (BacktestNowcasts, DataAsOf, FitBridge, FitDynamicFactor, GenerateSeries, ImportVintages, LoadData,
                           LoadFromConnector, NowcastBands, ReadVintages, ReleaseCalendarFromVintages, SeriesInfo, TrackNowcast)

    ids = list(_US_MONTHLY)
    if live:  # FRED's and ALFRED's data: the two snapshots' reads, and each series' vintages through ALFRED's API
        s.run(LoadFromConnector("fred", ",".join(i.upper() for i in ids), start="1999-01", vintage=_US_AS_OF, name="monthly"))
        s.run(LoadFromConnector("fred", "GDPC1", start="1999Q1", vintage=_US_AS_OF, name="quarterly"))
        for sid in [*ids, "gdpc1"]:
            s.run(ReadVintages(sid.upper(), start="1999-01" if sid in ids else "1999Q1", name=f"{sid}_vintages"))
        vintages = ", ".join(f"{sid}_vintages" for sid in [*ids, "gdpc1"])
    else:
        s.run(LoadData(us_snapshot_file("us_activity"), name="monthly"))  # read as files: the project and an exported
        s.run(LoadData(us_snapshot_file("us_gdp"), name="quarterly"))  # script keep copies, checked by their SHA-256
        s.run(ImportVintages(us_vintages_file(), name="vintages"))
        vintages = "vintages"
    s.run(GenerateSeries("gy", "400*dlog(gdpc1)", data="quarterly", keep_updated=True))  # GDP growth, % a year
    s.run(SeriesInfo("quarterly", "gy", json.dumps(_GY_INFO)))  # its name and units on the charts' axes
    for sid, growth in _US_MONTHLY.items():  # monthly growth, %
        s.run(GenerateSeries(growth, f"100*dlog({sid})", data="monthly", keep_updated=True))
    s.run(ReleaseCalendarFromVintages(vintages, releases=_US_RELEASES, name="calendar"))  # each figure's first release day
    s.run(DataAsOf(_US_EVE, data="monthly", calendar="calendar", name="monthly_eve"))  # the evening before the GDP figure
    s.run(DataAsOf(_US_EVE, data="quarterly", release_lags=_US_LAGS, name="quarterly_eve"))
    indicators = list(_US_MONTHLY.values())
    linear = f"gy ~ {' + '.join(indicators)}"
    s.run(FitBridge(linear, low="quarterly_eve", high="monthly_eve", mask=_US_MASK, name="linear_bridge"))
    s.run(FitBridge(f"{linear} + {_US_INTERACTION}", low="quarterly_eve", high="monthly_eve", mask=_US_MASK, fill="var", name="bridge"))
    s.run(FitDynamicFactor(", ".join(indicators), high="monthly_eve", quarterly="gy", low="quarterly_eve", mask=_US_MASK, name="dfm"))
    first, last = _US_BACKTEST
    for model, result in (("linear_bridge", "linear_bt"), ("bridge", "nowcast_bt")):
        s.run(BacktestNowcasts(model, "gy", first, last, low="quarterly", high="monthly", before=90, after=_US_LAST_DAY, step=12,
                               reestimate="quarter", release_lags=_US_LAGS, calendar="calendar", vintages=vintages, outturn="first",
                               label=_US_LABELS[result], name=result))
    eve = (pd.Period(_US_EVE, "D") - pd.Period(_US_TRACKED, "Q").end_time.to_period("D")).n  # the eve: 29 days after the quarter
    s.run(NowcastBands("bridge", low="quarterly_eve", high="monthly_eve", backtest="nowcast_bt", days=eve, coverage=_US_COVERAGE))
    s.run(TrackNowcast("bridge", "gy", _US_TRACKED, low="quarterly", high="monthly", before=91, after=31, step=0,
                       release_lags=_US_LAGS, calendar="calendar", news_order="order-free (Shapley)", vintages=vintages,
                       title=f"What moved the US GDP nowcast for {_US_TRACKED}?", name="tracking"))


def _qpm(s: Any, live: bool = False) -> None:
    """A quarterly projection model (QPM) for Canada: each step a dialog command, on Statistics Canada's and FRED's data.

    Why Canada: a small open economy with an inflation target since 1991 (2%, the midpoint of a 1-3% range), the
    economy Berg, Karam and Laxton (BKL, 2006) calibrated the QPM template for, and one whose central bank publishes the
    trends a QPM needs (potential output growth and the neutral rate, each April) and whose statistics are free to
    read and reuse (Statistics Canada's Open Licence; FRED's US series are in the public domain).

    The data. Offline (the default) three snapshots installed with pymetrix, each exactly what the statcan:// and
    fred:// connectors read on 12 December 2026, from 1999 to 2026Q3, the last quarter of Canadian GDP (released 28
    November 2026; scripts/make_ca_qpm.py): ca_quarterly (real GDP, Statistics Canada table 36-10-0104-01, v62305752;
    US real GDP and the Congressional Budget Office's real potential GDP, FRED GDPC1 and GDPPOT), ca_monthly (the CPI,
    seasonally adjusted, table 18-10-0006-01, v41690914; the US CPI and the effective federal funds rate, CPIAUCSL and
    FEDFUNDS) and ca_daily (the Bank of Canada's target for the overnight rate, table 10-10-0139-01, v39079; Canadian
    dollars per US dollar, the Federal Reserve's H.10, DEXCAUS). Live, the same six reads go to Statistics Canada and
    FRED, for the same periods: the data as published today (no key needed). Monthly and daily series are averaged to
    quarters (a quarter missing a month, or a week of business days, is left missing: the US CPI of 2025Q4, whose
    October was never published, is). The model observes them as BKL's template does: GDP, the CPIs and the exchange
    rate as 100 times their logs, the rates in percent, the US output gap as 100 times the log of GDP over potential.
    The data are revised history, not what was known at each date.

    The calibration. BKL's coefficients for Canada (their Table 1), with the steady state set to the Bank of Canada's
    own estimates (Monetary Policy Report, April 2026, Appendix): potential growth 1.5% (its 2028 figure, the end of
    its projection), a neutral real rate of 0.75% (the midpoint of its 2.25%-3.25% nominal range less the 2% target)
    and a US neutral real rate of 1% (its 2.5%-3.5% range for the US, less 2%). The template's own values (3% growth
    and a 2.7% real rate, from BKL's Canada of the 1990s) would read today's Canada as far below potential and call for
    rates near 5%. Every value's source is in qpm's Parameters and Shocks (Template model's Sources); those BKL do not
    publish (the trends' persistence and shock sizes) are the template's. The four main shocks' sizes (output gap,
    inflation, policy rate, exchange rate) are estimated by maximum likelihood on 2000Q1-2019Q4, before the pandemic,
    whose quarters would otherwise set them; the forecast's fan comes from them. Headline CPI inflation, energy
    included, makes the inflation shock large (about 2 points at an annual rate).

    The steps: the Kalman filter (Kalman filter..., with standard errors) estimates the output gap, the neutral real
    rate and the trend real exchange rate over the history (filtered, the QPM's own reading). The QPM has the
    multivariate filter's labour block (template qpm with unemployment=1: Okun's law and a NAIRU, in quarterly form),
    with the Labour Force Survey's unemployment rate observed, so its gap must also explain unemployment; its shock
    sizes are the template's (estimating the unemployment gap's too leaves the likelihood on a ridge, where the
    optimiser can take minutes to settle; see docs/known-gaps.md). The NAIRU's anchor (u_ss, 7%) is Canada's average
    unemployment rate over 2000-2019, an assumption stated as such: the Bank of Canada publishes no level for it, and
    the NAIRU itself is filtered from the data, drifting back to the anchor only slowly. The multivariate filter of
    Blagrave et al. (2015, annual: GDP, inflation and unemployment, the years' averages) is estimated at its posterior
    mode, and its potential growth for 2023-2025, with its
    standard error, goes into the QPM's filter as soft tunes in each year's fourth quarter, recorded with their source
    (filtered_mvf): it reads faster potential growth through the population surge (about 2.4% against the QPM's own
    1.6%-1.7%), so more slack now. Both filters use GDP and inflation, so the tunes reuse information: they are
    judgement about potential growth, not independent evidence. A figure shows the gap, potential growth, the NAIRU,
    the neutral rate and the trend real exchange rate. Forecast from estimated model gives the baseline to 2029Q4 from the tuned
    state of 2026Q3, the policy rate following BKL's rule, with 1,000
    draws of the estimated shocks; Fan chart... makes the two-piece normal fan of inflation around it, its width from
    the draws, skewed up by 0.2 points over the first five quarters (judgement: the Bank's statement of 9 December
    2026 expected producer and import price inflation to push consumer prices up in the months ahead; balanced after),
    with each quarter's own chance of leaving the 1-3% range (not the chance of a path over several quarters); the
    widths are conditional on the parameters as estimated. The scenario (rate_held) holds the policy rate at 2.48% in
    2026Q4 and 2.75% in 2027Q1, the rule after: the data end in 2026Q3 (September), but the Bank's decisions to 9
    December 2026 are known (2.25% until 28 October, 2.5% until 9 December, 2.75% since, carried to the quarter's end:
    2.48% on average), and 2027Q1's 2.75% is assumed. The path is anticipated in the model (known in advance); Compare
    scenarios gives it less the baseline, a conditional scenario's effect, not a forecast of the Bank. The demo opens
    on one chart, How much slack did Canada have in 2026Q3?: the QPM's own output gap and the gap with the
    multivariate filter's potential growth, with 90% bands given the calibration, its footnote giving the three tunes.
    The model's solution (sol: its balanced growth path, decision rules and roots) and the response to a +1 point
    policy-rule innovation (irf) show the model before it meets the data. Policy-rule benchmarks puts five published rules'
    prescriptions beside the actual rate, with the QPM's own gap, inflation target and neutral rate.

    What it shows: a gap of about -1.4% in 2026Q3 with the multivariate filter's potential growth (-0.7% without;
    standard error about 0.6), the unemployment rate (6.4%) above a NAIRU near 6%, a neutral real rate near 0.7%; BKL's rule
    would raise the rate well above the Bank's 2.75%, and the held lower path leaves inflation higher for longer and
    needs more tightening later in the model. These are a teaching model's answers: BKL's coefficients are for Canada
    a generation ago, headline inflation here includes energy, and nothing in the model knows about tariffs or oil.
    """
    import json

    import pandas as pd

    from .commands import (AddSeriesFrom, CompareScenarios, ConvertFrequency, EstimateModel, ForecastModel, GenerateSeries, KalmanFilter,
                           LoadExample, LoadFromConnector, LoadTemplate, MakeFanChart, ModelImpulseResponses, PlotSeries,
                           PolicyRuleBenchmarks, SeriesInfo, SolveRationalExpectations)

    if live:  # the same periods as Statistics Canada and FRED publish them today
        for dataset, provider, codes, start, end in _CA_READS:
            name = dataset if provider == "statcan" else f"us_{dataset}" if dataset != "daily" else "fx_daily"
            s.run(LoadFromConnector(provider, codes, start=start, end=end, name=name))
            if provider == "fred":
                s.run(AddSeriesFrom(data=dataset, other=name))
    else:
        for dataset in ("quarterly", "monthly", "daily"):
            s.run(LoadExample(f"ca_{dataset}", name=dataset))
    for dataset in ("monthly", "daily"):  # quarterly averages; a quarter missing a month or a week is left missing
        s.run(ConvertFrequency(data=dataset, freq="Q", how="mean", name=f"{dataset}_q"))
        s.run(AddSeriesFrom(data="quarterly", other=f"{dataset}_q"))
    for series, (formula, label, units) in _CA_OBSERVED.items():  # what the QPM observes, as BKL's template names them
        s.run(GenerateSeries(series, formula, data="quarterly", keep_updated=True))
        s.run(SeriesInfo("quarterly", series, json.dumps({"label": label, "units": units})))
    s.run(LoadTemplate("qpm", params=_CA_VALUES, sources="\n".join(f"{k}: {v}" for k, v in _CA_SOURCES.items()), name="qpm"))
    s.run(SolveRationalExpectations("qpm", name="sol"))  # its balanced growth path, solution and roots
    s.run(ModelImpulseResponses("sol", "e_rs", size=1.0, periods=12, name="irf"))  # a +1 point policy-rule innovation
    first, last = _CA_ESTIMATE
    s.run(EstimateModel("qpm", data="quarterly", estimate="sd_e_y_gap, sd_e_pi, sd_e_rs, sd_e_z", start=first, end=last,
                        name="qpm_fit"))
    s.run(KalmanFilter("qpm_fit", data="quarterly", se=True, name="filtered"))  # the QPM's own reading
    # the multivariate filter (Blagrave et al. 2015) on annual GDP and inflation: its potential growth, with its standard
    # error, into the QPM's filter as soft tunes in each year's fourth quarter (the how-to "Take a multivariate filter's
    # potential output into a QPM forecast round")
    s.run(ConvertFrequency(data="quarterly", freq="Y", how="mean", name="annual"))  # a year missing a quarter is left missing
    s.run(GenerateSeries("obs_pi", "obs_l_cpi - obs_l_cpi[-1]", data="annual", keep_updated=True))
    s.run(SeriesInfo("annual", "obs_pi", json.dumps({"label": "CPI inflation, Canada, annual average", "units": "percent"})))
    s.run(LoadTemplate("mvf", params=f"g_ss={_CA_G_SS:g}, u_ss={_CA_U_SS:g}", name="mvf",
                       sources="\n".join(f"{k}: {v}" for k, v in _MVF_SOURCES.items())))
    s.run(EstimateModel("mvf", data="annual", end=str(int(_CA_END[:4]) - 1), name="mvf_fit"))
    s.run(KalmanFilter("mvf_fit", data="annual", se=True, name="potential"))
    years = s["potential"].frame
    growth = {f"g_bar[{y}Q4]": round(float(years.loc[pd.Period(y, "Y"), "g_bar"]), 2) for y in _MVF_YEARS}
    error = {f"g_bar[{y}Q4]": round(float(years.loc[pd.Period(y, "Y"), "g_bar_se"]), 2) for y in _MVF_YEARS}
    tunes, tune_sd = (", ".join(f"{k}={v:g}" for k, v in d.items()) for d in (growth, error))
    s.run(KalmanFilter("qpm_fit", data="quarterly", se=True, tunes=tunes, tune_sd=tune_sd, tune_source="g_bar=potential",
                       name="filtered_mvf"))
    # the question the demo opens on: the QPM's own gap and the gap with the multivariate filter's potential growth
    for data, suffix, words in (("filtered", "qpm", "QPM's own filter"),
                                ("filtered_mvf", "mvf", "with the multivariate filter's potential growth")):
        s.run(GenerateSeries(f"y_gap_{suffix}", "y_gap", data=data, keep_updated=False))
        s.run(GenerateSeries(f"y_gap_{suffix}_se", "y_gap_se", data=data, keep_updated=False))
        s.run(SeriesInfo(data, f"y_gap_{suffix}", json.dumps({"label": f"Output gap, {words}", "units": "percent of potential"})))
        s.run(SeriesInfo(data, f"y_gap_{suffix}_se", json.dumps({"label": f"Standard error of the output gap, {words}",
                                                                 "units": "percentage points"})))
    s.run(AddSeriesFrom(data="filtered_mvf", other="filtered", series="y_gap_qpm, y_gap_qpm_se"))
    judged_text = "; ".join(f"{k[6:12]} {v:g} (sd {error[k]:g})" for k, v in growth.items())
    s.run(PlotSeries("y_gap_qpm, y_gap_mvf", data="filtered_mvf", kind="fan", overlay=True, coverages="90", start="2022Q1",
                     name="slack", title="How much slack did Canada have in 2026Q3?",
                     subtitle="Revised data through 2026Q3. Output gap, % of potential; 90% bands given the calibration",
                     footnote=f"Tunes on potential growth from the multivariate filter (potential): {judged_text}.\n"
                              "Both filters use GDP and inflation: a judgement sensitivity, not independent evidence.\n"
                              "Next: qpm (calibration and sources), sol and irf (solution, a policy shock), comparison "
                              "(policy paths), fan."))
    s.run(PlotSeries("y_gap, g_bar, u_bar, rr_bar, z_bar", data="filtered_mvf", layout="each", start="2000Q1", name="gaps",
                     title="Canada: the QPM's gaps and trends, 2000Q1-2026Q3",
                     subtitle="Kalman-smoothed; potential growth tuned to the multivariate filter's for 2023-2025",
                     footnote="Data: Statistics Canada; FRED. Steady state: Bank of Canada (April 2026)"))
    start, end = _CA_FORECAST
    judged = {"tunes": tunes, "tune_sd": tune_sd, "tune_source": "g_bar=potential"}  # the state with the filter's potential growth
    s.run(ForecastModel("qpm_fit", start, end, data="quarterly", draws=1000, seed=1, name="baseline", **judged))
    s.run(MakeFanChart("baseline", variable="pi4", uncertainty_from="forecast", skew=_CA_SKEW, thresholds="1, 3",
                       data="filtered_mvf", name="fan",
                       note="Model-based uncertainty (draws of the estimated shocks, parameters as estimated)\n"
                            "with a +0.2 pp judgemental mean shift through 2027Q4; probabilities are each quarter's own."))
    s.run(ForecastModel("qpm_fit", start, end, data="quarterly", hold=_CA_BANK_PATH, free="e_rs", name="rate_held", **judged))
    s.run(CompareScenarios(solutions="baseline, rate_held", baseline="baseline", variables="pi4, y_gap, rs, z_gap", name="comparison",
                           labels="baseline: Policy rate by the model's rule\nrate_held: Rate held at 2.48% in 2026Q4, 2.75% in 2027Q1"))
    s.run(PolicyRuleBenchmarks("rs", "pi4", data="filtered_mvf", gap="y_gap", inflation_target="pi_tar", neutral_rate="rr_bar",
                               name="rules"))


# The consumption demo (_consumption): US data from FRED, one ALFRED vintage, 1960Q1-2026Q3; fits to 2019Q4
_C_VINTAGE, _C_START, _C_END = "2026-12-11", "1960Q1", "2026Q3"  # scripts/make_us_macro.py: the snapshot us_macro
_C_FIT_END = "2019Q4"  # the fits end before the pandemic, whose income support (2020-2021) no consumption function fits
_C_READS = (("PCECC96,GDPC1,GPDIC1,TNWBSHNO,GDPPOT", "1960Q1", "2026Q3"),  # quarterly
            ("DSPIC96,PCEPI,TB3MS,FEDFUNDS", "1960-01", "2026-09"))  # monthly, averaged to quarters
_C_SERIES = {  # the demo's series: formula, label, units, source
    "c": ("log(pcecc96)", "Real personal consumption expenditures (log)",
          "log of billions of chained 2017 dollars, seasonally adjusted at annual rates",
          "BEA: PCECC96, via FRED (ALFRED vintage of 2026-12-11)"),
    "y": ("log(dspic96)", "Real disposable personal income (log)",
          "log of billions of chained 2017 dollars, seasonally adjusted at annual rates, average of the quarter's months",
          "BEA: DSPIC96, via FRED (ALFRED vintage of 2026-12-11)"),
    "w": ("log(tnwbshno/pcepi)", "Real household net worth (log)",
          "log of households' and nonprofits' net worth at the quarter's end (millions of dollars) over the PCE price "
          "index (2017=100, average of the quarter's months)",
          "Federal Reserve Board, Financial Accounts of the United States (Z.1), B.101: TNWBSHNO; BEA: PCEPI; via FRED "
          "(ALFRED vintage of 2026-12-11)"),
    "r": ("tb3ms", "3-month Treasury bill rate", "percent a year, average of the quarter's months",
          "Federal Reserve Board, H.15: TB3MS, via FRED (ALFRED vintage of 2026-12-11)"),
}
_C_QUESTION = "How much of an extra dollar of income do US households spend?"
_C_EVENTS = "2001Q3=2001 tax rebates, 2008Q2=2008 stimulus payments, 2020Q2=2020 payments"  # when each enters the windows
_C_ROLLING = 40  # quarters: ten years in each window
_C_MPC = {"label": "Spending out of an extra dollar of income within the quarter (40-quarter rolling windows)",
          "units": "dollars of real consumption per dollar of real disposable income (chained 2017 dollars)",
          "source": "rolling: the slope of d(pcecc96) ~ d(dspic96) by least squares in each 40-quarter window, dated by "
                    "its last quarter (BEA: PCECC96, DSPIC96, via FRED)"}
_C_MPC_SE = {"label": "Standard error of the within-quarter MPC", "units": "dollars per dollar",
             "source": "rolling: the slope's standard error in each window (classic)"}


def us_macro_file() -> str:
    """Where the consumption demo's FRED snapshot is installed (us_macro, Parquet), for File → Load data…: read as a
    file, a project and an exported script keep a copy of it (scripts/make_us_macro.py builds it)."""
    from .datasets import path

    return str(path("us_macro"))


def mpcs(ecm: Any, data: Any, end: str = _C_FIT_END) -> dict[str, float]:
    """The consumption demo's marginal propensities to consume from its error-correction model, ``d(c) ~ d(y) + d(w) +
    c[-1] + y[-1] + w[-1]`` in logs: the elasticities (short run, the coefficient on d(y); long run, -y[-1]/c[-1]; of
    wealth, -w[-1]/c[-1]) times the sample's mean ratio of consumption to income (or to real net worth, in the same
    units), over the fit's own sample (``data`` from 1960 to ``end``). An elasticity times a ratio at the means: the
    propensities of the average quarter, not constants of the model."""
    import pandas as pd

    p = dict(zip(ecm.params.names, (float(v) for v in ecm.params.values)))
    frame = data.frame.loc[pd.Period(_C_START, "Q"):pd.Period(end, "Q")]
    ratio_y = float((frame["pcecc96"] / frame["dspic96"]).mean())  # both billions of chained 2017 dollars
    ratio_w = float((frame["pcecc96"] / (frame["tnwbshno"] / frame["pcepi"] * 100 / 1000)).mean())  # net worth in billions of 2017 dollars
    out = {"elasticity_short": p["d(y)"], "elasticity_long": -p["y[-1]"] / p["c[-1]"], "elasticity_wealth": -p["w[-1]"] / p["c[-1]"],
           "c_over_y": ratio_y, "c_over_w": ratio_w}
    out.update(short=out["elasticity_short"] * ratio_y, long=out["elasticity_long"] * ratio_y,
               wealth=out["elasticity_wealth"] * ratio_w, adjustment=-p["c[-1]"])
    return out


def _consumption(s: Any, live: bool = False) -> None:
    """How much of an extra dollar of income do US households spend? Lecture 1's consumption function on US data:
    each step a dialog command, on FRED's data.

    The data. Offline (the default) the snapshot us_macro installed with pymetrix: nine series as ALFRED had them on
    11 December 2026, 1960Q1-2026Q3 (2026Q3 the last quarter of real consumption and of the Financial Accounts),
    exactly what the FRED connector returns for them (scripts/make_us_macro.py), the monthly ones averaged to quarters.
    Read as a file, so a project and an exported script keep a copy, checked by its SHA-256. Live, the same two reads go
    to ALFRED for the same vintage, and the monthly series are averaged to quarters by Convert frequency: the same data.
    All are works of the US government in the public domain (BEA, the Federal Reserve Board, CBO; FRED: "Public Domain:
    Citation Requested"). The demo's series are generated from them: c, log real consumption (PCECC96); y, log real
    disposable income (DSPIC96); w, log real household net worth (TNWBSHNO, nominal, over the PCE price index PCEPI);
    r, the 3-month bill rate (TB3MS), there to try in an equation of one's own. Each has its label, units and source
    (Series info).

    The steps. A static consumption function, c on y by least squares (static: Keynes's, as an elasticity), and its
    diagnostics: Breusch and Godfrey's test for serial correlation (4 lags), White's for heteroskedasticity, and the
    CUSUM of recursive residuals for stability. A Durbin-Watson near 0.2 and all three rejected: the static fit's
    R-squared near 1 is two trending series, not a consumption function (Granger and Newbold 1974). A dynamic one, c on
    y and its own lag (dynamic: a partial adjustment, Brown 1952), and an error-correction model with wealth (ecm:
    Davidson, Hendry, Srba and Yeo 1978; wealth as in Ando and Modigliani's life-cycle model, 1963), d(c) on d(y), d(w)
    and the lagged levels c, y and w, whose coefficients give the long run (Engle and Granger 1987). Its residuals pass
    the CUSUM test but still fail Breusch and Godfrey's and White's, so its standard errors are Newey and West's (HAC);
    a lag of d(c), or DHSY's four-quarter differences, are the next things to try. All three are
    estimated on 1960Q1-2019Q4: the pandemic's income support (2020-2021) moved income far from spending in a way no
    consumption function of this kind fits. The fits are in logs, so their coefficients are elasticities; the marginal
    propensities to consume (MPC) are those elasticities times the sample's mean ratio of consumption to income (0.89),
    the propensities of the average quarter (``mpcs``). The rolling window (rolling) regresses the change in real
    consumption on the change in real disposable income, both in chained 2017 dollars, over 40-quarter windows from
    1960 to 2026: its slope is the share of an extra dollar spent within the quarter, in dollars, at each window's end,
    with its standard error; the demo opens on it with its 90% band (extra_dollar), the ECM's two propensities marked.
    Last, a dynamic forecast of c from 2020Q1 to 2026Q3 from the dynamic fit, given income as it turned out, with its
    95% interval (forecast): what the pre-pandemic consumption function says households would have spent.

    What it shows (vintage of 11 December 2026): about 23 cents of an extra dollar spent within the quarter and 73 in
    the long run (ecm), with about 3 cents of an extra dollar of wealth a year; the dynamic fit's are 7 and 90 cents.
    The within-quarter propensity averaged 0.34 in the windows ending before the 2001 tax rebates (0.05 to 0.58) and
    0.05 in those ending from 2001Q3 to 2019Q4 (-0.06 to 0.22), which take in the 2001 rebates and the 2008 stimulus
    payments, sent in a lump and spent over months (Johnson, Parker and Souleles 2006; Parker, Souleles, Johnson and
    McClelland 2013); with the pandemic's payments it falls below zero (-0.79 in 2020Q3, -0.30 at the end): income
    rose as spending fell. Spending fell below the forecast's band from 2020Q1 to 2021Q1 (12% below it in 2020Q2:
    lockdowns, then excess saving) and has been inside it, a little below the line, since 2021Q2.

    References: Ando, A. and Modigliani, F. (1963), "The 'life cycle' hypothesis of saving", American Economic Review
    53(1); Brown, T. M. (1952), "Habit persistence and lags in consumer behaviour", Econometrica 20(3); Davidson, J.,
    Hendry, D., Srba, F. and Yeo, S. (1978), "Econometric modelling of the aggregate time-series relationship between
    consumers' expenditure and income", Economic Journal 88; Engle, R. F. and Granger, C. W. J. (1987), "Co-integration
    and error correction", Econometrica 55(2); Granger, C. W. J. and Newbold, P. (1974), "Spurious regressions in
    econometrics", Journal of Econometrics 2(2); Johnson, D. S., Parker, J. A. and Souleles, N. S. (2006), "Household
    expenditure and the income tax rebates of 2001", American Economic Review 96(5); Kaplan, G. and Violante, G. L.
    (2014), "A model of the consumption response to fiscal stimulus payments", Econometrica 82(4); Parker, J. A.,
    Souleles, N. S., Johnson, D. S. and McClelland, R. (2013), "Consumer spending and the economic stimulus payments
    of 2008", American Economic Review 103(6).

    Caveats, on the charts' notes: aggregate data, so a propensity of the average dollar, not of any household (those
    with little cash spend much more: Kaplan and Violante 2014); logs, so elasticities, the MPCs at the means; chained
    dollars do not add up exactly; the vintage's data are revised history, not what was known at the time.
    """
    from .commands import (AddSeriesFrom, AddToDataset, ConvertFrequency, FitEquation, FitRolling, Forecast, GenerateSeries,
                           LoadData, LoadFromConnector, PlotSeries, RunTest, SeriesInfo)

    if live:  # ALFRED's vintage read again: the two reads of the snapshot, the monthly one averaged to quarters
        (quarterly, q_start, q_end), (monthly, m_start, m_end) = _C_READS
        s.run(LoadFromConnector("fred", quarterly, start=q_start, end=q_end, vintage=_C_VINTAGE, name="data"))
        s.run(LoadFromConnector("fred", monthly, start=m_start, end=m_end, vintage=_C_VINTAGE, name="monthly"))
        s.run(ConvertFrequency(data="monthly", freq="Q", how="mean", name="monthly_q"))
        s.run(AddSeriesFrom(data="data", other="monthly_q"))
    else:  # the snapshot, read as a file: the project and an exported script keep a copy, checked by its SHA-256
        s.run(LoadData(us_macro_file(), name="data"))
    for series, (formula, label, units, source) in _C_SERIES.items():
        s.run(GenerateSeries(series, formula, data="data", keep_updated=False))
        s.run(SeriesInfo("data", series, json.dumps({"label": label, "units": units, "source": source})))
    s.run(FitEquation("c ~ y", name="static", end=_C_FIT_END))  # Keynes's consumption function, in logs
    s.run(RunTest("static", "breusch_godfrey", options="lags=4", name="serial_correlation"))
    s.run(RunTest("static", "white", name="heteroskedasticity"))
    s.run(RunTest("static", "cusum", name="stability"))
    s.run(FitEquation("c ~ y + c[-1]", name="dynamic", end=_C_FIT_END))  # partial adjustment
    # DHSY, with wealth; HAC standard errors: its residuals still fail Breusch-Godfrey's and White's tests (not CUSUM)
    s.run(FitEquation("d(c) ~ d(y) + d(w) + c[-1] + y[-1] + w[-1]", cov="hac", name="ecm", end=_C_FIT_END))
    s.run(FitRolling("d(pcecc96) ~ d(dspic96)", window=_C_ROLLING, name="rolling"))  # dollars on dollars: the MPC itself
    s.run(AddToDataset("rolling", "coef:d(dspic96)", series_name="mpc"))
    s.run(AddToDataset("rolling", "se:d(dspic96)", series_name="mpc_se"))
    s.run(SeriesInfo("data", "mpc", json.dumps(_C_MPC)))
    s.run(SeriesInfo("data", "mpc_se", json.dumps(_C_MPC_SE)))
    m = mpcs(s["ecm"], s["data"])
    s.run(PlotSeries("mpc", data="data", kind="fan", coverages="90", start="1970Q1", name="extra_dollar", title=_C_QUESTION,
                     reference=f"{m['long']:.2f}=ecm: long run, {m['short']:.2f}=ecm: short run, 0", events=_C_EVENTS,
                     subtitle=f"Spent within the quarter: {_C_ROLLING}-quarter rolling windows, each dated by its last quarter; 90% bands",
                     footnote=f"ecm, 1960Q1-{_C_FIT_END}: MPCs {m['short']:.2f} (short run) and {m['long']:.2f} (long run), "
                              f"its elasticities {m['elasticity_short']:.3f} and {m['elasticity_long']:.3f} times the mean "
                              f"ratio of consumption to income, {m['c_over_y']:.3f}.\n"
                              "Aggregate data: the average dollar's propensity, not any household's. Chained 2017 dollars.\n"
                              f"Data: BEA, Federal Reserve Board via FRED (vintage {_C_VINTAGE}). "
                              "Next: static's Diagnostics, dynamic, ecm, forecast."))
    s.run(Forecast("dynamic", "2020Q1", _C_END, dynamic=True, name="forecast"))  # given income as it turned out


# The zero-lower-bound demo (_zlb, the demo policy_and_nonlinear): a calibrated New Keynesian model with a floor on the
# policy rate, beside the US federal funds rate and PCE inflation of 2006-2016 (the snapshot us_macro, or FRED live)
_ZLB_QUESTION = "How long does a demand shock the size of 2008–09 keep the policy rate at the floor?"
_ZLB_CAVEAT = "Illustrative calibration, not an estimate of the episode"
_ZLB_VALUES = "sigma=1, beta=0.995, kappa=0.17, rho=0, phi_pi=1.5, phi_y=0.125, r_ss=2, pi_ss=2, rho_d=0.9"
_ZLB_SHOCK = "ey[1]=-0.6"  # sized so the rate without the bound falls about as far as the Fed's cut of 2007-09 (_zlb)
_ZLB_STEADY_RATE = 4.0  # the model's policy rate in the steady state, percent a year: r_ss + pi_ss
_ZLB_START = "2009Q1"  # the model's first quarter: the first at the floor (the target range 0-0.25% from 16 December 2008)
_ZLB_SPAN = ("2006Q1", "2016Q4")  # the data context
_ZLB_CUT = ("2007Q1", "2009Q1")  # the cut: the quarterly average federal funds rate at its peak and at the floor
_ZLB_FLOOR = 0.25  # a quarter is at the floor when the federal funds rate averages below this (the target range's top)
_ZLB_WEIGHTS = "pi=1, y=0.019"  # the welfare-based loss: kappa/epsilon on the output gap (see _ZLB_SOURCES)
_ZLB_PERSISTENCE = "0.8, 0.85, 0.9, 0.925, 0.95"  # rho_d, around Eggertsson and Woodford's 0.9
_ZLB_MONTHLY = ("FEDFUNDS,PCEPI", "2005-01", "2016-12")  # live: FRED's monthly series, averaged to quarters (2005: a lag)
_GALI = "Galí (2015), Monetary Policy, Inflation, and the Business Cycle, 2nd ed., chapter 3"
_ZLB_SOURCES = {  # where every value of the calibration comes from (LoadTemplate's Sources; the Parameters and Shocks views)
    "sigma": f"{_GALI}: log utility in consumption (sigma = 1)",
    "beta": "0.995: a steady real rate of 2% a year, the natural rate r_ss (Galí's 0.99 gives 4%, far above the US "
            "natural rate before the crisis)",
    "kappa": f"{_GALI}: the slope his baseline implies (Calvo probability 3/4, inverse Frisch elasticity 5, alpha 1/4, "
             "epsilon 9), 0.17 with beta = 0.995",
    "rho": f"{_GALI}: his Taylor rule has no smoothing (with the template's 0.8 the rate falls slowly, and a shock that "
           "cuts it 5 points is several times larger)",
    "phi_pi": "Taylor (1993), Carnegie-Rochester Conference Series 39; Galí (2015), chapter 3: 1.5",
    "phi_y": "Taylor (1993): 0.5 on the output gap in the annual rate, 0.125 in the model's quarterly rate (Galí 2015, "
             "chapter 3)",
    "i_floor": "lower_bound = 0: the federal funds target range of 0-0.25% from 16 December 2008 to 16 December 2015, as a "
               "floor of 0% a year; in the model's quarterly units (0 - r_ss - pi_ss)/4 = -1, with r_ss = 2 (Holston, "
               "Laubach and Williams 2017, Journal of International Economics 108, S59-S75: the US natural rate 2.3% in "
               "2007, on the eve of the crisis) and pi_ss = 2 (the FOMC's longer-run goal for PCE inflation, January 2012)",
    "rho_d": "Eggertsson and Woodford (2003), Brookings Papers on Economic Activity 2003(1): the natural rate falls to "
             "-2% a year and stays there with probability 0.9 a quarter (10 quarters expected); here the persistence of an AR(1) demand shifter",
    **{f"sd_{s}": "the template's (pymetrix): the shock sizes behind the optimal-policy losses, not estimated"
       for s in ("ey", "epi", "ei")},
}
_ZLB_WEIGHT_SOURCE = (f"the welfare-based loss of {_GALI.split(',')[0]}, chapter 5: the output gap weighted by kappa/epsilon "
                      "= 0.17/9 = 0.019 against quarterly inflation")
_ZLB_LABELS = {  # the data and the model's paths in them: label, units
    "fedfunds": ("Federal funds rate, effective", "percent a year, average of the quarter's months"),
    "pce_infl": ("PCE inflation", "percent a year: the quarter's change in the PCE price index, annualised (400 x log change)"),
    "model_rate": ("Policy rate in the model, with the lower bound", "percent a year"),
    "model_rate_without": ("Policy rate in the model, without the bound", "percent a year"),
    "model_infl": ("Inflation in the model, with the lower bound", "percent a year, quarter on quarter annualised"),
    "model_infl_without": ("Inflation in the model, without the bound", "percent a year, quarter on quarter annualised"),
    "model_y": ("Output gap in the model, with the lower bound", "percent of potential"),
    "model_y_without": ("Output gap in the model, without the bound", "percent of potential"),
}


def zlb_numbers(s: Any) -> dict[str, Any]:
    """The zero-lower-bound demo's headline numbers from its session: the Fed's cut and its quarters at the floor in
    the data, the model's cut without the bound and its quarters at the floor, and the cost of the floor (the output
    gap's and inflation's troughs and the output gap summed over the path, with the bound and without)."""
    import pandas as pd

    rate = s["us"].frame["fedfunds"]
    first, last = (pd.Period(p, "Q") for p in _ZLB_SPAN)
    path = s["zlb_episode"]
    floor = [int(p) for p in path.binding.index[path.binding.iloc[:, 0]]]
    data_floor = rate.loc[first:last][rate.loc[first:last] < _ZLB_FLOOR]
    return {"fed_cut": float(rate.loc[pd.Period(_ZLB_CUT[0], "Q")] - rate.loc[pd.Period(_ZLB_CUT[1], "Q")]),
            "data_quarters": len(data_floor), "data_from": str(data_floor.index[0]), "data_to": str(data_floor.index[-1]),
            "model_cut": float(_ZLB_STEADY_RATE - path.measured_linear["rate"].min()),
            "model_quarters": len(floor), "model_to": str(pd.Period(_ZLB_START, "Q") + len(floor) - 1) if floor else "",
            "y_min": float(path.frame["y"].min()), "y_min_without": float(path.linear["y"].min()),
            "y_sum": float(path.frame["y"].sum()), "y_sum_without": float(path.linear["y"].sum()),
            "infl_min": float(path.measured["infl"].min()), "infl_min_without": float(path.measured_linear["infl"].min())}


def _zlb(s: Any, live: bool = False) -> None:
    """Monetary policy at the zero lower bound: how long does a demand shock the size of 2008-09 keep the policy rate at
    the floor? Each step a dialog command; the model is calibrated, not estimated, and the data are context, not
    evidence it fits: an illustrative calibration, not an estimate of the episode.

    The data. The effective federal funds rate (FEDFUNDS) and the PCE price index (PCEPI), quarterly averages of
    the months, from the snapshot us_macro installed with pymetrix (ALFRED's vintage of 11 December 2026, read as a file:
    scripts/make_us_macro.py, the consumption demo's data); live, the same two monthly series read from FRED for the same
    vintage and averaged to quarters by Convert frequency (no key). PCE inflation is the quarter's change at an annual
    rate (400 x log change), as the model's. The federal funds rate fell from 5.26% in 2007Q1 to 0.18% in 2009Q1, 5.1
    points, and averaged below 0.25% for 28 quarters, 2009Q1-2015Q4 (the target range of 0-0.25% from 16 December
    2008 to 16 December 2015).

    The model. The New Keynesian template (Galí 2015, chapter 3: an IS curve, a Phillips curve and a Taylor rule, in
    quarterly percent deviations) with a floor on the policy rate (lower_bound=0: i ~ max(rule, i_floor)) and a
    persistent demand shifter d ~ rho_d d[-1] + ey in the IS curve, a fall in the natural rate that lasts. The values,
    each with its source (nk_zlb's Parameters and Shocks): Galí's baseline for sigma, kappa and the rule (phi_pi 1.5,
    phi_y 0.125, no smoothing); beta 0.995 for a natural rate of 2% (Holston, Laubach and Williams 2017) and an
    inflation target of 2% (the FOMC's, 2012), so a steady-state policy rate of 4% and a floor 4 points below it;
    Eggertsson and Woodford's (2003) persistence of 0.9 a quarter. The shock (ey = -0.6 in 2009Q1, from the steady
    state) is sized so the policy rate without the bound falls 5.1 points, as the Fed's did from 2007Q1 to 2009Q1: the
    size of 2008-09 measured by the policy response it called for. The model's path starts in 2009Q1, the first quarter
    at the floor.

    The steps. (1) The data context: the federal funds rate and PCE inflation, 2006-2016 (episode). (2) The bound
    (OccBin: Guerrieri and Iacoviello 2015): zlb_episode, the piecewise-linear path with the floor, dated from 2009Q1,
    its rate, inflation and output gap added to the data beside the federal funds rate (Add to dataset); the demo opens
    on floor, the question. (3) The cost: the same shock with and without the bound (cost): the output gap's trough
    doubles and inflation falls further. (4) Optimal policy without the bound, under commitment and under discretion,
    with Galí's welfare-based loss (the output gap weighted kappa/epsilon = 0.019 against quarterly inflation): the
    commitment's loss is lower, the gain from steering expectations. (5) The best simple rule (best_rule): phi_pi and
    phi_y minimising the same loss within bounds; phi_pi goes to its bound of 10 (in this model the harder the rule
    leans on inflation, the better), so its value says more about the bound than about policy. (6) The time at the
    floor as the shock's persistence varies (runs: rho_d from 0.8 to 0.95, the same shock): from none to 9 quarters,
    and the cost rises faster than the spell, as expected deflation raises the real rate the floor holds up. (7) A
    growth model at second order (rbc_second), the nonlinear half of the old demo: risk corrections to the steady state.

    What it shows: 3 quarters at the floor (2009Q1-2009Q3) in the model against 28 in the data. A demand shock the size
    of the Fed's cut keeps this model at the floor for a fraction of the time the Fed stayed there: the spell is the
    expected life of the shock, and the Fed's was longer because of what the model leaves out (a financial crisis and
    deleveraging, a lower natural rate after it, forward guidance and asset purchases, the Fed's caution about lifting
    off). The output gap's trough is -1.0% with the bound against -0.5% without (CBO's gap was about -6%): the shock
    sized by the rate cut is small in output, another reason not to read the episode off the model.

    References: Eggertsson, G. and Woodford, M. (2003), "The zero bound on interest rates and optimal monetary
    policy", Brookings Papers on Economic Activity 2003(1); Galí, J. (2015), Monetary Policy, Inflation, and the
    Business Cycle, 2nd ed., Princeton University Press; Guerrieri, L. and Iacoviello, M. (2015), "OccBin: a toolkit for
    solving dynamic models with occasionally binding constraints easily", Journal of Monetary Economics 70; Holston,
    K., Laubach, T. and Williams, J. C. (2017), "Measuring the natural rate of interest: international trends and
    determinants", Journal of International Economics 108; Taylor, J. B. (1993), "Discretion versus policy rules in
    practice", Carnegie-Rochester Conference Series on Public Policy 39; Federal Open Market Committee (2012),
    Statement on Longer-Run Goals and Monetary Policy Strategy.
    """
    from .commands import (AddToDataset, ConvertFrequency, GenerateSeries, LoadData, LoadFromConnector, LoadTemplate,
                           OccasionallyBinding, OptimalSimpleRule, ParameterSweep, PlotSeries, SeriesInfo, SolveOptimalPolicy,
                           SolveSecondOrder)

    def info(series: str) -> None:
        label, units = _ZLB_LABELS[series]
        s.run(SeriesInfo("us", series, json.dumps({"label": label, "units": units})))

    # (1) the data context: the federal funds rate and PCE inflation, 2006-2016
    if live:  # FRED's monthly series, the same vintage as the snapshot, averaged to quarters
        codes, first, last = _ZLB_MONTHLY
        s.run(LoadFromConnector("fred", codes, start=first, end=last, vintage=_C_VINTAGE, name="monthly"))
        s.run(ConvertFrequency(data="monthly", freq="Q", how="mean", name="us"))
    else:  # the consumption demo's snapshot, read as a file: the project and an exported script keep a copy
        s.run(LoadData(us_macro_file(), name="us"))
    s.run(GenerateSeries("pce_infl", "400*log(pcepi/pcepi[-1])", data="us", keep_updated=False))
    for series in ("fedfunds", "pce_infl"):
        info(series)
    start, end = _ZLB_SPAN
    s.run(PlotSeries("fedfunds, pce_infl", data="us", start=start, end=end, name="episode", reference="0=the floor",
                     events="2008Q4=target range 0-0.25%, 2015Q4=lift-off",
                     title="The federal funds rate and PCE inflation, 2006-2016",
                     subtitle="Percent a year: quarterly averages; PCE inflation the quarter's change, annualised",
                     footnote=f"Data: FRED (FEDFUNDS, PCEPI), ALFRED vintage of {_C_VINTAGE}."))
    # (2) the bound: the calibrated model, its sources, and the shock's path with the floor (OccBin), dated
    sources = "\n".join(f"{k}: {v}" for k, v in _ZLB_SOURCES.items())
    s.run(LoadTemplate("new_keynesian", params=f"{_ZLB_VALUES}, lower_bound=0", sources=sources, name="nk_zlb"))
    s.run(OccasionallyBinding("nk_zlb", _ZLB_SHOCK, periods=40, start=_ZLB_START, name="zlb_episode"))
    for item in ("rate", "rate_without", "infl", "infl_without", "y", "y_without"):
        s.run(AddToDataset("zlb_episode", f"path:{item}", data="us", series_name=f"model_{item}"))
        info(f"model_{item}")
    n = zlb_numbers(s)
    s.run(PlotSeries("fedfunds, model_rate, model_rate_without", data="us", start=start, end=end, name="floor",
                     reference="0=the floor", title=_ZLB_QUESTION,
                     subtitle=f"{_ZLB_CAVEAT}. Percent a year; the model from {_ZLB_START}",
                     footnote=f"At the floor: {n['model_quarters']} quarters in the model ({_ZLB_START}-{n['model_to']}), "
                              f"{n['data_quarters']} in the data ({n['data_from']}-{n['data_to']}).\n"
                              f"The shock (ey = -0.6) cuts the rate without the bound {n['model_cut']:.1f} points, as the "
                              f"Fed cut {n['fed_cut']:.1f} ({_ZLB_CUT[0]}-{_ZLB_CUT[1]}).\n"
                              "Calibration: Galí (2015), Eggertsson and Woodford (2003); sources in nk_zlb. Data: FRED."))
    # (3) the cost: the same shock with and without the bound
    s.run(PlotSeries("model_y, model_y_without, model_infl, model_infl_without", data="us", start=_ZLB_START, end="2012Q4",
                     name="cost", reference="0", title="The cost of the floor: the same shock with and without the bound",
                     subtitle=f"{_ZLB_CAVEAT}. Output gap, % of potential; inflation, % a year",
                     footnote=f"Output gap's trough {n['y_min']:.1f}% with the bound, {n['y_min_without']:.1f}% without; "
                              f"summed over ten years {n['y_sum']:.1f} against {n['y_sum_without']:.1f}.\n"
                              f"Inflation's trough {n['infl_min']:.1f}% against {n['infl_min_without']:.1f}%. "
                              "The model's gap is far smaller than the episode's (CBO: about -6%)."))
    # (4) optimal policy, without the bound: commitment and discretion, with the welfare-based loss, discounted as the
    # households discount (beta)
    no_bound = {k: v for k, v in _ZLB_SOURCES.items() if k != "i_floor"}
    s.run(LoadTemplate("new_keynesian", params=_ZLB_VALUES, sources="\n".join(f"{k}: {v}" for k, v in no_bound.items()), name="nk"))
    s.run(SolveOptimalPolicy("nk", "i", _ZLB_WEIGHTS, kind="commitment", beta=0.995, name="commitment"))
    s.run(SolveOptimalPolicy("nk", "i", _ZLB_WEIGHTS, kind="discretion", beta=0.995, name="discretion"))
    # (5) the best simple rule for the same loss
    s.run(OptimalSimpleRule("nk", "phi_pi, phi_y", _ZLB_WEIGHTS, lower="phi_pi=1.01, phi_y=0", upper="phi_pi=10, phi_y=5"))
    # (6) the time at the floor as the shock's persistence varies: the same shock, rho_d around Eggertsson and Woodford's
    s.run(ParameterSweep("nk_zlb", "rho_d", _ZLB_PERSISTENCE, what="occbin", periods=40, shocks=_ZLB_SHOCK, response="rate"))
    # (7) the nonlinear half: a growth model at second order
    s.run(LoadTemplate("rbc", name="rbc"))
    s.run(SolveSecondOrder("rbc", name="rbc_second"))


# The forecast round demo (_forecast_round): Lab 3 on US data, the snapshot us_macro (FRED, ALFRED vintage 2026-12-11)
_R_QUESTION = "Where are US growth and inflation heading over the next two years, and what does judgement add?"
_R_FIT = ("1985Q1", "2019Q4")  # after the Volcker disinflation, before the pandemic, whose quarters no VAR of this size fits
_R_FORECAST = ("2026Q4", "2028Q3")  # eight quarters from the snapshot's last (2026Q3)
_R_PREVIOUS = ("2025Q4", "2027Q3")  # the previous round's: the data truncated four quarters earlier (to 2025Q3)
_R_ROUNDS = ("2026Q3 round", "2025Q3 round")  # each round named by its last quarter of data
_R_SERIES = {  # the demo's series: formula, label, units, source
    "ly": ("log(gdpc1)", "Real GDP (log)", "log of billions of chained 2017 dollars, seasonally adjusted at annual rates",
           "BEA: GDPC1, via FRED (ALFRED vintage of 2026-12-11)"),
    "lc": ("log(pcecc96)", "Real personal consumption expenditures (log)",
           "log of billions of chained 2017 dollars, seasonally adjusted at annual rates",
           "BEA: PCECC96, via FRED (ALFRED vintage of 2026-12-11)"),
    "li": ("log(gpdic1)", "Real gross private domestic investment (log)",
           "log of billions of chained 2017 dollars, seasonally adjusted at annual rates",
           "BEA: GPDIC1, via FRED (ALFRED vintage of 2026-12-11)"),
    "gy": ("400*dlog(gdpc1)", "Real GDP growth", "% a year, annualised",
           "BEA: GDPC1, via FRED (ALFRED vintage of 2026-12-11)"),
    "pi": ("400*dlog(pcepi)", "PCE inflation", "% a year, annualised",
           "BEA: PCEPI, via FRED (ALFRED vintage of 2026-12-11)"),
    "r": ("fedfunds", "Federal funds rate", "% a year, quarterly average",
          "Federal Reserve Board, H.15: FEDFUNDS, via FRED (ALFRED vintage of 2026-12-11)"),
}
_R_JUDGEMENT = "2027Q1=-1.0, 2027Q2=0.5"  # GDP growth, percentage points (annualised)
_R_REASON = ("Illustrative, not a real event: suppose a harsh winter in January-February 2027 takes 1 point off annualised "
             "growth in 2027Q1, half made up in 2027Q2. Source: an assumption, of the order estimated for the winter of "
             "2014 (Bloesch and Gourio 2015, Chicago Fed Economic Perspectives 39(1))")
_R_NOTES = ("VAR(2) in GDP growth, PCE inflation and the federal funds rate, estimated on 1985Q1-2019Q4; FRED data as "
            "published by 11 December 2026. Conditional on the model and the judgement: not a forecast by any institution.")


def _forecast_round(s: Any, live: bool = False) -> None:
    """Where are US growth and inflation heading over the next two years, and what does judgement add? Lab 3's forecast
    round on US data: each step a dialog command, on FRED's data.

    The data. Offline (the default) the snapshot us_macro installed with pymetrix, which the consumption demo reads too:
    FRED's series as ALFRED had them on 11 December 2026, 1960Q1-2026Q3 (2026Q3 the last quarter of GDP), the monthly
    ones averaged to quarters (scripts/make_us_macro.py). Read as a file, so a project and an exported script keep a
    copy, checked by its SHA-256. Live, the same two reads go to ALFRED for the same vintage: the same data. All are works
    of the US government in the public domain (BEA, the Federal Reserve Board; FRED: "Public Domain: Citation
    Requested"). The demo's series are generated from them, each with its label, units and source (Series info): gy,
    real GDP growth (GDPC1), and pi, PCE inflation (PCEPI), both the quarter's change annualised (400 x log change); r,
    the effective federal funds rate (FEDFUNDS, the quarter's average); and the logs of real GDP, consumption and
    investment (ly, lc, li), Lab 3's variables on sample_macro, there to try the larger VAR.

    The steps. (1) A VAR with two lags in gy, pi and r (Sims 1980), by least squares on 1985Q1-2019Q4: after the
    Volcker disinflation, before the pandemic, whose quarters (GDP growth of -33% and +30% annualised) would dominate any
    VAR this size fits. It is stable (largest root 0.95) and leaves little dynamics in its residuals (portmanteau p
    0.14; 1 of 108 residual correlations outside the 95% band). The larger VAR, in the levels ly, lc, li, pi and r, was
    tried first and trimmed: on the same sample it forecasts the policy rate below zero by 2028 and GDP flat. (2) Its
    forecast of 2026Q4-2028Q3, eight quarters from the snapshot's last, with 95% intervals (fc), which allow for the
    shocks, not for uncertainty about the coefficients. (3) The 2026Q3 round (forecast_round): the forecast as a record
    of when, from which data and with which notes, whose fan has 30%, 60% and 90% bands; then the judgement, GDP growth
    lowered by 1 point in 2027Q1 and raised by 0.5 in 2027Q2 for an illustrative harsh winter, with its reason and its
    source (Judgement). It is an assumption, not a real event: of the order estimated for the winter of 2014 (Bloesch
    and Gourio 2015). (4) The round four quarters earlier (previous_round), rebuilt from the same vintage cut at 2025Q3:
    the same VAR (its sample ends in 2019Q4) forecasting 2025Q4-2027Q3; and the revisions to the overlapping quarters,
    with what changed between the rounds (revisions: Forecast > Revisions to a round). (5) The previous round against
    the four quarters that came in since, 2025Q4-2026Q3 (scores: Forecast > Score round). (6) The report's outline in
    the Report panel: the fan charts, the judgement, the revisions, the scores and the VAR; exporting it (the Report
    panel's Export..., or File > Export > Report) writes the file, which opening a demo never does. The demo opens on
    the round's fan charts, titled with the question (outlook).

    What it shows (vintage of 11 December 2026). Growth of 2.5% in 2026Q4 and about 2.7% a year from mid-2027 (the
    model's 3.0% in 2027Q1 lowered to 2.0% by the judgement, 2.75% raised to 3.25% in 2027Q2), with a 90% band about
    7 points wide; PCE inflation of 2.1% in 2026Q4 and about 2.2% after, near the Federal Reserve's 2% goal; the funds
    rate drifting from 3.75% to 3.6% by 2028Q3. Against the 2025Q3 round, growth is revised down 0.3 points in 2026Q4,
    down 0.7 in 2027Q1 and up 0.5 in 2027Q2 (mostly the judgement), inflation down by up to 0.2 points and the rate by
    0.2-0.4 points: the data since 2025Q3 (rate cuts, and inflation of 4.1% and 4.9% in 2026Q1 and Q2 that fell back to
    2.1% in 2026Q3). The 2025Q3
    round itself missed growth (RMSE 1.73 points over four quarters, worst in 2025Q4: 3.26% forecast, 0.21% outturn),
    under-predicted inflation (mean error +1.12) and over-predicted the funds rate by about half a point throughout
    (mean error -0.52). Four quarters are a record, not a test: the lab's backtest is the model's track record.

    References: Bloesch, J. and Gourio, F. (2015), "The effect of winter weather on U.S. economic activity", Federal
    Reserve Bank of Chicago, Economic Perspectives 39(1); Clements, M. P. and Hendry, D. F. (1998), Forecasting Economic
    Time Series, Cambridge University Press; Diebold, F. X. and Mariano, R. S. (1995), "Comparing predictive accuracy",
    Journal of Business and Economic Statistics 13(3); Litterman, R. B. (1986), "Forecasting with Bayesian vector
    autoregressions: five years of experience", Journal of Business and Economic Statistics 4(1); Sims, C. A. (1980),
    "Macroeconomics and reality", Econometrica 48(1); Stock, J. H. and Watson, M. W. (2001), "Vector autoregressions",
    Journal of Economic Perspectives 15(4).

    Caveats, on the chart's notes: conditional on the model and the judgement, not a forecast by any institution; the
    data are as published at the snapshot's vintage (revised history), so the previous round is rebuilt, not the one
    that could have been made in 2025, and it is scored against revised outturns, not first releases; the judgement is
    illustrative.
    """
    from .commands import (AddSeriesFrom, AdjustRound, ConvertFrequency, FigureOptions, FitVAR, Forecast, GenerateSeries, LoadData,
                           LoadFromConnector, MakeRound, RoundRevisions, ScoreRound, SeriesInfo)

    if live:  # ALFRED's vintage read again, as the consumption demo reads it: the same data as the snapshot
        (quarterly, q_start, q_end), (monthly, m_start, m_end) = _C_READS
        s.run(LoadFromConnector("fred", quarterly, start=q_start, end=q_end, vintage=_C_VINTAGE, name="data"))
        s.run(LoadFromConnector("fred", monthly, start=m_start, end=m_end, vintage=_C_VINTAGE, name="monthly"))
        s.run(ConvertFrequency(data="monthly", freq="Q", how="mean", name="monthly_q"))
        s.run(AddSeriesFrom(data="data", other="monthly_q"))
    else:  # the snapshot, read as a file: the project and an exported script keep a copy, checked by its SHA-256
        s.run(LoadData(us_macro_file(), name="data"))
    for series, (formula, label, units, source) in _R_SERIES.items():  # 1. the data
        s.run(GenerateSeries(series, formula, data="data", keep_updated=False))
        s.run(SeriesInfo("data", series, json.dumps({"label": label, "units": units, "source": source})))
    s.run(FitVAR("gy, pi, r", lags="2", start=_R_FIT[0], end=_R_FIT[1], name="var"))  # the model
    s.run(Forecast("var", *_R_FORECAST, data="data", name="fc"))  # 2. the baseline
    new, old = _R_ROUNDS
    s.run(MakeRound("fc", new, notes=_R_NOTES, name="forecast_round"))  # 3. the round, and judgement
    s.run(AdjustRound("forecast_round", "gy", _R_JUDGEMENT, _R_REASON))
    s.run(Forecast("var", *_R_PREVIOUS, data="data", name="fc_previous"))  # 4. the previous round, and the revisions
    s.run(MakeRound("fc_previous", old, notes=_R_NOTES, name="previous_round"))  # rebuilt from the same vintage
    s.run(RoundRevisions("previous_round", "forecast_round", name="revisions"))
    s.run(ScoreRound("previous_round", data="data", name="scores"))  # 5. the previous round against the outturns
    s.run(FigureOptions("forecast_round", title=_R_QUESTION, name="outlook",
                        subtitle=f"The {new}: a VAR's forecast to {_R_FORECAST[1]}, with judgement; 30%, 60% and 90% bands",
                        footnote="Conditional on the model and an illustrative judgement (a harsh winter in early 2027): not a "
                                 "forecast by any institution.\nData: BEA, Federal Reserve Board via FRED, as published by "
                                 f"11 December 2026 (vintage {_C_VINTAGE}). Next: Judgement, revisions, scores."))
    # 6. the report: its outline, in the Report panel (saved with the project); exporting it writes the file (File >
    # Export > Report), which opening a demo never does
    s.add_report_heading(f"US outlook: the {new}", level=1)
    s.add_report_text(f"{_R_QUESTION} {_R_NOTES}")
    s.add_to_report("outlook", caption="Growth, inflation and the policy rate: the round's fan charts")
    s.add_to_report("forecast_round", "Judgement", caption="The judgement, with its reason and source (illustrative)")
    s.add_report_heading("Since the last round", level=2)
    s.add_to_report("revisions", caption=f"Revisions from the {old} (data to 2025Q3) to the {new}")
    s.add_to_report("scores", caption=f"The {old} against the outturns, 2025Q4-2026Q3")
    s.add_report_heading("The model", level=2)
    s.add_to_report("var", "Summary", caption=f"VAR(2) in gy, pi and r, {_R_FIT[0]}-{_R_FIT[1]}")


# The forecast comparison demo (_forecast_comparison): the forecasting course's labs F1-F4 in miniature, on US data (the
# snapshot us_macro, FRED, ALFRED vintage 2026-12-11), every step a dialog of the Forecast menu
_F_QUESTION = "Can we tell which forecast of US inflation is best?"
_F_FIT = ("1985Q1", "1999Q4")  # the first origin's sample: after the Volcker disinflation; it grows by a quarter each origin
_F_ORIGINS = ("1999Q4", "2019Q3")  # 80 origins, each forecasting the next quarter: targets 2000Q1-2019Q4, before the pandemic
_F_READS = (("GDPC1,GDPPOT", "1983Q1", "2019Q4"),  # live: quarterly (1983: the first fit's four lags of inflation)
            ("PCEPI", "1983-01", "2019-12"))  # monthly, averaged to quarters
_F_SERIES = {  # the demo's series: formula, label, units, source
    "pi": ("400*dlog(pcepi)", "PCE inflation", "percent a year: the quarter's change, annualised (400 x log change)",
           "BEA: PCEPI, the average of the quarter's months, via FRED (ALFRED vintage of 2026-12-11)"),
    "gap": ("100*log(gdpc1/gdppot)", "Output gap", "percent of potential output (100 x log)",
            "BEA: GDPC1; Congressional Budget Office: GDPPOT (real potential GDP); via FRED (ALFRED vintage of 2026-12-11)"),
}
_F_LAGS = "pi[-1] + pi[-2] + pi[-3] + pi[-4]"  # a year of quarterly lags
_F_MODELS = {  # the rivals: name -> formula (FitEquation) or None (simple exponential smoothing), and what it is
    "mean": ("pi ~ 1", "the prevailing mean: the average of inflation to each origin"),
    "ar": (f"pi ~ {_F_LAGS}", "an AR(4): inflation on its last four quarters"),
    "pc": (f"pi ~ {_F_LAGS} + gap[-1]", "the AR(4) with last quarter's output gap: a backward-looking Phillips curve"),
    "ets": (None, "simple exponential smoothing: a level updated by a share of each error"),
}
_F_TESTS = (  # name, first, second, test: what each comparison asks
    ("dm_mean_ar", "bt_mean", "bt_ar", "diebold-mariano"),  # nested: Diebold-Mariano is undersized ...
    ("cw_mean_ar", "bt_mean", "bt_ar", "clark-west"),  # ... which Clark-West corrects
    ("cw_ar_pc", "bt_ar", "bt_pc", "clark-west"),  # does the gap help?
    ("dm_ets_ar", "bt_ets", "bt_ar", "diebold-mariano"),  # not nested
    ("dm_combination_ar", "combination", "bt_ar", "diebold-mariano"),  # the combination against the best single model
)


def _forecast_comparison(s: Any, live: bool = False) -> None:
    """Can we tell which forecast of US inflation is best? The forecasting course's labs F1-F4 in miniature on US data:
    each step a dialog of the Forecast menu, on FRED's data. The instructor walkthrough, "Teaching a forecasting
    session" (docs/teaching-forecasting.md, https://docs.pymetrix.org/teaching-forecasting/), builds a class on it.

    The data. Offline (the default) the snapshot us_macro installed with pymetrix, which the consumption, forecast round
    and New Keynesian estimation demos read too: FRED's series as ALFRED had them on 11 December 2026, the monthly ones
    averaged to quarters (scripts/make_us_macro.py). Read as a file, so a project and an exported script keep a copy,
    checked by its SHA-256. Live, GDPC1 and GDPPOT, and PCEPI, are read from ALFRED for the same vintage and PCEPI
    averaged to quarters by Convert frequency: the same data. All are works of the US government in the public domain
    (BEA, CBO; FRED: "Public Domain: Citation Requested"). The series, each with its label, units and source (Series
    info): pi, PCE inflation, 400 x the quarter's log change of PCEPI; gap, the output gap, 100 x log(GDPC1/GDPPOT).

    The steps. (1) Four rival forecasts of pi one quarter ahead, each fitted first on 1985Q1-1999Q4 (after the Volcker
    disinflation): mean, the prevailing mean (pi on a constant); ar, an AR(4); pc, the AR(4) with the output gap of the
    quarter before, a backward-looking Phillips curve (Stock and Watson 1999); ets, simple exponential smoothing, a
    local level (Stock and Watson 2007). mean is nested in ar, and ar in pc; ets nests neither. (2) A backtest of each
    (Forecast > Evaluate > Backtest): re-estimated at every origin from 1999Q4 to 2019Q3 on all the data from 1985Q1 (an expanding
    window), and forecast one quarter ahead: 80 forecasts of 2000Q1-2019Q4, before the pandemic, scored against the
    vintage's data. Each forecast's density is a normal with the forecast's standard error, so each backtest has
    density scores, PIT histograms and tests (Mincer-Zarnowitz efficiency, Berkowitz's test of the PITs, Christoffersen's
    of the 90% intervals) besides its RMSE. (3) Comparisons (Forecast > Evaluate > Compare backtests), at horizon 1 on squared
    errors: mean against ar by Diebold and Mariano (1995, with Harvey, Leybourne and Newbold's correction) and by Clark
    and West (2007), the test for nested models; ar against pc by Clark-West (does the gap help?); ets against ar by
    Diebold-Mariano (not nested). (4) The four combined with equal weights (Forecast > Evaluate > Combine forecasts; the density a
    linear pool of the four), and the combination against ar by Diebold-Mariano. (5) The forecasts and the outturns
    (Forecast > Evaluate > Plot forecasts and outturns): mean's, ar's and the combination's forecasts of each quarter beside the
    inflation that followed, with their RMSEs in the footnote. The demo opens on that chart, with Clark-West's test of
    mean against ar and Diebold-Mariano's of the same pair behind; each backtest's Forecasts and outturns view is the
    same chart for one model, and its Density scores, PIT and Tests views are the density check.

    What it shows (vintage of 11 December 2026). RMSEs over the 80 quarters: mean 1.69, ar 1.66, pc 1.68, ets 1.70
    points of annualised inflation; the combination 1.63. Diebold-Mariano cannot tell the mean from the AR (p 0.85),
    but Clark-West, the right test for nested models, says the AR is better (one-sided p 0.023): Diebold-Mariano is
    undersized for nested models, the lesson of lab F2. The output gap adds nothing (Clark-West p 0.60, in line with
    Atkeson and Ohanian 2001), and smoothing and the AR cannot be told apart (p 0.60). The equal-weight combination has
    the lowest RMSE and the best log score, yet is no significantly better than the AR (p 0.42). The densities: the
    AR's 90% intervals cover 90% of outcomes, yet its PITs fail Berkowitz's test (p 0.000005): 2008Q4's fall in
    inflation was nine of its standard errors below the forecast, far beyond a normal density's tail. The mean's fail
    too (p 0.00006), and it is biased (mean error -0.61); the pooled density fails least badly (p 0.027). Eighty
    quarters cannot rank forecasts this close: the tests say so, and the combination is the safe choice.

    References: Atkeson, A. and Ohanian, L. E. (2001), "Are Phillips curves useful for forecasting inflation?", Federal
    Reserve Bank of Minneapolis Quarterly Review 25(1); Berkowitz, J. (2001), "Testing density forecasts, with
    applications to risk management", Journal of Business and Economic Statistics 19(4); Christoffersen, P. F. (1998),
    "Evaluating interval forecasts", International Economic Review 39(4); Clark, T. E. and West, K. D. (2007),
    "Approximately normal tests for equal predictive accuracy in nested models", Journal of Econometrics 138(1);
    Diebold, F. X. and Mariano, R. S. (1995), "Comparing predictive accuracy", Journal of Business and Economic
    Statistics 13(3); Elliott, G. and Timmermann, A. (2016), Economic Forecasting, Princeton University Press; Harvey,
    D., Leybourne, S. and Newbold, P. (1997), "Testing the equality of prediction mean squared errors", International
    Journal of Forecasting 13(2); Stock, J. H. and Watson, M. W. (1999), "Forecasting inflation", Journal of Monetary
    Economics 44(2); Stock, J. H. and Watson, M. W. (2007), "Why has U.S. inflation become harder to forecast?",
    Journal of Money, Credit and Banking 39(s1); Timmermann, A. (2006), "Forecast combinations", Handbook of Economic
    Forecasting, vol. 1.

    Caveats: the data are the vintage's revised history, not what forecasters saw at each origin (a real-time backtest
    needs vintages: the example course's Lab 3); one quarter ahead only; the sample ends before the pandemic (run to
    2026Q2, 107 quarters, the AR edges past the combination, RMSE 1.64 against 1.65, and the mean falls behind, 1.85);
    the models are the course's teaching set, not the best forecasts of inflation available.
    """
    from .commands import (AddSeriesFrom, CombineForecasts, CompareBacktests, ConvertFrequency, FitEquation,
                           FitExponentialSmoothing, GenerateSeries, LoadData, LoadFromConnector, PlotBacktests, RunBacktest,
                           SeriesInfo)

    if live:  # ALFRED's vintage read again, as the consumption demo reads it: the same data as the snapshot
        (quarterly, q_start, q_end), (monthly, m_start, m_end) = _F_READS
        s.run(LoadFromConnector("fred", quarterly, start=q_start, end=q_end, vintage=_C_VINTAGE, name="data"))
        s.run(LoadFromConnector("fred", monthly, start=m_start, end=m_end, vintage=_C_VINTAGE, name="monthly"))
        s.run(ConvertFrequency(data="monthly", freq="Q", how="mean", name="monthly_q"))
        s.run(AddSeriesFrom(data="data", other="monthly_q"))
    else:  # the snapshot, read as a file: the project and an exported script keep a copy, checked by its SHA-256
        s.run(LoadData(us_macro_file(), name="data"))
    for series, (formula, label, units, source) in _F_SERIES.items():  # the data
        s.run(GenerateSeries(series, formula, data="data", keep_updated=False))
        s.run(SeriesInfo("data", series, json.dumps({"label": label, "units": units, "source": source})))
    start, end = _F_FIT
    for name, (formula, _) in _F_MODELS.items():  # 1. the rivals, fitted to the first origin
        s.run(FitEquation(formula, name=name, start=start, end=end) if formula else
              FitExponentialSmoothing("pi", name=name, start=start, end=end))
    for name in _F_MODELS:  # 2. each re-estimated at every origin, on an expanding window, one quarter ahead
        s.run(RunBacktest(name, *_F_ORIGINS, horizon=1, name=f"bt_{name}"))
    s.run(CombineForecasts(", ".join(f"bt_{n}" for n in _F_MODELS), method="equal", name="combination"))  # 4. combined
    for name, first, second, test in _F_TESTS:  # 3. and 4. the comparisons
        s.run(CompareBacktests(first, second, "pi", horizon=1, test=test, name=name))
    s.run(PlotBacktests("bt_mean, bt_ar, combination", variable="pi", horizon=1, title=_F_QUESTION, name="forecasts"))  # 5. the chart


# The New Keynesian estimation demo (_nk_estimation): US data, the snapshot us_macro (FRED, ALFRED vintage 2026-12-11)
_NK_QUESTION = "How strongly has the Fed responded to inflation?"
_NK_FIT = ("1985Q1", "2019Q4")  # after the Volcker disinflation, before the pandemic (as the forecast round's VAR)
_NK_READS = (("GDPC1,GDPPOT", "1984Q1", "2019Q4"),  # live: quarterly
             ("PCEPI,FEDFUNDS", "1984-01", "2019-12"))  # monthly, averaged to quarters (1984: the first quarter's change)
_NK_SERIES = {  # the observed series: formula, label, units, source
    "gap": ("100*log(gdpc1/gdppot)", "Output gap", "percent of potential output (100 x log)",
            "BEA: GDPC1; Congressional Budget Office: GDPPOT (real potential GDP); via FRED (ALFRED vintage of 2026-12-11)"),
    "infl": ("400*dlog(pcepi)", "PCE inflation", "percent a year: the quarter's change, annualised (400 x log change)",
             "BEA: PCEPI, the average of the quarter's months, via FRED (ALFRED vintage of 2026-12-11)"),
    "rate": ("fedfunds", "Federal funds rate, effective", "percent a year, average of the quarter's months",
             "Federal Reserve Board, H.15: FEDFUNDS, via FRED (ALFRED vintage of 2026-12-11)"),
}
_SW = "Smets and Wouters (2007), American Economic Review 97(3), Table 1A"
_NK_PRIORS = {  # estimated: prior (mean, standard deviation, as in Dynare) and where it comes from; phi_pi first (the question)
    "phi_pi": ("Normal(1.5, 0.25)", f"{_SW}: r_pi, the response to inflation, Normal(1.5, 0.25)"),
    "kappa": ("Gamma(0.5, 0.25)", "a loose Gamma(0.5, 0.25) for the Phillips curve's slope, after the small-scale New "
                                  "Keynesian models of An and Schorfheide (2007, Econometric Reviews 26) and Herbst and "
                                  "Schorfheide (2016, Bayesian Estimation of DSGE Models, chapter 2), not their exact values "
                                  "(their tables were not checked)"),
    "rho": ("Beta(0.75, 0.1)", f"{_SW}: rho, interest-rate smoothing, Beta(0.75, 0.10)"),
    "rho_d": ("Beta(0.5, 0.2)", f"{_SW}: the AR(1) coefficients of the shocks, Beta(0.5, 0.20)"),
    "rho_u": ("Beta(0.5, 0.2)", f"{_SW}: the AR(1) coefficients of the shocks, Beta(0.5, 0.20)"),
    **{f"sd_{e}": ("InvGamma1(0.2, inf)", f"a loose inverse gamma (mean 0.2, infinite standard deviation), the form of "
                                          f"{_SW.split(',')[0]}'s shock sizes (theirs: mean 0.1, 2 degrees of freedom)")
       for e in ("ey", "epi", "ei")},
}
_NK_FIXED = {  # calibrated: value and where it comes from
    "sigma": (1.0, "Galí (2015), Monetary Policy, Inflation, and the Business Cycle, 2nd ed., chapter 3: log utility"),
    "beta": (0.99, "Galí (2015), chapter 3: quarterly, a steady real rate of about 4% a year"),
    "phi_y": (0.125, "Taylor (1993), Carnegie-Rochester Conference Series 39: 0.5 on the output gap in the annual rate, "
                     f"0.125 in the model's quarterly rate; the mean of {_SW.split(',')[0]}'s prior for r_y. Fixed: "
                     "estimated, the posterior has two modes (phi_pi about 2.3 and about 1.1)"),
}
_NK_CAVEATS = ("phi_pi is conditional on phi_y = 0.125 (with 0.5 it is about 1.2). \"Above 1\" is a teaching shorthand: "
               "with smoothing,\nthe rule can be determinate below 1 (the generalised Taylor principle). The sample includes "
               "the zero lower bound\n(2009-15) and the rule is linear; on 1987-2007 the answer is similar (about 2.2).")


def nk_means(data: Any, span: tuple[str, str] = _NK_FIT) -> dict[str, float]:
    """The New Keynesian estimation demo's steady-state constants: the observed series' means over the fit's sample,
    so the model fits the data demeaned (gap_ss, the gap's mean; pi_ss, inflation's; r_ss, the funds rate's less
    inflation's), rounded to 4 decimals as LoadTemplate's Parameters show them."""
    frame = data.frame.loc[span[0]:span[1], ["gap", "infl", "rate"]]
    m = frame.mean()
    return {"gap_ss": round(float(m["gap"]), 4), "pi_ss": round(float(m["infl"]), 4),
            "r_ss": round(float(m["rate"] - m["infl"]), 4)}


def _nk_estimation(s: Any, live: bool = False) -> None:
    """How strongly has the Fed responded to inflation? A New Keynesian model estimated on US data: each step a dialog
    command, on FRED's data.

    The data. Offline (the default) the snapshot us_macro installed with pymetrix, which the consumption and forecast
    round demos read too: FRED's series as ALFRED had them on 11 December 2026, the monthly ones averaged to quarters
    (scripts/make_us_macro.py). Read as a file, so a project and an exported script keep a copy, checked by its SHA-256.
    Live, GDPC1 and GDPPOT, PCEPI and FEDFUNDS are read from ALFRED for the same vintage and the monthly ones averaged
    to quarters by Convert frequency: the same data. All are works of the US government in the public domain (BEA, CBO,
    the Federal Reserve Board; FRED: "Public Domain: Citation Requested"). The observed series, each with its label,
    units and source (Series info): gap, the output gap, 100 x log(GDPC1/GDPPOT) with the CBO's potential; infl, PCE
    inflation, 400 x the quarter's log change of PCEPI; rate, the effective federal funds rate (FEDFUNDS).

    The model. The new_keynesian template (Galí 2015, chapter 3): an IS curve, a Phillips curve and a Taylor rule with
    smoothing, i = rho i[-1] + (1 - rho)(phi_pi pi + phi_y y) + ei. Two of its options take it to these data: the output
    gap observed as it is (observe_gap=1: gap = gap_ss + y, in place of GDP growth) and AR(1) demand and cost-push
    shocks (rho_d, rho_u), as in Smets and Wouters (2007): with serially uncorrelated shocks the model has almost no
    persistence and fits far worse (its log likelihood about 300 lower). The constants gap_ss, pi_ss and r_ss are the
    series' means over 1985Q1-2019Q4 (``nk_means``), so the model fits the data demeaned. sigma = 1 and beta = 0.99 are
    Galí's; phi_y = 0.125 is Taylor's (1993) 0.5 on the gap in the annual rate, and Smets and Wouters's prior mean. It
    is fixed: estimated, the posterior has two modes (phi_pi about 2.3 with kappa about 0.8, and phi_pi about 1.1 with
    a Phillips curve almost flat), and a chain stays in the one it starts in. The template's Sources give every value's
    source and every prior's (the Parameters view).

    The steps. (1) The data and the template with its priors: phi_pi Normal(1.5, 0.25), rho Beta(0.75, 0.10), rho_d
    and rho_u Beta(0.5, 0.2) (Smets and Wouters 2007, Table 1A); kappa Gamma(0.5, 0.25), a loose prior after An and
    Schorfheide (2007) and Herbst and Schorfheide (2016), not their exact values (their tables were not checked); the
    shock sizes a loose inverse gamma. (2) The posterior mode (estimated), by the Kalman filter on 1985Q1-2019Q4: after the Volcker
    disinflation, before the pandemic. (3) Random-walk Metropolis-Hastings (posterior): 2 chains of 3000 draws after
    3000 of burn-in; the summary's notes give the acceptance rates and its R-hat column the convergence (1000 draws a
    chain do not converge reliably with the AR(1) shocks). (4) phi_pi's posterior against its prior (fed_response, the
    posterior's Graph with the question as its title; phi_pi the first panel). (5) Identification (Iskrev 2010): the
    Jacobian of the observables' moments has full rank, but kappa and sd_epi are almost collinear (0.999), as are rho_d
    and sd_ey and rho_u and kappa: a steeper Phillips curve with smaller cost-push shocks moves the moments of inflation
    much as a flatter one with larger shocks, and a more persistent shock much as a larger one; rho is flagged too,
    closest to rho_d. The priors and the other moments tell them apart; phi_pi and sd_ei are identified. (6) Each observed series' contribution to the smoothed
    variables (contributions, 8 quarters) and the impulse responses with posterior bands (the posterior's Impulse
    responses view: the model solved at 200 draws, the median and the 90% band).

    What it shows (vintage of 11 December 2026): phi_pi about 2.37, with a 90% HPD interval of about 2.13 to 2.61,
    against the prior's 1.5 +/- 0.25: the data move it about 3.5 prior standard deviations, and above 1 throughout.
    kappa about 0.69, rho about 0.85, rho_d about 0.96 and rho_u about 0.97.

    References: An, S. and Schorfheide, F. (2007), "Bayesian analysis of DSGE models", Econometric Reviews 26(2-4);
    Clarida, R., Galí, J. and Gertler, M. (2000), "Monetary policy rules and macroeconomic stability: evidence and some
    theory", Quarterly Journal of Economics 115(1); Galí, J. (2015), Monetary Policy, Inflation, and the Business
    Cycle, 2nd ed., Princeton University Press; Herbst, E. P. and Schorfheide, F. (2016), Bayesian Estimation of DSGE
    Models, Princeton University Press; Iskrev, N. (2010), "Local identification in DSGE models", Journal of Monetary
    Economics 57(2); Lubik, T. A. and Schorfheide, F. (2004), "Testing for indeterminacy: an application to U.S.
    monetary policy", American Economic Review 94(1); Smets, F. and Wouters, R. (2007), "Shocks and frictions in US
    business cycles: a Bayesian DSGE approach", American Economic Review 97(3); Taylor, J. B. (1993), "Discretion versus
    policy rules in practice", Carnegie-Rochester Conference Series on Public Policy 39; Woodford, M. (2003), Interest
    and Prices, Princeton University Press.

    Caveats, on the chart's notes: phi_pi is conditional on phi_y = 0.125 (with the template's 0.5 it is about 1.2);
    "phi_pi above 1" is a teaching shorthand, since with smoothing and a flat Phillips curve a rule can be determinate
    with phi_pi below 1 (the generalised Taylor principle: Woodford 2003, chapter 4); the sample includes the zero
    lower bound of 2009-15 while the rule is linear, and on 1987Q1-2007Q4 the answer is similar (about 2.2); the
    vintage's data are revised history, not what the Fed saw at the time.
    """
    from .commands import (AddSeriesFrom, CheckIdentification, ConvertFrequency, DataContributions, EstimateModel,  # pymetrix-macro's
                           FigureOptions, GenerateSeries, LoadData, LoadFromConnector, LoadTemplate, RunMCMC, SeriesInfo)

    if live:  # ALFRED's vintage read again, as the consumption demo reads it: the same data as the snapshot
        (quarterly, q_start, q_end), (monthly, m_start, m_end) = _NK_READS
        s.run(LoadFromConnector("fred", quarterly, start=q_start, end=q_end, vintage=_C_VINTAGE, name="data"))
        s.run(LoadFromConnector("fred", monthly, start=m_start, end=m_end, vintage=_C_VINTAGE, name="monthly"))
        s.run(ConvertFrequency(data="monthly", freq="Q", how="mean", name="monthly_q"))
        s.run(AddSeriesFrom(data="data", other="monthly_q"))
    else:  # the snapshot, read as a file: the project and an exported script keep a copy, checked by its SHA-256
        s.run(LoadData(us_macro_file(), name="data"))
    for series, (formula, label, units, source) in _NK_SERIES.items():  # 1. the observed series
        s.run(GenerateSeries(series, formula, data="data", keep_updated=False))
        s.run(SeriesInfo("data", series, json.dumps({"label": label, "units": units, "source": source})))
    means = nk_means(s["data"])  # 1. the model: the gap observed, AR(1) shocks, every value's source
    fixed = ", ".join(f"{k}={v:g}" for k, (v, _) in _NK_FIXED.items())
    params = f"{fixed}, observe_gap=1, rho_d=0.5, rho_u=0.5, " + ", ".join(f"{k}={v:g}" for k, v in means.items())
    sources = {**{k: src for k, (_, src) in _NK_FIXED.items()},
               **{k: f"the mean of {series} over {_NK_FIT[0]}-{_NK_FIT[1]}" + (" less the mean of infl" if k == "r_ss" else "")
                  for k, series in (("gap_ss", "gap"), ("pi_ss", "infl"), ("r_ss", "rate"))},
               **{k: f"estimated (this value only the start); prior {prior}: {src}" for k, (prior, src) in _NK_PRIORS.items()}}
    s.run(LoadTemplate("new_keynesian", params=params, name="nk", sources="\n".join(f"{k}: {v}" for k, v in sources.items())))
    s.run(EstimateModel("nk", estimate=", ".join(_NK_PRIORS), priors="; ".join(f"{k}={p}" for k, (p, _) in _NK_PRIORS.items()),
                        start=_NK_FIT[0], end=_NK_FIT[1], name="estimated"))  # 2. the posterior mode
    s.run(RunMCMC("estimated", draws=3000, chains=2, seed=1, name="posterior"))  # 3. Metropolis-Hastings
    post = s["posterior"]
    low, high = (float(v) for v in post.summary().to_frame().loc["phi_pi", ["HPD 90% low", "HPD 90% high"]])
    s.run(FigureOptions("posterior", title=_NK_QUESTION, name="fed_response", columns=4,  # 4. phi_pi: posterior and prior
                        subtitle=f"phi_pi (first panel): posterior mean {post.mean['phi_pi']:.2f}, 90% HPD {low:.2f}-{high:.2f}; "
                                 "prior dashed",
                        footnote=f"{_NK_CAVEATS}\nNew Keynesian model, {_NK_FIT[0]}-{_NK_FIT[1]}. Data: BEA, CBO, Federal "
                                 f"Reserve Board via FRED (vintage {_C_VINTAGE}).\nNext: identification, contributions, "
                                 "posterior's Impulse responses."))
    s.run(CheckIdentification("estimated"))  # 5. identification
    s.run(DataContributions("estimated", horizon=8))  # 6. each series' contribution; the posterior's Impulse responses view
