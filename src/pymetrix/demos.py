"""Demo projects: a session built step by step from the app's own commands, ready to explore.

    s = pymetrix.demo("forecast_round")      # File > Open demo project in the app
    s.script()                               # every step as Python
    demos()                                  # the names

Each demo runs the same commands as its course material, so its history, generated script, views and
provenance are those of a real session, and it can be saved, reopened and replayed like any project.
"""

from __future__ import annotations

import json
from typing import Any

from .errors import NotFoundError, SpecificationError

__all__ = ["demo", "demos", "headline", "missing", "needs", "title"]

_DEMOS = {
    "forecast_round": "Lab 3: a quarterly VAR forecast round with judgement (sample_macro, 2025Q1-2026Q4).",
    "consumption": "Lecture 1: a consumption function, its diagnostics and a dynamic version (sample_macro).",
    "nk_estimation": "A New Keynesian model estimated on (simulated) data: posterior mode, Metropolis-Hastings, identification "
                     "and the contribution of each observed series.",
    "policy_and_nonlinear": "The zero lower bound (OccBin), optimal policy under commitment and discretion, the best simple rule, "
                            "a parameter sweep, and a growth model at second order.",
    "capital_inflows": "Which emerging markets saw unusual capital inflows? IMF balance of payments data for 56 emerging markets "
                       "(the IMF's emerging market and middle-income economies with quarterly data, 2000Q1-2026Q2): how many of "
                       "four published rules flag a surge, or a sudden stop, in each country, in gross inflows and in net flows; one "
                       "reading traced back to its four rules; each country's inflows against its own history, by region, and the "
                       "group's inflows by type. Rerun it all in Python from History or Script.",
    "debt_sustainability": "Public debt sustainability of Brazil, India, Italy, Japan and South Africa (IMF World Economic "
                           "Outlook, 2000-2031), with the pymetrix-fiscal plugin: what drove each country's debt since 2000, "
                           "the WEO's baseline to 2031 with each assumption's source, the Debt Dynamics Tool's stress "
                           "tests, and the cyclically adjusted and structural balances.",
    "gdp_nowcast": "A real-time nowcast of US real GDP growth in 2025Q2 from five monthly indicators (payrolls, industrial "
                   "production, retail sales, housing starts, real consumption): bridge equations (linear; and with an "
                   "interaction of payrolls and consumption, its missing months forecast by a VAR of the indicators together) "
                   "and a dynamic factor model; the quarter's nowcast tracked release by release on the data as published "
                   "each day (ALFRED's vintages, each figure on its actual release day) with order-free (Shapley) news by "
                   "release, exploratory real-time backtests of 2022Q1-2025Q1 up to the day before GDP's first release, "
                   "scored against it, and the nowcast's band from the backtest's past errors. The data are snapshots of "
                   "FRED and ALFRED installed with pymetrix (pymetrix.demo(\"gdp_nowcast\", live=True) reads them live).",
}

_HEADLINES = {  # the windows the app opens with a demo, the last on top, each on the view that shows the work; a note
    "forecast_round": ((("var", "Summary"), ("forecast_round", "Graph")),
                       "the round's fan chart is open (the VAR behind it); its Judgement view shows the adjustment"),
    "consumption": ((("static", "Summary"), ("dynamic", "Summary")),
                    "the dynamic consumption function is open (the static one behind it); see its Diagnostics"),
    "nk_estimation": ((("estimated", "Summary"), ("posterior", "Summary")),
                      "the posterior is open (the mode behind it); identification and contributions are in Objects"),
    "policy_and_nonlinear": ((("commitment", "Graph"), ("zlb_episode", "Graph")),
                             "the zero-lower-bound episode is open (optimal policy behind it); the rest is in Objects"),
    "capital_inflows": ((("surges_heatmap", "Latest"),),
                        ("the latest surge signals are open: how many of four published rules flag a surge of gross inflows "
                         "in each country now; Graph is their history (Graph: <region>, one region's), and the notes under "
                         "the table say where to go next")),
    "debt_sustainability": ((("stress_ZAF", "Stress tests"), ("rg_heatmap", "Graph"), ("debt_paths", "Figure")),
                            ("debt paths open; behind them: why does South Africa's debt rise under the growth shock? "
                             "(stress_ZAF, growth_ZAF)")),
    "gdp_nowcast": ((("nowcast_bt", "Graph"), ("nowcast_bands", "Graph"), ("tracking", "Waterfall")),
                    ("what moved the US GDP nowcast for 2025Q2 is open: each release's order-free (Shapley) contribution, "
                     "on the data as published each day. Next: the tracking's News (each figure's release day, month, "
                     "first-published reading, expected reading and contribution in GDP points) and News flow; "
                     "nowcast_bands, the eve's nowcast with its 80% band from 13 past errors; nowcast_bt, the exploratory "
                     "backtest against an AR(1) (linear_bt, the linear bridge on the same days)")),
}

_TITLES = {  # each demo's name for people (the Start window's Demos task); the id is what code uses
    "forecast_round": "Forecast round",
    "consumption": "Consumption function",
    "nk_estimation": "New Keynesian estimation",
    "policy_and_nonlinear": "Policy at the lower bound",
    "capital_inflows": "Capital inflows to emerging markets",
    "debt_sustainability": "Debt sustainability",
    "gdp_nowcast": "Real-time GDP nowcast",
}

_NEEDS = {  # the dialogs (pymetrix.commands names) each demo's steps run: missing() checks they can be had
    "forecast_round": ("LoadExample", "GenerateSeries", "FitVAR", "Forecast", "MakeRound", "AdjustRound"),
    "consumption": ("LoadExample", "FitEquation"),
    "nk_estimation": ("LoadTemplate", "EstimateModel", "RunMCMC", "CheckIdentification", "DataContributions"),
    "policy_and_nonlinear": ("LoadTemplate", "OccasionallyBinding", "SolveOptimalPolicy", "OptimalSimpleRule",
                             "ParameterSweep", "SolveSecondOrder"),
    "capital_inflows": ("LoadExample", "LoadFromConnector", "AddSeriesFrom", "GenerateSeries", "ToWide", "MakeSurveillanceHeatmap",
                        "AggregateEntities", "Filter"),
    "debt_sustainability": ("LoadExample", "LoadFromConnector", "GenerateSeries", "SeriesInfo", "Slice", "ToWide", "RenameSeries", "PlotSeries",
                            "MakeSurveillanceHeatmap", "DebtProfileDialog", "DebtHistory", "DebtSustainability",
                            "DebtStressTests", "CyclicallyAdjustedBalance"),
    "gdp_nowcast": ("LoadData", "LoadFromConnector", "ImportVintages", "ReadVintages", "GenerateSeries", "SeriesInfo", "ReleaseCalendarFromVintages",
                    "DataAsOf", "FitBridge", "FitDynamicFactor", "BacktestNowcasts", "NowcastBands", "TrackNowcast"),
}

# dialogs a plugin gives (not pymetrix.commands names): the plugin, the module that defines them and how to install it
_PLUGIN_DIALOGS = {name: "fiscal" for name in ("DebtProfileDialog", "DebtHistory", "DebtSustainability", "DebtStressTests",
                                               "CyclicallyAdjustedBalance")}
_PLUGINS = {"fiscal": ("pymetrix-fiscal", "pymetrix_fiscal.app", 'python -m pip install "pymetrix[fiscal]" (in a clone of '
                                                                  "pymetrix: python -m pip install -e packages/pymetrix-fiscal)")}

_NK_DATA = '''nk_truth = nk.solve().simulate(120, nk.shock_sd, seed=11)
nk_truth.index = pd.period_range("1995Q1", periods=120, freq="Q", name="time")
data = nk.measurement.apply(Dataset.from_frame(nk_truth))'''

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


def demo(name: str = "forecast_round", *, live: bool = False, countries: Any = None) -> Any:
    """A new session with the demo's steps already run. The capital inflows and debt sustainability demos can instead
    read the IMF (``live=True``: the same steps on the data as they are today, which File → Refresh data… brings up to
    date), for their countries or for others (``countries``, ISO codes); the GDP nowcast demo, FRED and ALFRED
    (``live=True``: the same steps, the vintages read through ALFRED, which needs a FRED API key, ``FRED_API_KEY``)."""
    from .commands import AdjustRound, FitEquation, FitVAR, Forecast, GenerateSeries, LoadExample, MakeRound, Session

    if name not in _DEMOS:
        raise NotFoundError(f"no demo {name!r}; demos: {', '.join(_DEMOS)}")
    s = Session()
    s.demo = name
    if name in ("nk_estimation", "policy_and_nonlinear"):
        _models(s, name)
        s.dirty = False  # as opened: nothing changed yet
        return s
    if countries is not None and name not in ("capital_inflows", "debt_sustainability"):
        raise SpecificationError("only the capital_inflows and debt_sustainability demos take countries=...")
    if live and name not in ("capital_inflows", "debt_sustainability", "gdp_nowcast"):
        raise SpecificationError("only the capital_inflows, debt_sustainability and gdp_nowcast demos read their data "
                                 "live (live=True)")
    if name == "gdp_nowcast":
        _gdp_nowcast(s, live)
        s.dirty = False
        return s
    if name in ("capital_inflows", "debt_sustainability"):
        (_capital_inflows if name == "capital_inflows" else _debt_sustainability)(s, live or countries is not None, countries)
        s.dirty = False
        return s
    s.run(LoadExample())
    if name == "forecast_round":
        for series, formula in (("ly", "log(y)"), ("lc", "log(c)"), ("li", "log(i)")):
            s.run(GenerateSeries(series, formula))
        s.run(FitVAR("ly, lc, li", lags="2"))
        s.run(Forecast("var", "2025Q1", "2026Q4", name="fc"))
        s.run(MakeRound("fc", "2024Q4 round"))
        s.run(AdjustRound("forecast_round", "ly", "2025Q1=-0.004, 2025Q2=-0.002", "port strike cuts output in early 2025"))
    else:
        s.run(FitEquation("c ~ y", name="static"))
        s.run(FitEquation("c ~ y + c[-1]", name="dynamic"))
    s.dirty = False  # as opened: nothing changed yet
    return s


def _models(s: Any, name: str) -> None:
    """The modelling demos: each step a dialog command (data simulated by a typed step), as in the app."""
    from .commands import (CheckIdentification, DataContributions, EstimateModel, LoadTemplate, OccasionallyBinding,  # pymetrix-macro's
                           OptimalSimpleRule, ParameterSweep, RunMCMC, SolveOptimalPolicy, SolveSecondOrder)

    if name == "nk_estimation":
        s.run(LoadTemplate("new_keynesian", name="nk"))
        s.run_code(_NK_DATA)
        s.run(EstimateModel("nk", estimate="kappa, rho, sd_ei",
                            priors="kappa=Gamma(0.15, 0.05); rho=Beta(0.7, 0.1); sd_ei=InvGamma1(0.2, inf)", name="estimated"))
        s.run(RunMCMC("estimated", draws=1000, chains=2, seed=1, name="posterior"))
        s.run(CheckIdentification("estimated"))
        s.run(DataContributions("estimated", horizon=8))
        return
    s.run(LoadTemplate("new_keynesian", params="lower_bound=0", name="nk_zlb"))
    s.run(OccasionallyBinding("nk_zlb", "ey[1:4]=-2.5", periods=20, anticipated=True, name="zlb_episode"))
    s.run(LoadTemplate("new_keynesian", name="nk"))
    s.run(SolveOptimalPolicy("nk", "i", "pi=1, y=0.25", kind="commitment", name="commitment"))
    s.run(SolveOptimalPolicy("nk", "i", "pi=1, y=0.25", kind="discretion", name="discretion"))
    s.run(OptimalSimpleRule("nk", "phi_pi, phi_y", "pi=1, y=0.25", lower="phi_pi=1.01, phi_y=0", upper="phi_pi=10, phi_y=5"))
    # output's response to a cost-push shock doubles across phi_pi; to a demand shock it barely moves (see the help)
    s.run(ParameterSweep("nk", "phi_pi", "1.2, 1.5, 2, 3", what="irf", periods=12, response="y", shock="epi"))
    s.run(LoadTemplate("rbc", name="rbc"))
    s.run(SolveSecondOrder("rbc", name="rbc_second"))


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
        s.run(GenerateSeries(series, formula, data="flows", **options))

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
    s.run(GenerateSeries("group_gdp", "sum(gdp, time)", data="gdp"))  # the group's GDP each year, every country in it
    s.run(AddSeriesFrom("flows", "gdp", "gdp, group_gdp"))  # annual GDP in each quarter of its year
    gen("fdi", "l_nil_t_d_f")  # gross inflows by type, US dollars
    gen("pdebt", "l_nil_t_p_f3")
    gen("pequity", "l_nil_t_p_f5")
    gen("other", "l_nil_t_o_f - fillna(l_nil_t_o_f12_s1n, 0)")  # SDR allocations out (blank: none)
    gen("total", "fdi + pdebt + pequity + other")
    gen("net", "total - a_nfa_t_d_f - a_nfa_t_p_f - a_nfa_t_o_f")  # less gross outflows: net non-reserve flows
    gen("inflows", "100*movsum(total, 4)/gdp")  # 4-quarter sums, % of GDP
    gen("net_gdp", "100*movsum(net, 4)/gdp")
    s.run(ToWide("flows", "inflows", name="by_country"))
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
    s.run(AggregateEntities("flows", by="time", how="mean", name="em"))  # one row a quarter (the group's are the same in each)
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
    s.run(ToWide("flows", "surges, stops, net_surges, net_stops", name="counts"))
    traced = "BRA" in countries  # one reading traced back to its four rules: Brazil's surge of gross inflows in 2010Q4
    if traced:
        s.run(ToWide("flows", ", ".join(_RULES), name="rules"))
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
        s.run(GenerateSeries(series, formula, data="weo"))
        s.run(SeriesInfo(data="weo", series=series, info=json.dumps({"source": source})))
    s.run(GenerateSeries("r_g", "interest - 100*((1 + growth/100)*(1 + inflation/100) - 1)", data="weo"))
    for c in order:
        data, profile = f"weo_{c}", f"profile_{c}"
        s.run(Slice("weo", entity=c, name=data))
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
    s.run(ToWide("weo", "debt, r_g", name="by_country"))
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

    Release calendar from vintages dates each figure by the day ALFRED's vintages first hold it, its actual release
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
