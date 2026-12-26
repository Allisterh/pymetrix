"""Build the cross-section and panel example datasets in src/pymetrix/datasets (run from the repository root).

    python scripts/make_examples.py

Real datasets come from libraries whose terms allow redistribution, each recorded in the dataset's ``license``:
statsmodels' public-domain datasets, and linearmodels' (NCSA licence) copies of datasets from Wooldridge's
Econometric Analysis of Cross Section and Panel Data (the finance plugin's datasets are made by its own script). Simulated datasets are made with fixed seeds and their true
effects are stated in their descriptions. Needs statsmodels and linearmodels; the results are committed, so users
need neither.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pandas as pd

from pymetrix import Dataset
from pymetrix.metadata import DatasetMeta, Variable

OUT = Path(__file__).resolve().parents[1] / "src" / "pymetrix" / "datasets"
LINEARMODELS = "linearmodels (NCSA licence), from Wooldridge, Econometric Analysis of Cross Section and Panel Data"


def _labels(descr: str, columns: list[str]) -> dict[str, str]:
    """Variable labels from a dataset description of lines like 'educ  years of schooling'."""
    out = {}
    for line in descr.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and parts[0] in columns and parts[0] not in out:
            out[parts[0]] = parts[1].strip()
    return out


def _save(name: str, frame: pd.DataFrame, title: str, description: str, license: str, labels: dict[str, str],
          entity: str | None = None, time: str | None = None, freq: str | None = None) -> None:
    variables = {c: Variable(c, label=labels.get(c, "")) for c in frame.columns if c not in (entity, time)}
    data = Dataset.from_frame(frame, entity=entity, time=time, freq=freq, variables=variables,
                              meta=DatasetMeta(title=title, description=description, license=license))
    data.write(str(OUT / f"{name}.parquet"))
    print(f"{name}: {len(frame)} rows, {len(frame.columns)} columns")


def linearmodels_sets() -> None:
    for name, entity, time, title, extra in (
        ("mroz", None, None, "Married women's labour supply, 1975 (Mroz 1987)", "Tobit hours, Heckman wages, probit participation"),
        ("card", "id", None, "Returns to schooling and college proximity (Card 1995)", "instrumental variables: nearc4 for educ"),
        ("wage_panel", "nr", "year", "Young men's wages and unions, 1980-1987 (Vella and Verbeek 1998)", "panel wage equations"),
        ("jobtraining", "fcode", "year", "Michigan job-training grants to firms, 1987-1989 (Holzer et al. 1993)",
         "panel and difference-in-differences: grant on scrap rates"),
    ):
        module = importlib.import_module(f"linearmodels.datasets.{name}")
        frame = module.load()
        if name == "mroz":
            frame = frame.reset_index(drop=True)
            frame.insert(0, "woman", np.arange(1, len(frame) + 1))
            entity = "woman"
        if name == "card":  # this copy's id repeats (992 values for 3,010 people): number the rows, keep it as it is
            frame = frame.reset_index(drop=True).rename(columns={"id": "id_original"})
            frame.insert(0, "id", np.arange(1, len(frame) + 1))
        frame = frame.reset_index(drop=True)
        labels = _labels(module.DESCR or "", list(frame.columns))
        _save(name, frame, title, f"{extra}. {' '.join((module.DESCR or '').split()[:40])}…", LINEARMODELS, labels,
              entity=entity, time=time, freq="Y" if time else None)


def statsmodels_sets() -> None:
    nile = importlib.import_module("statsmodels.datasets.nile").load_pandas().data
    frame = pd.DataFrame({"year": nile["year"].astype(int), "volume": nile["volume"].astype(float)})
    _save("nile", frame, "Annual flow of the Nile at Aswan, 1871-1970", "the classic change point: a fall in the flow from 1898",
          "public domain (statsmodels' nile dataset; Cobb 1978)", {"volume": "annual flow, 10^8 cubic metres"}, time="year", freq="Y")
    rand = importlib.import_module("statsmodels.datasets.randhie").load_pandas().data.reset_index(drop=True)
    rand.insert(0, "person", np.arange(1, len(rand) + 1))
    _save("randhie", rand, "RAND Health Insurance Experiment: doctor visits", "counts: mdvis, the number of outpatient visits",
          "public domain (statsmodels' randhie dataset; RAND Health Insurance Experiment)",
          {"mdvis": "outpatient visits to a doctor", "lncoins": "log(coinsurance + 1)", "idp": "1 if individual deductible plan",
           "lpi": "log(max(1, annual participation incentive payment))", "fmde": "log(max(1, maximum dollar expenditure)) if no deductible",
           "physlm": "1 if physical limitation", "disea": "number of chronic diseases", "hlthg": "1 if good health",
           "hlthf": "1 if fair health", "hlthp": "1 if poor health"}, entity="person")
    anes = importlib.import_module("statsmodels.datasets.anes96").load_pandas().data.reset_index(drop=True)
    anes.insert(0, "respondent", np.arange(1, len(anes) + 1))
    _save("anes96", anes, "American National Election Study, 1996", "ordered and multinomial: PID, party identification from 0 "
          "(strong Democrat) to 6 (strong Republican); vote", "public domain (statsmodels' anes96 dataset; ANES)",
          {"PID": "party identification, 0 strong Democrat to 6 strong Republican", "popul": "population of the respondent's area, 1000s",
           "TVnews": "days a week watching TV news", "selfLR": "self-placement, 1 extremely liberal to 7 extremely conservative",
           "ClinLR": "placement of Clinton, 1 to 7", "DoleLR": "placement of Dole, 1 to 7", "age": "age in years",
           "educ": "education, 1 to 7", "income": "income group, 1 to 24", "vote": "1 if voted for Dole, 0 for Clinton"}, entity="respondent")
    grunfeld = importlib.import_module("statsmodels.datasets.grunfeld").load_pandas().data
    grunfeld = grunfeld.assign(year=grunfeld["year"].astype(int))
    _save("grunfeld", grunfeld, "Grunfeld's investment data, 11 US firms, 1935-1954", "panel and systems of equations",
          "public domain (statsmodels' grunfeld dataset; Kleiber and Zeileis)",
          {"invest": "gross investment", "value": "market value of the firm", "capital": "stock of plant and equipment"},
          entity="firm", time="year", freq="Y")


def simulated_sets() -> None:
    rng = np.random.default_rng(20261025)
    # difference-in-differences and event study: 50 states, 2000-2019; half adopt in 2010; the effect is 2.0
    states, years = 50, np.arange(2000, 2020)
    unit = rng.normal(0, 2, states)
    year_effect = np.cumsum(rng.normal(0.2, 0.3, len(years)))
    rows = []
    for s in range(states):
        treated = s < states // 2
        x = rng.normal(size=len(years))
        for j, yr in enumerate(years):
            post = int(treated and yr >= 2010)
            rows.append({"state": s + 1, "year": int(yr), "treated": int(treated), "post": int(yr >= 2010), "d": post, "x": float(x[j]),
                         "y": float(5 + unit[s] + year_effect[j] + 0.5 * x[j] + 2.0 * post + rng.normal(0, 1))})
    _save("policy_panel", pd.DataFrame(rows), "A policy adopted by half the states in 2010 (simulated)",
          "difference-in-differences and event studies: y = state + year effects + 0.5 x + 2.0 d + noise, d = treated and post (the true effect is 2.0)",
          "simulated by pymetrix (BSD-3)", {"treated": "1 for the states that adopt the policy", "post": "1 from 2010",
                                            "d": "1 where the policy is in force (treated and post)", "x": "a control", "y": "the outcome"},
          entity="state", time="year", freq="Y")
    # regression discontinuity: the score's cutoff at 0 raises the outcome by 1.5
    n = 2000
    score = rng.uniform(-1, 1, n)
    y = 1 + 0.8 * score + 0.5 * score**2 + 1.5 * (score >= 0) + rng.normal(0, 0.5, n)
    _save("rd_sample", pd.DataFrame({"id": np.arange(1, n + 1), "score": score, "above": (score >= 0).astype(int), "y": y}),
          "A programme given to those scoring at least 0 (simulated)",
          "regression discontinuity: y = 1 + 0.8 score + 0.5 score^2 + 1.5 above + noise (the true jump at 0 is 1.5)",
          "simulated by pymetrix (BSD-3)", {"score": "the running variable; the cutoff is 0", "above": "1 if score >= 0", "y": "the outcome"},
          entity="id")
    # synthetic control: region 1 adopts in 2005, lowering its outcome by 3; the others follow common factors
    regions, years = 20, np.arange(1990, 2016)
    factors = np.cumsum(rng.normal(0, 1, (len(years), 2)), axis=0)
    loads = rng.uniform(0.5, 1.5, (regions, 2))
    loads[0] = loads[1:4].mean(axis=0)  # region 1 within the donors' range, as synthetic control assumes
    rows = []
    for r in range(regions):
        for j, yr in enumerate(years):
            effect = -3.0 if r == 0 and yr >= 2005 else 0.0
            rows.append({"region": r + 1, "year": int(yr), "y": float(50 + loads[r] @ factors[j] + effect + rng.normal(0, 0.3))})
    _save("synth_panel", pd.DataFrame(rows), "One region's policy from 2005 (simulated)",
          "synthetic control: region 1 is treated from 2005 and its outcome falls by 3.0; regions 2-20 are the donors",
          "simulated by pymetrix (BSD-3)", {"y": "the outcome"}, entity="region", time="year", freq="Y")



def crisis_sets() -> None:
    """Early-warning indicators of banking crises: 12 countries, 1990Q1-2019Q4 (its own seed, so the other simulated
    datasets are unchanged). The chance of a crisis starting rises with the credit gap of a year before; a crisis lasts
    four to eight quarters, during which and for two years after which credit contracts (the post-crisis bias)."""
    rng = np.random.default_rng(20261203)
    countries, periods = [f"C{k:02d}" for k in range(1, 13)], pd.period_range("1990Q1", "2019Q4", freq="Q")
    rows = []
    for country in countries:
        gap, dsr, house, reserves = 0.0, 0.0, 0.0, 0.0
        left, cool = 0, 0  # quarters of crisis left; quarters before another can start
        history = []
        for t, period in enumerate(periods):
            lagged = history[t - 4] if t >= 4 else 0.0
            crisis = 0
            if left > 0:
                crisis, left = 1, left - 1
            elif cool == 0 and rng.uniform() < 1 / (1 + np.exp(-(-6.2 + 0.55 * lagged))):
                crisis, left, cool = 1, int(rng.integers(3, 8)), 0
            if crisis:
                cool = 12  # no new crisis within three years of one ending
            elif cool > 0:
                cool -= 1
            pull = -1.6 if crisis or (0 < cool < 12 and cool > 4) else 0.0  # deleveraging during and after a crisis
            gap = 0.9 * gap + 0.35 + pull + rng.normal(0, 1.4)
            dsr = 0.85 * dsr + 0.08 * gap + rng.normal(0, 0.45)
            house = 0.8 * house + 0.25 * gap + rng.normal(0, 2.2)
            reserves = 0.7 * reserves - 0.06 * gap + rng.normal(0, 1.0)
            history.append(gap)
            rows.append({"country": country, "quarter": str(period), "crisis": crisis, "credit_gap": gap, "dsr": dsr,
                         "house_gap": house, "reserves": reserves, "spread": rng.normal(1.5, 1.0)})
    frame = pd.DataFrame(rows)
    _save("crisis_panel", frame, "Banking crises and early-warning indicators, 12 countries (simulated)",
          "early-warning signals: a crisis starts with a chance that rises with the credit gap four quarters before; the debt "
          "service ratio and house price gap follow the credit gap, reserves fall a little as it rises, and the term spread is noise",
          "simulated by pymetrix (BSD-3)", {"crisis": "1 in each quarter of a banking crisis", "credit_gap": "credit-to-GDP gap, percentage points",
                                            "dsr": "debt service ratio, deviation from its mean", "house_gap": "house price gap, per cent",
                                            "reserves": "reserves growth, per cent", "spread": "term spread, percentage points (noise)"},
          entity="country", time="quarter", freq="Q")


def fci_sets() -> None:
    """Financial conditions (their own seed, so the other simulated datasets are unchanged).

    fci_panel: 8 countries, 1995Q1-2024Q4. A global financial cycle drives each country's price of risk, a slow credit
    cycle its leverage; five indicators measure the price of risk (two from 2000Q1 or 2003Q1 in some countries), two
    leverage (house prices from 2005Q1 in two countries) and two external conditions (the VIX, the same for all, and
    exchange-rate volatility). GDP growth falls with the price of risk of the quarter before, and its spread widens
    with it, so tight conditions lower the lower quantiles of growth more than the median.

    fci_monthly: one economy, 2000-01 to 2024-12. Ten financial indicators load on one factor, which also moves with
    current activity and inflation (what an adjusted index purges); three start late (2003, 2005, 2008)."""
    rng = np.random.default_rng(20261222)
    countries, periods = [f"C{k:02d}" for k in range(1, 9)], pd.period_range("1995Q1", "2024Q4", freq="Q")
    T = len(periods)
    world = np.zeros(T)
    for t in range(1, T):
        world[t] = 0.85 * world[t - 1] + rng.normal(0, 0.5)
    vix = 19 + 6 * world + rng.normal(0, 1.5, T)
    rows = []
    for k, country in enumerate(countries):
        price, lev, ext, growth = np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T)
        mean = 1.5 + 0.25 * k
        for t in range(1, T):
            price[t] = 0.6 * world[t] + 0.5 * price[t - 1] + rng.normal(0, 0.45)
            lev[t] = 0.95 * lev[t - 1] + rng.normal(0, 0.3)
            ext[t] = 0.5 * world[t] + 0.6 * ext[t - 1] + rng.normal(0, 0.5)
            spread = 1.2 + 0.9 * max(price[t - 1], 0.0)
            growth[t] = (mean + 0.3 * (growth[t - 1] - mean) - 0.8 * price[t - 1] - 0.15 * lev[t - 4 if t >= 4 else 0]
                         + spread * rng.normal(0, 1.0))
        late_vol, late_sov, late_house = k >= 4, k in (2, 5, 7), k in (6, 7)
        for t, period in enumerate(periods):
            rows.append({"country": country, "quarter": str(period), "growth": growth[t],
                         "corp_spread": 1.6 + 0.8 * price[t] + rng.normal(0, 0.25),
                         "bank_spread": 1.0 + 0.6 * price[t] + rng.normal(0, 0.3),
                         "equity_vol": np.nan if late_vol and period < pd.Period("2000Q1", freq="Q") else 18 + 5 * price[t] + rng.normal(0, 2.0),
                         "sov_spread": np.nan if late_sov and period < pd.Period("2003Q1", freq="Q") else 1.0 + 0.5 * price[t] + rng.normal(0, 0.3),
                         "equity_ret": 2.0 - 3.0 * price[t] + rng.normal(0, 3.0),
                         "credit_gap": 4.0 * lev[t] + rng.normal(0, 1.0),
                         "house_gap": np.nan if late_house and period < pd.Period("2005Q1", freq="Q") else 5.0 * lev[t] + rng.normal(0, 2.0),
                         "vix": vix[t], "fx_vol": 8 + 2.0 * ext[t] + rng.normal(0, 0.8)})
    labels = {"growth": "real GDP growth, per cent annualised", "corp_spread": "corporate bond spread, percentage points",
              "bank_spread": "interbank spread, percentage points", "equity_vol": "equity volatility, per cent (from 2000Q1 in C05-C08)",
              "sov_spread": "sovereign spread, percentage points (from 2003Q1 in C03, C06 and C08)", "equity_ret": "equity returns, per cent",
              "credit_gap": "credit-to-GDP gap, percentage points", "house_gap": "house price gap, per cent (from 2005Q1 in C07 and C08)",
              "vix": "the VIX, the same in every country", "fx_vol": "exchange-rate volatility, per cent"}
    _save("fci_panel", pd.DataFrame(rows), "Financial conditions and growth, 8 countries (simulated)",
          "growth at risk on a panel: the price of risk (spreads, volatility, equity returns) rises with a global financial cycle "
          "and lowers growth's lower quantiles more than its median a quarter later; leverage (credit and house price gaps) "
          "lowers growth a year later; external conditions (the VIX, exchange-rate volatility) follow the global cycle",
          "simulated by pymetrix (BSD-3)", labels, entity="country", time="quarter", freq="Q")

    months = pd.period_range("2000-01", "2024-12", freq="M")
    M = len(months)
    factor, activity, inflation = np.zeros(M), np.zeros(M), np.zeros(M)
    for t in range(1, M):
        activity[t] = 0.5 * activity[t - 1] - 0.3 * factor[t - 1] + rng.normal(0, 0.6)
        inflation[t] = 0.95 * inflation[t - 1] + rng.normal(0, 0.15)
        factor[t] = 0.9 * factor[t - 1] + rng.normal(0, 0.4)
    loads = {"corp_spread": 0.9, "hy_spread": 1.0, "ted_spread": 0.7, "mortgage_spread": 0.6, "equity_vol": 0.9, "vix": 0.95,
             "cp_spread": 0.7, "bank_cds": 0.8, "repo_spread": 0.6, "broker_leverage": 0.5}
    starts = {"broker_leverage": "2003-01", "bank_cds": "2005-01", "repo_spread": "2008-01"}
    frame = pd.DataFrame({"month": [str(m) for m in months], "ip_growth": 0.2 + activity, "inflation": 2.0 + inflation})
    for name, load in loads.items():
        x = load * factor - 0.25 * activity + 0.2 * inflation + rng.normal(0, 0.45, M)
        if name in starts:
            x[np.asarray(months < pd.Period(starts[name], freq="M"))] = np.nan
        frame[name] = x
    labels = {n: f"{n.replace('_', ' ')}, standardized units" + (f" (from {starts[n]})" if n in starts else "") for n in loads}
    labels.update({"ip_growth": "industrial production growth, per cent a month", "inflation": "consumer price inflation, per cent a year"})
    _save("fci_monthly", frame, "Financial conditions indicators of one economy, monthly (simulated)",
          "an NFCI-style index: ten financial indicators load on one factor, which also moves with current activity and inflation; "
          "three start late", "simulated by pymetrix (BSD-3)", labels, time="month", freq="M")


def qpm_sets() -> None:
    """A small open economy simulated from templates.qpm() at its defaults, observed as the template observes it."""
    from pymetrix import Scenario, templates

    qpm = templates.qpm()
    rng = np.random.default_rng(20261203)
    periods = pd.period_range("2000Q1", "2024Q4", freq="Q", name="time")
    shocks = {s: {str(p): v for p, v in zip(periods, rng.normal(0, sd, len(periods)))} for s, sd in qpm.shock_sd.items()}
    paths = qpm.solve().solve(None, ("2000Q1", "2024Q4"), Scenario(set=shocks, unanticipated=list(shocks))).frame
    paths = paths.loc["2000Q1":"2024Q4"]
    base = 100 * np.log(100)  # GDP and the CPIs start near 100 (their 100*log near 460.5), the exchange rate near 1
    offsets = {"l_gdp": base, "l_cpi": base, "l_cpi_rw": base}
    frame = pd.DataFrame({m.observable: paths[m.text.split("=")[1].strip()] + offsets.get(m.text.split("=")[1].strip(), 0.0)
                          for m in qpm.measurement.measurements}).round(4)
    frame.index = frame.index.astype(str)
    frame = frame.rename_axis("time").reset_index()
    _save("sample_open_economy", frame, "A small open economy (simulated from the QPM template)",
          "simulated from templates.qpm() at its defaults (Berg, Karam and Laxton's calibration for Canada), every shock drawn "
          "at its size; observed as the template observes it: real GDP, the CPI, the nominal exchange rate and the foreign CPI "
          "in 100*log, the policy and foreign interest rates, the foreign output gap",
          "simulated by pymetrix (BSD-3)", dict(qpm.measurement.labels), time="time", freq="Q")


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["crisis"]:  # only the crisis panel
        crisis_sets()
        raise SystemExit
    if sys.argv[1:] == ["fci"]:  # only the financial conditions sets
        fci_sets()
        raise SystemExit
    if sys.argv[1:] == ["qpm"]:  # only the open economy
        qpm_sets()
        raise SystemExit
    linearmodels_sets()
    statsmodels_sets()
    simulated_sets()
    crisis_sets()
    fci_sets()
    qpm_sets()
