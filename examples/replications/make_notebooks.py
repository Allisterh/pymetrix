"""Write the replication notebooks (examples/replications/*.ipynb) from the cells below, and run them.

    python examples/replications/make_notebooks.py            # write and run every notebook
    python examples/replications/make_notebooks.py hamilton_1989 --no-run

Each notebook loads its data, estimates the model as the paper does and prints the published numbers beside
pymetrix's. The notebooks that need the network (they fetch data that may not be kept in this repository) are written
but run only with --network. tests/test_replication_*.py assert the same comparisons, offline.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat

HERE = Path(__file__).resolve().parent

SETUP = """\
import warnings

import numpy as np  # noqa: F401 - the same first cell in every notebook
import pandas as pd

import pymetrix as pmx
from gallery import DATA, compare, published  # noqa: F401

pd.set_option("display.float_format", lambda v: f"{v:.4f}")
warnings.simplefilter("ignore")"""


NOTEBOOKS: dict[str, dict] = {}


def notebook(name: str, title: str, cells: list[tuple[str, str]], network: bool = False) -> None:
    NOTEBOOKS[name] = {"title": title, "cells": cells, "network": network}


# -- Hamilton (1989) -----------------------------------------------------------------------------------------------

notebook("hamilton_1989", "Hamilton (1989): a Markov-switching model of US GNP growth", [
    ("md", """\
# Hamilton (1989): a Markov-switching model of US GNP growth

Hamilton, J. D. (1989), "A new approach to the economic analysis of nonstationary time series and the business
cycle", *Econometrica* 57(2), 357-384.

Hamilton models quarterly growth of US real GNP as an AR(4) around a mean that switches between two unobserved
regimes, expansion and recession, which follow a first-order Markov chain. The autoregressive coefficients and the
variance are the same in both regimes. He estimates it by maximum likelihood on 1952Q2-1984Q4 (the first four
quarters of the series are the presample) and reports the estimates in Table I.

**Data.** 100 times the change in the log of real GNP, 1951Q2-1984Q4, the series Hamilton used, as statsmodels
ships it (BSD-3-Clause; the GNP figures are the BEA's, in the public domain): `data/hamilton_gnp.csv`, made by
`data/make_hamilton_gnp.py`.

**In pymetrix.** `MarkovSwitching("g ~ 1", regimes=2, ar=4)` with statsmodels' `switching_ar=False` (through
`backend_options`), so that only the mean switches, as in Hamilton's model.

**Published numbers.** `data/published/hamilton1989.json` and `hansen1992.json`, which say where each was
transcribed from."""),
    ("code", SETUP),
    ("code", """\
frame = pd.read_csv(DATA / "hamilton_gnp.csv", comment="#")
data = pmx.Dataset.from_frame(frame.set_index(pd.PeriodIndex(frame.pop("quarter"), freq="Q")))
fit = pmx.MarkovSwitching("g ~ 1", regimes=2, ar=4, backend_options={"model.switching_ar": False}).fit(data)
print(fit.summary())"""),
    ("md", """\
Regimes are numbered as estimated: the one with the higher mean is the expansion. Hamilton's p is the probability
of staying in expansion, q of staying in recession; he reports sigma, the standard deviation of the shocks."""),
    ("code", """\
c = fit.inference["coef"]
up = int(c["const[1]"] > c["const[0]"])  # the expansion regime
down = 1 - up
ours = {"alpha0": c[f"const[{down}]"], "alpha1": c[f"const[{up}]"] - c[f"const[{down}]"],
        "phi1": c["g[-1]"], "phi2": c["g[-2]"], "phi3": c["g[-3]"], "phi4": c["g[-4]"],
        "sigma": np.sqrt(c["sigma2"]),
        "p": fit.transition.iloc[up, up], "q": fit.transition.iloc[down, down], "loglike": fit.stats["loglike"]}
pub = published("hamilton1989")
compare(pub["values"], ours, pub["printed_decimals"])"""),
    ("md", """\
Every estimate is within 0.0011 of Table I: the largest differences are alpha0 (-0.3588 against -0.3577) and p
(0.9041 against 0.9049), in the fourth decimal Hamilton printed for them. Hamilton maximised the likelihood with
his own algorithm in 1989, and the differences are of the size a different optimiser's stopping point gives:
Hansen (1992) re-estimated the same model on the same data, and his Table II agrees with pymetrix to every digit he
printed, including the log likelihood:"""),
    ("code", """\
pub = published("hansen1992")
compare(pub["values"], ours, pub["printed_decimals"])"""),
    ("md", """\
The quarters with a smoothed probability of recession above one half fall in the NBER's recessions of the
period:"""),
    ("code", """\
recession = fit.probabilities()[f"regime {down}"]
print(", ".join(str(q) for q in recession.index[recession > 0.5]))"""),
])


# -- Durbin and Koopman: the Nile -----------------------------------------------------------------------------------

notebook("durbin_koopman_nile", "Durbin and Koopman: the local level model of the Nile", [
    ("md", """\
# Durbin and Koopman: the local level model of the Nile

Durbin, J. and Koopman, S. J. (2012), *Time Series Analysis by State Space Methods*, 2nd edition, Oxford University
Press, Section 2.10 (the same example is in Section 2.10 of the 2001 first edition).

The annual flow of the Nile at Aswan, 1871-1970, is modelled as a random walk (the level) observed with noise:
y(t) = mu(t) + epsilon(t), mu(t+1) = mu(t) + eta(t). The book estimates the two variances by maximum likelihood, with
the first level diffuse, and uses the example throughout its first part.

**Data.** The Nile series ships with pymetrix (`Dataset.example("nile")`, from statsmodels' public-domain copy;
Cobb 1978). The variances are on page 37 of the 2012 edition (`data/published/durbin_koopman_nile.json`).

**In pymetrix.** `UnobservedComponents("volume", trend="local level", cycle=0)`: a local level with an irregular,
estimated by exact diffuse maximum likelihood. pymetrix reports standard deviations; their squares are the
variances."""),
    ("code", SETUP),
    ("code", """\
fit = pmx.UnobservedComponents("volume", trend="local level", cycle=0).fit(pmx.Dataset.example("nile"))
print(fit.summary())"""),
    ("code", """\
sd = dict(zip(fit.params.names, fit.params.values))
ours = {"var_epsilon": sd["sd_irregular"] ** 2, "var_eta": sd["sd_trend"] ** 2}
pub = published("durbin_koopman_nile")
compare(pub["values"], ours, pub["printed_decimals"])"""),
    ("md", """\
Both variances round to the published values (15099 and 1469.1). The signal-to-noise ratio, var_eta / var_epsilon,
is 0.097, as in the book."""),
])


# -- Gurkaynak, Sack and Wright (2007) -------------------------------------------------------------------------------

notebook("gsw_2007", "Gürkaynak, Sack and Wright (2007): the Fed's Treasury yield curve", [
    ("md", """\
# Gürkaynak, Sack and Wright (2007): the Fed's Treasury yield curve

Gürkaynak, R. S., Sack, B. and Wright, J. H. (2007), "The U.S. Treasury yield curve: 1961 to the present", *Journal of
Monetary Economics* 54(8), 2291-2304.

The paper fits a Svensson curve (Nelson-Siegel's level, slope and curvature, plus a second curvature term) to
off-the-run Treasury coupon securities each day since 1961; the Federal Reserve Board keeps publishing it. For each
day the Board gives the six parameters (BETA0 to BETA3, TAU1, TAU2) and the curves they imply: zero-coupon yields
(SVENY, continuously compounded), instantaneous forward rates (SVENF) and par yields (SVENPY, coupon-equivalent), at
1 to 30 years, to four decimals. Before 1980 the curve is Nelson-Siegel (BETA3 0, TAU2 -999.99).

**Data.** Ten days of the Board's file, `data/gsw_yield_curve.csv` (public domain, the Board's website terms; made by
`data/make_gsw_yield_curve.py`).

**In pymetrix.** The finance plugin's `yield_curve(..., model="svensson", lam=1/TAU1, lam2=1/TAU2)`: its loadings are
the paper's equations with the decays written as rates. Two checks: (1) from the published parameters, pymetrix's
curve, forwards and par coupons against the Board's published yields; (2) fitted to the published zero-coupon yields
with the published decays, the factors pymetrix estimates against the published BETAs."""),
    ("code", SETUP + """
from dataclasses import replace

from pymetrix_finance import yield_curve

table = pd.read_csv(DATA / "gsw_yield_curve.csv", comment="#")
BETAS = ["BETA0", "BETA1", "BETA2", "BETA3"]


def curve_on(row):
    \"\"\"The day's published zero-coupon yields fitted with the published decays.\"\"\"
    n = [k for k in range(1, 31) if pd.notna(row[f"SVENY{k:02d}"])]
    names = [f"SVENY{k:02d}" for k in n]
    day = pd.Period(row["Date"], "D")
    data = pmx.Dataset.from_frame(pd.DataFrame([row[names].astype(float).to_numpy()], columns=names, index=pd.PeriodIndex([day])))
    svensson = row["TAU2"] > 0
    yc = yield_curve(data, names, n, model="svensson" if svensson else "nelson_siegel", lam=1 / row["TAU1"],
                     lam2=1 / row["TAU2"] if svensson else None)
    return yc, n, day"""),
    ("md", "**(1) The published curves from the published parameters.** The largest absolute difference, in percentage points, each day:"),
    ("code", """\
rows = {}
for _, row in table.iterrows():
    yc, n, day = curve_on(row)
    k = len(yc.factors.columns)
    yc = replace(yc, factors=pd.DataFrame([row[BETAS[:k]].to_numpy(float)], index=yc.factors.index, columns=yc.factors.columns))
    rows[row["Date"]] = {
        "zero-coupon": np.abs(yc.curve(day, n).to_numpy() - row[[f"SVENY{k:02d}" for k in n]].to_numpy(float)).max(),
        "forward": np.abs(yc.forwards(n, day).to_numpy() - row[[f"SVENF{k:02d}" for k in n]].to_numpy(float)).max(),
        "par": np.abs(np.array([yc.par_coupon(k, period=day) for k in n]) - row[[f"SVENPY{k:02d}" for k in n]].to_numpy(float)).max(),
        "maturities": len(n)}
pd.set_option("display.float_format", lambda v: f"{v:.7f}")
pd.DataFrame(rows).T"""),
    ("md", """\
Every difference is below 0.00005, half a unit in the fourth decimal the Board publishes: the formulas are the
paper's, and the par yields' semi-annual coupons are the Board's convention. (On two of these days the Board's file
gives the yields unrounded, and pymetrix matches them exactly.)

**(2) The parameters back from the yields.** Fitted to the published zero-coupon yields with the published decays,
pymetrix's factors against the published BETAs:"""),
    ("code", """\
rows = {}
for _, row in table.iterrows():
    yc, n, day = curve_on(row)
    k = len(yc.factors.columns)
    rows[row["Date"]] = {"largest |factor - BETA|": np.abs(yc.factors.iloc[0].to_numpy() - row[BETAS[:k]].to_numpy(float)).max(),
                         "TAU2 / TAU1": row["TAU2"] / row["TAU1"] if row["TAU2"] > 0 else np.nan,
                         "largest |fitted - SVENY|": np.abs(yc.residuals.iloc[0]).max()}
pd.set_option("display.float_format", lambda v: f"{v:.4f}")
pd.DataFrame(rows).T"""),
    ("md", """\
The factors come back to within 0.001 on every day but two, 1985-12-31 and 2026-11-30, where the two decays are
almost equal (TAU2 / TAU1 near one): there the two curvature terms are nearly the same function of maturity, the
published BETA2 and BETA3 are large and of opposite signs (about -600 and +600 in 1985), and yields rounded to four
decimals cannot pin them down separately. The fitted yields still match the published ones to rounding."""),
])


# -- The Federal Reserve Board's policy rules (2018) ----------------------------------------------------------------

notebook("fed_policy_rules_2018", "Taylor-type rules: the Federal Reserve Board's 2018 prescriptions", [
    ("md", """\
# Taylor-type rules: the Federal Reserve Board's 2018 prescriptions

Board of Governors of the Federal Reserve System (2018), "Policy Rules and How Policymakers Use Them", *Monetary
Policy: Principles and Practice* (last updated 24 January 2018), Figure 1. The rules are Taylor's (1993), the
"balanced approach" (Taylor 1999's coefficient on the output gap) and a first-difference rule after Orphanides (2003).

The Board's page gives the prescriptions of five rules each quarter from 2000Q1 to 2017Q3, to two decimals, and says
how they were computed: inflation is the four-quarter log change of the quarterly average of the core PCE price
index, the output gap the log difference between real GDP and CBO's potential GDP, and the neutral real rate in the
longer run, r*, comes from Blue Chip Economic Indicators' long-term forecasts. In the page's notation:

- Taylor (1993): R = r* + pi + 0.5 (pi - 2) + 0.5 gap
- balanced approach: R = r* + pi + 0.5 (pi - 2) + gap
- first difference: R = R(t-1) + 0.1 (pi - 2) + 0.1 (y - y(t-4)), y 100 times log real GDP and R(t-1) the actual
  federal funds rate a quarter earlier.

**Data.** The inputs as they stood when the page was last updated: ALFRED's vintage of 24 January 2018 of core PCE
prices, real GDP and CBO's potential GDP (public domain: BEA, CBO), `data/fed_rules_2018_inputs.csv`, made by
`data/make_fed_rules_2018_inputs.py`. The published prescriptions and the federal funds rate are the page's own
(`data/fed_policy_rules_2018.csv`). Blue Chip's forecasts are proprietary and not used: r* is backed out of the
published Taylor prescriptions instead, which leaves two checks that do not depend on it.

**In pymetrix.** `policy_rules`: the balanced approach with the r* backed out of the Taylor rule (so the check is of
the gap and the coefficient on it), and the first-difference rule as a custom rule, which needs no r* and no potential
output at all."""),
    ("code", SETUP + """

inputs = pd.read_csv(DATA / "fed_rules_2018_inputs.csv", comment="#", index_col="quarter")
inputs.index = pd.PeriodIndex(inputs.index, freq="Q")
pub = pd.read_csv(DATA / "fed_policy_rules_2018.csv", comment="#", index_col="period")
pub.index = pd.PeriodIndex(pub.index, freq="Q")
frame = pd.DataFrame({"infl": 100 * np.log(inputs["pcepilfe"] / inputs["pcepilfe"].shift(4)),
                      "gap": 100 * np.log(inputs["gdpc1"] / inputs["gdppot"]),
                      "y": 100 * np.log(inputs["gdpc1"]),
                      "ffr": pub["ffr"]}).loc["1999Q1":]
# r*, backed out of the published Taylor (1993) prescriptions
frame["rstar"] = pub["taylor"] - (frame["infl"] + 0.5 * (frame["infl"] - 2) + 0.5 * frame["gap"])
data = pmx.Dataset.from_frame(frame)"""),
    ("code", """\
rules = pmx.policy_rules(data, rate="ffr", inflation="infl", gap="gap", neutral_rate="rstar",
                         rules=["taylor", "balanced_approach"])
first = pmx.policy_rules(data, rate="ffr", inflation="infl", gap="y", rules=[],
                         custom={"First difference": {"inflation": 0.1, "gap": 0.1, "difference": True}})
table = pd.DataFrame({"balanced approach, published": pub["balanced_approach"],
                      "balanced approach, pymetrix": rules.prescriptions["Balanced approach"],
                      "first difference, published": pub["first_difference"],
                      "first difference, pymetrix": first.prescriptions["First difference"]}).loc["2000Q1":]
table["difference (BA)"] = table.iloc[:, 1] - table.iloc[:, 0]
table["difference (FD)"] = table.iloc[:, 3] - table.iloc[:, 2]
pd.set_option("display.float_format", lambda v: f"{v:.3f}")
table.round(3)"""),
    ("code", """\
table[["difference (BA)", "difference (FD)"]].abs().describe().loc[["count", "mean", "max"]]"""),
    ("md", """\
The first-difference prescriptions agree in every quarter to within 0.008, inside the 0.01 that rounding the
published rule and funds rate to two decimals allows. The balanced-approach prescriptions agree to within 0.009 in
every quarter but the last, 2017Q3, where pymetrix is 0.022 higher: the published gap for that quarter (twice the
published balanced-approach less Taylor prescriptions, 0.18) is 0.04 below the gap in ALFRED's vintage of 24 January
2018 (0.22). The Board's figure was presumably made with data a little older than the page's last update for that
quarter; this is recorded as a documented difference, not a fudge.

The r* backed out of the published Taylor prescriptions is a smooth series, falling from about 3 percent in 2000 to
0.8 in 2017, as the Blue Chip long-run forecasts did:"""),
    ("code", """\
frame["rstar"].loc["2000Q1":].iloc[::4].round(2)"""),
])


def build(name: str) -> nbformat.NotebookNode:
    spec = NOTEBOOKS[name]
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.cells = [nbformat.v4.new_markdown_cell(src) if kind == "md" else nbformat.v4.new_code_cell(src)
                for kind, src in spec["cells"]]
    return nb


def main(argv: list[str]) -> None:
    run = "--no-run" not in argv
    network = "--network" in argv
    names = [a for a in argv if not a.startswith("--")] or list(NOTEBOOKS)
    for name in names:
        nb = build(name)
        if run and (network or not NOTEBOOKS[name]["network"]):
            from nbclient import NotebookClient

            NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
        path = HERE / f"{name}.ipynb"
        nbformat.write(nb, path)
        print("wrote", path.relative_to(HERE.parents[1]))


if __name__ == "__main__":
    main(sys.argv[1:])
