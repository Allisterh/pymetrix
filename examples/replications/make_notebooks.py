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
Both variances are within a unit and two tenths of the published values (15099 and 1469.1). The likelihood is flat
there: it differs by less than 1e-9 between the published values and where the optimiser stops, which moves by about
0.1 from one machine to another. The signal-to-noise ratio, var_eta / var_epsilon, is 0.097, as in the book."""),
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


# -- Card (1995) ----------------------------------------------------------------------------------------------------

notebook("card_1995", "Card (1995): college proximity as an instrument for schooling", [
    ("md", """\
# Card (1995): college proximity as an instrument for schooling

Card, D. (1995), "Using geographic variation in college proximity to estimate the return to schooling", in
Christofides, Grant and Swidinsky (eds), *Aspects of Labour Market Behaviour: Essays in Honour of John Vanderkamp*,
University of Toronto Press, 201-222.

Men who grew up near a four-year college got more schooling. If living near one affects wages only through
schooling, it is an instrument for education in a wage equation. Card's estimates of the return to schooling by
instrumental variables are higher than by least squares. Wooldridge's textbook (*Introductory Econometrics*,
Example 15.4) re-estimates it on Card's data with a fixed set of controls and prints the result; that is the
specification compared here.

**Data.** Card's 3,010 men from the National Longitudinal Survey of Young Men, 1976, as Wooldridge distributes them,
shipped with pymetrix (`Dataset.example("card")`, from linearmodels' copy, NCSA licence).

**In pymetrix.** `Equation(...).fit(method=OLS())` and `method=IV(endog=["educ"], instruments=["nearc4"])`."""),
    ("code", SETUP + """

data = pmx.Dataset.example("card")
controls = ("exper + expersq + black + smsa + south + smsa66 + reg662 + reg663 + reg664 + reg665 + reg666 + reg667"
            " + reg668 + reg669")
ols = pmx.Equation(f"lwage ~ educ + {controls}").fit(data, method=pmx.OLS())
iv = pmx.Equation(f"lwage ~ educ + {controls}").fit(data, method=pmx.IV(endog=["educ"], instruments=["nearc4"]))
print(iv.summary())"""),
    ("code", """\
def estimates(fit):
    return dict(zip(fit.params.names, fit.params.values)), dict(zip(fit.params.names, np.sqrt(np.diag(fit.params.cov))))


(b_ols, se_ols), (b_iv, se_iv) = estimates(ols), estimates(iv)
ours = {"ols_educ": b_ols["educ"], "ols_educ_se": se_ols["educ"], "iv_educ": b_iv["educ"], "iv_educ_se": se_iv["educ"]}
pub = published("card1995")
compare(pub["values"], ours, pub["printed_decimals"])"""),
    ("md", """\
Every number rounds to Wooldridge's: a return of 7.5 percent a year by least squares and 13.2 percent by
instrumental variables, with a standard error of 5.5 points. To more digits, against R's output for the same
regressions (the ivreg2r package's vignette, whose standard errors leave out the small-sample correction n / (n - k)
that pymetrix, like Stata's and R's defaults, applies):"""),
    ("code", """\
n, k = iv.stats["nobs"], len(b_iv)
scale = np.sqrt((n - k) / n)  # R's ivreg2r: standard errors without the n / (n - k) factor
more = {"ols_educ": b_ols["educ"], "ols_educ_se": se_ols["educ"] * scale, "iv_educ": b_iv["educ"],
        "iv_educ_se": se_iv["educ"] * scale, "iv_exper": b_iv["exper"], "iv_black": b_iv["black"], "iv_const": b_iv["const"]}
pd.set_option("display.float_format", lambda v: f"{v:.8f}")
compare(pub["r_ivreg2r"], more)"""),
    ("md", """\
All agree to the seven decimals printed. The first-stage F of nearc4 is 13.3 (in the summary above): above the
rule-of-thumb 10, but not by much, which is why pymetrix's notes add the weak-instrument-robust Anderson-Rubin and
conditional likelihood ratio sets."""),
])


# -- Zellner (1962) -------------------------------------------------------------------------------------------------

ZELLNER_SETUP = """
grunfeld = pmx.Dataset.example("grunfeld").frame
wide = {}
for firm, tag in [("General Electric", "ge"), ("Westinghouse", "wh")]:
    for column in ["invest", "value", "capital"]:
        wide[f"{column}_{tag}"] = grunfeld.loc[firm, column].to_numpy()
data = pmx.Dataset.from_frame(pd.DataFrame(wide, index=pd.period_range("1935", periods=20, freq="Y")))
equations = {tag: pmx.Equation(f"invest_{tag} ~ value_{tag} + capital_{tag}") for tag in ("ge", "wh")}


def named(prefix, tag, params):
    se = np.sqrt(np.diag(params.cov))
    out = {}
    for name, value, error in zip(params.names, params.values, se):
        short = name.split(".")[-1].removesuffix(f"_{tag}")
        out[f"{prefix}_{tag}_{short}"], out[f"{prefix}_{tag}_{short}_se"] = value, error
    return out


ours = {}
for tag, equation in equations.items():  # least squares equation by equation (s^2 with n - k, as Theil)
    ours |= named("ols", tag, equation.fit(data, method=pmx.OLS()).params)
sur = pmx.System(equations).fit(data, method=pmx.SUR())  # Zellner's two-step GLS, the covariance divided by T
for tag in ("ge", "wh"):
    keep = [i for i, n in enumerate(sur.params.names) if n.startswith(f"{tag}.")]
    params = type(sur.params)(tuple(sur.params.names[i] for i in keep), sur.params.values[keep], sur.params.cov[np.ix_(keep, keep)])
    ours |= named("sur", tag, params)"""

notebook("zellner_1962", "Zellner (1962): seemingly unrelated regressions on Grunfeld's investment data", [
    ("md", """\
# Zellner (1962): seemingly unrelated regressions on Grunfeld's investment data

Zellner, A. (1962), "An efficient method of estimating seemingly unrelated regressions and tests for aggregation
bias", *Journal of the American Statistical Association* 57, 348-368. Theil, H. (1971), *Principles of
Econometrics*, Wiley, pp. 295 and 300.

Zellner's example: the investment of General Electric and of Westinghouse, 1935-1954, each on the firm's market
value and capital stock. The two equations have different regressors but their errors are correlated (0.73), so
generalised least squares on the pair (SUR) is more precise than least squares one equation at a time. Theil's
textbook prints the example's estimates, by least squares and by Zellner's two-step SUR, to four decimals.

**Data.** Grunfeld's investment data, shipped with pymetrix (`Dataset.example("grunfeld")`, Kleiber and Zeileis's
recreation of the original 11 firms, public domain via statsmodels). For these two firms they are the numbers Zellner
and Theil used.

**Published numbers.** Theil's, as the systemfit package's recorded test output repeats them
(`data/published/zellner1962.json` says where).

**In pymetrix.** Each equation by `OLS()` (s^2 with n - k, as Theil), and the pair by `System(...).fit(method=SUR())`,
whose residual covariance is divided by T (`df_correction=False`, the default), as Zellner's and Theil's."""),
    ("code", SETUP + ZELLNER_SETUP),
    ("code", """\
pub = published("zellner1962")
compare(pub["values"], ours, pub["printed_decimals"])"""),
    ("md", """\
Every coefficient and standard error rounds to Theil's four decimals. SUR lowers the standard errors on both firms'
slopes, as Zellner's argument predicts. (pymetrix's `SystemOLS`, least squares on the system, divides the residual
covariance by T as SUR does, so its standard errors are sqrt((T - k) / T) times these: the single-equation fits are
the ones that match Theil's least-squares column.)"""),
])


# -- IMF Quarterly National Accounts Manual (2017): benchmarking ----------------------------------------------------

notebook("imf_qna_benchmarking", "The IMF QNA Manual's benchmarking examples: Denton and Cholette-Dagum", [
    ("md", """\
# The IMF QNA Manual's benchmarking examples: Denton and Cholette-Dagum

International Monetary Fund (2018), *Quarterly National Accounts Manual*, 2017 edition, chapter 6 (Benchmarking and
Reconciliation): Example 6.2, the proportional Denton method (p. 95), and Example 6.3, the proportional
Cholette-Dagum method with an autoregressive error (p. 101). The methods are Denton (1971) and Dagum and Cholette
(2006).

Both examples take one quarterly indicator for 2010-2013 and annual benchmarks for 2010-2012, and print the
benchmarked quarterly series: the back series, whose quarters add to the benchmarks, and 2013, extrapolated. The
Denton method keeps the ratio of the benchmarked series to the indicator as smooth as possible, and carries the last
ratio forward; Cholette-Dagum adjusts the indicator for its average bias first and lets the error die out at the rate
of an AR(1) with parameter 0.84, which the example uses.

**Data and published numbers.** The examples' printed inputs and results, transcribed (numbers only) from the
manual's chapter for pymetrix's test suite, `tests/fixtures/reference/imf_qna_2017.json`, which records the page
and table each comes from.

**In pymetrix.** `TemporalDisaggregation("y ~ x", method="denton")` and `method="cholette-dagum"`, whose defaults
(proportional, a multiplicative bias, rho 0.84 for quarters) are the manual's."""),
    ("code", SETUP + """
import json

from gallery import QNA_EXAMPLES

examples = json.loads(QNA_EXAMPLES.read_text(encoding="utf-8"))


def benchmark(example, method):
    quarters = pd.period_range(example["first_quarter"], periods=len(example["indicator"]), freq="Q", name="time")
    years = pd.period_range(example["first_year"], periods=len(example["annual"]), freq="Y", name="time")
    high = pmx.Dataset.from_frame(pd.DataFrame({"x": example["indicator"]}, index=quarters))
    low = pmx.Dataset.from_frame(pd.DataFrame({"y": example["annual"]}, index=years))
    fit = pmx.TemporalDisaggregation("y ~ x", method=method).fit(low, high)
    return pd.DataFrame({"indicator": example["indicator"], "published": example["benchmarked"],
                         "pymetrix": np.asarray(fit.series, float)}, index=quarters.astype(str))"""),
    ("md", "**Example 6.2, proportional Denton.** The benchmarked series, printed to one decimal:"),
    ("code", """\
denton = benchmark(examples["denton"], "denton")
denton["difference"] = denton["pymetrix"] - denton["published"]
denton"""),
    ("md", "**Example 6.3, proportional Cholette-Dagum with an AR(1) error (rho 0.84):**"),
    ("code", """\
cholette = benchmark(examples["cholette_dagum"], "cholette-dagum")
cholette["difference"] = cholette["pymetrix"] - cholette["published"]
cholette"""),
    ("code", """\
pd.DataFrame({"largest |difference|": [denton["difference"].abs().max(), cholette["difference"].abs().max()],
              "annual benchmarks met to": [
                  np.abs(denton["pymetrix"].to_numpy()[:12].reshape(3, 4).sum(axis=1) - examples["denton"]["annual"]).max(),
                  np.abs(cholette["pymetrix"].to_numpy()[:12].reshape(3, 4).sum(axis=1) - examples["cholette_dagum"]["annual"]).max()]},
             index=["Denton (Example 6.2)", "Cholette-Dagum (Example 6.3)"])"""),
    ("md", """\
Every quarter rounds to the printed value (within 0.05, half the last printed decimal), and the back series meet
the benchmarks exactly. The test suite checks the rest of the two tables too (the ratios, the bias-adjusted
indicator, the growth rates and the AR extrapolation terms) in `tests/test_qna_manual_examples.py`, with the
manual's reconciliation and chain-linking examples. One erratum the replication turned up: Example 6.3's column
heading gives the AR parameter as 0.8, while the box beneath it says the example uses 0.84; only 0.84 reproduces the
table."""),
])


# -- Johansen and Juselius (1990) -----------------------------------------------------------------------------------

notebook("johansen_juselius_1990", "Johansen and Juselius (1990): Danish money demand", [
    ("md", """\
# Johansen and Juselius (1990): Danish money demand

Johansen, S. and Juselius, K. (1990), "Maximum likelihood estimation and inference on cointegration, with
applications to the demand for money", *Oxford Bulletin of Economics and Statistics* 52(2), 169-210.

Real money (M2), real income, the bond rate and the deposit rate in Denmark, 1974Q1-1987Q3, as a VAR with two lags,
centred seasonal dummies and a constant restricted to the cointegration space. The paper finds one cointegrating
relation, a money-demand function: real money moves one for one with real income, falls with the bond rate and rises
with the deposit rate.

**Data.** The paper's data as statsmodels ships them (public domain), `data/danish_money.csv`, made by
`data/make_danish_money.py`.

**Published numbers.** From the article (`data/published/johansen_juselius1990.json`): Table 2's eigenvalues of the
reduced-rank problem and first cointegrating vector, normalised on money, with the restricted constant; the
adjustment weights printed with that relation on p. 183; Table 3's trace and maximal-eigenvalue statistics.

**In pymetrix.** `VECM(..., lags=1, deterministic="ci", seasons=4)`: one lagged difference (two lags in levels), the
constant in the relation, centred seasonal dummies. The eigenvalues follow from the maximised likelihoods at
successive ranks: 2 (logL(r) - logL(r - 1)) = -T ln(1 - lambda_r)."""),
    ("code", SETUP + """

frame = pd.read_csv(DATA / "danish_money.csv", comment="#", index_col="quarter")
frame.index = pd.PeriodIndex(frame.index, freq="Q")
data = pmx.Dataset.from_frame(frame)
variables = ["lrm", "lry", "ibo", "ide"]
fits = {r: pmx.VECM(variables, lags=1, rank=r, deterministic="ci", seasons=4).fit(data) for r in range(5)}
print(fits[1].summary())"""),
    ("code", """\
T = fits[1].stats["nobs"]
loglike = {r: f.stats["loglike"] for r, f in fits.items()}
eigenvalues = [1 - np.exp(-2 * (loglike[r] - loglike[r - 1]) / T) for r in range(1, 5)]
beta = fits[1].beta["ce1"]
ours = {f"eigenvalue{i + 1}": v for i, v in enumerate(eigenvalues)}
ours |= {"beta_lry": beta["lry"], "beta_ibo": beta["ibo"], "beta_ide": beta["ide"],
         "beta_const": float(np.asarray(fits[1].backend_result.det_coef_coint).ravel()[0])}
ours |= {f"alpha_{name}": value for name, value in fits[1].alpha["ce1"].items()}
pub = published("johansen_juselius1990")
compare(pub["values"], ours, pub["printed_decimals"])"""),
    ("md", """\
Every number agrees to the decimals printed: the eigenvalues to four, the relation to two (the paper's
m2 = 1.03 y - 5.21 ibo + 4.22 ide + 6.06) and the adjustment weights to three (money adjusts by about a fifth of the
excess demand each quarter). The trace statistics follow from the same likelihoods, -T times the sum of
ln(1 - lambda) over the smaller eigenvalues:"""),
    ("code", """\
trace = pd.Series({f"r <= {r}": 2 * (loglike[4] - loglike[r]) for r in range(4)}, name="trace")
trace"""),
    ("md", """\
**The rank test in the paper's model.** `johansen(..., seasons=4, restricted_constant=True)` includes the centred
seasonal dummies and puts the constant inside the relations, with Osterwald-Lenum's (1992) critical values for that
case (Table 1*). Its statistics against Table 3's:"""),
    ("code", """\
test = pmx.johansen(data, variables, lags=1, seasons=4, restricted_constant=True)
print(test)
stats = test.table.to_frame()
names = [f"{kind} r0 = {r}" for kind in ("trace", "max-eig") for r in range(4)]
compare(dict(zip(names, pub["trace"] + pub["max_eigenvalue"])),
        dict(zip(names, list(stats["trace"]) + list(stats["max-eig"]))), 2)"""),
    ("md", """\
All four trace statistics agree to the two printed decimals, and two of the maximal-eigenvalue statistics. For the
other two, Table 3 prints 30.08 and 10.37; the values implied by the eigenvalues printed in Table 2,
-53 ln(1 - 0.4332) = 30.09 and -53 ln(1 - 0.1776) = 10.36, are pymetrix's. A documented difference of a unit in the
last decimal."""),
    ("md", """\
At 5% the trace test does not reject r = 0 (49.14 against 53.12) while the maximum-eigenvalue test chooses one
relation (30.09 against 28.14), the paper's conclusion (it uses its own simulated critical values). `VECM(..., rank="maxeig", rank_test_terms=True)` chooses the
rank with the same test. Without `seasons` and `restricted_constant` (the
defaults) the test is statsmodels', with an unrestricted constant and no dummies, and its statistics differ:"""),
    ("code", """\
print(pmx.johansen(data, variables, lags=1, det_order=0))"""),
])


# -- Smets and Wouters (2007) ---------------------------------------------------------------------------------------

notebook("smets_wouters_2007", "Smets and Wouters (2007): a medium-scale DSGE model of the US", [
    ("md", """\
# Smets and Wouters (2007): a medium-scale DSGE model of the US

Smets, F. and Wouters, R. (2007), "Shocks and frictions in US business cycles: a Bayesian DSGE approach", *American
Economic Review* 97(3), 586-606.

The model has sticky prices and wages with indexation, habits, investment adjustment costs, variable capacity
utilisation and seven shocks, estimated by Bayesian methods on seven US quarterly series, 1966Q1-2004Q4.

**Reference.** Dynare 6.0's output for the same model, data and priors, recorded (numbers only) in
`tests/fixtures/dynare-sw2007.json`: Dynare's log posterior at the mode in the replication files and at Dynare's
own mode, and its decision rules. Dynare is the program the paper's replication files are written for, so this
checks pymetrix's reading of the model file, its solution and its likelihood against the reference implementation;
the paper's tables print posterior modes and means to two decimals, which this notebook does not compare.

**Data.** The model, data and mode files are Johannes Pfeifer's Dynare replication (github.com/JohannesPfeifer/
DSGE_mod, GPL), which may not be kept in this repository. This notebook downloads them, at the commit Dynare's
numbers were recorded with, into `~/.cache/pymetrix/replications/sw2007/`; its test reads them from there and is
skipped when they are absent.

**In pymetrix.** `read_mod` reads the Dynare file (model, priors, observables, estimation options and data);
`log_posterior` evaluates the posterior kernel, the likelihood with Dynare's presample and initialisation."""),
    ("code", SETUP + """
import json
import urllib.request

from gallery import CACHE

reference = json.loads((DATA.parents[2] / "tests" / "fixtures" / "dynare-sw2007.json").read_text(encoding="utf-8"))
folder = CACHE / "sw2007"
folder.mkdir(parents=True, exist_ok=True)
base = f"https://raw.githubusercontent.com/JohannesPfeifer/DSGE_mod/{reference['source']['commit']}/Smets_Wouters_2007"
for name in ("Smets_Wouters_2007.mod", "usmodel_data.mat", "usmodel_mode.mat"):
    if not (folder / name).exists():
        with urllib.request.urlopen(f"{base}/{name}", timeout=60) as response:
            (folder / name).write_bytes(response.read())
sw = pmx.read_mod(folder / "Smets_Wouters_2007.mod")"""),
    ("code", """\
at, mode = reference["at_published_mode"], reference["mode"]
ours = {"log posterior at the replication files' mode": sw.log_posterior(at["posterior_mode"]),
        "log posterior at Dynare's mode": sw.log_posterior(mode["posterior_mode"])}
dynare = {"log posterior at the replication files' mode": at["log_posterior_at_mode"],
          "log posterior at Dynare's mode": mode["log_posterior_at_mode"]}
pd.set_option("display.float_format", lambda v: f"{v:.6f}")
compare(dynare, ours, label="Dynare 6.0")"""),
    ("md", """\
Dynare prints the first value to three decimals; pymetrix agrees to that, and to 1e-9 at Dynare's own mode (recorded
to full precision). The plugin's tests (`packages/pymetrix-macro/tests/test_dynare_sw2007.py`) also check the
decision rules and steady state to 1e-10, the posterior at sixteen points, and, in the slow suite, pymetrix's own
posterior mode, standard errors, Laplace density and Metropolis-Hastings posterior against Dynare's."""),
], network=True)


# -- Haldane and McMahon (2018) ---------------------------------------------------------------------------------------

notebook("haldane_mcmahon_2018", "Sketch: Haldane and McMahon (2018), central bank communication and the public", [
    ("md", """\
# Sketch: Haldane and McMahon (2018), central bank communication and the public

Haldane, A. and McMahon, M. (2018), "Central bank communications and the general public", *AEA Papers and
Proceedings* 108, 578-583. The numbers are from the authors' final manuscript (on McMahon's website), not checked
against the printed pages.

The paper argues that central banks' communication has largely missed the general public. Two of its pieces of
evidence can be redone from public material: how hard the Bank of England's November 2017 documents are to read
(Flesch-Kincaid grades), and regressions on the Bank's Inflation Attitudes Survey linking what people know about the
monetary policy institutions, how satisfied they are with the Bank, and how far their inflation expectations are from
the 2% target (Table 1, columns 1 to 4). Its experiment (Table 2) used a private survey and cannot be redone.

**A sketch, not a replication.** The paper names neither its readability tool nor the exact text it scored, and does
not give the rules behind its knowledge index, its samples or its expectation scale, so it cannot be replicated from
what it publishes. This notebook redoes the analysis under its own stated choices (in `haldane_mcmahon.py`) and
shows how close that comes; the differences are recorded, not matches.

**Data.** The Bank of England's pages and its survey file (the individual responses, current release), **fetched by
the notebook** into `~/.cache/pymetrix/replications/haldane_mcmahon/` and not kept here: the Bank's terms are not an
open licence. The test (`tests/test_replication_haldane_mcmahon.py`) reads them from there and is skipped without them.

**In pymetrix.** `pymetrix_text.complexity` for the grades; `Equation(...).fit(data, method=OLS(cov="white"))` for
the regressions."""),
    ("code", SETUP + """
import haldane_mcmahon as hm

folder = hm.fetch()
pub = published("haldane_mcmahon2018")
texts = hm.texts(folder)
{name: f"{len(paras)} paragraphs, {sum(len(p.split()) for p in paras)} words" for name, paras in texts.items()}"""),
    ("md", """\
**Readability.** In November 2017 the Bank added a plain-language layer to its Inflation Report (the "Visual
summary"); the paper scores it at grade 7.8 against 13.4 for the Monetary Policy Summary. The text scored here is each
page's visible paragraphs, without headings, chart captions, the quotation or the site's navigation (the summary page
also holds a hidden paragraph from another quarter, left out). Both readability formulas depend on how sentences and
syllables are counted, so the grades are given by pymetrix-text's own counters and by textstat's sentence rules with
pyphen's syllables:"""),
    ("code", """\
grades = hm.readability(folder)
grades"""),
    ("code", """\
fk = grades.xs("flesch_kincaid", axis=1, level=1)
published_fk = {"layered content": pub["values"]["fk_layered"], "Monetary Policy Summary": pub["values"]["fk_mps"]}
pd.concat({counters: compare(published_fk, fk[counters].to_dict())[["published", "pymetrix", "difference"]]
           for counters in fk.columns}, axis=1)"""),
    ("md", """\
Each document comes within a quarter of a grade of its published score, but under different counters: the layered
content under the plugin's own, the Monetary Policy Summary under textstat's and pyphen's. The paper's conclusion holds
either way: the new layer reads five to seven grades easier, around the level of a political speech rather than of a
university text. The Bank's pages have been edited since 2017 (the summary page was last updated in 2023), another
reason not to expect the published decimals.

**Table 1.** The survey asks, in February each year, three questions about who sets interest rates and what the
Monetary Policy Committee is. `hm.survey` builds a knowledge score from 0 to 6 from them (2 points for a full answer,
1 for a partly right one), turns satisfaction round so that 5 is most satisfied, and measures expectations by the
distance of the Bank's bucket midpoints (its wider scale) from 2%, with demographic categories and year effects:"""),
    ("code", """\
frame = hm.survey(folder)
results = hm.table1(frame)
ours = {f"c{column[1]}_{name}": value for column, row in results.items() for name, value in row.items() if name != "constant"}
table1 = {k: v for k, v in pub["values"].items() if k.startswith("c")}
compare(table1, ours, pub["printed_decimals"])"""),
    ("md", """\
Every coefficient has the paper's sign: people who know more about the institutions, and those more satisfied with
the Bank, expect inflation closer to the target, and knowledge goes with satisfaction. The knowledge coefficients for
two- and five-year expectations come within 0.003 of the published ones; the others, the samples (larger here) and the
fit differ, as they would if the paper's index, sample rules or data release differ from these. Column (5),
credibility in 2017, needs a question that the published survey file does not have."""),
], network=True)


notebook("hansen_mcmahon_prat_2018", "Hansen, McMahon and Prat (2018): transparency and deliberation within the FOMC", [
    ("md", """\
# Hansen, McMahon and Prat (2018): transparency and deliberation within the FOMC

Hansen, S., McMahon, M. and Prat, A. (2018), "Transparency and deliberation within the FOMC: a computational
linguistics approach", *Quarterly Journal of Economics* 133(2), 801-870. The numbers are from the authors' final
manuscript (on McMahon's website), not checked against the printed pages.

In October 1993 the members of the Federal Open Market Committee learned that their meetings had been transcribed
all along, and that the transcripts would be published. The paper uses this as a natural experiment: did members speak
differently once they knew the record would come out? Its difference regressions (Tables V(a) and VI(a)) relate four
counts for each member in each meeting's two policy rounds (FOMC1, the economic situation; FOMC2, the policy
decision) to a dummy for the transparent period, with member fixed effects, macro controls and Driscoll and Kraay's
standard errors over 8 meetings.

**A partial replication.** The paper's counts were never released, so they are rebuilt here from the transcripts by rules
the paper describes in outline (where each round starts and ends, what counts as a statement, a word or a number),
set out in `hansen_mcmahon_prat.py`. The number of members holding PhDs, one of the paper's controls, is counted
from the biographies on Federal Reserve History (which has none for one president, Roger Guffey, counted without a
doctorate).

**Data.** The 71 meeting transcripts of 1989-1997 (about 280 MB of PDF) from federalreserve.gov, and FRED's monthly
EPU index (Baker, Bloom and Davis) and NBER recession indicator, **fetched by the notebook** into
`~/.cache/pymetrix/replications/hansen_mcmahon_prat/`; reading the PDFs needs poppler's `pdftotext`. The counts (no
text) are kept in `data/hansen_mcmahon_prat_counts.csv`, on which the test
(`tests/test_replication_hansen_mcmahon_prat.py`) runs the regressions offline.

**In pymetrix.** `FixedEffects(cov="hac", hac_lags=8)`: entity fixed effects with Driscoll-Kraay standard errors."""),
    ("code", SETUP + """
import hansen_mcmahon_prat as hmp

folder = hmp.fetch()
pub = published("hansen_mcmahon_prat2018")
words = hmp.word_shares(folder)
words.to_frame("words").assign(share=words / words.sum())"""),
    ("md", """\
**The rounds.** Each transcript is split into speaker turns, and each turn labelled by the round it falls in: FOMC1
from the staff's economic presentation to the presentation of the policy alternatives (the Bluebook), FOMC2 from that
presentation to the reading of the directive. Over all speakers and the 71 meetings, FOMC1 holds 2.35 times FOMC2's
words, the ratio of the paper's totals for 1987-2006 (2,748,030 and 1,169,599):"""),
    ("code", """\
round(words["FOMC1"] / words["FOMC2"], 3), pub["values"]["FOMC1_to_FOMC2_words"]"""),
    ("md", """\
**The counts.** For the 19 members who served at the meetings either side of October 1993, at each meeting from
November 1989 to November 1997 that they attended as members: the words they spoke in each round, their statements
(turns), the question marks and the numbers (tokens of digits only). They attended 919 member-meetings, against the
paper's 920; a member who did not speak in a round has no observation for it, as in the paper:"""),
    ("code", """\
counts = hmp.counts(folder)
bundled = pd.read_csv(DATA / "hansen_mcmahon_prat_counts.csv", comment="#", dtype={"meeting": str})
print("same as the bundled counts:", counts.drop(columns="EPU").equals(bundled.drop(columns="EPU")))
counts.groupby("section")[list(hmp.MEASURES)].mean()"""),
    ("md", """\
**The difference regressions.** For each round and count: member fixed effects, D(Trans) (1 from November 1993), an
NBER recession dummy, the EPU index for the meeting's month, a dummy for two-day meetings and the number of governors
and presidents present who hold a doctorate, with Driscoll and Kraay's standard errors over 8 meetings:"""),
    ("code", """\
table = hmp.table(counts)
ours = {f"{r.section}_{r.measure}": r.coef for r in table.itertuples()}
keys = [k for k in pub["printed_decimals"]]
result = compare({k: pub["values"][k] for k in keys}, ours, pub["printed_decimals"])
result["published p"] = [pub["p_values"][k] for k in keys]
result["pymetrix p"] = table.p.to_numpy()
result["observations"] = table.nobs.to_numpy()
result"""),
    ("md", """\
Six of the eight coefficients have the paper's sign: once transparent, members spoke more words and cited more
numbers in both rounds (significant at 1% here, as numbers are in the paper), and made fewer statements and asked
fewer questions in the policy round. The size of the effects differs: the rise in words is about twice the paper's,
and the falls in statements and questions in FOMC2 are about a half and two-thirds of the paper's, and not
significant. In FOMC1 the paper's small, insignificant falls in statements and questions come out as small,
insignificant rises. The rules for the rounds' boundaries and for statements, and the EPU index's revisions since the
paper, are the likely sources; the observations (913 and 904 against 903 and 895) show the samples are close but not
the same.

The PhD control behaves as in the paper: all eight of its coefficients have the published sign, and in FOMC1 more
PhDs at the table go with fewer statements and questions per member (significant at 5% here, at 1% in the paper). The
coefficients on questions and numbers in FOMC1 come within 0.03 of the published ones:"""),
    ("code", """\
compare(pub["phd_values"], {f"{r.section}_{r.measure}": r.phd_coef for r in table.itertuples()})"""),
], network=True)


# -- Bai and Perron (2003) ------------------------------------------------------------------------------------------

notebook("bai_perron_2003", "Bai and Perron (2003): multiple breaks in the US real interest rate", [
    ("md", """\
# Bai and Perron (2003): multiple breaks in the US real interest rate

Bai, J. and Perron, P. (2003), "Computation and analysis of multiple structural change models", *Journal of Applied
Econometrics* 18(1), 1-22.

The paper's first example (Section 6.1) asks whether the mean of the US ex-post real interest rate shifted between
1961 and 1986, and when. It finds the dates that minimise the sum of squared residuals for each number of breaks,
by dynamic programming over all partitions with segments of at least 15 quarters, and chooses the number of breaks
by an information criterion.

**Reference.** The output of Bai and Perron's own GAUSS program for this model, which Zeileis and Kleiber (2005,
*Journal of Applied Econometrics* 20(5), 685-690) ran and filed with their replication study. The paper's printed
Table 1 could not be reached from where this was written, so the comparison is with the authors' program, to its
eight printed decimals. R's strucchange gives the same numbers.

**Data.** Bai and Perron's `real.dat` (from Garcia and Perron, 1996) from the Journal of Applied Econometrics data
archive (journaldata.zbw.eu), licensed CC BY 4.0: `data/bai_perron_real.csv`, made by
`data/make_bai_perron_real.py`, with the quarters added.

**In pymetrix.** `bai_perron(fit, max_breaks=5, trim=0.15)` on `Equation("rate ~ 1")`; 15% of 103 quarters gives
segments of at least 15, the paper's h."""),
    ("code", SETUP),
    ("code", """\
frame = pd.read_csv(DATA / "bai_perron_real.csv", comment="#")
data = pmx.Dataset.from_frame(frame.set_index(pd.PeriodIndex(frame.pop("quarter"), freq="Q")))
breaks = pmx.bai_perron(pmx.Equation("rate ~ 1").fit(data, method=pmx.OLS()), max_breaks=5, trim=0.15)
print(breaks.summary())"""),
    ("md", """\
**Sums of squared residuals.** For 1 to 5 breaks, against the program's eight decimals (with none, the total sum of
squares):"""),
    ("code", """\
pd.set_option("display.float_format", lambda v: f"{v:.8f}")
pub = published("bai_perron2003")
ssr = breaks.by_count["SSR"].astype(float)
compare({f"{m} breaks": v for m, v in enumerate(pub["ssr"])}, {f"{m} breaks": v for m, v in enumerate(ssr)},
        label="Bai and Perron's program")"""),
    ("md", """\
**Break dates.** pymetrix names a break by the first quarter of the new regime; the program (and strucchange) by
the observation that ends the old one. Converted, every date matches for every number of breaks:"""),
    ("code", """\
def ends(dates):
    return [breaks.index.get_loc(pd.Period(d, freq="Q")) for d in dates.split(", ")] if dates else []

pd.DataFrame({"pymetrix (first quarter of the new regime)": breaks.by_count["dates"].iloc[1:],
              "as observation numbers": [ends(d) for d in breaks.by_count["dates"].iloc[1:]],
              "Bai and Perron's program": [pub["breaks"][str(m)] for m in range(1, 6)]})"""),
    ("md", """\
**The number of breaks.** The program's BIC is ln(SSR/T) plus 2 ln(T)/T for each break (a date and a mean); from
pymetrix's sums of squares it is the program's to every printed decimal, and both choose two breaks, 1972Q3 and
1980Q3 in the paper's convention. (pymetrix's own BIC counts the same parameters on the likelihood's scale, as
strucchange does, and makes the same choice.)"""),
    ("code", """\
T, m = len(breaks.index), np.arange(6)
bic = np.log(ssr.to_numpy() / T) + 2 * m * np.log(T) / T
print("chosen:", breaks.chosen, "(the program: %d)" % pub["chosen_by_bic"])
compare({f"{k} breaks": v for k, v in enumerate(pub["bic"])}, {f"{k} breaks": v for k, v in enumerate(bic)},
        label="Bai and Perron's program")"""),
    ("md", """\
**The regimes.** The mean in each regime with the two breaks chosen, to the program's six decimals: about 1.4% a
year until 1972, -1.8% through the 1970s, 5.6% from 1980:"""),
    ("code", """\
pd.set_option("display.float_format", lambda v: f"{v:.6f}")
means = breaks.segments().to_frame()["coef"]
compare(dict(zip(means.index, pub["regime_means"]["2"])), dict(zip(means.index, means)), 6,
        label="Bai and Perron's program")"""),
    ("md", """\
The standard errors differ by design: pymetrix's are each regime's own (its residual variance and length); the
program prints the pooled OLS ones and heteroskedasticity- and autocorrelation-corrected ones with prewhitening,
which pymetrix's `bai_perron` does not compute. They are not compared."""),
], network=False)

# -- Arellano and Bond (1991) ---------------------------------------------------------------------------------------

notebook("arellano_bond_1991", "Arellano and Bond (1991): UK employment equations", [
    ("md", """\
# Arellano and Bond (1991): UK employment equations

Arellano, M. and Bond, S. (1991), "Some tests of specification for panel data: Monte Carlo evidence and an
application to employment equations", *Review of Economic Studies* 58(2), 277-297.

A labour-demand equation for 140 UK companies, 1976-1984: employment on its own two lags, the real wage, capital and
industry output with their lags, and time dummies. A company effect makes the lagged dependent variable endogenous in
levels and in the within transformation; Arellano and Bond difference it out and instrument the differenced equation
with all the levels of employment dated two periods back or more, one column per period and lag. Their Table 4,
columns (a1) and (a2), are the one-step and two-step estimates, the example every dynamic-panel program reproduces.

**Reference.** Table 4 (p. 290), read from the printed page: `data/published/arellano_bond1991.json`.

**Data.** The panel as Stata Press publishes it (`abdata.dta`, the file Roodman 2009 reproduces the table with). No
licence to redistribute it is stated, so it is not kept in this repository: **this notebook downloads it** (pinned
by its SHA-256 in `stata_press.py`) into `~/.cache/pymetrix/replications/stata-press/`. The test
(`tests/test_replication_arellano_bond.py`) reads it from there and is skipped without it.

**In pymetrix.** `ArellanoBond()`: difference GMM with employment instrumented by its own lags from the second on,
the other regressors instrumenting themselves (the paper treats them as strictly exogenous) and period dummies.
`two_step=False` for column (a1); `windmeijer=False` for column (a2)'s conventional two-step standard errors."""),
    ("code", SETUP + """
from pymetrix.estimation import ArellanoBond
import stata_press

stata_press.fetch("abdata")
panel = pmx.Dataset.from_frame(stata_press.abdata(), entity="id", time="year", freq="Y")
eq = pmx.Equation("n ~ n[-1] + n[-2] + w + w[-1] + k + k[-1] + k[-2] + ys + ys[-1] + ys[-2]")
one_step = eq.fit(panel, method=ArellanoBond(two_step=False))
print(one_step.summary())"""),
    ("md", """\
The sample is the paper's: 611 observations, 1979-1984, after two lags and the first difference. **Column (a1)**,
the one-step estimates with standard errors robust to heteroskedasticity:"""),
    ("code", """\
pub = published("arellano_bond1991")
coef, se = one_step.params.as_dict(), dict(zip(one_step.params.names, one_step.params.se))
pd.concat({"coefficient": compare(pub["one_step"]["values"], coef, 3),
           "standard error": compare(pub["one_step"]["standard_errors"], se, 3)}, axis=1)"""),
    ("code", """\
compare({"m2": pub["one_step"]["m2"]}, {"m2": one_step.stats["ar2"]}, 3)"""),
    ("md", """\
Every coefficient and standard error agrees with the printed three decimals but two: the coefficient on current
industry output and its standard error are 0.6085 and 0.1725 in pymetrix, which round up where the paper prints
0.608 and 0.172 (they are 7e-6 and 3e-5 past the half). m2, the test for second-order serial correlation in the
differenced residuals, is the paper's -0.516.

**Column (a2)**, the two-step estimates:"""),
    ("code", """\
two_step = eq.fit(panel, method=ArellanoBond(windmeijer=False))
se2 = dict(zip(two_step.params.names, two_step.params.se))
pd.concat({"coefficient": compare(pub["two_step"]["values"], two_step.params.as_dict(), 3),
           "standard error": compare(pub["two_step"]["standard_errors"], se2, 3)}, axis=1)"""),
    ("code", """\
df = int(two_step.stats["instruments"] - two_step.stats["k"])
print(f"Sargan (Hansen J): {two_step.stats['hansen_j']:.2f} on {df} degrees of freedom; the paper: "
      f"{pub['two_step']['sargan']} on {pub['two_step']['sargan_df']}")"""),
    ("md", """\
The coefficients, the conventional standard errors and the Sargan statistic agree as printed, on the same degrees of
freedom (41 instruments for 16 coefficients: once the lags trim the sample to 1979-1984 the differenced period dummies
sum to zero, so one of their columns is redundant and pymetrix counts the instruments' rank).

**Windmeijer's correction.** The paper itself (p. 291) suspects that its two-step standard errors are too small in a
sample of this size. Windmeijer (2005) later derived the correction, and pymetrix applies it by default: the same
estimates, with standard errors 1.4 to 2.9 times the conventional ones here. Use the default for inference;
`windmeijer=False` is for comparison with results like these.

**Documented difference.** The two-step m2: the paper prints -0.434; pymetrix gives -0.416 with the conventional
variance and -0.352 with the corrected one. Not compared:"""),
    ("code", """\
corrected = eq.fit(panel, method=ArellanoBond())
table = pd.DataFrame({"conventional": se2, "Windmeijer-corrected": dict(zip(corrected.params.names, corrected.params.se))})
table = table.loc[list(pub["two_step"]["standard_errors"])]
table["ratio"] = table["Windmeijer-corrected"] / table["conventional"]
print("two-step m2:", round(two_step.stats["ar2"], 3), "conventional,", round(corrected.stats["ar2"], 3),
      "corrected (paper:", pub["two_step"]["m2"], ")")
table"""),
], network=True)


# -- Blundell and Bond (1998) ---------------------------------------------------------------------------------------

notebook("blundell_bond_1998", "Blundell and Bond (1998): system GMM on the UK employment data", [
    ("md", """\
# Blundell and Bond (1998): system GMM on the UK employment data

Blundell, R. and Bond, S. (1998), "Initial conditions and moment restrictions in dynamic panel data models",
*Journal of Econometrics* 87(1), 115-143, Table 4. References: Doornik, J. A., Arellano, M. and Bond, S. (2012),
*Panel data estimation using DPD for Ox* (Table 1), and Roodman, D. (2009), "How to do xtabond2: An introduction to
difference and system GMM in Stata", *Stata Journal* 9(1), 86-136 (pp. 117-118).

When a series is persistent its lagged levels say little about its later differences, and difference GMM's
instruments are weak. Blundell and Bond add the equation in levels, instrumented by lagged differences, which is valid
if the entity effects are uncorrelated with the changes. They return to Arellano and Bond's employment data with a
smaller model (employment on its first lag, the wage and capital with their first lags, year dummies) and treat the
wage and capital as endogenous too.

**Reference.** The DPD for Ox manual, by Doornik with Arellano and Bond, reprints Blundell and Bond's Table 4 as DPD
computes it (Table 1, p. 13). It explains that only the full-sample difference GMM column (column 3) of the published
table can be reproduced exactly: the published system GMM column used an identity first-step weight and differenced
dummies as instruments in the transformed equations, and the sub-sample columns used more lagged information than
they should. Its column 4 is DPD's corrected system estimate. Both are compared here, as the manual prints them
(`data/published/blundell_bond1998.json`); the article itself could not be reached from here. Sebastian Kripfganz
pointed to the manual's table on Statalist.

**Data.** Arellano and Bond's panel as Stata Press publishes it, fetched as in the Arellano and Bond notebook (no
licence to redistribute it is stated, so it is not kept here; the test is skipped without it).

**In pymetrix.** `ArellanoBond(gmm="n, w, k", two_step=False)` for difference GMM with employment, the wage and
capital instrumented by their lags from the second on; `system=True` adds the levels equation, and
`time_instruments="levels"` makes the year dummies instrument it alone, as DPD does. One-step estimates with robust
standard errors; the Sargan (Hansen) statistic is the two-step one, as the manual reports."""),
    ("code", SETUP + """
from pymetrix.estimation import ArellanoBond
import stata_press

stata_press.fetch("abdata")
panel = pmx.Dataset.from_frame(stata_press.abdata(), entity="id", time="year", freq="Y")
eq = pmx.Equation("n ~ n[-1] + w + w[-1] + k + k[-1]")
columns = {"gmm_dif_1976_84": ArellanoBond(gmm="n, w, k", two_step=False),
           "gmm_sys_1976_84": ArellanoBond(system=True, gmm="n, w, k", two_step=False, time_instruments="levels")}
fits = {name: eq.fit(panel, method=method) for name, method in columns.items()}
print(fits["gmm_sys_1976_84"].summary())"""),
    ("code", """\
pub = published("blundell_bond1998")
tables = {}
for name, fit in fits.items():
    ref = pub[name]
    se = dict(zip(fit.params.names, fit.params.se))
    tests = {"m1": fit.stats["ar1"], "m2": fit.stats["ar2"], "Sargan": fit.stats["hansen_j"]}
    tables[name] = pd.concat({
        "coefficient": compare(ref["values"], fit.params.as_dict(), 4),
        "standard error": compare(ref["standard_errors"], se, 3),
        "test": compare({"m1": ref["m1"], "m2": ref["m2"], "Sargan": ref["sargan"]}, tests, 2)})
pd.concat(tables, axis=1)"""),
    ("md", """\
Both columns agree with the manual to the printed decimals: the coefficients to four, the m1 and m2 tests and the
Sargan statistics to two (column 4's is printed to one, 111.6). One standard error, on the lagged wage in the system
column, is 0.167508 in pymetrix where the manual prints 0.167, 8e-6 past the rounding point. Column 3 is Blundell
and Bond's published difference GMM estimate; the system estimate, 0.871 on lagged employment against 0.708, lies
within the range bracketed by least squares in levels (biased up) and the within estimator (biased down), as it
should.

**Against xtabond2.** Roodman prints the full xtabond2 output for the same system estimate with xtabond2's own
conventions: its default first-step weight allows for the covariance of the differenced and levels errors
(`weight="xtabond2"` in pymetrix). The reference is program output: `data/published/blundell_bond1998.json`,
`xtabond2`."""),
    ("code", """\
x = pub["xtabond2"]
fit = eq.fit(panel, method=ArellanoBond(system=True, gmm="n, w, k", two_step=False, weight="xtabond2", time_instruments="levels"))
pd.set_option("display.float_format", lambda v: f"{v:.7f}")
compare(x["values"], fit.params.as_dict(), label="xtabond2")"""),
    ("md", """\
Every coefficient, the year dummies included, agrees to the seven digits printed. **Standard errors:** xtabond2's
`small` option scales the robust variance by G/(G - 1) (N - 1)/(N - K), with G = 140 companies, N = 891 observations
in the levels sample and K = 13 coefficients; pymetrix reports the unscaled asymptotic ones. Scaled, they agree to
about 1e-5 relative (Roodman's output warns that a generalized inverse was used):"""),
    ("code", """\
small = x["small_sample"]
factor = np.sqrt(small["groups"] / (small["groups"] - 1) * (small["observations"] - 1) / (small["observations"] - small["coefficients"]))
compare(x["standard_errors"], {name: value * factor for name, value in zip(fit.params.names, fit.params.se)}, label="xtabond2")"""),
    ("code", """\
pd.set_option("display.float_format", None)
tests = {"instruments": fit.stats["instruments"], "Hansen": fit.stats["hansen_j"],
         "Hansen df": fit.stats["instruments"] - fit.stats["k"], "AR(1)": fit.stats["ar1"], "AR(2)": fit.stats["ar2"]}
reference = {"instruments": x["instruments"], "Hansen": x["hansen"], "Hansen df": x["hansen_df"], "AR(1)": x["ar1"], "AR(2)": x["ar2"]}
compare(reference, tests, 2, label="xtabond2")"""),
    ("md", """\
**The conventions matter.** DPD's and xtabond2's first-step weights, Blundell and Bond's original identity weight, and
pymetrix's default of letting the year dummies instrument both equations give different estimates, and they still
differ after two steps: with 113 instruments for 140 companies the estimated two-step weight matrix is noisy and
inherits the first step's choice, the many-instruments problem Roodman warns about. Comparisons across programs
need the same conventions:"""),
    ("code", """\
rows = {}
for label, options in {"DPD (column 4)": dict(time_instruments="levels"),
                       "xtabond2": dict(weight="xtabond2", time_instruments="levels"),
                       "identity weight": dict(weight="identity", time_instruments="levels"),
                       "pymetrix defaults": {}}.items():
    for steps in (False, True):
        f = eq.fit(panel, method=ArellanoBond(system=True, gmm="n, w, k", two_step=steps, **options))
        rows[(label, "two-step" if steps else "one-step")] = f.params.as_dict()
pd.DataFrame(rows).T[["n[-1]", "w", "w[-1]", "k", "k[-1]"]].round(3)"""),
], network=True)


# -- Koenker: quantile regression on Engel's data -------------------------------------------------------------------

notebook("koenker_engel", "Quantile regression: Engel's food-expenditure data", [
    ("md", """\
# Quantile regression: Engel's food-expenditure data

Koenker, R., *Quantile regression in R: a vignette*, shipped with the R package quantreg (version 6.1, CRAN, 2025),
sections 3 and 5 and Table 1; the data as Koenker and Bassett (1982), "Robust tests for heteroscedasticity based on
regression quantiles", *Econometrica* 50(1), 43-61, used them.

Engel's household budgets are the standard first example of quantile regression. Food expenditure rises with income
less than one for one (Engel's law), and its spread rises with income too, so the regression lines for the upper
quantiles are steeper than those for the lower ones: least squares, which fits only the conditional mean, hides that.

**Published numbers.** The vignette is quantreg's own documentation, written by its author, and prints that
program's output (`data/published/koenker_engel.json`): the median regression's coefficients and its standard errors
by the Hendricks-Koenker sandwich (`se = "nid"`), and Table 1, intercepts and slopes at five quantiles with income
centred at its mean, so that the intercept is the food-expenditure quantile of a household on mean income. The
confidence intervals it prints are rank-inversion intervals, which pymetrix does not compute; they are not compared.

**Data.** 235 Belgian households' income and food expenditure (Belgian francs a year), public domain, as statsmodels
ships them: `data/engel.csv`, made by `data/make_engel.py`.

**In pymetrix.** `Quantile(q, solver="highs")` solves the quantile regression's linear programme exactly;
`vcov="nid"` gives the Hendricks-Koenker standard errors (it uses the exact solver too). The default solver,
statsmodels' iteratively reweighted least squares, is close but not exact."""),
    ("code", SETUP + """

frame = pd.read_csv(DATA / "engel.csv", comment="#")
frame["xx"] = frame["income"] - frame["income"].mean()
data = pmx.Dataset.from_frame(frame, entity="household")
median = pmx.Equation("foodexp ~ income").fit(data, method=pmx.Quantile(0.5, vcov="nid"))
print(median.summary())"""),
    ("code", """\
pub = published("koenker_engel")
pd.set_option("display.float_format", lambda v: f"{v:.7f}")
ref = pub["median"]
pd.concat({"coefficient": compare(ref["values"], median.params.as_dict(), ref["decimals"]),
           "standard error (nid)": compare(ref["standard_errors"], dict(zip(median.params.names, median.params.se)),
                                           ref["standard_error_decimals"])})"""),
    ("md", """\
The coefficients agree to the seven decimals printed and the standard errors to the five. The default solver gets
within about 1e-5 of the intercept:"""),
    ("code", """\
approximate = pmx.Equation("foodexp ~ income").fit(data, method=pmx.Quantile(0.5))
compare(ref["values"], approximate.params.as_dict(), label="quantreg")"""),
    ("md", """\
**Table 1, Engel's law.** Intercepts and slopes at five quantiles, income centred:"""),
    ("code", """\
pd.set_option("display.float_format", lambda v: f"{v:.3f}")
rows = {}
for q, values in pub["table_1"].items():
    fit = pmx.Equation("foodexp ~ xx").fit(data, method=pmx.Quantile(float(q), solver="highs"))
    rows[q] = compare(values, fit.params.as_dict(), pub["table_1_decimals"])
pd.concat(rows)"""),
    ("md", """\
Every value agrees to the three decimals printed. The slope rises from 0.34 at the 5th percentile to 0.71 at the
95th: among households on the same income, those that spend most on food also spend a larger share of extra income
on it, and the dispersion of food expenditure grows with income, the heteroscedasticity Koenker and Bassett test
for. Least squares gives one slope for all:"""),
    ("code", """\
ols = pmx.Equation("foodexp ~ xx").fit(data)
print(f"least squares: intercept {ols.params.as_dict()['const']:.3f}, slope {ols.params.as_dict()['xx']:.3f}")"""),
])


# -- Train and Croissant: logit and mixed logit exercises -----------------------------------------------------------

notebook("train_croissant_logit", "Train and Croissant: logit and mixed logit exercises", [
    ("md", """\
# Train and Croissant: logit and mixed logit exercises

Train, K. and Croissant, Y., *Exercise 1: Multinomial logit model* and *Exercise 3: Mixed logit model*, vignettes of
the R package mlogit (version 2.0-0, CRAN, 2026). The exercises follow Train, K. (2009), *Discrete Choice Methods with
Simulation*, 2nd edition, Cambridge University Press, chapters 3 and 6.

**Heating systems.** Builders of 900 new Californian houses chose among gas central, gas room, electric central,
electric room and heat pump systems; the data give each system's installation and operating cost for each house. A
conditional logit on the costs alone implies a builder pays only about 73 cents up front to save a dollar a year (a
136 per cent discount rate) and predicts the market shares poorly; alternative constants fix the shares and bring the
implied discount rate down to about 22 per cent.

**Electricity suppliers.** Huber and Train's 361 respondents each chose among four hypothetical suppliers in up to 12
experiments, the suppliers differing in price (fixed, time-of-day or seasonal), contract length and whether local or
well known. A mixed logit lets every coefficient vary across people, normally, with each person's choices sharing one
draw (the panel form).

**Published numbers.** mlogit's output as the exercises print it, program output written by Train with mlogit's
author (`data/published/train_croissant_logit.json`).

**Data.** Both ship in R's mlogit (GPL), so they are not kept in this repository: **this notebook downloads** mlogit's
source from CRAN (version pinned in `cran.py`) and keeps only the two data files, checked by SHA-256, in
`~/.cache/pymetrix/replications/cran/`. They are R data files (.rda), read by `cran.read_rda`, written from R's
documented serialization format. The test (`tests/test_replication_train_croissant.py`) reads them from there and is
skipped without them.

**In pymetrix.** `choice_logit` for the conditional logit and `mixed_logit` for the mixed logit, both on data in long
form (one row per choice situation and alternative)."""),
    ("code", SETUP + """
import cran

for name in ("heating", "electricity"):
    cran.fetch(name)
heating = cran.heating()
data = pmx.Dataset.from_frame(heating, entity=["case", "alt"])
costs = pmx.choice_logit(data, "choice", ["ic", "oc"])
print(costs.summary())"""),
    ("code", """\
pub = published("train_croissant_logit")
pd.set_option("display.float_format", lambda v: f"{v:.7f}")
ref = pub["heating"]["costs"]
pd.concat({"coefficient": compare(ref["values"], costs.params.as_dict(), 7),
           "standard error": compare(ref["standard_errors"], dict(zip(costs.params.names, costs.params.se)), 7)})"""),
    ("md", """\
Both coefficients and standard errors agree to the seven decimals printed. **A 12 per cent discount rate** means
utility depends on life-cycle cost, installation cost plus operating cost over 0.12; the likelihood-ratio test of that
restriction, and the model with alternative constants (heat pump the base):"""),
    ("code", """\
heating["lcc"] = heating["ic"] + heating["oc"] / 0.12
lifecycle = pmx.choice_logit(pmx.Dataset.from_frame(heating, entity=["case", "alt"]), "choice", ["lcc"])
constants = pmx.choice_logit(data, "choice", ["ic", "oc"], alternative_constants=True, base="hp")
income = pmx.choice_logit(data, "choice", ["oc", "ic"], alternative_constants=True, base="hp", case_variables=["income"])
tests = {"LR, 12% discount rate": 2 * (costs.stats["loglike"] - lifecycle.stats["loglike"]),
         "LR, income effects": 2 * (income.stats["loglike"] - constants.stats["loglike"])}
reference = {"LR, 12% discount rate": pub["heating"]["lr_discount_rate_12_percent"]["value"],
             "LR, income effects": pub["heating"]["lr_income_effects"]["value"]}
ref = pub["heating"]["constants"]
pd.concat({"coefficient": compare(ref["values"], constants.params.as_dict(), 7),
           "standard error": compare(ref["standard_errors"], dict(zip(constants.params.names, constants.params.se)), 7),
           "test": compare(reference, tests, 3)})"""),
    ("md", """\
Everything agrees to the printed decimals but the gas-room constant, 3e-8 from mlogit's (both optimizers stop within
their convergence tolerance). The implied willingness to pay, operating over installation cost coefficients:"""),
    ("code", """\
c = constants.params.as_dict()
print(f"willingness to pay for $1 a year less operating cost: ${c['oc'] / c['ic']:.2f}, a discount rate of {c['ic'] / c['oc']:.0%}")"""),
    ("md", """\
**The mixed logit.** Simulated maximum likelihood: each person's choice probability is averaged over draws of the
coefficients, here 100 Halton draws per person, so the estimates depend on the draws. mlogit's own Halton draws are
"defaults" its documentation does not spell out (which primes, how many points dropped), so pymetrix cannot use the
same ones. The comparison is therefore within simulation error: pymetrix's estimates on ten scrambled Halton
sequences of 100 draws show how much the estimates move with the draws alone, and the published value is set against
their mean in units of their standard deviation (z). This takes a minute or so."""),
    ("code", """\
electricity = pmx.Dataset.from_frame(cran.electricity(), entity=["chid", "alt"])
attributes = list(cran.ELECTRICITY_ATTRIBUTES)
ref = pub["electricity"]
fits = [pmx.mixed_logit(electricity, "choice", attributes, random={x: "normal" for x in attributes}, panel="id",
                        draws=ref["draws"], draw_type="scrambled_halton", seed=seed) for seed in range(10)]
estimates = pd.DataFrame([f.params.as_dict() for f in fits])
pd.set_option("display.float_format", lambda v: f"{v:.3f}")
table = pd.DataFrame({"published": pd.Series(ref["values"]), "pymetrix (mean of 10)": estimates.mean(),
                      "simulation sd": estimates.std(), "lowest": estimates.min(), "highest": estimates.max(),
                      "standard error": pd.Series(dict(zip(fits[0].params.names, fits[0].params.se)))})
table["z"] = (table["published"] - table["pymetrix (mean of 10)"]) / table["simulation sd"]
table"""),
    ("md", """\
Every published estimate lies within one and a half simulation standard deviations of the mean of pymetrix's ten,
and all but one within their range (the location mean, 2.076, is just below the lowest, 2.088). With 100 draws the
simulation error is not small next to the sampling error (the standard errors): the seasonal-rate standard deviation,
in particular, ranges from 0.15 to 1.47 across sequences. More draws:"""),
    ("code", """\
rows = {}
for draws in (100, 500, 1000):
    f = pmx.mixed_logit(electricity, "choice", attributes, random={x: "normal" for x in attributes}, panel="id", draws=draws)
    rows[draws] = {**f.params.as_dict(), "log likelihood": f.stats["loglike"]}
pd.DataFrame(rows).T"""),
    ("md", """\
With more draws the simulated log likelihood rises by more than 70 and most of the estimates move, some by more than
their standard errors (the location coefficient from 2.07 to 2.35, its standard deviation from 1.68 to 1.89): simulated
maximum likelihood is biased when the draws are few, as Train (2009, chapter 10) explains, and 100 draws, enough for
an exercise, is not enough for six random coefficients here. The ratios that carry the economics move little: the
average respondent would pay about a quarter of a cent per kWh more for a contract a year shorter (`cl / pf`), and
dislikes time-of-day and seasonal rates about as much as a fixed rate of 9.5 to 9.7 cents."""),
], network=True)


# -- Greene: probit and logit on Mroz's labour supply data ----------------------------------------------------------

notebook("greene_mroz", "Probit and logit: married women's labour force participation (Mroz 1987)", [
    ("md", """\
# Probit and logit: married women's labour force participation (Mroz 1987)

Greene, W. H., *Econometrics I*, lecture slides, part 18 (maximum likelihood), slides 93-95, on Mroz, T. A. (1987),
"The sensitivity of an empirical model of married women's hours of work to economic and statistical assumptions",
*Econometrica* 55(4), 765-799. The data are Table F5.1 of Greene's *Econometric Analysis* (7th edition).

Mroz's 753 married women, from the 1975 Panel Study of Income Dynamics, are the standard data for labour supply: 428
worked in 1975. Greene models whether a woman works on her age and education, her husband's hours, age and education,
family income and whether there are children under 18, by probit and by logit, and compares the two through their
partial effects.

**Published numbers.** Greene's NLOGIT output as his slides print it, program output from the textbook's author
(`data/published/greene_mroz.json`, kept as printed): log likelihoods, coefficients and standard errors, and partial
effects at the means of the regressors with their standard errors. The elasticities printed beside them are not
compared.

**Data.** Table F5.1 from Greene's pages at NYU Stern, which state no licence to redistribute it: **this notebook
downloads it** (pinned by SHA-256, `greene.py`) into `~/.cache/pymetrix/replications/greene/`. The test
(`tests/test_replication_greene_mroz.py`) reads it from there and is skipped without it. Family income is used in
thousands of dollars (`FAMINC_K`), as Greene's printed mean (23.08) shows.

**In pymetrix.** `Equation(..., family=Probit())` and `family=Logit()`, fitted by `ML()`; partial effects by
`marginal_effects(at="mean")`, which takes the 0-to-1 change for a dummy, as NLOGIT does."""),
    ("code", SETUP + """
import greene

greene.fetch("mroz")
data = pmx.Dataset.from_frame(greene.mroz(), entity="obs")
eq = "LFP ~ WA + WE + HHRS + HA + HE + FAMINC_K + KIDS"
fits = {"probit": pmx.Equation(eq, family=pmx.Probit()).fit(data, method=pmx.ML()),
        "logit": pmx.Equation(eq, family=pmx.Logit()).fit(data, method=pmx.ML())}
print(fits["probit"].summary())"""),
    ("code", """\
pub = published("greene_mroz")
greene_names = {"const": "Constant", "FAMINC_K": "FAMINC"}


def as_printed(values):
    return {name: float(text.replace("D", "e")) for name, text in values.items()}


pd.set_option("display.float_format", lambda v: f"{v:.7g}")
tables = {}
for model, fit in fits.items():
    ref = pub[model]
    names = [greene_names.get(n, n) for n in fit.params.names]
    effects = fit.marginal_effects(at="mean").to_frame()
    effects.index = [greene_names.get(n, n) for n in effects.index]
    tables[model] = pd.concat({
        "log likelihood": compare(as_printed({"": ref["loglike"]}), {"": fit.stats["loglike"]}),
        "coefficient": compare(as_printed(ref["values"]), dict(zip(names, fit.params.values))),
        "standard error": compare(as_printed(ref["standard_errors"]), dict(zip(names, fit.params.se))),
        "partial effect": compare(as_printed(ref["partial_effects"]["values"]), effects["effect"].to_dict()),
        "its standard error": compare(as_printed(ref["partial_effects"]["standard_errors"]), effects["std err"].to_dict())})
pd.concat(tables, axis=1)"""),
    ("md", """\
Everything agrees to the digits NLOGIT prints (five decimals, or six significant digits where it switches to an
exponent), but for one partial effect's standard error, the probit's for the husband's hours: 3.1437417e-5 against
the printed 3.14375e-5, 2.6e-6 relative, a unit in the last digit.

**Probit or logit.** The logit's coefficients are about 1.6 times the probit's, the ratio of the two distributions'
scales, but the partial effects are close (the widest gap, for family income, 8 per cent): a year of the wife's
education raises the probability of working by about 5.5 points, and children under 18 lower it by about 13. Their
log likelihoods differ by 0.09:"""),
    ("code", """\
ratio = pd.Series(fits["logit"].params.as_dict()) / pd.Series(fits["probit"].params.as_dict())
ratio.drop("const").round(2)"""),
], network=True)



# -- Greene: Heckman's selection model on Mroz's labour supply data -------------------------------------------------

notebook("greene_heckman", "Heckman's selection model: married women's hours of work (Mroz 1987)", [
    ("md", """\
# Heckman's selection model: married women's hours of work (Mroz 1987)

Greene, W. H., *Econometrics I*, lecture slides, part 19 (sample selection), slides 19-17 to 19-23, on Mroz, T. A.
(1987), "The sensitivity of an empirical model of married women's hours of work to economic and statistical
assumptions", *Econometrica* 55(4), 765-799. The model is Heckman, J. J. (1979), "Sample selection bias as a
specification error", *Econometrica* 47(1), 153-161. The data are Table F5.1 of Greene's *Econometric Analysis*
(7th edition).

Hours of work are seen only for the 428 of Mroz's 753 women who worked in 1975. If whatever makes a woman work also
moves her hours, least squares on the women who work is biased. Heckman's model adds a probit for working: Greene
explains participation by children under 6 and from 6 to 18, the wife's age and education and the husband's age and
education, and hours by the children, a quadratic in age, education and family income, so the husband's age and
education are the variables excluded from the hours equation. He fits it by Heckman's two steps (the probit, then
least squares with the inverse Mills ratio, lambda, with Heckman's corrected standard errors) and by full maximum
likelihood.

**Published numbers.** Greene's NLOGIT output as his slides print it, program output from the textbook's author. The
slides show it as images, so the numbers were transcribed by hand (`data/published/greene_heckman.json`, kept as
printed): the probit; the two-step estimates, sigma and rho; least squares without lambda; and the maximum
likelihood estimates, standard errors and log likelihood. The robust standard errors that slide 19-21 also prints
for the second step are not compared (NLOGIT's formula for them is not given there), nor is slide 19-26's bivariate
probit with selection, which pymetrix does not estimate.

**Data.** Table F5.1 from Greene's pages at NYU Stern, which state no licence to redistribute it: **this notebook
downloads it** (pinned by SHA-256, `greene.py`) into `~/.cache/pymetrix/replications/greene/`. The test
(`tests/test_replication_greene_heckman.py`) reads it from there and is skipped without it. Greene's AGE is the
wife's age (WA), AGESQ its square; family income is in dollars.

**In pymetrix.** `Equation(...).fit(data, method=Heckman(selection))` for the two steps, and
`Heckman(selection, estimator="ml", cov="opg")` for maximum likelihood with the standard errors NLOGIT reports, the
inverse of the outer product of the scores (BHHH)."""),
    ("code", SETUP + """
import greene

greene.fetch("mroz")
frame = greene.mroz()
frame["AGE"], frame["AGESQ"] = frame["WA"], frame["WA"] ** 2
data = pmx.Dataset.from_frame(frame, entity="obs")
hours, selection = "WHRS ~ KL6 + K618 + AGE + AGESQ + WE + FAMINC", "LFP ~ KL6 + K618 + WA + WE + HA + HE"
fits = {"probit": pmx.Equation(selection, family=pmx.Probit()).fit(data, method=pmx.ML()),
        "two_step": pmx.Equation(hours).fit(data, method=pmx.Heckman(selection)),
        "least_squares": pmx.Equation(hours).fit(data, where="LFP == 1"),
        "ml": pmx.Equation(hours).fit(data, method=pmx.Heckman(selection, estimator="ml", cov="opg"))}
print(fits["two_step"].summary())"""),
    ("code", """\
pub = published("greene_heckman")
greene_names = {"const": "Constant", "lambda": "LAMBDA", "select: const": "select: Constant", "rho": "RHO",
                "sigma": "SIGMA"}


def as_printed(values):
    return {name: float(text) for name, text in values.items()}


pd.set_option("display.float_format", lambda v: f"{v:.7g}")
tables = {}
for model, fit in fits.items():
    ref = pub[model]
    names = [greene_names.get(n, n) for n in fit.params.names]
    parts = {"coefficient": compare(as_printed(ref["values"]), dict(zip(names, fit.params.values))),
             "standard error": compare(as_printed(ref["standard_errors"]), dict(zip(names, fit.params.se)))}
    if "loglike" in ref:
        parts["log likelihood"] = compare(as_printed({"": ref["loglike"]}), {"": fit.stats["loglike"]})
    if model == "two_step":
        parts["sigma and rho"] = compare(as_printed({k: ref[k] for k in ("sigma", "rho")}),
                                         {k: fit.stats[k] for k in ("sigma", "rho")})
    tables[model] = pd.concat(parts)
pd.concat(tables)"""),
    ("md", """\
**The two steps** agree with NLOGIT to every printed digit: the probit, the hours equation with lambda and Heckman's
corrected standard errors, sigma (939.018) and rho (-0.845), and least squares without lambda.

**Maximum likelihood** agrees once its standard errors are computed as NLOGIT computes them, from the outer product of
the scores. With pymetrix's default, the inverse Hessian, the estimates are the same but several standard errors are
far smaller (below): the two estimates of the information agree only in large samples when the model is right, and
here rho is weakly identified. NLOGIT's maximum is a little away from pymetrix's: its log likelihood is 1.9e-5 higher
than the maximum pymetrix finds, where the gradient is zero, and two values are just over half a unit in the last
printed digit from pymetrix's (the coefficient on education, -59.2166 against -59.216652, and sigma's standard error,
59.64630 against 59.646310). The test compares maximum likelihood to a unit in the last printed digit (two for
sigma's standard error, which moves with the point it is computed at).

**What the selection does.** The two steps put rho near -0.85 and maximum likelihood near -0.23 with a standard error
of 0.5: the data say little about the correlation, and lambda's coefficient is not significant in either. Yet the
hours equation moves: children under 6 cut hours by about 300 a year in least squares on the women who work, but
not significantly in either selection estimate, which attribute the gap to which mothers of young children work at
all."""),
    ("code", """\
hessian = pmx.Equation(hours).fit(data, method=pmx.Heckman(selection, estimator="ml"))
pd.DataFrame({"outer product (NLOGIT)": fits["ml"].params.se, "inverse Hessian": hessian.params.se},
             index=fits["ml"].params.names).loc[["const", "KL6", "WE", "rho", "sigma"]]"""),
    ("code", """\
pd.DataFrame({model: fits[model].params.as_dict() for model in ("least_squares", "two_step", "ml")}).loc[
    ["KL6", "K618", "WE", "FAMINC"]]"""),
], network=True)


# -- Greene: count models for doctor visits (Riphahn, Wambach and Million 2003) ---------------------------------------

notebook("greene_count", "Count models: doctor visits in the German health care data", [
    ("md", """\
# Count models: doctor visits in the German health care data

Greene, W. H. (2008), "Functional forms for the negative binomial model for count data", *Economics Letters* 99(3),
585-590, Table 2; and Greene's lecture slides, *Discrete Choice Modeling* (2014), part 6 (count data), and
*Econometrics I*, part 20 (MLE applications). The data are those of Riphahn, R. T., Wambach, A. and Million, A.
(2003), "Incentive effects in the demand for health care: a bivariate panel count data estimation", *Journal of
Applied Econometrics* 18(4), 387-405: 27,326 person-years of the German Socio-Economic Panel, 1984-1994.

How often people see a doctor is a count: most visits are 0, 1 or 2, a few people go dozens of times. The Poisson
model makes the variance equal to the mean; the doctor visits vary far more than that, and the negative binomial
allows it. How the variance grows with the mean is a choice: NB2 makes it mu + alpha mu^2, NB1 mu (1 + alpha), and
Greene's (2008) NBP mu + alpha mu^P with P estimated, which nests the other two. Greene fits them to the number of
visits in the last three months.

**Published numbers.** Two kinds (`data/published/greene_count.json`, kept as printed). A published table: Table 2
of Greene (2008), Poisson, NB1, NB2 and NBP for men with Riphahn, Wambach and Million's regressors and year dummies,
coefficients and t ratios. And Greene's NLOGIT output as his slides print it, program output from the textbook's
author: Poisson, NB2 and NBP on all person-years, with average partial effects for the first two; a Poisson with
three regressors and its likelihood ratio and Wald tests; Poissons for men and women apart; and a Poisson for the
number of children on Mroz's data, then a logit of participation with the fitted count as a regressor and Murphy
and Topel's corrected standard errors. Not compared: the zero-inflated Poisson (below).

**Data.** The Journal of Applied Econometrics data archive's file, whose readme restricts its use to scientific
studies: **this notebook downloads it** (pinned by SHA-256, `jae.py`) into `~/.cache/pymetrix/replications/jae/`,
and Greene's Table F5.1 (`greene.py`) for Mroz's data. The test (`tests/test_replication_greene_count.py`) reads them
from there and is skipped without them. Greene's household income is in tens of thousands of marks and his AGESQ is
age squared over 1,000: neither is stated, both are what reproduce his estimates (the income mean, .35208, is his).

**In pymetrix.** `Equation(..., family=Poisson())` and `family=NegativeBinomial()` (NB2; `form="nb1"` and
`form="nbp"` for the others) fitted by `ML()`; the negative binomial's standard errors as NLOGIT computes them by
`ML(cov="opg")`, the outer product of the scores (BHHH); average partial effects by `marginal_effects()`; Vuong's test by `vuong()`;
Murphy and Topel's standard errors by `murphy_topel()`."""),
    ("code", SETUP + """
import greene
import jae

jae.fetch("rwm")
health = jae.rwm()
for year in (1985, 1986, 1987, 1988, 1991, 1994):
    health[f"Y{year}"] = (health["YEAR"] == year).astype(int)
pub = published("greene_count")


def fit(frame, equation, family, cov="classic"):
    data = pmx.Dataset.from_frame(frame.reset_index(drop=True), entity="obs")
    return pmx.Equation(equation, family=family).fit(data, method=pmx.ML(cov=cov))


def as_printed(values):
    return {name: float(text) for name, text in values.items()}


def table(fit, what="values"):
    names = [{"const": "Constant", "alpha": "Alpha"}.get(n, n) for n in fit.params.names]
    return dict(zip(names, fit.params.values if what == "values" else fit.params.se))


pooled = "DOCVIS ~ AGE + EDUC + FEMALE + MARRIED + HHNINC + HHKIDS"
fits = {"poisson": fit(health, pooled, pmx.Poisson()),
        "negbin2": fit(health, pooled, pmx.estimation.NegativeBinomial(), cov="opg"),
        "negbinp": fit(health, pooled, pmx.estimation.NegativeBinomial(form="nbp"), cov="opg")}
print(fits["negbinp"].summary())"""),
    ("code", """\
pd.set_option("display.float_format", lambda v: f"{v:.7g}")
tables = {}
for model, fitted in fits.items():
    ref = pub["slides_pooled"][model]
    parts = {"log likelihood": compare(as_printed({"": ref["loglike"]}), {"": fitted.stats["loglike"]}),
             "coefficient": compare(as_printed(ref["values"]), table(fitted)),
             "standard error": compare(as_printed(ref["standard_errors"]), table(fitted, "se"))}
    if "average_partial_effects" in ref:
        effects = fitted.marginal_effects().to_frame()["effect"].to_dict()
        parts["average partial effect"] = compare(as_printed(ref["average_partial_effects"]), effects)
    tables[model] = pd.concat(parts)
pd.concat(tables)"""),
    ("md", """\
**Poisson, NB2 and NBP** agree with NLOGIT to the printed digits, but for the log likelihoods, which are 1e-5 to 2e-5
below the printed ones here and in every fit on these data below: the archive's file and the copy Greene used may
round some of the imputed values differently (the archive's readme says that missing values of four variables were
imputed). The negative binomials' standard errors are NLOGIT's only by the outer product of the scores: for NB2 the
inverse Hessian, pymetrix's default, gives errors 11 to 16 per cent larger. NLOGIT's alpha in the NBP output is the
same alpha, the variance's mu + alpha mu^P. The partial effects are NLOGIT's average ones (the coefficients times
the mean fitted count); those of the dummies are not compared, since NLOGIT treats them as continuous where pymetrix
takes the change from 0 to 1.

**Greene (2008), Table 2**: the men, with Riphahn, Wambach and Million's regressors and year dummies. The paper's t
ratios are those of the BHHH standard errors; theta is 1/alpha (Greene's kappa), and both share alpha's t ratio. Two
printed t ratios are not reproduced and look like misprints: the Poisson constant's, 28.85 (pymetrix's is 26.85, one
digit apart, with every other as printed), and NBP's for WORKING, -0.20, which its printed coefficient, -.001046, and
a standard error like the other columns' (about .04) put near -0.03 (pymetrix's is -0.027). Several values lie just
past a rounding boundary from pymetrix's, so the test compares to a unit in the last printed digit, and NBP's t ratio
for PUBLIC (1.50 against 1.489, its coefficient as printed) to two. As in the paper,
NBP's P is well away from both 1 and 2, and its log likelihood is above NB1's and NB2's."""),
    ("code", """\
pd.set_option("display.max_rows", 200)  # every row of the four columns
men = health[health["FEMALE"] == 0]
table_2 = ("DOCVIS ~ AGE + AGESQ + HSAT + HANDDUM + HANDPER + MARRIED + EDUC + HHNINC + HHKIDS + SELF + CIVIL + BLUEC"
           " + WORKING + PUBLIC + ADDON + Y1985 + Y1986 + Y1987 + Y1988 + Y1991 + Y1994")
rows = {}
for model, family in (("poisson", pmx.Poisson()), ("negbin1", pmx.estimation.NegativeBinomial(form="nb1")),
                      ("negbin2", pmx.estimation.NegativeBinomial()), ("negbinp", pmx.estimation.NegativeBinomial(form="nbp"))):
    fitted, ref = fit(men, table_2, family, "classic" if model == "poisson" else "opg"), pub["table_2"][model]
    values, errors = table(fitted), table(fitted, "se")
    t = {k: values[k] / errors[k] for k in values}
    if model != "poisson":
        alpha = values.pop("Alpha")
        values |= {"theta": 1 / alpha, "kappa": alpha}
        t |= {"theta": t["Alpha"], "kappa": t["Alpha"]}
    rows[model] = pd.concat({"coefficient": compare(as_printed(ref["values"]), values),
                             "t ratio": compare(as_printed(ref["t_ratios"]), t),
                             "log likelihood": compare(as_printed({"": ref["loglike"]}), {"": fitted.stats["loglike"]})})
pd.concat(rows)"""),
    ("md", """\
**NB1 or NB2?** The two do not nest, so Greene compares them with Vuong's (1989) statistic: each man's log likelihood
under NB2 less that under NB1, summed and scaled to a standard normal. He reports -1.63: NB1 fits better, but not
by enough to choose at 5 per cent. NBP, which nests both, is the way out, and its likelihood ratio against NB1 (the
text's 207.8, from the rounded log likelihoods; 207.7 from pymetrix's) rejects NB1 decisively. pymetrix's `vuong()`
gives the same statistic."""),
    ("code", """\
nb2, nb1 = (fit(men, table_2, pmx.estimation.NegativeBinomial(form=form)) for form in ("nb2", "nb1"))
v = pmx.vuong(nb2, nb1)
print(v)
compare(as_printed({"Vuong, NB2 against NB1": pub["table_2"]["vuong"]["nb2_against_nb1"]}),
        {"Vuong, NB2 against NB1": v.statistic})"""),
    ("md", """\
**Tests, and men and women apart** (*Econometrics I*, part 20): a Poisson on gender, income and education, with the
likelihood ratio and Wald statistics for its three slopes, and the Poisson of slides 20-23 fitted to everyone and to
men and women apart."""),
    ("code", """\
ref = pub["econometrics_i"]["three_regressors"]
three = fit(health, "DOCVIS ~ FEMALE + HHNINC + EDUC", pmx.Poisson())
constant = fit(health, "DOCVIS ~ 1", pmx.Poisson())
ours = {"loglike": three.stats["loglike"], "restricted_loglike": constant.stats["loglike"],
        "lr": 2 * (three.stats["loglike"] - constant.stats["loglike"]),
        "wald": three.wald("FEMALE = 0, HHNINC = 0, EDUC = 0").statistic}
compare(as_printed({k: ref[k] for k in ours}), ours)"""),
    ("code", """\
groups = pub["econometrics_i"]["by_sex"]
rows = {}
for group, frame in (("pooled", health), ("male", men), ("female", health[health["FEMALE"] == 1])):
    fitted = fit(frame, "DOCVIS ~ AGE + EDUC + HSAT + HHNINC + HHKIDS", pmx.Poisson())
    rows[group] = pd.concat({
        "log likelihood": compare(as_printed({"": groups["loglike"][group]}), {"": fitted.stats["loglike"]}),
        "coefficient": compare(as_printed(groups["values"][group]), table(fitted)),
        "standard error": compare(as_printed(groups["standard_errors"][group]), table(fitted, "se"))})
pd.concat(rows)"""),
    ("md", """\
**The number of children** (slides 20-36 and 20-37): a Poisson for Mroz's 753 women, on the wife's age and
education, family income in tens of thousands of dollars and her own earnings in thousands, to all eight printed
decimals."""),
    ("code", """\
greene.fetch("mroz")
mroz = greene.mroz()
mroz["KIDS_N"] = mroz["KL6"] + mroz["K618"]
mroz["INCOME"], mroz["WIFEINC"] = mroz["FAMINC"] / 10000, mroz["WW"] * mroz["WHRS"] / 1000
kids, ref = fit(mroz, "KIDS_N ~ WA + WE + INCOME + WIFEINC", pmx.Poisson()), pub["econometrics_i"]["mroz_kids"]
pd.set_option("display.float_format", lambda v: f"{v:.10g}")
pd.concat({"log likelihood": compare(as_printed({"": ref["loglike"]}), {"": kids.stats["loglike"]}),
           "coefficient": compare(as_printed(ref["values"]), table(kids)),
           "standard error": compare(as_printed(ref["standard_errors"]), table(kids, "se"))})"""),
    ("md", """\
**Two steps** (slides 20-36 and 20-38): the fitted number of children, `LAMBDA`, becomes a regressor in a logit of
labour force participation. The logit's usual standard errors treat `LAMBDA` as known, when it was estimated, so they
are too small; `murphy_topel()` corrects them (Murphy and Topel 1985), with the C and R matrices built from outer
products of the scores as on slide 20-35. The estimates do not change; the corrected standard errors are up to
nearly three times the uncorrected ones, and income's coefficient is no longer significant. All to every printed
digit."""),
    ("code", """\
data = pmx.Dataset.from_frame(mroz.reset_index(drop=True), entity="obs").with_series(LAMBDA=kids.fitted)
lfp = pmx.Equation("LFP ~ WA + WE + HA + HE + INCOME + LAMBDA", family=pmx.Logit()).fit(data, method=pmx.ML())
corrected = pmx.murphy_topel(kids, lfp, generated="LAMBDA")
ref = pub["econometrics_i"]["mroz_two_step"]
pd.concat({"log likelihood": compare(as_printed({"": ref["loglike"]}), {"": lfp.stats["loglike"]}),
           "coefficient": compare(as_printed(ref["values"]), table(lfp)),
           "standard error": compare(as_printed(ref["standard_errors"]), table(lfp, "se")),
           "Murphy-Topel standard error": compare(as_printed(ref["corrected_standard_errors"]), table(corrected, "se"))})"""),
    ("md", """\
**The zero-inflated Poisson** on the course slides is not compared. pymetrix's estimates are the maximum of the
usual zero-inflated Poisson likelihood with a logit for the always-zero regime (log likelihood -84190.28; another
optimiser started from Greene's estimates reaches the same point). Greene's printed estimates give that likelihood
-84196.79, and his printed log likelihood, -83843.36, is above its maximum, so NLOGIT fits a model that differs in a
way the slides do not state."""),
    ("code", """\
zip_fit = fit(health, pooled, pmx.estimation.ZeroInflatedPoisson(inflate="FEMALE + EDUC"))
zip_fit.stats["loglike"]"""),
], network=True)

# -- Bollerslev and Ghysels (1996), the GARCH benchmark -------------------------------------------------------------

notebook("bollerslev_ghysels_1996", "The GARCH benchmark: Bollerslev and Ghysels's DEM/GBP returns", [
    ("md", """\
# The GARCH benchmark: Bollerslev and Ghysels's DEM/GBP returns

Bollerslev, T. and Ghysels, E. (1996), "Periodic autoregressive conditional heteroscedasticity", *Journal of
Business and Economic Statistics* 14, 139-151 (the data); Fiorentini, G., Calzolari, G. and Panattoni, L. (1996),
"Analytic derivatives and the computation of GARCH estimates", *Journal of Applied Econometrics* 11(4), 399-417 (the
benchmark).

A GARCH(1,1) with a constant mean and normal errors, fitted to 1,974 daily percentage returns on the Deutschemark
against the pound, is the standard test of GARCH software: Fiorentini, Calzolari and Panattoni computed its
estimates with analytic derivatives to many digits, and software reviews since have counted how many of them a
program gets right.

**Reference.** The benchmark's estimates and standard errors as R's rugarch records them (its "published"
benchmark); fGarch's own fit agrees to six digits and gives the log likelihood. **Transcribed from those
reproductions**, not from the article, which could not be reached from here: `data/published/bollerslev_ghysels1996.json`.

**Data.** The returns ship in R's fGarch (GPL), so they are not kept in this repository: **this notebook downloads**
fGarch's source from CRAN (version pinned in `cran.py`) and keeps only the data file, in
`~/.cache/pymetrix/replications/cran/`. The test (`tests/test_replication_bollerslev_ghysels.py`) reads it from
there and is skipped without it.

**In pymetrix.** `Equation("r ~ 1", variance=GARCH(1, 1, start="sample"))`: the benchmark starts the variance
recursion at the mean squared residual, as rugarch and fGarch do; pymetrix's default (`start="backcast"`, as the
arch package) starts it differently and is a slightly different likelihood."""),
    ("code", SETUP + """
import cran

cran.fetch("dem2gbp")
data = pmx.Dataset.from_frame(cran.dem2gbp().to_frame())
fit = pmx.Equation("r ~ 1", variance=pmx.GARCH(1, 1, start="sample")).fit(data)
print(fit.summary())"""),
    ("md", """\
The returns come without dates, so they are numbered by trading day as days from 1 January 1970: the sample's
"dates" above are those numbers, not calendar dates.

**Accuracy.** The log relative error, -log10(|pymetrix - benchmark| / |benchmark|), counts the significant digits
pymetrix gets right (the benchmark prints six):"""),
    ("code", """\
pd.set_option("display.float_format", lambda v: f"{v:.8f}")
pub = published("bollerslev_ghysels1996")
names = {"mu": "const", "omega": "omega", "alpha": "alpha[1]", "beta": "beta[1]"}
values, se = fit.params.as_dict(), dict(zip(fit.params.names, fit.params.se))
table = compare(pub["values"], {k: values[v] for k, v in names.items()}, label="benchmark")
table["correct digits"] = -np.log10(abs(table["difference"]) / abs(table["benchmark"]))
errors = compare(pub["standard_errors"], {k: se[v] for k, v in names.items()}, label="benchmark")
errors["correct digits"] = -np.log10(abs(errors["difference"]) / abs(errors["benchmark"]))
print("log likelihood:", round(fit.stats["loglike"], 4), "(fGarch:", pub["log_likelihood"], ")")
pd.concat({"estimates": table, "standard errors": errors})"""),
    ("md", """\
Five or more digits for every estimate, and four and a half or more for the standard errors, which pymetrix
computes from a numerical Hessian (the benchmark's are analytic). Software reviews count four as acceptable.

**The default start.** With the backcast pymetrix uses by default the likelihood is not the benchmark's, and the
estimates agree to only one or two digits: the choice of start matters at this sample size, which is why
`start="sample"` exists:"""),
    ("code", """\
default = pmx.Equation("r ~ 1", variance=pmx.GARCH(1, 1)).fit(data).params.as_dict()
backcast = compare(pub["values"], {k: default[v] for k, v in names.items()}, label="benchmark")
backcast["correct digits"] = -np.log10(abs(backcast["difference"]) / abs(backcast["benchmark"]))
backcast"""),
], network=True)

# -- Panel Poisson models: ship accidents against Stata's xtpoisson ----------------------------------------------

notebook("xtpoisson_ships", "Panel Poisson models: ship accidents against Stata's xtpoisson", [
    ("md", """\
# Panel Poisson models: ship accidents against Stata's xtpoisson

StataCorp, *Stata Longitudinal-Data/Panel-Data Reference Manual*, Release 19, xtpoisson, Example 1 (pp. 9-10). The
data are McCullagh, P. and Nelder, J. A. (1989), *Generalized Linear Models*, 2nd ed., p. 205.

The number of accidents to five types of cargo ship, by period of construction (1960-64, 1965-69, 1970-74,
1975-79) and of operation (1960-74, 1975-79). The more months a type spent at sea, the more accidents it could
have, so the months of service are the exposure: the expected count is proportional to them. Each type of ship is
an entity of a panel, and its own accident-proneness an effect that multiplies the expected count. The manual fits
two models of it. **Random effects**: the effect is drawn from a gamma distribution with mean 1 and variance alpha,
independent of the regressors. **Fixed effects**: the effect is left free and conditioned out (Hausman, Hall and
Griliches 1984): given a type's total accidents, how they fall across its cells is multinomial and does not depend
on it. A constant cannot be estimated then, since the effect takes its place.

**Reference.** Stata's printed output for both models, program output from the reference implementation, not a
paper's table: `data/published/xtpoisson_ships.json`, transcribed from the manual. Stata prints incidence-rate
ratios, exp(b), and their standard errors, exp(b) times the coefficients'.

**Data.** Stata Press's `ships.dta`, which states no licence to redistribute it: **this notebook downloads it**
(pinned by SHA-256, `stata_press.py`) into `~/.cache/pymetrix/replications/stata-press/`. The test
(`tests/test_replication_xtpoisson_ships.py`) reads it from there and is skipped without it. pymetrix's panels need
a time axis: each type's eight cells are numbered as the years 1961-1968, labels that neither model uses.

**In pymetrix.** `Equation(..., family=PanelPoisson(effects="random", exposure="service"))` and
`effects="fixed"`, fitted by `ML()`. The six cells with no service (ships built in 1975-79 could not sail in
1960-74, and one type has none recorded in 1975-79) have no count and drop out, leaving Stata's 34 observations."""),
    ("code", SETUP + """
import stata_press

stata_press.fetch("ships")
ships = pmx.Dataset.from_frame(stata_press.ships(), entity="ship", time="cell")
pub = published("xtpoisson_ships")
formula = "accident ~ op_75_79 + co_65_69 + co_70_74 + co_75_79"
slopes = "op_75_79 = 0, co_65_69 = 0, co_70_74 = 0, co_75_79 = 0"


def as_printed(values):
    return {name: float(text) for name, text in values.items()}


def ratios(fit, names):
    b, se = dict(zip(fit.params.names, fit.params.values)), dict(zip(fit.params.names, fit.params.se))
    return ({n: np.exp(b[names.get(n, n)]) for n in names or b if names.get(n, n) in b},
            {n: np.exp(b[names.get(n, n)]) * se[names.get(n, n)] for n in names or b if names.get(n, n) in b})


pd.set_option("display.float_format", lambda v: f"{v:.10g}")"""),
    ("md", """\
**Random effects.** The log likelihood, the Wald test of the four slopes, the incidence-rate ratios with their
standard errors, and alpha with its log: all agree to the digits Stata prints."""),
    ("code", """\
ref = pub["random"]
random_fit = pmx.Equation(formula, family=pmx.PanelPoisson(effects="random", exposure="service")).fit(ships, method=pmx.ML())
names = {n: "const" if n == "_cons" else n for n in ref["irr"]}
irr, irr_se = ratios(random_fit, names)
alpha, alpha_se = random_fit.params["alpha"], random_fit.params.se[-1]
pd.concat({
    "log likelihood": compare({"": float(ref["loglike"])}, {"": random_fit.stats["loglike"]}, label="Stata"),
    "Wald chi2(4)": compare({"": float(ref["wald"])}, {"": random_fit.wald(slopes).statistic}, label="Stata"),
    "IRR": compare(as_printed(ref["irr"]), irr, label="Stata"),
    "IRR std. err.": compare(as_printed(ref["irr_se"]), irr_se, label="Stata"),
    "alpha": compare(as_printed({"alpha": ref["alpha"], "lnalpha": ref["lnalpha"]}),
                     {"alpha": alpha, "lnalpha": np.log(alpha)}, label="Stata"),
    "std. err.": compare(as_printed({"alpha": ref["alpha_se"], "lnalpha": ref["lnalpha_se"]}),
                         {"alpha": alpha_se, "lnalpha": alpha_se / alpha}, label="Stata")})"""),
    ("md", """\
Not compared: the manual's likelihood ratio test of alpha = 0 (10.61), against a pooled Poisson with the same
exposure, which pymetrix's `Poisson()` does not take.

**Fixed effects.** The conditional likelihood: no constant, and the same comparison."""),
    ("code", """\
ref = pub["fixed"]
fixed_fit = pmx.Equation(formula, family=pmx.PanelPoisson(effects="fixed", exposure="service")).fit(ships, method=pmx.ML())
irr, irr_se = ratios(fixed_fit, {n: n for n in ref["irr"]})
pd.concat({
    "log likelihood": compare({"": float(ref["loglike"])}, {"": fixed_fit.stats["loglike"]}, label="Stata"),
    "Wald chi2(4)": compare({"": float(ref["wald"])}, {"": fixed_fit.wald(slopes).statistic}, label="Stata"),
    "IRR": compare(as_printed(ref["irr"]), irr, label="Stata"),
    "IRR std. err.": compare(as_printed(ref["irr_se"]), irr_se, label="Stata")})"""),
    ("md", """\
The two models' ratios are close. The summary of the fixed-effects fit says what was estimated and how; its
"constant only" log likelihood, at no slopes, is the first iteration's in Stata's log (-80.738973):"""),
    ("code", """\
print(fixed_fit.summary())"""),
], network=True)

# -- Panel negative binomial models: airline incidents against Stata's xtnbreg -------------------------------------

notebook("xtnbreg_airacc", "Panel negative binomial models: airline incidents against Stata's xtnbreg", [
    ("md", """\
# Panel negative binomial models: airline incidents against Stata's xtnbreg

StataCorp, *Stata Longitudinal-Data/Panel-Data Reference Manual*, Release 19, xtnbreg, Example 1 (pp. 6-8). The
models are Hausman, J. A., Hall, B. H. and Griliches, Z. (1984), Econometric models for count data with an
application to the patents-R&D relationship, *Econometrica* 52(4), 909-938.

Stata's fictional data: injury incidents at 20 airlines in each of 4 years, some of which took part in a safety
training programme in some years, with passenger miles as the exposure. Given an airline's dispersion delta_i, its
count in a year is negative binomial with mean exp(x b) delta_i (times the miles) and variance that mean times
(1 + delta_i): the airline's effect is on the dispersion, not on the mean as in the panel Poisson. The manual fits
two models of it. **Random effects**: 1 / (1 + delta_i) is drawn from a Beta(r, s) distribution. **Fixed effects**:
delta_i is left free and conditioned out, through each airline's counts given their total. Unlike the fixed-effects
Poisson, this model keeps a constant: it is not a fixed-effects model in the usual sense, and does not remove an
effect on the mean correlated with the regressors (Allison and Waterman 2002, *Sociological Methodology* 32).

**Reference.** Stata's printed output for both models, program output from the reference implementation, not a
paper's table: `data/published/xtnbreg_airacc.json`, transcribed from the manual. Stata prints incidence-rate
ratios, exp(b), and their standard errors, exp(b) times the coefficients'.

**Data.** Stata Press's `airacc.dta`, which states no licence to redistribute it: **this notebook downloads it**
(pinned by SHA-256, `stata_press.py`) into `~/.cache/pymetrix/replications/stata-press/`. The test
(`tests/test_replication_xtnbreg_airacc.py`) reads it from there and is skipped without it.

**In pymetrix.** `Equation(..., family=PanelNegativeBinomial(effects="random", exposure="pmiles"))` and
`effects="fixed"`, fitted by `ML()`."""),
    ("code", SETUP + """
import stata_press

stata_press.fetch("airacc")
airlines = pmx.Dataset.from_frame(stata_press.airacc(), entity="airline", time="year")
pub = published("xtnbreg_airacc")
formula = "i_cnt ~ inprog"


def as_printed(values):
    return {name: float(text) for name, text in values.items()}


def ratios(fit):
    b, se = dict(zip(fit.params.names, fit.params.values)), dict(zip(fit.params.names, fit.params.se))
    names = {"inprog": "inprog", "_cons": "const"}
    return {n: np.exp(b[m]) for n, m in names.items()}, {n: np.exp(b[m]) * se[m] for n, m in names.items()}


pd.set_option("display.float_format", lambda v: f"{v:.10g}")"""),
    ("md", """\
**Random effects.** The log likelihood, the Wald test of the programme's effect, the incidence-rate ratios with
their standard errors, and the Beta distribution's r and s with their logs. The likelihood is flat in the constant
and in r and s, and Stata's iterations stop a little short of its maximum: those estimates differ by up to 3e-6
relative, a unit or two in the seventh digit. pymetrix's score is below 1e-6 at its estimates."""),
    ("code", """\
ref = pub["random"]
random_fit = pmx.Equation(formula, family=pmx.PanelNegativeBinomial(effects="random", exposure="pmiles")).fit(
    airlines, method=pmx.ML())
irr, irr_se = ratios(random_fit)
r, s = random_fit.params["r"], random_fit.params["s"]
r_se, s_se = random_fit.params.se[-2:]
pd.concat({
    "log likelihood": compare({"": float(ref["loglike"])}, {"": random_fit.stats["loglike"]}, label="Stata"),
    "Wald chi2(1)": compare({"": float(ref["wald"])}, {"": random_fit.wald("inprog = 0").statistic}, label="Stata"),
    "IRR": compare(as_printed(ref["irr"]), irr, label="Stata"),
    "IRR std. err.": compare(as_printed(ref["irr_se"]), irr_se, label="Stata"),
    "Beta(r, s)": compare(as_printed({k: ref[k] for k in ("r", "s", "ln_r", "ln_s")}),
                          {"r": r, "s": s, "ln_r": np.log(r), "ln_s": np.log(s)}, label="Stata"),
    "std. err.": compare(as_printed({k: ref[f"{k}_se"] for k in ("r", "s", "ln_r", "ln_s")}),
                         {"r": r_se, "s": s_se, "ln_r": r_se / r, "ln_s": s_se / s}, label="Stata")})"""),
    ("md", """\
Not compared: the manual's likelihood ratio test against the pooled negative binomial with constant dispersion
(19.03), which needs an exposure in pymetrix's `NegativeBinomial()`, which it does not take.

**Fixed effects.** The conditional likelihood, with its constant. Its estimate is the one documented difference:
Stata's printed rate ratio for the constant, .0329025, is short of the maximum. pymetrix's score is checked at both
points below, and one Newton step from Stata's goes to pymetrix's estimate (.0329030); the constant's standard
error moves with it, by 4e-5."""),
    ("code", """\
ref = pub["fixed"]
fixed_fit = pmx.Equation(formula, family=pmx.PanelNegativeBinomial(effects="fixed", exposure="pmiles")).fit(
    airlines, method=pmx.ML())
irr, irr_se = ratios(fixed_fit)
pd.concat({
    "log likelihood": compare({"": float(ref["loglike"])}, {"": fixed_fit.stats["loglike"]}, label="Stata"),
    "Wald chi2(1)": compare({"": float(ref["wald"])}, {"": fixed_fit.wald("inprog = 0").statistic}, label="Stata"),
    "IRR": compare(as_printed(ref["irr"]), irr, label="Stata"),
    "IRR std. err.": compare(as_printed(ref["irr_se"]), irr_se, label="Stata")})"""),
    ("code", """\
from pymetrix.estimation.limited import build
from pymetrix.estimation.numdiff import jacobian

frame = stata_press.airacc()
model = build(pmx.PanelNegativeBinomial(effects="fixed"), frame["i_cnt"].to_numpy(float),
              np.column_stack([np.ones(len(frame)), frame["inprog"]]), ["const", "inprog"],
              groups=pd.factorize(frame["airline"])[0], offset=np.log(frame["pmiles"].to_numpy()))
stata = np.log([float(ref["irr"]["_cons"]), float(ref["irr"]["inprog"])])
gradient = model.score(stata).sum(axis=0)
hessian = jacobian(lambda t: model.score(t).sum(axis=0), stata)
newton = stata - np.linalg.solve(hessian, gradient)  # one Newton step from Stata's estimates
pd.DataFrame({"score at Stata's estimates": gradient, "at pymetrix's": model.score(fixed_fit.params.values).sum(axis=0),
              "IRR, Stata": np.exp(stata), "after one Newton step": np.exp(newton),
              "pymetrix": np.exp(fixed_fit.params.values)}, index=["const", "inprog"])"""),
    ("md", """\
The summary of the fixed-effects fit says what was estimated:"""),
    ("code", """\
print(fixed_fit.summary())"""),
], network=True)

def build(name: str) -> nbformat.NotebookNode:
    spec = NOTEBOOKS[name]
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["replication"] = {"network": spec["network"]}  # tests/test_replication_notebooks.py runs the others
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
