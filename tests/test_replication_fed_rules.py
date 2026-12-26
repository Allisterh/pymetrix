"""Replication: the Federal Reserve Board's 2018 policy-rule prescriptions (examples/replications/fed_policy_rules_2018.ipynb).

The inputs as of the page's last update (ALFRED vintage 2018-01-24: core PCE prices, real GDP, CBO's potential GDP;
examples/replications/data/fed_rules_2018_inputs.csv) and the page's published prescriptions and funds rate
(fed_policy_rules_2018.csv, two decimals). The first-difference rule needs neither r* nor potential output: within
0.01, the rounding of the published rule and funds rate. The balanced approach, with r* backed out of the published
Taylor prescriptions (Blue Chip's forecasts, which the Board used, are proprietary): within 0.01 except 2017Q3, a
documented difference of 0.022 (the Board's gap for that quarter is 0.04 below the vintage's; see the notebook).
"""

import numpy as np
import pandas as pd
import pytest

from _replications import gallery
from pymetrix import Dataset, policy_rules


@pytest.fixture(scope="module")
def inputs():
    raw = pd.read_csv(gallery.DATA / "fed_rules_2018_inputs.csv", comment="#", index_col="quarter")
    raw.index = pd.PeriodIndex(raw.index, freq="Q")
    pub = pd.read_csv(gallery.DATA / "fed_policy_rules_2018.csv", comment="#", index_col="period")
    pub.index = pd.PeriodIndex(pub.index, freq="Q")
    frame = pd.DataFrame({"infl": 100 * np.log(raw["pcepilfe"] / raw["pcepilfe"].shift(4)),
                          "gap": 100 * np.log(raw["gdpc1"] / raw["gdppot"]),
                          "y": 100 * np.log(raw["gdpc1"]), "ffr": pub["ffr"]}).loc["1999Q1":]
    frame["rstar"] = pub["taylor"] - (frame["infl"] + 0.5 * (frame["infl"] - 2) + 0.5 * frame["gap"])
    return Dataset.from_frame(frame), pub, frame


@pytest.mark.reference("policy_rules", ref="Published: Federal Reserve Board, Policy Rules and How Policymakers Use Them (2018), Figure 1",
                       what="the first-difference prescriptions 2000Q2-2017Q3 from ALFRED's 2018-01-24 vintage of core PCE prices and real GDP",
                       tol="0.01 (the published two decimals of the rule and the funds rate)")
def test_the_first_difference_rule(inputs):
    data, pub, _ = inputs
    r = policy_rules(data, rate="ffr", inflation="infl", gap="y", rules=[],
                     custom={"First difference": {"inflation": 0.1, "gap": 0.1, "difference": True}})
    diff = (r.prescriptions["First difference"] - pub["first_difference"]).loc["2000Q2":"2017Q3"]
    assert diff.notna().sum() == 70 and diff.abs().max() < 0.01


@pytest.mark.reference("policy_rules", ref="Published: Federal Reserve Board, Policy Rules and How Policymakers Use Them (2018), Figure 1",
                       what="the balanced-approach prescriptions 2000Q1-2017Q3, CBO's gap from ALFRED's 2018-01-24 vintage, r* from the published Taylor rule",
                       tol="0.01; 2017Q3 0.022 (documented difference)")
def test_the_balanced_approach(inputs):
    data, pub, frame = inputs
    r = policy_rules(data, rate="ffr", inflation="infl", gap="gap", neutral_rate="rstar", rules=["taylor", "balanced_approach"])
    diff = (r.prescriptions["Balanced approach"] - pub["balanced_approach"]).loc["2000Q1":"2017Q3"]
    assert diff.notna().sum() == 71
    assert diff.drop(pd.Period("2017Q3", "Q")).abs().max() < 0.01
    assert diff.loc["2017Q3"] == pytest.approx(0.022, abs=1e-3)  # the documented difference
    assert np.abs(r.prescriptions["Taylor (1993)"] - pub["taylor"]).loc["2000Q1":].max() < 1e-12  # r* backed out of it
    rstar = frame["rstar"].loc["2000Q1":]
    assert rstar.diff().abs().max() < 0.25 and rstar.iloc[0] == pytest.approx(3.02, abs=0.01)  # a smooth long-run rate
