"""Temporal disaggregation against R's tempdisagg 1.2.0 (Sax and Steiner 2013): its recorded output on synthetic data,
in tests/fixtures/reference/tempdisagg_reference.json, made by tempdisagg_reference.R in the same folder (only numbers
are recorded; tempdisagg is GPL-3 and is never imported or copied).

The cases: Chow-Lin by maximum likelihood (one and two indicators; sums, averages, first and last values; quarterly
from annual and monthly from quarterly), by minimum RSS and with rho fixed; Fernández; Litterman by maximum likelihood,
by minimum RSS and with rho fixed; additive and proportional Denton-Cholette in first differences. Each compares the
disaggregated series (including the quarters the indicators run past the last year), the coefficients, their standard
errors and the estimated rho.

Two of tempdisagg's methods have no pymetrix counterpart, and the tests say so rather than skip them:

- ``chow-lin-minrss-quilis``: pymetrix's ``chow-lin-minrss`` is tempdisagg's ``chow-lin-minrss-ecotrim`` (the weighted
  residual sum of squares with V from the AR(1) *correlation* matrix); Quilis's variant takes V from the covariance
  matrix, 1/(1 - rho^2) times larger, which moves the minimum (rho 0.9953 against 0.7558 here).
- ``denton``: the original Denton (1971), which pins the first period to the indicator. pymetrix's ``denton`` and
  ``denton-additive`` are the Cholette variant (tempdisagg's ``denton-cholette``), which does not.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, TemporalDisaggregation
from pymetrix.errors import SpecificationError

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "reference" / "tempdisagg_reference.json").read_text(encoding="utf-8"))
DATA = FIXTURE["data"]
CASES = {c["name"]: c for c in FIXTURE["cases"]}

# tempdisagg's method -> pymetrix's (None: no counterpart, tested as a documented difference below)
METHODS = {"chow-lin-maxlog": "chow-lin", "chow-lin-minrss-ecotrim": "chow-lin-minrss", "chow-lin-fixed": "chow-lin",
           "fernandez": "fernandez", "litterman-maxlog": "litterman", "litterman-minrss": "litterman-minrss",
           "litterman-fixed": "litterman", "denton-cholette": "denton", "chow-lin-minrss-quilis": None, "denton": None}
DIFFERENT = ("chow-lin-minrss-quilis, sum, one indicator", "denton, additive", "denton, proportional")
MATCHED = [name for name in CASES if name not in DIFFERENT]


def _datasets(case: dict) -> tuple[Dataset, Dataset, str]:
    """The case's low- and high-frequency datasets and the formula (the indicators' names as tempdisagg's call has them)."""
    if case["frequency"] == "M":
        low = DATA["quarterly_low"]
        low_index = pd.period_range(low["start"], periods=len(low["quarterly_sum"]), freq="Q", name="time")
        high_index = pd.period_range(DATA["monthly"]["start"], periods=len(DATA["monthly"]["m1"]), freq="M", name="time")
        return (Dataset.from_frame(pd.DataFrame({"y": low["quarterly_sum"]}, index=low_index)),
                Dataset.from_frame(pd.DataFrame({"m1": DATA["monthly"]["m1"]}, index=high_index)), "y ~ m1")
    q = DATA["quarterly"]
    high_index = pd.period_range(q["start"], periods=len(q["x1"]), freq="Q", name="time")
    high = pd.DataFrame({"x1": q["x1"], "x2": q["x2"]}, index=high_index)
    values = DATA["annual"][case["low"]]
    low = Dataset.from_frame(pd.DataFrame({"y": values}, index=pd.period_range(DATA["annual"]["start"], periods=len(values),
                                                                                 freq="Y", name="time")))
    if case["method"].startswith("denton"):  # the R script gives Denton the indicator over the benchmarked years only
        high = high.iloc[: 4 * len(values)]
    return low, Dataset.from_frame(high), "y ~ " + " + ".join(case["indicators"])


def _spec(case: dict) -> TemporalDisaggregation:
    method = METHODS[case["method"]]
    if case["method"].startswith("denton"):  # the original Denton has no counterpart: its case is fitted as the Cholette variant
        method = "denton" if "proportional" in case["name"] else "denton-additive"
    rho = case["rho"] if case["method"].endswith("-fixed") else None
    differences = "second" if "second differences" in case["name"] else "first"  # tempdisagg's h = 2
    return TemporalDisaggregation(_datasets(case)[2], method=method, conversion=case["conversion"], rho=rho,
                                  differences=differences)


def _fit(case: dict):
    low, high, _ = _datasets(case)
    return _spec(case).fit(low, high)


@pytest.mark.reference("TemporalDisaggregation", ref="R tempdisagg 1.2.0 (recorded output, tempdisagg_reference.R)",
                       what="the disaggregated series (extrapolation included), coefficients, standard errors and rho: "
                            "chow-lin-maxlog, chow-lin-minrss-ecotrim, chow-lin-fixed, fernandez, litterman-maxlog, "
                            "litterman-minrss, litterman-fixed, denton-cholette (additive and proportional, first and second differences); sum, average, "
                            "first and last; annual to quarterly and quarterly to monthly",
                       tol="series 1e-7 of its largest value; coefficients and standard errors 1e-5 relative; rho 1e-5")
@pytest.mark.parametrize("name", MATCHED)
def test_matches_tempdisagg(name):
    case = CASES[name]
    fit = _fit(case)
    reference = np.asarray(case["values"], dtype=float)
    got = np.asarray(fit.series, dtype=float)
    assert got.shape == reference.shape, f"{name}: {len(got)} periods, tempdisagg {len(reference)}"
    # the series: rho is found by a numerical search on both sides, so agreement is to its tolerance, not to rounding
    assert np.max(np.abs(got - reference)) <= 1e-7 * np.max(np.abs(reference)), name
    if isinstance(case["coefficients"], dict) and case["coefficients"]:
        coef = np.asarray(list(case["coefficients"].values()), dtype=float)
        se = np.asarray(list(case["std_errors"].values()), dtype=float)
        np.testing.assert_allclose(fit.params, coef, rtol=1e-5, err_msg=f"{name}: coefficients")
        np.testing.assert_allclose(np.sqrt(np.diag(fit.cov)), se, rtol=1e-5, err_msg=f"{name}: standard errors")
    if case["method"].startswith(("chow-lin", "litterman")):
        assert fit.rho == pytest.approx(case["rho"], abs=1e-5), f"{name}: rho"


@pytest.mark.reference("TemporalDisaggregation", ref="R tempdisagg 1.2.0 (recorded output, tempdisagg_reference.R)",
                       what="Litterman by maximum likelihood ends at rho = 0, where it is Fernández, in both packages; "
                            "pymetrix says the estimate is at the end of its range",
                       tol="1e-5")
def test_litterman_at_its_bound_is_fernandez_and_says_so():
    litterman, fernandez = (CASES[n] for n in ("litterman-maxlog, sum, one indicator", "fernandez, sum, one indicator"))
    assert litterman["rho"] == 0  # tempdisagg's estimate is at the bound too
    fit = _fit(litterman)
    np.testing.assert_allclose(fit.series, fernandez["values"], rtol=1e-6)
    assert "lower end of its search range" in str(fit.summary())


def test_quilis_min_rss_is_not_pymetrix_s():
    """tempdisagg's chow-lin-minrss-quilis weights the residuals by the AR(1) covariance, so its rho differs from
    Ecotrim's (pymetrix's chow-lin-minrss); the two packages agree on the Ecotrim variant (test_matches_tempdisagg)."""
    quilis, ecotrim = (CASES[n] for n in ("chow-lin-minrss-quilis, sum, one indicator", "chow-lin-minrss-ecotrim, sum, one indicator"))
    fit = _fit({**quilis, "method": "chow-lin-minrss-ecotrim"})
    assert fit.rho == pytest.approx(ecotrim["rho"], abs=1e-5)
    assert abs(fit.rho - quilis["rho"]) > 0.2  # 0.7558 against 0.9953: a different criterion, not a numerical difference


@pytest.mark.parametrize("criterion", ["additive", "proportional"])
def test_original_denton_differs_from_the_cholette_variant(criterion):
    """pymetrix's Denton is Denton-Cholette (no initial condition); tempdisagg's original Denton fixes the first period
    to the indicator, which moves the start of the series. Both meet the annual totals."""
    cholette, original = CASES[f"denton-cholette, {criterion}"], CASES[f"denton, {criterion}"]
    fit = _fit(cholette)
    np.testing.assert_allclose(fit.series, cholette["values"], rtol=1e-9)
    gap = np.abs(np.asarray(fit.series) - np.asarray(original["values"]))
    assert gap[:4].max() > 10 * gap[-4:].max()  # the difference is at the start, where the initial condition acts
    sums = np.asarray(original["values"]).reshape(-1, 4).sum(axis=1)
    np.testing.assert_allclose(sums, DATA["annual"]["sum"], rtol=1e-9)


def test_soft_constraints_need_maximum_likelihood_or_a_fixed_rho():
    with pytest.raises(SpecificationError, match="soft constraints need rho by maximum likelihood"):
        TemporalDisaggregation("y ~ x1", method="chow-lin-minrss", soft=1.0)
    TemporalDisaggregation("y ~ x1", method="chow-lin-minrss", soft=1.0, rho=0.5)  # a fixed rho needs no criterion
