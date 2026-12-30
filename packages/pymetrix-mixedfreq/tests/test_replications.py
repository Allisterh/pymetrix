"""Replication checks of the plugin's estimators against other programs' output (research/mixedfreq-replications.md):

- MixedFrequencyRegression with no lag of y and AR(1) errors is Chow-Lin: against R tempdisagg's chow-lin-maxlog and
  chow-lin-fixed, recorded in the core tests' fixture (tests/fixtures/reference/tempdisagg_reference.json).
- MixedFrequencyRegression with one lag of y and white errors is Santos Silva and Cardoso's dynamic Chow-Lin, and
  MixedFrequencyECM is that regression with regressors x[-1] and d(x): against tempdisagg's dynamic-fixed and
  dynamic-maxlog (tests/fixtures/tempdisagg_dynamic.json, made by tempdisagg_dynamic.R in that folder).
- AnnualTargetDFM against statsmodels' DynamicFactorMQ, on monthly indicators and a quarterly flow target (the
  frequencies DynamicFactorMQ handles): the monthly changes of the target.

At a fixed rho the dynamic models agree with tempdisagg to rounding. With rho estimated they agree closely but not
exactly: pymetrix maximises the Gaussian likelihood with the first quarter's value unknown (diffuse), tempdisagg's
dynamic likelihood has a further rho-dependent term (the coefficients given rho are the same). The tests bound that gap
rather than hide it.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pymetrix import Dataset

from pymetrix_mixedfreq import AnnualTargetDFM, MixedFrequencyECM, MixedFrequencyRegression

HERE = Path(__file__).resolve().parent
CORE_FIXTURE = HERE.parents[2] / "tests" / "fixtures" / "reference" / "tempdisagg_reference.json"


# -- Chow-Lin: the core fixture --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def chow_lin():
    if not CORE_FIXTURE.is_file():
        pytest.skip("the core tests' tempdisagg fixture is not here (a plugin-only checkout)")
    d = json.loads(CORE_FIXTURE.read_text())
    q = d["data"]["quarterly"]
    high = pd.DataFrame({"x1": q["x1"], "x2": q["x2"]}, index=pd.period_range(q["start"], periods=len(q["x1"]), freq="Q"))
    low = pd.DataFrame({"y": d["data"]["annual"]["sum"]}, index=pd.period_range("2000", periods=20, freq="Y"))
    cases = {c["name"]: c for c in d["cases"]}
    return Dataset.from_frame(low), Dataset.from_frame(high), cases


CHOW_LIN = [("chow-lin-maxlog, sum, one indicator", "y ~ x1", ["x1"]),
            ("chow-lin-maxlog, sum, two indicators", "y ~ x1 + x2", ["x1", "x2"])]


def _coefficients(fit, names):
    return np.array([fit.params["const"], *(fit.params[n] for n in names)])


@pytest.mark.reference("pymetrix_mixedfreq.MixedFrequencyRegression", ref="R tempdisagg 1.2.0 chow-lin-maxlog (recorded)",
                       what="rho, coefficients, series, log likelihood (no lag of y, AR(1) errors: Chow-Lin)",
                       tol="rho 1e-4; coefficients 1e-4 relative; at tempdisagg's rho 1e-9")
@pytest.mark.parametrize("name, formula, names", CHOW_LIN)
def test_regression_without_lags_is_chow_lin(chow_lin, name, formula, names):
    low, high, cases = chow_lin
    c = cases[name]
    td = np.array(list(c["coefficients"].values()))
    fit = MixedFrequencyRegression(formula, lags=0, errors="ar1", conversion="sum").fit(low, high)
    assert fit.params["phi"] == pytest.approx(c["rho"], abs=1e-4)
    assert np.allclose(_coefficients(fit, names), td, rtol=1e-4)
    at = MixedFrequencyRegression(formula, lags=0, errors="ar1", conversion="sum", fixed={"phi": c["rho"]}).fit(low, high)
    assert np.allclose(_coefficients(at, names), td, rtol=1e-9)
    assert np.abs(at.series.to_numpy() - np.array(c["values"])).max() < 1e-9 * np.abs(c["values"]).max()
    assert at.loglike == pytest.approx(c["loglik"], rel=1e-9)
    assert at.params["sigma2"] == pytest.approx(c["s_2"], rel=1e-9)
    # tempdisagg's standard errors are GLS ones given rho, with n - k degrees of freedom
    se = np.array([at.bse["const"], *(at.bse[n] for n in names)]) * np.sqrt(c["s_2_gls"] / c["s_2"])
    assert np.allclose(se, list(c["std_errors"].values()), rtol=1e-5)


# -- dynamic Chow-Lin (Santos Silva and Cardoso) and the ECM ---------------------------------------------------------


@pytest.fixture(scope="module")
def dynamic():
    d = json.loads((HERE / "fixtures" / "tempdisagg_dynamic.json").read_text())
    q = d["data"]["quarterly"]
    frame = pd.DataFrame({"x": q["x"], "w": q["w"]}, index=pd.period_range(q["start"], periods=len(q["x"]), freq="Q"))
    frame["w_lag"], frame["d_w"] = frame["w"].shift(1), frame["w"].diff()
    a = d["data"]["annual"]
    low = pd.DataFrame({"y": a["y"], "e": a["e"]}, index=pd.period_range(a["start"], periods=len(a["y"]), freq="Y"))
    return Dataset.from_frame(low), Dataset.from_frame(frame), {c["name"]: c for c in d["cases"]}


def _check_given_rho(fit, c, names):
    """Coefficients, series, sigma^2 and standard errors at tempdisagg's rho (its truncation remainder is pymetrix's
    unknown first value, so it counts as a coefficient in its degrees of freedom)."""
    td = [v for k, v in c["coefficients"].items() if k != "tr. rem."]
    assert np.allclose([fit.params[n] for n in names], td, rtol=1e-9)
    assert np.abs(fit.series.to_numpy() - np.array(c["values"])).max() < 1e-9 * np.abs(c["values"]).max()
    assert fit.params["sigma2"] == pytest.approx(c["s_2"], rel=1e-9)
    se = [v for k, v in c["std_errors"].items() if k != "tr. rem."]
    assert np.allclose(np.array([fit.bse[n] for n in names]) * np.sqrt(c["s_2_gls"] / c["s_2"]), se, rtol=1e-5)


@pytest.mark.reference("pymetrix_mixedfreq.MixedFrequencyRegression",
                       ref="R tempdisagg 1.2.0 dynamic-fixed (Santos Silva-Cardoso; recorded)",
                       what="coefficients, standard errors, sigma^2 and series at a fixed rho", tol="1e-9 (se 1e-5)")
def test_dynamic_regression_at_fixed_rho(dynamic):
    low, high, cases = dynamic
    fit = MixedFrequencyRegression("y ~ x", lags=1, conversion="sum", fixed={"rho1": 0.5}).fit(low, high)
    _check_given_rho(fit, cases["dynamic-fixed rho 0.5"], ["const", "x"])


@pytest.mark.reference("pymetrix_mixedfreq.MixedFrequencyRegression",
                       ref="R tempdisagg 1.2.0 dynamic-maxlog (Santos Silva-Cardoso; recorded)",
                       what="rho estimated: within 0.05 of its standard error; exact at tempdisagg's rho",
                       tol="0.05 se (likelihoods differ by a rho-dependent term)")
def test_dynamic_regression_maxlog(dynamic):
    low, high, cases = dynamic
    c = cases["dynamic-maxlog"]
    fit = MixedFrequencyRegression("y ~ x", lags=1, conversion="sum").fit(low, high)
    assert abs(fit.params["rho1"] - c["rho"]) < 0.05 * fit.bse["rho1"]
    at = MixedFrequencyRegression("y ~ x", lags=1, conversion="sum", fixed={"rho1": c["rho"]}).fit(low, high)
    _check_given_rho(at, c, ["const", "x"])
    assert fit.loglike >= at.loglike  # pymetrix's own maximum


@pytest.mark.reference("pymetrix_mixedfreq.MixedFrequencyECM",
                       ref="R tempdisagg 1.2.0 dynamic-maxlog on x[-1] and d(x) (recorded)",
                       what="coefficients, se, series at tempdisagg's lambda; lambda estimated within 0.15 of its se",
                       tol="1e-9 given lambda; 0.15 se for lambda (a flat likelihood)")
def test_ecm_against_dynamic_chow_lin(dynamic):
    low, high, cases = dynamic
    c = cases["dynamic-maxlog, ECM regressors"]
    at = MixedFrequencyECM("e ~ w", conversion="sum", fixed={"lambda": c["rho"] - 1.0}).fit(low, high)
    _check_given_rho(at, c, ["const", "w[-1]", "d(w)"])
    assert at.params["beta:w"] == pytest.approx(-c["coefficients"]["wlag"] / (c["rho"] - 1.0), rel=1e-9)
    fit = MixedFrequencyECM("e ~ w", conversion="sum").fit(low, high)
    assert abs(fit.params["lambda"] - (c["rho"] - 1.0)) < 0.15 * fit.bse["lambda"]
    # and the ECM is the dynamic regression in other words
    reg = MixedFrequencyRegression("e ~ w_lag + d_w", lags=1, conversion="sum").fit(low, high)
    # two separate maximisations of one flat likelihood: they meet to 2.7e-5 in lambda on one CI platform (1e-6 here),
    # well inside 1e-3 of its se (0.16); the likelihoods, which is what they maximise, agree to 1e-6
    assert fit.params["lambda"] == pytest.approx(reg.params["rho1"] - 1.0, abs=1e-3 * fit.bse["lambda"])
    assert fit.loglike == pytest.approx(reg.loglike, abs=1e-6)


# -- the factor model against statsmodels ----------------------------------------------------------------------------


def _economy(seed: int, years: int = 20, indicators: int = 6):
    """Monthly: a factor f (AR(1) 0.7), indicators x_i = l_i f + noise, and a flow y whose monthly change is
    0.5 + 0.8 f + u, u AR(1) 0.3; y observed only as quarterly sums."""
    rng = np.random.default_rng(seed)
    n = 12 * years
    f, u, dy = np.zeros(n), np.zeros(n), np.zeros(n)
    for t in range(n):
        f[t] = (0.7 * f[t - 1] if t else 0.0) + rng.standard_normal()
        u[t] = (0.3 * u[t - 1] if t else 0.0) + 0.4 * rng.standard_normal()
        dy[t] = 0.5 + 0.8 * f[t] + u[t]
    y = 100 + np.cumsum(dy)
    X = f[:, None] * np.linspace(1, 0.4, indicators) + 0.6 * rng.standard_normal((n, indicators))
    names = [f"x{i + 1}" for i in range(indicators)]
    months = pd.period_range("2000-01", periods=n, freq="M")
    quarters = pd.period_range("2000Q1", periods=n // 3, freq="Q")
    return pd.DataFrame(X, index=months, columns=names), pd.Series(y.reshape(-1, 3).sum(axis=1), index=quarters), dy


def _dfm_pair(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """pymetrix's and DynamicFactorMQ's monthly changes of y, and the truth."""
    from statsmodels.tsa.statespace.dynamic_factor_mq import DynamicFactorMQ

    X, Yq, dy = _economy(seed)
    fit = AnnualTargetDFM(["y"], list(X.columns), form="differences", errors="ar1", conversion="sum").fit(
        Dataset.from_frame(pd.DataFrame({"y": Yq})), Dataset.from_frame(X))
    ours = np.diff(fit.series["y"].to_numpy())
    # DynamicFactorMQ: the quarterly change of the quarterly sums is exactly the 1-2-3-2-1 sum of the monthly changes
    monthly = X.set_axis(X.index.to_timestamp(how="end").normalize())
    quarterly = pd.DataFrame({"dY": Yq.diff().to_numpy()}, index=Yq.index.to_timestamp(how="end").normalize())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = DynamicFactorMQ(monthly, endog_quarterly=quarterly, factors=1, factor_orders=1, idiosyncratic_ar1=True)
        res = model.fit(disp=False, maxiter=2000, tolerance=1e-8)
    S, names = res.smoothed_state, model.state_names
    mean, sd = model._endog_mean["dY"], model._endog_std["dY"]
    theirs = sd * (res.params["loading.0->dY"] * S[names.index("0")] + S[names.index("eps_Q.dY")]) + mean / 9
    return ours, theirs[1:], dy[1:]


@pytest.mark.slow  # 8 panels, each fitted by finite-difference L-BFGS-B over the univariate filter: over a minute
@pytest.mark.reference("pymetrix_mixedfreq.AnnualTargetDFM", ref="statsmodels DynamicFactorMQ (EM)",
                       what="monthly changes of a quarterly flow target from 6 monthly indicators, 8 simulated panels",
                       tol="median correlation 0.99; where they differ, pymetrix's error at the truth not 5% worse")
def test_dfm_against_statsmodels_dynamic_factor_mq():
    """The two estimators are not the same (principal components then maximum likelihood of the target's loading,
    against EM for everything), so this is agreement, not identity. On most panels they agree closely; on a few
    DynamicFactorMQ's EM drives the target's own AR(1) strongly negative (the truth is 0.3), and its monthly path is
    then the one further from the truth."""
    corr, ok = [], []
    for seed in range(8):
        ours, theirs, truth = _dfm_pair(seed)
        corr.append(np.corrcoef(ours, theirs)[0, 1])
        err_ours, err_theirs = (np.sqrt(np.mean((e - truth) ** 2)) for e in (ours, theirs))
        ok.append(err_ours <= 1.05 * err_theirs)
    assert np.median(corr) > 0.99, corr
    assert min(corr) > 0.8, corr
    assert all(ok), corr
