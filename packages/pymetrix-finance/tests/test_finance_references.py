"""The finance plugin's estimators against outside references, through their public functions: option prices and
Greeks against Hull's worked examples; the HAR model and the factor model against statsmodels OLS with Newey-West
standard errors; the GRS test against its closed form."""

import numpy as np
import pandas as pd
import pytest

import pymetrix as pm
from pymetrix_finance import factor_model, har, option_price, realized_measures

sm = pytest.importorskip("statsmodels.api")


@pytest.mark.reference("pymetrix_finance.option_price", ref="published (Hull, Options, Futures, and Other Derivatives: "
                       "the Black-Scholes example S 42, K 40, r 10%, sigma 20%, six months; the chapter on the Greek "
                       "letters, a 20-week call S 49, K 50, r 5%, sigma 20%; the binomial-tree example, an American put "
                       "S = K = 50, r 10%, sigma 40%, five months, five steps)", what="call and put prices, delta, gamma, "
                       "vega, theta (a year), rho, the American put", tol="half the last digit published")
def test_option_prices_and_greeks_are_hulls():
    assert option_price(42, 40, 0.5, 0.1, 0.2).price == pytest.approx(4.76, abs=0.005)
    assert option_price(42, 40, 0.5, 0.1, 0.2, kind="put").price == pytest.approx(0.81, abs=0.005)
    call = option_price(49, 50, 20 / 52, 0.05, 0.2)
    assert call.price == pytest.approx(2.40, abs=0.005)
    published = {"delta": (0.522, 0.0005), "gamma": (0.066, 0.0005), "vega": (12.1, 0.05), "theta": (-4.31, 0.005),
                 "rho": (8.91, 0.005)}
    for greek, (value, half) in published.items():
        assert call.values[greek] == pytest.approx(value, abs=half), greek
    assert option_price(50, 50, 5 / 12, 0.1, 0.4, kind="put", american=True, steps=5).price == pytest.approx(4.49, abs=0.005)


def _intraday(days=400, n=78, seed=7):
    rng = np.random.default_rng(seed)
    lv = np.zeros(days)
    lv[0] = np.log(1e-4)
    for t in range(1, days):
        lv[t] = 0.05 * np.log(1e-4) + 0.95 * lv[t - 1] + rng.normal(0, 0.2)
    r = rng.normal(0, 1, (days, n)) * np.sqrt(np.exp(lv)[:, None] / n)
    start = pd.bdate_range("2020-01-02", periods=days)
    idx = pd.PeriodIndex([pd.Period(d + pd.Timedelta(minutes=570 + 5 * j), "5min") for d in start for j in range(n)], name="time")
    return pm.Dataset.from_frame(pd.DataFrame({"r": r.ravel()}, index=idx))


def _newey_west_lags(n):
    return int(np.floor(4 * (n / 100) ** (2 / 9)))


@pytest.mark.reference("pymetrix_finance.har", ref="statsmodels OLS, cov_type HAC (Newey-West, floor(4 (T/100)^(2/9)) lags, "
                       "use_correction)", what="coefficients and standard errors", tol="1e-8")
def test_har_is_statsmodels_ols_with_newey_west_errors():
    daily = realized_measures(_intraday(), "r")
    fit = har(daily, series="rv")
    rv = daily["rv"].to_numpy()
    X = np.column_stack([np.ones(len(rv)), rv, pd.Series(rv).rolling(5).mean(), pd.Series(rv).rolling(22).mean()])[21:-1]
    y = rv[22:]
    lags = _newey_west_lags(len(y))
    ref = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": True})
    np.testing.assert_allclose(fit.params.to_numpy(), ref.params, rtol=1e-8)
    np.testing.assert_allclose(fit.fit.params.se, ref.bse, rtol=1e-8)
    assert fit.fit.stats["hac_lags"] == lags


@pytest.mark.reference("pymetrix_finance.factor_model", ref="statsmodels OLS, cov_type HAC (Newey-West, floor(4 (T/100)^(2/9)) "
                       "lags, use_correction); the GRS statistic's closed form, (T - N - L) / N a' S^-1 a / (1 + m' W^-1 m) "
                       "with S and W the residuals' and factors' maximum-likelihood covariances, against F(N, T - N - L)",
                       what="alphas, betas, their standard errors; the GRS statistic and p-value", tol="1e-10")
def test_the_factor_model_is_statsmodels_ols_and_the_grs_formula():
    from scipy import stats

    rng = np.random.default_rng(2)
    T, assets = 240, ["a0", "a1", "a2"]
    index = pd.period_range("2000-01", periods=T, freq="M", name="time")
    F = pd.DataFrame(rng.normal(0.5, 4, (T, 2)), columns=["mkt", "smb"], index=index)
    rf = pd.Series(0.2 + rng.normal(0, 0.01, T), index=index, name="rf")
    R = pd.DataFrame({a: rf + 0.1 * j + F.to_numpy() @ [1 + 0.1 * j, 0.3 * j - 0.2] + rng.normal(0, 2, T)
                      for j, a in enumerate(assets)}, index=index)
    model = factor_model(pm.as_dataset(pd.concat([R, F, rf], axis=1)), assets, ["mkt", "smb"], rf="rf")
    X = sm.add_constant(F)
    alphas, resid = [], []
    for a in assets:
        ref = sm.OLS(R[a] - rf, X).fit(cov_type="HAC", cov_kwds={"maxlags": _newey_west_lags(T), "use_correction": True})
        np.testing.assert_allclose(model.fits[a].params.values, ref.params.to_numpy(), rtol=1e-10)
        np.testing.assert_allclose(model.fits[a].params.se, ref.bse.to_numpy(), rtol=1e-10)
        alphas.append(ref.params["const"])
        resid.append(ref.resid.to_numpy())
    a, E, N, L = np.array(alphas), np.column_stack(resid), len(assets), 2
    S, W, m = E.T @ E / T, np.cov(F.to_numpy().T, ddof=0), F.mean().to_numpy()
    grs = (T - N - L) / N * a @ np.linalg.solve(S, a) / (1 + m @ np.linalg.solve(W, m))
    statistic, p_value, df1, df2 = model.test
    assert (df1, df2) == (N, T - N - L)
    assert statistic == pytest.approx(grs, rel=1e-10) and p_value == pytest.approx(stats.f.sf(grs, N, T - N - L), rel=1e-10)
