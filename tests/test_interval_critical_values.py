"""``params.interval``'s critical value follows the summary's p-values: Student's t on the residual degrees of freedom
where the summary uses t (least squares, quantile regression, MIDAS), the normal where it uses the normal (Logit).

Checks: statsmodels' ``conf_int`` for OLS, QuantReg and Logit (independent); MIDAS by hand from its summary's own
degrees of freedom; and the summary's p-value recomputed from the interval's critical value."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats

import pymetrix as pm


@pytest.fixture(scope="module")
def cross_section():
    rng = np.random.default_rng(3)
    n = 40  # small, so that t and the normal differ visibly
    x = rng.normal(size=n)
    y = 1 + 0.5 * x + rng.standard_t(5, size=n)
    b = (y + rng.normal(size=n) > 1).astype(float)
    frame = pd.DataFrame({"i": range(n), "x": x, "y": y, "b": b})
    return pm.Dataset.from_frame(frame, entity="i"), sm.add_constant(x), y, b


def _check(fit, reference: np.ndarray) -> None:
    interval = fit.params.interval(0.05)
    np.testing.assert_allclose(interval.to_numpy(float), reference, rtol=1e-7)


@pytest.mark.reference("OLS", "Quantile", "Logit", ref="statsmodels OLS conf_int, QuantReg conf_int, Logit conf_int",
                       what="params.interval, 95% and 90% intervals: t on df_resid for OLS and quantile regression, normal for Logit",
                       tol="1e-7")
def test_intervals_match_statsmodels_conf_int(cross_section):
    data, X, y, b = cross_section
    ols = pm.Equation("y ~ x").fit(data)
    _check(ols, np.asarray(sm.OLS(y, X).fit().conf_int(0.05)))
    np.testing.assert_allclose(ols.params.interval(0.1).to_numpy(float), np.asarray(sm.OLS(y, X).fit().conf_int(0.1)), rtol=1e-10)
    quantile = pm.Equation("y ~ x").fit(data, method=pm.Quantile(q=0.5))
    ref = sm.QuantReg(y, X).fit(q=0.5)
    np.testing.assert_allclose(quantile.params.se, ref.bse, rtol=1e-6)
    t = stats.t.ppf(0.975, ref.df_resid)
    np.testing.assert_allclose(quantile.params.interval(0.05).to_numpy(float),
                               np.column_stack([quantile.params.values - t * quantile.params.se,
                                                quantile.params.values + t * quantile.params.se]), rtol=1e-12)
    np.testing.assert_allclose(quantile.params.interval(0.05).to_numpy(float), np.asarray(ref.conf_int(0.05)), rtol=1e-6)
    logit = pm.Equation("b ~ x", family=pm.Logit()).fit(data, method=pm.ML())
    _check(logit, np.asarray(sm.Logit(b, X).fit(disp=0).conf_int(0.05)))


@pytest.mark.parametrize("which", ["ols", "quantile", "logit"])
def test_the_interval_and_the_summary_use_one_distribution(cross_section, which):
    """The p-value the summary prints is the one whose interval just reaches zero."""
    data, *_ = cross_section
    if which == "logit":
        fit = pm.Equation("b ~ x", family=pm.Logit()).fit(data, method=pm.ML())
    else:
        fit = pm.Equation("y ~ x").fit(data, method=pm.OLS() if which == "ols" else pm.Quantile(q=0.5))
    p = fit.summary().to_frame().iloc[:, 3].to_numpy(float)
    for i in range(len(fit.params)):
        bounds = fit.params.interval(p[i]).iloc[i].to_numpy(float)
        assert min(abs(bounds)) == pytest.approx(0, abs=1e-8)


def test_midas_intervals_use_t_on_its_residual_degrees_of_freedom():
    rng = np.random.default_rng(1)
    months = pd.period_range("2010-01", "2019-12", freq="M", name="time")
    quarters = pd.period_range("2010Q1", "2019Q4", freq="Q", name="time")
    ip = rng.normal(size=len(months))
    gdp = 1 + 2 * pd.Series(ip, index=months).groupby(months.asfreq("Q")).mean().to_numpy() + rng.normal(0, 0.3, len(quarters))
    low = pm.Dataset.from_frame(pd.DataFrame({"gdp": gdp}, index=quarters))
    high = pm.Dataset.from_frame(pd.DataFrame({"ip": ip}, index=months))
    fit = pm.MIDAS("gdp ~ ip", lags=3, weights="unrestricted").fit(low, high)
    t = stats.t.ppf(0.975, fit.stats["df_resid"])
    p = fit.params
    np.testing.assert_allclose(p.interval(0.05).to_numpy(float),
                               np.column_stack([p.values - t * p.se, p.values + t * p.se]), rtol=1e-12)
