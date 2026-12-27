"""Nowcast densities (standard errors, intervals and scores) for the factor model, bridge equations and MIDAS; block
factors and the full sample in the factor model.

Independent checks: the factor model's variance is statsmodels' own (DynamicFactorMQ fitted directly); the bridge's
standard error is statsmodels OLS ``get_prediction`` on the quarterly means when no month is filled, and with months
filled its interval covers the outcome as often as it says, by simulation; U-MIDAS is least squares by hand (OLS
``get_prediction``); blocks and the full sample are DynamicFactorMQ called directly with the same structure and data.
"""

import numpy as np
import pandas as pd
import pytest

from pymetrix import Bridge, Dataset, DynamicFactor, NowcastDensity
from pymetrix.errors import PyMetrixError
from pymetrix.stats.density import crps_normal, log_score_normal, pit_normal

pytestmark = pytest.mark.filterwarnings("ignore:EM reached maximum number of iterations")

NAMES = ["gr", "gip", "gemp", "pmi"]
BLOCKS = {"gr": ["Global", "Real"], "gip": ["Global", "Real"], "gemp": ["Global", "Real"], "pmi": ["Global", "Soft"],
          "gy": ["Global", "Real"]}


@pytest.fixture(scope="module")
def growth():
    quarterly = Dataset.example("sample_macro").with_series(gy="400*dlog(y)")
    monthly = Dataset.example("sample_monthly").with_series(gr="1200*dlog(retail)", gip="1200*dlog(ip)", gemp="1200*dlog(emp)")
    return quarterly, monthly


@pytest.fixture(scope="module")
def dfm(growth):
    quarterly, monthly = growth
    return DynamicFactor(monthly=NAMES, quarterly=["gy"]).fit(quarterly, monthly.as_of("2025-02-15"))


def _em_then_ml(model, maxiter):
    """What DynamicFactor does by default: EM from statsmodels' start (each step from the stationary state), then the
    likelihood maximised by L-BFGS from EM's estimates."""
    em = model.fit(disp=False, maxiter=maxiter, em_initialization=False)
    return model.fit(start_params=em.params, method="lbfgs", maxiter=1000, disp=False)


# -- the factor model ------------------------------------------------------------------------------------------------


def test_the_factor_models_variance_is_statsmodels(growth, dfm):
    from statsmodels.tsa.statespace.dynamic_factor_mq import DynamicFactorMQ

    quarterly, monthly = growth
    month = monthly.as_of("2025-02-15").frame[NAMES].loc["2000-02":]
    direct = _em_then_ml(DynamicFactorMQ(month, endog_quarterly=quarterly.frame[["gy"]], factors=1, factor_orders=2,
                                         idiosyncratic_ar1=True), 500)
    pred = direct.get_prediction(end="2025-03", information_set="smoothed")
    variance = np.asarray(pred.var_pred_mean)[:, 4, 4]
    density = dfm.nowcast_density("gy")
    assert list(density.forecast.index.astype(str)) == ["2025Q1"]
    assert density.forecast.equals(dfm.nowcast("gy").rename("gy"))  # the point nowcast unchanged
    assert density.se.iloc[0] ** 2 == pytest.approx(variance[-1], rel=1e-10, abs=1e-10)
    assert density.forecast.iloc[0] == pytest.approx(float(pred.predicted_mean["gy"].iloc[-1]), rel=1e-10)
    lower, upper = pred.conf_int(alpha=0.1).iloc[-1][["lower gy", "upper gy"]]
    assert (density.lower.iloc[0], density.upper.iloc[0]) == (pytest.approx(lower, rel=1e-9), pytest.approx(upper, rel=1e-9))
    monthly_density = dfm.nowcast_density("pmi")  # a monthly series: the months after its last figure
    assert list(monthly_density.forecast.index.astype(str)) == ["2025-02", "2025-03"]
    assert (monthly_density.se > 0).all() and monthly_density.se.is_monotonic_increasing


# -- bridge equations ------------------------------------------------------------------------------------------------


@pytest.mark.reference("Bridge", ref="statsmodels OLS", what="standard errors", tol="1e-10")
def test_the_bridges_standard_error_is_ols_with_nothing_filled(growth):
    import statsmodels.api as sm

    quarterly, monthly = growth
    q = quarterly.select(span=("2000Q1", "2024Q3"))  # GDP to 2024Q3; every month of 2024Q4 is out
    m = monthly.select(span=("2000-01", "2024-12"))
    bridge = Bridge("gy ~ gr + pmi").fit(q, m)
    density = bridge.nowcast_density(q, m)
    means = m.frame[["gr", "pmi"]].groupby(m.frame.index.asfreq("Q")).mean()
    both = pd.concat([q.frame[["gy"]], means], axis=1)
    sample = both.dropna()
    ols = sm.OLS(sample["gy"], sm.add_constant(sample[["gr", "pmi"]])).fit()
    pred = ols.get_prediction(np.r_[1.0, means.loc["2024Q4"].to_numpy()][None, :])
    assert list(density.forecast.index.astype(str)) == ["2024Q4"] and "no months filled" in density.source
    assert density.forecast.iloc[0] == pytest.approx(pred.predicted_mean[0], rel=1e-10)
    assert density.se.iloc[0] == pytest.approx(pred.se_obs[0], rel=1e-10)
    assert density.forecast.iloc[0] == pytest.approx(bridge.nowcast(q, m).iloc[0], rel=1e-12)


def _ar1_panel(rng, months, rho=(0.6, 0.3), corr=0.5):
    shocks = rng.multivariate_normal([0, 0], [[1, corr], [corr, 1]], size=len(months))
    x = np.zeros((len(months), 2))
    for t in range(1, len(months)):
        x[t] = np.asarray(rho) * x[t - 1] + shocks[t]
    return x


def test_the_bridges_interval_covers_with_months_filled():
    """y = 1 + 2 mean(x1) - mean(x2) + e, with x1 and x2 AR(1) with correlated shocks; the last quarter is nowcast
    with x1 known for its first month and x2 for two. Outcomes drawn from the true process given the data: the 90%
    interval covers about 90% of them (the AR(2) fill and the estimated coefficients are close to the truth on 600
    months), and the standard error is the outcomes' spread."""
    rng = np.random.default_rng(7)
    months = pd.period_range("1975-01", periods=600, freq="M", name="time")
    x = _ar1_panel(rng, months)
    quarters = months.asfreq("Q").unique()
    means = pd.DataFrame(x, index=months).groupby(months.asfreq("Q")).mean().to_numpy()
    y = 1 + 2 * means[:, 0] - means[:, 1] + rng.normal(0, 0.5, len(quarters))
    low = Dataset.from_frame(pd.DataFrame({"y": y[:-1]}, index=quarters[:-1].rename("time")))
    frame = pd.DataFrame(x, index=months, columns=["x1", "x2"])
    frame.iloc[-2:, 0] = np.nan  # x1: two months to fill
    frame.iloc[-1:, 1] = np.nan  # x2: one
    high = Dataset.from_frame(frame)
    bridge = Bridge("y ~ x1 + x2").fit(low, high)
    density = bridge.nowcast_density(low, high)
    assert "3 missing indicator month(s)" in density.source
    assert density.se.iloc[0] > bridge.equation.forecast(bridge.spec._quarterly(low, high, months[-1]), (str(quarters[-1]),) * 2)["se"].iloc[0]
    draws = 20000
    e = rng.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], size=(draws, 2))
    x1 = np.empty((draws, 2))
    x1[:, 0] = 0.6 * x[-3, 0] + e[:, 0, 0]
    x1[:, 1] = 0.6 * x1[:, 0] + e[:, 1, 0]
    x2 = 0.3 * x[-2, 1] + e[:, 1, 1]
    outcome = 1 + 2 * (x[-3, 0] + x1.sum(axis=1)) / 3 - (x[-3, 1] + x[-2, 1] + x2) / 3 + rng.normal(0, 0.5, draws)
    lower, upper = density.lower.iloc[0], density.upper.iloc[0]
    coverage = np.mean((outcome >= lower) & (outcome <= upper))
    assert abs(coverage - 0.9) < 0.03, coverage
    assert density.se.iloc[0] == pytest.approx(np.std(outcome - density.forecast.iloc[0]), rel=0.08)


# -- MIDAS -----------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def mixed():
    rng = np.random.default_rng(1)
    months = pd.period_range("2000-01", "2024-12", freq="M", name="time")
    ip = np.zeros(len(months))
    for t in range(1, len(months)):
        ip[t] = 0.5 * ip[t - 1] + rng.normal()
    quarters = pd.period_range("2000Q1", "2024Q3", freq="Q", name="time")
    x = pd.Series(ip, index=months)
    gdp = [1 + 0.4 * sum(x.get(q.asfreq("M", how="end") - j, np.nan) for j in range(6)) + rng.normal(0, 0.3) for q in quarters]
    return Dataset.from_frame(pd.DataFrame({"gdp": gdp}, index=quarters)), Dataset.from_frame(pd.DataFrame({"ip": ip}, index=months))


def test_u_midas_standard_errors_are_least_squares(mixed):
    import statsmodels.api as sm

    from pymetrix import MIDAS

    low, high = mixed
    fit = MIDAS("gdp ~ ip", lags=6, weights="unrestricted").fit(low, high)
    density = fit.nowcast_density(low, high)
    periods = pd.period_range("2000Q1", "2024Q4", freq="Q")
    _, X = fit.spec.design(low, high, periods)
    y = low["gdp"].reindex(periods).to_numpy()
    Z = sm.add_constant(X["ip"])
    ok = np.isfinite(y) & np.isfinite(Z).all(axis=1)
    pred = sm.OLS(y[ok], Z[ok]).fit().get_prediction(Z[np.isfinite(Z).all(axis=1)])
    np.testing.assert_allclose(density.forecast.to_numpy(), pred.predicted_mean, rtol=1e-10)
    np.testing.assert_allclose(density.se.to_numpy(), pred.se_obs, rtol=1e-10)
    assert density.forecast.equals(fit.nowcast(low, high)) and str(density.forecast.index[-1]) == "2024Q4"


def test_parametric_and_autoregressive_midas_bands(mixed):
    from pymetrix import MIDAS

    low, high = mixed
    for weights in ("exp_almon", "beta"):
        fit = MIDAS("gdp ~ ip", lags=6, weights=weights).fit(low, high)
        density = fit.nowcast_density(low, high)
        assert np.isfinite(density.se).all() and (density.se >= fit.stats["se_regression"]).all()
        assert density.forecast.equals(fit.nowcast(low, high))
    fit = MIDAS("gdp ~ ip", lags=6, weights="unrestricted", ar=1, high_lag=3).fit(low, high)
    density = fit.nowcast_density(low, high)
    assert density.forecast.equals(fit.nowcast(low, high))
    # 2025Q1 rests on the nowcast of 2024Q4 (no GDP figure): its shock comes through the AR coefficient too
    phi = fit.params["gdp[-1]"]
    s2 = fit.stats["se_regression"] ** 2
    assert density.se["2025Q1"] ** 2 > s2 * (1 + phi**2) and density.se["2024Q3"] ** 2 < s2 * (1 + phi**2)


# -- the density's scores ------------------------------------------------------------------------------------------


def test_scores_against_an_outturn():
    index = pd.PeriodIndex(["2025Q1", "2025Q2"], freq="Q")
    density = NowcastDensity("gy", pd.Series([2.0, 1.0], index=index), pd.Series([1.5, 2.5], index=index), 0.8)
    outturn = pd.Series({"2025Q1": 3.1})  # periods as text are read as the nowcast's periods; 2025Q2 not out yet
    assert density.log_score(outturn).iloc[0] == pytest.approx(log_score_normal(3.1, 2.0, 1.5))
    assert density.crps(outturn).iloc[0] == pytest.approx(crps_normal(3.1, 2.0, 1.5))
    assert density.pit(outturn).iloc[0] == pytest.approx(pit_normal(3.1, 2.0, 1.5))
    scores = density.scores({"2025Q1": 3.1, "2025Q2": 0.0})
    assert list(scores.columns) == ["outturn", "error", "log score", "CRPS", "PIT"] and len(scores) == 2
    frame = density.to_frame()
    assert list(frame.columns) == ["forecast", "se", "lower", "upper"]
    assert frame["upper"].iloc[0] == pytest.approx(2.0 + 1.5 * 1.2815515655446004)
    assert density.interval(0.5)["lower"].iloc[1] == pytest.approx(1.0 - 2.5 * 0.6744897501960817)
    one = NowcastDensity("gy", pd.Series([2.0], index=index[:1]), pd.Series([1.5], index=index[:1]))
    assert one.crps(3.1).iloc[0] == pytest.approx(crps_normal(3.1, 2.0, 1.5))
    with pytest.raises(PyMetrixError, match="several periods"):
        density.crps(3.1)
    with pytest.raises(PyMetrixError, match="no outturn"):
        density.crps(pd.Series({"2024Q1": 1.0}))
    with pytest.raises(PyMetrixError, match="coverage is a probability"):
        NowcastDensity("gy", one.forecast, one.se, 90)
    assert "90% interval" in str(one.summary()) and "lower 90%" in str(one.summary())


# -- block factors and the full sample -----------------------------------------------------------------------------


def _short(growth):
    quarterly, monthly = growth
    return quarterly.select(span=("2010Q1", "2024Q4")), monthly.as_of("2025-02-15").select(span=("2010-01", "2025-03"))


def test_block_factors_are_statsmodels(growth):
    from statsmodels.tsa.statespace.dynamic_factor_mq import DynamicFactorMQ

    quarterly, monthly = _short(growth)
    fit = DynamicFactor(monthly=NAMES, quarterly=["gy"], factors=BLOCKS, max_iter=60).fit(quarterly, monthly)
    direct = _em_then_ml(DynamicFactorMQ(monthly.frame[NAMES].loc["2010-01":], endog_quarterly=quarterly.frame[["gy"]].loc["2010Q1":],
                                         factors=BLOCKS, factor_orders=2, idiosyncratic_ar1=True), 60)
    np.testing.assert_allclose(fit.result.params.to_numpy(), direct.params.to_numpy(), rtol=1e-8)
    assert fit.result.llf == pytest.approx(direct.llf, rel=1e-10)
    assert list(fit.factors.columns) == ["Global", "Real", "Soft"] == list(direct.model.factor_names)
    assert np.isnan(fit.loadings.loc["pmi", "Real"]) and np.isnan(fit.loadings.loc["gr", "Soft"])
    assert fit.spec.blocks == {"Global": [*NAMES, "gy"], "Real": ["gr", "gip", "gemp", "gy"], "Soft": ["pmi"]}
    pred = direct.get_prediction(end="2025-03", information_set="smoothed")
    density = fit.nowcast_density("gy")
    assert density.forecast.iloc[0] == pytest.approx(float(pred.predicted_mean["gy"].iloc[-1]), rel=1e-8)
    assert density.se.iloc[0] ** 2 == pytest.approx(np.asarray(pred.var_pred_mean)[-1, 4, 4], rel=1e-8)
    assert "factor blocks Global (all series); Real (gr, gip, gemp, gy); Soft (pmi)" in str(fit.summary())


def test_block_structures_that_are_not_allowed():
    with pytest.raises(PyMetrixError, match="at least one factor block: pmi"):
        DynamicFactor(monthly=["gr", "pmi"], factors={"gr": ["Global"]})
    with pytest.raises(PyMetrixError, match="not among the model's series"):
        DynamicFactor(monthly=["gr"], factors={"gr": ["Global"], "gy": ["Global"]})
    with pytest.raises(PyMetrixError, match="number of factors"):
        DynamicFactor(monthly=["gr"], factors=0)
    assert DynamicFactor(monthly=["gr", "pmi"], factors={"gr": "Global", "pmi": ("Global", "Soft")}).factors == \
        {"gr": ["Global"], "pmi": ["Global", "Soft"]}


def test_the_full_sample_is_statsmodels_on_the_uncut_data(growth):
    from statsmodels.tsa.statespace.dynamic_factor_mq import DynamicFactorMQ

    quarterly, monthly = _short(growth)
    frame = monthly.frame.copy()
    frame.loc[:"2014-12", "gemp"] = np.nan  # a series that starts five years later
    late = Dataset.from_frame(frame)
    full = DynamicFactor(monthly=NAMES, quarterly=["gy"], max_iter=60, full_sample=True).fit(quarterly, late)
    direct = _em_then_ml(DynamicFactorMQ(frame[NAMES].loc["2010-01":], endog_quarterly=quarterly.frame[["gy"]].loc["2010Q1":],
                                         factors=1, factor_orders=2, idiosyncratic_ar1=True), 60)
    np.testing.assert_allclose(full.result.params.to_numpy(), direct.params.to_numpy(), rtol=1e-8)
    assert full.provenance.sample == ("2010-01", "2025-03") and full.provenance.spec["full_sample"] is True
    assert full.nowcast("gy").iloc[0] == pytest.approx(float(direct.get_prediction(end="2025-03").predicted_mean["gy"].iloc[-1]), rel=1e-8)
    cut = DynamicFactor(monthly=NAMES, quarterly=["gy"], max_iter=60).fit(quarterly, late)  # the default: from 2015
    direct_cut = _em_then_ml(DynamicFactorMQ(frame[NAMES].loc["2015-01":], endog_quarterly=quarterly.frame[["gy"]].loc["2015Q1":],
                                             factors=1, factor_orders=2, idiosyncratic_ar1=True), 60)
    np.testing.assert_allclose(cut.result.params.to_numpy(), direct_cut.params.to_numpy(), rtol=1e-8)
    assert cut.provenance.sample[0] == "2015-01" and "full_sample" not in cut.provenance.spec
    assert "Full sample" in str(full.summary()) and "Full sample" not in str(cut.summary())


# -- the dialog and the views --------------------------------------------------------------------------------------


def test_the_dialogs_blocks_and_full_sample(growth, tmp_path):
    from pymetrix.commands import FitDynamicFactor, Session
    from pymetrix.forms import form_spec
    from pymetrix.testing import check_project
    from pymetrix.views import titles

    quarterly, monthly = _short(growth)
    s = Session()
    s.objects["quarterly"], s.objects["monthly"] = quarterly, monthly
    text = "Global: gr, gip, gemp, pmi, gy; Real: gr, gip, gemp, gy; Soft: pmi"
    cmd = FitDynamicFactor("gr, gip, gemp, pmi", high="monthly", quarterly="gy", low="quarterly", blocks=text, full_sample=True)
    assert cmd._spec().factors == BLOCKS and cmd._spec().full_sample
    labels = {spec.name: spec for spec in form_spec(FitDynamicFactor)}
    assert labels["blocks"].label == "Factor blocks" and not labels["blocks"].advanced
    assert labels["full_sample"].label == "Keep each series' full history" and labels["full_sample"].advanced
    assert FitDynamicFactor("gr, pmi", high="monthly", blocks="Global: gr").validate(s) == ["put every series in at least one factor block: pmi in none"]
    assert FitDynamicFactor("gr, pmi", high="monthly", blocks="Global gr, pmi").validate(s)[0].startswith("write each factor block as name: series")
    assert FitDynamicFactor("gr, pmi", high="monthly", blocks="Global: gr, pmi, ip").validate(s) == ["block Global: ip is not one of the model's series"]
    assert FitDynamicFactor("gr, pmi", high="monthly").validate(s) == []
    check_project(s, FitDynamicFactor("gr, pmi", high="monthly", quarterly="gy", low="quarterly",
                                      blocks="Global: gr, pmi, gy; Soft: pmi", full_sample=True), tmp_path)
    assert "factors={'gr': ['Global'], 'pmi': ['Global', 'Soft'], 'gy': ['Global']}" in s.script() and "full_sample=True" in s.script()
    density = s["dfm"].nowcast_density("gy")
    assert titles(density)[0] == "Nowcast" and isinstance(density, NowcastDensity)
