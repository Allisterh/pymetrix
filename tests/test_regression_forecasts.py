"""Forecasts from regressions: dynamic forecasts' standard errors (analytic where the equation is linear in the
target's lags, simulated otherwise) and prediction with C() and fe() terms (estimation.forecast_paths)."""

import time

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, Equation, backtest
from pymetrix.errors import PyMetrixError, SpecificationError

sm = pytest.importorskip("statsmodels.api")


def _ar2(seed=3, n=200, extra=8):
    rng = np.random.default_rng(seed)
    y = np.zeros(n + extra)
    for t in range(2, n):
        y[t] = 1.0 + 0.5 * y[t - 1] + 0.3 * y[t - 2] + rng.normal()
    y[n:] = np.nan
    idx = pd.period_range("1960Q1", periods=n + extra, freq="Q")
    return Dataset.from_frame(pd.DataFrame({"y": y}, index=idx)), y[:n], idx


def test_dynamic_ar_forecast_matches_statsmodels_autoreg():
    from statsmodels.tsa.ar_model import AutoReg

    data, y, idx = _ar2()
    n = len(y)
    fit = Equation("y ~ y[-1] + y[-2]").fit(data, span=(str(idx[2]), str(idx[n - 1])))
    span = (str(idx[n]), str(idx[n + 7]))
    fc = fit.forecast(data, span, dynamic=True, coefficients=False).frame
    pr = AutoReg(y, lags=2, trend="c").fit().get_prediction(start=n, end=n + 7)
    nobs, k = n - 2, 3
    scale = np.sqrt((nobs - k) / nobs)  # pymetrix's s^2 is SSR / (n - k), AutoReg's SSR / n
    np.testing.assert_allclose(fc["forecast"], pr.predicted_mean, rtol=0, atol=1e-10)
    np.testing.assert_allclose(fc["se"] * scale, pr.se_mean, rtol=1e-10)
    full = fit.forecast(data, span, dynamic=True).frame  # the default adds the coefficients' uncertainty
    assert (full["se"] > fc["se"]).all() and np.allclose(full["forecast"], fc["forecast"])
    assert fit.forecast(data, span, dynamic=True, uncertainty="analytic").frame.equals(full)


def test_one_step_dynamic_se_is_the_static_one_and_delta_method_matches_numerical_derivatives():
    data, y, idx = _ar2(seed=5, n=120)
    n = len(y)
    fit = Equation("y ~ y[-1] + y[-2]").fit(data, span=(str(idx[2]), str(idx[n - 1])))
    span = (str(idx[n]), str(idx[n + 3]))
    dyn = fit.forecast(data, span, dynamic=True).frame
    static = fit.forecast(data, (str(idx[n]), str(idx[n])), dynamic=False).frame
    assert dyn["se"].iloc[0] == pytest.approx(static["se"].iloc[0], rel=1e-12)
    # the delta method's part: g' V g, with g the derivative of the 4-step forecast, by finite differences
    beta = dict(fit.params.as_dict())

    def path(b):
        yy = list(y)
        for _ in range(4):
            yy.append(b["const"] + b["y[-1]"] * yy[-1] + b["y[-2]"] * yy[-2])
        return yy[-1]

    g = []
    for name in fit.params.names:
        up, down = dict(beta), dict(beta)
        up[name] += 1e-6
        down[name] -= 1e-6
        g.append((path(up) - path(down)) / 2e-6)
    g = np.array(g)
    shocks = fit.forecast(data, span, dynamic=True, coefficients=False).frame["se"].iloc[3]
    expected = np.sqrt(shocks**2 + g @ fit.params.cov @ g)
    assert dyn["se"].iloc[3] == pytest.approx(expected, rel=1e-6)


def test_simulated_standard_errors_agree_with_analytic_and_are_reproducible():
    data, y, idx = _ar2(seed=7, n=150)
    n = len(y)
    fit = Equation("y ~ y[-1] + y[-2]").fit(data, span=(str(idx[2]), str(idx[n - 1])))
    span = (str(idx[n]), str(idx[n + 5]))
    analytic = fit.forecast(data, span, dynamic=True).frame
    sim = fit.forecast(data, span, dynamic=True, uncertainty="simulation", draws=3000, seed=1).frame
    np.testing.assert_allclose(sim["forecast"], analytic["forecast"], atol=1e-8)
    np.testing.assert_allclose(sim["se"], analytic["se"], rtol=0.06)
    again = fit.forecast(data, span, dynamic=True, uncertainty="simulation", draws=3000, seed=1).frame
    assert sim.equals(again)
    boot = fit.forecast(data, span, dynamic=True, uncertainty="simulation", draws=3000, seed=1, errors="bootstrap").frame
    np.testing.assert_allclose(boot["se"], analytic["se"], rtol=0.1)
    assert (sim["lower"] < sim["forecast"]).all() and (sim["upper"] > sim["forecast"]).all()


def test_transformed_equations_are_simulated():
    macro = Dataset.example("sample_macro")
    fit = Equation("dlog(c) ~ dlog(y) + dlog(c)[-1]").fit(macro, span=("2000Q1", "2018Q4"))
    span = ("2019Q1", "2020Q4")
    fc = fit.forecast(macro, span, dynamic=True, seed=2, draws=500).frame
    assert np.allclose(fc["forecast"], fit.predict(macro, span, dynamic=True))  # the deterministic path, as before
    assert fc["se"].notna().all() and fc["se"].iloc[-1] > fc["se"].iloc[0]
    with pytest.raises(SpecificationError, match="linear in the target's lags"):
        fit.forecast(macro, span, dynamic=True, uncertainty="analytic")
    with pytest.raises(SpecificationError, match="uncertainty"):
        fit.forecast(macro, span, dynamic=True, uncertainty="exact")


@pytest.mark.parametrize("method", ["Ridge", "Lasso", "ElasticNet"])
def test_penalised_fits_with_a_transformed_left_hand_side_simulate_the_shocks_only(method):
    pytest.importorskip("sklearn")
    import warnings

    from pymetrix import ext
    from pymetrix.models import Model

    macro = Dataset.example("sample_macro")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = Equation("dlog(c) ~ dlog(c)[-1] + dlog(y)[-1]").fit(macro, span=("2000Q1", "2018Q4"), method=getattr(ext.sklearn, method)())
        assert fit.params.cov is None  # nothing to draw the coefficients from
        span = ("2019Q1", "2020Q4")
        fc = fit.forecast(macro, span, dynamic=True, seed=2, draws=300)
        frame = fc.frame
        assert np.allclose(frame["forecast"], fit.predict(macro, span, dynamic=True))
        shocks = Model([fit]).solve(macro, span=span, draws=300, seed=2, coefficients=False).simulation["c"]
        assert np.allclose(frame["se"], np.nanstd(shocks.to_numpy(float), axis=1, ddof=1))  # the same paths, shocks only
        assert fc.meta.extra["uncertainty"] == "shock uncertainty only"
        bt = backtest(fit, macro, ("2017Q1", "2019Q4"), horizon=2)  # raised "no coefficient covariance to draw from"
    assert bt.errors["error"].notna().all() and bt.errors["sd"].notna().all() and len(bt.errors) == 24


def test_static_forecasts_are_unchanged_by_default():
    macro = Dataset.example("sample_macro")
    fit = Equation("c ~ y + c[-1]").fit(macro, span=("2000Q1", "2018Q4"))
    fc = fit.forecast(macro, ("2019Q1", "2019Q4")).frame
    X = np.column_stack([np.ones(4), macro["y"]["2019Q1":"2019Q4"], macro["c"].shift(1)["2019Q1":"2019Q4"]])
    se = np.sqrt(fit.stats["se_regression"] ** 2 + np.einsum("ij,jk,ik->i", X, fit.params.cov, X))
    np.testing.assert_allclose(fc["se"], se)
    bare = fit.forecast(macro, ("2019Q1", "2019Q4"), coefficients=False).frame
    np.testing.assert_allclose(bare["se"], fit.stats["se_regression"])


def test_dynamic_forecast_past_the_end_of_the_data():
    data, y, idx = _ar2(seed=1, n=100, extra=0)
    fit = Equation("y ~ y[-1] + y[-2]").fit(data, span=(str(idx[2]), str(idx[-1])))
    fc = fit.forecast(data, (str(idx[-1] + 1), str(idx[-1] + 4)), dynamic=True).frame
    assert len(fc) == 4 and fc["se"].notna().all() and fc["se"].is_monotonic_increasing


def test_monte_carlo_coverage_of_analytic_and_simulated_intervals():
    """Over repeated samples the 90% intervals cover the outcome about 90% of the time (kept short: few replications,
    loose bounds)."""
    rng = np.random.default_rng(11)
    reps, n, h = 300, 80, 3
    idx = pd.period_range("1980Q1", periods=n + h, freq="Q")
    hits = {"analytic": [], "simulation": []}
    started = time.perf_counter()
    for r in range(reps):
        e = rng.normal(size=n + h + 50)
        y = np.zeros(n + h + 50)
        for t in range(1, len(y)):
            y[t] = 0.5 + 0.6 * y[t - 1] + e[t]
        y = y[50:]
        truth = y[n:].copy()
        known = y.copy()
        known[n:] = np.nan
        data = Dataset.from_frame(pd.DataFrame({"y": known}, index=idx))
        fit = Equation("y ~ y[-1]").fit(data, span=(str(idx[1]), str(idx[n - 1])))
        span = (str(idx[n]), str(idx[n + h - 1]))
        a = fit.forecast(data, span, dynamic=True, coverage=0.9).frame
        hits["analytic"].append((a["lower"].to_numpy() <= truth) & (truth <= a["upper"].to_numpy()))
        if r < 150:
            s = fit.forecast(data, span, dynamic=True, coverage=0.9, uncertainty="simulation", draws=200, seed=r).frame
            hits["simulation"].append((s["lower"].to_numpy() <= truth) & (truth <= s["upper"].to_numpy()))
    for kind, h_ in hits.items():
        rate = np.mean(h_)
        assert 0.85 <= rate <= 0.95, (kind, rate)
    assert time.perf_counter() - started < 120


# C() and fe()


def _cross_section(n=300, seed=0):
    rng = np.random.default_rng(seed)
    g = rng.choice(["a", "b", "c"], n)
    x = rng.normal(size=n)
    y = 1 + 0.5 * x + (g == "b") * 1.0 - (g == "c") * 0.7 + rng.normal(size=n)
    return pd.DataFrame({"y": y, "x": x, "g": g, "i": range(n)})


def test_categorical_prediction_matches_statsmodels_get_prediction():
    import statsmodels.formula.api as smf

    df = _cross_section()
    fit = Equation("y ~ x + C(g)").fit(Dataset.from_frame(df, entity="i"))
    assert fit.extra["levels"] == {"g": ["a", "b", "c"]}
    new = pd.DataFrame({"y": np.nan, "x": [0.1, -1.0, 2.0], "g": ["c", "a", "b"], "i": [1000, 1001, 1002]})
    fc = fit.forecast(Dataset.from_frame(new, entity="i"), None).frame
    p = smf.ols("y ~ x + C(g)", df).fit().get_prediction(new).summary_frame(alpha=0.05)
    np.testing.assert_allclose(fc["forecast"], p["mean"], atol=1e-12)
    np.testing.assert_allclose(fc["lower"], p["obs_ci_lower"], atol=1e-10)
    np.testing.assert_allclose(fc["upper"], p["obs_ci_upper"], atol=1e-10)
    pred = fit.predict(Dataset.from_frame(new, entity="i"))
    np.testing.assert_allclose(pred, p["mean"], atol=1e-12)
    # only one level present in the new rows: the other dummies are zero
    one = fit.predict(Dataset.from_frame(new.iloc[[1]], entity="i"))
    assert one.iloc[0] == pytest.approx(p["mean"].iloc[1])


def test_unseen_categorical_level_is_named():
    df = _cross_section()
    fit = Equation("y ~ x + C(g)").fit(Dataset.from_frame(df, entity="i"))
    new = Dataset.from_frame(pd.DataFrame({"y": [np.nan, np.nan], "x": [0.0, 1.0], "g": ["z", "a"], "i": [5, 6]}), entity="i")
    with pytest.raises(SpecificationError, match="C\\(g\\) has level z that the fit did not see") as info:
        fit.predict(new)
    assert isinstance(info.value, PyMetrixError)


def _panel(seed=1):
    rng = np.random.default_rng(seed)
    ids = np.repeat(np.arange(20), 15)
    years = np.tile(np.arange(2000, 2015), 20)
    a = rng.normal(size=20)
    x = rng.normal(size=300)
    y = a[ids] + 0.8 * x + rng.normal(size=300) * 0.5
    return pd.DataFrame({"id": ids, "year": years, "x": x, "y": y, "r": rng.choice(["n", "s"], 300)})


def test_fixed_effects_are_recovered_and_predicted():
    import statsmodels.formula.api as smf

    pf = _panel()
    data = Dataset.from_frame(pf, entity="id", time="year", freq="Y")
    fit = Equation("y ~ x + fe(id)").fit(data)
    pred = fit.predict(data)
    np.testing.assert_allclose(pred.reindex(fit.fitted.index), fit.fitted, atol=1e-10)
    lsdv = smf.ols("y ~ x + C(id)", pf).fit()
    np.testing.assert_allclose(pred.to_numpy(), lsdv.fittedvalues.to_numpy(), atol=1e-10)
    effects = fit.extra["fixed_effects"]["id"]
    assert effects.loc[3] - effects.loc[0] == pytest.approx(lsdv.params["C(id)[T.3]"], abs=1e-10)
    two = Equation("y ~ x + fe(id) + fe(r)").fit(data)
    np.testing.assert_allclose(two.predict(data).to_numpy(), smf.ols("y ~ x + C(id) + C(r)", pf).fit().fittedvalues.to_numpy(),
                               atol=1e-9)
    assert abs(two.extra["fixed_effects"]["r"].mean()) < 1e-12  # each but the first centred


def test_unseen_fixed_effect_level_is_missing_or_an_error():
    pf = _panel()
    data = Dataset.from_frame(pf[pf["id"] < 19], entity="id", time="year", freq="Y")
    fit = Equation("y ~ x + fe(id)").fit(data)
    everyone = Dataset.from_frame(pf, entity="id", time="year", freq="Y")
    pred = fit.predict(everyone)
    assert pred.xs(19, level="id").isna().all() and pred.xs(3, level="id").notna().all()
    fc = fit.forecast(everyone, None).frame
    assert fc.xs(19, level="id")["forecast"].isna().all()
    with pytest.raises(SpecificationError, match="fe\\(id\\) has level 19"):
        fit.predict(everyone, unseen="raise")
    with pytest.raises(SpecificationError, match="unseen"):
        fit.predict(everyone, unseen="drop")


def test_dynamic_forecast_with_seasonal_dummies_equals_explicit_dummies():
    rng = np.random.default_rng(4)
    n = 120
    idx = pd.period_range("1990Q1", periods=n + 6, freq="Q")
    q = np.asarray(idx.quarter)
    y = np.zeros(n + 6)
    for t in range(1, n):
        y[t] = 0.5 + 0.6 * y[t - 1] + 0.8 * (q[t] == 2) - 0.5 * (q[t] == 4) + rng.normal()
    y[n:] = np.nan
    frame = pd.DataFrame({"y": y, "q2": (q == 2) * 1.0, "q3": (q == 3) * 1.0, "q4": (q == 4) * 1.0}, index=idx)
    data = Dataset.from_frame(frame)
    est = (str(idx[1]), str(idx[n - 1]))
    span = (str(idx[n]), str(idx[n + 5]))
    by_c = Equation("y ~ y[-1] + C(quarter)").fit(data, span=est)
    by_hand = Equation("y ~ y[-1] + q2 + q3 + q4").fit(data, span=est)
    a = by_c.forecast(data, span, dynamic=True).frame
    b = by_hand.forecast(data, span, dynamic=True).frame
    np.testing.assert_allclose(a[["forecast", "se", "lower", "upper"]], b[["forecast", "se", "lower", "upper"]], rtol=1e-10)
    np.testing.assert_allclose(by_c.predict(data, span, dynamic=True), b["forecast"], rtol=1e-12)
    np.testing.assert_allclose(by_c.forecast(data, span).frame["forecast"].iloc[0], b["forecast"].iloc[0], rtol=1e-12)
    with pytest.raises(SpecificationError, match="C\\(\\) or fe\\(\\)"):
        by_c.forecast(data, span, dynamic=True, uncertainty="simulation")


def test_backtest_of_an_equation_with_categoricals():
    macro = Dataset.example("sample_macro")
    fit = Equation("c ~ c[-1] + y + C(quarter)").fit(macro)
    bt = backtest(fit, macro, ("2020Q1", "2020Q4"), horizon=2)
    assert bt.errors["density"].eq("normal").all() and bt.errors["crps"].notna().all()


def test_a_fit_without_stored_levels_says_to_estimate_again():
    from dataclasses import replace

    df = _cross_section()
    data = Dataset.from_frame(df, entity="i")
    fit = Equation("y ~ x + C(g)").fit(data)
    old = replace(fit, extra={k: v for k, v in fit.extra.items() if k != "levels"})
    with pytest.raises(SpecificationError, match="estimate the equation again"):
        old.predict(data)


def test_levels_survive_pickling():
    import pickle

    pf = _panel()
    data = Dataset.from_frame(pf, entity="id", time="year", freq="Y")
    fit = Equation("y ~ x + fe(id) + C(r)").fit(data)
    back = pickle.loads(pickle.dumps(fit))
    pd.testing.assert_series_equal(back.predict(data), fit.predict(data))


def test_the_forecast_dialog_passes_the_new_options_and_replays():
    from pymetrix.commands import Session
    from pymetrix.commands.builtin import Forecast

    s = Session()
    s.objects["data"] = Dataset.example("sample_macro")
    s.run_code("fit = Equation('dlog(c) ~ dlog(y) + dlog(c)[-1]').fit(data, span=('2000Q1', '2018Q4'))")
    cmd = Forecast("fit", "2019Q1", "2019Q4", dynamic=True, draws=300, seed=4, errors="bootstrap", coefficients=False,
                   uncertainty="simulation", name="f")
    assert not cmd.validate(s)
    s.run(cmd)
    by_api = s["fit"].forecast(s["data"], ("2019Q1", "2019Q4"), dynamic=True, draws=300, seed=4, errors="bootstrap",
                               coefficients=False, uncertainty="simulation")
    pd.testing.assert_frame_equal(s["f"].frame, by_api.frame)
    code = s.history[-1].code
    assert "uncertainty='simulation'" in code and "errors='bootstrap'" in code and "coefficients=False" in code
    ns = dict(s.objects)
    exec(s.script(), ns)
    pd.testing.assert_frame_equal(ns["f"].frame, by_api.frame)
    s.run_code("var = VAR(['c', 'y'], lags=1).fit(data)")
    assert any("take no uncertainty" in p for p in Forecast("var", "2019Q1", "2019Q4", uncertainty="simulation").validate(s))


# backtests of probability forecasts


def _binary_data(seed=2, n=200):
    rng = np.random.default_rng(seed)
    idx = pd.period_range("1970Q1", periods=n, freq="Q")
    x = rng.normal(size=n)
    p = 1 / (1 + np.exp(-(-0.5 + 1.5 * np.r_[0, x[:-1]])))
    y = (rng.uniform(size=n) < p).astype(float)
    return Dataset.from_frame(pd.DataFrame({"rec": y, "x": x}, index=idx))


@pytest.mark.parametrize("family", ["Logit", "Probit"])
def test_backtest_of_probability_forecasts(family):
    import pymetrix
    from pymetrix import ML
    from pymetrix.stats import binary_scores
    from pymetrix.stats.evaluation import binary_log_score, brier_score, roc_auc
    from pymetrix.views import view_sections

    data = _binary_data()
    fit = Equation("rec ~ x[-1]", family=getattr(pymetrix, family)()).fit(data, span=("1970Q2", "2005Q4"), method=ML())
    bt = backtest(fit, data, ("2006Q1", "2019Q3"), horizon=2)
    assert bt.errors["density"].eq("probability").all() and not bt._has_density()
    one = bt.errors[bt.errors["horizon"] == 1]
    # the forecast at each origin is the refitted equation's probability
    refit = Equation("rec ~ x[-1]", family=getattr(pymetrix, family)()).fit(data, span=("1970Q2", "2010Q2"), method=ML())
    row = one[one["origin"] == "2010Q2"].iloc[0]
    assert row["forecast"] == pytest.approx(refit.predict(data, ("2010Q3", "2010Q3")).iloc[0])
    scores = bt.probability_scores()
    p, y = one["forecast"], one["actual"]
    assert scores.loc[("rec", 1), "Brier"] == pytest.approx(brier_score(p, y))
    assert scores.loc[("rec", 1), "log score"] == pytest.approx(binary_log_score(p, y))
    assert scores.loc[("rec", 1), "ROC area"] == pytest.approx(roc_auc(p, y))
    assert scores.loc[("rec", 1), "n"] == len(one) == 55
    table = dict(binary_scores(p, y).rows)
    assert scores.loc[("rec", 1), "Brier (base rate)"] == pytest.approx(table["Brier score of the base rate"])
    assert bt.losses("rec", 1, "squared").mean() == pytest.approx(brier_score(p, y))  # Diebold-Mariano on Brier scores
    cal = bt.calibration("rec", 1, bins=5)
    assert cal["n"].sum() == len(one) and list(cal["from"]) == pytest.approx([0, 0.2, 0.4, 0.6, 0.8])
    inside = one[(one["forecast"] >= 0.4) & (one["forecast"] < 0.6)]
    assert cal.loc[2, "n"] == len(inside) and cal.loc[2, "share of events"] == pytest.approx(inside["actual"].mean())
    titles = [t for t, _ in view_sections(bt)]
    assert {"Probability scores", "Calibration", "Reliability"} <= set(titles) and "PIT" not in titles
    assert bt.plot_calibration(horizon=2) is not None


def test_regression_backtests_have_no_probability_views():
    macro = Dataset.example("sample_macro")
    bt = backtest(Equation("c ~ y").fit(macro), macro, ("2018Q1", "2019Q4"), horizon=1)
    with pytest.raises(SpecificationError, match="not probability forecasts"):
        bt.probability_scores()


def test_backtest_dialog_with_a_logit():
    from pymetrix.commands import RunBacktest, Session

    s = Session()
    s.objects["data"] = _binary_data()
    s.run_code("fit = Equation('rec ~ x[-1]', family=Logit()).fit(data, span=('1970Q2', '2005Q4'), method=ML())")
    s.run(RunBacktest("fit", "2006Q1", "2010Q4", horizon=1, name="bt"))
    by_api = backtest(s["fit"], s["data"], ("2006Q1", "2010Q4"), horizon=1, label="fit")
    pd.testing.assert_frame_equal(s["bt"].errors, by_api.errors)
    assert s["bt"].errors["density"].eq("probability").all()


def test_a_penalised_fit_with_more_coefficients_than_residual_degrees_of_freedom():
    """An elastic net keeping as many coefficients as observations (an early window of a backtest with many
    regressors) has no residual degrees of freedom: its standard error and adjusted R-squared are missing, where they
    raised ZeroDivisionError, and a backtest through it runs."""
    pytest.importorskip("sklearn")
    import warnings

    from pymetrix.ext.sklearn import ElasticNet

    rng = np.random.default_rng(5)
    n, k = 30, 12
    idx = pd.period_range("2000Q1", periods=n, freq="Q", name="time")
    frame = pd.DataFrame(rng.normal(size=(n, k)), index=idx, columns=[f"x{j}" for j in range(k)])
    frame["y"] = frame.iloc[:, :4].sum(axis=1) + 0.1 * rng.normal(size=n)
    data = Dataset.from_frame(frame)
    eq = Equation("y ~ " + " + ".join(frame.columns[:k]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = eq.fit(data, span=("2000Q1", "2002Q2"), method=ElasticNet(alpha=1e-4, l1_ratio=0.1))
        assert fit.stats["df_resid"] <= 0
        assert np.isnan(fit.stats["se_regression"]) and np.isnan(fit.stats["r2_adj"])
        bt = backtest(fit, data, ("2002Q2", "2003Q4"), horizon=1)
    assert bt.errors["forecast"].notna().all()
