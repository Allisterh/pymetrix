"""Bayesian additive regression trees (pymetrix.BART, stochtree): the fit and the cross-validated RMSE against
stochtree's BARTModel sampled directly with the same settings and seed on the same expanding windows; the posterior
draws, and the predictive draws with the error variance's; the same seed giving the same fit, and a saved fit giving
the same predictions; the settings refused; and BART in the settings search, the learner race and the dialogs."""

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

stochtree = pytest.importorskip("stochtree")
import sklearn.model_selection  # noqa: E402

from pymetrix import BART, Dataset, Equation, learner_race, posterior_draws, tune_learner  # noqa: E402
from pymetrix.errors import SpecificationError  # noqa: E402

FORMULA = "y ~ x1 + x2 + x3"
SETTINGS = {"trees": 30, "draws": 40, "warmup": 3, "seed": 7}


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(3)
    n = 120
    X = rng.normal(size=(n, 3))
    idx = pd.period_range("1990Q1", periods=n, freq="Q", name="time")
    frame = pd.DataFrame(X, index=idx, columns=["x1", "x2", "x3"])
    frame["y"] = np.sin(2 * X[:, 0]) + 0.5 * X[:, 1] * (X[:, 2] > 0) + 0.3 * rng.normal(size=n)
    return Dataset.from_frame(frame)


def _prior(X, y):
    """Chipman, George and McCulloch's error-variance prior, by hand: nu = 3, the least-squares residual standard
    deviation (with a constant) the 90% quantile of sigma, on stochtree's scale (the outcome divided by its sd)."""
    from scipy.stats import chi2

    Z = np.column_stack([np.ones(len(y)), X])
    resid = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    s2 = resid @ resid / (len(y) - Z.shape[1]) / np.var(y)
    lam = s2 * chi2.ppf(0.1, 3) / 3
    return {"sigma2_global_shape": 1.5, "sigma2_global_scale": 3 * lam / 2}


def _direct(X, y, trees=30, draws=40, warmup=3, seed=7):
    model = stochtree.BARTModel()
    model.sample(X_train=X, y_train=y, num_gfr=warmup, num_burnin=0, num_mcmc=draws,
                 general_params={"random_seed": seed, "num_threads": 1, **_prior(X, y)},
                 mean_forest_params={"num_trees": trees, "alpha": 0.95, "beta": 2.0, "min_samples_leaf": 5, "max_depth": 10})
    return model


def _yhat(model, X):
    out = model.predict(X)
    return np.asarray(out["y_hat"] if isinstance(out, dict) else out, float)


@pytest.fixture(scope="module")
def fit(data):
    return Equation(FORMULA).fit(data, method=BART(folds=4, **SETTINGS))


@pytest.mark.reference("BART", "posterior_draws", ref="stochtree BARTModel, sampled directly with the same settings, error-variance prior (by hand) and seed on the same folds",
                       what="the posterior mean in sample, each window's out-of-sample errors (cross-validated RMSE) and the posterior draws",
                       tol="exact")
def test_bart_is_stochtree_on_the_same_folds(data, fit):
    X, y = data.frame[["x1", "x2", "x3"]].to_numpy(float), data.frame["y"].to_numpy(float)
    whole = _direct(X, y)
    np.testing.assert_array_equal(fit.fitted.to_numpy(), _yhat(whole, X).mean(axis=1))
    np.testing.assert_array_equal(posterior_draws(fit).to_numpy(), _yhat(whole, X))
    errors = [y[test] - _yhat(_direct(X[train], y[train]), X[test]).mean(axis=1)
              for train, test in sklearn.model_selection.TimeSeriesSplit(n_splits=4).split(X)]
    assert fit.cv_rmse == pytest.approx(float(np.sqrt(np.mean(np.concatenate(errors) ** 2))), rel=1e-12)


def test_predictive_draws_add_each_draws_error(data, fit):
    from pymetrix._random import generator

    span = ("2015Q1", "2019Q4")
    mean = posterior_draws(fit, data, span=span)
    outcome = posterior_draws(fit, data, span=span, predictive=True, seed=4)
    sigma = np.sqrt(np.asarray(fit.model.model_.global_var_samples, float))
    expected = mean.to_numpy() + generator(4).standard_normal(mean.shape) * sigma[None, :]
    np.testing.assert_allclose(outcome.to_numpy(), expected, rtol=1e-12, atol=1e-12)
    assert list(mean.index.astype(str)) == [str(p) for p in pd.period_range("2015Q1", "2019Q4", freq="Q")]
    assert (outcome.std(axis=1) > mean.std(axis=1)).all()  # the outcome is more uncertain than its mean


def test_the_same_seed_gives_the_same_fit_and_a_saved_fit_predicts_the_same(data, fit, tmp_path):
    from pymetrix import load_result, save_result

    again = Equation(FORMULA).fit(data, method=BART(folds=4, **SETTINGS))
    np.testing.assert_array_equal(again.fitted.to_numpy(), fit.fitted.to_numpy())
    other = Equation(FORMULA).fit(data, method=BART(folds=4, **{**SETTINGS, "seed": 8}))
    assert not np.array_equal(other.fitted.to_numpy(), fit.fitted.to_numpy())
    back = pickle.loads(pickle.dumps(fit))
    span = ("2015Q1", "2019Q4")
    pd.testing.assert_series_equal(back.predict(data, span), fit.predict(data, span))
    saved = load_result(save_result(fit, tmp_path / "bart"))
    np.testing.assert_allclose(saved.statistics()["value"].to_numpy(float), fit.statistics()["value"].to_numpy(float), equal_nan=True)


def test_settings_are_refused(fit):
    for bad in ({"trees": 0}, {"draws": 1}, {"alpha": 1.0}, {"beta": -1}, {"min_leaf": 0}):
        with pytest.raises(SpecificationError):
            BART(**bad)
    with pytest.raises(SpecificationError, match="BART fit"):
        posterior_draws(Equation(FORMULA).fit(Dataset.from_frame(fit.X.assign(y=fit.y)), method=__import__("pymetrix").PLS(components=1)))


def test_bart_in_the_settings_search_the_race_and_the_dialogs(data):
    from pymetrix.commands import FitEquation, Session

    tuned = tune_learner(FORMULA, data, BART(folds=3, draws=20, warmup=2, seed=1), {"trees": [10, 30]})
    for _, row in tuned.results.iterrows():
        own = Equation(FORMULA).fit(data, method=BART(folds=3, draws=20, warmup=2, seed=1, trees=int(row["trees"])))
        assert row["cross-validated RMSE"] == own.cv_rmse
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        race = learner_race(FORMULA, data, ("2014Q1", "2018Q4"), learners={"ols": None, "bart": BART(trees=20, draws=20, warmup=2)}, mcs=False)
    assert race.failed == {} and race.table.loc["bart", "n"] == 20
    session = Session()
    session.objects["data"] = data
    session.run(FitEquation(FORMULA, method="BART", method_settings="trees=20, draws=20, seed=2"))
    record = session.history[-1]
    assert "method=BART(trees=20, draws=20, seed=2)" in record.code
    namespace = dict(session.namespace) | {"data": data}
    exec(record.code, namespace)
    assert namespace[record.outputs[0]].cv_rmse == session[record.outputs[0]].cv_rmse


def _noise(fit, n, periods, seed):
    from pymetrix._random import generator

    rng = generator(seed)
    sigma = np.sqrt(fit.model.sigma2)
    return rng.standard_normal((n, periods)) * sigma[:, None]


def test_predictive_draws_are_posterior_draws_plus_errors(data, fit):
    span = ("2015Q1", "2016Q4")
    periods, paths = fit.predictive_draws(data, span, seed=4)
    X = data.frame.loc["2015Q1":"2016Q4", ["x1", "x2", "x3"]].to_numpy(float)
    expected = fit.model.draws(X).T + _noise(fit, SETTINGS["draws"], len(X), 4)
    assert paths.shape == (SETTINGS["draws"], 8, 1)
    assert list(periods.astype(str)) == [str(p) for p in pd.period_range("2015Q1", "2016Q4", freq="Q")]
    np.testing.assert_allclose(paths[:, :, 0], expected, rtol=0, atol=1e-12)
    again = fit.predictive_draws(data, span, seed=4)[1]
    np.testing.assert_array_equal(paths, again)
    assert fit.predictive_draws(data, span, draws=7, seed=1)[1].shape == (7, 8, 1)


def test_predictive_paths_feed_on_their_own_lags(data):
    fit = Equation("y ~ y[-1] + x1").fit(data, method=BART(folds=4, **SETTINGS))
    periods, paths = fit.predictive_draws(data, ("2015Q1", "2015Q3"), seed=2)
    noise = _noise(fit, SETTINGS["draws"], 3, 2)
    frame = data.frame
    for p in (0, 5, 39):  # each path is its own posterior draw, fed its own value of y in the period before
        previous = float(frame.loc["2014Q4", "y"])
        for i, period in enumerate(["2015Q1", "2015Q2", "2015Q3"]):
            row = np.array([[previous, float(frame.loc[period, "x1"])]])
            value = fit.model.draws(row)[0, p] + noise[p, i]
            assert paths[p, i, 0] == pytest.approx(value, abs=1e-12)
            previous = value
    assert np.all(np.isfinite(paths))


def test_predictive_paths_solve_a_transformed_left_hand_side(data):
    frame = data.frame.copy()
    frame["level"] = 100 * np.exp(np.cumsum(0.01 * frame["y"]))
    d = Dataset.from_frame(frame)
    fit = Equation("dlog(level) ~ x1 + x2").fit(d, method=BART(folds=4, **SETTINGS))
    periods, paths = fit.predictive_draws(d, ("2015Q1", "2015Q2"), seed=3)
    X = frame.loc["2015Q1":"2015Q2", ["x1", "x2"]].to_numpy(float)
    growth = fit.model.draws(X).T + _noise(fit, SETTINGS["draws"], 2, 3)
    start = float(frame.loc["2014Q4", "level"])
    np.testing.assert_allclose(paths[:, 0, 0], start * np.exp(growth[:, 0]), rtol=1e-9)
    np.testing.assert_allclose(paths[:, 1, 0], paths[:, 0, 0] * np.exp(growth[:, 1]), rtol=1e-9)


def test_backtests_score_bart_densities_from_its_draws(data, fit):
    from pymetrix import Ridge, backtest

    bt = backtest(fit, data, ("2012Q1", "2013Q4"), horizon=2)
    errors = bt.errors
    assert set(errors["density"]) == {"draws"}
    assert errors[["crps", "log score", "pit"]].notna().all().all()
    assert ((errors["pit"] >= 0) & (errors["pit"] <= 1)).all()
    ridge = Equation(FORMULA).fit(data, method=Ridge(alpha=1.0))
    assert not hasattr(ridge, "predictive_draws")
    assert set(backtest(ridge, data, ("2012Q1", "2012Q4"), horizon=1).errors["density"]) == {"normal"}


def test_forecast_intervals_from_the_posterior_on_request(data, fit):
    span = ("2015Q1", "2016Q4")
    cv = fit.forecast(data, span).frame
    assert "mean" not in cv.columns  # the default is unchanged: the cross-validated RMSE
    np.testing.assert_allclose(cv["se"], fit.cv_rmse)
    sim = fit.forecast(data, span, uncertainty="simulation", seed=4, coverage=0.8).frame
    paths = fit.predictive_draws(data, span, seed=4)[1][:, :, 0]
    np.testing.assert_allclose(sim["forecast"], cv["forecast"])  # the point forecast stays the posterior mean's
    np.testing.assert_allclose(sim["mean"], paths.mean(axis=0))
    np.testing.assert_allclose(sim["se"], paths.std(axis=0, ddof=1))
    np.testing.assert_allclose(sim["lower"], np.quantile(paths, 0.1, axis=0))
    np.testing.assert_allclose(sim["upper"], np.quantile(paths, 0.9, axis=0))


def test_dynamic_posterior_intervals_at_every_step(data):
    fit = Equation("y ~ y[-1] + x1").fit(data, method=BART(folds=4, **SETTINGS))
    span = ("2015Q1", "2015Q4")
    cv = fit.forecast(data, span, dynamic=True).frame
    assert cv["se"].iloc[1:].isna().all()  # the cross-validated RMSE covers one step only
    sim = fit.forecast(data, span, dynamic=True, uncertainty="simulation", draws=60, seed=5).frame
    paths = fit.predictive_draws(data, span, draws=60, seed=5)[1][:, :, 0]
    np.testing.assert_allclose(sim["forecast"], cv["forecast"])
    np.testing.assert_allclose(sim["se"], paths.std(axis=0, ddof=1))
    np.testing.assert_allclose(sim["lower"], np.quantile(paths, 0.025, axis=0))
    assert sim["se"].notna().all()


def test_posterior_intervals_are_refused_without_a_posterior(data, fit):
    from pymetrix import RandomForest
    from pymetrix.commands import Forecast, Session

    forest = Equation(FORMULA).fit(data, method=RandomForest(trees=20, folds=3))
    with pytest.raises(SpecificationError, match="no posterior"):
        forest.forecast(data, ("2015Q1", "2015Q4"), uncertainty="simulation")
    with pytest.raises(SpecificationError, match="uncertainty must be"):
        fit.forecast(data, ("2015Q1", "2015Q4"), uncertainty="analytic")
    session = Session()
    session.objects.update({"data": data, "forest": forest, "bart": fit})
    values = {"fit": "forest", "start": "2015Q1", "end": "2015Q4"}
    assert {"draws", "seed", "uncertainty"} <= Forecast.inactive_fields(values, session)
    assert "uncertainty" not in Forecast.inactive_fields(values | {"fit": "bart"}, session)
    assert any("no posterior" in p for p in Forecast(**values, uncertainty="simulation").validate(session))
    assert any("none is analytic" in p for p in Forecast(**values | {"fit": "bart"}, uncertainty="analytic").validate(session))
    run = Forecast(**values | {"fit": "bart"}, uncertainty="simulation", seed=3)
    assert run.validate(session) == []
    session.run(run)
    np.testing.assert_allclose(session["forecast"].frame["se"],
                               fit.forecast(data, ("2015Q1", "2015Q4"), uncertainty="simulation", seed=3).frame["se"])


def test_too_few_observations_for_the_leaf_size_are_refused_clearly(data):
    short = data.frame.iloc[:12]
    with pytest.raises(SpecificationError, match="min_leaf=5 needs more than 10 observations"):
        Equation(FORMULA).fit(Dataset.from_frame(short), method=BART(folds=4, **SETTINGS))
    Equation(FORMULA).fit(Dataset.from_frame(short), method=BART(folds=2, min_leaf=1, **SETTINGS))  # first window of 4: fits


def test_rows_repeated_by_a_bootstrap_do_not_collapse_the_error_variance(data):
    """A few periods repeated (a block bootstrap's sample) let the trees fit every row exactly: under stochtree's
    improper default prior the error variance fell to zero and stochtree stopped; the proper prior keeps it positive."""
    from pymetrix.ext.sklearn import refit_errors

    rng = np.random.default_rng(3)
    X, y = rng.normal(size=(20, 3)), rng.normal(size=20)
    train = np.repeat([0, 1, 2, 3], 3)  # four periods, each three times
    with pytest.raises(ValueError, match="global_error_variance"):
        stochtree.BARTModel().sample(X_train=X[train], y_train=y[train], num_gfr=10, num_burnin=0, num_mcmc=100,
                                     general_params={"random_seed": 0, "num_threads": 1},
                                     mean_forest_params={"num_trees": 50, "min_samples_leaf": 1})
    method = BART(trees=50, min_leaf=1, warmup=10, burn=0, draws=100, seed=0)
    errors = refit_errors(method, X, y, [(train, np.arange(4, 8))])
    assert np.isfinite(errors[0]).all()


# R 4.3.3, dbarts 0.9-34: bart(X, y, sampleronly = TRUE)$data@sigma, the sigma estimate dbarts' prior is built from,
# for gc ~ gy + gi on 400*dlog of sample_macro's c, y and i (from 2000Q2): all 99 periods and the first 30, each also
# with the column gy + gi added (collinear: the estimate does not change). dbarts sets the error variance's prior from
# it as qchisq(0.1, 3) / 3 * sigma^2 (parameterPrior.cpp; bartFit.cpp, on its rescaled outcome): lambda below.
DBARTS_SIGMA = {99: 1.241279867961, 30: 1.793582324379}
DBARTS_LAMBDA = {99: 0.300129947200, 30: 0.626631956669}
# On the first 3 periods dbarts stops ("sigma estimate is NaN"); its documentation, and BayesTree, use sd(y): R's
# sd(gc) of those 3 periods.
DBARTS_TOO_FEW_SD = 8.760039478649


@pytest.mark.reference("BART", ref="R dbarts 0.9-34 (recorded)", what="the error variance's prior: dbarts' sigma "
                       "estimate and its scale lambda, and sd(y) where there are too few rows for least squares",
                       tol="1e-10")
def test_the_error_variance_prior_is_dbarts_own():
    from pymetrix.ext.bart import _error_variance_prior
    from scipy.stats import chi2

    frame = (Dataset.example("sample_macro").derive(gc="400*dlog(c)", gy="400*dlog(y)", gi="400*dlog(i)")
             .frame[["gc", "gy", "gi"]].dropna())
    q = chi2.ppf(0.1, 3) / 3

    def sigma_and_lambda(X, y):  # back to the outcome's own units, where dbarts' estimate is
        prior = _error_variance_prior(X, y, standardize=False)
        assert prior["sigma2_global_shape"] == 1.5  # nu / 2, nu = 3
        lam = 2 * prior["sigma2_global_scale"] / 3
        return np.sqrt(lam / q), lam

    for n in (99, 30):
        g = frame.iloc[:n]
        X, y = g[["gy", "gi"]].to_numpy(float), g["gc"].to_numpy(float)
        sigma, lam = sigma_and_lambda(X, y)
        assert sigma == pytest.approx(DBARTS_SIGMA[n], abs=1e-10) and lam == pytest.approx(DBARTS_LAMBDA[n], abs=1e-10)
        collinear = np.column_stack([X, X.sum(axis=1)])
        assert sigma_and_lambda(collinear, y)[0] == pytest.approx(DBARTS_SIGMA[n], abs=1e-10)
    g = frame.iloc[:3]
    assert sigma_and_lambda(g[["gy", "gi"]].to_numpy(float), g["gc"].to_numpy(float))[0] == pytest.approx(DBARTS_TOO_FEW_SD, abs=1e-10)
