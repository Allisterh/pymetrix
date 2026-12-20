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


def _direct(X, y, trees=30, draws=40, warmup=3, seed=7):
    model = stochtree.BARTModel()
    model.sample(X_train=X, y_train=y, num_gfr=warmup, num_burnin=0, num_mcmc=draws,
                 general_params={"random_seed": seed, "num_threads": 1},
                 mean_forest_params={"num_trees": trees, "alpha": 0.95, "beta": 2.0, "min_samples_leaf": 5, "max_depth": 10})
    return model


def _yhat(model, X):
    out = model.predict(X)
    return np.asarray(out["y_hat"] if isinstance(out, dict) else out, float)


@pytest.fixture(scope="module")
def fit(data):
    return Equation(FORMULA).fit(data, method=BART(folds=4, **SETTINGS))


@pytest.mark.reference("BART", ref="stochtree BARTModel, sampled directly with the same settings and seed on the same folds",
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
    mean = posterior_draws(fit, data, span)
    outcome = posterior_draws(fit, data, span, predictive=True, seed=4)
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
