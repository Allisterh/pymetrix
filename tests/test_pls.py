"""Partial least squares (pymetrix.PLS): fitted values and the cross-validated RMSE against scikit-learn's
PLSRegression fitted directly on the same expanding windows; the coefficients on the original regressors, which
give the fitted values and, with as many components as regressors, least squares; the settings refused; and PLS in
the settings search, the learner race and the dialogs."""

import warnings

import numpy as np
import pandas as pd
import pytest

sklearn_pls = pytest.importorskip("sklearn.cross_decomposition")
import sklearn.model_selection  # noqa: E402

from pymetrix import PLS, Dataset, Equation, RandomForest, learner_race, tune_learner  # noqa: E402
from pymetrix.errors import SpecificationError  # noqa: E402

FORMULA = "y ~ x1 + x2 + x3 + x4 + x5"


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(5)
    n = 160
    f = rng.normal(size=(n, 2))
    X = f @ rng.normal(size=(2, 5)) + 0.5 * rng.normal(size=(n, 5))  # five correlated indicators of two factors
    idx = pd.period_range("1985Q1", periods=n, freq="Q", name="time")
    frame = pd.DataFrame(X, index=idx, columns=[f"x{j}" for j in range(1, 6)])
    frame["y"] = f[:, 0] - 0.5 * f[:, 1] + 0.4 * rng.normal(size=n)
    return Dataset.from_frame(frame)


@pytest.mark.reference("PLS", ref="scikit-learn PLSRegression, fitted directly on the same folds",
                       what="in-sample predictions and cross-validated RMSE for one to five components, scaled or not", tol="1e-12")
@pytest.mark.parametrize("components", [1, 2, 5])
@pytest.mark.parametrize("scale", [True, False])
def test_pls_is_scikit_learn_on_the_same_folds(data, components, scale):
    X, y = data.frame[[f"x{j}" for j in range(1, 6)]].to_numpy(float), data.frame["y"].to_numpy(float)
    fit = Equation(FORMULA).fit(data, method=PLS(components=components, scale=scale, folds=4))

    def direct():
        return sklearn_pls.PLSRegression(n_components=components, scale=scale)

    assert fit.fitted.to_numpy() == pytest.approx(direct().fit(X, y).predict(X).ravel(), rel=1e-12, abs=1e-12)
    folds = sklearn.model_selection.TimeSeriesSplit(n_splits=4).split(X)
    errors = [y[test] - direct().fit(X[train], y[train]).predict(X[test]).ravel() for train, test in folds]
    assert fit.cv_rmse == pytest.approx(float(np.sqrt(np.mean(np.concatenate(errors) ** 2))), rel=1e-12)


def test_the_coefficients_give_the_fit_and_least_squares_with_every_component(data, tmp_path):
    from pymetrix import load_result, save_result

    fit = Equation(FORMULA).fit(data, method=PLS(components=2))
    b = pd.Series(fit.params.values, index=fit.params.names)
    assert list(b.index) == ["const", "x1", "x2", "x3", "x4", "x5"] and np.isnan(fit.params.se).all()
    np.testing.assert_allclose(fit.fitted.to_numpy(), b["const"] + fit.X.to_numpy() @ b.iloc[1:].to_numpy(), rtol=1e-12, atol=1e-12)
    tidy = fit.coefficients()
    assert list(tidy["term"]) == list(b.index) and np.allclose(tidy["estimate"], b) and tidy["std_error"].isna().all()
    saved = load_result(save_result(fit, tmp_path / "pls"))
    pd.testing.assert_frame_equal(saved.coefficients().reset_index(drop=True), tidy.reset_index(drop=True), check_dtype=False)
    full = Equation(FORMULA).fit(data, method=PLS(components=5))
    np.testing.assert_allclose(full.params.values, Equation(FORMULA).fit(data).params.values, rtol=1e-8, atol=1e-10)
    forest = Equation(FORMULA).fit(data, method=RandomForest(trees=10))
    assert forest.coefficients().empty  # the generic verb, as before
    with pytest.raises(AttributeError, match="no params"):
        forest.params


def test_settings_are_refused(data):
    with pytest.raises(SpecificationError, match="at most as many as the regressors"):
        Equation("y ~ x1 + x2").fit(data, method=PLS(components=3))
    with pytest.raises(SpecificationError, match="components"):
        PLS(components=0)


def test_pls_in_the_settings_search_and_the_race(data):
    tuned = tune_learner(FORMULA, data, PLS(folds=4), {"components": [1, 2, 3, 5]})
    for _, row in tuned.results.iterrows():
        assert row["cross-validated RMSE"] == Equation(FORMULA).fit(data, method=PLS(components=int(row["components"]), folds=4)).cv_rmse
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        race = learner_race(FORMULA, data, ("2010Q1", "2019Q4"), learners={"ols": None, "pls": PLS(components=2)}, mcs=False)
    assert race.failed == {} and race.table.loc["pls", "n"] == race.table.loc["ols", "n"] > 30


def test_the_dialogs_record_calls_that_replay(data):
    from pymetrix.commands import FitEquation, Session, TuneLearner

    session = Session()
    session.objects["data"] = data
    session.run(FitEquation(FORMULA, method="PLS", method_settings="components=3"))
    record = session.history[-1]
    assert "method=PLS(components=3)" in record.code
    namespace = dict(session.namespace) | {"data": data}
    exec(record.code, namespace)
    name = record.outputs[0]
    assert namespace[name].cv_rmse == session[name].cv_rmse
    session.run(TuneLearner(FORMULA, "components=[1, 2]", method="PLS"))
    assert "tune_learner(" in session.history[-1].code and "PLS()" in session.history[-1].code
