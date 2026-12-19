"""Block bootstrap cross-validation in the settings search (pymetrix.tune_learner(cv="block_bootstrap")): the circular
block bootstrap samples drawn by hand; every combination's out-of-bag scores against scikit-learn's own estimator
fitted on the same samples; the ranking, the notes and the provenance; the settings refused; and the dialog."""

import warnings

import numpy as np
import pandas as pd
import pytest

sklearn_tree = pytest.importorskip("sklearn.tree")

from pymetrix import Dataset, DecisionTree, DecisionTreeClassifier, block_bootstrap_splits, tune_learner  # noqa: E402
from pymetrix.errors import SpecificationError  # noqa: E402

FORMULA = "y ~ x1 + x2 + x3"


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(11)
    n = 150
    idx = pd.period_range("1980Q1", periods=n, freq="Q", name="time")
    X = rng.normal(size=(n, 3))
    frame = pd.DataFrame(X, index=idx, columns=["x1", "x2", "x3"])
    frame["y"] = X[:, 0] + 0.6 * X[:, 1] ** 2 - 0.3 * X[:, 2] + rng.normal(scale=0.5, size=n)
    frame["event"] = (X[:, 0] + rng.normal(size=n) > 0).astype(float)
    return Dataset.from_frame(frame)


def test_the_samples_are_circular_blocks_drawn_by_hand():
    n, block, seed = 23, 4, 5
    splits = block_bootstrap_splits(n, draws=30, block=block, seed=seed)
    rng = np.random.default_rng(seed)
    expected = []
    for _ in range(30):
        starts = rng.integers(0, n, size=6)  # ceil(23 / 4) blocks
        train = [(s + j) % n for s in starts for j in range(block)][:n]
        oob = sorted(set(range(n)) - set(train))
        if len(oob) >= 2:
            expected.append((train, oob))
    assert len(splits) == len(expected) > 20
    for (train, oob), (t, o) in zip(splits, expected):
        assert list(train) == t and list(oob) == o
        assert len(train) == n and not set(train) & set(oob)
    assert [list(a) for a, _ in block_bootstrap_splits(n, 30, block, seed)] == [list(a) for a, _ in splits]  # the seed fixes them
    default = block_bootstrap_splits(125, draws=3)
    assert all(np.all(np.diff(t[:5]) % 125 == 1) for t, _ in default)  # blocks of round(125^(1/3)) = 5
    with pytest.raises(SpecificationError, match="draws"):
        block_bootstrap_splits(n, draws=1)
    with pytest.raises(SpecificationError, match="block"):
        block_bootstrap_splits(n, draws=5, block=n)


@pytest.mark.reference("tune_learner", ref="scikit-learn estimators fitted on the same circular block bootstrap samples",
                       what="block bootstrap cross-validation: each combination's mean out-of-bag RMSE, its standard error and R-squared",
                       tol="1e-12")
def test_each_combination_is_scored_by_hand_on_the_same_samples(data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tuned = tune_learner(FORMULA, data, DecisionTree(min_leaf=4, seed=2), {"max_depth": [2, 4, 6]}, cv="block_bootstrap",
                             draws=25, block=6, seed=3)
    X = data.frame[["x1", "x2", "x3"]].to_numpy(float)
    y = data.frame["y"].to_numpy(float)
    splits = block_bootstrap_splits(len(y), 25, 6, 3)
    for _, row in tuned.results.iterrows():
        rmse, r2 = [], []
        for train, test in splits:
            model = sklearn_tree.DecisionTreeRegressor(max_depth=int(row["max_depth"]), min_samples_leaf=4, random_state=2)
            e = y[test] - model.fit(X[train], y[train]).predict(X[test])
            rmse.append(np.sqrt(np.mean(e**2)))
            r2.append(1 - e @ e / np.sum((y[test] - y[test].mean()) ** 2))
        assert row["cross-validated RMSE"] == pytest.approx(np.mean(rmse), rel=1e-12)
        assert row["cross-validated RMSE se"] == pytest.approx(np.std(rmse, ddof=1) / np.sqrt(len(rmse)), rel=1e-12)
        assert row["cross-validated R-squared"] == pytest.approx(np.mean(r2), rel=1e-12)
    best = tuned.results.loc[tuned.results["cross-validated RMSE"].idxmin()]
    assert best["rank"] == 1 and tuned.best == {"max_depth": int(best["max_depth"])}
    assert tuned.cv == "block_bootstrap" and tuned.resampling == {"draws": 25, "block": 6, "seed": 3, "used": len(splits)}
    assert tuned.provenance.method["tuning"]["resampling"]["block"] == 6
    assert "circular block bootstrap samples (blocks of 6 periods, seed 3)" in tuned.summary().notes[0]


def test_expanding_windows_are_unchanged_by_default(data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tuned = tune_learner(FORMULA, data, DecisionTree(seed=2, folds=4), {"max_depth": [2, 4]})
    assert tuned.cv == "expanding" and "cross-validated RMSE se" not in tuned.results.columns
    assert "cv" not in tuned.provenance.method["tuning"] and "expanding windows" in tuned.summary().notes[0]


def test_settings_are_refused(data):
    with pytest.raises(SpecificationError, match="regression learners"):
        tune_learner("event ~ x1 + x2", data, DecisionTreeClassifier(), {"max_depth": [1, 2]}, cv="block_bootstrap")
    with pytest.raises(SpecificationError, match="cv is"):
        tune_learner(FORMULA, data, DecisionTree(), {"max_depth": [1, 2]}, cv="kfold")


def test_the_dialog_records_a_call_that_replays(data):
    from pymetrix.commands import Session, TuneLearner

    session = Session()
    session.objects["data"] = data
    dialog = TuneLearner(FORMULA, "max_depth=[2, 4]", method="DecisionTree", method_settings="seed=2", cv="block_bootstrap", draws=10, block=5)
    assert dialog.validate(session) == []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session.run(dialog)
        record = session.history[-1]
        assert "cv='block_bootstrap', draws=10, block=5)" in record.code
        namespace = dict(session.namespace) | {"data": data}
        exec(record.code, namespace)
    assert namespace[record.outputs[0]].results.equals(session[record.outputs[0]].results)
    classifier = TuneLearner("event ~ x1", "max_depth=[1, 2]", method="DecisionTreeClassifier", cv="block_bootstrap")
    assert "the block bootstrap is for regression learners: a classifier is judged on expanding windows" in classifier.validate(session)
