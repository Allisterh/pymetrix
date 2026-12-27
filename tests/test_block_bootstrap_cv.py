"""Block bootstrap cross-validation in the settings search (pymetrix.tune_learner(cv="block_bootstrap")): the circular
block bootstrap samples drawn by hand; every combination's out-of-bag scores against scikit-learn's own estimator
fitted on the same samples; the ranking, the notes and the provenance; the settings refused; and the dialog."""

import warnings

import numpy as np
import pandas as pd
import pytest

sklearn_tree = pytest.importorskip("sklearn.tree")

from pymetrix import (Dataset, DecisionTree, DecisionTreeClassifier, block_bootstrap_splits, block_holdout_splits, learner_race,  # noqa: E402
                      tune_learner)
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
    assert [list(a) for a, _ in block_bootstrap_splits(n, draws=30, block=block, seed=seed)] == [list(a) for a, _ in splits]  # the seed fixes them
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
    splits = block_bootstrap_splits(len(y), draws=25, block=6, seed=3)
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
    assert "the block bootstrap and held-out blocks are for regression learners: a classifier is judged on expanding windows" in classifier.validate(session)


# R 4.3.3, np::b.star(x)[, "BstarCB"] (round = FALSE), on 400*dlog of sample_macro's c, y and i from 2000Q2: their
# first n periods, and the cumulated series (no run of insignificant autocorrelations: the last significant lag).
B_STAR = {("gc", 30, False): 1.7605537953, ("gc", 60, False): 2.0811282785, ("gc", 99, False): 4.9050812599,
          ("gy", 30, False): 6.5141661220, ("gy", 60, False): 4.9962806543, ("gy", 99, False): 3.5562047494,
          ("gi", 30, False): 4.3837313074, ("gi", 60, False): 6.6912103914, ("gi", 99, False): 10.0826939138,
          ("gc", 20, True): 5.0839805582, ("gc", 99, True): 16.1541933081,
          ("gi", 20, True): 4.4508073956, ("gi", 99, True): 16.1851920867}


@pytest.mark.reference("tune_learner", ref="R np::b.star (recorded)", what="the Politis-White circular block length "
                       "(block='auto'), unrounded", tol="1e-9")
def test_the_automatic_block_length_matches_r_b_star():
    from pymetrix.ml_tuning import _circular_block_length

    macro = Dataset.example("sample_macro").derive(gc="400*dlog(c)", gy="400*dlog(y)", gi="400*dlog(i)")
    frame = macro.frame[["gc", "gy", "gi"]].dropna()
    for (name, n, cumulated), expected in B_STAR.items():
        x = frame[name].to_numpy(float)[:n]
        assert _circular_block_length(np.cumsum(x) if cumulated else x) == pytest.approx(expected, abs=1e-9)


def test_block_auto_uses_the_rounded_length_of_the_dependent_variable(data):
    from pymetrix.ml_tuning import _circular_block_length

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        auto = tune_learner(FORMULA, data, DecisionTree(seed=1), {"max_depth": [2, 4]}, cv="block_bootstrap", draws=10, block="auto")
        b = round(_circular_block_length(data.frame["y"].to_numpy(float)))
        given = tune_learner(FORMULA, data, DecisionTree(seed=1), {"max_depth": [2, 4]}, cv="block_bootstrap", draws=10, block=b)
    assert auto.resampling["block"] == b and auto.resampling["rule"] == "Politis-White"
    assert auto.results.equals(given.results)
    assert "by the Politis-White rule" in " ".join(auto._notes())
    with pytest.raises(SpecificationError, match="'auto'"):
        tune_learner(FORMULA, data, DecisionTree(), {"max_depth": [2]}, cv="block_bootstrap", block="pw")


@pytest.mark.reference("tune_learner", ref="R np::b.star (recorded), with the floor and cap of IMFNow's cv_plan_custom",
                       what="the block length of block='imfnow': b.star's rounded circular length, at least 4, at most n/4", tol="exact")
def test_block_imfnow_keeps_the_rounded_length_between_4_and_a_quarter_of_the_sample():
    macro = Dataset.example("sample_macro").derive(gc="400*dlog(c)", gy="400*dlog(y)", gi="400*dlog(i)")
    frame = macro.frame[["gc", "gy", "gi"]].dropna()
    cases = {(name, n): min(max(round(B_STAR[(name, n, False)]), 4), n // 4) for (name, n, cumulated) in B_STAR if not cumulated}
    cases[("gc", 12)] = 3  # below 16 periods the cap wins: a quarter of 12
    assert cases[("gc", 30)] == 4 and cases[("gi", 99)] == 10  # the floor, and neither binding
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for (name, n), expected in cases.items():
            other = "gy" if name != "gy" else "gc"
            sample = Dataset.from_frame(frame.iloc[:n])
            tuned = tune_learner(f"{name} ~ {other}", sample, DecisionTree(seed=1), {"max_depth": [1, 2]}, cv="block_holdout",
                                 draws=5, block="imfnow")
            assert tuned.resampling["block"] == expected, (name, n)
            assert tuned.resampling["rule"] == "Politis-White, as IMFNow (at least 4, at most n/4)"
    with pytest.raises(SpecificationError, match="'imfnow'"):
        tune_learner("gc ~ gy", Dataset.from_frame(frame), DecisionTree(), {"max_depth": [2]}, cv="block_bootstrap", block="pw")


def test_the_dialog_chooses_the_politis_white_block(data):
    from pymetrix.commands import Session, TuneLearner

    session = Session()
    session.objects["data"] = data
    dialog = TuneLearner(FORMULA, "max_depth=[2, 4]", method="DecisionTree", cv="block_bootstrap", block_rule="politis_white")
    assert dialog.validate(session) == []
    assert "block='auto'" in dialog.to_code()
    assert "block=" not in TuneLearner(FORMULA, "max_depth=[2, 4]", method="DecisionTree", cv="block_bootstrap", block=5,
                                       block_rule="politis_white").to_code().replace("block=5", "")


def test_held_out_blocks_drawn_by_hand():
    n, block, held, seed = 23, 5, 4, 7
    splits = block_holdout_splits(n, draws=20, block=block, held_out=held, seed=seed)
    rng = np.random.default_rng(seed)
    k = -(-(n - held) // block)  # training blocks to cover n - a periods
    for train, test in splits:
        first = int(rng.integers(0, n))
        expected_test = sorted((first + j) % n for j in range(held))
        pool = [s for s in range(n) if not {(s + j) % n for j in range(block)} & set(expected_test)]  # blocks not touching it
        starts = [pool[i] for i in rng.integers(0, len(pool), size=k)]
        expected_train = [(s + j) % n for s in starts for j in range(block)][: n - held]
        assert list(test) == expected_test and list(train) == expected_train
        assert not set(train) & set(test) and len(train) == n - held
    assert [len(t) for _, t in block_holdout_splits(30, draws=5, block=3, held_out=4)] == [3] * 5  # at most a block held out
    with pytest.raises(SpecificationError, match="too few"):
        block_holdout_splits(8, draws=5, block=5, held_out=4)


@pytest.mark.reference("tune_learner", ref="scikit-learn estimators fitted on the same held-out block samples",
                       what="IMFNow's held-out blocks (cv='block_holdout'): each combination's mean held-out RMSE and its "
                            "standard error", tol="1e-12")
def test_block_holdout_scores_each_combination_by_hand(data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tuned = tune_learner(FORMULA, data, DecisionTree(min_leaf=4, seed=2), {"max_depth": [2, 4]}, cv="block_holdout",
                             draws=20, block=6, seed=3)
    X = data.frame[["x1", "x2", "x3"]].to_numpy(float)
    y = data.frame["y"].to_numpy(float)
    splits = block_holdout_splits(len(y), draws=20, block=6, held_out=4, seed=3)
    for _, row in tuned.results.iterrows():
        rmse = []
        for train, test in splits:
            model = sklearn_tree.DecisionTreeRegressor(max_depth=int(row["max_depth"]), min_samples_leaf=4, random_state=2)
            e = y[test] - model.fit(X[train], y[train]).predict(X[test])
            rmse.append(np.sqrt(np.mean(e**2)))
        assert row["cross-validated RMSE"] == pytest.approx(np.mean(rmse), rel=1e-12)
        assert row["cross-validated RMSE se"] == pytest.approx(np.std(rmse, ddof=1) / np.sqrt(len(rmse)), rel=1e-12)
    assert tuned.resampling == {"draws": 20, "block": 6, "seed": 3, "used": 20, "held out": 4}
    assert "held-out windows of 4 periods (blocks of 6 periods, seed 3)" in tuned.summary().notes[0]
    with pytest.raises(SpecificationError, match="regression learners"):
        tune_learner("event ~ x1", data, DecisionTreeClassifier(), {"max_depth": [1, 2]}, cv="block_holdout")


def test_held_out_blocks_in_the_dialog_and_the_race(data):
    from pymetrix import learner_race
    from pymetrix.commands import Session, TuneLearner

    session = Session()
    session.objects["data"] = data
    dialog = TuneLearner(FORMULA, "max_depth=[2, 4]", method="DecisionTree", cv="block_holdout", held_out=3, block_rule="politis_white")
    assert dialog.validate(session) == []
    assert "cv='block_holdout', block='auto', held_out=3" in dialog.to_code()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        race = learner_race(FORMULA, data, ("2010Q1", "2010Q2"), learners={"ols": None, "tree": DecisionTree(seed=1)},
                            tune={"tree": {"max_depth": [2, 4]}}, tune_cv="block_holdout", mcs=False)
        by_hand = tune_learner(FORMULA, data, DecisionTree(seed=1), {"max_depth": [2, 4]}, span=(str(data.frame.index[0]), "2010Q1"),
                               cv="block_holdout")
    assert race.settings["tree"].loc["2010Q1"].to_dict() == by_hand.best
    assert race.tuning["tree"].cv == "block_holdout"


def test_the_race_passes_its_block_settings_to_every_search(data):
    """tune_block, tune_held_out and tune_draws reach each origin's search (in worker processes too), and a penalised
    regression in the same race is searched on expanding windows, as tune_learner requires."""
    from pymetrix import ElasticNet

    learners = {"ols": None, "tree": DecisionTree(seed=1), "enet": ElasticNet(folds=3)}
    tune = {"tree": {"max_depth": [1, 2, 4]}, "enet": {"alpha": [0.01, 1.0]}}
    settings = {"tune_cv": "block_holdout", "tune_block": 3, "tune_held_out": 2, "tune_draws": 10, "seed": 4}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        race = learner_race(FORMULA, data, ("2010Q1", "2010Q3"), learners=learners, tune=tune, mcs=False, **settings)
        pooled = learner_race(FORMULA, data, ("2010Q1", "2010Q3"), learners=learners, tune=tune, mcs=False, workers=2, **settings)
        auto = learner_race(FORMULA, data, ("2010Q1", "2010Q1"), learners=learners, tune=tune, mcs=False, tune_cv="block_bootstrap",
                            tune_block="auto")
        first = str(data.frame.index[0])
        for origin in ("2010Q1", "2010Q2", "2010Q3"):
            tree = tune_learner(FORMULA, data, DecisionTree(seed=1), tune["tree"], span=(first, origin), cv="block_holdout",
                                block=3, held_out=2, draws=10, seed=4)
            enet = tune_learner(FORMULA, data, ElasticNet(folds=3), tune["enet"], span=(first, origin), seed=4)
            assert race.settings["tree"].loc[origin].to_dict() == tree.best
            assert race.settings["enet"].loc[origin].to_dict() == enet.best
        tree_auto = tune_learner(FORMULA, data, DecisionTree(seed=1), tune["tree"], span=(first, "2010Q1"), cv="block_bootstrap", block="auto")
    assert auto.settings["tree"].loc["2010Q1"].to_dict() == tree_auto.best
    assert auto.tuning["tree"].resampling["rule"] == "Politis-White"
    for one, other in zip(race.settings.values(), pooled.settings.values()):
        pd.testing.assert_frame_equal(one, other)
    by = race.provenance.method["race"]
    assert by["tuned by"] == {"tree": "block_holdout", "enet": "expanding"}
    assert by["tune options"] == {"draws": 10, "block": 3, "held_out": 2}
    notes = " ".join(race.summary().notes)
    assert "Tuned: tree, its settings (max_depth) chosen again at every origin by held-out blocks" in notes
    assert "Tuned: enet, its settings (alpha) chosen again at every origin by expanding-window cross-validation" in notes
    for bad, message in (({"tune_block": 3}, "for tune_cv='block_bootstrap' or 'block_holdout'"),
                         ({"tune_cv": "block_holdout", "tune_block": 0}, "tune_block is a whole number"),
                         ({"tune_cv": "block_bootstrap", "tune_held_out": 2}, "tune_held_out is for tune_cv='block_holdout'")):
        with pytest.raises(SpecificationError, match=message):
            learner_race(FORMULA, data, ("2010Q1", "2010Q1"), learners=learners, tune=tune, **bad)


def test_the_race_dialog_records_its_block_settings():
    from pymetrix.commands.forecasting import RaceLearners

    dialog = RaceLearners(formula=FORMULA, start="2010Q1", end="2010Q2", learners="ols: OLS; tree: DecisionTree, max_depth=[2, 4]",
                          tune_cv="block_holdout", tune_block_rule="politis_white", tune_held_out=3, tune_draws=20)
    assert "tune_cv='block_holdout', tune_block='auto', tune_held_out=3, tune_draws=20" in dialog.to_code()
    imfnow = RaceLearners(formula=FORMULA, start="2010Q1", end="2010Q2", learners="ols: OLS; tree: DecisionTree, max_depth=[2, 4]",
                          tune_cv="block_holdout", tune_block_rule="imfnow")
    assert "tune_block='imfnow'" in imfnow.to_code()
    from pymetrix.commands import TuneLearner

    assert "block='imfnow'" in TuneLearner(FORMULA, "max_depth=[2, 4]", method="DecisionTree", cv="block_holdout",
                                           block_rule="imfnow").to_code()
    fixed = RaceLearners(formula=FORMULA, start="2010Q1", end="2010Q2", learners="ols: OLS; tree: DecisionTree, max_depth=[2, 4]",
                         tune_cv="block_bootstrap", tune_block=5, tune_held_out=3)
    assert "tune_block=5" in fixed.to_code() and "tune_held_out" not in fixed.to_code()  # held out only for held-out blocks
