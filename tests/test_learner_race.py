"""The learner horse race (pymetrix.learner_race): each learner's backtest the same as ``backtest`` run by hand; the
ranking table's RMSE, MAE, relative RMSE, near ties and ranks computed by hand from those backtests on the common
targets; the combination the same as ``combine_forecasts``; the model confidence set the same as
``forecast_confidence_set``; a failing learner reported and left out; predictions pooled with the latest weights;
SHAP values for the machine-learning fits only; and the settings refused."""

import warnings

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, Equation, backtest, combine_forecasts, learner_race
from pymetrix.errors import SpecificationError

pytest.importorskip("sklearn")

FORMULA = "gc ~ gc[-1] + gy[-1] + gi[-1]"
ORIGINS = ("2017Q1", "2022Q4")


@pytest.fixture(scope="module")
def data():
    return Dataset.example("sample_macro").derive(gc="400*dlog(c)", gy="400*dlog(y)", gi="400*dlog(i)")


@pytest.fixture(scope="module")
def learners():
    from pymetrix.ext.sklearn import NearestNeighbours, RandomForest

    return {"ols": None, "forest": RandomForest(trees=40, seed=3), "neighbours": NearestNeighbours(k=5)}


@pytest.fixture(scope="module")
def race(data, learners):
    return learner_race(FORMULA, data, ORIGINS, learners=learners, horizon=2, combine="inverse_mse", min_history=4)


@pytest.mark.reference("learner_race", ref="hand computation from backtest", what="each learner's backtest; RMSE, MAE, relative RMSE, "
                       "near ties and ranks on the common targets", tol="1e-12")
def test_the_ranking_is_computed_by_hand_from_each_learners_backtest(race, data, learners):
    errors = {}
    for name, method in learners.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = Equation(FORMULA).fit(data) if method is None else Equation(FORMULA).fit(data, method=method)
            bt = backtest(fit, data, ORIGINS, horizon=2, label=name)
        pd.testing.assert_frame_equal(bt.errors, race.backtests[name].errors)
        errors[name] = bt._rows("gc", 2)["error"]
    errors["combination"] = race.combination._rows("gc", 2)["error"]
    common = pd.concat(errors, axis=1, join="inner").dropna()
    assert len(common) == race.table["n"].iloc[0] and len(common) > 15
    rmse = np.sqrt((common**2).mean())
    se = (common**2).std(ddof=1) / (2 * rmse * np.sqrt(len(common)))
    t = race.table
    np.testing.assert_allclose(t["RMSE"].to_numpy(), rmse[t.index].to_numpy(), rtol=1e-12)
    np.testing.assert_allclose(t["MAE"].to_numpy(), common.abs().mean()[t.index].to_numpy(), rtol=1e-12)
    np.testing.assert_allclose(t["relative RMSE"].to_numpy(), (rmse / rmse["ols"])[t.index].to_numpy(), rtol=1e-12)
    best = rmse.drop("combination").idxmin()
    assert race.best == best
    assert list(t["rank"]) == list(rmse[t.index].rank(method="min").astype(int))
    ties = (rmse <= rmse[best] + se[best]) & (rmse.index != best)
    assert list(t["near tie"]) == list(ties[t.index])
    assert race.ranking == list(rmse.sort_values().index)
    assert race.targets == (str(common.index[0]), str(common.index[-1]))
    assert race.benchmark == "ols" and race.failed == {}


def test_the_combination_is_combine_forecasts_of_the_backtests(race):
    pooled = combine_forecasts(race.backtests, method="inverse_mse", min_history=4)
    pd.testing.assert_frame_equal(pooled.errors, race.combination.errors)
    pd.testing.assert_frame_equal(pooled.weights, race.combination.weights)


def test_an_anchored_guarded_combination_passes_through(data, learners):
    race = learner_race(FORMULA, data, ORIGINS, learners=learners, horizon=1, anchor="ols", guard_loss=3, mcs=False)
    pooled = combine_forecasts(race.backtests, method="inverse_mse", anchor="ols", guard_loss=3)
    pd.testing.assert_frame_equal(pooled.errors, race.combination.errors)
    assert "MCS p-value" not in race.table.columns
    assert "anchored on ols" in race.combination.label


def test_the_model_confidence_set_is_forecast_confidence_set(race):
    pytest.importorskip("arch")
    from pymetrix import forecast_confidence_set

    mcs = forecast_confidence_set({**race.backtests, "combination": race.combination}, "gc", 2, alpha=0.1).to_frame()
    np.testing.assert_allclose(race.table["MCS p-value"].to_numpy(), mcs["MCS p-value"].reindex(race.table.index).to_numpy())
    assert list(race.table["in set"]) == list(race.table["MCS p-value"] >= 0.1)
    assert "model confidence set" in "\n".join(race.summary().notes)


def test_a_learner_that_fails_is_reported_and_left_out(data, learners):
    race = learner_race(FORMULA, data, ORIGINS, learners={**learners, "broken": "no such method"}, horizon=1, mcs=False)
    assert set(race.failed) == {"broken"} and "broken" not in race.table.index and "broken" not in race.backtests
    assert any("Left out: broken" in n for n in race.summary().notes)
    with pytest.raises(SpecificationError, match="fewer than two"):
        learner_race(FORMULA, data, ORIGINS, learners={"ols": None, "broken": "no such method"}, mcs=False)


def test_predictions_are_pooled_with_the_latest_weights(race, data):
    span = ("2023Q1", "2024Q4")
    frame = race.predict(data, span)
    for name, fit in race.fits.items():
        pd.testing.assert_series_equal(frame[name], fit.predict(data, span), check_names=False)
    w = race.combination.weights
    w = w[(w["variable"] == "gc") & (w["horizon"] == 2)]
    last = w[w["origin"] == w["origin"].iloc[-1]].set_index("member")["weight"]
    assert last.sum() == pytest.approx(1)
    np.testing.assert_allclose(frame["combination"].to_numpy(), (frame[list(last.index)] * last).sum(axis=1).to_numpy(), rtol=1e-12)


def test_shap_values_are_for_the_machine_learning_fits(race):
    pytest.importorskip("shap")
    out = race.shap(top=3)
    assert "forest" in out and "ols" not in out
    with pytest.raises(SpecificationError, match="not a machine-learning fit"):
        race.shap("ols")


def test_the_summary_view_and_plot(race):
    text = str(race.summary())
    assert "Learner race" in text and f"Best: {race.best}" in text and "relative RMSE: to ols" in text
    assert race.to_frame() is race.table
    assert race.plot() is not None
    assert race.provenance.method["race"]["best"] == race.best


def test_settings_are_refused(data, learners):
    with pytest.raises(SpecificationError, match="at least two"):
        learner_race(FORMULA, data, ORIGINS, learners={"ols": None})
    with pytest.raises(SpecificationError, match="anchor must be one"):
        learner_race(FORMULA, data, ORIGINS, learners=learners, anchor="lasso")
    with pytest.raises(SpecificationError, match="benchmark must be one"):
        learner_race(FORMULA, data, ORIGINS, learners=learners, benchmark="lasso")
    with pytest.raises(SpecificationError, match="horizon"):
        learner_race(FORMULA, data, ORIGINS, learners=learners, horizon=0)
    with pytest.raises(SpecificationError, match="alpha"):
        learner_race(FORMULA, data, ORIGINS, learners=learners, alpha=1.5)


def test_the_view_has_the_summary_each_backtest_and_the_weights(race):
    from pymetrix.views import view_sections

    titles = [t for t, _ in view_sections(race)]
    assert titles[0] == "Summary" and "Weights" in titles and "Backtest: forest" in titles and "Provenance" in titles


def test_the_dialog_records_a_call_that_replays(data, race):
    from pymetrix.commands import Session
    from pymetrix.commands.forecasting import RaceLearners

    session = Session()
    session.objects["data"] = data
    dialog = RaceLearners(formula=FORMULA, start=ORIGINS[0], end=ORIGINS[1], horizon=2,
                          learners="ols: OLS; forest: RandomForest, trees=40, seed=3; neighbours: NearestNeighbours, k=5")
    assert dialog.validate(session) == []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session.run(dialog)
        code = session.history[-1].code
        assert code == ("race = learner_race('gc ~ gc[-1] + gy[-1] + gi[-1]', data, ('2017Q1', '2022Q4'), learners={'ols': None, "
                        "'forest': RandomForest(trees=40, seed=3), 'neighbours': NearestNeighbours(k=5)}, horizon=2)")
        namespace = dict(session.namespace) | {"data": data}
        exec(code, namespace)
    pd.testing.assert_frame_equal(namespace["race"].table, race.table)
    pd.testing.assert_frame_equal(session["race"].table, race.table)


def test_the_dialog_refuses_bad_learners(data):
    from pymetrix.commands import Session
    from pymetrix.commands.forecasting import RaceLearners

    session = Session()
    session.objects["data"] = data
    one = RaceLearners(formula=FORMULA, start="2017Q1", end="2022Q4", learners="ols: OLS")
    assert "give at least two learners" in one.validate(session)
    twice = RaceLearners(formula=FORMULA, start="2017Q1", end="2022Q4", learners="a: OLS; a: RandomForest")
    assert "give each learner its own name (not 'combination')" in twice.validate(session)
    unknown = RaceLearners(formula=FORMULA, start="2017Q1", end="2022Q4", learners="a: OLS; b: Nonsense", anchor="c", guard_loss=0.5)
    assert unknown.validate(session) == ["b: unknown method 'Nonsense'", "the anchor c is not one of the learners",
                                         "the loss guard is at least 1 (or 0 for none)"]
    bad = RaceLearners(formula=FORMULA, start="2017Q1", end="2022Q4", learners="a: OLS; b: RandomForest, nonsense=1")
    assert any(e.startswith("settings:") for e in bad.validate(session))


def test_a_penalised_learner_races_on_a_transformed_left_hand_side():
    from pymetrix.ext.sklearn import Lasso

    data = Dataset.example("sample_macro")
    race = learner_race("dlog(c) ~ dlog(c)[-1] + dlog(y)[-1]", data, ORIGINS, learners={"ols": None, "lasso": Lasso()}, mcs=False)
    assert race.failed == {} and set(race.table.index) == {"ols", "lasso", "combination"}
    assert race.variable == "c" and race.table["RMSE"].notna().all()
