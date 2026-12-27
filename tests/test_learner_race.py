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

    mcs = forecast_confidence_set({**race.backtests, "combination": race.combination}, "gc", horizon=2, alpha=0.1).to_frame()
    np.testing.assert_allclose(race.table["MCS p-value"].to_numpy(), mcs["MCS p-value"].reindex(race.table.index).to_numpy())
    assert list(race.table["in set"]) == list(race.table["MCS p-value"] >= 0.1)
    assert "model confidence set" in "\n".join(race.summary().notes)


def test_a_learner_that_fails_is_reported_and_left_out(data, learners):
    race = learner_race(FORMULA, data, ORIGINS, learners={**learners, "broken": "no such method"}, horizon=1, mcs=False)
    assert set(race.failed) == {"broken"} and "broken" not in race.table.index and "broken" not in race.backtests
    assert any("Left out: broken" in n for n in race.summary().notes)
    assert "No model confidence set: not requested (mcs=False)." in race.summary().notes  # not "needs the arch package"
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


TUNED_ORIGINS = ("2019Q1", "2020Q4")


@pytest.fixture(scope="module")
def tuned(data):
    from pymetrix.ext.sklearn import ElasticNet, RandomForest

    learners = {"ols": None, "enet": ElasticNet(folds=4), "forest": RandomForest(trees=30, seed=3, folds=4)}
    grids = {"enet": {"alpha": [0.01, 0.3, 3.0], "l1_ratio": [0.2, 0.9]}, "forest": {"min_leaf": [2, 8]}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return learner_race(FORMULA, data, TUNED_ORIGINS, learners=learners, tune=grids, mcs=False), learners, grids


def test_a_tuned_learner_is_searched_again_at_every_origin_on_the_past_only(data, tuned):
    from pymetrix import tune_learner

    race, learners, grids = tuned
    start = str(data.frame.index[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in ("enet", "forest"):
            settings = race.settings[name]
            assert list(settings.index) == [str(p) for p in pd.period_range(*TUNED_ORIGINS, freq="Q")]
            for origin in ("2019Q1", "2020Q2"):  # the search run by hand on the periods up to the origin
                own = tune_learner(FORMULA, data, learners[name], grids[name], span=(start, origin))
                assert settings.loc[origin].to_dict() == own.best
                forecast = own.fit.forecast(data, (str(pd.Period(origin) + 1),) * 2, dynamic=True).frame["forecast"].iloc[0]
                row = race.backtests[name].errors.query("origin == @origin and horizon == 1")
                assert row["forecast"].iloc[0] == pytest.approx(forecast, abs=1e-12)
            whole = tune_learner(FORMULA, data, learners[name], grids[name])
            assert race.tuning[name].best == whole.best
            assert race.fits[name].predict(data).equals(whole.fit.predict(data))
    assert "Tuned: enet, its settings (alpha, l1_ratio) chosen again at every origin" in str(race.summary())
    from pymetrix.views import sections

    assert {"Settings: enet", "Settings: forest"} <= {s[0] for s in sections(race)}


def test_a_tuned_rolling_window_searches_the_last_periods(data):
    from pymetrix import tune_learner
    from pymetrix.ext.sklearn import RandomForest

    learners = {"ols": None, "forest": RandomForest(trees=30, seed=3, folds=3)}
    grid = {"min_leaf": [2, 8]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        race = learner_race(FORMULA, data, ("2020Q1", "2020Q2"), learners=learners, tune={"forest": grid}, window=40, mcs=False)
        own = tune_learner(FORMULA, data, learners["forest"], grid, span=("2010Q3", "2020Q2"))
    assert race.settings["forest"].loc["2020Q2"].to_dict() == own.best
    row = race.backtests["forest"].errors.query("origin == '2020Q2' and horizon == 1")
    assert row["forecast"].iloc[0] == pytest.approx(own.fit.forecast(data, ("2020Q3", "2020Q3"), dynamic=True).frame["forecast"].iloc[0], abs=1e-12)


def test_tuning_settings_are_refused(data, learners):
    for tune, match in (({"nobody": {"k": [1]}}, "not in the race"), ({"ols": {"alpha": [1.0]}}, "least squares"),
                        ({"forest": {}}, "is a grid"), ({"forest": {"min_leaf": []}}, "at least one value")):
        with pytest.raises(SpecificationError, match=match):
            learner_race(FORMULA, data, ORIGINS, learners=learners, tune=tune)
    with pytest.raises(SpecificationError, match="tune_cv"):
        learner_race(FORMULA, data, ORIGINS, learners=learners, tune={"forest": {"min_leaf": [2]}}, tune_cv="kfold")


def test_settings_given_as_lists_are_tuned_by_the_dialog(data, tuned):
    from pymetrix.commands import Session
    from pymetrix.commands.forecasting import RaceLearners

    race = tuned[0]
    session = Session()
    session.objects["data"] = data
    dialog = RaceLearners(formula=FORMULA, start=TUNED_ORIGINS[0], end=TUNED_ORIGINS[1], mcs=False,
                          learners="ols: OLS; enet: ElasticNet, folds=4, alpha=[0.01, 0.3, 3.0], l1_ratio=[0.2, 0.9]; "
                                   "forest: RandomForest, trees=30, seed=3, folds=4, min_leaf=[2, 8]")
    assert dialog.validate(session) == []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session.run(dialog)
    code = session.history[-1].code
    assert "tune={'enet': {'alpha': [0.01, 0.3, 3.0], 'l1_ratio': [0.2, 0.9]}, 'forest': {'min_leaf': [2, 8]}}" in code
    assert "'enet': ElasticNet(folds=4)" in code
    pd.testing.assert_frame_equal(session["race"].table, race.table)
    mixed = RaceLearners(formula=FORMULA, start="2017Q1", end="2022Q4", learners="a: OLS; b: ElasticNet, alpha=[0.1, 1]",
                         tune_cv="block_bootstrap")
    assert mixed.validate(session) == []  # a penalised regression is tuned on expanding windows in a block race
    assert "tune_cv='block_bootstrap'" in mixed.to_code() and "tune_block" not in mixed.to_code()


@pytest.mark.reference("tune_learner", ref="hand computation by refitting", what="a penalised regression's cross-validated RMSE "
                       "on the expanding windows", tol="1e-12")
def test_a_penalised_regression_is_tuned_by_refitting_on_the_expanding_windows(data):
    from pymetrix import tune_learner
    from pymetrix.ext.sklearn import ElasticNet, time_series_folds

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search = tune_learner(FORMULA, data, ElasticNet(folds=4), {"alpha": [0.05, 2.0], "l1_ratio": [0.5]})
        fit = Equation(FORMULA).fit(data, method=ElasticNet(alpha=2.0, l1_ratio=0.5, folds=4))
        periods = fit.resid.index
        y = fit.resid + fit.fitted
        errors = []
        for train, test in time_series_folds(len(periods), 4):
            sub = Equation(FORMULA).fit(data, span=(str(periods[train[0]]), str(periods[train[-1]])),
                                        method=ElasticNet(alpha=2.0, l1_ratio=0.5, folds=4))
            errors.append(y.iloc[test] - sub.predict(data, (str(periods[test[0]]), str(periods[test[-1]]))))
    e = pd.concat(errors).to_numpy(float)
    row = search.results.set_index("alpha").loc[2.0]
    assert row["cross-validated RMSE"] == pytest.approx(float(np.sqrt(np.mean(e**2))), abs=1e-12)
    assert search.results["rank"].tolist() == list(search.results["cross-validated RMSE"].rank(method="first").astype(int))
    with pytest.raises(SpecificationError, match="expanding windows"):
        tune_learner(FORMULA, data, ElasticNet(), {"alpha": [1.0]}, cv="block_bootstrap")


def test_retuning_every_k_origins_keeps_the_latest_choice_in_between(data):
    from pymetrix import tune_learner
    from pymetrix.ext.sklearn import RandomForest

    learners = {"ols": None, "forest": RandomForest(trees=30, seed=3, folds=3)}
    grid = {"min_leaf": [2, 8], "max_features": [0.5, 1.0]}
    start = str(data.frame.index[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        race = learner_race(FORMULA, data, ("2019Q1", "2020Q2"), learners=learners, tune={"forest": grid}, retune_every=3, mcs=False)
        searched = {o: tune_learner(FORMULA, data, learners["forest"], grid, span=(start, o)).best for o in ("2019Q1", "2019Q4")}
    settings = race.settings["forest"]
    for origin, used in (("2019Q1", "2019Q1"), ("2019Q2", "2019Q1"), ("2019Q3", "2019Q1"), ("2019Q4", "2019Q4"), ("2020Q2", "2019Q4")):
        assert settings.loc[origin].to_dict() == searched[used]
    from dataclasses import replace

    own = Equation(FORMULA).fit(data, span=(start, "2020Q1"), method=replace(learners["forest"], **searched["2019Q4"]))
    row = race.backtests["forest"].errors.query("origin == '2020Q1' and horizon == 1")
    assert row["forecast"].iloc[0] == pytest.approx(own.forecast(data, ("2020Q2", "2020Q2"), dynamic=True).frame["forecast"].iloc[0], abs=1e-12)


def test_searches_in_several_processes_give_the_same_race(data, tuned):
    from pymetrix.ext.sklearn import ElasticNet, RandomForest

    race, _, grids = tuned
    learners = {"ols": None, "enet": ElasticNet(folds=4), "forest": RandomForest(trees=30, seed=3, folds=4)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parallel = learner_race(FORMULA, data, TUNED_ORIGINS, learners=learners, tune=grids, mcs=False, workers=2)
    pd.testing.assert_frame_equal(parallel.table, race.table)
    for name in grids:
        pd.testing.assert_frame_equal(parallel.settings[name], race.settings[name])
        assert parallel.tuning[name].best == race.tuning[name].best


def test_a_search_whose_process_dies_runs_here_and_gives_the_same_race(data, tuned):
    """A process that dies (out of memory, a library's crash) does not end the race: the searches it had not finished
    run in this process, with a warning, and each is seeded, so the race is the one run in a single process."""
    import os
    from dataclasses import dataclass

    from pymetrix.ext.sklearn import ElasticNet, RandomForest

    @dataclass(frozen=True)
    class DiesInAWorker(RandomForest):
        def __reduce__(self):  # unpickled only in a worker process, which this ends at once
            return os._exit, (3,)

    race, _, grids = tuned
    learners = {"ols": None, "enet": ElasticNet(folds=4), "forest": DiesInAWorker(trees=30, seed=3, folds=4)}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        survived = learner_race(FORMULA, data, TUNED_ORIGINS, learners=learners, tune=grids, mcs=False, workers=2)
    assert any("failed in its process" in str(w.message) and "ran in this process instead" in str(w.message) for w in caught)
    pd.testing.assert_frame_equal(survived.table, race.table)
    for name in grids:
        pd.testing.assert_frame_equal(survived.settings[name], race.settings[name])
        assert survived.tuning[name].best == race.tuning[name].best


def test_a_learner_whose_search_fails_is_left_out(data, learners):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        race = learner_race(FORMULA, data, ("2021Q1", "2021Q2"), learners=learners, tune={"forest": {"min_leaf": [0]}}, mcs=False)
    assert "forest" not in race.fits and race.failed["forest"].startswith("SpecificationError: the settings search")
    for bad in ({"retune_every": 0}, {"workers": 1.5}, {"retune_every": True}):
        with pytest.raises(SpecificationError, match="whole number"):
            learner_race(FORMULA, data, ORIGINS, learners=learners, tune={"forest": {"min_leaf": [2]}}, **bad)


def test_the_dialog_passes_retuning_and_processes():
    from pymetrix.commands.forecasting import RaceLearners

    dialog = RaceLearners(formula=FORMULA, start="2019Q1", end="2020Q4", retune_every=4, workers=3,
                          learners="ols: OLS; forest: RandomForest, min_leaf=[2, 8]")
    code = dialog.to_code()
    assert "tune={'forest': {'min_leaf': [2, 8]}}, retune_every=4, workers=3" in code
    plain = RaceLearners(formula=FORMULA, start="2019Q1", end="2020Q4", retune_every=4, learners="ols: OLS; forest: RandomForest")
    assert "retune_every" not in plain.to_code()  # nothing to tune: nothing to re-tune


def test_searches_in_processes_need_no_main_guard_in_the_calling_script(tmp_path):
    import subprocess
    import sys

    script = tmp_path / "race.py"  # no if __name__ == "__main__": as in exported scripts
    script.write_text(
        "import warnings\nwarnings.simplefilter('ignore')\n"
        "from pymetrix import Dataset, learner_race\nfrom pymetrix.ext.sklearn import RandomForest\n"
        "data = Dataset.example('sample_macro').derive(gc='400*dlog(c)', gy='400*dlog(y)', gi='400*dlog(i)')\n"
        f"race = learner_race({FORMULA!r}, data, ('2019Q1', '2019Q2'), learners={{'ols': None, 'forest': "
        "RandomForest(trees=10, seed=3, folds=3)}, tune={'forest': {'min_leaf': [2, 8]}}, mcs=False, workers=2)\n"
        "print('ok', sorted(race.failed), len(race.settings['forest']))\n")
    out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().endswith("ok [] 2")


R_AR1 = {  # R 4.3.3: arima(gc[1:n], order = c(1, 0, 0), method = "ML"); predict(n.ahead = 1), gc = 400*dlog(c) from 2000Q2
    "2019Q1": 2.5042138294, "2019Q2": 3.4648070916, "2019Q3": 3.1307534105,
    "2019Q4": 3.7968085461, "2020Q1": 5.1835647008, "2020Q2": 4.9627153299,
}


@pytest.mark.reference("learner_race", ref="R arima (recorded)", what="an AR(1) entry's one-step forecasts by exact maximum "
                       "likelihood, refitted at each origin", tol="1e-3")
def test_an_ar1_by_maximum_likelihood_runs_in_the_race_as_benchmark_and_anchor(data):
    from pymetrix import SARIMA

    learners = {"ols": None, "AR(1)": SARIMA(series="gc")}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        race = learner_race(FORMULA, data, ("2019Q1", "2020Q2"), learners=learners, benchmark="AR(1)", anchor="AR(1)", mcs=False)
        own = backtest(SARIMA(series="gc").fit(data), data, ("2019Q1", "2020Q2"), horizon=1, label="AR(1)")
    assert race.failed == {}
    errors = race.backtests["AR(1)"].errors.query("horizon == 1").set_index("origin")["forecast"]
    for origin, value in R_AR1.items():
        assert errors[origin] == pytest.approx(value, abs=1e-3)
    pd.testing.assert_series_equal(errors, own.errors.query("horizon == 1").set_index("origin")["forecast"])
    assert race.table.loc["AR(1)", "relative RMSE"] == 1.0
    predicted = race.predict(data, ("2019Q1", "2019Q4"))
    fitted = race.fits["AR(1)"].fitted
    for period in ("2019Q1", "2019Q4"):
        assert predicted.loc[pd.Period(period), "AR(1)"] == pytest.approx(float(fitted.loc[pd.Period(period)]))


def test_a_model_must_forecast_the_equations_outcome_and_is_not_tuned(data, learners):
    from pymetrix import SARIMA

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        race = learner_race(FORMULA, data, ("2021Q1", "2021Q2"), learners={**learners, "AR(1) of gy": SARIMA(series="gy")}, mcs=False)
    assert "'gy'" in race.failed["AR(1) of gy"] and "left-hand side" in race.failed["AR(1) of gy"]
    with pytest.raises(SpecificationError, match="forecasting model"):
        learner_race(FORMULA, data, ("2021Q1", "2021Q2"), learners={"ols": None, "AR(1)": SARIMA(series="gc")},
                     tune={"AR(1)": {"trend": ["c", "n"]}})


def test_the_dialog_adds_an_ar1_of_the_outcome(data):
    from pymetrix.commands.forecasting import RaceLearners
    from pymetrix.commands.session import Session

    session = Session()
    session.objects["data"] = data
    dialog = RaceLearners(formula=FORMULA, start="2019Q1", end="2019Q4", learners="ols: OLS; AR(1): AR(1)", benchmark="AR(1)")
    assert dialog.validate(session) == []
    assert "learners={'ols': None, 'AR(1)': SARIMA(series='gc')}, benchmark='AR(1)'" in dialog.to_code()
    transformed = RaceLearners(formula="400*dlog(c) ~ gy[-1]", start="2019Q1", end="2019Q4", learners="ols: OLS; AR(1): AR(1)")
    assert any("outcome to be a series" in e for e in transformed.validate(session))
    with_settings = RaceLearners(formula=FORMULA, start="2019Q1", end="2019Q4", learners="ols: OLS; AR(1): AR(1), trend=n")
    assert any("takes no settings" in e for e in with_settings.validate(session))


def test_exponential_smoothing_and_the_theta_method_join_the_race(data):
    from pymetrix import ExponentialSmoothing, Theta

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        race = learner_race(FORMULA, data, ("2019Q1", "2019Q4"), learners={"ols": None, "ets": ExponentialSmoothing("gc"), "theta": Theta("gc")},
                            mcs=False)
        own = backtest(Theta("gc").fit(data), data, ("2019Q1", "2019Q4"), horizon=1)
    assert race.failed == {}
    np.testing.assert_allclose(race.backtests["theta"].errors.query("horizon == 1")["forecast"].to_numpy(),
                               own.errors.query("horizon == 1")["forecast"].to_numpy())
    predicted = race.predict(data, ("2019Q1", "2019Q2"))
    assert predicted["theta"].isna().all() and predicted["ets"].notna().all()  # the theta fit keeps no fitted values


def test_ranking_by_the_densities_crps_or_log_score(data):
    from pymetrix import SARIMA
    from pymetrix.ext.sklearn import RandomForest

    learners = {"ols": None, "forest": RandomForest(trees=20, seed=1), "AR(1)": SARIMA(series="gc")}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        races = {s: learner_race(FORMULA, data, ("2016Q1", "2019Q4"), learners=learners, score=s, mcs=False)
                 for s in ("rmse", "crps", "log_score")}
    plain = races["rmse"]
    targets = pd.PeriodIndex([pd.Period(t) for t in pd.period_range(*plain.targets, freq="Q")])
    for name, bt in {**plain.backtests, "combination": plain.combination}.items():  # the means by hand on the common targets
        rows = bt._rows(plain.variable, 1).reindex(targets)
        assert plain.table.loc[name, "CRPS"] == pytest.approx(rows["crps"].mean(), rel=1e-12)
        assert plain.table.loc[name, "log score"] == pytest.approx(rows["log score"].mean(), rel=1e-12)
    for score, column, lower in (("crps", "CRPS", True), ("log_score", "log score", False)):
        race = races[score]
        expected = race.table[column].rank(method="min", ascending=lower).astype(int)
        pd.testing.assert_series_equal(race.table["rank"], expected, check_names=False)
        learners_only = race.table.drop(index="combination")[column]
        assert race.best == (learners_only.idxmin() if lower else learners_only.idxmax())
        se = race.table[f"se ({column})"]
        values = race.table.loc[race.best, column]
        near = race.table[column] <= values + se[race.best] if lower else race.table[column] >= values - se[race.best]
        assert list(race.table["near tie"]) == list(near & (race.table.index != race.best))
        assert race.ranking[0] == race.table["rank"].idxmin()
        assert race.provenance.method["race"]["score"] == score
    with pytest.raises(SpecificationError, match="'rmse', 'crps' or 'log_score'"):
        learner_race(FORMULA, data, ("2019Q1", "2019Q2"), learners=learners, score="mae")


def test_density_scores_beyond_one_step_only_where_every_entry_has_one(data):
    """A learner's dynamic forecast has no density beyond one step: ranking by CRPS is refused, and the RMSE ranking
    leaves the density columns out rather than averaging missing scores."""
    from pymetrix import SARIMA
    from pymetrix.ext.sklearn import RandomForest

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(SpecificationError, match="at horizon 2; none for forest"):
            learner_race(FORMULA, data, ("2016Q1", "2019Q4"), learners={"ols": None, "forest": RandomForest(trees=20, seed=1)},
                         horizon=2, score="crps", mcs=False)
        plain = learner_race(FORMULA, data, ("2016Q1", "2019Q4"), learners={"ols": None, "forest": RandomForest(trees=20, seed=1)},
                             horizon=2, mcs=False)
        linear = learner_race(FORMULA, data, ("2016Q1", "2019Q4"), learners={"ols": None, "AR(1)": SARIMA(series="gc")},
                              horizon=2, score="crps", mcs=False)
    assert "CRPS" not in plain.table.columns and plain.table["rank"].notna().all()
    assert linear.table["CRPS"].notna().all() and linear.table["log score"].notna().all()
    assert sorted(linear.table["rank"]) == sorted(linear.table["CRPS"].rank(method="min").astype(int))


def test_the_dialog_ranks_by_crps():
    from pymetrix.commands.forecasting import RaceLearners

    dialog = RaceLearners(formula=FORMULA, start="2019Q1", end="2019Q4", learners="ols: OLS; AR(1): AR(1)", score="crps")
    assert "score='crps'" in dialog.to_code()
    assert "score=" not in RaceLearners(formula=FORMULA, start="2019Q1", end="2019Q4", learners="ols: OLS; AR(1): AR(1)").to_code()


def test_a_learner_whose_library_is_missing_stops_the_race_with_what_to_install(data):
    """A library not installed is not a learner's failure: the race raises the ImportError that names the extra,
    rather than leaving the learner out (and, with too few left, failing with a message that hides it)."""

    class NotInstalled:
        def fit(self, data, **kw):
            raise ImportError('this feature uses sklearn: pip install "pymetrix[ml]"')

    with pytest.raises(ImportError, match=r'pip install "pymetrix\[ml\]"'):
        learner_race(FORMULA, data, ("2019Q1", "2019Q2"), learners={"ols": None, "forest": NotInstalled()}, mcs=False)
