"""ForecastStore.scores and errors: which rounds are scored and against which release (issue #26)."""

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix.errors import NotFoundError, SpecificationError
from pymetrix.forecasting import ForecastRound, ForecastStore
from pymetrix.vintages import VintageTable


def _data(values):
    frame = pd.DataFrame({"y": values}, index=pd.period_range("2020Q1", periods=len(values), freq="Q"))
    frame.index.name = "time"
    return Dataset.from_frame(frame)


def _round(name, values, made, data_end="2020Q4", start="2021Q1"):
    paths = pd.DataFrame({"y": values}, index=pd.period_range(start, periods=len(values), freq="Q"))
    return ForecastRound(name, paths, made=made, data_end=data_end)


@pytest.fixture
def data():
    return _data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])  # 2020Q1 to 2021Q4


@pytest.fixture
def store(tmp_path):
    s = ForecastStore(tmp_path / "rounds")
    s.save(_round("baseline", [5.5, 6.5, 7.0, 9.0], "2021-01-10T09:00:00"))
    return s


def test_naming_the_baseline_leaves_a_stress_path_out(store, data):
    before = store.scores("y", data)
    store.save(_round("stress", [0.0, 0.0, 0.0, 0.0], "2021-01-11T09:00:00"))
    assert not store.scores("y", data).equals(before)  # every round, as before: the stress path is scored too
    chosen = store.scores("y", data, rounds=["baseline"])
    pd.testing.assert_frame_equal(chosen, before)  # n, MAE, RMSE and bias unchanged
    assert list(chosen["n"]) == [1, 1, 1, 1]
    assert chosen.loc[1, "mean error"] == pytest.approx(-0.5)
    assert store.scores("y", data, rounds="baseline").equals(chosen)
    with pytest.raises(NotFoundError, match="'adverse'"):
        store.scores("y", data, rounds=["baseline", "adverse"])
    with pytest.raises(SpecificationError, match="more than once: baseline"):
        store.errors("y", data, rounds=["baseline", "baseline"])


def test_the_old_call_is_unchanged(store, data):
    # what scores computed before rounds= and outcomes=: every round, the data as given, by horizon
    frame = store.scores("y", data)
    errors = np.array([5.0 - 5.5, 6.0 - 6.5, 7.0 - 7.0, 8.0 - 9.0])
    assert list(frame.index) == [1, 2, 3, 4] and list(frame.columns) == ["n", "RMSE", "MAE", "mean error"]
    assert np.allclose(frame["mean error"], errors) and np.allclose(frame["MAE"], np.abs(errors))
    assert np.allclose(store.scores("y", data, horizons=2)["RMSE"], np.abs(errors[:2]))
    table = store.accuracy("y", data).to_frame()
    assert list(table["n"]) == [1, 1, 1, 1]


def _vintages():
    periods = pd.period_range("2021Q1", periods=2, freq="Q")
    values = pd.DataFrame({"2021-05-01": [1.0, np.nan], "2021-08-01": [2.0, 1.5], "2022-02-01": [3.0, 1.5]}, index=periods)
    return VintageTable("y", values, source="test vintages")


def test_the_outcome_release_is_chosen_and_dated(tmp_path):
    s = ForecastStore(tmp_path / "rounds")
    rnd = _round("baseline", [2.0, 2.0], "2021-01-10T09:00:00")
    s.save(rnd)
    table = _vintages()
    first = s.errors("y", table, outcomes="first")
    latest = s.errors("y", table, outcomes="latest")
    row_first, row_latest = first.iloc[0], latest.iloc[0]
    assert row_first["forecast"] == row_latest["forecast"] == 2.0  # the prediction is the same either way
    assert row_first["error"] == pytest.approx(-1.0) and row_latest["error"] == pytest.approx(1.0)
    assert row_first["release date"] == pd.Timestamp("2021-05-01") and row_latest["release date"] == pd.Timestamp("2022-02-01")
    assert row_first["outcome"] == "first release" and row_latest["outcome"] == "latest"
    assert s.load("baseline").paths.equals(rnd.paths)  # nothing about the round changes
    pd.testing.assert_frame_equal(s.errors("y", table), latest)  # vintages: the latest by default
    assert s.errors("y", {"y": table}, outcomes=1).equals(first)
    assert list(first.columns) == ["round", "made", "data_end", "target", "horizon", "forecast", "model", "actual", "error",
                                   "model error", "outcome", "release date", "excluded"]
    prov = first.attrs["provenance"]
    assert prov.spec["rounds"] == ["baseline"] and prov.spec["outcomes"] == "first release"
    assert prov.method["outcomes"]["source"] == "test vintages" and prov.data_fingerprint


def test_an_unpublished_maturity_is_flagged_not_replaced(tmp_path):
    s = ForecastStore(tmp_path / "rounds")
    s.save(_round("baseline", [2.0, 2.0], "2021-01-10T09:00:00"))
    third = s.errors("y", _vintages(), outcomes=3)
    assert third["excluded"].tolist() == ["", "release 3 not yet published"]  # 2021Q2 has two releases only
    assert np.isnan(third["actual"].iloc[1]) and pd.isna(third["release date"].iloc[1])
    scores = s.scores("y", _vintages(), outcomes=3)
    assert list(scores.index) == [1] and scores.loc[1, "n"] == 1
    prov = scores.attrs["provenance"]
    assert prov.dropped == 1 and prov.dropped_rows["by_reason"] == {"release 3 not yet published": 1}
    with pytest.raises(SpecificationError, match="release number"):
        s.errors("y", _vintages(), outcomes="second")
    with pytest.raises(SpecificationError, match="vintages"):
        s.errors("y", _data([1.0] * 8), outcomes="first")


def test_issued_and_model_paths_are_scored_on_the_same_targets(tmp_path, data):
    s = ForecastStore(tmp_path / "rounds")
    rnd = _round("baseline", [5.5, 6.5, 7.0, 9.0], "2021-01-10T09:00:00").adjust("y", {"2021Q1": -0.5}, reason="judgement")
    s.save(rnd)
    errors = s.errors("y", _data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]))  # 2021Q4 not yet out
    assert errors["excluded"].tolist() == ["", "", "", "no outturn yet"]
    issued, model = s.scores("y", data), s.scores("y", data, path="model")
    assert list(issued.index) == list(model.index) and list(issued["n"]) == list(model["n"])
    assert issued.loc[1, "mean error"] == pytest.approx(5.0 - 5.0) and model.loc[1, "mean error"] == pytest.approx(5.0 - 5.5)
    assert issued.loc[2:, "RMSE"].equals(model.loc[2:, "RMSE"])  # judgement in 2021Q1 only
    assert model.attrs["provenance"].method["path"] == "model"
    assert "Paths: the model's" in " ".join(s.accuracy("y", data, path="model").notes)
    with pytest.raises(SpecificationError, match="path is"):
        s.scores("y", data, path="judged")


def test_an_empty_store_scores_nothing(tmp_path, data):
    s = ForecastStore(tmp_path / "none")
    assert s.scores("y", data).empty and s.errors("y", data).empty
