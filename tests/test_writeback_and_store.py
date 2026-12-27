"""Writing results back into data keeps what the result did not cover, and a forecast store does not keep a stale
record when the round saved under its name has changed.

The cases found (QA review, 4 December 2026): Temporal disaggregation with "add the series to the high-frequency
data" replaced the whole column, so with the indicator missing in the first and last quarter (the fit covering
2020Q1-2022Q4) an existing y = 123 in 2019Q4 and 2023Q1 became missing. ForecastStore.save compared paths, judgement
and the data's end only, so saving a round under the same name with only its note revised returned success and kept
the old note.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")

from pymetrix import VAR, Dataset  # noqa: E402
from pymetrix.commands import Session  # noqa: E402
from pymetrix.commands.disaggregation import Disaggregate  # noqa: E402
from pymetrix.forecasting import ForecastRound, ForecastStore  # noqa: E402

QUARTERS = pd.period_range("2019Q4", "2023Q1", freq="Q")


def _data(existing: bool) -> tuple[Dataset, Dataset]:
    ip = np.linspace(100, 130, len(QUARTERS))
    ip[0] = ip[-1] = np.nan  # the indicator is missing at both ends: the fit covers 2020Q1-2022Q4
    cols = {"ip": ip}
    if existing:
        y = np.full(len(QUARTERS), np.nan)
        y[0] = y[-1] = 123.0
        cols["y"] = y
    high = Dataset.from_frame(pd.DataFrame(cols, index=QUARTERS))
    low = Dataset.from_frame(pd.DataFrame({"y": [440.0, 470.0, 500.0]}, index=pd.period_range("2020", periods=3, freq="Y")))
    return low, high


def _run(existing: bool) -> tuple[Session, dict]:
    low, high = _data(existing)
    s = Session()
    s.objects.update(low=low, data=high)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s.run(Disaggregate("y ~ ip", "low", high="data", method="denton"))
        ns = {"low": low, "data": high}
        exec(s.script(), ns)  # the script replays the same
    return s, ns


@pytest.mark.parametrize("existing", [False, True], ids=["new series", "existing series"])
def test_disaggregation_writes_back_the_fitted_periods_only(existing):
    s, ns = _run(existing)
    fit, y = s["disaggregation"], s["data"].frame["y"]
    assert (str(fit.series.index[0]), str(fit.series.index[-1])) == ("2020Q1", "2022Q4")
    np.testing.assert_allclose(y.loc[fit.series.index].to_numpy(float), fit.series.to_numpy(float), rtol=0, atol=0)
    edges = y.loc[[QUARTERS[0], QUARTERS[-1]]].tolist()
    if existing:
        assert edges == [123.0, 123.0]  # kept: the fit did not cover them
    else:
        assert all(np.isnan(edges))
    np.testing.assert_array_equal(ns["data"].frame["y"].to_numpy(float), y.to_numpy(float))


@pytest.fixture(scope="module")
def rnd():
    data = Dataset.example("sample_macro").with_series(ly="100*log(y)", lc="100*log(c)")
    var = VAR(["ly", "lc"], lags=2).fit(data, span=(None, "2022Q4"))
    return ForecastRound.from_forecast("r", var.forecast(data, ("2023Q1", "2024Q4")), data=data.select(span=(None, "2022Q4")),
                                       notes="baseline").adjust("ly", {"2023Q1": -0.5}, reason="port strike")


def test_saving_the_same_round_again_is_accepted(rnd, tmp_path):
    store = ForecastStore(tmp_path)
    store.save(rnd)
    store.save(rnd)  # a replay: the same round, made again
    store.save(store.load("r"))


def test_a_revised_note_needs_overwrite(rnd, tmp_path):
    from dataclasses import replace

    store = ForecastStore(tmp_path)
    store.save(rnd)
    revised = replace(rnd, notes="baseline, revised after the March data")
    with pytest.raises(FileExistsError, match="a different round"):
        store.save(revised)
    assert store.load("r").notes == "baseline"
    store.save(revised, overwrite=True)
    assert store.load("r").notes == "baseline, revised after the March data"


def test_a_changed_condition_needs_overwrite(rnd, tmp_path):
    from dataclasses import replace

    store = ForecastStore(tmp_path)
    store.save(rnd)
    conditioned = replace(rnd, conditions=({"variable": "lc", "period": "2023Q1", "value": 1.0},))
    with pytest.raises(FileExistsError, match="a different round"):
        store.save(conditioned)
    store.save(conditioned, overwrite=True)
    store.save(conditioned)  # and then the same again
    assert store.load("r").conditions[0]["value"] == 1.0


def test_a_round_for_other_periods_needs_overwrite(rnd, tmp_path):
    """The same values four quarters later are a different round (QA of 0.1.0a24: it was kept, with the old dates)."""
    from dataclasses import replace

    store = ForecastStore(tmp_path)
    store.save(rnd)
    later = rnd.paths.copy()
    later.index = later.index + 4
    base = rnd.base.copy()
    base.index = base.index + 4
    moved = replace(rnd, paths=later, base=base)
    with pytest.raises(FileExistsError, match="a different round"):
        store.save(moved)
    assert str(store.load("r").paths.index[0]) == "2023Q1"
    store.save(moved, overwrite=True)
    assert str(store.load("r").paths.index[0]) == "2024Q1"
    store.save(store.load("r"))  # and saving what was read is still the same round
