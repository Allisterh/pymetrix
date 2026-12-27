"""What changed between two forecast rounds, beyond the numbers (independent QA, December 2026: "extend
ForecastStore.compare() with changes in inputs, fit settings, conditions, and judgement")."""

import json
import warnings
from dataclasses import replace

import pytest

pytest.importorskip("statsmodels")

from pymetrix import VAR, Dataset  # noqa: E402
from pymetrix.forecasting import ForecastRound, ForecastStore  # noqa: E402


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    data = Dataset.example("sample_macro").with_series(ly="100*log(y)", lc="100*log(c)")
    early = data.select(span=(None, "2022Q4"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        v1 = VAR(["ly", "lc"], lags=2).fit(early, span=("2000Q1", "2019Q4"))
        v2 = VAR(["ly", "lc"], lags=3).fit(data, span=("2000Q1", "2022Q4"))
        r1 = ForecastRound.from_forecast("Q1", v1.forecast(early, ("2023Q1", "2024Q4")), data=early, notes="baseline")
        r1 = r1.adjust("ly", {"2023Q1": -0.5}, reason="port strike")
        r2 = ForecastRound.from_forecast("Q2", v2.forecast(data, ("2023Q2", "2025Q1"), coverage=0.8), data=data, notes="new data")
        r2 = r2.adjust("ly", {"2023Q2": -0.3}, reason="strike fading")
        same = replace(r1, name="Q1 again")
    s = ForecastStore(tmp_path_factory.mktemp("rounds"))
    for r in (r1, r2, same):
        s.save(r)
    return s


def _rows(table):
    return {(r[0], r[1]): (r[2], r[3]) for r in table.rows}


def test_what_changed_item_by_item(store):
    rows = _rows(store.changes("Q1", "Q2"))
    assert rows[("data", "data to")] == ("2022Q4", "2023Q1")
    assert ("data", "data used (fingerprint)") in rows
    assert rows[("model", "specification: lags")] == ("2", "3")
    assert rows[("model", "estimated on")] == ("2000Q3 to 2019Q4", "2000Q4 to 2022Q4")
    assert rows[("forecast", "setting: coverage")] == ("0.95", "0.8")
    assert rows[("forecast", "periods")] == ("2023Q1 to 2024Q4", "2023Q2 to 2025Q1")
    assert "port strike" in rows[("judgement", "ly 2023Q1 removed")][0]
    assert "strike fading" in rows[("judgement", "ly 2023Q2 added")][1]
    assert rows[("notes", "notes")] == ("baseline", "new data")
    assert ("model", "specification: variables") not in rows  # unchanged items are not listed


def test_compare_keeps_its_table_and_says_what_changed(store):
    table = store.compare("Q1", "Q2", variables=["ly"])
    assert "ly revision" in table.to_frame().columns
    assert table.notes[0] == "What changed: data, model, forecast, judgement, notes (see changes())."
    assert any("specification: lags: 2 → 3" in n for n in table.notes)


def test_identical_rounds(store):
    table = store.changes("Q1", "Q1 again")
    assert table.rows == [["unchanged", "", "", ""]]
    assert store.compare("Q1", "Q1 again").notes[0] == "Nothing recorded changed between the rounds but the paths."


def test_a_condition_changed(store, tmp_path):
    a = store.load("Q1")
    s = ForecastStore(tmp_path)
    s.save(replace(a, name="held", conditions=({"variable": "lc", "period": "2023Q1", "value": 1.0},)))
    s.save(replace(a, name="held more", conditions=({"variable": "lc", "period": "2023Q1", "value": 1.5},)))
    assert _rows(s.changes("held", "held more"))[("conditions", "lc 2023Q1 value")] == ("1", "1.5")


def test_rounds_saved_before_lineage_say_not_recorded(store, tmp_path):
    s = ForecastStore(tmp_path)
    for name in ("Q1", "Q2"):
        s.save(replace(store.load(name), name=name))
        record = json.loads((tmp_path / f"{name}.json").read_text(encoding="utf-8"))
        record.pop("provenance")
        (tmp_path / f"{name}.json").write_text(json.dumps(record), encoding="utf-8")
    rows = _rows(s.changes("Q1", "Q2"))
    assert rows[("data", "data to")] == ("2022Q4", "2023Q1")
    assert ("model", "estimated on") not in rows  # not recorded on either side: nothing to compare


# QA review, December 2026, R1: the same fitted equation and GDP history, with the cost assumption raised by 0.5 in the
# first forecast quarter, moved the GDP path but the comparison said "Nothing recorded changed between the rounds but
# the paths": the forecast's record fingerprinted the data only up to the cutoff, not the inputs it read over the
# forecast span. R2: two judgement entries on one quarter, only the first one's reason revised, read "unchanged".

_HIST = ("2005Q1", "2025Q4")
_AHEAD = ("2026Q1", "2026Q4")


@pytest.fixture(scope="module")
def cost_rounds(tmp_path_factory):
    import numpy as np
    import pandas as pd

    from pymetrix import Equation

    history, ahead = pd.period_range(*_HIST, freq="Q"), pd.period_range(*_AHEAD, freq="Q")
    rng = np.random.default_rng(771)
    x = rng.standard_normal(len(history) + len(ahead))
    y = np.r_[0.4 + 1.6 * x[:len(history)] + rng.normal(scale=0.1, size=len(history)), [np.nan] * len(ahead)]
    frame = pd.DataFrame({"gdp": y, "cost": x}, index=history.append(ahead))
    shocked = frame.copy()
    shocked.loc[ahead[0], "cost"] += 0.5
    baseline, alternate = Dataset.from_frame(frame), Dataset.from_frame(shocked)
    fit = Equation("gdp ~ cost").fit(baseline)
    s = ForecastStore(tmp_path_factory.mktemp("cost_rounds"))
    rounds = {}
    for name, data in (("cost baseline", baseline), ("cost revised", alternate), ("cost again", baseline)):
        rounds[name] = ForecastRound.from_forecast(name, fit.forecast(data, _AHEAD), data=data, as_name="gdp", made="2026-01-30")
        s.save(rounds[name])
    return s, rounds, fit.params.as_dict()["cost"]


def test_a_changed_forecast_input_is_named(cost_rounds):
    s, rounds, slope = cost_rounds
    revision = s.revisions("cost baseline", "cost revised")["gdp revision"].to_numpy()
    assert revision == pytest.approx([0.5 * slope, 0, 0, 0], abs=1e-10)
    assert rounds["cost revised"].provenance.method["forecast"]["inputs"]["cost"]["periods"] == list(_AHEAD)
    rows = _rows(s.changes("cost baseline", "cost revised"))
    before, after = rows[("forecast inputs", "forecast-span values of cost")]
    assert before.startswith("2026Q1 to 2026Q4") and after.startswith("2026Q1 to 2026Q4") and before != after
    assert ("data", "data used (fingerprint)") not in rows  # the history up to the cutoff is the same
    notes = s.compare("cost baseline", "cost revised").notes
    assert notes[0] == "What changed: forecast inputs (see changes())."
    assert "forecast inputs: the forecast-span values of cost changed (2026Q1 to 2026Q4)" in notes


def test_the_same_forecast_inputs_are_unchanged(cost_rounds):
    s, _, _ = cost_rounds
    assert s.changes("cost baseline", "cost again").rows == [["unchanged", "", "", ""]]
    assert s.compare("cost baseline", "cost again").notes[0] == "Nothing recorded changed between the rounds but the paths."


def test_a_lagged_input_before_the_cutoff_is_named(tmp_path):
    """``cost[-1]`` reads 2025Q4 for a forecast from 2026Q1: a revision to that value alone moves the path, and the
    window recorded reaches back to it (the history fingerprint covers the target's data only)."""
    import numpy as np
    import pandas as pd

    from pymetrix import Equation

    history, ahead = pd.period_range(*_HIST, freq="Q"), pd.period_range(*_AHEAD, freq="Q")
    rng = np.random.default_rng(772)
    x = rng.standard_normal(len(history) + len(ahead))
    y = np.r_[np.nan, 0.4 + 1.6 * x[:len(history) - 1] + rng.normal(scale=0.1, size=len(history) - 1), [np.nan] * len(ahead)]
    frame = pd.DataFrame({"gdp": y, "cost": x}, index=history.append(ahead))
    revised = frame.copy()
    revised.loc[history[-1], "cost"] += 0.5  # before the cutoff: only the forecast's lag reads it
    baseline, alternate = Dataset.from_frame(frame), Dataset.from_frame(revised)
    fit = Equation("gdp ~ cost[-1]").fit(baseline)
    s = ForecastStore(tmp_path)
    for name, data in (("lag baseline", baseline), ("lag revised", alternate)):
        rnd = ForecastRound.from_forecast(name, fit.forecast(data, _AHEAD), data=data, as_name="gdp", made="2026-01-30")
        assert rnd.provenance.method["forecast"]["inputs"]["cost"]["lag"] == 1
        assert rnd.provenance.method["forecast"]["inputs"]["cost"]["periods"] == ["2025Q4", "2026Q4"]
        s.save(rnd)
    slope = fit.params.as_dict()["cost[-1]"]
    assert s.revisions("lag baseline", "lag revised")["gdp revision"].to_numpy() == pytest.approx([0.5 * slope, 0, 0, 0], abs=1e-10)
    rows = _rows(s.changes("lag baseline", "lag revised"))
    assert list(rows) == [("forecast inputs", "forecast-span values of cost")]
    before, after = rows[("forecast inputs", "forecast-span values of cost")]
    reach = "2025Q4 to 2026Q4, reaching back 1 period before the forecast for its lag, fingerprint "
    assert before.startswith(reach) and after.startswith(reach) and before != after
    assert ("forecast inputs: the forecast-span values of cost changed (2025Q4 to 2026Q4, reaching back 1 period before "
            "the forecast for its lag)") in s.compare("lag baseline", "lag revised").notes


def test_an_input_read_only_through_the_ma_errors_residual_history_is_named(tmp_path):
    """``gdp ~ cost`` with MA(1) errors forecast from 2026Q1 reads cost in 2025Q4 only through that quarter's residual,
    which the MA term carries into the 2026Q1 forecast: a revision there moves the path and is named, with the window
    reaching back to the fit's first period. A revision before the fit's sample (1999Q4, fitted from 2000Q1) reaches
    nothing: the path does not move and the inputs are unchanged."""
    import numpy as np
    import pandas as pd

    from pymetrix import Equation
    from pymetrix.estimation.timeseries import ARMA

    history, ahead = pd.period_range("1995Q1", _HIST[1], freq="Q"), pd.period_range(*_AHEAD, freq="Q")
    rng = np.random.default_rng(773)
    x = rng.standard_normal(len(history) + len(ahead))
    e = rng.normal(scale=0.3, size=len(history) + 1)
    y = np.r_[0.4 + 1.6 * x[:len(history)] + e[1:] + 0.6 * e[:-1], [np.nan] * len(ahead)]
    frame = pd.DataFrame({"gdp": y, "cost": x}, index=history.append(ahead))
    inside, outside = frame.copy(), frame.copy()
    inside.loc[history[-1], "cost"] += 0.5  # before the forecast, at no lag: only the residual of 2025Q4 reads it
    outside.loc[pd.Period("1999Q4", "Q"), "cost"] += 0.5  # before the fit's first period: nothing reads it
    fit = Equation("gdp ~ cost", errors=ARMA(0, 1)).fit(Dataset.from_frame(frame), span=("2000Q1", _HIST[1]))
    assert fit.provenance.sample[0] == "2000Q1"
    s = ForecastStore(tmp_path)
    for name, f in (("ma baseline", frame), ("ma inside", inside), ("ma outside", outside)):
        data = Dataset.from_frame(f)
        rnd = ForecastRound.from_forecast(name, fit.forecast(data, _AHEAD), data=data, as_name="gdp", made="2026-01-30")
        entry = rnd.provenance.method["forecast"]["inputs"]["cost"]
        assert entry["lag"] == 0 and entry["error_history_from"] == "2000Q1" and entry["periods"] == ["2000Q1", "2026Q4"]
        s.save(rnd)
    values = fit.params.as_dict()
    moved = s.revisions("ma baseline", "ma inside")["gdp revision"].to_numpy()
    assert moved[0] == pytest.approx(-0.5 * values["cost"] * values["ma[1]"], rel=1e-3) and moved[0] != 0
    assert moved[1:] == pytest.approx([0, 0, 0], abs=1e-10)  # MA(1): one quarter
    rows = _rows(s.changes("ma baseline", "ma inside"))
    assert list(rows) == [("forecast inputs", "forecast-span values of cost")]
    before, after = rows[("forecast inputs", "forecast-span values of cost")]
    reach = "2000Q1 to 2026Q4, reaching back to 2000Q1, the fit's first period, for the error model's residual history, fingerprint "
    assert before.startswith(reach) and after.startswith(reach) and before != after
    assert ("forecast inputs: the forecast-span values of cost changed (2000Q1 to 2026Q4, reaching back to 2000Q1, the "
            "fit's first period, for the error model's residual history)") in s.compare("ma baseline", "ma inside").notes
    assert s.revisions("ma baseline", "ma outside")["gdp revision"].to_numpy() == pytest.approx([0, 0, 0, 0], abs=1e-12)
    assert s.changes("ma baseline", "ma outside").rows == [["unchanged", "", "", ""]]


def test_rounds_saved_before_forecast_inputs_were_recorded_cannot_tell(cost_rounds, tmp_path):
    _, rounds, _ = cost_rounds
    s = ForecastStore(tmp_path)
    for name in ("cost baseline", "cost revised"):
        prov = rounds[name].provenance
        forecast = {k: v for k, v in prov.method["forecast"].items() if k != "inputs"}  # as pymetrix 0.1.0a25 saved it
        s.save(replace(rounds[name], provenance=replace(prov, method={**prov.method, "forecast": forecast})))
    rows = s.changes("cost baseline", "cost revised").rows
    assert rows == [["cannot tell", "forecast inputs", "not recorded", "not recorded"]]
    note = s.compare("cost baseline", "cost revised").notes[0]
    assert "Nothing recorded changed" not in note and "cannot tell" in note
    s.save(replace(rounds["cost revised"], name="cost revised now"))  # one side recorded, the other not
    assert _rows(s.changes("cost baseline", "cost revised now"))[("cannot tell", "forecast inputs")][0] == "not recorded"


@pytest.fixture(scope="module")
def reviews(cost_rounds):
    s, rounds, _ = cost_rounds
    base, cell = rounds["cost baseline"], {"2026Q1": 0.1}
    one = base.adjust("gdp", cell, "Original port estimate").adjust("gdp", cell, "Common second action")
    two = base.adjust("gdp", cell, "Revised port estimate").adjust("gdp", cell, "Common second action")
    three = two.adjust("gdp", cell, "A third look")
    out = ForecastStore(s.folder / "reviews")
    for name, r in (("review one", one), ("review two", two), ("review three", three)):
        out.save(replace(r, name=name))
    return out


def test_a_reason_changed_on_one_of_two_entries_for_a_quarter(reviews):
    assert reviews.load("review one").paths.equals(reviews.load("review two").paths)
    rows = _rows(reviews.changes("review one", "review two"))
    assert rows == {("judgement", "gdp 2026Q1 entry 1 reason"): ("Original port estimate", "Revised port estimate")}
    assert reviews.compare("review one", "review two").notes[0] == "What changed: judgement (see changes())."


def test_an_entry_added_and_removed_for_a_quarter(reviews):
    rows = _rows(reviews.changes("review two", "review three"))
    assert list(rows) == [("judgement", "gdp 2026Q1 entry 3 added")]
    assert "A third look" in rows[("judgement", "gdp 2026Q1 entry 3 added")][1]
    rows = _rows(reviews.changes("review three", "review one"))
    assert rows[("judgement", "gdp 2026Q1 entry 1 reason")] == ("Revised port estimate", "Original port estimate")
    assert "A third look" in rows[("judgement", "gdp 2026Q1 entry 3 removed")][0]


def test_an_input_read_at_a_lead_past_the_forecast_is_named(tmp_path):
    """``cost[+1]`` reads 2027Q1 for the forecast of 2026Q4: a revision to that value alone moves the last period's
    forecast, so the window recorded reaches past the forecast to it (it ended at 2026Q4, and the comparison said
    "Nothing recorded changed between the rounds but the paths")."""
    import numpy as np
    import pandas as pd

    from pymetrix import Equation

    history, ahead = pd.period_range(*_HIST, freq="Q"), pd.period_range(*_AHEAD, freq="Q")
    after = ahead[-1] + 1
    rng = np.random.default_rng(773)
    x = rng.standard_normal(len(history) + len(ahead) + 1)
    y = np.r_[0.4 + 1.6 * x[1:len(history) + 1] + rng.normal(scale=0.1, size=len(history)), [np.nan] * (len(ahead) + 1)]
    frame = pd.DataFrame({"gdp": y, "cost": x}, index=history.append(ahead).append(pd.PeriodIndex([after])))
    revised = frame.copy()
    revised.loc[after, "cost"] += 0.5  # after the forecast: only the last period's lead reads it
    baseline, alternate = Dataset.from_frame(frame), Dataset.from_frame(revised)
    fit = Equation("gdp ~ cost[+1]").fit(baseline, span=_HIST)
    s = ForecastStore(tmp_path)
    for name, data in (("lead baseline", baseline), ("lead revised", alternate)):
        rnd = ForecastRound.from_forecast(name, fit.forecast(data, _AHEAD), data=data, as_name="gdp", made="2026-01-30")
        entry = rnd.provenance.method["forecast"]["inputs"]["cost"]
        assert entry["lead"] == 1 and entry["periods"] == [_AHEAD[0], str(after)]
        s.save(rnd)
    slope = fit.params.as_dict()["cost[+1]"]
    assert s.revisions("lead baseline", "lead revised")["gdp revision"].to_numpy() == pytest.approx([0, 0, 0, 0.5 * slope], abs=1e-10)
    rows = _rows(s.changes("lead baseline", "lead revised"))
    assert list(rows) == [("forecast inputs", "forecast-span values of cost")]
    assert (f"forecast inputs: the forecast-span values of cost changed ({_AHEAD[0]} to {after}, reaching 1 period past "
            "the forecast for its lead)") in s.compare("lead baseline", "lead revised").notes


def test_arimax_and_transfer_function_forecasts_read_inputs_over_the_forecast_periods_only():
    """A regression with SARIMA errors (``SARIMA(exog=...)``) and a transfer function forecast from the fit's own
    state, kept from estimation: the data given to the forecast are read for the regressors' values in the forecast
    periods alone, so a revision before them does not move the path, and the record's window (the forecast periods)
    is the whole of what they read. Unlike an equation with ARMA errors, whose forecast runs its errors' recursion
    over the data it is given, they need no residual history in the record."""
    import numpy as np
    import pandas as pd

    from pymetrix.arima import SARIMA
    from pymetrix.interventions import Transfer, TransferFunction

    rng = np.random.default_rng(774)
    index = pd.period_range("2000Q1", periods=108, freq="Q")
    cost, u = np.cumsum(rng.normal(size=108)), rng.normal(size=108)
    e = np.zeros(108)
    for t in range(1, 108):
        e[t] = 0.6 * e[t - 1] + u[t] + 0.4 * u[t - 1]
    gdp = np.r_[1 + 0.5 * cost[:100] + e[:100], [np.nan] * 8]
    data = Dataset.from_frame(pd.DataFrame({"gdp": gdp, "cost": cost}, index=index))
    frame = data.frame.copy()
    frame.loc[pd.Period("2024Q4"), "cost"] += 5.0  # the last period of the sample: before the forecast
    revised = Dataset.from_frame(frame)
    span = ("2025Q1", "2026Q4")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fits = [SARIMA("gdp", order=(1, 0, 1), exog=("cost",)).fit(data, span=("2000Q1", "2024Q4")),
                TransferFunction("gdp", order=(1, 0, 1), inputs=(Transfer("cost", den=1),)).fit(data, span=("2000Q1", "2024Q4"))]
        for fit in fits:
            before, after = fit.forecast(data, span=span), fit.forecast(revised, span=span)
            assert np.array_equal(before.frame["forecast"].to_numpy(), after.frame["forecast"].to_numpy())
            assert before.provenance.method["forecast"]["inputs"]["cost"]["periods"] == list(span)

