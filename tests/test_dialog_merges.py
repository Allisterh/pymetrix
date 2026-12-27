"""Dialogs merged in 0.1.0a30, one survivor each: the survivor does what the retired ones did, records the same calls,
and the retired dialogs stay registered (out of the menus) so projects and scripts that used them still run."""

import pandas as pd
import pytest

from pymetrix.commands import Session
from pymetrix.commands.menus import menu_order, search_terms
from pymetrix.commands.registry import COMMANDS, from_json, to_json


def _paths():
    return dict((i.cls.__name__, p) for i, p in menu_order([i for i in COMMANDS.values() if i.menu]))


# -- Release calendar…: one dialog with a Source ----------------------------------------------------------------------


def test_release_calendar_has_one_dialog_with_a_source(tmp_path):
    from pymetrix.commands.nowcast_tools import (ReleaseCalendarFromFred, ReleaseCalendarFromRules, ReleaseCalendarFromTable,
                                                 ReleaseCalendarFromVintages)

    paths = _paths()
    assert paths["ReleaseCalendarFromTable"].endswith("→ Release calendar…")
    for retired in (ReleaseCalendarFromFred, ReleaseCalendarFromRules, ReleaseCalendarFromVintages):
        assert COMMANDS[retired.__name__].menu is None and retired.__name__ not in paths
    assert "release calendar from rules" in search_terms("ReleaseCalendarFromTable")

    s = Session()
    merged = ReleaseCalendarFromTable(source="rules", rules="pmi: first business day", first="2024-01", last="2024-06",
                                      holidays="none")
    alone = ReleaseCalendarFromRules("pmi: first business day", "2024-01", "2024-06", holidays="none")
    assert merged.validate(s) == [] and merged.to_code() == alone.to_code()
    assert merged.to_call().source == ReleaseCalendarFromTable.command_id  # recorded by the dialog that made it
    s.run(merged)
    pd.testing.assert_frame_equal(s["calendar"].table, alone.to_call().run(Session()).table)
    assert from_json(to_json(merged)) == merged
    assert ReleaseCalendarFromTable(source="rules", rules="pmi first Friday", first="2024-01",
                                    last="2024-03").validate(s)[0].startswith("write each rule")
    fred = ReleaseCalendarFromTable(source="FRED", series="emp=PAYEMS", first_day="2026-01-01")
    assert fred.to_code() == ReleaseCalendarFromFred("emp=PAYEMS", start="2026-01-01").to_code()
    assert ReleaseCalendarFromTable(source="vintages", vintages="v").to_code() == ReleaseCalendarFromVintages("v").to_code()

    table = tmp_path / "cal.csv"
    table.write_text("series,period,date\npayrolls,2025-01,2025-02-07\n")
    old = to_json(ReleaseCalendarFromTable(str(table)))  # a step saved before has no source: it reads its table
    del old["fields"]["source"]
    step = from_json(old)
    assert step.source == "a table" and step.validate(s) == []
    s.run(step)
    assert "calendar" in s.objects


# -- Evaluate probability forecasts…: a backtest's, or two series of a dataset ----------------------------------------


def test_probability_forecasts_from_series_as_binary_forecast_scores_did():
    import numpy as np

    from pymetrix import Dataset
    from pymetrix.commands.forecast_evaluation import BinaryForecastScores, EvaluateProbabilityForecasts

    assert COMMANDS["BinaryForecastScores"].menu is None and "BinaryForecastScores" not in _paths()
    assert "binary forecast scores" in search_terms("EvaluateProbabilityForecasts")
    rng = np.random.default_rng(0)
    p = rng.uniform(size=60)
    frame = pd.DataFrame({"p": p, "event": (rng.uniform(size=60) < p).astype(float)},
                         index=pd.period_range("2005Q1", periods=60, freq="Q"))
    s = Session()
    s.objects["data"] = Dataset.from_frame(frame)
    merged = EvaluateProbabilityForecasts(source="series", probabilities="p", outcomes="event", threshold=0.4, name="scores")
    alone = BinaryForecastScores("p", "event", threshold=0.4, name="scores")
    assert merged.validate(s) == [] and merged.to_code() == alone.to_code()
    s.run(merged)
    got = s["scores"].to_frame()
    s.run(alone)
    pd.testing.assert_frame_equal(got, s["scores"].to_frame())
    assert EvaluateProbabilityForecasts(source="series", probabilities="nope", outcomes="event").validate(s) == [
        "data has no series 'nope'"]
    assert EvaluateProbabilityForecasts(backtest="").source == "a backtest"  # steps saved before score a backtest
    assert from_json(to_json(merged)) == merged


# -- Choice model margins…: every effect and elasticity of a conditional logit ----------------------------------------


def test_choice_margins_gives_every_effect_as_clogit_effects_did():
    import numpy as np

    from pymetrix import Dataset, choice_logit
    from pymetrix.commands.micro import ChoiceMargins, ClogitMarginalEffects

    assert COMMANDS["ClogitMarginalEffects"].menu is None and "ClogitMarginalEffects" not in _paths()
    assert "conditional logit marginal effects" in search_terms("ChoiceMargins")
    rng = np.random.default_rng(0)
    cost = rng.normal(5, 2, (200, 3))
    utility = -0.5 * cost + [0.0, -1.0, 0.2] + rng.gumbel(size=(200, 3))
    trips = Dataset.from_frame(pd.DataFrame({
        "trip": np.repeat(range(200), 3), "mode": ["bus", "car", "train"] * 200, "cost": cost.ravel(),
        "chosen": (utility == utility.max(1, keepdims=True)).ravel() * 1.0}), entity=["trip", "mode"])
    s = Session()
    s.objects["fit"] = choice_logit(trips, "chosen", ["cost"], alternative_constants=True)
    merged = ChoiceMargins("fit", kind="every effect", atmeans=True, change="cost: 1", name="me")
    alone = ClogitMarginalEffects("fit", at="mean", changes="cost: 1", name="me")
    assert merged.validate(s) == [] and merged.to_code() == alone.to_code()
    assert merged.to_call().source == ChoiceMargins.command_id
    s.run(merged)
    s.run(ClogitMarginalEffects("fit", at="mean", changes="cost: 1", name="me_alone"))
    pd.testing.assert_frame_equal(s["me"].table("cost"), s["me_alone"].table("cost"))
    assert ChoiceMargins("fit", kind="every effect", change="cost: 0").validate(s) == ["changes: each amount is a nonzero number"]
    assert from_json(to_json(merged)) == merged


# -- VAR lag selection…: a VECM's lags too ------------------------------------------------------------------------------


def test_var_lag_selection_takes_a_vecm_as_vecm_lag_selection_did():
    from pymetrix import Dataset
    from pymetrix.commands import VARLagOrder, VECMLagOrder

    assert COMMANDS["VECMLagOrder"].menu is None and "VECMLagOrder" not in _paths()
    assert "vecm lag selection" in search_terms("VARLagOrder")
    s = Session()
    s.objects["data"] = Dataset.example("sample_macro")
    merged = VARLagOrder("y, c", max_lags=4, model="VECM", deterministic="restricted constant (case 2)", name="lags")
    alone = VECMLagOrder("y, c", max_lags=4, deterministic="restricted constant (case 2)", name="lags")
    assert merged.to_code() == alone.to_code() and merged.to_call().source == VARLagOrder.command_id
    s.run(merged)
    got = s["lags"].table.to_frame()
    s.run(alone)
    pd.testing.assert_frame_equal(got, s["lags"].table.to_frame())
    assert VARLagOrder("y, c").model == "VAR" and "var.select_order" not in VARLagOrder("y, c").to_code()  # VAR(...).select_order
    assert from_json(to_json(merged)) == merged


# -- the backtest tools take a nowcast backtest -------------------------------------------------------------------------


def test_the_backtest_tools_take_nowcast_backtests():
    from pymetrix import Bridge, Dataset, nowcast_backtest
    from pymetrix.commands.forecast_evaluation import SuperiorPredictiveAbility
    from pymetrix.commands.forecasting import CombineForecasts, CompareBacktests, CompareManyForecasts, PlotBacktests

    quarterly = Dataset.example("sample_macro").with_series(gy="400*dlog(y)")
    monthly = Dataset.example("sample_monthly").with_series(gr="1200*dlog(retail)", gip="1200*dlog(ip)")
    days = dict(quarters=("2022Q1", "2024Q4"), days=(0, 2), step=1)
    s = Session()
    s.objects["a"] = nowcast_backtest(Bridge("gy ~ gr"), quarterly, monthly, "gy", **days)
    s.objects["b"] = nowcast_backtest(Bridge("gy ~ gr + gip"), quarterly, monthly, "gy", **days)
    compare = CompareBacktests("a", "b", "gy", horizon=1, name="dm")
    assert compare.validate(s) == []
    s.run(compare)
    want = s["a"].as_backtest().compare(s["b"].as_backtest(), "gy", 1)
    assert s["dm"].statistic == pytest.approx(want.statistic)
    assert "dm = a.as_backtest().compare(b.as_backtest(), " in s.script()  # the script replays it
    s.run(CombineForecasts("a, b", name="combo"))
    assert "a.as_backtest()" in s.history[-1].code and len(s["combo"].errors)
    s.run(PlotBacktests("a, b", variable="gy", horizon=1, name="chart"))
    assert "a.as_backtest()" in s.history[-1].code
    for cmd in (CompareManyForecasts("a, b", "gy", horizon=1, draws=100), SuperiorPredictiveAbility("a", "b", "gy", horizon=1, draws=100)):
        assert cmd.validate(s) == [] and "as_backtest()" in cmd.to_call(s).to_code()
    ns = {"quarterly": quarterly, "monthly": monthly, "a": s["a"], "b": s["b"]}
    exec("from pymetrix import *\n" + "\n".join(r.code for r in s.history), ns)
    assert ns["dm"].statistic == pytest.approx(want.statistic)


def test_combine_forecasts_dialog_has_a_publication_lag_for_nowcasts():
    """Publication lag shows only for backtests whose origins are days (nowcasts), is left out of the call at its
    default (1), and replays in the script when changed."""
    from pymetrix import Bridge, Dataset, combine_forecasts, nowcast_backtest
    from pymetrix.commands.forecasting import CombineForecasts
    from pymetrix.forecasting import Backtest

    quarterly = Dataset.example("sample_macro").with_series(gy="400*dlog(y)")
    monthly = Dataset.example("sample_monthly").with_series(gr="1200*dlog(retail)", gip="1200*dlog(ip)")
    days = dict(quarters=("2021Q1", "2024Q4"), days=(-30, 0), step=30)
    s = Session()
    s.objects["a"] = nowcast_backtest(Bridge("gy ~ gr"), quarterly, monthly, "gy", **days)
    s.objects["b"] = nowcast_backtest(Bridge("gy ~ gr + gip"), quarterly, monthly, "gy", **days)
    rows = [{"origin": str(pd.Period("2000Q1", "Q") + i), "target": pd.Period("2000Q2", "Q") + i, "horizon": 1, "variable": "y",
             "forecast": 0.0, "actual": 1.0, "error": 1.0, "sd": float("nan")} for i in range(6)]
    s.objects["p"], s.objects["q"] = Backtest(pd.DataFrame(rows), "p"), Backtest(pd.DataFrame(rows), "q")
    assert CombineForecasts.inactive_fields({"backtests": "p, q"}, s) == {"publication_lag"}
    assert CombineForecasts.inactive_fields({"backtests": "a, b"}, s) == set()
    s.objects["a_bt"] = s["a"].as_backtest()  # a backtest made from a nowcast backtest has days as origins too
    assert CombineForecasts.inactive_fields({"backtests": "a_bt, p"}, s) == set()
    assert "publication_lag" not in CombineForecasts("a, b", method="inverse_mse", min_history=2).to_call(s).to_code()
    s.run(CombineForecasts("a, b", method="inverse_mse", min_history=2, name="lagged", publication_lag=2))
    code = s.history[-1].code
    assert "publication_lag=2" in code and s["lagged"].provenance.spec["publication lag"] == 2
    want = combine_forecasts({"a": s["a"].as_backtest(), "b": s["b"].as_backtest()}, method="inverse_mse", min_history=2, publication_lag=2)
    pd.testing.assert_frame_equal(s["lagged"].weights, want.weights)
    ns = {"a": s["a"], "b": s["b"]}
    exec("from pymetrix import *\n" + code, ns)
    pd.testing.assert_frame_equal(ns["lagged"].weights, want.weights)


# -- the two generalised impulse responses no longer share a name -----------------------------------------------------


def test_the_two_generalised_impulse_responses_have_their_own_names():
    from pymetrix.commands import ImpulseResponse
    from pymetrix.forms import form_spec

    paths = _paths()
    assert paths["GeneralisedImpulseResponses"].endswith("→ Nonlinear impulse responses…")
    assert "generalised impulse responses" in search_terms("GeneralisedImpulseResponses")
    scheme = next(s for s in form_spec(ImpulseResponse) if s.name == "scheme")
    assert scheme.display("Generalised").lower() == "ordering-free (pesaran-shin)"
    assert not [p for p in paths.values() if "generalised impulse" in p.lower()]
