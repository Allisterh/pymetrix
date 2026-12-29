"""Evidence for frozen nowcast refreshes and explicit scoring (GitHub #27 and #26): approved combination weights held
across refreshes, with the combined row's change split exactly; each row's fill reasons, imputed months never news;
a fingerprint of how the series were transformed, checked on a frozen update; a bridge equation's fill models held
too; FittedMIDAS.update; and twelve monthly price horizons scored against the first release or the latest, in a
vintage backtest and a forecast store. All on the simulated example data or data made here."""

import json

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from pymetrix import MIDAS, Bridge, Dataset, DynamicFactor
from pymetrix.nowcast import FittedBridge, transformation_fingerprint, transformations_of
from pymetrix.nowcast_refresh import COMBINED, FILL_COLUMNS, NowcastRefreshError, nowcast_refresh

FIRST, SECOND, THIRD = "2025-02-15", "2025-03-20", "2025-04-15"
MONTHLY = ["gr", "gip", "gemp", "pmi"]
SPEC = {"variable": "gy", "level": 0.9,
        "quarterly": {"example": "sample_macro", "derive": {"gy": "400*dlog(y)"}},
        "monthly": {"example": "sample_monthly", "derive": {"gr": "1200*dlog(retail)", "gip": "1200*dlog(ip)", "gemp": "1200*dlog(emp)"}},
        "models": [{"name": "dfm", "type": "DynamicFactor", "monthly": MONTHLY, "quarterly": ["gy"], "max_iter": 30},
                   {"name": "bridge", "type": "Bridge", "formula": "gy ~ gr + pmi"}]}
WEIGHTS = {"dfm": 0.6, "bridge": 0.4}
PARTS = ["news", "revisions", "parameters", "residual"]


@pytest.fixture(scope="module")
def data():
    q = Dataset.example("sample_macro").derive(gy="400*dlog(y)")
    m = Dataset.example("sample_monthly").derive(gr="1200*dlog(retail)", gip="1200*dlog(ip)", gemp="1200*dlog(emp)")
    return q, m


@pytest.fixture(scope="module")
def fits(data):
    q, m = data
    lo, hi = q.as_of(FIRST), m.as_of(FIRST)
    return {"dfm": DynamicFactor(monthly=MONTHLY, quarterly=["gy"], max_iter=30).fit(lo, hi), "bridge": Bridge("gy ~ gr + pmi").fit(lo, hi)}


@pytest.fixture(scope="module")
def refreshes(fits, tmp_path_factory):
    store = tmp_path_factory.mktemp("held") / "s.csv"
    return [nowcast_refresh(SPEC, store, day=d, fitted=fits, update_policy="frozen", weights=WEIGHTS)
            for d in (FIRST, SECOND, THIRD)]


def _adds_up(row, atol=1e-12):
    return abs(row["change"] - sum(row[p] for p in PARTS)) <= atol


@pytest.mark.reference("nowcast_refresh", ref="hand calculation (weighted sums)",
                        what="the combined row and its parts against 0.6 and 0.4 times the models'", tol="1e-12")
def test_approved_weights_make_a_combined_row_held_across_refreshes(refreshes):
    prints = set()
    for out in refreshes:
        rows = out.rows.set_index("model")
        combined = rows.loc[COMBINED]
        assert combined["nowcast"] == pytest.approx(0.6 * rows.loc["dfm", "nowcast"] + 0.4 * rows.loc["bridge", "nowcast"], abs=1e-12)
        assert combined["se"] == pytest.approx(0.6 * rows.loc["dfm", "se"] + 0.4 * rows.loc["bridge", "se"], abs=1e-12)
        assert json.loads(combined["weights"]) == WEIGHTS and out.provenance.spec["weights"] == WEIGHTS
        prints.add(combined["parameter fingerprint"])
    assert len(prints) == 1  # the same weights at every refresh
    for out in refreshes[1:]:
        rows = out.rows.set_index("model")
        for name in ("dfm", "bridge", COMBINED):
            assert _adds_up(rows.loc[name]), name  # change = news + revisions + parameters + residual
        combined = rows.loc[COMBINED]
        for part in PARTS[:3]:  # each part the weighted sum of the models'
            assert combined[part] == pytest.approx(0.6 * rows.loc["dfm", part] + 0.4 * rows.loc["bridge", part], abs=1e-12)
        assert abs(combined["parameters"]) < 1e-12  # weights and parameters held: no re-estimation
        assert abs(combined["change"]) > 0.1  # the figures moved it


def test_changed_weights_show_as_a_parameter_change(fits, tmp_path):
    store = tmp_path / "s.csv"
    first = nowcast_refresh(SPEC, store, day=FIRST, fitted=fits, update_policy="frozen", weights=WEIGHTS).rows.set_index("model")
    other = {"dfm": 0.5, "bridge": 0.5}
    rows = nowcast_refresh(SPEC, store, day=SECOND, fitted=fits, update_policy="frozen", weights=other).rows.set_index("model")
    combined = rows.loc[COMBINED]
    reweighted = 0.5 * first.loc["dfm", "nowcast"] + 0.5 * first.loc["bridge", "nowcast"] - first.loc[COMBINED, "nowcast"]
    # the reweighting, plus the models' own parameters parts weighted (the bridge's fill models are re-estimated here)
    models = sum(w * rows.loc[n, "parameters"] for n, w in other.items())
    assert combined["parameters"] == pytest.approx(reweighted + models, abs=1e-12) and abs(reweighted) > 1e-3
    assert _adds_up(combined)


@pytest.mark.parametrize("weights, words", [({"dfm": 0.6}, "no weight for bridge"),
                                            ({"dfm": 0.6, "bridge": 0.3, "bvar": 0.1}, "not among them: bvar"),
                                            ({"dfm": 0.6, "bridge": 0.5}, "sum to 1, not 1.1"),
                                            ({"dfm": 1.2, "bridge": -0.2}, "non-negative"),
                                            ({"dfm": "most", "bridge": 0.5}, "are numbers")])
def test_weights_that_do_not_fit_the_models_are_refused(fits, tmp_path, weights, words):
    store = tmp_path / "s.csv"
    with pytest.raises(NowcastRefreshError, match=words) as caught:
        nowcast_refresh(SPEC, store, day=FIRST, fitted=fits, update_policy="frozen", weights=weights)
    assert caught.value.code == "weights" and isinstance(caught.value, ValueError)
    assert not store.exists()


def test_each_row_says_which_months_were_filled_and_none_is_news(refreshes, data):
    q, m = data
    out = refreshes[1]
    hi = m.as_of(SECOND)
    assert list(out.fills.columns) == FILL_COLUMNS and len(out.fills)
    assert not out.fills["counted as news"].any()
    for r in out.fills.itertuples(index=False):  # every filled month was missing on the day
        assert pd.isna(hi.frame.at[pd.Period(r.period, "M"), r.series])
    bridge = out.fills[out.fills["model"] == "bridge"]
    assert set(zip(bridge["series"], bridge["period"])) == {("gr", "2025-03"), ("pmi", "2025-03")}
    held = "AR(2) forecast, coefficients held as estimated with the fit"
    assert set(bridge["how"]) == {held} and bridge["value"].notna().all()
    rows = out.rows.set_index("model")
    assert rows.loc["bridge", "fills"] in (f"{held} (not published by 2025-03-20): gr 2025-03, pmi 2025-03",
                                           f"{held} (not published by 2025-03-20): pmi 2025-03, gr 2025-03")
    assert rows.loc["dfm", "fills"].startswith("Kalman filter estimate")
    news = out.news
    filled = set(zip(out.fills["model"], out.fills["series"], out.fills["period"]))
    assert not filled & set(zip(news["model"], news["series"], news["period"].astype(str)))
    assert out.fills_table().title == "Months filled in, not yet published"


def test_rows_carry_a_transformation_fingerprint_checked_when_frozen(refreshes, fits, data, tmp_path):
    q, m = data
    rows = refreshes[0].rows.set_index("model")
    for name in ("dfm", "bridge"):
        assert rows.loc[name, "transformation fingerprint"] == transformation_fingerprint(fits[name].transformations)
        assert refreshes[0].provenance.spec["parameters"][name]["transformations"] == fits[name].transformations
    assert fits["bridge"].transformations == {"gr": "1200*dlog(retail)", "gy": "400*dlog(y)", "pmi": "as read"}
    assert transformation_fingerprint({"b": "x", "a": "y"}) == transformation_fingerprint({"a": "y", "b": "x"})
    # a bridge fitted on growth at a quarterly rate, refreshed on data at an annual rate: refused
    q100 = Dataset.example("sample_macro").derive(gy="100*dlog(y)")
    other = Bridge("gy ~ gr + pmi").fit(q100.as_of(FIRST), m.as_of(FIRST))
    with pytest.raises(NowcastRefreshError, match="gy: fitted on '100\\*dlog\\(y\\)', today '400\\*dlog\\(y\\)'") as caught:
        nowcast_refresh(SPEC, tmp_path / "s.csv", day=SECOND, fitted={"dfm": fits["dfm"], "bridge": other}, update_policy="frozen")
    assert caught.value.code == "transformations" and not (tmp_path / "s.csv").exists()
    # transformation codes are recorded too
    from pymetrix.tcodes import apply_tcodes

    coded = apply_tcodes(Dataset.example("sample_monthly"), {"ip": 5})
    assert transformations_of(["ip", "pmi"], coded) == {"ip": "tcode 5", "pmi": "as read"}


@pytest.mark.reference("FittedBridge", ref="hand calculation (the held AR(2))", what="a held fill's value from its coefficients",
                        tol="1e-12")
def test_a_frozen_bridge_lists_the_months_its_held_fill_models_fill(fits, data):
    q, m = data
    bridge = fits["bridge"]
    held = bridge.update(q, m)
    assert isinstance(held, FittedBridge) and held.frozen and not bridge.frozen and held.fill_model is bridge.fill_model
    lo2, hi2 = q.as_of(SECOND), m.as_of(SECOND)
    # the held AR at work: gr's March forecast from its January and February figures
    beta = held.fill_model.ar["gr"][0]
    gr = hi2.frame["gr"].dropna()
    expected = beta[0] + beta[1] * gr.iloc[-1] + beta[2] * gr.iloc[-2]
    cells = held.fill_cells(lo2, hi2).set_index("series")
    assert cells.loc["gr", "period"] == "2025-03" and cells.loc["gr", "value"] == pytest.approx(expected, rel=1e-12)
    assert cells.loc["gr", "how"] == "AR(2) forecast, coefficients held as estimated with the fit"
    assert bridge.fill_cells(lo2, hi2).set_index("series").loc["gr", "how"] == "AR(2) forecast"  # unfrozen: estimated on the data


def test_a_frozen_refresh_holds_a_bridges_fills_and_refuses_one_without_them(fits, tmp_path):
    no_models = FittedBridge(fits["bridge"].spec, fits["bridge"].equation)  # as fitted before fill models were kept
    with pytest.raises(NowcastRefreshError, match="keeps no fill models to hold") as caught:
        nowcast_refresh(SPEC, tmp_path / "s.csv", day=FIRST, fitted={"dfm": fits["dfm"], "bridge": no_models}, update_policy="frozen")
    assert caught.value.code == "fills" and not (tmp_path / "s.csv").exists()
    with pytest.raises(NowcastRefreshError, match="freeze_fills is not a setting") as caught:  # one mechanism: the policy
        nowcast_refresh({**SPEC, "freeze_fills": False}, tmp_path / "s.csv", day=FIRST, fitted=fits, update_policy="frozen")
    assert caught.value.code == "fills"
    out = nowcast_refresh(SPEC, tmp_path / "s.csv", day=SECOND, fitted=fits, update_policy="frozen")
    rows = out.rows.set_index("model")
    assert COMBINED not in rows.index  # no weights, no combined row
    assert rows.loc["bridge", "parameter fingerprint"] == fits["bridge"].parameter_fingerprint  # the fill models' included
    assert rows.loc["bridge", "fills"].startswith("AR(2) forecast, coefficients held as estimated with the fit (not published by")
    assert set(rows["auxiliary refit"]) == {"none"} and (rows["auxiliary"] == 0.0).all()
    assert not any(n.startswith("Auxiliary refit") for n in out.summary().notes)
    assert out.provenance.spec["parameters"]["bridge"]["fill models"] == "held from the fit"


@pytest.mark.reference("nowcast_refresh", ref="hand calculation (the refit's fill models held, and re-estimated, on the previous day's data)",
                        what="a refit bridge's fill re-estimation, booked under parameters, not news", tol="1e-10")
def test_a_refit_refresh_says_its_fill_models_were_re_estimated_and_books_them_under_parameters(data, tmp_path):
    q, m = data
    one = {**SPEC, "models": [SPEC["models"][1]]}  # the bridge equation alone
    nowcast_refresh(one, tmp_path / "r.csv", day=FIRST)
    out = nowcast_refresh(one, tmp_path / "r.csv", day=SECOND, weights=None)
    row = out.rows.iloc[0]
    lo1, hi1, lo2, hi2 = q.as_of(FIRST), m.as_of(FIRST), q.as_of(SECOND), m.as_of(SECOND)
    today = Bridge("gy ~ gr + pmi").fit(lo2, hi2)  # the day's refit, its fill models estimated with it
    assert row["nowcast"] == pytest.approx(today.nowcast(lo2, hi2).iloc[0], rel=1e-12)  # the nowcast is as before
    # parameters: today's equation and fill models on the previous day's data less the nowcast stored then; auxiliary
    # (part of it): today's fill models against fill models re-estimated on that day's data, today's equation both times
    previous = Bridge("gy ~ gr + pmi").fit(lo1, hi1).nowcast(lo1, hi1).iloc[0]
    held_today = today.update(lo2, hi2)
    assert row["parameters"] == pytest.approx(held_today.nowcast(lo1, hi1).iloc[0] - previous, abs=1e-10)
    by_hand = held_today.nowcast(lo1, hi1).iloc[0] - today.nowcast(lo1, hi1).iloc[0]
    assert abs(by_hand) > 1e-4 and row["auxiliary"] == pytest.approx(by_hand, abs=1e-10)
    assert abs(row["residual"]) < 1e-10 and _adds_up(row)
    # the news is the held fill models': their re-estimation is not news
    news = held_today.news(lo2, hi2, lo1, hi1, period="2025Q1", calendar=None)
    assert row["news"] == pytest.approx(float(news.details["impact"].sum()), abs=1e-10)
    # and it is said: the row, the fills, the fill table, the summary, the provenance
    assert row["policy"] == "refit" and row["auxiliary refit"] == "bridge fills"
    assert "AR(2) forecast, coefficients re-estimated on data to 2025-03-20" in row["fills"]
    assert out.fills["how"].str.endswith("coefficients re-estimated on data to 2025-03-20").all()
    assert any(n.startswith("Auxiliary refit (bridge): bridge fills re-estimated on data to 2025-03-20") for n in out.summary().notes)
    assert out.provenance.spec["parameters"]["bridge"]["auxiliary refit"].startswith("bridge fills re-estimated on data to 2025-03-20")


def test_a_midas_model_updates_with_its_parameters_held(data, tmp_path):
    q, m = data
    spec = MIDAS("gy ~ gip", lags=3, high_lag=1)  # a quarter from its first two months and the last month before it
    fit = spec.fit(q.as_of(FIRST), m.as_of(FIRST))
    frozen = fit.update(q, m, as_of=THIRD)
    assert frozen.frozen and not fit.frozen and frozen.parameter_fingerprint == fit.parameter_fingerprint  # its news fill held too
    before = fit.nowcast(q.as_of(FIRST), m.as_of(FIRST))
    after = frozen.nowcast(q.as_of(THIRD), m.as_of(THIRD))
    assert "2025Q1" not in before.index.astype(str) and after.index[-1] == pd.Period("2025Q1")  # February's figure is out
    pd.testing.assert_series_equal(after.iloc[:-1], before)  # the earlier quarters as they were: parameters held
    refit = fit.update(q, m, as_of=THIRD, refit=True)
    fresh = spec.fit(q.as_of(THIRD), m.as_of(THIRD))
    # the refit is a fresh fit of the same specification on the day's data. Compare what is identified: here the third
    # month's weight is ~0, so the two thetas can move together along a flat ridge (to 12.6 or 13.7, by the last bits of
    # the arithmetic) with the weights, the slope and the fit unchanged. Their values, and so the fingerprint, are not.
    for name in ("const", "gip"):
        assert refit.params[name] == pytest.approx(fresh.params[name], rel=1e-6)
    pd.testing.assert_series_equal(refit.weights["gip"], fresh.weights["gip"], rtol=1e-6, atol=1e-9)
    pd.testing.assert_series_equal(refit.nowcast(q.as_of(THIRD), m.as_of(THIRD)), fresh.nowcast(q.as_of(THIRD), m.as_of(THIRD)),
                                   rtol=1e-8)
    assert not refit.frozen and refit is not fit and refit.parameter_fingerprint != fit.parameter_fingerprint
    assert fit.transformations == {"gip": "1200*dlog(ip)", "gy": "400*dlog(y)"}
    midas_spec = {**SPEC, "models": [{"name": "midas", "type": "MIDAS", "formula": "gy ~ gip", "lags": 3, "high_lag": 1}]}
    nowcast_refresh(midas_spec, tmp_path / "m.csv", day=THIRD, fitted={"midas": fit}, update_policy="frozen")
    rows = nowcast_refresh(midas_spec, tmp_path / "m.csv", day="2025-05-20", fitted={"midas": fit}, update_policy="frozen").rows
    row = rows.set_index("quarter").loc["2025Q1"]
    assert row["previous day"] == THIRD and row["parameter fingerprint"] == fit.parameter_fingerprint
    assert _adds_up(row) and row["parameters"] == 0.0 and row["fills"] == "none"
    # frozen: its news fill (the AR(2) of the missing months) is held too, so nothing is re-estimated
    assert (rows["auxiliary refit"] == "none").all() and (rows["auxiliary"] == 0.0).all() and abs(row["residual"]) < 1e-12
    # under "refit" the news fill is re-estimated with the model on the day's data: said, and booked under parameters
    nowcast_refresh(midas_spec, tmp_path / "r.csv", day=THIRD)
    refit = nowcast_refresh(midas_spec, tmp_path / "r.csv", day="2025-05-20").rows.set_index("quarter")
    assert refit.loc["2025Q1", "auxiliary refit"] == "MIDAS news fill" and refit.loc["2025Q1", "policy"] == "refit"
    assert abs(refit.loc["2025Q1", "residual"]) < 1e-12 and _adds_up(refit.loc["2025Q1"])
    assert (refit.drop(index="2025Q1")["auxiliary refit"] == "none").all()  # published quarters: no news, nothing to book
    # a MIDAS fit made before its news fill was kept cannot be frozen
    with pytest.raises(NowcastRefreshError, match="keeps no fill models to hold") as caught:
        nowcast_refresh(midas_spec, tmp_path / "old.csv", day=THIRD, fitted={"midas": replace(fit, fill_model=None)}, update_policy="frozen")
    assert caught.value.code == "fills"


# -- twelve monthly price horizons, scored against the first release or the latest -------------------------------------


def _prices():
    """A monthly inflation rate (an AR(1), seed 1), 2010-01 to 2019-12, and a vintage at each origin from 2017-12 to
    2018-11 whose latest month is first published 0.2 lower and revised to its final value a month later."""
    idx = pd.period_range("2010-01", "2019-12", freq="M")
    rng = np.random.default_rng(1)
    p = np.empty(len(idx))
    p[0] = 2.0
    for t in range(1, len(idx)):
        p[t] = 0.5 + 0.75 * p[t - 1] + rng.normal(0, 0.3)
    data = Dataset.from_frame(pd.DataFrame({"p": p}, index=idx))
    vintages = {}
    for i, o in enumerate(idx):
        if "2017-12" <= str(o) <= "2018-11":
            v = p[:i + 1].copy()
            v[-1] -= 0.2
            vintages[o] = Dataset.from_frame(pd.DataFrame({"p": v}, index=idx[:i + 1]))
    return data, vintages


@pytest.mark.reference("backtest", ref="hand calculation (first release 0.2 below the latest)",
                        what="twelve monthly horizons: actuals, errors and the 78 targets without a first release", tol="1e-12")
def test_a_vintage_backtest_of_twelve_monthly_price_horizons():
    from pymetrix.estimation import Equation
    from pymetrix.forecasting import backtest

    data, vintages = _prices()
    fit = Equation("p ~ p[-1]").fit(data)
    span = ("2017-12", "2018-11")  # twelve origins, twelve horizons each: 144 forecasts
    first = backtest(fit, data, span, horizon=12, vintages=vintages, outcomes="first")
    latest = backtest(fit, data, span, horizon=12, vintages=vintages, outcomes="latest")
    assert len(first.errors) == len(latest.errors) == 144 and sorted(set(first.errors["horizon"])) == list(range(1, 13))
    pd.testing.assert_series_equal(first.errors["forecast"], latest.errors["forecast"])  # the same predictions either way
    scored = first.errors["actual"].notna()
    assert scored.sum() == 66 and latest.errors["actual"].notna().all()
    np.testing.assert_allclose((first.errors["actual"] - latest.errors["actual"])[scored], -0.2, atol=1e-12)  # first release 0.2 lower
    np.testing.assert_allclose((first.errors["error"] - latest.errors["error"])[scored], -0.2, atol=1e-12)
    # targets after 2018-11 have no first release among the vintages: flagged, never scored against the latest
    # (origin 2017-12 + k has k + 1 of them: 1 + 2 + ... + 12 = 78)
    late = first.errors["target"].astype(str) > "2018-11"
    assert (late == ~scored).all() and late.sum() == 78
    assert first.provenance.dropped_rows["by_reason"] == {"no first release in the vintages": 78}


@pytest.mark.reference("ForecastStore", ref="hand calculation (releases written in the test)",
                        what="twelve monthly horizons scored against the first, third and latest release", tol="1e-12")
def test_a_forecast_round_of_twelve_monthly_price_horizons(tmp_path):
    from pymetrix.forecasting import ForecastRound, ForecastStore
    from pymetrix.vintages import VintageTable

    months = pd.period_range("2024-01", periods=12, freq="M")
    s = ForecastStore(tmp_path / "rounds")
    s.save(ForecastRound("baseline", pd.DataFrame({"p": np.full(12, 2.0)}, index=months), made="2023-12-15T09:00:00", data_end="2023-12"))
    # each month first published at 1.9 two weeks after it ends, revised to 2.3 two months later; on the last vintage
    # (2025-01-15) the last two months are published once only
    first_day = {mo: (mo + 1).start_time + pd.Timedelta(days=14) for mo in months}
    days = sorted({*first_day.values(), *[d + pd.DateOffset(months=2) for d in first_day.values()]})
    days = [d for d in days if d <= pd.Timestamp("2025-01-15")]
    values = pd.DataFrame({str(d.date()): [2.3 if first_day[mo] + pd.DateOffset(months=2) <= d else 1.9 if first_day[mo] <= d else np.nan
                                           for mo in months] for d in days}, index=months)
    table = VintageTable("p", values, source="made here")
    first = s.errors("p", table, outcomes="first")
    latest = s.errors("p", table, outcomes="latest")
    assert list(first["horizon"]) == list(range(1, 13)) and (first["forecast"] == 2.0).all()
    np.testing.assert_allclose(first["error"], -0.1, atol=1e-12)  # 1.9 - 2.0 at every horizon
    np.testing.assert_allclose(latest["error"], [0.3] * 10 + [-0.1] * 2, atol=1e-12)  # revised to 2.3 where revised
    # a vintage on the 15th of each month, so a month's third release is its revised figure; November has two
    # releases by the last vintage and December one: flagged, not replaced by a later or earlier release
    third = s.errors("p", table, outcomes=3)
    assert third["excluded"].tolist() == [""] * 10 + ["release 3 not yet published"] * 2
    assert third["actual"].iloc[10:].isna().all() and np.allclose(third["actual"].iloc[:10], 2.3)
    scores = s.scores("p", table, outcomes=3)
    assert list(scores.index) == list(range(1, 11)) and np.allclose(scores["mean error"], 0.3)


def test_the_information_sets_example_runs():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "examples" / "nowcasting" / "information_sets.py"
    spec = importlib.util.spec_from_file_location("information_sets", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    table = module.main()
    assert table.shape == (36, 6) and list(table["information set"].unique()) == ["month 1", "month 2", "month 3"]
    assert sorted(table["horizon"].unique()) == list(range(1, 13))
    by_set = table.groupby("information set")["GDP nowcast"].first()
    assert by_set.nunique() == 3  # each information set its own GDP nowcast
    np.testing.assert_allclose(table.groupby("information set")["GDP nowcast"].nunique(), 1)
