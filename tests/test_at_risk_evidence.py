"""Calibration evidence for at-risk backtests (GitHub #29): origins with too little history are listed with a reason
and the targets available and required, each forecast keeps its effective estimation sample, the historical
benchmark's hits follow a small hand sequence for lower-tail growth and upper-tail inflation, the outcome's release
changes a hit while the forecasts stay the same, the calibration's thresholds are options, and the defaults give
today's numbers exactly."""

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, at_risk
from pymetrix.errors import SpecificationError
from pymetrix.vintages import VintageTable


def _data(T=110, seed=0):
    rng = np.random.default_rng(seed)
    x = np.maximum(rng.normal(0, 0.5, T), -1.6)
    y = np.zeros(T)
    for t in range(1, T):
        y[t] = 2 - 0.5 * x[t - 1] + (1 + 0.6 * x[t - 1]) * rng.normal()
    return Dataset.from_frame(pd.DataFrame({"g": y, "nfci": x}, index=pd.period_range("1980Q1", periods=T, freq="Q", name="time")))


@pytest.fixture(scope="module")
def gar():
    data = _data()
    return data, at_risk(data, "g", ["nfci"], horizons=(1, 4), fit="skewnormal")


def test_the_defaults_give_todays_numbers(gar):
    # recorded from main before min_obs, the effective sample and the options were added (6ee229d)
    data, r = gar
    bt = r.backtest(data, ("2001Q1", "2006Q4"))
    e = bt.errors
    assert len(e) == 48
    assert e["q0.05"].sum() == pytest.approx(29.380160467047943, rel=1e-10)  # 4e-12 apart on macOS
    assert e["q0.95"].iloc[-1] == pytest.approx(2.801643421468835, rel=1e-12)
    assert e["crps"].sum() == pytest.approx(18.85440213378449, rel=1e-9)  # numerical integration: 1e-10 apart across platforms
    assert e["forecast"].iloc[0] == pytest.approx(2.5667400511002687, rel=1e-12)
    low = r.calibration(4, tail="lower", backtest=bt).stats
    assert (low["observations"], low["hits"], low["fit flagged"]) == (22, 0, 6)
    assert low["mean quantile loss"] == pytest.approx(0.04753252438894571, rel=1e-12)
    up = r.calibration(1, tail="upper", backtest=bt).stats
    assert (up["observations"], up["hits"]) == (24, 2)
    assert up["hit rate upper"] == pytest.approx(0.19391052272976722, rel=1e-12)
    assert up["mean quantile loss"] == pytest.approx(0.14627090189580014, rel=1e-12)
    inside = r.calibration(4).stats
    assert (inside["observations"], inside["hits"], inside["fit flagged"]) == (106, 6, 17)
    assert inside["hit rate upper"] == pytest.approx(0.11090905660875426, rel=1e-12)
    assert (low["interval coverage"], low["interval z"], low["fit tolerance"]) == (0.95, 1.96, 0.1)
    # the rows now say what each forecast was estimated on and scored against
    assert list(e["effective sample"].iloc[:2]) == [84, 81]  # 1980Q1-2000Q4 for h = 1; three fewer known for h = 4
    assert set(e["future"]) == {"average"} and set(e["outcome"]) == {"data as given"}
    assert bt.exclusions.empty and bt.provenance.spec["min_obs"] == 7  # two coefficients plus 5


def test_too_little_history_is_listed_not_silent(gar):
    data, r = gar
    bt = r.backtest(data, ("1980Q2", "1983Q4"), horizons=(1,), min_obs=10)
    # at the origin 1980Q1 + i, the h = 1 targets of t = 0 .. i - 1 are known: i of them
    ex = bt.exclusions
    assert list(ex["origin"]) == [str(pd.Period("1980Q1", "Q") + i) for i in range(1, 10)]
    assert list(ex["available"]) == list(range(1, 10)) and set(ex["required"]) == {10}
    assert set(ex["reason"]) == {"too little history"}
    assert list(bt.errors["origin"])[0] == "1982Q3" and list(bt.errors["effective sample"]) == list(range(10, 16))
    assert bt.provenance.dropped == 9 + int(bt.errors["actual"].isna().sum())
    assert bt.provenance.dropped_rows["by_reason"]["too little history"] == 9
    c = r.calibration(1, backtest=bt)
    assert c.stats["excluded"] == 9 and c.target["exclusions"] == {"too little history": 9}
    assert c.stats["smallest effective sample"] == 10 and list(c.rows["effective sample"]) == list(range(10, 16))
    assert "too little evidence, not a low-risk reading" in " ".join(c.summary().notes)
    # the default rule (coefficients plus 5) is today's: the first forecast is on 7 targets, and the six before it are said
    default = r.backtest(data, ("1980Q2", "1983Q4"), horizons=(1,))
    assert default.errors["effective sample"].iloc[0] == 7 and len(default.exclusions) == 6
    with pytest.raises(SpecificationError, match="min_obs"):
        r.backtest(data, ("1980Q2", "1983Q4"), min_obs=2)  # fewer than the coefficients plus one
    with pytest.raises(SpecificationError, match="10 needed"):
        r.backtest(data, ("1980Q2", "1980Q4"), horizons=(1,), min_obs=10)
    missing = data.frame.copy()
    missing.loc[pd.Period("1990Q1", "Q"), "nfci"] = np.nan
    gap = r.backtest(Dataset.from_frame(missing), ("1989Q4", "1990Q2"), horizons=(1,))
    assert list(gap.exclusions["reason"]) == ["regressors missing"] and list(gap.exclusions["origin"]) == ["1990Q1"]


GROWTH = [2.0, 1.5, 2.5, 1.0, 3.0, 2.2, 1.8, 2.6, 1.2, 2.9, 2.1, 1.7, 0.5, 2.4, 2.0, 1.9, 2.3, 0.4, 2.8, 2.2, 1.6, 2.0, 2.5, 1.1]
INFLATION = [2.0, 2.1, 1.9, 2.2, 2.0, 2.3, 1.8, 2.1, 2.4, 2.0, 2.2, 2.6, 2.1, 2.0, 2.5, 2.9, 2.2, 2.3, 2.1, 2.0, 3.1, 2.4, 2.2, 2.3]


@pytest.fixture(scope="module")
def hand():
    x = np.random.default_rng(1).normal(size=24)
    data = Dataset.from_frame(pd.DataFrame({"g": GROWTH, "p": INFLATION, "x": x},
                                           index=pd.period_range("1980Q1", periods=24, freq="Q", name="time")))
    return data


@pytest.mark.reference("AtRisk.benchmark", ref="hand calculation: the running minimum and maximum of the last 10 targets",
                       what="historical benchmark hits and quantile loss", tol="1e-12")
def test_historical_benchmark_on_a_hand_sequence(hand):
    gar = at_risk(hand, "g", ["x"], horizons=(1,), future="point")
    # h = 1, point: the target of t is y(t + 1); at the origin o the known targets are y(1) .. y(o), the last 10 kept.
    # With 10 targets the inverted-cdf 5% quantile is their minimum (0.05 * 10 < 1) and the 95% their maximum.
    hist = gar.benchmark(hand, ("1982Q3", "1985Q3"), kind="historical", window=10)
    e = hist.errors
    lows = [min(GROWTH[o - 9:o + 1]) for o in range(10, 23)]
    assert list(e["q0.05"]) == lows == [1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4]
    assert set(e["effective sample"]) == {10} and hist.exclusions.empty
    c = gar.calibration(1, tail="lower", backtest=hist)
    # growth falls below its 10-quarter low twice: 0.5 after a low of 1.0 (origin 1982Q4), 0.4 after 0.5 (1984Q1)
    assert list(c.rows["hit"]) == [0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
    assert list(c.rows.loc[c.rows["hit"] == 1, "origin"]) == ["1982Q4", "1984Q1"]
    outcome = GROWTH[11:24]
    by_hand = [(0.05 - (y < q)) * (y - q) for y, q in zip(outcome, lows)]
    np.testing.assert_allclose(c.rows["quantile loss"], by_hand, rtol=1e-12)
    assert c.stats["hits"] == 2 and c.stats["observations"] == 13 and c.stats["smallest effective sample"] == 10

    iar = at_risk(hand, "p", ["x"], horizons=(1,), future="point", tail="upper")
    hist = iar.benchmark(hand, ("1982Q3", "1985Q3"), kind="historical", window=10)
    c = iar.calibration(1, backtest=hist)  # the model's own tail: the upper one
    assert c.target["tail"] == "upper" and c.target["quantile"] == 0.95
    highs = [max(INFLATION[o - 9:o + 1]) for o in range(10, 23)]
    assert list(c.rows["quantile"]) == highs
    # inflation rises above its 10-quarter high three times: 2.6 over 2.4, 2.9 over 2.6, 3.1 over 2.9
    assert list(c.rows["hit"]) == [1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0]
    by_hand = [(0.95 - (y < q)) * (y - q) for y, q in zip(INFLATION[11:24], highs)]
    np.testing.assert_allclose(c.rows["quantile loss"], by_hand, rtol=1e-12)


def test_historical_benchmark_is_past_only_and_says_what_it_left_out(gar):
    data, r = gar
    hist = r.benchmark(data, ("1981Q1", "1983Q4"), kind="historical", horizons=(4,))
    y = data.frame["g"]
    first = hist.errors.iloc[0]
    o = pd.Period(first["origin"], "Q")
    known = [y.iloc[t + 1:t + 5].mean() for t in range(len(y)) if pd.Period("1980Q1", "Q") + t + 4 <= o]
    assert first["effective sample"] == len(known) == 7  # the default: as many as the conditional backtest needs
    assert first["q0.05"] == pytest.approx(float(np.quantile(known, 0.05, method="inverted_cdf")))
    assert set(hist.exclusions["reason"]) == {"too little history"} and len(hist.exclusions) == 6
    changed = data.frame.copy()
    changed.loc[pd.Period("1983Q1", "Q"):, "g"] = 100.0  # later values cannot move an earlier forecast
    again = r.benchmark(Dataset.from_frame(changed), ("1981Q1", "1983Q4"), kind="historical", horizons=(4,))
    early = (hist.errors["origin"] <= "1982Q4").to_numpy()
    for q in ("q0.05", "q0.95"):
        np.testing.assert_allclose(again.errors.loc[early, q], hist.errors.loc[early, q])
    # at 1983Q4 the target of 1982Q4 (the mean over 1983Q1-Q4) is known, so the change reaches the 95% quantile
    assert again.errors["q0.95"].iloc[-1] == pytest.approx(100.0)
    with pytest.raises(SpecificationError, match="historical benchmark takes"):
        r.benchmark(data, ("2001Q1", "2002Q4"), kind="historical", lags=2)


def test_the_outcome_release_changes_a_hit_not_the_forecast(gar):
    data, _ = gar
    r = at_risk(data, "g", ["nfci"], horizons=(1,), fit="skewnormal", future="point")
    g = data.frame["g"]
    revised = pd.Period("2002Q2", "Q")  # the h = 1 target of the origin 2002Q1
    first = g.copy()
    first[revised] = -20.0  # first published far below any 5% quantile, then revised to the data's value
    second = g.copy()
    second[second.index > pd.Period("2003Q2", "Q")] = np.nan  # the second vintage ends at 2003Q2
    table = VintageTable("g", pd.DataFrame({"2020-01-15": first.to_numpy(), "2020-06-15": second.to_numpy()}, index=g.index))
    origins = ("2001Q1", "2003Q3")
    plain = r.backtest(data, origins)
    latest = r.backtest(data, origins, vintages=table, outcomes="latest")
    firsts = r.backtest(data, origins, vintages={"g": table}, outcomes="first")
    for bt in (latest, firsts):  # the forecasts are made from the data, whichever release scores them
        pd.testing.assert_frame_equal(bt.errors[["origin", "q0.05", "q0.95", "forecast"]], plain.errors[["origin", "q0.05", "q0.95", "forecast"]])
    np.testing.assert_allclose(latest.errors["actual"], plain.errors["actual"])
    cal_latest, cal_first = r.calibration(1, backtest=latest), r.calibration(1, backtest=firsts)
    at = cal_first.rows["origin"] == "2002Q1"
    assert int(cal_latest.rows.loc[at, "hit"].iloc[0]) == 0 and int(cal_first.rows.loc[at, "hit"].iloc[0]) == 1
    assert (cal_first.rows["hit"].to_numpy() != cal_latest.rows["hit"].to_numpy()).sum() == 1
    assert set(cal_first.rows["outcome"]) == {"first release"} and set(cal_first.rows["future"]) == {"point"}
    assert cal_first.target["outcome release"] == "first release" and cal_first.target["horizon"] == 1
    assert "first release of the vintages" in cal_first.target["outcome"]
    # a maturity not yet published is unscored and said so, never filled from a later release
    second_release = r.backtest(data, origins, vintages=table, outcomes=2)
    e = second_release.errors
    late = e["origin"] >= "2003Q2"  # targets 2003Q3 and 2003Q4 have one release only
    assert e.loc[late, "actual"].isna().all() and e.loc[~late, "actual"].notna().all()
    assert second_release.provenance.dropped_rows["by_reason"] == {"release 2 not yet published": int(late.sum())}
    with pytest.raises(SpecificationError, match="only with the outcome's vintages"):
        r.backtest(data, origins, outcomes="first")


def test_the_calibration_thresholds_are_options(gar):
    data, r = gar
    bt = r.backtest(data, ("2001Q1", "2006Q4"))
    base = r.calibration(1, tail="upper", backtest=bt)
    wide = r.calibration(1, tail="upper", backtest=bt, coverage=0.9)
    from scipy import stats

    z = stats.norm.ppf(0.95)
    assert wide.stats["interval z"] == pytest.approx(z)
    assert wide.stats["hit rate upper"] == pytest.approx(min(base.stats["hit rate"] + z * base.stats["hit rate se"], 1.0))
    e = bt.errors[bt.errors["horizon"] == 4].dropna(subset=["actual"])
    for tol in (0.0, 0.05, 0.1, 0.3):
        c = r.calibration(4, backtest=bt, fit_tolerance=tol)
        assert c.stats["fit flagged"] == int((e["knot gap"] > tol * e["interquartile range"]).sum())
    assert r.calibration(4, fit_tolerance=0.05).stats["fit flagged"] >= r.calibration(4).stats["fit flagged"]
    with pytest.raises(SpecificationError, match="coverage"):
        r.calibration(4, backtest=bt, coverage=1.5)
    import inspect

    from pymetrix.quantile_risk import AtRisk, tail_calibration

    for f, names in ((AtRisk.calibration, ("fit_tolerance", "coverage")), (tail_calibration, ("fit_tolerance", "coverage")),
                     (AtRisk.backtest, ("min_obs", "vintages", "outcomes"))):
        params = inspect.signature(f).parameters
        assert all(params[n].kind is inspect.Parameter.KEYWORD_ONLY for n in names)  # the new options are keyword-only


def _hand_backtest(actual, q05, h=1):
    from pymetrix.forecasting import Backtest
    from pymetrix.metadata import Provenance

    origins = pd.period_range("2010Q1", periods=len(actual), freq="Q")
    rows = pd.DataFrame({"origin": [str(o) for o in origins], "target": [o + h for o in origins], "horizon": h, "variable": "y",
                         "forecast": 0.0, "actual": actual, "error": np.asarray(actual) - 0.0, "q0.05": q05})
    return Backtest(rows, "hand", Provenance(data_vintages={}, spec={}, method={}, sample=None, nobs=len(rows), dropped=0))


@pytest.mark.reference("AtRisk.calibration", ref="scipy.stats.binomtest(...).proportion_ci(method='exact')",
                       what="the hit rate's Clopper-Pearson interval when the evidence is short or the hits are 0 or n",
                       tol="1e-12")
def test_too_few_forecasts_are_insufficient_evidence_not_a_pass():
    from scipy.stats import binomtest

    from pymetrix.quantile_risk import tail_calibration

    # three forecasts, no hits: Kupiec's p (0.58) would read as a pass, and the normal interval collapses to [0, 0]
    c = tail_calibration(_hand_backtest([1.0, 0.5, 2.0], [-1.0] * 3), 1)
    s = c.stats
    assert (s["observations"], s["hits"], s["evidence"], s["min forecasts"]) == (3, 0, "insufficient", 20)
    from scipy.stats import chi2

    lr = -2 * 3 * np.log(0.95)  # no hits in 3: -2 [3 log 0.95 - 3 log 1]
    assert s["Kupiec statistic"] == pytest.approx(lr, rel=1e-12)
    assert s["Kupiec p-value"] == pytest.approx(chi2.sf(lr, 1), rel=1e-12) and s["Kupiec p-value"] > 0.5  # reported, but flagged
    ci = binomtest(0, 3).proportion_ci(confidence_level=0.95, method="exact")
    assert (s["hit rate lower"], s["hit rate upper"]) == (pytest.approx(ci.low, abs=1e-12), pytest.approx(ci.high, rel=1e-12))
    assert s["hit rate upper"] == pytest.approx(1 - 0.025 ** (1 / 3), rel=1e-12) and s["hit rate upper"] > 0.7
    assert s["interval"].startswith("Clopper-Pearson")
    notes = " ".join(c.summary().notes)
    assert "Too few forecasts to judge calibration, not a pass" in notes and "Clopper and Pearson" in notes
    # a known short hit sequence: 2 hits in 10 (h = 1), the exact interval at 95% and at 90%
    actual = [1.0, -2.0, 0.5, 0.2, -1.5, 0.8, 1.1, 0.4, -0.1, 0.9]
    for coverage in (0.95, 0.9):
        c = tail_calibration(_hand_backtest(actual, [-1.0] * 10), 1, coverage=coverage)
        ci = binomtest(2, 10).proportion_ci(confidence_level=coverage, method="exact")
        assert c.stats["hits"] == 2 and c.stats["evidence"] == "insufficient"
        assert c.stats["hit rate lower"] == pytest.approx(ci.low, rel=1e-12)
        assert c.stats["hit rate upper"] == pytest.approx(ci.high, rel=1e-12)
    assert tail_calibration(_hand_backtest(actual, [-1.0] * 10), 1, min_forecasts=10).stats["evidence"] == "sufficient"
    with pytest.raises(SpecificationError, match="min_forecasts"):
        tail_calibration(_hand_backtest(actual, [-1.0] * 10), 1, min_forecasts=0)


def test_enough_forecasts_keep_the_newey_west_interval(gar):
    data, r = gar
    bt = r.backtest(data, ("2001Q1", "2006Q4"))
    up = r.calibration(1, tail="upper", backtest=bt).stats  # 2 hits in 24: unchanged, the HAC interval
    assert (up["evidence"], up["interval"]) == ("sufficient", "Newey-West, 0 lag(s)")
    assert up["hit rate upper"] == pytest.approx(0.19391052272976722, rel=1e-12)
    low = r.calibration(4, backtest=bt).stats  # 0 hits in 22: no longer [0, 0], the exact interval
    from scipy.stats import binomtest

    assert low["evidence"] == "sufficient" and low["hits"] == 0 and low["interval"].startswith("Clopper-Pearson")
    assert low["hit rate upper"] == pytest.approx(binomtest(0, 22).proportion_ci(0.95, "exact").high, rel=1e-12)
    assert r.calibration(4, backtest=bt, min_forecasts=30).stats["evidence"] == "insufficient"


def test_quantile_hits_say_when_the_evidence_is_short(gar):
    data, r = gar
    bt = r.backtest(data, ("2001Q1", "2006Q4"), horizons=(1,))
    table = bt.quantile_hits(quantiles=[0.05])
    assert table.columns[-1] == "evidence" and table.rows[0][-1] == "sufficient" and table.rows[0][0] == 24
    short = r.backtest(data, ("2006Q1", "2006Q3"), horizons=(1,)).quantile_hits(quantiles=[0.05])
    row = short.rows[0]
    assert row[0] == 3 and row[-1] == "insufficient" and np.isfinite(row[5])  # Kupiec's p still given, flagged
    assert "Too few forecasts to judge calibration, not a pass" in " ".join(short.notes)
    assert bt.quantile_hits(quantiles=[0.05], min_forecasts=30).rows[0][-1] == "insufficient"
