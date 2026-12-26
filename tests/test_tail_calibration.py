"""Calibration evidence for at-risk forecasts (GitHub #29): hits beyond a tail quantile, quantile loss, Kupiec's test
and an overlap-aware interval of the hit rate; lower-tail growth and upper-tail inflation on small known hit
sequences, crossing and poor-fit flags made visible, the target's definition kept, the chart's numbers equal to the
export's, and the call recorded and replayed."""

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, at_risk
from pymetrix.forecasting import Backtest
from pymetrix.metadata import Provenance
from pymetrix.quantile_risk import TailCalibration, tail_calibration


def _backtest(actual, quantiles, h=1, crossed=None, target="growth averaged over the next h periods (average)"):
    origins = pd.period_range("2010Q1", periods=len(actual), freq="Q")
    rows = pd.DataFrame({"origin": [str(o) for o in origins], "target": [o + h for o in origins], "horizon": h, "variable": "y",
                         "actual": actual, **quantiles})
    if crossed is not None:
        rows["crossed"] = crossed
    prov = Provenance(data_vintages={"y": "2024-06 release"}, spec={"target": target, "outturn": "the 2024-06 release"}, method={},
                      sample=None, nobs=len(rows), dropped=0)
    return Backtest(rows, "hand", prov)


def test_lower_tail_growth_against_a_known_hit_sequence():
    actual = [1.0, -2.0, 0.5, 0.2, -1.5, 0.8, 1.1, 0.4, -0.1, 0.9]
    q05 = [-1.0] * 10
    bt = _backtest(actual, {"q0.05": q05}, crossed=[False, True] + [False] * 8)
    c = tail_calibration(bt, 1, level=0.05, tail="lower")
    assert isinstance(c, TailCalibration)
    assert list(c.rows["hit"]) == [0, 1, 0, 0, 1, 0, 0, 0, 0, 0]
    s = c.stats
    assert (s["observations"], s["hits"], s["hit rate"], s["crossed"]) == (10, 2, 0.2, 1)
    # quantile loss (tau - 1{y < q})(y - q), by hand: misses cost 0.05 (y + 1); hits cost 0.95 (q - y)
    by_hand = [0.05 * (y + 1) if y >= -1 else 0.95 * (-1 - y) for y in actual]
    np.testing.assert_allclose(c.rows["quantile loss"], by_hand)
    assert s["mean quantile loss"] == pytest.approx(np.mean(by_hand))
    # Kupiec: -2 [8 log .95 + 2 log .05 - 8 log .8 - 2 log .2]
    lr = -2 * (8 * np.log(0.95) + 2 * np.log(0.05) - 8 * np.log(0.8) - 2 * np.log(0.2))
    assert s["Kupiec statistic"] == pytest.approx(lr)
    # with h = 1 the hits do not overlap: the standard error is the plain one, sqrt(p (1 - p) / n)
    assert s["overlap lags"] == 0 and s["hit rate se"] == pytest.approx(np.sqrt(0.2 * 0.8 / 10))
    assert c.target["tail"] == "lower" and c.target["quantile"] == 0.05 and c.target["definition"].endswith("(average)")
    assert c.target["outcome"] == "the 2024-06 release" and c.target["outcome vintages"] == {"y": "2024-06 release"}
    assert "1 forecast(s) had crossing quantiles" in " ".join(c.summary().notes)


def test_upper_tail_inflation_against_a_known_hit_sequence():
    actual = [2.0, 3.5, 2.2, 4.1, 1.9, 2.4]
    bt = _backtest(actual, {"q0.95": [3.0, 3.0, 3.0, 4.5, 3.0, 2.3]}, target="inflation 4 periods ahead (point)")
    c = tail_calibration(bt, 1, level=0.05, tail="upper")
    assert list(c.rows["hit"]) == [0, 1, 0, 0, 0, 1]  # above the 95% quantile; a value equal to it is not a hit
    assert c.target["quantile"] == 0.95 and c.target["definition"] == "inflation 4 periods ahead (point)"
    tau = 0.95
    by_hand = [(tau - (y < q)) * (y - q) for y, q in zip(actual, [3.0, 3.0, 3.0, 4.5, 3.0, 2.3])]
    np.testing.assert_allclose(c.rows["quantile loss"], by_hand)
    tie = tail_calibration(_backtest([1.0, 2.0, 3.0], {"q0.05": [1.0, 1.0, 1.0]}), 1)
    assert list(tie.rows["hit"]) == [0, 0, 0]  # at the quantile is not below it
    with pytest.raises(Exception, match="no 0.95 quantile"):
        tail_calibration(_backtest(actual, {"q0.05": [0.0] * 6}), 1, tail="upper")


@pytest.mark.reference("AtRisk.calibration", ref="statsmodels OLS with HAC (Bartlett) standard errors", what="the hit rate's "
                       "overlap-aware standard error", tol="1e-10")
def test_overlapping_hits_widen_the_interval_as_newey_west_does():
    import statsmodels.api as sm

    rng = np.random.default_rng(4)
    actual = rng.normal(size=40)
    actual[10:13] = -5.0  # hits in a run, as overlapping four-quarter averages give
    bt = _backtest(actual, {"q0.05": np.full(40, -1.6)}, h=4)
    c = tail_calibration(bt, 4)
    hits = c.rows["hit"].to_numpy(float)
    ref = sm.OLS(hits, np.ones(len(hits))).fit(cov_type="HAC", cov_kwds={"maxlags": 3, "use_correction": False})
    assert c.stats["overlap lags"] == 3 and c.stats["hit rate se"] == pytest.approx(float(ref.bse[0]), rel=1e-10)
    assert c.stats["hit rate lower"] == pytest.approx(max(c.stats["hit rate"] - 1.96 * c.stats["hit rate se"], 0.0))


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


def test_an_at_risk_models_calibration_in_and_out_of_sample(gar):
    data, r = gar
    inside = r.calibration(4)
    assert inside.target["source"] == "in sample" and inside.target["definition"] == "g averaged over the next 4 periods (average)"
    flags = r.knot_gap(4)["flagged"]
    assert inside.stats["fit flagged"] == int(flags.reindex(pd.PeriodIndex([pd.Period(o) for o in inside.rows["origin"]])).sum())
    y = data.frame["g"]
    first = inside.rows.iloc[0]
    o = pd.Period(first["origin"], "Q")
    assert first["actual"] == pytest.approx(y.loc[o + 1:o + 4].mean())  # the average target, as estimated
    assert first["quantile"] == pytest.approx(r.quantiles(4).loc[o, 0.05])
    bt = r.backtest(data, ("2001Q1", "2006Q4"))
    assert {"crossed", "knot gap", "interquartile range"} <= set(bt.errors.columns)
    out = r.calibration(4, tail="upper", backtest=bt)
    assert out.target["source"] == "out of sample" and out.target["quantile"] == 0.95 and out.stats["overlap lags"] == 3
    e = bt.errors[(bt.errors["horizon"] == 4) & bt.errors["actual"].notna()]
    assert list(out.rows["hit"]) == list((e["actual"] > e["q0.95"]).astype(int))
    assert out.stats["fit flagged"] == int((e["knot gap"] > 0.1 * e["interquartile range"]).sum())
    assert out.stats["waiting"] == int(bt.errors[(bt.errors["horizon"] == 4)]["actual"].isna().sum())
    one = r.calibration(1, backtest=bt)  # point and average agree at h = 1; the horizon is kept
    assert one.target["horizon"] == 1 and one.stats["overlap lags"] == 0


def test_the_charts_numbers_are_the_exports(gar):
    _, r = gar
    c = r.calibration(4)
    drawn = c.plot_data("calibration").data
    np.testing.assert_allclose(drawn.iloc[:, 0].to_numpy(float), c.rows["actual"].to_numpy(float))
    np.testing.assert_allclose(drawn.iloc[:, 1].to_numpy(float), c.rows["quantile"].to_numpy(float))
    np.testing.assert_allclose(drawn.iloc[:, 2].to_numpy(float), c.rows["hit"].cumsum().to_numpy(float))
    pd.testing.assert_frame_equal(c.to_frame(), c.rows)


def test_the_calibration_is_recorded_and_replays(gar, tmp_path):
    from pymetrix.commands import Session, load_project, save_project

    data, _ = gar
    s = Session()
    s.objects["data"] = data
    s.run_code("gar = at_risk(data, 'g', ['nfci'], horizons=(4,), fit='skewnormal')\ncal = gar.calibration(4, level=0.05, tail='lower')\n")
    assert "cal = gar.calibration(horizon=4, tail='lower')" in s.script()
    reopened = load_project(save_project(s, tmp_path / "cal.pymx"), trust=True)
    if "cal" not in reopened.objects:
        reopened.compute()
    again = reopened.objects["cal"]
    pd.testing.assert_frame_equal(again.rows, s.objects["cal"].rows)
    assert again.stats == s.objects["cal"].stats
