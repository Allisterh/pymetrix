"""Diebold-Mariano on a nowcast backtest: the errors of nowcasts h quarters ahead overlap (an MA(h - 1)), so the test's
variance allows for h - 1 lags and the Harvey-Leybourne-Newbold correction uses the same h; a forecast made in the
quarter before its target is 2 quarters ahead, a nowcast within the quarter or a backcast after it 1.

Checks: the statistic and p-value by hand (the loss differential's autocovariances to lag h - 1 with equal weights,
Diebold and Mariano 1995; the correction sqrt((n + 1 - 2h + h(h - 1)/n) / n) and Student's t on n - 1, Harvey,
Leybourne and Newbold 1997), in ``scores`` and through ``as_backtest().compare``."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from pymetrix.nowcast_backtest import NowcastBacktest, quarters_ahead


def _hand(e1, e2, h):
    d = e1**2 - e2**2
    n = len(d)
    u = d - d.mean()
    lrv = (u @ u + 2 * sum(u[k:] @ u[:-k] for k in range(1, h))) / n
    stat = d.mean() / np.sqrt(lrv / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return stat, 2 * stats.t.sf(abs(stat), n - 1)


@pytest.fixture(scope="module")
def backtest():
    rng = np.random.default_rng(7)
    quarters = pd.period_range("2015Q1", "2022Q4", freq="Q")
    rows = []
    for q in quarters:
        end = q.end_time.normalize()
        for days in (-150, -90, -30, 0, 20):
            rows.append({"date": end + pd.Timedelta(days=days), "quarter": str(q), "days": days,
                         "stage": "forecast" if days <= -91 else ("nowcast" if days <= 0 else "backcast"),
                         "nowcast": 0.0, "benchmark": 0.0, "actual": 0.0,
                         "error": rng.normal(0, 1 + (days < -60)), "benchmark error": rng.normal(0, 1.2)})
    frame = pd.DataFrame(rows)
    return NowcastBacktest(frame, "gy", label="model", benchmark_label="AR")


def test_quarters_ahead_counts_from_the_quarter_of_the_day_made():
    dates = pd.to_datetime(["2017-10-02", "2017-12-31", "2018-01-01", "2018-03-31", "2018-04-20", "2017-06-30"])
    assert quarters_ahead(dates, ["2018Q1"] * 6).tolist() == [2, 2, 1, 1, 1, 4]


@pytest.mark.reference("nowcast_backtest", ref="Diebold-Mariano by hand with h - 1 lags and the HLN correction",
                       what="DM statistic and p-value at each horizon of a nowcast backtest, h the quarters ahead", tol="1e-10")
def test_the_test_allows_for_the_overlap_of_forecasts_made_a_quarter_before(backtest):
    scores = backtest.scores()
    n = backtest.nowcasts
    for days, g in n.groupby("days"):
        h = int(quarters_ahead(g["date"], g["quarter"]).max())
        assert h == (2 if days <= -90 else 1)  # 90 days before 31 March is 31 December: the quarter before
        stat, p = _hand(g["error"].to_numpy(float), g["benchmark error"].to_numpy(float), h)
        assert scores.loc[days, "DM"] == pytest.approx(stat, rel=1e-10)
        assert scores.loc[days, "DM p-value"] == pytest.approx(p, rel=1e-10)
    # the forecasts' rows differ from horizon 1, the convention used before
    g = n[n["days"] == -150]
    one, _ = _hand(g["error"].to_numpy(float), g["benchmark error"].to_numpy(float), 1)
    assert abs(scores.loc[-150, "DM"] - one) > 1e-6


def test_compare_after_as_backtest_counts_quarters_not_days(backtest):
    model = backtest.as_backtest()
    rows = backtest.nowcasts
    bench = NowcastBacktest(rows.assign(error=rows["benchmark error"]), "gy", label="AR").as_backtest()
    for days in (-150, 0, 20):  # the days are the horizon's label; the overlap is in quarters
        g = rows[rows["days"] == days]
        h = 2 if days == -150 else 1
        stat, p = _hand(g["error"].to_numpy(float), g["benchmark error"].to_numpy(float), h)
        result = model.compare(bench, "gy", days)
        assert result.statistic == pytest.approx(stat, rel=1e-10) and result.p_value == pytest.approx(p, rel=1e-10)
        assert result.details["horizon"] == h
