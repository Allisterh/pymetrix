"""Forecast evaluation QA: Diebold-Mariano across gaps in the targets (lags in calendar periods), degenerate loss
differentials, horizon validation, and backtests scored against different outturns (refused unless a common outturn
is given)."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from pymetrix import Dataset, combine_forecasts
from pymetrix.errors import SpecificationError
from pymetrix.estimation.covariance import bartlett_meat
from pymetrix.forecasting import Backtest, diebold_mariano
from pymetrix.stats.evaluation import (
    clark_west,
    encompassing,
    giacomini_white,
    mincer_zarnowitz,
)


def close(actual, expected, atol=1e-9, rtol=1e-8):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)


def dm_reference(d, t, h):
    """HLN Diebold-Mariano with the autocovariances over pairs of targets 1 to h - 1 calendar periods apart."""
    n = len(d)
    u = d - d.mean()
    q = float(u @ u)
    for lag in range(1, h):
        a, b = np.where(t[:, None] - t[None, :] == lag)
        q += 2 * (u[a] @ u[b])
    return float(d.mean() * n / np.sqrt(q) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n))


def make_backtest(actual, prediction, target=None, h=2, label=""):
    target = pd.period_range("2020Q1", periods=len(actual), freq="Q") if target is None else target
    actual, prediction = np.asarray(actual, float), np.asarray(prediction, float)
    return Backtest(pd.DataFrame({"target": target, "origin": (target - h).astype(str), "horizon": h, "variable": "x",
                                  "actual": actual, "forecast": prediction, "error": actual - prediction}), label=label)


def gapped():
    target = pd.period_range("2000Q1", periods=21, freq="Q").delete([6, 9, 10, 15, 16, 17])
    z = np.random.default_rng(4).normal(size=len(target))
    actual = np.zeros(len(target))
    return target, make_backtest(actual, 1.4 * z + 0.8 * np.roll(z, 1), target, h=3, label="a"), make_backtest(actual, 0.7 * z, target, h=3, label="b")


# --- 1. calendar lags across gaps -------------------------------------------------------------------------------------


def test_dm_across_gaps_pairs_targets_by_calendar_distance():
    target, a, b = gapped()
    d = a.errors.error.to_numpy() ** 2 - b.errors.error.to_numpy() ** 2
    result = a.compare(b, "x", 3)
    close(result.statistic, dm_reference(d, target.asi8, 3))
    close(result.statistic, 6.708254, atol=5e-7, rtol=0)  # the QA hand reference
    assert result.df == len(target) - 1 == 14  # the effective sample: 15 forecasts
    close(result.p_value, 2 * stats.t.sf(abs(result.statistic), 14))
    assert "calendar" in result.details["lags"]


def test_dm_function_on_dated_series_uses_calendar_lags_and_arrays_keep_rows():
    target, a, b = gapped()
    e1 = pd.Series(a.errors.error.to_numpy(), index=target)
    e2 = pd.Series(b.errors.error.to_numpy(), index=target)
    d = e1.to_numpy() ** 2 - e2.to_numpy() ** 2
    close(diebold_mariano(e1, e2, horizon=3).statistic, dm_reference(d, target.asi8, 3))
    close(diebold_mariano(e1.to_numpy(), e2.to_numpy(), horizon=3).statistic, dm_reference(d, np.arange(len(d)), 3))


@pytest.mark.parametrize("h", [1, 2, 4])
def test_dm_consecutive_targets_unchanged_hln_control(h):
    x = np.random.default_rng(42).normal(size=72)
    e1 = 1.3 * x + 0.6 * np.roll(x, 1)
    e2 = 0.8 * x + 0.2 * np.roll(x, 1)
    ref = dm_reference(e1**2 - e2**2, np.arange(len(x)), h)
    t = diebold_mariano(e1, e2, horizon=h)
    close([t.statistic, t.p_value, t.df], [ref, 2 * stats.t.sf(abs(ref), len(x) - 1), len(x) - 1])
    target = pd.period_range("2000Q1", periods=72, freq="Q")
    a, b = make_backtest(np.zeros(72), -e1, target, h=h), make_backtest(np.zeros(72), -e2, target, h=h)
    close(a.compare(b, "x", h).statistic, ref)
    assert "lags" not in a.compare(b, "x", h).details


def test_mz_cw_and_gw_lags_count_calendar_periods_across_gaps():
    rng = np.random.default_rng(65)
    full = pd.period_range("2000Q1", periods=60, freq="Q")
    keep = np.ones(60, bool)
    keep[[7, 8, 20, 33, 34, 35, 50]] = False
    idx = full[keep]
    pos = (idx.asi8 - idx.asi8.min()).astype(int)
    a, z = rng.normal(size=(2, len(idx)))
    y, b = 0.6 + 0.9 * a + z, a + 0.4 * z
    Y, A, B = (pd.Series(v, index=idx) for v in (y, a, b))
    h = 3
    # Mincer-Zarnowitz: Bartlett meat over pairs of rows j calendar periods apart
    X = np.column_stack([np.ones(len(y)), a])
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    bread = np.linalg.inv(X.T @ X)
    V = bread @ bartlett_meat(X * (y - X @ coef)[:, None], h - 1, pos) @ bread
    w = coef - [0, 1]
    mz = mincer_zarnowitz(Y, A, h)
    close(mz.statistic, w @ np.linalg.solve(V, w))
    assert "calendar" in mz.details["lags"]
    assert not np.isclose(mz.statistic, mincer_zarnowitz(y, a, h).statistic)
    # Clark-West
    adj = (y - a) ** 2 - ((y - b) ** 2 - (a - b) ** 2)
    u = (adj - adj.mean())[:, None]
    close(clark_west(Y, A, B, h).statistic, adj.mean() / np.sqrt(bartlett_meat(u, h - 1, pos)[0, 0] / len(u) ** 2))
    # Giacomini-White: the instrument is the differential h calendar periods before; targets without one are left out
    L1, L2 = (Y - A) ** 2, (Y - B) ** 2
    d = (L1 - L2).to_numpy()
    lagged = pd.Series(d, index=idx).reindex(idx - h).to_numpy()
    ok = np.isfinite(lagged)
    zd = np.column_stack([np.ones(ok.sum()), lagged[ok]]) * d[ok, None]
    omega = bartlett_meat(zd.copy(), h - 1, pos[ok]) / len(zd)
    zbar = zd.mean(axis=0)
    gw = giacomini_white(L1, L2, h)
    close(gw.statistic, len(zd) * zbar @ np.linalg.solve(omega, zbar))
    assert gw.details["observations"] == ok.sum()
    # encompassing: the DM moment with calendar lags
    e1, e2 = y - a, y - b
    m = (e1 - e2) * e1
    ref = dm_reference(m, pos, h)
    close(encompassing(Y, A, B, h).statistic, ref)


# --- 3. degenerate loss differentials ----------------------------------------------------------------------------------


def test_dm_constant_nonzero_differential_is_infinite_with_p_zero():
    result = diebold_mariano(np.full(12, 2.0), np.ones(12))
    assert result.statistic == np.inf and result.p_value == 0.0
    assert result.details["mean loss differential"] == 3.0
    assert "zero" in result.details["note"] and "3" in result.details["note"]
    other = diebold_mariano(np.ones(12), np.full(12, 2.0))
    assert other.statistic == -np.inf and other.p_value == 0.0


def test_dm_identical_losses_give_nan_and_p_one():
    e = np.random.default_rng(1).normal(size=12)
    result = diebold_mariano(e, -e)  # squared losses identical
    assert np.isnan(result.statistic) and result.p_value == 1.0
    assert "the forecasts' losses are identical" in result.details["note"]


def test_constant_differential_in_cw_and_gw():
    y = np.arange(12.0)
    gw = giacomini_white(np.full(12, 4.0), np.ones(12), 1)
    assert gw.statistic == np.inf and gw.p_value == 0.0 and "note" in gw.details
    gw0 = giacomini_white(np.ones(12), np.ones(12), 1)
    assert np.isnan(gw0.statistic) and gw0.p_value == 1.0
    cw = clark_west(y, y + 1.0, y + 1.0, 1)  # the same forecasts: the adjusted difference is 0 throughout
    assert np.isnan(cw.statistic) and cw.p_value == 1.0


# --- 4. horizon validation ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("h", [0, -1, 5, 7])
def test_dm_refuses_horizon_outside_one_to_n_minus_one(h):
    a = np.array([1.0, 2.0, 4.0, 1.0, 3.0])
    b = np.array([0.0, 1.0, 1.0, 2.0, 3.0])
    with pytest.raises(SpecificationError, match="horizon") as err:
        diebold_mariano(a, b, horizon=h)
    assert str(h) in str(err.value)
    if h >= 5:
        assert "5 forecasts" in str(err.value)


@pytest.mark.parametrize("h", [2.5, True, "2"])
def test_dm_refuses_horizon_that_is_not_a_whole_number(h):
    with pytest.raises(SpecificationError, match="horizon"):
        diebold_mariano(np.arange(8.0), np.ones(8), horizon=h)


def test_dm_accepts_integral_horizon_types():
    x = np.random.default_rng(2).normal(size=(2, 20))
    ref = diebold_mariano(x[0], x[1], horizon=2).statistic
    assert diebold_mariano(x[0], x[1], horizon=np.int64(2)).statistic == ref
    assert diebold_mariano(x[0], x[1], horizon=2.0).statistic == ref


# --- 2. different outturns ---------------------------------------------------------------------------------------------


def two_releases():
    a = make_backtest(np.arange(12.0) + 1.0, np.arange(12.0) + 0.9, label="first")
    b = make_backtest(np.arange(12.0) + 7.0, np.arange(12.0) + np.linspace(0.7, 1.9, 12), label="revised")
    return a, b


@pytest.mark.parametrize("operation", ["compare", "giacomini-white", "encompasses", "combine"])
def test_different_outturns_are_refused_naming_period_and_values(operation):
    a, b = two_releases()
    with pytest.raises(SpecificationError, match="outturn") as err:
        if operation == "compare":
            a.compare(b, "x", 2)
        elif operation == "giacomini-white":
            a.compare(b, "x", 2, test="giacomini-white")
        elif operation == "encompasses":
            a.encompasses(b, "x", horizon=2)
        else:
            combine_forecasts([a, b])
    text = str(err.value)
    assert "2020Q1" in text and " 1 " in text + " " and "7" in text and "first" in text and "revised" in text


def test_compare_with_common_outturn_rescores_both():
    a, b = two_releases()
    common = pd.Series(np.arange(12.0) + 4.0, index=pd.period_range("2020Q1", periods=12, freq="Q"), name="x")
    result = a.compare(b, "x", 2, outturn=common)
    fa, fb = a.errors.forecast.to_numpy(), b.errors.forecast.to_numpy()
    expected = diebold_mariano(common.to_numpy() - fa, common.to_numpy() - fb, horizon=2)
    close(result.statistic, expected.statistic)
    assert "outturn" in result.details
    data = Dataset.from_frame(pd.DataFrame({"x": common.to_numpy()}, index=common.index))
    close(a.compare(b, "x", 2, outturn=data).statistic, expected.statistic)


def test_combination_with_common_outturn_records_it():
    a, b = two_releases()
    common = pd.Series(np.arange(12.0) + 4.0, index=pd.period_range("2020Q1", periods=12, freq="Q"))
    r = combine_forecasts([a, b], outturn=common)
    assert r.errors["actual"].tolist() == common.tolist()
    close(r.errors["error"], common.to_numpy() - r.errors["forecast"].to_numpy())
    assert "outturn" in r.provenance.spec


def test_same_outturns_still_compare_and_combine():
    rng = np.random.default_rng(3)
    y = rng.normal(size=12)
    a, b = make_backtest(y, y + rng.normal(size=12), label="a"), make_backtest(y, y + rng.normal(size=12), label="b")
    assert np.isfinite(a.compare(b, "x", 2).statistic)
    assert combine_forecasts([a, b]).errors["actual"].tolist() == y.tolist()


def test_compare_dialog_passes_the_outturn():
    from pymetrix.commands.forecasting import CombineForecasts, CompareBacktests

    code = CompareBacktests(first="a", second="b", variable="x", horizon=2, outturn="latest").to_code()
    assert "outturn=latest" in code
    assert "outturn" not in CompareBacktests(first="a", second="b", variable="x", horizon=2).to_code()
    assert "outturn=latest" in CombineForecasts(backtests="a, b", outturn="latest").to_code()
