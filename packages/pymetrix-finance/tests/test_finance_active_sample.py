"""The finance plugin's estimators use the dataset's active sample: each built its data from every row, so a sample
set with ``with_sample`` was ignored. With returns five times as volatile after the cutoff, each must give what
trimming the data gives."""

import numpy as np
import pandas as pd
import pytest

from pymetrix import (Dataset, backtest_strategy, copula, factor_model, merton, mgarch, optimize_portfolio, performance,
                      risk_contributions)


def _returns():
    rng = np.random.default_rng(0)
    r = rng.multivariate_normal([0.0005, 0.0004, 0.0003, 0.0002], np.diag([1.0, 1.2, 0.8, 0.5]) * 1e-4 + 2e-5, size=400)
    r[300:] *= 5
    frame = pd.DataFrame(r, columns=["a", "b", "c", "mkt"], index=pd.period_range("2000-01", periods=400, freq="M", name="time"))
    frame["equity"] = 100 * np.exp(np.cumsum(frame["a"]))
    frame["debt"] = 80.0
    frame.loc[frame.index[300:], "debt"] = 400.0
    cutoff = str(frame.index[299])
    return Dataset.from_frame(frame).with_sample(end=cutoff), Dataset.from_frame(frame.iloc[:300])


def _numbers(result):
    frame = result.to_frame()
    return frame.select_dtypes("number").to_numpy(float)


CASES = {
    "optimize_portfolio": lambda d: np.asarray(optimize_portfolio(d, ["a", "b", "c"]).weights, float),
    "risk_contributions": lambda d: _numbers(risk_contributions(d, ["a", "b", "c"], [0.3, 0.3, 0.4])),
    "performance": lambda d: _numbers(performance(d, ["a", "b"])),
    "factor_model": lambda d: _numbers(factor_model(d, ["a", "b"], ["mkt"])),
    "backtest_strategy": lambda d: _numbers(backtest_strategy(d, ["a", "b", "c"], strategies=["equal_weight", "min_variance"], window=60)),
    "mgarch": lambda d: np.asarray([mgarch(d, ["a", "b"], model="ccc").loglike]),
    "copula": lambda d: np.asarray([copula(d, ["a", "b"], family="gaussian").loglike]),
    "merton": lambda d: _numbers(merton(d, "equity", "debt")),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_a_sample_cutoff_is_the_same_as_trimming(name):
    selected, trimmed = _returns()
    a, b = CASES[name](selected), CASES[name](trimmed)
    np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-10, equal_nan=True)
