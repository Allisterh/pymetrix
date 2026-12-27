"""A bridge equation's missing months forecast by a VAR of its indicators together (Bridge(..., fill="var"),
pymetrix.nowcast.fill_edge_var): on a balanced edge the forecasts are statsmodels' VAR forecasts; on a ragged edge
each missing month is its expected value given the figures already out (the normal conditional mean, checked
against the formula on one step), so one indicator's newer figure moves another's forecast; the bridge's nowcast,
band and dialog take it, and the default (each indicator's own autoregression) is unchanged."""

import numpy as np
import pandas as pd
import pytest

from pymetrix import Bridge, Dataset
from pymetrix.commands import FitBridge, Session
from pymetrix.nowcast import _var_edge, fill_edge, fill_edge_var

NAMES = ["gr", "gip"]


@pytest.fixture(scope="module")
def data():
    q = Dataset.example("sample_macro").derive(gy="400*dlog(y)")
    m = Dataset.example("sample_monthly").derive(gr="1200*dlog(retail)", gip="1200*dlog(ip)")
    return q, m


def _ragged(m: Dataset, cut: int = 2) -> Dataset:
    """gip's last ``cut`` months missing: gr is a month or two ahead."""
    frame = m.frame.copy()
    frame.loc[frame.index[-cut:], "gip"] = np.nan
    return Dataset(frame, m.axes, m.variables, None, m.meta)


def test_on_a_balanced_edge_the_forecasts_are_statsmodels_var(data):
    from statsmodels.tsa.api import VAR

    _, m = data
    y = m.frame[NAMES].dropna()
    through = y.index[-1] + 3
    filled = fill_edge_var(m, 2, through=through, names=NAMES)
    expected = VAR(y.to_numpy(float)).fit(2, trend="c").forecast(y.to_numpy(float)[-2:], 3)
    assert np.allclose(filled.frame.loc[y.index[-1] + 1:through, NAMES].to_numpy(float), expected)


def test_a_ragged_edge_is_conditioned_on_the_figures_out(data):
    _, m = data
    ragged = _ragged(m, 1)  # gr known in the last month, gip not
    last = ragged.frame.index[-1]
    frame, cells, cov = _var_edge(ragged, 2, last, NAMES)
    assert cells == [("gip", last)] and cov.shape == (1, 1)
    # the unconditional one-step forecasts and residual covariance, from the balanced edge
    y = ragged.frame.loc[:last - 1, NAMES].dropna().to_numpy(float)
    from statsmodels.tsa.api import VAR

    fit = VAR(y).fit(2, trend="c")
    mean = fit.forecast(y[-2:], 1)[0]
    sigma = np.asarray(fit.sigma_u, float)
    surprise = ragged.frame.at[last, "gr"] - mean[0]
    assert frame.at[last, "gip"] == pytest.approx(mean[1] + sigma[1, 0] / sigma[0, 0] * surprise)
    assert cov[0, 0] == pytest.approx(sigma[1, 1] - sigma[1, 0] ** 2 / sigma[0, 0])
    assert frame.at[last, "gr"] == ragged.frame.at[last, "gr"]  # a figure out is kept as it is
    moved = ragged.frame.copy()  # a higher figure for gr moves gip's forecast by the regression slope
    moved.loc[last, "gr"] += 1.0
    again, _, _ = _var_edge(Dataset(moved, m.axes, m.variables, None, m.meta), 2, last, NAMES)
    assert again.at[last, "gip"] - frame.at[last, "gip"] == pytest.approx(sigma[1, 0] / sigma[0, 0])
    assert fill_edge(ragged, 2).frame.at[last, "gip"] != pytest.approx(frame.at[last, "gip"])  # the AR ignores gr


def test_the_bridge_nowcast_band_and_dialog_take_it(data):
    q, m = data
    ragged = _ragged(m)
    ar = Bridge("gy ~ gr + gip").fit(q, ragged)
    var = Bridge("gy ~ gr + gip", fill="var").fit(q, ragged)
    assert np.allclose(ar.params.values, var.params.values)  # the fill matters for nowcasting only
    assert ar.nowcast(q, ragged).iloc[-1] != pytest.approx(var.nowcast(q, ragged).iloc[-1])
    density = var.nowcast_density(q, ragged)
    assert density.se.iloc[-1] > 0 and "VAR(2)" in density.source
    assert "VAR(2) of the indicators" in "\n".join(var.summary().notes)
    with pytest.raises(Exception, match="fill is 'ar' or 'var'"):
        Bridge("gy ~ gr", fill="kalman")
    s = Session()
    s.objects.update(quarterly=q, monthly=ragged)
    cmd = FitBridge("gy ~ gr + gip", "quarterly", high="monthly", fill="var")
    assert "fill='var'" in cmd.to_code() and "fill=" not in FitBridge("gy ~ gr + gip", "quarterly", high="monthly").to_code()
    fitted = s.run(cmd)
    assert fitted.spec.fill == "var" and fitted.nowcast(q, ragged).iloc[-1] == pytest.approx(var.nowcast(q, ragged).iloc[-1])
