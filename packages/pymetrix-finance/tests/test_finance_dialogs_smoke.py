"""The three finance dialogs no other test opened (Implied volatility, Volatility surface and Merton distance to
default): each opens as a form, runs, equals the call it stands for, and records that call."""

import os

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix.commands import Session
from pymetrix.commands.registry import COMMANDS
from pymetrix_finance import implied_volatility, merton, vol_surface
from pymetrix_finance.options import black_scholes


def _cmd(dialog, /, *args, **kw):
    return COMMANDS[dialog].cls(*args, **kw)


def _quotes():
    K = np.tile(np.arange(80.0, 125.0, 5.0), 2)
    T = np.repeat([0.5, 1.0], 9)
    vol = 0.2 + 0.1 * (K / 100 - 1) ** 2
    frame = pd.DataFrame({"quote": [f"q{i:02d}" for i in range(len(K))], "price": black_scholes(100, K, T, 0.02, vol),
                          "strike": K, "expiry": T})
    return Dataset.from_frame(frame, entity="quote")


def _firm():
    rng = np.random.default_rng(3)
    idx = pd.period_range("2015-01", periods=60, freq="M", name="time")
    assets = 100 * np.exp(np.cumsum(rng.normal(0.004, 0.06, 60)))
    equity = np.array([black_scholes(v, 70.0, 1, 0.02, 0.2) for v in assets])
    return Dataset.from_frame(pd.DataFrame({"mcap": equity, "debt": np.full(60, 70.0)}, index=idx))


def _session(data):
    s = Session()
    s.objects["data"] = data
    return s


def _recorded(s):
    record = s.history[-1]
    assert record.ok, record.error
    assert record.call is not None and record.code == record.call.to_code()
    return record.code


def test_implied_volatility():
    s = _session(_quotes())
    s.run(_cmd("ImpliedVolatility", "price", "strike", "expiry", spot=100.0, rate=0.02, name="smile"))
    direct = implied_volatility(s["data"], "price", "strike", "expiry", spot=100.0, rate=0.02)
    pd.testing.assert_frame_equal(s["smile"].frame, direct.frame)
    assert s["smile"].frame["implied vol"].to_numpy() == pytest.approx(0.2 + 0.1 * (s["data"].frame["strike"] / 100 - 1) ** 2,
                                                                       abs=1e-8)
    assert _recorded(s).startswith("smile = implied_volatility(data, ")


@pytest.mark.parametrize("model", ["svi", "sabr"])
def test_volatility_surface(model):
    s = _session(_quotes())
    s.run(_cmd("FitVolSurface", "price", "strike", "expiry", spot=100.0, rate=0.02, model=model, beta=0.5, name="surface"))
    direct = vol_surface(s["data"], "price", "strike", "expiry", spot=100.0, rate=0.02, model=model,
                         **({"beta": 0.5} if model == "sabr" else {}))
    pd.testing.assert_frame_equal(s["surface"].params, direct.params)
    code = _recorded(s)
    assert code.startswith("surface = vol_surface(data, ") and ("beta=0.5" in code) == (model == "sabr")


def test_merton_distance_to_default():
    s = _session(_firm())
    s.run(_cmd("MertonDistance", "mcap", "debt", horizon=1.0, name="firm"))
    direct = merton(s["data"], "mcap", "debt", horizon=1.0)
    pd.testing.assert_frame_equal(s["firm"].frame, direct.frame)
    assert s["firm"].asset_vol == pytest.approx(direct.asset_vol, rel=1e-12)
    assert _recorded(s).startswith("firm = merton(data, ")


def test_the_three_forms_open():
    pytest.importorskip("PySide6.QtWidgets")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets

    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from pymetrix.ui.qt import command_dialog

    quotes, firm = _session(_quotes()), _session(_firm())
    for name, s in (("ImpliedVolatility", quotes), ("FitVolSurface", quotes), ("MertonDistance", firm)):
        assert command_dialog(COMMANDS[name].cls, s) is not None, name
