"""The stationarity table of a panel (pymetrix.stationarity_table): each p-value against statsmodels' adfuller and kpss
called directly on the same transformed series; the order of integration found for simulated I(0), I(1) and I(2)
series and a logged exponential random walk; the three rules; series that cannot be tested; the codes applied; and
the dialog."""

import warnings

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, apply_tcodes, stationarity_table
from pymetrix.errors import SpecificationError

stattools = pytest.importorskip("statsmodels.tsa.stattools")


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(7)
    n = 240
    e = rng.normal(size=(n, 4))
    ar = np.zeros(n)
    for t in range(1, n):
        ar[t] = 0.5 * ar[t - 1] + e[t, 0]
    rw = 10 + np.cumsum(e[:, 1])
    i2 = np.cumsum(np.cumsum(0.5 * e[:, 2]))
    level = 100 * np.exp(np.cumsum(0.01 + 0.02 * e[:, 3]))  # positive, its log a random walk with drift
    idx = pd.period_range("1960-01", periods=n, freq="M", name="time")
    return Dataset.from_frame(pd.DataFrame({"ar": ar, "rw": rw, "i2": i2, "level": level, "flat": 1.0}, index=idx))


def _differenced(x, d):
    for _ in range(d):
        x = x.diff()
    return x.dropna().to_numpy(float)


@pytest.mark.reference("stationarity_table", ref="statsmodels adfuller and kpss", what="ADF and KPSS statistics and p-values by differences",
                       tol="1e-12")
def test_each_p_value_is_statsmodels_on_the_transformed_series(panel):
    from pymetrix.stats.data_tests import _adf_max_lag

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st = stationarity_table(panel, ["ar", "rw", "i2", "level"], log=["level"], trend="c")
        checked = 0
        for name in ["ar", "rw", "i2", "level"]:
            x = np.log(panel.frame[name]) if name == "level" else panel.frame[name]
            for d in range(int(st.frame.loc[name, "d"]) + 1):
                z = _differenced(x, d)
                adf = stattools.adfuller(z, maxlag=_adf_max_lag(len(z), 1, ""), regression="c", autolag="AIC")
                kpss = stattools.kpss(z, regression="c", nlags=int(3 * np.sqrt(len(z)) / 13))  # R's forecast::ndiffs' lags
                assert st.frame.loc[name, f"ADF stat (d={d})"] == pytest.approx(adf[0], rel=1e-12)
                assert st.frame.loc[name, f"ADF p (d={d})"] == pytest.approx(adf[1], rel=1e-12)
                assert st.frame.loc[name, f"KPSS stat (d={d})"] == pytest.approx(kpss[0], rel=1e-12)
                assert st.frame.loc[name, f"KPSS p (d={d})"] == pytest.approx(kpss[1], rel=1e-12)
                checked += 1
    assert checked >= 7


def test_the_orders_of_integration_and_codes(panel):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st = stationarity_table(panel, ["ar", "rw", "i2", "level", "flat"], log=["level"])
    assert st.codes() == {"ar": 1, "rw": 2, "i2": 3, "level": 5}  # the constant series is not tested
    assert list(st.frame.loc[["ar", "rw", "i2", "level"], "d"]) == [0, 1, 2, 1] and st.unsettled == []
    assert st.frame.loc["flat", "error"].startswith("d=0:") and np.isnan(st.frame.loc["flat", "code"])
    assert "Not tested: flat" in " ".join(st.summary().notes)
    assert np.isnan(st.frame.loc["ar", "ADF p (d=1)"])  # stops at the first stationary order
    applied = st.apply(panel)
    expected = apply_tcodes(panel, {"ar": 1, "rw": 2, "i2": 3, "level": 5})
    pd.testing.assert_frame_equal(applied.frame, expected.frame)
    assert applied.variables["level"].extra["tcode"] == 5
    assert st.provenance.method["codes"] == st.codes() and st.provenance.method["rule"] == "kpss"
    titles = [t for t, _ in __import__("pymetrix.views", fromlist=["x"]).view_sections(st)]
    assert titles[:3] == ["Summary", "Tests", "Statistics"]


def test_the_rules_and_the_limit_on_differences(panel):
    from pymetrix.stationarity import _stationary

    assert _stationary("kpss", 0.9, 0.06, 0.05) and not _stationary("kpss", 0.01, 0.04, 0.05)
    assert _stationary("adf", 0.01, 0.01, 0.05) and not _stationary("adf", 0.2, 0.1, 0.05)
    assert _stationary("both", 0.01, 0.1, 0.05) and not _stationary("both", 0.01, 0.01, 0.05) and not _stationary("both", 0.2, 0.1, 0.05)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        capped = stationarity_table(panel, ["rw", "i2"], max_diff=1)
        both = stationarity_table(panel, ["ar", "rw"], rule="both")
        logged = stationarity_table(panel, ["level", "rw", "flat"], log=True)
    assert capped.frame.loc["i2", "d"] == 1 and capped.unsettled == ["i2"] and capped.codes()["i2"] == 2
    assert "1 (not settled)" in capped.summary().rows[list(capped.frame.index).index("i2")]
    assert "Not stationary by the rule within 1 differences: i2." in capped.summary().notes
    assert both.codes() == {"ar": 1, "rw": 2}
    assert logged.frame.loc["level", "log"] and logged.frame.loc["flat", "log"]  # 1.0 everywhere is positive: logged, then not testable
    assert logged.frame.loc["flat", "error"] != ""
    assert bool(logged.frame.loc["rw", "log"]) == bool((panel.frame["rw"] > 0).all())  # log=True: every series with positive values


def test_kpss_at_its_tables_top_does_not_reject(panel):
    """KPSS's p-value stops at 0.10 (any statistic below the 10% critical value): that is not a rejection at
    alpha = 0.10, or no series would ever be stationary at that level."""
    from pymetrix.stationarity import _stationary

    assert _stationary("kpss", 0.9, 0.1, 0.1) and _stationary("both", 0.01, 0.1, 0.1)
    assert not _stationary("kpss", 0.9, 0.08, 0.1) and not _stationary("kpss", 0.9, 0.01, 0.01)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        noise = Dataset.from_frame(pd.DataFrame({"w": np.random.default_rng(1).normal(size=240)}, index=panel.frame.index))
        table = stationarity_table(noise, ["w"], alpha=0.1)
    assert table.frame.loc["w", "KPSS p (d=0)"] == 0.1 and table.codes() == {"w": 1}  # was 3: two differences of white noise


def test_kpss_at_its_tables_floor_rejects_below_one_percent(panel):
    """KPSS's p-value also stops at 0.01 (any statistic beyond the 1% critical value): that is a rejection at any
    alpha, so with alpha = 0.005 an I(2) series is not called stationary at its level (it was: 0.01 > 0.005)."""
    from pymetrix.stationarity import _stationary

    assert not _stationary("kpss", 0.9, 0.01, 0.005) and _stationary("kpss", 0.9, 0.012, 0.005)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        table = stationarity_table(panel, ["i2"], alpha=0.005)
    assert table.frame.loc["i2", "KPSS p (d=0)"] == 0.01 and table.codes() == {"i2": 3}


def test_kpss_takes_the_lags_of_rs_ndiffs(panel):
    """forecast::ndiffs (R/unitRoot.R, kpss_wrap) calls urca's ur.kpss with use.lag = trunc(3 * sqrt(length(x)) / 13),
    x the series as tested at each difference; statsmodels' automatic choice gave 6 lags where ndiffs uses 3 (n = 240)."""
    from pymetrix.stationarity import ndiffs_kpss_lags

    assert [ndiffs_kpss_lags(n) for n in (16, 18, 19, 100, 120, 239, 240)] == [0, 0, 1, 2, 2, 3, 3]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st = stationarity_table(panel, ["ar", "rw"])
    assert st.tests[("ar", 0)]["kpss"].details["lags used"] == 3 and st.tests[("rw", 1)]["kpss"].details["lags used"] == 3


def test_settings_are_checked(panel):
    for kwargs, message in (({"rule": "pp"}, "rule"), ({"trend": "n"}, "trend"), ({"alpha": 1.5}, "alpha"), ({"max_diff": 3}, "max_diff"),
                            ({"names": ["nope"]}, "no series"), ({"names": ["ar"], "log": ["ar"]}, "at or below zero"),
                            ({"names": ["rw"], "log": ["level"]}, "not tested")):
        with pytest.raises(SpecificationError, match=message):
            stationarity_table(panel, **kwargs)


def test_the_dialog_records_a_call_that_replays(panel):
    from pymetrix.commands import Session
    from pymetrix.commands.nowcast_tools import UnitRootTable

    session = Session()
    session.objects["data"] = panel
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session.run(UnitRootTable(series="ar, rw, level", log="level", rule="both", name="st"))
        code = session.history[-1].code
        assert code == "st = stationarity_table(data, names=['ar', 'rw', 'level'], rule='both', log=['level'])"
        namespace = dict(session.namespace) | {"data": panel}
        exec(code, namespace)
    assert namespace["st"].codes() == session["st"].codes() == {"ar": 1, "rw": 2, "level": 5}
    assert UnitRootTable(series="nope").validate(session) == ["no series 'nope' in data"]
    assert UnitRootTable(log="level", log_positive=True).validate(session) == ["tick the series to log, or log every positive series, not both"]
