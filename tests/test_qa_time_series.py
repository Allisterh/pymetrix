"""Time-series QA of the a25 integration branch (independent QA, December 2026).

KPSS took an explicit ``lags=0`` for "not given" and chose the lags from the data instead (6 rather than 0 with a
constant; with a trend the 5% conclusion changed). Only an empty setting now means automatic, and the result keeps
the setting asked for beside the lags used.

The trend-cycle filters refused a dated blank inside the sample but accepted the same quarter when its row was
omitted, filtering 2003Q2 and 2003Q4 as if adjacent. A period with no row is now the same gap as a blank, checked
entity by entity in a panel, and the message names the first missing period.
"""

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix.errors import SpecificationError
from pymetrix.filters import (
    HP,
    BaxterKing,
    ChristianoFitzgerald,
    Hamilton,
    MovingAverage,
    trend_cycle,
)

stattools = pytest.importorskip("statsmodels.tsa.stattools")

METHODS = {"hp": HP(), "bk": BaxterKing(), "cf": ChristianoFitzgerald(), "hamilton": Hamilton(), "ma": MovingAverage()}


@pytest.fixture
def macro() -> pd.DataFrame:
    """104 quarters of a persistent series with a trend (the QA report's fixture, one variable)."""
    n = 104
    rng = np.random.default_rng(349)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = 0.89 * x[t - 1] + 0.03 * t + rng.normal(scale=0.6)
    return pd.DataFrame({"x": x}, index=pd.period_range("1994Q1", periods=n, freq="Q"))


@pytest.mark.filterwarnings("ignore::statsmodels.tools.sm_exceptions.InterpolationWarning")
@pytest.mark.parametrize("trend", ["c", "ct"])
@pytest.mark.parametrize("lags", [0, 3, "auto", "legacy"])
def test_kpss_takes_the_lags_given_zero_included(macro, trend, lags):
    expected = stattools.kpss(macro.x.to_numpy(), regression=trend, nlags=lags)
    result = Dataset.from_frame(macro).test("kpss", variable="x", trend=trend, lags=lags)
    np.testing.assert_allclose([result.statistic, result.p_value], expected[:2], rtol=1e-8, atol=1e-9)
    assert result.details["lags used"] == expected[2]
    assert result.details["lags requested"] == lags
    if lags == 0:
        assert result.details["lags used"] == 0


def test_kpss_an_empty_setting_is_automatic(macro):
    data = Dataset.from_frame(macro)
    empty, auto = data.test("kpss", variable="x", lags=""), data.test("kpss", variable="x", lags="auto")
    assert empty.statistic == auto.statistic and empty.details["lags used"] == auto.details["lags used"] > 0
    assert empty.details["lags requested"] == "auto"


@pytest.mark.parametrize("name", list(METHODS))
def test_an_omitted_quarter_is_refused_like_a_dated_blank(macro, name):
    missing = macro.index[38]  # 2003Q3
    blank = Dataset.from_frame(macro.assign(x=macro.x.mask(macro.index == missing)))
    omitted = Dataset.from_frame(macro.drop(index=missing))
    for data in (blank, omitted):
        with pytest.raises(SpecificationError, match="missing 2003Q3 inside its sample"):
            trend_cycle(data, "x", METHODS[name])


@pytest.mark.parametrize("name", list(METHODS))
def test_missing_periods_outside_the_sample_are_not_gaps(macro, name):
    trimmed = Dataset.from_frame(macro.iloc[2:-3])
    trend, _ = trend_cycle(trimmed, "x", METHODS[name])
    assert trend.notna().any()


def test_the_first_missing_period_is_named_whether_blank_or_omitted(macro):
    frame = macro.drop(index=macro.index[50]).assign(x=lambda f: f.x.mask(f.index == macro.index[60]))
    with pytest.raises(SpecificationError, match=f"missing {macro.index[50]} "):
        trend_cycle(Dataset.from_frame(frame), "x", HP())
    frame = macro.drop(index=macro.index[60]).assign(x=lambda f: f.x.mask(f.index == macro.index[50]))
    with pytest.raises(SpecificationError, match=f"missing {macro.index[50]} "):
        trend_cycle(Dataset.from_frame(frame), "x", HP())


def _panel(macro: pd.DataFrame, drop: dict[str, int]) -> Dataset:
    parts = []
    for i, country in enumerate(["AA", "BB"]):
        f = macro.assign(x=macro.x + i, country=country, time=macro.index)
        if country in drop:
            f = f.drop(index=macro.index[drop[country]])
        parts.append(f.reset_index(drop=True))
    return Dataset.from_frame(pd.concat(parts), entity="country", time="time", freq="Q")


@pytest.mark.parametrize("name", list(METHODS))
def test_a_panel_is_checked_entity_by_entity(macro, name):
    full = _panel(macro, {})
    trend, _ = trend_cycle(full, "x", METHODS[name])
    assert trend.notna().any()
    with pytest.raises(SpecificationError, match=r"x \(BB\) is missing 2003Q3"):
        trend_cycle(_panel(macro, {"BB": 38}), "x", METHODS[name])


def test_linearmodels_hac_takes_zero_lags():
    """hac_lags=0 asked for no autocovariances (White's errors); it was passed on as "not given", an automatic bandwidth."""
    pytest.importorskip("linearmodels")
    from pymetrix import Equation
    from pymetrix.ext.linearmodels import LIML

    rng = np.random.default_rng(0)
    n = 120
    z = rng.normal(size=n)
    x = z + rng.normal(size=n)
    y = 1 + 0.5 * x + rng.normal(size=n)
    data = Dataset.from_frame(pd.DataFrame({"y": y, "x": x, "z": z}, index=pd.period_range("1990Q1", periods=n, freq="Q")))

    def errors(**kw):
        fit = LIML(endog=["x"], instruments=["z"], **kw).estimate(Equation("y ~ x"), data)
        return np.sqrt(np.diag(np.asarray(fit.backend_result.cov)))

    np.testing.assert_allclose(errors(cov="hac", hac_lags=0), errors(cov="white"), rtol=1e-12)
    assert not np.allclose(errors(cov="hac"), errors(cov="white"))


# One rule for HAC lags everywhere: empty (None) = automatic, 4(n/100)^(2/9); 0 = no autocovariances (White's errors).
# GMM, MomentGMM and the Estimate and Rolling dialogs took 0 for automatic.


@pytest.fixture(scope="module")
def dated_iv():
    rng = np.random.default_rng(5)
    n = 300
    z1, z2, w, v = (rng.normal(size=n) for _ in range(4))
    x = 0.8 * z1 + 0.5 * z2 + 0.3 * w + v
    e = rng.normal(size=n)
    u = 0.6 * v + e + 0.5 * np.r_[0.0, e[:-1]]  # endogenous and autocorrelated
    y = 1.0 + 2.0 * x - 0.5 * w + u
    return Dataset.from_frame(pd.DataFrame({"y": y, "x": x, "w": w, "z1": z1, "z2": z2},
                                           index=pd.period_range("1950Q1", periods=n, freq="Q")))


def _gmm(data, **kw):
    from pymetrix import GMM, Equation

    return Equation("y ~ x + w").fit(data, method=GMM(instruments=["w", "z1", "z2"], **kw))


def test_gmm_hac_with_zero_lags_is_white(dated_iv):
    zero, white = _gmm(dated_iv, cov="hac", hac_lags=0), _gmm(dated_iv, cov="white")
    assert zero.stats["hac_lags"] == 0
    np.testing.assert_allclose(zero.params.values, white.params.values, rtol=1e-10)
    np.testing.assert_allclose(zero.params.se, white.params.se, rtol=1e-10)
    assert zero.stats["J"] == pytest.approx(white.stats["J"], rel=1e-10)
    from pymetrix.estimation.gmm import _S

    Z, u = zero.extra["instruments"].to_numpy(float), zero.resid.to_numpy(float)
    g = Z * u[:, None]
    by_hand = g.T @ g / len(u)  # a Bartlett S with no autocovariances: the outer products alone
    np.testing.assert_allclose(_S("hac", Z, u, 0), by_hand, rtol=1e-12)
    assert not np.allclose(_S("hac", Z, u, None), by_hand, rtol=1e-3)  # empty: the automatic lags


def test_gmm_hac_with_no_lags_given_is_automatic(dated_iv):
    auto, white = _gmm(dated_iv, cov="hac"), _gmm(dated_iv, cov="white")
    n = len(auto.resid)
    assert auto.stats["hac_lags"] == int(np.floor(4 * (n / 100) ** (2 / 9))) > 0
    assert not np.allclose(auto.params.se, white.params.se, rtol=1e-3)
    fixed = _gmm(dated_iv, cov="hac", hac_lags=int(auto.stats["hac_lags"]))
    np.testing.assert_allclose(auto.params.se, fixed.params.se, rtol=1e-12)


def test_moment_gmm_hac_with_zero_lags_is_white():
    from pymetrix.estimation.gmm import MomentGMM

    rng = np.random.default_rng(3)
    n = 400
    x = rng.normal(size=n)
    y = 1 + 2 * x + rng.normal(size=n) * (1 + np.abs(x))
    frame = pd.DataFrame({"y": y, "x": x}, index=pd.period_range("1900Q1", periods=n, freq="Q"))

    def moments(p, f):
        e = f.y - p["a"] - p["b"] * f.x
        return np.column_stack([e, e * f.x])

    X = np.column_stack([np.ones(n), x])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    bread = np.linalg.inv(X.T @ X)
    white = np.sqrt(np.diag(bread @ (X.T * e ** 2) @ X @ bread))
    zero = MomentGMM(moments, start_params={"a": 0.0, "b": 0.0}, cov="hac", hac_lags=0).fit(frame)
    assert zero.stats["hac_lags"] == 0
    assert np.allclose(zero.params.se, white, rtol=1e-5)
    auto = MomentGMM(moments, start_params={"a": 0.0, "b": 0.0}, cov="hac").fit(frame)
    assert auto.stats["hac_lags"] == int(np.floor(4 * (n / 100) ** (2 / 9)))
    assert not np.allclose(auto.params.se, white, rtol=1e-3)


def test_the_estimate_and_rolling_dialogs_tell_empty_from_zero():
    from pymetrix.commands.builtin import FitEquation, FitRolling

    assert FitEquation("y ~ x", method="GMM", instruments="z1 z2", cov="hac")._method().hac_lags is None
    assert FitEquation("y ~ x", method="GMM", instruments="z1 z2", cov="hac", hac_lags=0)._method().hac_lags == 0
    assert FitEquation("y ~ x", cov="hac", hac_lags=0)._method().hac_lags == 0
    assert FitRolling("y ~ x", cov="hac")._method().hac_lags is None
    assert FitRolling("y ~ x", cov="hac", hac_lags=0)._method().hac_lags == 0


@pytest.mark.parametrize("command", ["fit_equation", "fit_rolling"])
def test_steps_saved_with_zero_hac_lags_still_mean_automatic(command):
    from pymetrix.commands.registry import from_json

    old = {"kind": "command", "id": f"pymetrix:{command}", "version": 1,
           "fields": {"formula": "y ~ x", "cov": "hac", "hac_lags": 0}}
    assert from_json(old).hac_lags is None  # 0 meant automatic then; it is empty now
    old["fields"]["hac_lags"] = 4
    assert from_json(old).hac_lags == 4
