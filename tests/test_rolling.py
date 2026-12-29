import numpy as np
import pandas as pd
import pytest
pytest.importorskip("statsmodels")  # reference library for these tests
import statsmodels.api as sm  # noqa: E402
from statsmodels.stats.diagnostic import recursive_olsresiduals  # noqa: E402

from pymetrix import Dataset, Equation, forecast_accuracy
from pymetrix.commands import FitRolling, Session


def _series(y, x) -> Dataset:
    index = pd.period_range("1980Q1", periods=len(y), freq="Q", name="time")
    return Dataset.from_frame(pd.DataFrame({"y": y, "x": x}, index=index))


@pytest.fixture
def stable() -> Dataset:
    rng = np.random.default_rng(21)
    x = rng.normal(size=120)
    return _series(1 + 0.5 * x + rng.normal(scale=0.5, size=120), x)


@pytest.fixture
def broken() -> Dataset:
    """The slope jumps from 0.5 to 1.5 two-thirds of the way through."""
    rng = np.random.default_rng(22)
    x = rng.normal(size=120)
    slope = np.where(np.arange(120) < 80, 0.5, 1.5)
    return _series(1 + slope * x + rng.normal(scale=0.5, size=120), x)


def test_rolling_windows_match_direct_fits(stable):
    eq = Equation("y ~ x")
    roll = eq.fit_rolling(stable, window=40)
    assert len(roll.fits) == 81 and not roll.failed
    end = pd.Period("1995Q4", "Q")
    direct = eq.fit(stable, span=("1986Q1", "1995Q4"))
    assert np.allclose(roll.params.frame.loc[end].to_numpy(), direct.params.values)
    assert np.allclose(roll.se.frame.loc[end].to_numpy(), direct.params.se)
    assert roll.stats.frame.loc[end, "nobs"] == 40


def test_recursive_ends_at_the_full_sample(stable):
    eq = Equation("y ~ x")
    rec = eq.fit_recursive(stable, min_obs=20)
    assert len(rec.fits) == 101
    assert np.allclose(rec.params.frame.iloc[-1].to_numpy(), eq.fit(stable).params.values)
    assert rec.stats.frame["nobs"].iloc[0] == 20
    assert "Recursive" in str(rec.summary())
    assert {"±2 s.e. lower", "±2 s.e. upper"} <= set(rec.plot(["x"]).data().columns)


def test_pseudo_out_of_sample_forecasts(stable):
    roll = Equation("y ~ x").fit_rolling(stable, window=40)
    fc = roll.forecast(stable, horizon=1)
    assert len(fc) == 80  # the last window has nothing left to forecast
    first = fc.frame.iloc[0]
    assert first["origin"] == "1989Q4"
    own = roll.fits[pd.Period("1989Q4", "Q")].forecast(stable, span=("1990Q1", "1990Q1")).frame.iloc[0]
    assert np.isclose(first["forecast"], own["forecast"])
    assert np.allclose(fc["error"], fc["actual"] - fc["forecast"])
    assert forecast_accuracy(fc["actual"], fc["forecast"]).rows[0][0] == 80


def test_recursive_residuals_match_statsmodels(stable):
    fit = Equation("y ~ x").fit(stable)
    rr = fit.recursive_residuals()
    X = fit.design.to_numpy()
    y = X @ fit.params.values + fit.resid.to_numpy()
    ref = recursive_olsresiduals(sm.OLS(y, X).fit())
    m = len(rr)
    assert m == 118
    assert np.allclose(rr["recursive_resid"], np.asarray(ref[4])[-m:])
    assert np.allclose(rr["cusum"], np.asarray(ref[5])[-m:])
    assert np.allclose(rr["cusum_upper"], 0.948 * (np.sqrt(m) + 2 * np.arange(1, m + 1) / np.sqrt(m)))


def test_cusum_tests_detect_breaks(stable, broken):
    assert not Equation("y ~ x").fit(stable).test("cusum").reject()
    assert not Equation("y ~ x").fit(stable).test("cusumsq").reject()
    rng = np.random.default_rng(23)
    x = rng.normal(size=120)
    drift = _series(np.r_[np.zeros(60), np.linspace(0, 6, 60)] + 0.5 * x + rng.normal(scale=0.3, size=120), x)
    assert Equation("y ~ x").fit(drift).test("cusum").reject()
    scale = np.where(np.arange(120) < 60, 0.2, 1.5)
    noisy = _series(1 + 0.5 * x + scale * rng.normal(size=120), x)
    sq = Equation("y ~ x").fit(noisy).test("cusumsq")
    # Durbin's (1969) two-sided 5% value for about 59 pairs is close to 0.17
    assert sq.reject() and 0.15 < sq.critical_values["5%"] < 0.19
    roll = Equation("y ~ x").fit_rolling(broken, window=30)  # the slope break shows in rolling estimates
    assert roll.params.frame["x"].iloc[0] < 0.8 < 1.2 < roll.params.frame["x"].iloc[-1]


def test_rolling_command(stable):
    session = Session()
    session.objects["data"] = stable
    session.run(FitRolling("y ~ x", window=40, name="roll"))
    session.run(FitRolling("y ~ x", min_obs=30, name="rec"))
    script = session.script()
    assert "roll = Equation('y ~ x').fit_rolling(data, 40, method=OLS())" in script
    assert "rec = Equation('y ~ x').fit_recursive(data, min_obs=30, method=OLS())" in script
    ns = {"data": stable}
    exec(script, ns)
    assert len(ns["rec"].fits) == 91


def test_the_rolling_dialog_keeps_a_row_condition_and_weights(stable):
    frame = stable.frame.assign(w=np.tile([1.0, 2.0, 3.0], 40), flag=np.tile([1.0, 1.0, 1.0, 0.0], 30))
    data = Dataset.from_frame(frame)
    session = Session()
    session.objects["data"] = data
    session.run(FitRolling("y ~ x", window=40, step=20, where="flag == 1", weights="w", name="roll"))
    session.run(FitRolling("y ~ x", min_obs=30, step=30, where="flag == 1", weights="w", name="rec"))
    script = session.script()
    assert "fit_rolling(data, 40, method=OLS(), step=20, where='flag == 1', weights='w')" in script
    assert "fit_recursive(data, min_obs=30, method=OLS(), step=30, where='flag == 1', weights='w')" in script
    direct = Equation("y ~ x").fit_rolling(data, 40, step=20, where="flag == 1", weights="w")
    for end, fit in direct.fits.items():
        got = session.objects["roll"].fits[end]
        np.testing.assert_allclose(got.params.values, fit.params.values, rtol=1e-12)
        assert got.provenance.weights["name"] == "w" and got.stats["nobs"] == 30  # 40 periods, a quarter flagged out
    ns = {"data": data}
    exec(script, ns)
    np.testing.assert_allclose(ns["rec"].fits[max(ns["rec"].fits)].params.values,
                               Equation("y ~ x").fit(data, where="flag == 1", weights="w").params.values, rtol=1e-12)


def test_a_regressor_not_yet_estimable_gives_no_recursive_residual():
    """US GDP growth on its lag and a COVID dummy (2020Q2-Q3). Before 2020Q2 the dummy is 0 in every observation, so
    its coefficient cannot be estimated from them, and the forecast of 2020Q2 has no bounded variance: Brown, Durbin and
    Evans's recursive residuals start each parameter from the observation that identifies it. pinv gave that
    direction zero variance, and 2020Q2 a standardised residual of -32.6, seven times the others' spread. It now has
    none, as the first k observations have none; 2020Q3, forecast from a dummy estimated on 2020Q2, keeps its own."""
    from pymetrix.stats.stability import recursive_residuals

    q = Dataset.example("us_macro").derive(dy="400*dlog(gdpc1)")
    f = q.frame[["dy"]].dropna()
    f["covid"] = ((f.index >= pd.Period("2020Q2")) & (f.index <= pd.Period("2020Q3"))).astype(float)
    fit = Equation("dy ~ dy[-1] + covid").fit(Dataset.from_frame(f))
    w, index, k = recursive_residuals(fit)
    assert pd.Period("2020Q2") not in index and pd.Period("2020Q3") in index
    assert len(w) == len(fit.resid) - k - 1 and np.isfinite(w).all()
    plain = Equation("dy ~ dy[-1]").fit(Dataset.from_frame(f))
    w0, index0, _ = recursive_residuals(plain)  # before 2020 the two fits are the same regression
    a, b = pd.Series(w, index=index), pd.Series(w0, index=index0)
    early = a.index[(a.index < pd.Period("2020Q2")) & a.index.isin(b.index)]
    assert len(early) > 200 and np.allclose(a[early], b[early])
    table = fit.recursive_residuals().frame
    assert list(table.index) == list(index)
