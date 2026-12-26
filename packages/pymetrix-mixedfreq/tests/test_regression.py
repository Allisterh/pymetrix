"""Mixed-frequency dynamic regression and ECM: equal to Chow-Lin where they coincide, reparametrisations agree, parameters
recovered from simulated annual data, identification diagnostics, bootstrap, draws and refusals."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pymetrix import Dataset, TemporalDisaggregation
from pymetrix.errors import NotFoundError, SpecificationError

from pymetrix_mixedfreq import MixedFrequencyECM, MixedFrequencyRegression


def _data(years: int = 30, rho: float = 0.6, seed: int = 3, noise: float = 0.5) -> tuple[Dataset, Dataset, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = 4 * years
    hi = pd.period_range("1990Q1", periods=n, freq="Q", name="time")
    lo = pd.period_range("1990", periods=years, freq="Y", name="time")
    x = np.cumsum(rng.normal(size=n)) + 50
    y = np.zeros(n)
    y[0] = 2 + 0.5 * x[0]
    for t in range(1, n):
        y[t] = rho * y[t - 1] + 2 + 0.5 * x[t] + rng.normal()
    z = 1 + 0.8 * y + rng.normal(size=n) * noise
    z[: n // 6] = np.nan  # a ragged start
    high = Dataset.from_frame(pd.DataFrame({"x": x, "z": z}, index=hi))
    low = Dataset.from_frame(pd.DataFrame({"y": y.reshape(years, 4).sum(1)}, index=lo))
    return low, high, y


@pytest.mark.parametrize("rho", [0.0, 0.7])
def test_equals_chow_lin_without_lags(rho: float) -> None:
    low, high, _ = _data()
    td = TemporalDisaggregation("y ~ x", rho=rho).fit(low, high)
    errors = "ar1" if rho else "white"
    fit = MixedFrequencyRegression("y ~ x", lags=0, errors=errors, fixed={"phi": rho} if rho else None).fit(low, high)
    assert np.abs(fit.series - td.series).max() < 1e-9 * np.abs(td.series).max()
    assert np.allclose(fit.params[["const", "x"]].to_numpy(float), td.params, rtol=1e-9)
    assert fit.loglike == pytest.approx(td.info["loglike"], abs=1e-8)
    assert fit.check() < 1e-9


def test_recovers_a_quarterly_dynamic_regression() -> None:
    low, high, y = _data(years=40, seed=11)
    fit = MixedFrequencyRegression("y ~ x", lags=1).fit(low, high)
    assert fit.converged
    assert abs(fit.params["rho1"] - 0.6) < 4 * fit.bse["rho1"]
    assert abs(fit.params["x"] - 0.5) < 4 * fit.bse["x"]
    assert fit.check() < 1e-8
    chow_lin = TemporalDisaggregation("y ~ x").fit(low, high).series.to_numpy()
    rmse = lambda s: float(np.sqrt(np.mean((s - y) ** 2)))  # noqa: E731
    assert rmse(fit.series.to_numpy()) < rmse(chow_lin)  # the right model reconstructs the quarters better
    joint = MixedFrequencyRegression("y ~ x", lags=1, indicators=["z"]).fit(low, high)
    assert rmse(joint.series.to_numpy()) < rmse(fit.series.to_numpy())  # and the indicator helps more
    assert abs(joint.params["loading:z"] - 0.8) < 4 * joint.bse["loading:z"]
    assert "Experimental" in str(fit.summary())


def test_fixed_parameters_and_coefficients() -> None:
    low, high, _ = _data()
    fit = MixedFrequencyRegression("y ~ x", lags=1).fit(low, high)
    again = MixedFrequencyRegression("y ~ x", lags=1, fixed={"rho1": fit.params["rho1"], "x": fit.params["x"]}).fit(low, high)
    assert again.loglike == pytest.approx(fit.loglike, abs=1e-5)
    assert again.params["x"] == fit.params["x"] and again.bse["x"] == 0
    assert again.params["const"] == pytest.approx(fit.params["const"], rel=1e-4)
    with pytest.raises(NotFoundError, match="not a parameter"):
        MixedFrequencyRegression("y ~ x", fixed={"theta": 1}).fit(low, high)


def test_two_lags_and_ar_errors_run() -> None:
    low, high, _ = _data()
    fit = MixedFrequencyRegression("y ~ x + x[-1]", lags=2, errors="ar1").fit(low, high)
    assert {"rho1", "rho2", "phi", "x", "x[-1]"} <= set(fit.params.index)
    assert fit.check() < 1e-8


def test_ecm_is_the_reparametrised_regression() -> None:
    low, high, _ = _data()
    ecm = MixedFrequencyECM("y ~ x").fit(low, high)
    reg = MixedFrequencyRegression("y ~ x[-1] + d(x)", lags=1, rho_bounds=(-0.99, 0.999)).fit(low, high)
    assert ecm.loglike == pytest.approx(reg.loglike, abs=1e-4)
    lam = ecm.params["lambda"]
    assert lam == pytest.approx(reg.params["rho1"] - 1, abs=1e-3)
    assert ecm.params["beta:x"] == pytest.approx(-reg.params["x[-1]"] / (reg.params["rho1"] - 1), rel=1e-2)
    assert ecm.bse["beta:x"] > 0
    fixed = MixedFrequencyECM("y ~ x", long_run={"x": float(ecm.params["beta:x"])}).fit(low, high)
    assert fixed.loglike == pytest.approx(ecm.loglike, abs=1e-3)  # fixed at the estimate: the same maximum
    assert fixed.params["beta:x"] == pytest.approx(ecm.params["beta:x"]) and fixed.bse["beta:x"] == 0
    worse = MixedFrequencyECM("y ~ x", long_run={"x": 3.0}).fit(low, high)
    assert worse.loglike < ecm.loglike


def test_identification_and_profile() -> None:
    low, high, _ = _data()
    fit = MixedFrequencyRegression("y ~ x", lags=1).fit(low, high)
    prof = fit.profile("rho1", points=11)
    assert prof["lr"].min() >= -1e-4 and list(prof.columns) == ["value", "loglike", "lr"]
    table = fit.identification(points=11)
    frame = table.to_frame() if hasattr(table, "to_frame") else None
    assert "rho1" in str(table) and "identified" in str(table)
    assert frame is None or len(frame) == 1
    lo, hi = table.rows[0][2], table.rows[0][3]
    for end in (lo, hi):  # the ends are where the likelihood ratio is 3.84, to the interpolation's accuracy: on this
        # 11-point grid (rho steps of 0.2) the root likelihood ratio to within 0.05 of 1.96
        assert np.sqrt(2 * (fit.loglike - fit._profile_at("rho1", end)[0])) == pytest.approx(1.96, abs=0.05)
    # a near-flat direction: rho and phi together are barely told apart by annual sums of a short sample
    short_low, short_high, _ = _data(years=10, seed=5)
    weak = MixedFrequencyRegression("y ~ x", lags=1, errors="ar1").fit(short_low, short_high)
    assert "weak" in str(weak.identification(points=9))
    with pytest.raises(NotFoundError):
        fit.profile("x")


def test_bootstrap_and_draws() -> None:
    low, high, _ = _data()
    fit = MixedFrequencyRegression("y ~ x", lags=1).fit(low, high)
    boot = fit.bootstrap(12, seed=4)
    assert len(boot.draws) + boot.failures == 12
    again = fit.bootstrap(12, seed=4)
    assert np.allclose(boot.draws.to_numpy(), again.draws.to_numpy())
    assert "bias-corrected" in str(boot.summary())
    paths = fit.draws(200, seed=1)
    assert paths.values.shape == (200, len(fit.series))
    assert paths.check() < 1e-5 * float(np.abs(fit.problem.y_low).max())
    band = fit.intervals(0.9)
    assert (band["upper"] >= band["lower"]).all()


def test_refusals() -> None:
    low, high, _ = _data()
    with pytest.raises(SpecificationError, match="lags is"):
        MixedFrequencyRegression("y ~ x", lags=3).fit(low, high)
    with pytest.raises(SpecificationError, match="errors is"):
        MixedFrequencyRegression("y ~ x", errors="ma1").fit(low, high)
    with pytest.raises(NotFoundError, match="indicator"):
        MixedFrequencyRegression("y ~ x", indicators=["w"]).fit(low, high)
    with pytest.raises(NotFoundError, match="no series"):
        MixedFrequencyRegression("q ~ x").fit(low, high)
    with pytest.raises(SpecificationError, match="rho_bounds"):
        MixedFrequencyRegression("y ~ x", rho_bounds=(0.5, 1.5)).fit(low, high)
    few_low = Dataset.from_frame(low.frame.iloc[:4])
    with pytest.raises(SpecificationError, match="too few"):
        MixedFrequencyRegression("y ~ x").fit(few_low, high)
    with pytest.raises(NotFoundError, match="long_run"):
        MixedFrequencyECM("y ~ x", long_run={"w": 1}).fit(low, high)
    with pytest.raises(SpecificationError, match="lambda_bounds"):
        MixedFrequencyECM("y ~ x", lambda_bounds=(-1, 1)).fit(low, high)


def test_convergence_is_judged_at_the_maximum_not_by_which_start_tops_it() -> None:
    """Starts that reach the same maximum differ in far decimals; a converged one among them makes the fit converged
    (with SciPy 1.17 on Python 3.11, a non-converged start came out on top by 1e-9 and the fit was reported as not)."""
    from pymetrix_mixedfreq._system import best_run

    a, b = np.array([0.1]), np.array([0.2])
    assert best_run([(a, -107.4673167, True), (b, -107.4673166, False)])[1:] == (-107.4673166, True)
    assert best_run([(a, -110.0, True), (b, -107.0, False)])[1:] == (-107.0, False)  # a lower maximum does not count
    assert best_run([(a, float("-inf"), True)]) is None


def test_an_empty_indicator_and_same_frequency_data_are_refused_by_name() -> None:
    """An indicator with no values failed deep in the Kalman filter ("array must not contain infs or NaNs"), and
    low-frequency data at the regressors' own frequency at the starting values; both are now refused by name."""
    from pymetrix.errors import DataError
    from pymetrix_mixedfreq import example_data

    annual, quarterly = example_data()
    q = quarterly.frame.copy()
    q["retail"] = np.nan
    with pytest.raises(DataError, match="indicator retail has no values"):
        MixedFrequencyRegression("cons ~ income + remit", indicators=["retail"]).fit(annual, Dataset.from_frame(q))
    same = annual.frame.copy()
    same.index = pd.period_range(str(quarterly.frame.index[0]), periods=len(same), freq="Q", name="time")
    with pytest.raises(SpecificationError, match="lower frequency"):
        MixedFrequencyRegression("cons ~ income + remit").fit(Dataset.from_frame(same), quarterly)
