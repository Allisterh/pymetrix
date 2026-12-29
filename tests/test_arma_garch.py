"""ARMA errors with GARCH variance, checked against other implementations.

- AR(1) errors with GARCH(1,1): the same conditional likelihood as the arch package's AR mean (log likelihood to 1e-6,
  estimates to 1e-4; arch's intercept c is our mean times 1 - phi), and the same multi-step forecasts.
- ARMA(1,1) errors with GARCH(1,1): R's fGarch 4032.91 (garchFit(~arma(1,1)+garch(1,1)), recorded below), which starts
  its recursions differently: estimates within 0.2 of a standard error, standard errors within 5%.
- Multi-step forecast variances with MA terms: the fitted process simulated forward."""

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, Equation
from pymetrix.errors import SpecificationError
from pymetrix.estimation.timeseries import ARMA, GARCH


def _series(n=2000):
    rng = np.random.default_rng(5)
    e, h, u = np.zeros(n), np.full(n, 0.5), np.zeros(n)
    z = rng.standard_normal(n)
    for t in range(1, n):
        h[t] = 0.05 + 0.08 * e[t - 1] ** 2 + 0.88 * h[t - 1]
        e[t] = np.sqrt(h[t]) * z[t]
        u[t] = 0.5 * u[t - 1] + e[t] + 0.3 * e[t - 1]
    idx = pd.period_range("1900-01", periods=n, freq="M", name="time")
    return Dataset.from_frame(pd.DataFrame({"y": 0.2 + u}, index=idx)), idx


@pytest.fixture(scope="module")
def series():
    return _series()


@pytest.mark.reference("ARMA", "GARCH", ref="arch ARX with GARCH", what="parameters and log likelihood", tol="1e-4")
def test_ar_errors_with_garch_match_arch(series):
    arch = pytest.importorskip("arch")
    data, idx = series
    y = data.frame["y"].to_numpy()
    held = Dataset.from_frame(data.frame.iloc[:-10])
    fit = Equation("y ~ 1", errors=ARMA(ar=1), variance=GARCH()).fit(held)
    theirs = arch.arch_model(y[:-10], mean="AR", lags=1, vol="GARCH", p=1, q=1).fit(disp="off", options={"ftol": 1e-12})
    ours = fit.params.as_dict()
    c, phi = theirs.params["Const"], theirs.params["y[1]"]
    assert abs(fit.stats["loglike"] - theirs.loglikelihood) < 1e-6
    assert np.allclose([ours["const"], ours["ar[1]"], ours["omega"], ours["alpha[1]"], ours["beta[1]"]],
                       [c / (1 - phi), phi, theirs.params["omega"], theirs.params["alpha[1]"], theirs.params["beta[1]"]], atol=1e-4)
    out = fit.forecast(data, span=(str(idx[-10]), str(idx[-1])), dynamic=True)
    expected = theirs.forecast(horizon=10, reindex=False)
    assert np.allclose(out.frame["forecast"].to_numpy(), expected.mean.to_numpy()[0], atol=1e-4)
    assert np.allclose(out.frame["se"].to_numpy() ** 2, expected.variance.to_numpy()[0], rtol=1e-4)


FGARCH = {  # garchFit(~arma(1,1)+garch(1,1), data=y): coefficients and standard errors (mu is the intercept)
    "mu": (0.145625100, 0.03162869), "ar1": (0.456894734, 0.02887314), "ma1": (0.395332888, 0.03006465),
    "omega": (0.034913792, 0.01178647), "alpha1": (0.061126212, 0.01139552), "beta1": (0.907220754, 0.01824493)}


def test_arma_errors_with_garch_match_fgarch(series):
    data, _ = series
    fit = Equation("y ~ 1", errors=ARMA(ar=1, ma=1), variance=GARCH()).fit(data)
    ours, se = fit.params.as_dict(), dict(zip(fit.params.names, fit.params.se))
    for name, theirs in (("ar[1]", "ar1"), ("ma[1]", "ma1"), ("omega", "omega"), ("alpha[1]", "alpha1"), ("beta[1]", "beta1")):
        value, error = FGARCH[theirs]
        assert abs(ours[name] - value) < 0.2 * error, name
        assert abs(se[name] / error - 1) < 0.05, name
    intercept = ours["const"] * (1 - ours["ar[1]"])
    assert abs(intercept - FGARCH["mu"][0]) < 0.2 * FGARCH["mu"][1]
    assert fit.extra["conditioning"] == 1 and len(fit.resid) == len(data.frame) - 1


def test_multi_step_variances_match_simulation(series):
    data, idx = series
    held = Dataset.from_frame(data.frame.iloc[:-12])
    fit = Equation("y ~ 1", errors=ARMA(ar=1, ma=1), variance=GARCH()).fit(held)
    out = fit.forecast(data, span=(str(idx[-12]), str(idx[-1])), dynamic=True)
    v = fit.params.as_dict()
    rng = np.random.default_rng(1)
    paths = 40_000
    e_last, h_last = fit.resid.iloc[-1], fit.extra["volatility"].iloc[-1] ** 2
    u_last = fit.extra["structural_resid"].iloc[-1]
    e, h, u = np.full(paths, e_last), np.full(paths, h_last), np.full(paths, u_last)
    sims = np.empty((paths, 12))
    for j in range(12):
        h = v["omega"] + v["alpha[1]"] * e ** 2 + v["beta[1]"] * h
        new = np.sqrt(h) * rng.standard_normal(paths)
        u = v["ar[1]"] * u + new + v["ma[1]"] * e
        e = new
        sims[:, j] = v["const"] + u
    assert np.allclose(out.frame["forecast"].to_numpy(), sims.mean(axis=0), atol=4 * out.frame["se"].to_numpy() / np.sqrt(paths))
    assert np.allclose(out.frame["se"].to_numpy() ** 2, sims.var(axis=0), rtol=0.05)  # GARCH's fat tails: a wider margin
    static = fit.forecast(data, span=(str(idx[-12]), str(idx[-1])))
    assert np.isclose(static.frame["se"].iloc[0], out.frame["se"].iloc[0])  # the first period: one step ahead either way
    assert np.isclose(static.frame["forecast"].iloc[0], out.frame["forecast"].iloc[0])


def test_variants_and_refusals(series):
    data, _ = series
    rng = np.random.default_rng(2)
    with_x = Dataset.from_frame(data.frame.assign(x=rng.normal(size=len(data.frame))))
    fit = Equation("y ~ x", errors=ARMA(ar=[1, 3]), variance=GARCH(asym=1, dist="t")).fit(with_x)
    assert fit.extra["converged"] and fit.extra["conditioning"] == 3
    assert {"ar[1]", "ar[3]", "gamma[1]", "nu"} <= set(fit.params.names)
    with pytest.raises(SpecificationError, match="arch backend"):
        Equation("y ~ 1", errors=ARMA(ar=1), variance=GARCH(backend="arch")).fit(data)
    with pytest.raises(SpecificationError, match="too few"):
        Equation("y ~ 1", errors=ARMA(ar=1), variance=GARCH()).fit(Dataset.from_frame(data.frame.iloc[:20]))


@pytest.mark.parametrize("dist", ["skewt", "ged"])
def test_ar_errors_with_skewt_and_ged_garch_match_arch(dist):
    """AR(1) errors with GARCH(1,1) and skewed-t or GED errors: arch's AR mean, on skewed fat-tailed data."""
    arch = pytest.importorskip("arch")
    from pymetrix.estimation.timeseries import std_ppf

    n = 2500
    rng = np.random.default_rng(11)
    z = std_ppf(rng.uniform(size=n), "skewt", [5.0, -0.3])
    e, h, u = np.zeros(n), np.full(n, 0.5), np.zeros(n)
    for t in range(1, n):
        h[t] = 0.05 + 0.08 * e[t - 1] ** 2 + 0.88 * h[t - 1]
        e[t] = np.sqrt(h[t]) * z[t]
        u[t] = 0.5 * u[t - 1] + e[t]
    y = 0.2 + u
    data = Dataset.from_frame(pd.DataFrame({"y": y}, index=pd.period_range("1800-01", periods=n, freq="M", name="time")))
    fit = Equation("y ~ 1", errors=ARMA(ar=1), variance=GARCH(dist=dist)).fit(data)
    theirs = arch.arch_model(y, mean="AR", lags=1, vol="GARCH", p=1, q=1, dist=dist).fit(
        disp="off", options={"ftol": 1e-12}, cov_type="classic")
    ours, se = fit.params.as_dict(), dict(zip(fit.params.names, fit.params.se))
    c, phi = theirs.params["Const"], theirs.params["y[1]"]
    assert abs(fit.stats["loglike"] - theirs.loglikelihood) < 1e-4
    assert abs(ours["const"] - c / (1 - phi)) < 1e-3 and abs(ours["ar[1]"] - phi) < 1e-4
    shape = ["eta", "lambda"] if dist == "skewt" else ["nu"]
    for name in ["omega", "alpha[1]", "beta[1]", *shape]:
        assert abs(ours[name] - theirs.params[name]) < 2e-3 * max(1.0, abs(theirs.params[name])), name
        assert abs(se[name] / theirs.std_err[name] - 1) < 0.01, name
    if dist == "skewt":
        assert ours["lambda"] < -0.15  # the simulated left skew


def test_dialog_skewt_arma_garch_round_trip(series):
    """The dialog's skewed-t ARMA-GARCH: its script replays to the same estimates."""
    from pymetrix.commands import FitEquation, Session

    data, _ = series
    session = Session()
    session.objects["data"] = Dataset.from_frame(data.frame.iloc[:800])
    session.run(FitEquation("y ~ 1", method="ML", ar="1", variance="GARCH", dist="skewt", name="sk"))
    script = session.script()
    assert "dist='skewt'" in script and "errors=ARMA(ar=1" in script
    ns = {"data": session["data"]}
    exec(script, ns)
    assert np.allclose(ns["sk"].params.values, session["sk"].params.values)
    assert list(session["sk"].params.names[-2:]) == ["eta", "lambda"]


def _regression_data(shift_first=0.0, shift_before=0.0):
    """y on x over 2001-01 to 2016-08, with x in the first estimation period (conditioned on by an AR(1)) or in a
    period before the span shifted."""
    rng = np.random.default_rng(11)
    n = 200
    idx = pd.period_range("2000-01", periods=n, freq="M", name="time")
    x = rng.standard_normal(n)
    frame = pd.DataFrame({"y": 0.5 * x + rng.standard_normal(n), "x": x}, index=idx)
    frame.loc[pd.Period("2001-01", "M"), "x"] += shift_first
    frame.loc[pd.Period("2000-06", "M"), "x"] += shift_before
    return Dataset.from_frame(frame)


def _arma_garch_fit(data):
    return Equation("y ~ x", errors=ARMA(ar=1), variance=GARCH()).fit(data, span=("2001-01", None))


def test_arma_garch_fingerprint_covers_the_conditioned_on_periods():
    """The first p periods are conditioned on, not in the sample, but their data move the estimates: the fit's data
    fingerprint covers them, as it covers a lag's presample elsewhere. The sample and presample are unchanged."""
    base = _arma_garch_fit(_regression_data())
    moved = _arma_garch_fit(_regression_data(shift_first=1.0))
    assert not np.allclose(base.params.values, moved.params.values)
    assert base.provenance.sample[0] == "2001-02" and base.provenance.presample == ("2001-01",)
    assert base.provenance.nobs == moved.provenance.nobs == 187
    assert base.provenance.data_fingerprint != moved.provenance.data_fingerprint
    # unchanged data, or a change before the span (not read), keep the fingerprint
    assert _arma_garch_fit(_regression_data()).provenance.data_fingerprint == base.provenance.data_fingerprint
    assert _arma_garch_fit(_regression_data(shift_before=1.0)).provenance.data_fingerprint == base.provenance.data_fingerprint


def test_arma_garch_fit_goes_out_of_date_when_a_conditioned_on_period_changes(tmp_path):
    """A dialog fit with ARMA errors and a GARCH variance is out of date when x changes in its conditioned-on first
    period; data read again unchanged leave it up to date, also in a project saved and opened again. A project saved
    before the fingerprint covered those periods (its fit's fingerprint the rows used alone) opens up to date, its fit
    made again with the new fingerprint."""
    from dataclasses import replace

    from pymetrix._capture import data_fingerprint
    from pymetrix.commands import FitEquation, Session, load_project, save_project

    session = Session()
    session.objects["data"] = _regression_data()
    session.run(FitEquation("y ~ x", method="ML", ar="1", variance="GARCH", start="2001-01", name="fit"))
    session.run_code("data = data.with_series(y=data['y'])")  # the same values again
    assert session.stale() == {}
    reopened = load_project(save_project(session, tmp_path / "arma_garch.pymx"))
    assert reopened.stale() == {}
    fit = session["fit"]
    older = data_fingerprint(session["data"], ["x", "y"], fit.resid.index)  # as recorded before
    assert older != fit.provenance.data_fingerprint
    object.__setattr__(fit, "provenance", replace(fit.provenance, data_fingerprint=older))
    reopened = load_project(save_project(session, tmp_path / "older.pymx"))
    assert reopened.stale() == {}
    assert reopened["fit"].provenance.data_fingerprint != older
    session.run_code("data = data.with_series(x=data['x'].where(data['x'].index != data['x'].index[12], 9.0))")
    assert session.stale() == {"fit": "x in data has changed since fit was computed"}


def test_sample_start_matches_fgarch_closely(series):
    """With start="sample" (the mean squared error before the sample, as fGarch), the ARMA(1,1)-GARCH(1,1) estimates
    come within 0.01 of a standard error of fGarch's, against 0.2 with the default backcast."""
    data, _ = series
    fit = Equation("y ~ 1", errors=ARMA(ar=1, ma=1), variance=GARCH(start="sample")).fit(data)
    ours, se = fit.params.as_dict(), dict(zip(fit.params.names, fit.params.se))
    for name, theirs in (("ar[1]", "ar1"), ("ma[1]", "ma1"), ("omega", "omega"), ("alpha[1]", "alpha1"), ("beta[1]", "beta1")):
        value, error = FGARCH[theirs]
        assert abs(ours[name] - value) < 0.01 * error, name
        assert abs(se[name] / error - 1) < 0.05, name
    assert fit.extra["backcast"] == pytest.approx(float(np.mean(fit.resid.to_numpy() ** 2)))


@pytest.mark.reference("GARCH", ref="closed form: the GARCH(1,1) likelihood started at the mean squared error, "
                       "maximised by scipy", what="start='sample': estimates and log likelihood", tol="1e-5")
def test_sample_start_maximises_the_likelihood_started_at_the_mean_squared_error():
    from scipy.optimize import minimize

    rng = np.random.default_rng(11)
    n = 600
    r, h = np.zeros(n), np.ones(n)
    for t in range(1, n):
        h[t] = 0.1 + 0.12 * r[t - 1] ** 2 + 0.8 * h[t - 1]
        r[t] = 0.05 + np.sqrt(h[t]) * rng.standard_normal()
    data = Dataset.from_frame(pd.DataFrame({"r": r}, index=pd.period_range("2000-01-01", periods=n, freq="D", name="time")))

    def negative_loglike(x):
        mu, omega, alpha, beta = x
        e = r - mu
        start = np.mean(e ** 2)
        s2 = np.empty(n)
        last_e2, last_s2 = start, start
        for t in range(n):
            s2[t] = omega + alpha * last_e2 + beta * last_s2
            last_e2, last_s2 = e[t] ** 2, s2[t]
        if np.any(s2 <= 0):
            return 1e10
        return 0.5 * np.sum(np.log(2 * np.pi) + np.log(s2) + e ** 2 / s2)

    best = minimize(negative_loglike, [0.0, 0.1, 0.1, 0.8], method="Nelder-Mead",
                    options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 20000, "maxfev": 20000})
    best = minimize(negative_loglike, best.x, method="BFGS", options={"gtol": 1e-9})
    fit = Equation("r ~ 1", variance=GARCH(1, 1, start="sample")).fit(data)
    ours = fit.params.as_dict()
    assert np.allclose([ours["const"], ours["omega"], ours["alpha[1]"], ours["beta[1]"]], best.x, atol=1e-5)
    assert fit.stats["loglike"] == pytest.approx(-best.fun, abs=1e-7)
    backcast = Equation("r ~ 1", variance=GARCH(1, 1)).fit(data)
    assert backcast.stats["loglike"] != pytest.approx(fit.stats["loglike"], abs=1e-6)  # the option does something


def test_sample_start_refusals(series):
    data, _ = series
    with pytest.raises(SpecificationError, match="native only"):
        Equation("y ~ 1", variance=GARCH(start="sample", backend="arch")).fit(data)
    with pytest.raises(SpecificationError, match="start must be"):
        Equation("y ~ 1", variance=GARCH(start="zero")).fit(data)


def _arma_kalman(u, known, phi, theta):
    """The ARMA errors' Kalman predictions period by period to the end: the reference ``arma_predict`` must match."""
    from scipy.linalg import solve_discrete_lyapunov

    from pymetrix.estimation.timeseries import _arma_state

    T, R = _arma_state(phi, theta)
    Q = np.outer(R, R)
    P, a = solve_discrete_lyapunov(T, Q), np.zeros(len(R))
    pred, F = np.empty(len(u)), np.empty(len(u))
    for t in range(len(u)):
        pred[t], F[t] = a[0], P[0, 0]
        if known[t]:
            K = (T @ P[:, 0]) / F[t]
            a, P = T @ a + K * (u[t] - a[0]), T @ P @ T.T + Q - np.outer(K, K) * F[t]
        else:
            a, P = T @ a, T @ P @ T.T + Q
    return pred, F


def test_arma_predictions_hand_over_to_the_linear_filter_at_the_steady_state():
    """Once the state's variance is RR' to rounding, the predictions are the ARMA inversion run by ``lfilter``: the same
    as the Kalman filter's to rounding, with or without gaps, AR or MA terms, and MA roots near the boundary (where the
    state never settles and the Kalman filter runs to the end)."""
    from pymetrix.estimation.timeseries import arma_predict

    rng = np.random.default_rng(5)
    for trial in range(120):
        p, q = rng.integers(0, 3), rng.integers(0, 3)
        if p + q == 0:
            continue
        phi, theta = rng.uniform(-0.45, 0.45, p), rng.uniform(-0.97, 0.97, q)
        u = rng.normal(size=150) * 2
        known = np.ones(150, bool)
        if trial % 3 == 0:
            known[rng.integers(0, 50, 3)] = False
        if trial % 7 == 0:
            known[-5:] = False  # a forecast span: no hand-over before it
        pred, F = arma_predict(u, known, phi, theta)
        ref_pred, ref_F = _arma_kalman(u, known, phi, theta)
        assert np.max(np.abs(pred - ref_pred)) < 1e-11 and np.max(np.abs(F - ref_F)) < 1e-13
