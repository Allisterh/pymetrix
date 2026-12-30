"""The time-varying state-space engine (P10): exact diffuse filter and smoother, cross-period covariances, output masks,
the simulation smoother, and the Chow-Lin and Fernandez templates that must equal the GLS engine's numbers."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, TemporalDisaggregation
from pymetrix import statespace_tv as tv
from pymetrix.aggregation import conversion_matrix
from pymetrix.disaggregation import _ar1_cov, _gls, _rw_cov
from pymetrix.errors import SpecificationError

HI = pd.period_range("2000Q1", periods=48, freq="Q")
LO = pd.period_range("2000", periods=11, freq="Y")  # the last four quarters are extrapolated


def _problem(conversion: str, seed: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    C = conversion_matrix(LO, HI, conversion)
    X = np.column_stack([np.ones(48), np.cumsum(rng.normal(size=48)) + 10])
    Y = rng.normal(size=11) * 3 + C @ (X @ [1.0, 2.0])
    return X, C, Y


def _gls_covariance(S: np.ndarray, C: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Cov(y | Y) with unit variance and the coefficients' estimation error (Chow and Lin 1971), densely."""
    Vi = np.linalg.inv(C @ S @ C.T)
    Xl = C @ X
    K = S @ C.T @ Vi
    M = X - K @ Xl
    return S - K @ C @ S + M @ np.linalg.inv(Xl.T @ Vi @ Xl) @ M.T


@pytest.mark.parametrize("conversion", ["sum", "average", "first", "last"])
@pytest.mark.parametrize("method", ["chow-lin", "fernandez"])
def test_templates_equal_gls(method: str, conversion: str) -> None:
    X, C, Y = _problem(conversion)
    rho = 0.7 if method == "chow-lin" else 1.0
    S = _ar1_cov(48, rho) if method == "chow-lin" else _rw_cov(48)
    g = _gls(Y, X, C, S @ C.T, rho)
    system = tv.disaggregation_system(X, C, method, rho)
    sm = system.smooth(tv.disaggregation_data(C, Y), tv.disaggregation_outputs(X), cross=True)
    scale = np.abs(g.y).max()
    assert np.abs(sm.mean[:, 0] - g.y).max() < 1e-12 * scale
    assert np.allclose(sm.delta, g.beta, rtol=1e-11, atol=1e-11)
    assert sm.wrss == pytest.approx(g.wrss, rel=1e-11)
    n = sm.nobs
    loglike = -n / 2 * (np.log(2 * np.pi * sm.wrss / n) + 1) - sm.logdet / 2
    assert loglike == pytest.approx(g.loglike, abs=1e-10)
    cov = _gls_covariance(S, C, X)
    assert np.abs(sm.cov - cov).max() < 1e-11 * np.abs(cov).max()
    assert np.allclose(sm.var[:, 0, 0], np.diag(cov), rtol=1e-11, atol=1e-12)
    assert np.abs(C @ sm.mean[:, 0] - Y).max() < 1e-10


def _two_datasets(n_years: int = 24, seed: int = 3) -> tuple[Dataset, Dataset]:
    rng = np.random.default_rng(seed)
    hi = pd.period_range("1990Q1", periods=4 * n_years + 4, freq="Q", name="time")
    lo = pd.period_range("1990", periods=n_years, freq="Y", name="time")
    x = np.cumsum(rng.normal(size=len(hi))) + 50
    y = (x + np.cumsum(rng.normal(size=len(hi))) * 0.5)[: 4 * n_years].reshape(n_years, 4).sum(1)
    return Dataset.from_frame(pd.DataFrame({"y": y}, index=lo)), Dataset.from_frame(pd.DataFrame({"x": x}, index=hi))


@pytest.mark.parametrize("method", ["chow-lin", "fernandez"])
@pytest.mark.parametrize("formula", ["y ~ x", "y ~ 1"])
def test_engine_option_matches_gls(method: str, formula: str) -> None:
    low, high = _two_datasets()
    a = TemporalDisaggregation(formula, method=method).fit(low, high)
    b = TemporalDisaggregation(formula, method=method, engine="state-space").fit(low, high)
    assert b.rho == pytest.approx(a.rho, abs=1e-7)
    assert np.abs(a.series - b.series).max() < 1e-7 * np.abs(a.series).max()
    assert np.allclose(a.params, b.params, rtol=1e-7)
    assert np.allclose(a.cov, b.cov, rtol=1e-6)
    assert b.info["loglike"] == pytest.approx(a.info["loglike"], abs=1e-8)
    assert b.check < 1e-9
    assert "Engine: state space" in str(b.summary())
    assert b.provenance.spec["engine"] == "state-space"
    assert "engine" not in a.provenance.spec


def test_engine_with_fixed_rho_and_aggregation_matrix() -> None:
    low, high = _two_datasets()
    hi = high.frame.index
    C = conversion_matrix(pd.PeriodIndex(low.frame.index), pd.PeriodIndex(hi), "average")
    frame = pd.DataFrame(C, index=[str(p) for p in low.frame.index], columns=[str(p) for p in hi])
    lowa = Dataset.from_frame(pd.DataFrame({"y": low.frame["y"].to_numpy() / 4}, index=low.frame.index))
    a = TemporalDisaggregation("y ~ x", rho=0.6).fit(lowa, high, aggregation=frame)
    b = TemporalDisaggregation("y ~ x", rho=0.6, engine="state-space").fit(lowa, high, aggregation=frame)
    assert np.abs(a.series - b.series).max() < 1e-9 * np.abs(a.series).max()
    assert np.allclose(a.params, b.params, rtol=1e-9)


@pytest.mark.parametrize("parameters", [False, True])
def test_simulation_smoother_draws_match_gls_draws(parameters: bool) -> None:
    low, high = _two_datasets()
    a = TemporalDisaggregation("y ~ x").fit(low, high)
    b = TemporalDisaggregation("y ~ x", engine="state-space").fit(low, high)
    da = a.draws(6000, parameters=parameters, seed=1)
    db = b.draws(6000, parameters=parameters, seed=2)
    assert db.check() < 1e-8  # every path meets the annual values
    sd = da.values.std(0)
    assert np.abs(da.values.mean(0) - db.values.mean(0)).max() < 5 * sd.max() / np.sqrt(6000) * np.sqrt(2)
    ratio = db.values.std(0) / sd
    assert 0.94 < ratio.min() and ratio.max() < 1.06
    assert db.parameters == da.parameters


def _diffuse_problem() -> tuple[tv.TimeVaryingSystem, np.ndarray, dict[str, np.ndarray]]:
    rng = np.random.default_rng(5)
    n, p = 40, 2
    Z = rng.normal(size=(n, p, 3))
    T = np.array([[0.8, 0.1, 0.0], [0.0, 0.5, 0.2], [0.0, 0.0, 1.0]])
    RQR, H = np.diag([1.0, 0.5, 0.1]), np.diag([0.3, 0.6])
    y = rng.normal(size=(n, p))
    y[3] = np.nan
    y[10, 1] = np.nan
    y[20, 0] = np.nan
    P0 = np.zeros((3, 3))
    P0[:2, :2] = np.diag([1 / (1 - 0.64), 1 / (1 - 0.25)])
    system = tv.TimeVaryingSystem.build(n, Z=Z, T=T, RQR=RQR, H=H, P0=P0, A=np.array([[0.0], [0.0], [1.0]]))
    return system, y, {"Z": Z, "T": T, "RQR": RQR, "H": H, "P0": P0}


@pytest.mark.reference("TemporalDisaggregation", ref="statsmodels MLEModel, exact diffuse initialisation",
                       what="engine='state-space' filter and smoother: smoothed states, variances, lag-one covariances, "
                            "diffuse log likelihood (time-varying Z, missing values)", tol="1e-10")
def test_matches_statsmodels_exact_diffuse() -> None:
    from statsmodels.tsa.statespace.initialization import Initialization
    from statsmodels.tsa.statespace.mlemodel import MLEModel

    system, y, a = _diffuse_problem()
    n = len(y)
    mod = MLEModel(y, k_states=3)
    mod["design"] = np.moveaxis(a["Z"], 0, -1)
    mod["transition"] = a["T"]
    mod["selection"] = np.eye(3)
    mod["state_cov"] = a["RQR"]
    mod["obs_cov"] = a["H"]
    init = Initialization(3)
    init.set((0, 2), "known", constant=np.zeros(2), stationary_cov=a["P0"][:2, :2])
    init.set((2, 3), "diffuse")
    mod.ssm.initialization = init
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = mod.smooth([])
    ours = system.smooth(y, cross=True, kind="diffuse")
    assert np.abs(ours.mean - res.smoothed_state.T).max() < 1e-10
    assert np.abs(ours.var - np.moveaxis(res.smoothed_state_cov, -1, 0)).max() < 1e-10
    assert ours.loglike == pytest.approx(res.llf, abs=1e-9)
    c = ours.cov.reshape(n, 3, n, 3)
    auto = np.moveaxis(res.smoothed_state_autocov, -1, 0)  # Cov(a[t+1], a[t] | y)
    for t in range(1, n - 1):  # (statsmodels' first lag sits in its diffuse period)
        assert np.abs(auto[t] - c[t + 1, :, t, :]).max() < 1e-10


def test_profile_terms_one_observation_at_a_time() -> None:
    """profile_terms takes the observations one at a time when H is diagonal (the mixed-frequency plugin's fast path):
    the same quadratic form, log determinant and count as the multivariate filter, missing values and diffuse
    states included; with a full H it uses the multivariate filter."""
    system, y, a = _diffuse_problem()
    assert system._diagonal_H
    f = system._filter(system._y(y))
    delta, _ = system._delta(f)
    wrss, logdet, nobs = system.profile_terms(y)
    assert wrss == pytest.approx(f.quad - float(f.s @ delta), rel=1e-11)
    assert logdet == pytest.approx(f.logdet, rel=1e-11) and nobs == f.nobs == 76
    full = tv.TimeVaryingSystem.build(40, Z=a["Z"], T=a["T"], RQR=a["RQR"], H=a["H"] + 0.1, P0=a["P0"],
                                      A=np.array([[0.0], [0.0], [1.0]]))
    assert not full._diagonal_H
    g = full._filter(full._y(y))
    assert full.profile_terms(y)[1] == pytest.approx(g.logdet, rel=1e-12)


def test_cross_covariances_equal_dense_conditioning() -> None:
    system, y, a = _diffuse_problem()
    n, m, p = len(y), 3, 2
    P0 = np.diag([2.78, 1.33, 5.0])
    known = tv.TimeVaryingSystem.build(n, Z=a["Z"], T=a["T"], RQR=a["RQR"], H=a["H"], P0=P0)
    ours = known.smooth(y, cross=True)
    B = np.zeros((n, m, m * (n + 1)))  # each state as a linear map of the start and the disturbances
    cur = np.zeros((m, m * (n + 1)))
    cur[:, :m] = np.linalg.cholesky(P0)
    for t in range(n):
        B[t] = cur
        cur = a["T"] @ cur
        cur[:, m * (t + 1) : m * (t + 2)] += np.linalg.cholesky(a["RQR"])
    S = np.einsum("tik,ujk->tiuj", B, B).reshape(n * m, n * m)
    Zbig = np.zeros((n * p, n * m))
    for t in range(n):
        Zbig[t * p : (t + 1) * p, t * m : (t + 1) * m] = a["Z"][t]
    yv = y.reshape(-1)
    ok = ~np.isnan(yv)
    Zo = Zbig[ok]
    V = Zo @ S @ Zo.T + np.kron(np.eye(n), a["H"])[np.ix_(ok, ok)]
    K = S @ Zo.T @ np.linalg.inv(V)
    assert np.abs(ours.mean.reshape(-1) - K @ yv[ok]).max() < 1e-12
    assert np.abs(ours.cov - (S - K @ Zo @ S)).max() < 1e-11


def test_output_masks() -> None:
    system, y, _ = _diffuse_problem()
    full = system.smooth(y, cross=True)
    W = np.array([[1.0, 0.0, 1.0]])  # one combination, every period
    one = system.smooth(y, W, cross=True)
    assert one.mean.shape == (40, 1) and one.var.shape == (40, 1, 1) and one.cov.shape == (40, 40)
    assert np.allclose(one.mean[:, 0], full.mean[:, 0] + full.mean[:, 2])
    G = np.kron(np.eye(40), W)
    assert np.allclose(one.cov, G @ full.cov @ G.T, atol=1e-12)
    assert one.loglike == pytest.approx(full.loglike)


def test_simulation_smoother_moments() -> None:
    system, y, _ = _diffuse_problem()
    sm = system.smooth(y)
    d = system.simulation_smoother(y, 8000, np.random.default_rng(0))
    sd = np.sqrt(np.einsum("tii->ti", sm.var))
    assert np.abs(d.mean(0) - sm.mean).max() < 5 * sd.max() / np.sqrt(8000)
    ratio = d.std(0) / sd
    assert 0.95 < ratio.min() and ratio.max() < 1.05
    held = system.simulation_smoother(y, 8000, np.random.default_rng(1), draw_delta=False)
    assert held.std(0).mean() < d.std(0).mean()  # the diffuse part held at its estimate: less spread


def test_constant_and_per_period_arrays_agree() -> None:
    system, y, a = _diffuse_problem()
    T = np.broadcast_to(a["T"], (40, 3, 3))
    same = tv.TimeVaryingSystem.build(40, Z=a["Z"], T=T, RQR=a["RQR"], H=a["H"], P0=a["P0"], A=np.array([[0.0], [0.0], [1.0]]))
    assert same.loglike(y) == pytest.approx(system.loglike(y))


def test_refusals() -> None:
    with pytest.raises(SpecificationError, match="engine is one of"):
        TemporalDisaggregation("y ~ x", engine="kalman")
    with pytest.raises(SpecificationError, match="chow-lin and fernandez"):
        TemporalDisaggregation("y ~ x", method="litterman", engine="state-space")
    with pytest.raises(SpecificationError, match="penalised"):
        TemporalDisaggregation("y ~ x", penalty="ridge", engine="state-space")
    with pytest.raises(SpecificationError, match="exact constraints"):
        TemporalDisaggregation("y ~ x", soft=0.1, engine="state-space")
    X, C, _ = _problem("sum")
    overlapping = np.vstack([C, C[:1]])
    with pytest.raises(SpecificationError, match="separate spans"):
        tv.disaggregation_system(X, overlapping, "chow-lin", 0.5)
    with pytest.raises(SpecificationError, match="templates"):
        tv.disaggregation_system(X, C, "litterman", 0.5)
    with pytest.raises(SpecificationError, match="between -1 and 1"):
        tv.disaggregation_system(X, C, "chow-lin", 1.0)
    system = tv.disaggregation_system(X, C, "fernandez")
    with pytest.raises(SpecificationError, match="data are"):
        system.smooth(np.zeros(5))
    y = np.full(48, np.nan)
    with pytest.raises(SpecificationError, match="diffuse part"):
        system.smooth(y)
    with pytest.raises(SpecificationError, match="kind is"):
        system.loglike(tv.disaggregation_data(C, np.ones(11)), kind="exact")


def test_dialog_writes_the_engine() -> None:
    from pymetrix.commands.disaggregation import Disaggregate

    assert "engine='state-space'" in Disaggregate("y ~ c", "a", engine="state-space").to_code()
    assert "engine" not in Disaggregate("y ~ c", "a", method="denton", engine="state-space").to_code()  # hidden for Denton
    assert "engine" not in Disaggregate("y ~ c", "a").to_code()


def _univariate_by_outer(system: tv.TimeVaryingSystem, y: np.ndarray) -> tuple[float, float, int, np.ndarray, np.ndarray]:
    """The univariate augmented filter as it was written with ``np.outer``: the reference the filter must match exactly."""
    p, m, q = system.shape
    mean, P = np.column_stack([system.a0, system.A]), system.P0.copy()
    S, s, quad, logdet, nobs, lead = np.zeros((q, q)), np.zeros(q), 0.0, 0.0, 0, np.zeros(1 + q)
    for t in range(system.n):
        for i in np.flatnonzero(~np.isnan(y[t])):
            z = system.Z[t][i]
            Pz = P @ z
            f = float(z @ Pz) + system.H[t][i, i]
            lead[0] = y[t, i] - system.d[t][i]
            v = lead - z @ mean
            k = Pz / f
            mean, P = mean + np.outer(k, v), P - np.outer(k, Pz)
            logdet, quad = logdet + np.log(f), quad + v[0] * v[0] / f
            if q:
                S, s = S + np.outer(v[1:], v[1:]) / f, s - v[1:] * v[0] / f
            nobs += 1
        mean = system.T[t] @ mean
        mean[:, 0] += system.c[t]
        P = system.T[t] @ P @ system.T[t].T + system.RQR[t]
    return quad, logdet, nobs, S, s


@pytest.mark.parametrize("q", [0, 2])
def test_univariate_filter_is_exactly_the_outer_product_recursions(q: int) -> None:
    """The filter's rank-one updates, written without ``np.outer``, give the same bits as with it."""
    rng = np.random.default_rng(7)
    n, p, m = 30, 3, 4
    T = np.eye(m) * 0.8 + rng.normal(size=(n, m, m)) * 0.05
    R = rng.normal(size=(m, m)) * 0.3
    system = tv.TimeVaryingSystem.build(n, Z=rng.normal(size=(n, p, m)), T=T, RQR=R @ R.T, d=rng.normal(size=p),
                                        H=np.diag(rng.uniform(0.1, 0.5, p)), c=rng.normal(size=m) * 0.1, P0=np.eye(m) * 2,
                                        A=rng.normal(size=(m, q)) if q else None)
    y = rng.normal(size=(n, p))
    y[rng.uniform(size=(n, p)) < 0.3] = np.nan  # periods with some, all or none of the series observed
    got, want = system._univariate(y), _univariate_by_outer(system, y)
    assert got[:3] == want[:3]
    assert np.array_equal(got[3], want[3]) and np.array_equal(got[4], want[4])
