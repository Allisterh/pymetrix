"""The mixed-frequency BVAR (pymetrix.mfbvar): Gibbs sampling with a precision-based simulation smoother.

Independent checks: with monthly variables only (nothing unknown) the draws are the conjugate Minnesota posterior of
``VAR(...).fit(method=Bayes(prior=Minnesota(...)))``, so their mean is that BVAR's posterior mean to Monte Carlo error;
with a quarterly variable, every draw's months average to the quarterly figures (to 1e-10), by either aggregation; the
same seed gives the same draws; the simulation smoother's draws, for fixed parameters, have the mean and covariance of
the months' conditional normal distribution worked out densely by hand."""

import numpy as np
import pandas as pd
import pytest

from pymetrix import VAR, Bayes, Dataset, nowcast_backtest
from pymetrix.bvar import Minnesota
from pymetrix.errors import PyMetrixError
from pymetrix.mfbvar import MixedFrequencyBVAR, MixedFrequencyBVARError, SteadyStatePrior, _draw_states, _panel

DAY = "2025-02-15"


@pytest.fixture(scope="module")
def growth():
    quarterly = Dataset.example("sample_macro").with_series(gy="400*dlog(y)")
    monthly = Dataset.example("sample_monthly").with_series(gr="1200*dlog(retail)", gip="1200*dlog(ip)")
    return quarterly, monthly


@pytest.fixture(scope="module")
def fitted(growth):
    quarterly, monthly = growth
    spec = MixedFrequencyBVAR(monthly=("gr", "pmi"), quarterly=("gy",), lags=3, draws=120, burn=40, aggregation="growth", seed=3)
    return spec.fit(quarterly.as_of(DAY), monthly.as_of(DAY))


@pytest.mark.reference("MixedFrequencyBVAR", ref="the pymetrix Minnesota BVAR on monthly data (a special case)",
                       what="posterior means", tol="0.05")
def test_monthly_only_is_the_bvar(growth):
    _, monthly = growth
    prior = Minnesota(tightness=0.2, own_mean=0.0)
    mf = MixedFrequencyBVAR(monthly=("gr", "pmi"), lags=2, prior=prior, draws=4000, burn=0, seed=1).fit(None, monthly)
    bvar = VAR(["gr", "pmi"], lags=2).fit(monthly.select(span=("2000-02", "2025-03")), method=Bayes(prior=prior, draws=4000, seed=1))
    assert str(mf.provenance.sample[0]) == "2000-02" and str(bvar.provenance.sample[0]) == "2000-04"  # the same rows
    post = bvar.posterior.B
    mc = mf.draws_B.std(axis=0) / np.sqrt(len(mf.draws_B))
    assert np.all(np.abs(mf.draws_B.mean(axis=0) - post) < 5 * mc + 1e-12)
    np.testing.assert_allclose(mf.params.to_numpy(), bvar.draws_B.mean(axis=0), atol=float(8 * mc.max()))
    sigma = bvar.posterior.Psi / (bvar.posterior.df - 2 - 1)
    np.testing.assert_allclose(mf.draws_sigma.mean(axis=0), sigma, rtol=0.05)


@pytest.mark.parametrize("aggregation", ["mean", "growth"])
def test_the_months_average_to_the_quarters_in_every_draw(growth, aggregation):
    quarterly, monthly = growth
    fit = MixedFrequencyBVAR(monthly=("gr",), quarterly=("gy",), lags=2, draws=25, burn=5, aggregation=aggregation).fit(
        quarterly.as_of(DAY), monthly.as_of(DAY))
    panel = fit.panel
    k = panel.names.index("gy")
    w = {"mean": [1, 1, 1], "growth": [1, 2, 3, 2, 1]}[aggregation]
    w = np.asarray(w, float) / sum(w)
    months = {m: i for i, m in enumerate(panel.index)}
    observed = quarterly.as_of(DAY).frame["gy"].dropna()
    checked = 0
    for q, value in observed.items():
        t = months.get(q.asfreq("M", "e"))
        if t is None or t < len(w) - 1:
            continue
        agg = sum(w[lag] * fit.draws_z[:, t - lag, k] for lag in range(len(w)))
        assert np.max(np.abs(agg - value)) < 1e-10
        checked += 1
    assert checked == len(panel.targets) > 90
    assert np.all(np.isfinite(fit.draws_z)) and np.ptp(fit.draws_z[:, -1, k]) > 0  # the nowcast quarter's months vary


def test_the_same_seed_gives_the_same_draws(growth, fitted):
    quarterly, monthly = growth
    again = fitted.spec.fit(quarterly.as_of(DAY), monthly.as_of(DAY))
    assert np.array_equal(again.draws_B, fitted.draws_B) and np.array_equal(again.draws_z, fitted.draws_z)
    other = MixedFrequencyBVAR(**{**fitted.spec.__dict__, "seed": 4}).fit(quarterly.as_of(DAY), monthly.as_of(DAY))
    assert not np.array_equal(other.draws_B, fitted.draws_B)


def test_the_nowcast_and_its_density(growth, fitted):
    quarterly, monthly = growth
    draws = fitted.predictive_draws("gy")
    assert list(draws.columns.astype(str)) == ["2025Q1"] and len(draws) == 120
    now = fitted.nowcast()
    assert now.iloc[0] == pytest.approx(draws.iloc[:, 0].mean())
    density = fitted.nowcast_density()
    assert density.se.iloc[0] == pytest.approx(draws.iloc[:, 0].std(ddof=1)) and density.se.iloc[0] > 0
    assert fitted.nowcast(quarterly.as_of(DAY), monthly.as_of(DAY)).equals(now)  # the same data: the fit's own draws
    later = fitted.nowcast(quarterly.as_of("2025-03-20"), monthly.as_of("2025-03-20"))  # new data, the parameters kept
    assert list(later.index.astype(str)) == ["2025Q1"] and later.iloc[0] != now.iloc[0]
    path = fitted.monthly("gy")
    assert list(path.columns) == ["mean", "lower", "upper"] and (path["lower"] <= path["upper"]).all()
    assert "Nowcast of gy" in fitted.summary().notes[-1]


@pytest.mark.reference("MixedFrequencyBVAR", ref="closed form (the conditional normal)",
                       what="mean and covariance of the draws", tol="0.15")
def test_the_simulation_smoother_draws_the_conditional_normal(growth):
    """For fixed parameters, the months' draws have the mean and covariance of their normal distribution given the data
    and the constraints, computed densely: the joint normal of every month, conditioned on what is known."""
    quarterly, monthly = growth
    spec = MixedFrequencyBVAR(monthly=("gr",), quarterly=("gy",), lags=1)
    q, m = quarterly.select(span=("2019Q1", "2022Q4")), monthly.select(span=("2019-01", "2023-01"))
    panel = _panel(spec, q, m, None)
    T, K = panel.values.shape
    B = np.array([[0.5, 1.0], [0.3, 0.1], [0.2, 0.6]])  # const; gr[-1], gy[-1]
    Sigma = np.array([[4.0, 1.0], [1.0, 2.0]])
    m0, v0 = np.array([1.0, 2.0]), np.array([50.0, 50.0])
    # the joint normal of x = vec(Z) (time-major): x_0 ~ N(m0, v0); z_t = c + A z_(t-1) + e_t
    A = B[1:].T
    mean, cov = np.zeros(T * K), np.zeros((T * K, T * K))
    mean[:K], cov[:K, :K] = m0, np.diag(v0)
    for t in range(1, T):
        s, r = slice(t * K, (t + 1) * K), slice((t - 1) * K, t * K)
        mean[s] = B[0] + A @ mean[r]
        cov[s, : t * K] = A @ cov[r, : t * K]
        cov[: t * K, s] = cov[s, : t * K].T
        cov[s, s] = A @ cov[r, r] @ A.T + Sigma
    flat = panel.values.reshape(-1)
    known = np.flatnonzero(~np.isnan(flat))
    G = np.zeros((len(known) + len(panel.targets), T * K))  # what is known: observed entries and the constraints
    G[np.arange(len(known)), known] = 1.0
    for r, (pos, w) in enumerate(zip(panel.positions, panel.weights)):
        G[len(known) + r, pos] = w
    g = np.concatenate([flat[known], panel.targets])
    gain = cov @ G.T @ np.linalg.solve(G @ cov @ G.T, np.eye(len(g)))
    cond_mean = mean + gain @ (g - G @ mean)
    cond_cov = cov - gain @ G @ cov
    rng = np.random.default_rng(0)
    draws = np.stack([_draw_states(panel, B, Sigma, 1, m0, v0, rng).reshape(-1) for _ in range(4000)])
    unknown = np.flatnonzero(np.isnan(flat))
    sd = np.sqrt(np.diag(cond_cov)[unknown])
    assert np.all(np.abs(draws[:, unknown].mean(axis=0) - cond_mean[unknown]) < 5 * sd / np.sqrt(len(draws)) + 1e-9)
    np.testing.assert_allclose(np.cov(draws[:, unknown], rowvar=False), cond_cov[np.ix_(unknown, unknown)], atol=0.15 * sd.max() ** 2)


def test_hyperparameters_by_the_marginal_likelihood(growth):
    """optimize=True: the tightness is chosen once, after the burn-in, and the run is reproducible with it."""
    quarterly, monthly = growth
    spec = MixedFrequencyBVAR(monthly=("gr", "pmi"), quarterly=("gy",), lags=2, prior=Minnesota(own_mean=0.0, optimize=True),
                              draws=10, burn=20)
    fit = spec.fit(quarterly.as_of(DAY), monthly.as_of(DAY))
    assert set(fit.hyperparameters) == {"tightness"} and fit.hyperparameters["tightness"] != 0.2
    again = spec.fit(quarterly.as_of(DAY), monthly.as_of(DAY))
    assert again.hyperparameters == fit.hyperparameters and np.array_equal(again.draws_z, fit.draws_z)
    assert "chosen by the marginal likelihood" in fit.summary().notes[0]


def test_the_backtest_takes_it(growth):
    quarterly, monthly = growth
    spec = MixedFrequencyBVAR(monthly=("gr", "pmi"), quarterly=("gy",), lags=2, draws=30, burn=10)
    bt = nowcast_backtest(spec, quarterly, monthly, "gy", ("2024Q3", "2024Q3"), days=(-30, 0), step=30, reestimate="once")
    assert len(bt.nowcasts) == 2 and bt.nowcasts["nowcast"].notna().all()


def test_the_specification_is_checked(growth):
    quarterly, monthly = growth
    with pytest.raises(PyMetrixError, match="aggregation"):
        MixedFrequencyBVAR(monthly=("gr",), aggregation="last")
    with pytest.raises(PyMetrixError, match="Minnesota"):
        MixedFrequencyBVAR(monthly=("gr",), prior="flat")
    with pytest.raises(MixedFrequencyBVARError, match="not in the data"):
        MixedFrequencyBVAR(monthly=("nope",), quarterly=("gy",)).fit(quarterly, monthly)
    with pytest.raises(PyMetrixError, match="every variable"):
        MixedFrequencyBVAR(monthly=("gr",), quarterly=("gy",), prior=SteadyStatePrior(mean={"gr": 2.0}))
    with pytest.raises(MixedFrequencyBVARError, match="months with quarters or years"):
        MixedFrequencyBVAR(monthly=("gr",), quarterly=("gip",)).fit(monthly, monthly)
    empty = quarterly.frame.copy()
    empty["gy"] = np.nan  # the refusal names the series with no values
    with pytest.raises(MixedFrequencyBVARError, match="gy has no values"):
        MixedFrequencyBVAR(monthly=("gr",), quarterly=("gy",)).fit(Dataset.from_frame(empty), monthly)
    assert issubclass(MixedFrequencyBVARError, PyMetrixError)
