"""The mixed-frequency BVAR's extensions (P12): quarterly and monthly VARs with annual figures, the "sum" aggregation and
general triangle weights, the dummy-observation priors, and Villani's steady-state prior, whose Gibbs sampler is
checked by Geweke's (2004) "getting it right" test: drawing parameters and data from the prior and the model, and
alternating the sampler with drawing data, must give the same distribution of the parameters."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from pymetrix import Dataset
from pymetrix.bvar import Minnesota
from pymetrix.mfbvar import (MixedFrequencyBVAR, SteadyStatePrior, _steady_state_parts, _steady_state_sweep,
                             aggregation_weights)


def _quarterly_annual(years: int = 30, seed: int = 2) -> tuple[Dataset, Dataset, np.ndarray]:
    """A quarterly VAR(1) of an indicator x and a flow y around means 1 and 2; y observed as annual sums."""
    rng = np.random.default_rng(seed)
    n = 4 * years
    A = np.array([[0.5, 0.1], [0.3, 0.4]])
    mu = np.array([1.0, 2.0])
    z = np.zeros((n, 2))
    z[0] = mu
    for t in range(1, n):
        z[t] = mu + A @ (z[t - 1] - mu) + rng.normal(size=2) * [0.5, 0.3]
    hi = pd.period_range("1990Q1", periods=n, freq="Q", name="time")
    lo = pd.period_range("1990", periods=years, freq="Y", name="time")
    quarterly = Dataset.from_frame(pd.DataFrame({"x": z[:, 0]}, index=hi))
    annual = Dataset.from_frame(pd.DataFrame({"y": z[:, 1].reshape(years, 4).sum(1)}, index=lo))
    return annual, quarterly, z


def test_weights() -> None:
    assert np.allclose(aggregation_weights("growth", 3), np.array([1, 2, 3, 2, 1]) / 9)  # as before
    assert np.allclose(aggregation_weights("growth", 4), np.array([1, 2, 3, 4, 3, 2, 1]) / 16)
    assert np.allclose(aggregation_weights("sum", 4), 1) and np.allclose(aggregation_weights("mean", 12), 1 / 12)
    assert aggregation_weights("growth", 12).sum() == pytest.approx(1)


def test_quarters_with_annual_sums() -> None:
    annual, quarterly, z = _quarterly_annual()
    fit = MixedFrequencyBVAR(monthly=("x",), quarterly=("y",), lags=1, aggregation="sum", draws=60, burn=30,
                             seed=1).fit(annual, quarterly)
    panel = fit.panel
    assert panel.high == "Q" and panel.low == "Y" and len(panel.targets) == 30
    k = panel.names.index("y")
    years = fit.draws_z[:, :, k].reshape(len(fit.draws_z), -1, 4).sum(axis=2)  # every draw adds up to every year
    assert np.max(np.abs(years - annual.frame["y"].to_numpy()[None, :])) < 1e-9
    path = fit.monthly("y")  # the quarters the model infers (the method keeps its name)
    assert np.corrcoef(path["mean"], z[:, 1])[0, 1] > 0.5
    assert "120 quarters" in str(fit.summary()) and "annual figures as constraints (sum)" in str(fit.summary())


def test_months_with_annual_means_and_a_nowcast() -> None:
    rng = np.random.default_rng(4)
    n = 12 * 12
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = 0.6 * x[t - 1] + rng.normal()
    y = 0.8 * x + rng.normal(size=n) * 0.5
    hi = pd.period_range("2010-01", periods=n + 5, freq="M", name="time")
    monthly = Dataset.from_frame(pd.DataFrame({"x": np.concatenate([x, rng.normal(size=5)])}, index=hi))
    lo = pd.period_range("2010", periods=12, freq="Y", name="time")
    annual = Dataset.from_frame(pd.DataFrame({"y": y.reshape(12, 12).mean(1)}, index=lo))
    fit = MixedFrequencyBVAR(monthly=("x",), quarterly=("y",), lags=2, draws=40, burn=20).fit(annual, monthly)
    draws = fit.predictive_draws("y")
    assert list(draws.columns.astype(str)) == ["2022"] and draws.iloc[:, 0].std() > 0  # the year after the data
    k = fit.panel.names.index("y")
    means = fit.draws_z[:, : 12 * 12, k].reshape(len(fit.draws_z), 12, 12).mean(axis=2)
    assert np.max(np.abs(means - annual.frame["y"].to_numpy())) < 1e-9


def _prior_draw(parts, K, p, rng):
    A = parts.b + np.sqrt(parts.V) * rng.standard_normal(parts.b.shape)
    Sigma = stats.invwishart.rvs(df=parts.d, scale=parts.Psi, random_state=rng).reshape(K, K)
    mu = parts.mu0 + np.sqrt(parts.mu_var) * rng.standard_normal(K)
    return A, Sigma, mu


def _simulate(A, Sigma, mu, z0, n, rng):
    K = len(mu)
    L = np.linalg.cholesky(Sigma)
    z = np.empty((n, K))
    z[0] = z0
    for t in range(1, n):
        z[t] = mu + A.T @ (z[t - 1] - mu) + L @ rng.standard_normal(K)
    return z


def test_steady_state_sampler_gets_it_right() -> None:
    """Geweke (2004): the marginal-conditional simulator (parameters from the prior, data from the model) and the
    successive-conditional one (the Gibbs sweep, then data given the parameters, alternately) draw the parameters
    from the same distribution, the prior, if and only if the sweep's conditionals are right."""
    K, p, n = 2, 1, 12
    prior = SteadyStatePrior(mean={"a": 1.0, "b": -0.5}, sd={"a": 0.7, "b": 0.4}, tightness=0.3, cross_tightness=0.5)
    parts = _steady_state_parts(prior, ["a", "b"], np.array([1.0, 0.5]), p)
    z0 = np.array([0.5, 0.0])
    rng = np.random.default_rng(11)

    def g(A, Sigma, mu):
        return np.array([mu[0], mu[1], A[0, 0], A[1, 0], np.log(Sigma[0, 0]), Sigma[0, 1], mu[0] ** 2])

    m = 4000
    marginal = np.array([g(*_prior_draw(parts, K, p, rng)) for _ in range(m)])
    A, Sigma, mu = _prior_draw(parts, K, p, rng)
    z = _simulate(A, Sigma, mu, z0, n, rng)
    chain = []
    for _ in range(4 * m):
        A, Sigma, mu = _steady_state_sweep(z, p, parts, A, mu, rng)
        z = _simulate(A, Sigma, mu, z0, n, rng)
        chain.append(g(A, Sigma, mu))
    chain = np.array(chain)
    batches = chain.reshape(40, -1, chain.shape[1]).mean(axis=1)  # batch means for the chain's autocorrelation
    se = np.sqrt(marginal.var(axis=0) / m + batches.var(axis=0, ddof=1) / len(batches))
    z_scores = (chain.mean(axis=0) - marginal.mean(axis=0)) / se
    assert np.all(np.abs(z_scores) < 4), z_scores


def test_steady_state_prior_on_quarterly_and_annual_data() -> None:
    annual, quarterly, _ = _quarterly_annual(years=15)
    tight = SteadyStatePrior(mean={"x": 5.0, "y": 2.0}, sd=0.01)
    fit = MixedFrequencyBVAR(monthly=("x",), quarterly=("y",), lags=1, aggregation="sum", prior=tight, draws=80,
                             burn=40).fit(annual, quarterly)
    ss = fit.steady_state()
    assert ss.loc["x", "mean"] == pytest.approx(5.0, abs=0.05)  # a tight prior holds the steady state where it says
    assert fit.draws_mean.shape == (80, 2) and "steady-state prior" in str(fit.summary())
    loose = MixedFrequencyBVAR(monthly=("x",), quarterly=("y",), lags=1, aggregation="sum",
                               prior=SteadyStatePrior(mean=0.0, sd=100.0), draws=150, burn=50).fit(annual, quarterly)
    assert loose.steady_state().loc["x", "mean"] == pytest.approx(1.0, abs=0.3)  # a loose one: the data's mean, 1
    implied = MixedFrequencyBVAR(monthly=("x",), quarterly=("y",), lags=1, aggregation="sum", draws=150,
                                 burn=50).fit(annual, quarterly).steady_state()
    assert implied.loc["x", "mean"] == pytest.approx(1.0, abs=0.3) and 0.9 <= implied.loc["x", "stationary"] <= 1


def test_dummy_observation_priors_are_taken() -> None:
    annual, quarterly, _ = _quarterly_annual(years=15)
    plain = MixedFrequencyBVAR(monthly=("x",), quarterly=("y",), lags=2, aggregation="sum", draws=60, burn=20,
                               prior=Minnesota(own_mean=1.0)).fit(annual, quarterly)
    soc = MixedFrequencyBVAR(monthly=("x",), quarterly=("y",), lags=2, aggregation="sum", draws=60, burn=20,
                             prior=Minnesota(own_mean=1.0, sum_of_coefficients=0.05, initial_observation=0.05)
                             ).fit(annual, quarterly)
    assert set(soc.hyperparameters) == {"tightness", "sum_of_coefficients", "initial_observation"}
    own = lambda f: f.params.loc["x[-1]", "x"] + f.params.loc["x[-2]", "x"]  # noqa: E731
    assert own(soc) > own(plain)  # the sum-of-coefficients prior pulls the own lags' sum towards one
