"""At-risk benchmarks (phase 6 of docs/design/growth-at-risk.md): the predictive distribution of draws, the BVAR-SV's
simulated paths and backtest, the GARCH location-scale benchmark, the quantile score, and Bayesian quantile
regression against bayesQR and the exact posterior."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pymetrix import BayesQuantile, at_risk
from pymetrix.errors import SpecificationError
from pymetrix.stats.density import crps_sample, log_score_sample, pit_sample
from pymetrix.stats.predictive import Empirical, Predictive

sys.path.insert(0, str(Path(__file__).parent))
from _gallery import _gar_data  # noqa: E402


@pytest.fixture(scope="module")
def data():
    return _gar_data()


@pytest.fixture(scope="module")
def gar(data):
    return at_risk(data, "g", ["nfci"], horizons=(1, 4))


# -- the predictive distribution of draws ---------------------------------------------------------------------------

def test_empirical_matches_its_definitions_and_the_normal():
    x = np.random.default_rng(0).standard_normal(200_000)
    d, n = Empirical(x), Predictive("normal", (0.0, 1.0))
    assert d.kind == "draws" and d.n == 200_000
    for name in ("shortfall", "longrise"):
        assert getattr(d, name)(0.05) == pytest.approx(getattr(n, name)(0.05), abs=0.02)
    assert d.quantile(0.05) == pytest.approx(n.quantile(0.05), abs=0.02)
    m = d.moments()
    assert m["sd"] == pytest.approx(1, abs=0.01) and m["kurtosis"] == pytest.approx(3, abs=0.05)
    small = Empirical(x[:500])  # the scores are the sample formulas
    assert small.crps(0.3) == crps_sample(0.3, x[:500])
    assert small.pit(0.3) == pit_sample(0.3, x[:500])
    assert small.log_score(0.3) == pytest.approx(log_score_sample(0.3, x[:500]), abs=1e-12)
    ten = Empirical(np.arange(1.0, 11.0))  # Acerbi and Tasche: 2.5 draws below the 25% level, the third counted half
    assert ten.shortfall(0.25) == pytest.approx((1 + 2 + 0.5 * 3) / 2.5)
    assert ten.longrise(0.1) == 10.0
    assert ten.cdf(3.0) == pytest.approx(0.25)  # 2 below, the tie counted half
    assert len(ten.sample(7, seed=1)) == 7 and set(ten.sample(50, seed=1)) <= set(range(1, 11))
    with pytest.raises(SpecificationError, match="two finite draws"):
        Empirical([1.0, np.nan])


# -- the BVAR-SV -----------------------------------------------------------------------------------------------------

def test_target_paths():
    from pymetrix.bvar_sv import target_paths

    paths = np.array([[1.0, 2.0, 3.0], [0.0, -1.0, 5.0]])
    assert target_paths(paths, 0.5, 2, "average").tolist() == [1.5, -0.5]
    assert target_paths(paths, 0.5, 3, "point").tolist() == [3.0, 5.0]
    assert target_paths(paths, 0.5, 3, "change").tolist() == [2.5, 4.5]


@pytest.mark.reference("BVARSV", ref="by construction: each posterior draw's B'x_T", what="the simulated one-step mean",
                       tol="5 standard errors")
def test_bvar_sv_simulates_from_its_posterior(data):
    from pymetrix.bvar_sv import BVARSV

    fit = BVARSV(["g", "nfci"], lags=2).fit(data, draws=300, burn=200)
    paths = fit.predictive_draws(4, per_draw=40, seed=1)
    assert paths.shape == (300 * 40, 4, 2)
    # one step ahead the mean is each draw's B'x_T, averaged: the simulation's mean agrees within its error
    x = np.r_[1.0, fit.Y[-1], fit.Y[-2]]
    mean = np.einsum("nik,k->ni", fit.B, x).mean(axis=0)
    se = paths[:, 0].std(axis=0) / np.sqrt(len(paths))
    assert np.all(np.abs(paths[:, 0].mean(axis=0) - mean) < 5 * se)
    assert np.array_equal(paths, fit.predictive_draws(4, per_draw=40, seed=1))  # seeded
    p = fit.predictive("g", 4, future="average", per_draw=5)
    assert isinstance(p, Empirical) and p.n == 1500
    with pytest.raises(SpecificationError, match="not one of the VAR's variables"):
        fit.predictive("gdp", 1)


def test_bvar_sv_backtest_and_benchmark(data, gar):
    from pymetrix.bvar_sv import BVARSV

    bt = BVARSV(["g", "nfci"], lags=1).backtest(data, "g", ("2012Q3", "2012Q4"), horizons=(1, 4), draws=100, burn=50)
    e = bt.errors
    assert len(e) == 4 and set(e["density"]) == {"draws"}
    row = e.iloc[0]
    assert row["forecast"] == pytest.approx(row["predictive"].quantile(0.5))
    assert row["q0.05"] == pytest.approx(row["predictive"].quantile(0.05))
    assert row["crps"] == pytest.approx(row["predictive"].crps(row["actual"]))
    assert bt.provenance.spec["estimation samples"]["2012Q4"][1] == "2012Q4"  # re-estimated on the data to the origin
    same = gar.benchmark(data, ("2012Q3", "2012Q4"), kind="bvar-sv", draws=100, burn=50, lags=1)
    assert np.allclose(same.errors["q0.05"], e["q0.05"])  # the benchmark is this backtest, with the model's target
    with pytest.raises(SpecificationError, match="takes burn"):
        gar.benchmark(data, ("2012Q3", "2012Q4"), kind="bvar-sv", dist="t")


# -- the GARCH benchmark ---------------------------------------------------------------------------------------------

@pytest.mark.reference("at_risk", ref="by construction: the GARCH(1, 1) and GJR variance recursions",
                       what="the benchmark's simulated errors one and two steps on", tol="1e-12")
def test_garch_error_simulation_is_the_variance_recursion():
    from pymetrix.estimation.timeseries import GARCH
    from pymetrix.risk_benchmarks import _simulate_errors

    values = {"omega": 0.1, "alpha[1]": 0.2, "beta[1]": 0.7, "gamma[1]": 0.3}
    e, s2 = np.array([0.5, -1.0]), np.array([0.8, 0.9])
    z = np.array([[0.5], [-2.0]])
    one = _simulate_errors(values, GARCH(1, 1), e, s2, z)
    assert one == pytest.approx(np.sqrt(0.1 + 0.2 * 1.0 + 0.7 * 0.9) * z[:, 0])
    gjr = _simulate_errors(values, GARCH(1, 1, asym=1), e, s2, z)  # the last error was negative: the GJR term adds
    assert gjr == pytest.approx(np.sqrt(0.1 + 0.5 * 1.0 + 0.7 * 0.9) * z[:, 0])
    z2 = np.array([[1.0, 2.0]])
    v1 = 0.1 + 0.2 * 1.0 + 0.7 * 0.9
    e1 = np.sqrt(v1) * 1.0
    assert _simulate_errors(values, GARCH(1, 1), e, s2, z2)[0] == pytest.approx(np.sqrt(0.1 + 0.2 * e1**2 + 0.7 * v1) * 2.0)


def test_garch_benchmark_against_the_model(data, gar):
    bench = gar.benchmark(data, ("2009Q1", "2012Q4"))
    e = bench.errors
    assert len(e) == 32 and set(e["density"]) == {"draws"} and set(e["horizon"]) == {1, 4}
    assert bench.provenance.spec["errors"] == "skewt" and bench.provenance.spec["future"] == gar.future
    model = gar.backtest(data, ("2009Q1", "2012Q4"))
    for loss in ("quantile", "crps"):
        r = model.compare(bench, "g", 1, loss=loss, tau=0.05)
        assert 0 <= r.p_value <= 1
    again = gar.benchmark(data, ("2009Q1", "2012Q4"))
    assert np.allclose(again.errors["q0.05"], e["q0.05"])  # seeded
    with pytest.raises(SpecificationError, match="a benchmark is one of garch, bvar-sv"):
        gar.benchmark(data, ("2009Q1", "2012Q4"), kind="var")
    with pytest.raises(SpecificationError, match="dist is one of"):
        gar.benchmark(data, ("2009Q1", "2012Q4"), dist="cauchy")


def test_the_quantile_score(gar, data):
    bt = gar.backtest(data, ("2010Q1", "2011Q4"))
    e = bt.errors[bt.errors["horizon"] == 1].set_index("target")
    u = e["actual"] - e["q0.05"]
    expected = (0.05 - (u < 0)) * u
    got = bt.losses("g", 1, "quantile", tau=0.05)
    assert np.allclose(got.to_numpy(), expected.loc[got.index].to_numpy())
    via_predictive = bt.losses("g", 1, "quantile", tau=0.1)  # no q0.1 column: the predictive distribution's quantile
    q = np.array([d.quantile(0.1) for d in e["predictive"]])
    assert np.allclose(via_predictive.to_numpy(), ((0.1 - (e["actual"] - q < 0)) * (e["actual"] - q)).to_numpy())


# -- Bayesian quantile regression ------------------------------------------------------------------------------------

def _bqr_data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20261222)
    n = 200
    x, z = rng.standard_normal(n), rng.uniform(0, 2, n)
    y = 1 + 0.5 * x - 0.3 * z + (1 + 0.5 * z) * rng.standard_t(5, n)
    return y, np.column_stack([np.ones(n), x, z])


# bayesQR 2.4 (R 4, normal.approx=FALSE so that sigma is sampled; its default prior), 100,000 draws after 10,000:
# posterior means and standard deviations of const, x, z and sigma
BAYESQR = {0.05: ([-1.04257, 0.95749, -1.80974, 0.21562], [0.26188, 0.18596, 0.24287, 0.01537]),
           0.9: ([2.39865, 0.25661, 0.65267, 0.30558], [0.23127, 0.09754, 0.18448, 0.02166])}
# at the median bayesQR's sigma is half the asymmetric Laplace's estimate (0.335 against a mean check loss of 0.687) and
# its spread two thirds of the exact posterior's; the reference there is random-walk Metropolis on the exact marginal
# posterior of the coefficients, prior N(0, 100 I) times (0.01 + sum of check losses)^-(n + 0.01) (380,000 draws)
EXACT_MEDIAN = ([0.78, 0.4786, 0.0088], [0.1986, 0.1039, 0.191])


@pytest.mark.reference("BayesQuantile", "at_risk", ref="R bayesQR 2.4 (normal.approx=FALSE), 100,000 draws",
                       what="posterior means and standard deviations of the coefficients and sigma at the 0.05 and 0.9 quantiles",
                       tol="0.02 (means), 6% (sds)")
@pytest.mark.parametrize("q", [0.05, 0.9])
def test_bayesian_quantile_regression_matches_bayesqr(q):
    from pymetrix.estimation.bayes_quantile import ald_gibbs

    y, X = _bqr_data()
    b, s = ald_gibbs(y, X, q, 40_000, 5_000, np.random.default_rng(3))
    mean, sd = BAYESQR[q]
    assert np.r_[b.mean(axis=0), s.mean()] == pytest.approx(mean, abs=0.02)
    assert np.r_[b.std(axis=0, ddof=1), s.std(ddof=1)] == pytest.approx(sd, rel=0.06)


@pytest.mark.reference("BayesQuantile", ref="random-walk Metropolis on the exact marginal posterior (380,000 draws)",
                       what="posterior means and standard deviations at the median", tol="0.02 (means), 6% (sds)")
def test_bayesian_median_regression_matches_the_exact_posterior():
    from pymetrix.estimation.bayes_quantile import ald_gibbs

    y, X = _bqr_data()
    b, s = ald_gibbs(y, X, 0.5, 40_000, 5_000, np.random.default_rng(3))
    mean, sd = EXACT_MEDIAN
    assert b.mean(axis=0) == pytest.approx(mean, abs=0.02)
    assert b.std(axis=0, ddof=1) == pytest.approx(sd, rel=0.06)
    e = y - X @ b.mean(axis=0)  # sigma's posterior centres on the asymmetric Laplace's estimate, the mean check loss
    assert s.mean() == pytest.approx(np.mean(np.where(e >= 0, 0.5, -0.5) * e), rel=0.05)


def test_the_bayesquantile_method():
    from pymetrix import Dataset, Equation, Quantile

    y, X = _bqr_data()
    frame = pd.DataFrame({"y": y, "x": X[:, 1], "z": X[:, 2]}, index=pd.period_range("1960Q1", periods=len(y), freq="Q", name="time"))
    d = Dataset.from_frame(frame)
    fit = Equation("y ~ x + z").fit(d, method=BayesQuantile(q=0.9, draws=2000, burn=500, seed=1))
    assert list(fit.params.names) == ["const", "x", "z"] and len(fit.draws) == 4000
    post = fit.posterior()
    assert set(post.index) == {"const", "x", "z", "sigma"} and (post["R-hat"] < 1.1).all()
    freq = Equation("y ~ x + z").fit(d, method=Quantile(q=0.9)).params.values
    assert fit.params.values == pytest.approx(freq, abs=0.25)  # the posterior mean is near the quantile regression
    assert "working likelihood" in str(fit.summary())
    with pytest.raises(SpecificationError, match="q must be between 0 and 1"):
        BayesQuantile(q=1.0)


def test_at_risk_with_bayesian_quantile_regressions(data, gar):
    g = at_risk(data, "g", ["nfci"], horizons=(1, 4), bayes=BayesQuantile(draws=600, burn=300))
    assert g.bootstrap.source == "posterior" and g.bootstrap.draws[1].shape == (1000, 5, 2)  # thinned to 1,000
    assert g.at_risk().iloc[-1, 0] == pytest.approx(gar.at_risk().iloc[-1, 0], abs=0.3)
    b = g.bands(1)
    assert (b[(0.05, "lower")] <= g.predicted[1][0.05] + 1e-9).mean() > 0.9
    assert "Posterior bands" in str(g.summary())
    assert g.provenance.spec["bayes"]["draws"] == 600
    with pytest.raises(SpecificationError, match="without restrictions, bounds or a bootstrap"):
        at_risk(data, "g", ["nfci"], bayes=True, bootstrap="block")
    with pytest.raises(SpecificationError, match="bayes is True or a BayesQuantile"):
        at_risk(data, "g", ["nfci"], bayes="yes")
    bt = g.backtest(data, ("2012Q3", "2012Q4"))
    assert "Bayesian" in bt.provenance.method["re-estimates"] and len(bt.errors) == 4


# -- the dialogs -----------------------------------------------------------------------------------------------------

def test_the_dialogs(data):
    from pymetrix.commands.projections import BenchmarkAtRisk, FitAtRisk
    from pymetrix.commands.session import Session

    session = Session()
    session.objects["data"] = data
    FitAtRisk(outcome="g", regressors="nfci", name="gar").run(session)
    c = BenchmarkAtRisk(model="gar", first="2011Q1", last="2012Q4")
    assert c.validate(session) == [] and c.to_code() == "atrisk_benchmark = gar.benchmark(data, ('2011Q1', '2012Q4'))"
    out = c.run(session)
    assert session["atrisk_benchmark"] is out and len(out.errors) == 16
    assert BenchmarkAtRisk(model="gar", kind="bvar-sv", first="2012Q3", last="2012Q4", draws=100, lags=1).to_code() == (
        "atrisk_benchmark = gar.benchmark(data, ('2012Q3', '2012Q4'), kind='bvar-sv', draws=100, lags=1)")
    assert BenchmarkAtRisk(model="gar").validate(session) == ["give the first and last origins"]
    assert FitAtRisk(outcome="g", regressors="nfci", bayes=True).to_code() == "gar = at_risk(data, 'g', ['nfci'], horizons=[1, 4], bayes=True)"
    with pytest.raises(SpecificationError, match="bootstrap draws to 0"):
        FitAtRisk(outcome="g", regressors="nfci", bayes=True, draws=99).to_call()

