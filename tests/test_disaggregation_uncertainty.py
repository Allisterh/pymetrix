"""Uncertainty of a disaggregated series: covariance(), intervals(), draws() and Paths; Reconciliation.draws.

The covariance is checked three ways: against the conditioning kernel (the same answer by another route), by its
structure (zero where the data pin the series down, growing when extrapolating), and by Monte Carlo coverage on data
simulated from the model itself."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pymetrix import Constraints, Dataset, Paths, TemporalDisaggregation, reconcile
from pymetrix._conditional import condition
from pymetrix.errors import NotFoundError, NotSupportedError, SpecificationError


def _economy(seed: int = 3, years: int = 12, rho: float = 0.8, extra: int = 3, sigma: float = 1.0):
    rng = np.random.default_rng(seed)
    n = 4 * years
    ip = 100 + np.cumsum(rng.normal(0.5, 1, n + extra))
    u = np.zeros(n + extra)
    u[0] = rng.normal(0, sigma / np.sqrt(1 - rho**2))
    for t in range(1, n + extra):
        u[t] = rho * u[t - 1] + rng.normal(0, sigma)
    y = 10 + 2 * ip + u
    hi = pd.period_range("2000Q1", periods=n + extra, freq="Q", name="time")
    quarterly = Dataset.from_frame(pd.DataFrame({"ip": ip}, index=hi))
    annual = Dataset.from_frame(pd.DataFrame({"gdp": y[:n].reshape(years, 4).sum(axis=1)},
                                             index=pd.period_range("2000", periods=years, freq="Y", name="time")))
    return annual, quarterly, pd.Series(y, index=hi)


REGRESSIONS = ["chow-lin", "chow-lin-minrss", "fernandez", "litterman"]


@pytest.mark.parametrize("method", REGRESSIONS)
def test_the_covariance_is_the_conditioning_kernels(method):
    annual, quarterly, _ = _economy()
    fit = TemporalDisaggregation("gdp ~ ip", method=method).fit(annual, quarterly)
    cov = fit.covariance().to_numpy()
    _, sigma2, _ = fit._error_covariance(False)
    X = fit.info["indicators"]
    direct = condition(X @ fit.params, sigma2 * fit._sigma(), fit.C, fit.low_values)
    assert np.allclose(direct.mean, fit.series.to_numpy(), rtol=1e-9, atol=1e-7)
    assert np.allclose(direct.cov, cov, rtol=1e-7, atol=1e-8 * np.abs(cov).max())
    assert np.allclose(fit.C @ cov, 0, atol=1e-7 * np.abs(cov).max())  # the annual sums are known exactly
    assert np.linalg.eigvalsh(cov).min() > -1e-8 * np.abs(cov).max()
    with_params = fit.covariance(parameters=True).to_numpy()
    assert np.linalg.eigvalsh(with_params - cov).min() > -1e-8 * np.abs(cov).max()  # never narrower
    assert np.allclose(fit.C @ with_params, 0, atol=1e-7 * np.abs(with_params).max())
    sd = np.sqrt(np.diag(with_params))
    status = fit.status.to_numpy()
    assert sd[status == "extrapolated"].min() > np.median(sd[status == "benchmarked"])  # wider past the data
    assert np.all(np.diff(sd[status == "extrapolated"]) > 0)


def test_intervals_and_their_attributes():
    annual, quarterly, _ = _economy()
    fit = TemporalDisaggregation("gdp ~ ip").fit(annual, quarterly)
    bands = fit.intervals(0.9)
    assert list(bands.columns) == ["series", "lower", "upper", "sd"]
    assert np.allclose(bands["upper"] - bands["series"], 1.6448536 * bands["sd"], rtol=1e-6)
    assert bands.attrs["parameters"] is False and bands.attrs["coverage"] == 0.9 and bands.attrs["df"] == 12 - 2
    wide = fit.intervals(0.9, parameters=True)
    assert wide.attrs["distribution"] == "t(10)"
    assert (wide["sd"] >= bands["sd"] - 1e-12).all()
    with pytest.raises(SpecificationError, match="between 0 and 1"):
        fit.intervals(1.5)


@pytest.mark.parametrize("method", ["chow-lin", "fernandez"])
def test_intervals_cover_the_truth_at_their_nominal_rate(method):
    """Data simulated from the model (rho fixed at its true value): 90% intervals with the coefficients' error cover
    the true quarters about 90% of the time, in the benchmarked years and when extrapolating."""
    hits, total, out_hits, out_total = 0, 0, 0, 0
    rho = 0.8 if method == "chow-lin" else 1.0
    for seed in range(300):
        rng = np.random.default_rng(seed)
        n, extra = 40, 4
        ip = 100 + np.cumsum(rng.normal(0.5, 1, n + extra))
        e = rng.normal(0, 1, n + extra)
        u = np.zeros(n + extra)
        if method == "chow-lin":
            u[0] = e[0] / np.sqrt(1 - rho**2)
            for t in range(1, n + extra):
                u[t] = rho * u[t - 1] + e[t]
        else:
            u = np.cumsum(e)
        y = 10 + 2 * ip + u
        hi = pd.period_range("2000Q1", periods=n + extra, freq="Q", name="time")
        quarterly = Dataset.from_frame(pd.DataFrame({"ip": ip}, index=hi))
        annual = Dataset.from_frame(pd.DataFrame({"gdp": y[:n].reshape(-1, 4).sum(axis=1)},
                                                 index=pd.period_range("2000", periods=n // 4, freq="Y", name="time")))
        spec = TemporalDisaggregation("gdp ~ ip", method=method, **({"rho": rho} if method == "chow-lin" else {}))
        bands = spec.fit(annual, quarterly).intervals(0.9, parameters=True)
        inside = (bands["lower"].to_numpy() <= y) & (y <= bands["upper"].to_numpy())
        hits += int(inside[:n].sum())
        total += n
        out_hits += int(inside[n:].sum())
        out_total += extra
    assert 0.86 < hits / total < 0.94
    assert 0.85 < out_hits / out_total < 0.95


def test_cholette_dagum_has_a_covariance_and_its_bias_error():
    annual, quarterly, _ = _economy(5)
    fit = TemporalDisaggregation("gdp ~ ip", method="cholette-dagum").fit(annual, quarterly)
    cov = fit.covariance().to_numpy()
    assert np.allclose(fit.C @ cov, 0, atol=1e-7 * np.abs(cov).max())
    with_bias = fit.covariance(parameters=True).to_numpy()
    assert np.allclose(fit.C @ with_bias, 0, atol=1e-7 * np.abs(with_bias).max())
    assert np.linalg.eigvalsh(with_bias - cov).min() > -1e-8 * np.abs(cov).max()
    status = fit.status.to_numpy()
    sd = np.sqrt(np.diag(with_bias))
    assert sd[status == "extrapolated"][-1] > sd[status == "extrapolated"][0]
    paths = fit.draws(200, parameters=True, seed=4)
    assert paths.parameters == ("bias", "residual variance") and paths.check() < 1e-10 * annual["gdp"].max()
    additive = TemporalDisaggregation("gdp ~ ip", method="cholette-dagum", lambda_=0.0).fit(annual, quarterly)
    assert np.allclose(additive.C @ additive.covariance(True).to_numpy(), 0, atol=1e-6)
    none = TemporalDisaggregation("gdp ~ ip", method="cholette-dagum", bias="none").fit(annual, quarterly)
    assert np.allclose(none.covariance(True).to_numpy(), none.covariance().to_numpy())


def test_cholette_dagum_intervals_cover_the_truth():
    """The Cholette-Dagum model simulated: an indicator that is the truth times a bias plus an AR(1) error
    proportional to it."""
    hits = total = 0
    for seed in range(300):
        rng = np.random.default_rng(seed)
        n, extra, rho = 40, 4, 0.84
        x = 100 + np.cumsum(rng.normal(0.5, 1, n + extra))
        a = np.zeros(n + extra)
        a[0] = rng.normal(0, 0.01)
        for t in range(1, n + extra):
            a[t] = rho * a[t - 1] + rng.normal(0, 0.01 * np.sqrt(1 - rho**2))
        s = (x + x * a) / 1.3  # s* = x + e, e proportional to the level, then a bias of 1.3
        hi = pd.period_range("2000Q1", periods=n + extra, freq="Q", name="time")
        quarterly = Dataset.from_frame(pd.DataFrame({"ip": s}, index=hi))
        annual = Dataset.from_frame(pd.DataFrame({"gdp": x[:n].reshape(-1, 4).sum(axis=1)},
                                                 index=pd.period_range("2000", periods=n // 4, freq="Y", name="time")))
        bands = TemporalDisaggregation("gdp ~ ip", method="cholette-dagum", rho=rho).fit(annual, quarterly).intervals(0.9, True)
        inside = (bands["lower"].to_numpy() <= x) & (x <= bands["upper"].to_numpy())
        hits += int(inside.sum())
        total += len(x)
    assert 0.85 < hits / total < 0.95


def test_denton_has_no_covariance():
    annual, quarterly, _ = _economy()
    fit = TemporalDisaggregation("gdp ~ ip", method="denton").fit(annual, quarterly)
    for call in (fit.covariance, fit.intervals, fit.draws):
        with pytest.raises(NotSupportedError, match="smoothing rule"):
            call()


def test_draws_are_paths_that_meet_the_totals():
    annual, quarterly, _ = _economy()
    fit = TemporalDisaggregation("gdp ~ ip").fit(annual, quarterly)
    paths = fit.draws(4000, parameters=True, seed=7)
    assert isinstance(paths, Paths) and paths.draws == 4000 and paths.names == ("gdp",)
    assert paths.check() < 1e-10 * annual["gdp"].abs().max()
    assert paths.parameters == ("coefficients", "residual variance") and paths.seed == 7 and paths.provenance.seed == 7
    frame = paths.frame()
    assert frame.shape == (len(fit.series), 4000)
    cov = fit.covariance(True).to_numpy()
    assert np.allclose(paths.mean()["gdp"].to_numpy(), fit.series.to_numpy(), atol=4 * np.sqrt(np.diag(cov).max() / 4000))
    df = fit.intervals().attrs["df"]
    assert np.allclose(np.cov(paths.values.T), cov * df / (df - 2), atol=0.12 * np.abs(cov).max())  # multivariate t
    assert np.array_equal(fit.draws(50, seed=7).values, fit.draws(50, seed=7).values)
    assert not np.array_equal(fit.draws(50, seed=7).values, fit.draws(50, seed=8).values)
    q = paths.quantiles([0.05, 0.5, 0.95])
    bands = fit.intervals(0.9, parameters=True)
    assert np.allclose(q[0.05], bands["lower"], atol=0.15 * bands["sd"].max())
    written = paths.to_dataset(quarterly, draw=3)
    assert np.allclose(written["gdp"].loc[fit.series.index].to_numpy(), paths.values[2])
    assert set(written.flags["gdp"].dropna()) == {"estimated"}
    t = paths.summary()
    assert "4000 draws from TemporalDisaggregation (chow-lin), seed 7" in t.notes[0]
    assert paths.plot() is not None
    with pytest.raises(SpecificationError, match="from 1 to"):
        paths.to_dataset(quarterly, draw=0)
    from pymetrix.ui.render import view_sections

    assert [title for title, _ in view_sections(paths)][:1] == ["Summary"]
    assert "Intervals" in [title for title, _ in view_sections(fit)]


def test_soft_totals_give_intervals_and_draws_that_miss_them():
    annual, quarterly, _ = _economy()
    fit = TemporalDisaggregation("gdp ~ ip", soft=0.5).fit(annual, quarterly)
    cov = fit.covariance().to_numpy()
    assert np.abs(fit.C @ cov).max() > 1e-3 * np.abs(cov).max()  # the totals are uncertain too
    assert fit.intervals(parameters=True).attrs["distribution"] == "normal"  # the variance is a maximum-likelihood one
    paths = fit.draws(100, seed=1)
    assert paths.G.shape[0] == 0 and paths.check() == 0.0


def test_a_reconciliation_draws_paths_from_its_covariance():
    rng = np.random.default_rng(0)
    n = 12
    idx = pd.period_range("2018Q1", periods=n, freq="Q")
    frame = pd.DataFrame({"cons": 60 + rng.random(n).cumsum(), "inv": 20 + rng.random(n).cumsum(),
                          "gov": 25 + rng.random(n).cumsum()}, index=idx)
    frame["gdp"] = frame.sum(axis=1) * 1.01
    q = Dataset.from_frame(frame)
    rec = reconcile(q, ["cons", "inv", "gov"], "gdp", fixed="gov", covariance={"cons": 2.0, "inv": 1.0})
    paths = rec.draws(2000, seed=3)
    assert paths.names == ("cons", "inv", "gov") and paths.check() < 1e-11 * q["gdp"].max()
    assert np.allclose(paths.frame("gov").to_numpy(), q["gov"].to_numpy()[:, None])
    assert np.allclose(paths.values.sum(axis=0) / 2000, rec.constraints.vector(rec.series), atol=0.1)
    assert paths.quantiles([0.5]).columns.tolist() == [("cons", 0.5), ("inv", 0.5), ("gov", 0.5)]
    with pytest.raises(SpecificationError, match="name one"):
        paths.frame()
    with pytest.raises(NotFoundError, match="covariance="):
        reconcile(q, ["cons", "inv", "gov"], "gdp").draws()
    c = Constraints.from_identities(q, "gdp = cons + inv + gov")
    soft = reconcile(q, constraints=c.soft(0.5), fixed="gdp", covariance={"cons": 1.0, "inv": 1.0, "gov": 1.0}).draws(10)
    assert soft.check() == 0.0  # no hard rows left
