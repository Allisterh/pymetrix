"""Joint multivariate temporal disaggregation (Di Fonzo, 1990; Proietti, 2011): against each component's own fit where
the two must agree, against GLS written out here for given Sigma and rho, the identity and benchmarks met exactly,
and (slow) a Monte Carlo against sequential disaggregation and reconciliation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, TemporalDisaggregation, reconcile
from pymetrix.disaggregation_joint import JointDisaggregation
from pymetrix.errors import DataError, NotFoundError, SpecificationError

FORMULAS = ["cons ~ x0", "inv ~ x1", "gov ~ x2"]
IDENTITY = "gdp = cons + inv + gov"


def _sim(seed: int = 0, years: int = 16, corr: float = 0.7, process: str = "rw") -> tuple[Dataset, Dataset, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    n, k = 4 * years, 3
    idx = pd.period_range("2000Q1", periods=n, freq="Q")
    sd = np.array([1.0, 2.0, 1.5])
    S = (np.full((k, k), corr) + (1 - corr) * np.eye(k)) * np.outer(sd, sd)
    e = rng.multivariate_normal(np.zeros(k), S, size=n)
    u = np.cumsum(e, axis=0) if process == "rw" else e
    X = [50 + np.cumsum(rng.normal(0.3, 1, n)) for _ in range(k)]
    y = np.column_stack([10 + b * x + u[:, i] for i, (b, x) in enumerate(zip([1.0, 0.6, 0.8], X, strict=True))])
    names = ["cons", "inv", "gov"]
    hi = pd.DataFrame({f"x{i}": X[i] for i in range(k)}, index=idx)
    hi["gdp"] = y.sum(axis=1)
    lo = pd.DataFrame({nm: y[:, i].reshape(years, 4).sum(1) for i, nm in enumerate(names)},
                      index=pd.period_range("2000", periods=years, freq="Y"))
    return Dataset.from_frame(lo), Dataset.from_frame(hi), pd.DataFrame(y, index=idx, columns=names)


def test_diagonal_without_an_identity_is_each_components_own_fit():
    lo, hi, _ = _sim(1)
    joint = JointDisaggregation(FORMULAS, method="fernandez", covariance="diagonal").fit(lo, hi)
    for f in FORMULAS:
        own = TemporalDisaggregation(f, method="fernandez").fit(lo, hi)
        name = own.series.name
        assert np.allclose(joint.series[name], own.series, atol=1e-6 * float(own.series.abs().max()))
        assert np.allclose(joint.params[name].to_numpy(), own.params, rtol=1e-5)
        assert joint.sigma.loc[name, name] == pytest.approx(own.info["sigma2"], rel=1e-5)  # ML: u'V^-1u / m
    off = joint.sigma.to_numpy()[~np.eye(3, dtype=bool)]
    assert np.all(off == 0)


def test_chow_lin_with_a_fixed_rho_separates_too():
    lo, hi, _ = _sim(2, process="wn")
    joint = JointDisaggregation(FORMULAS, method="chow-lin", covariance="diagonal", rho=0.4).fit(lo, hi)
    for f in FORMULAS:
        own = TemporalDisaggregation(f, method="chow-lin", rho=0.4).fit(lo, hi)
        assert np.allclose(joint.series[own.series.name], own.series, atol=1e-6 * float(own.series.abs().max()))


def test_given_sigma_and_rho_the_estimate_is_gls_and_the_conditional_mean():
    """Written out: y = X b + (S (x) V) O' Omega^-1 (Yo - O X b), b = (X'O' Omega^-1 O X)^-1 X'O' Omega^-1 Yo."""
    lo, hi, _ = _sim(3)
    sigma = np.array([[1.0, 0.5, 0.2], [0.5, 4.0, 1.0], [0.2, 1.0, 2.0]])
    fit = JointDisaggregation(FORMULAS, identity=IDENTITY, method="chow-lin", rho=0.6, sigma=sigma).fit(lo, hi)
    n = len(fit.series)
    m = len(lo.frame)
    i = np.arange(n)
    V = 0.6 ** np.abs(i[:, None] - i[None, :]) / (1 - 0.36)
    W = np.kron(sigma, V)
    C = np.kron(np.eye(m), np.ones(4))
    Xs = [np.column_stack([np.ones(n), hi[f"x{j}"].to_numpy()]) for j in range(3)]
    from scipy import linalg

    X = linalg.block_diag(*Xs)
    # every component's annual sums, and the total each quarter but the last of each year (those follow from the rest)
    T = np.kron(np.ones(3), np.eye(n))
    keep = [q for q in range(n) if q % 4 != 3]
    O = np.vstack([np.kron(np.eye(3), C), T[keep]])
    Yo = np.concatenate([lo["cons"].to_numpy(), lo["inv"].to_numpy(), lo["gov"].to_numpy(), hi["gdp"].to_numpy()[keep]])
    Om = O @ W @ O.T
    b = np.linalg.solve(X.T @ O.T @ np.linalg.solve(Om, O @ X), X.T @ O.T @ np.linalg.solve(Om, Yo))
    y = X @ b + W @ O.T @ np.linalg.solve(Om, Yo - O @ X @ b)
    assert np.allclose(fit.series.to_numpy().T.ravel(), y, atol=1e-8 * np.abs(y).max())
    assert np.allclose(np.concatenate([fit.params[c].to_numpy() for c in ("cons", "inv", "gov")]), b, rtol=1e-8)
    cov = W - W @ O.T @ np.linalg.solve(Om, O @ W)
    assert np.allclose(fit.covariance().to_numpy(), cov, atol=1e-8 * np.abs(cov).max())


def test_the_likelihood_is_at_its_maximum():
    lo, hi, _ = _sim(4)
    fit = JointDisaggregation(FORMULAS, identity=IDENTITY).fit(lo, hi)
    S = fit.sigma.to_numpy()
    rng = np.random.default_rng(0)
    for _ in range(4):
        A = rng.normal(scale=0.05, size=(3, 3))
        other = (np.eye(3) + A) @ S @ (np.eye(3) + A).T
        assert JointDisaggregation(FORMULAS, identity=IDENTITY, sigma=other).fit(lo, hi).loglike <= fit.loglike + 1e-7


def test_the_identity_and_every_benchmark_hold_and_draws_keep_them():
    lo, hi, _ = _sim(5)
    fit = JointDisaggregation(FORMULAS, identity=IDENTITY).fit(lo, hi)
    assert fit.check < 1e-8
    assert np.allclose(fit.series.sum(axis=1), hi["gdp"].to_numpy(), atol=1e-8)
    for name in ("cons", "inv", "gov"):
        assert np.allclose(fit.series[name].to_numpy().reshape(-1, 4).sum(1), lo[name].to_numpy(), atol=1e-8)
    paths = fit.draws(200, seed=1)
    assert paths.check() < 1e-8 and paths.names == ("cons", "inv", "gov")
    total = paths.values.reshape(200, 3, -1).sum(axis=1)
    assert np.allclose(total, hi["gdp"].to_numpy(), atol=1e-8)
    band = fit.intervals(0.9)
    assert (band["lower"] <= band["value"]).all() and band.loc["cons", "sd"].max() > 0
    wide = fit.intervals(0.9, parameters=True)
    assert (wide["sd"] >= band["sd"] - 1e-12).all()
    cov = fit.covariance().to_numpy()
    assert np.allclose(cov @ fit.info["O"].T, 0, atol=1e-8 * np.abs(cov).max())


def test_the_identity_informs_the_components():
    lo, hi, truth = _sim(6)
    alone = JointDisaggregation(FORMULAS).fit(lo, hi)
    tied = JointDisaggregation(FORMULAS, identity=IDENTITY).fit(lo, hi)
    err = lambda f: float(((f.series - truth) ** 2).to_numpy().mean())  # noqa: E731
    assert err(tied) < err(alone)
    assert tied.correlation().loc["cons", "inv"] > 0.2  # the components' residuals are correlated (0.7)
    table = tied.diagnostics()
    assert table.index[-1] == IDENTITY
    assert "Sigma: full" in " ".join(tied.summary().notes)


def test_a_total_missing_in_some_periods_and_a_signed_identity():
    lo, hi, _ = _sim(7)
    frame = hi.frame.copy()
    frame.loc[frame.index[-10:], "gdp"] = np.nan
    frame["dom"] = frame["gdp"] - 0  # a total defined with a minus sign below
    hi2 = Dataset.from_frame(frame)
    fit = JointDisaggregation(FORMULAS, identity="gdp = cons + inv + gov").fit(lo, hi2)
    assert fit.check < 1e-8 and len(fit.info["z"]) == len(frame) - 10
    lo3 = lo.with_series(neg=-lo["gov"])
    signed = JointDisaggregation(["cons ~ x0", "inv ~ x1", "neg ~ x2"], identity="gdp = cons + inv - neg").fit(lo3, hi)
    assert np.allclose(signed.series["cons"] + signed.series["inv"] - signed.series["neg"], hi["gdp"].to_numpy(), atol=1e-8)


def test_contradictory_totals_are_an_error():
    lo, hi, _ = _sim(8)
    frame = hi.frame.copy()
    frame["gdp"] = frame["gdp"] + 1.0  # each year's quarters now add up to 4 more than the components' annual values
    with pytest.raises(SpecificationError, match="contradict each other"):
        JointDisaggregation(FORMULAS, identity=IDENTITY).fit(lo, Dataset.from_frame(frame))


def test_reordering_the_formulas_changes_nothing():
    lo, hi, _ = _sim(9)
    one = JointDisaggregation(FORMULAS, identity=IDENTITY).fit(lo, hi)
    two = JointDisaggregation(FORMULAS[::-1], identity="gdp = gov + inv + cons").fit(lo, hi)
    assert np.allclose(one.series.to_numpy(), two.series[list(one.names)].to_numpy(), atol=1e-5)
    assert one.loglike == pytest.approx(two.loglike, abs=1e-6)


def test_to_dataset_records_the_joint_fit():
    lo, hi, _ = _sim(10)
    fit = JointDisaggregation(FORMULAS, identity=IDENTITY).fit(lo, hi)
    out = fit.to_dataset(hi)
    v = out.variables["inv"]
    assert v.extra["disaggregation"]["method"] == "joint fernandez"
    assert v.extra["disaggregation"]["indicators"] == ["x1"]
    assert v.extra["reconciliation"]["linked"] == ["cons", "gdp", "gov"]
    assert out.flags["cons"].iloc[0] == "estimated"


def test_refusals():
    lo, hi, _ = _sim(11)
    with pytest.raises(SpecificationError, match="two components"):
        JointDisaggregation(["cons ~ x0"])
    with pytest.raises(SpecificationError, match="method is one of"):
        JointDisaggregation(FORMULAS, method="denton")
    with pytest.raises(SpecificationError, match="AR\\(1\\) parameter"):
        JointDisaggregation(FORMULAS, method="fernandez", rho=0.5)
    with pytest.raises(SpecificationError, match="one total"):
        JointDisaggregation(FORMULAS, identity="gdp = cons + inv + gov + x0 + x1").fit(lo, hi)
    with pytest.raises(NotFoundError, match="identity's total"):
        JointDisaggregation(FORMULAS, identity="gnp = cons + inv + gov").fit(lo, hi)
    with pytest.raises(SpecificationError, match="symmetric 3 by 3"):
        JointDisaggregation(FORMULAS, sigma=np.eye(2)).fit(lo, hi)
    short = Dataset.from_frame(hi.frame.iloc[:5])
    with pytest.raises(SpecificationError, match="fewer than three low-frequency periods"):
        JointDisaggregation(FORMULAS).fit(lo, short)
    staggered = hi.frame.copy()
    staggered.loc[staggered.index[40:], "x0"] = np.nan  # cons's indicator ends where inv's starts
    staggered.loc[staggered.index[:40], "x1"] = np.nan
    with pytest.raises(DataError, match="no high-frequency periods in common"):
        JointDisaggregation(FORMULAS).fit(lo, Dataset.from_frame(staggered))


def test_chain_linked_volumes_are_refused_in_an_identity():
    from dataclasses import replace

    from pymetrix.metadata import Prices

    lo, hi, _ = _sim(12)
    variables = dict(hi.variables)
    variables["gdp"] = replace(variables["gdp"], prices=Prices.CHAINED)
    chained = Dataset(hi.frame, hi.axes, variables, hi.flags, hi.meta)
    with pytest.raises(SpecificationError, match="chain-linked"):
        JointDisaggregation(FORMULAS, identity=IDENTITY).fit(lo, chained)


@pytest.mark.slow
def test_joint_beats_sequential_disaggregation_and_reconciliation():
    """Monte Carlo: correlated random walks, the total known each quarter. Sequential: each component by Fernandez,
    then reconciled with the fits' covariances (D11: their annual totals not imposed twice). Joint: Sigma full."""
    better, rmse_j, rmse_s = 0, [], []
    for seed in range(12):
        lo, hi, truth = _sim(100 + seed, years=14)
        joint = JointDisaggregation(FORMULAS, identity=IDENTITY).fit(lo, hi)
        fits = {f.split(" ~ ")[0]: TemporalDisaggregation(f, method="fernandez").fit(lo, hi) for f in FORMULAS}
        quarterly = hi.with_series(**{k: f.series for k, f in fits.items()})
        seq = reconcile(quarterly, ["cons", "inv", "gov"], "gdp", covariance=fits)
        a = float(np.sqrt(((joint.series - truth) ** 2).to_numpy().mean()))
        b = float(np.sqrt(((seq.series[["cons", "inv", "gov"]] - truth) ** 2).to_numpy().mean()))
        rmse_j.append(a)
        rmse_s.append(b)
        better += a < b
    assert better >= 9, (rmse_j, rmse_s)
    assert np.mean(rmse_j) < 0.95 * np.mean(rmse_s)  # about 9% lower here


def test_components_with_different_indicator_coverage_share_their_common_periods():
    lo, hi, _ = _sim(13)
    frame = hi.frame.copy()
    frame.loc[frame.index[:16], "x0"] = np.nan  # cons's indicator starts four years late
    fit = JointDisaggregation(FORMULAS, identity=IDENTITY).fit(lo, Dataset.from_frame(frame))
    assert str(fit.series.index[0]) == "2004Q1" and fit.check < 1e-8
    assert all(len(v) == 12 for v in fit.low_values)
