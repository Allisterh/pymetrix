"""Sequential multivariate disaggregation: each component disaggregated on its own, then reconciled with its fit's
covariance. It equals joint conditioning of all the components on all the constraints when the step-one covariances
are carried over and the coefficients are taken as known (no cross-component covariance); it differs from it with a
heuristic weighting (Denton) or with the coefficients' estimation error included."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import linalg

from pymetrix import Constraints, Dataset, TemporalDisaggregation, reconcile
from pymetrix._conditional import condition
from pymetrix.errors import SpecificationError

COMPONENTS = {"cons": "retail", "inv": "build", "gov": "staff"}


def _accounts(seed: int = 0, years: int = 10, extra: int = 2):
    """Three components, each 2 + 1.5 x its indicator + an AR(1) error; the total is their true sum (to the last
    year), the components' annual values their true sums."""
    rng = np.random.default_rng(seed)
    n = 4 * years
    hi = pd.period_range("2010Q1", periods=n + extra, freq="Q", name="time")
    indicators, truth = {}, {}
    for j, (c, ind) in enumerate(COMPONENTS.items()):
        x = 50 + 20 * j + np.cumsum(rng.normal(0.4, 1.0, n + extra))
        u = np.zeros(n + extra)
        for t in range(1, n + extra):
            u[t] = 0.7 * u[t - 1] + rng.normal(0, 1)
        indicators[ind] = x
        truth[c] = 2 + 1.5 * x + u
    total = sum(truth.values())[:n]
    quarterly = Dataset.from_frame(pd.DataFrame({**indicators, "total": np.r_[total, [np.nan] * extra]}, index=hi))
    annual = Dataset.from_frame(pd.DataFrame({c: v[:n].reshape(years, 4).sum(axis=1) for c, v in truth.items()},
                                             index=pd.period_range("2010", periods=years, freq="Y", name="time")))
    return annual, quarterly


def _sequential(annual: Dataset, quarterly: Dataset, method: str = "chow-lin", rho: float | None = 0.7):
    fits = {c: TemporalDisaggregation(f"{c} ~ {ind}", method=method, **({"rho": rho} if rho is not None else {})).fit(annual, quarterly)
            for c, ind in COMPONENTS.items()}
    q = quarterly.with_series(**{c: f.series for c, f in fits.items()})
    return fits, q


def _joint(fits, q: Dataset, annual: Dataset) -> tuple[np.ndarray, np.ndarray, Constraints]:
    """All components at once: prior N(X b, blockdiag(s2 Sigma)) for each, conditioned on every annual value and on
    adding up to the total every quarter."""
    c = Constraints.from_identities(q, "total = cons + inv + gov", low=annual, conversion="sum")
    n = len(c.index)
    names = [nm for nm in c.names if nm != "total"]
    means, blocks = [], []
    for name in names:
        fit = fits[name]
        at = fit.series.index.get_indexer(c.index)
        X = fit.info["indicators"]
        _, s2, _ = fit._error_covariance(False)
        means.append((X @ fit.params)[at])
        blocks.append((s2 * fit._sigma())[np.ix_(at, at)])
    prior = np.concatenate([q["total"].loc[c.index].to_numpy(), *means])
    S = linalg.block_diag(np.zeros((n, n)), *blocks)  # the total is known
    out = condition(prior, S, c.A, c.b)
    return out.mean, out.cov, c


@pytest.mark.parametrize("method", ["chow-lin", "fernandez", "litterman"])
def test_sequential_equals_joint_with_the_fits_covariances(method):
    annual, quarterly = _accounts()
    fits, q = _sequential(annual, quarterly, method, rho=None if method == "fernandez" else 0.7)
    rec = reconcile(q, list(COMPONENTS), "total", covariance=fits)
    mean, cov, c = _joint(fits, q, annual)
    n = len(c.index)
    stacked = rec.constraints.vector(rec.series)
    assert np.allclose(stacked, mean[n:], rtol=1e-9, atol=1e-7)
    assert np.allclose(rec.cov, cov[n:, n:], atol=1e-7 * np.abs(cov).max())
    # the annual values hold though they were not imposed again: the fits' covariances have no variance there
    for name in COMPONENTS:
        sums = rec.series[name].groupby(rec.series.index.year).sum()
        assert np.allclose(sums.to_numpy(), annual[name].to_numpy(), rtol=1e-10)
    assert rec.check < 1e-8 * q["total"].max()


def test_sequential_differs_from_joint_where_theory_says_it_should():
    annual, quarterly = _accounts(1)
    fits, q = _sequential(annual, quarterly)
    mean, _, c = _joint(fits, q, annual)
    n = len(c.index)
    joint = mean[n:]
    scale = float(np.abs(joint).max())

    def gap(rec) -> float:
        return float(np.max(np.abs(rec.constraints.vector(rec.series) - joint))) / scale

    assert gap(reconcile(q, list(COMPONENTS), "total", annual, covariance=fits)) < 1e-10  # imposing the totals again changes nothing
    # a heuristic weighting is not the joint answer
    assert gap(reconcile(q, list(COMPONENTS), "total", annual, method="denton")) > 1e-5
    # with the coefficients' error, the step-one covariances are no longer the joint model's (b is estimated per
    # component, with the total unknown to it): the result differs, though it still meets every constraint
    with_params = reconcile(q, list(COMPONENTS), "total", annual, covariance={k: f.covariance(parameters=True) for k, f in fits.items()})
    assert gap(with_params) > 1e-6 and with_params.check < 1e-8 * q["total"].max()


def test_fits_whose_totals_do_not_add_up_are_refused_with_the_reason():
    annual, quarterly = _accounts(2)
    fits, q = _sequential(annual, quarterly)
    off = q.with_series(total=q["total"] * 1.01)
    with pytest.raises(SpecificationError, match="fits' covariances have none"):
        reconcile(off, list(COMPONENTS), "total", covariance=fits)
    # a component whose annual values are themselves uncertain can take the gap: add their variance to its block
    rough = fits["gov"].covariance() + 4.0 * np.eye(len(fits["gov"].series))
    rec = reconcile(off, list(COMPONENTS), "total", covariance={**fits, "gov": rough})
    assert rec.check < 1e-8 * off["total"].max()


def test_covariances_by_period_are_aligned_and_chain():
    annual, quarterly = _accounts(3)
    fits, q = _sequential(annual, quarterly)
    by_frame = reconcile(q, list(COMPONENTS), "total", covariance={k: f.covariance() for k, f in fits.items()})
    by_fit = reconcile(q, list(COMPONENTS), "total", covariance=fits)
    pd.testing.assert_frame_equal(by_frame.series, by_fit.series)
    assert len(by_fit.series) < len(fits["cons"].series)  # the fits extrapolate past the total: their blocks are cut
    again = reconcile(q.with_series(**{k: by_fit.series[k] for k in COMPONENTS}), list(COMPONENTS), "total", covariance=by_fit.covariance())
    pd.testing.assert_frame_equal(again.series, by_fit.series, rtol=1e-9)  # already reconciled: nothing moves
    short = fits["cons"].covariance().iloc[:8, :8]
    with pytest.raises(Exception, match="no row for"):
        reconcile(q, list(COMPONENTS), "total", covariance={**fits, "cons": short})
