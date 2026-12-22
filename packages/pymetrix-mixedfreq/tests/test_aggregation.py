"""Temporal aggregation of ARMA and VAR processes: closed forms, statsmodels' ARMA autocovariances, simulation."""

from __future__ import annotations

import numpy as np
import pytest
from pymetrix.errors import SpecificationError

from pymetrix_mixedfreq import aggregate_arma, aggregate_var, arma_autocovariances

CASES = [([0.8], [], 4, "sum"), ([0.8], [], 4, "last"), ([0.5, 0.3], [0.4], 3, "sum"), ([0.9], [], 3, "average"),
         ([], [0.5], 4, "sum"), ([1.2, -0.5], [], 4, "first"), ([0.7], [-0.3, 0.2], 12, "sum")]


@pytest.mark.reference("pymetrix_mixedfreq.aggregate_arma", ref="statsmodels arma_acovf",
                       what="autocovariances of the implied low-frequency ARMA equal the aggregate's", tol="1e-12")
@pytest.mark.parametrize(("ar", "ma", "k", "conversion"), CASES)
def test_implied_arma_reproduces_the_aggregate(ar, ma, k, conversion) -> None:
    from statsmodels.tsa.arima_process import arma_acovf

    a = aggregate_arma(ar, ma, 1.5, k, conversion)
    ref = arma_acovf(np.r_[1, -a.ar], np.r_[1, a.ma], nobs=len(a.autocovariances), sigma2=a.sigma2)
    scale = abs(a.autocovariances[0])
    assert np.abs(ref - a.autocovariances).max() < 1e-12 * scale
    assert a.check() < 1e-12 * scale
    assert np.all(np.abs(np.roots(np.r_[1, a.ma])) < 1 + 1e-9) if len(a.ma) else True  # invertible
    p, q = len(ar), len(ma)
    if conversion in ("sum", "average"):
        assert len(a.ma) <= p + 1 + max(q - p - 1, 0) // k + (1 if q > p + 1 else 0)  # Brewer's bound
    assert "aggregated ARMA" in str(a.summary())


def test_closed_forms() -> None:
    # an AR(1) sampled every k periods is an AR(1): phi^k, variance sigma2 (1 - phi^2k) / (1 - phi^2)
    a = aggregate_arma([0.8], [], 1.0, 4, "last")
    assert a.ar == pytest.approx([0.8**4]) and len(a.ma) == 0
    assert a.sigma2 == pytest.approx((1 - 0.8**8) / (1 - 0.64))
    # white noise summed over k periods is white noise with variance k sigma2
    w = aggregate_arma([], [], 2.0, 4, "sum")
    assert len(w.ar) == 0 and len(w.ma) == 0 and w.sigma2 == pytest.approx(8.0)
    # the autocovariances of the high-frequency process itself
    from statsmodels.tsa.arima_process import arma_acovf

    assert np.allclose(arma_autocovariances([0.5, 0.3], [0.4], 2.0, 5),
                       arma_acovf(np.r_[1, -0.5, -0.3], np.r_[1, 0.4], nobs=6, sigma2=2.0), atol=1e-12)


def test_var_aggregation() -> None:
    A = np.array([[0.5, 0.2], [0.1, 0.6]])
    S = np.array([[1.0, 0.3], [0.3, 2.0]])
    for conversion in ("sum", "average", "last", "first"):
        v = aggregate_var(A, S, 3, conversion)
        assert v.check() < 1e-12 * np.abs(v.autocovariances[0]).max()
        assert np.allclose(v.ar, np.linalg.matrix_power(A, 3))
    last = aggregate_var(A, S, 3, "last")
    assert np.allclose(last.ma, 0)
    assert np.allclose(last.sigma, sum(np.linalg.matrix_power(A, j) @ S @ np.linalg.matrix_power(A, j).T for j in range(3)))
    coefs, sigma = last.projection(1)  # a VAR(1) sampled at single periods is a VAR(1): the projection is exact
    assert np.allclose(coefs[0], np.linalg.matrix_power(A, 3)) and np.allclose(sigma, last.sigma)


@pytest.mark.reference("pymetrix_mixedfreq.aggregate_var", ref="simulation (200,000 quarters of a VAR(2), summed to years)",
                       what="autocovariances at lags 0 and 1", tol="3% (sampling error)")
def test_var2_autocovariances_against_simulation() -> None:
    A = np.stack([[[0.5, 0.2], [0.1, 0.6]], [[0.1, 0.0], [0.0, -0.2]]])
    S = np.array([[1.0, 0.3], [0.3, 2.0]])
    v = aggregate_var(A, S, 4, "sum")
    rng = np.random.default_rng(0)
    n = 200_000
    e = rng.multivariate_normal([0, 0], S, size=n)
    y = np.zeros((n, 2))
    for t in range(2, n):
        y[t] = A[0] @ y[t - 1] + A[1] @ y[t - 2] + e[t]
    Y = y[1000 : 1000 + ((n - 1000) // 4) * 4].reshape(-1, 4, 2).sum(1)
    Y = Y - Y.mean(0)
    g0, g1 = Y.T @ Y / len(Y), Y[1:].T @ Y[:-1] / len(Y)
    scale = np.abs(v.autocovariances[0]).max()
    assert np.abs(g0 - v.autocovariances[0]).max() < 0.03 * scale
    assert np.abs(g1 - v.autocovariances[1]).max() < 0.03 * scale
    with pytest.raises(SpecificationError, match="VAR\\(1\\) only"):
        v.check()


def test_refusals() -> None:
    with pytest.raises(SpecificationError, match="not stationary"):
        aggregate_arma([1.0], [], 1.0, 4)
    with pytest.raises(SpecificationError, match="not stationary"):
        aggregate_var(np.eye(2), np.eye(2), 3)
    with pytest.raises(SpecificationError, match="conversion"):
        aggregate_arma([0.5], k=4, conversion="median")
    with pytest.raises(SpecificationError, match="weights"):
        aggregate_arma([0.5], k=4, weights=[1, 1])
    with pytest.raises(SpecificationError, match="positive whole"):
        aggregate_arma([0.5], k=0)


def test_var_summary_and_provenance() -> None:
    v = aggregate_var([[0.5, 0.1], [0.0, 0.3]], np.eye(2), k=3)
    text = str(v.summary())
    assert "VARMA(1, 1)" in text and "Variance y1" in text
    assert v.provenance.spec["A"] == [[[0.5, 0.1], [0.0, 0.3]]] and v.provenance.method["k"] == 3
    v2 = aggregate_var([np.eye(2) * 0.4, np.eye(2) * 0.1], np.eye(2), k=3)
    assert "projection" in str(v2.summary())
    a = aggregate_arma(ar=[0.8], k=4)
    assert a.provenance.spec["ar"] == [0.8]
    assert a.autocovariance_frame()["autocovariance"].iloc[0] == pytest.approx(a.autocovariances[0])
