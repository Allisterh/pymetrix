"""Murphy and Topel's standard errors (pymetrix.murphy_topel), against the stacked two-step sandwich.

The two steps solve the first model's score equations and then the second's, so together they are one M-estimator,
whose sandwich covariance A^-1 B A^-T (A the Jacobian of the stacked mean scores, here by numerical differentiation;
B their outer product) is the textbook alternative to Murphy and Topel's formula (Newey and McFadden 1994, section
6). The two use different estimates of the same matrices, so they agree to sampling error, which on 20,000
simulated observations is a percent or two. Greene's printed example is in tests/test_replication_greene_count.py.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import pymetrix as pmx
from pymetrix.errors import SpecificationError


def _data(n=20_000, seed=7):
    rng = np.random.default_rng(seed)
    x, w, u = rng.normal(size=(3, n))
    count = rng.poisson(np.exp(0.2 + 0.5 * x))
    level = 1 + x + rng.normal(size=n)
    index = -0.5 + 0.8 * w + 0.6 * np.exp(0.2 + 0.5 * x) + 0.3 * u
    frame = pd.DataFrame({"obs": np.arange(n), "x": x, "w": w, "count": count, "level": level,
                          "binary": (index + rng.logistic(size=n) > 0).astype(float),
                          "outcome": (0.5 * w - 0.7 * (level - 1 - x) + rng.normal(size=n) > 0).astype(float)})
    return pmx.Dataset.from_frame(frame, entity="obs"), frame


def _stacked(frame, first, second, generated, link1, link2):
    """The second model's covariance from the stacked scores of both, the Jacobian taken numerically."""
    X1 = np.column_stack([np.ones(len(frame)), frame["x"]])
    y1, y2 = frame[first].to_numpy(), frame[second].to_numpy()
    k1 = X1.shape[1]

    def scores(theta):
        b1, b2 = theta[:k1], theta[k1:]
        eta1 = X1 @ b1
        mean1 = np.exp(eta1) if link1 == "poisson" else eta1
        g1 = ((y1 - mean1) if link1 == "poisson" else (y1 - eta1))[:, None] * X1
        regressor = mean1 if generated == "mean" else y1 - eta1
        Z = np.column_stack([np.ones(len(frame)), frame["w"], regressor])
        eta2 = Z @ b2
        if link2 == "logit":
            d2 = y2 - 1 / (1 + np.exp(-eta2))
        else:
            p = np.clip(stats.norm.cdf(eta2), 1e-300, 1 - 1e-16)
            d2 = stats.norm.pdf(eta2) * (y2 - p) / (p * (1 - p))
        return np.column_stack([g1, d2[:, None] * Z])

    return scores


def _sandwich(scores, theta, k1):
    n = len(scores(theta))
    A = np.empty((len(theta), len(theta)))
    for j in range(len(theta)):
        step = 1e-6 * max(1.0, abs(theta[j]))
        up, down = theta.copy(), theta.copy()
        up[j] += step
        down[j] -= step
        A[:, j] = (scores(up).mean(0) - scores(down).mean(0)) / (2 * step)
    s = scores(theta)
    B = s.T @ s / n
    Ai = np.linalg.inv(A)
    return (Ai @ B @ Ai.T / n)[k1:, k1:]


def test_a_poisson_mean_in_a_logit_against_the_stacked_sandwich():
    data, frame = _data()
    first = pmx.Equation("count ~ x", family=pmx.Poisson()).fit(data, method=pmx.ML())
    data = data.with_series(lam=first.fitted)
    second = pmx.Equation("binary ~ w + lam", family=pmx.Logit()).fit(data, method=pmx.ML())
    corrected = pmx.murphy_topel(first, second, generated="lam")
    assert np.array_equal(corrected.params.values, second.params.values)
    theta = np.r_[first.params.values, second.params.values]
    expected = np.sqrt(np.diag(_sandwich(_stacked(frame, "count", "binary", "mean", "poisson", "logit"), theta, 2)))
    np.testing.assert_allclose(corrected.params.se, expected, rtol=0.03)
    assert corrected.params.se[2] > second.params.se[2]  # the generated regressor's error was understated
    assert "Murphy-Topel standard errors (lam is the fitted values of Poisson: count ~ x)" in str(corrected.summary())
    assert corrected.extra["murphy_topel"]["uncorrected_se"] == pytest.approx(list(second.params.se))


def test_a_least_squares_residual_in_a_probit_against_the_stacked_sandwich():
    """A control function: the first stage's residual as a regressor (of="resid")."""
    data, frame = _data()
    first = pmx.Equation("level ~ x").fit(data, method=pmx.OLS())
    data = data.with_series(v=first.resid)
    second = pmx.Equation("outcome ~ w + v", family=pmx.Probit()).fit(data, method=pmx.ML())
    corrected = pmx.murphy_topel(first, second, generated="v", of="resid")
    theta = np.r_[first.params.values, second.params.values]
    expected = np.sqrt(np.diag(_sandwich(_stacked(frame, "level", "outcome", "resid", "ols", "probit"), theta, 2)))
    np.testing.assert_allclose(corrected.params.se, expected, rtol=0.03)


def test_the_index_and_opg_standard_errors():
    """of="index" takes x'b; fits with opg standard errors (BHHH) are accepted, and the correction moves them."""
    data, _ = _data(n=3000)
    first = pmx.Equation("count ~ x", family=pmx.Poisson()).fit(data, method=pmx.ML(cov="opg"))
    data = data.with_series(eta=np.log(first.fitted))
    second = pmx.Equation("binary ~ w + eta", family=pmx.Logit()).fit(data, method=pmx.ML(cov="opg"))
    corrected = pmx.murphy_topel(first, second, generated="eta", of="index")
    assert np.all(np.isfinite(corrected.params.se)) and corrected.params.se[2] > second.params.se[2]


def test_refusals():
    data, _ = _data(n=2000)
    first = pmx.Equation("count ~ x", family=pmx.Poisson()).fit(data, method=pmx.ML())
    data = data.with_series(lam=first.fitted, wrong=first.fitted + np.random.default_rng(1).normal(size=2000))
    second = pmx.Equation("binary ~ w + lam + wrong", family=pmx.Logit()).fit(data, method=pmx.ML())
    with pytest.raises(SpecificationError, match="is not a regressor"):
        pmx.murphy_topel(first, second, generated="nothing")
    with pytest.raises(SpecificationError, match="is not the first fit's fitted values"):
        pmx.murphy_topel(first, second, generated="wrong")
    with pytest.raises(SpecificationError, match="of is"):
        pmx.murphy_topel(first, second, generated="lam", of="fitted")
    robust = pmx.Equation("binary ~ w + lam", family=pmx.Logit()).fit(data, method=pmx.ML(cov="white"))
    with pytest.raises(SpecificationError, match="classic or opg"):
        pmx.murphy_topel(first, robust, generated="lam")
    fewer = pmx.Equation("binary ~ w + lam", family=pmx.Logit()).fit(data, where="x > -1", method=pmx.ML())
    with pytest.raises(SpecificationError, match="same observations"):
        pmx.murphy_topel(first, fewer, generated="lam")
