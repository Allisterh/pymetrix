"""Spatial econometrics, checked independently: k-nearest-neighbour weights equal to libpysal's; the spatial lag and
error models' estimates, standard errors and log likelihoods equal to spreg's ML_Lag and ML_Error; Moran's I of the
residuals and the four LM tests equal to spreg's OLS diagnostics; and, without spreg, the lag model's log likelihood
by hand (with the log-determinant from numpy) and a simulated rho recovered."""

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, knn_weights, spatial_diagnostics, spatial_regression
from pymetrix.errors import SpecificationError


@pytest.fixture(scope="module")
def spatial():
    rng = np.random.default_rng(0)
    n = 200
    xy = rng.uniform(0, 10, (n, 2))
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    base = Dataset.from_frame(pd.DataFrame({"id": range(n), "lon": xy[:, 0], "lat": xy[:, 1]}), entity="id")
    W = knn_weights(base, ["lon", "lat"], k=5)
    Wr = W / W.sum(axis=1, keepdims=True)
    y = np.linalg.solve(np.eye(n) - 0.5 * Wr, 1 + 2 * x1 - x2 + rng.normal(size=n))
    data = Dataset.from_frame(pd.DataFrame({"id": range(n), "y": y, "x1": x1, "x2": x2, "lon": xy[:, 0], "lat": xy[:, 1]}), entity="id")
    return data, W, Wr, xy, y, np.column_stack([x1, x2])


@pytest.mark.reference("spatial_regression", ref="hand likelihood", what="log likelihood", tol="1e-10")
def test_the_lag_likelihood_by_hand(spatial):
    data, W, Wr, _, y, X = spatial
    fit = spatial_regression(data, "y", ["x1", "x2"], W, "lag")
    b, rho = fit.params[:3], fit.params[3]
    n = len(y)
    e = y - rho * Wr @ y - np.column_stack([np.ones(n), X]) @ b
    s2 = e @ e / n
    ll = -n / 2 * (np.log(2 * np.pi * s2) + 1) + np.linalg.slogdet(np.eye(n) - rho * Wr)[1]
    assert fit.loglike == pytest.approx(ll, rel=1e-10) and rho == pytest.approx(0.5, abs=3 * fit.se[3])
    with pytest.raises(SpecificationError, match="model"):
        spatial_regression(data, "y", ["x1"], W, "durbin")
    with pytest.raises(SpecificationError, match="200 x 200"):
        spatial_regression(data, "y", ["x1"], W[:10, :10])


@pytest.mark.parametrize("model", ["lag", "error"])
@pytest.mark.reference("spatial_regression", ref="spreg ML_Lag, ML_Error",
                       what="coefficients, standard errors, log likelihood", tol="1e-6")
def test_against_spreg(spatial, model):
    spreg = pytest.importorskip("spreg")
    libpysal = pytest.importorskip("libpysal")
    data, W, Wr, xy, y, X = spatial
    w = libpysal.weights.KNN(xy, k=5)
    w.transform = "r"
    assert w.full()[0] == pytest.approx(Wr, abs=1e-15)
    ref = (spreg.ML_Lag if model == "lag" else spreg.ML_Error)(y[:, None], X, w=w, method="full")
    fit = spatial_regression(data, "y", ["x1", "x2"], W, model)
    assert fit.params == pytest.approx(np.asarray(ref.betas).ravel(), abs=1e-6)
    assert fit.se == pytest.approx(np.asarray(ref.std_err).ravel(), rel=1e-5)
    assert fit.loglike == pytest.approx(float(ref.logll), rel=1e-10)


@pytest.mark.reference("spatial_diagnostics", ref="spreg diagnostics",
                       what="Moran's I and LM statistics", tol="default")
def test_diagnostics_against_spreg(spatial):
    spreg = pytest.importorskip("spreg")
    libpysal = pytest.importorskip("libpysal")
    data, W, _, xy, y, X = spatial
    w = libpysal.weights.KNN(xy, k=5)
    w.transform = "r"
    ref = spreg.OLS(y[:, None], X, w=w, spat_diag=True, moran=True)
    t = spatial_diagnostics(data, "y", ["x1", "x2"], W).to_frame().set_index("test")
    assert t.loc["Moran's I (residuals)", "statistic"] == pytest.approx(ref.moran_res[0], rel=1e-10)
    assert t.loc["Moran's I (residuals)", "z"] == pytest.approx(ref.moran_res[1], rel=1e-8)
    for name, value in [("LM lag", ref.lm_lag), ("robust LM lag", ref.rlm_lag), ("LM error", ref.lm_error), ("robust LM error", ref.rlm_error)]:
        assert t.loc[name, "statistic"] == pytest.approx(value[0], rel=1e-8)


# Without spreg (not installed in most test runs): Moran's I against Cliff and Ord's moments, the LM tests against
# their identities, the error model's likelihood by hand, and the inputs refused.

def _small(seed=1, n=60, lam=0.0, rho=0.0):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, 10, (n, 2))
    x1 = rng.normal(size=n)
    base = Dataset.from_frame(pd.DataFrame({"id": range(n), "lon": xy[:, 0], "lat": xy[:, 1]}), entity="id")
    W = knn_weights(base, ["lon", "lat"], k=4)
    Wr = W / W.sum(axis=1, keepdims=True)
    u = np.linalg.solve(np.eye(n) - lam * Wr, rng.normal(size=n))
    y = np.linalg.solve(np.eye(n) - rho * Wr, 1 + 2 * x1 + u)
    data = Dataset.from_frame(pd.DataFrame({"id": range(n), "y": y, "x1": x1}), entity="id")
    return data, W, Wr, y, x1


def test_knn_weights_by_hand():
    frame = pd.DataFrame({"id": range(4), "x": [0.0, 1.0, 3.0, 7.0], "y": [0.0] * 4})
    W = knn_weights(Dataset.from_frame(frame, entity="id"), ["x", "y"], k=1)
    # each point's nearest: 0 -> 1, 1 -> 0, 2 -> 1, 3 -> 2
    np.testing.assert_array_equal(W, [[0, 1, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]])
    assert knn_weights(Dataset.from_frame(frame, entity="id"), ["x", "y"], k=3).sum(axis=1).tolist() == [3, 3, 3, 3]


def test_morans_i_with_a_constant_alone_has_cliff_and_ords_moments():
    data, W, Wr, y, _ = _small()
    n = len(y)
    t = spatial_diagnostics(data, "y", [], W).to_frame().set_index("test")
    e = y - y.mean()
    I = e @ Wr @ e / (e @ e)  # S0 = n for row-standardised weights
    S0 = Wr.sum()
    S1 = 0.5 * ((Wr + Wr.T) ** 2).sum()
    S2 = ((Wr.sum(axis=1) + Wr.sum(axis=0)) ** 2).sum()
    EI = -1 / (n - 1)
    VI = (n**2 * S1 - n * S2 + 3 * S0**2) / ((n**2 - 1) * S0**2) - EI**2  # under normality (Cliff and Ord 1981)
    assert t.loc["Moran's I (residuals)", "statistic"] == pytest.approx(I, rel=1e-12)
    assert t.loc["Moran's I (residuals)", "z"] == pytest.approx((I - EI) / np.sqrt(VI), rel=1e-10)
    # the LM error test is (n I)^2 / tr(W'W + W W) when the weights are row-standardised
    T = np.trace(Wr.T @ Wr + Wr @ Wr)
    assert t.loc["LM error", "statistic"] == pytest.approx((n * I) ** 2 / T, rel=1e-10)
    from scipy import stats

    # with a constant alone, e'Wy = e'We: the two LM tests agree, and their robust forms are 0/0, not defined
    assert t.loc["LM lag", "statistic"] == pytest.approx(t.loc["LM error", "statistic"], rel=1e-10)
    assert t.loc["LM lag", "p-value"] == pytest.approx(stats.chi2.sf(t.loc["LM lag", "statistic"], 1), rel=1e-12)
    assert t.loc[["robust LM lag", "robust LM error"], ["statistic", "p-value"]].isna().all().all()
    assert t.loc["Moran's I (residuals)", "p-value"] == pytest.approx(2 * stats.norm.sf(abs(t.loc["Moran's I (residuals)", "z"])))


def test_diagnostics_find_a_spatial_error():
    data, W, *_ = _small(seed=3, n=150, lam=0.7)
    t = spatial_diagnostics(data, "y", "x1", W).to_frame().set_index("test")  # one regressor given as a string
    assert t.loc["Moran's I (residuals)", "p-value"] < 0.01 and t.loc["LM error", "p-value"] < 0.01
    assert t.loc["robust LM error", "statistic"] > t.loc["robust LM lag", "statistic"]
    from scipy import stats

    for name in ("LM lag", "robust LM lag", "LM error", "robust LM error"):
        stat = t.loc[name, "statistic"]
        assert stat >= 0 and t.loc[name, "p-value"] == pytest.approx(stats.chi2.sf(stat, 1), rel=1e-12)


@pytest.mark.reference("spatial_regression", ref="hand likelihood", what="error model's log likelihood", tol="1e-10")
def test_the_error_likelihood_by_hand_and_lambda_recovered():
    data, W, Wr, y, x1 = _small(seed=5, n=150, lam=0.6)
    n = len(y)
    fit = spatial_regression(data, "y", ["x1"], W, "error")
    X = np.column_stack([np.ones(n), x1])

    def loglike(lam):
        B = np.eye(n) - lam * Wr
        b = np.linalg.lstsq(B @ X, B @ y, rcond=None)[0]  # GLS given lambda
        e = B @ (y - X @ b)
        s2 = e @ e / n
        return -n / 2 * (np.log(2 * np.pi * s2) + 1) + np.linalg.slogdet(B)[1], b, s2, e

    lam = fit.params[-1]
    ll, b, s2, e = loglike(lam)
    assert fit.names == ("const", "x1", "lambda") and fit.model == "error" and fit.nobs == n
    assert fit.loglike == pytest.approx(ll, rel=1e-10) and fit.sigma2 == pytest.approx(s2, rel=1e-10)
    np.testing.assert_allclose(fit.params[:2], b, rtol=1e-10)
    np.testing.assert_allclose(fit.resid, e, rtol=1e-8, atol=1e-12)
    assert loglike(lam - 0.01)[0] < ll and loglike(lam + 0.01)[0] < ll  # a maximum
    assert lam == pytest.approx(0.6, abs=3 * fit.se[-1]) and fit.params[1] == pytest.approx(2, abs=3 * fit.se[1])


def test_the_summary_and_frame():
    data, W, *_ = _small(rho=0.4)
    fit = spatial_regression(data, "y", "x1", W)
    table = fit.summary()
    frame = table.to_frame()
    np.testing.assert_allclose(frame["estimate"], fit.params)
    np.testing.assert_allclose(frame["std err"], np.sqrt(np.diag(fit.cov)))
    from scipy import stats

    np.testing.assert_allclose(frame["p-value"], 2 * stats.norm.sf(np.abs(fit.params / fit.se)))
    aic = -2 * fit.loglike + 2 * 4  # const, x1, rho and sigma^2
    assert f"Akaike info criterion: {aic:.4f}" in table.notes and table.title == "Spatial lag (SAR): y"
    assert list(fit.to_frame().index) == ["const", "x1", "rho"] and list(fit.to_frame().columns) == ["estimate", "se"]
    assert repr(fit) == f"<SpatialModel lag y: rho = {fit.params[-1]:.4f}>"
    assert spatial_regression(data, "y", "x1", W, "error").summary().title == "Spatial error (SEM): y"


def test_unstandardised_weights_are_used_as_given():
    data, W, Wr, *_ = _small()
    raw = spatial_diagnostics(data, "y", ["x1"], W, row_standardise=False).to_frame().set_index("test")
    std = spatial_diagnostics(data, "y", ["x1"], Wr, row_standardise=False).to_frame().set_index("test")
    # Moran's I is scale-free in W: binary k-nearest weights with k = 4 everywhere give the same I as W / 4
    assert raw.loc["Moran's I (residuals)", "statistic"] == pytest.approx(std.loc["Moran's I (residuals)", "statistic"], rel=1e-12)
    assert "row-standardised" not in spatial_diagnostics(data, "y", ["x1"], W, row_standardise=False).notes[0]


def test_inputs_refused():
    data, W, *_ = _small()
    n = W.shape[0]
    with pytest.raises(SpecificationError, match="k must be between 1"):
        knn_weights(data, ["x1", "y"], k=n)
    with pytest.raises(SpecificationError, match="k must be between 1"):
        knn_weights(data, ["x1", "y"], k=0)
    looped = W.copy()
    looped[0, 0] = 1
    with pytest.raises(SpecificationError, match="diagonal must be zero"):
        spatial_diagnostics(data, "y", ["x1"], looped)
    alone = W.copy()
    alone[0] = 0
    with pytest.raises(SpecificationError, match="has no neighbours"):
        spatial_regression(data, "y", ["x1"], alone)
    with pytest.raises(SpecificationError, match="z, q are not series"):
        spatial_diagnostics(data, "y", ["z", "q"], W)
    gappy = Dataset.from_frame(data.frame.reset_index().assign(x1=lambda f: f["x1"].where(f.index != 3)), entity="id")
    with pytest.raises(SpecificationError, match="need complete data"):
        spatial_regression(gappy, "y", ["x1"], W)
    with pytest.raises(SpecificationError, match="60 x 60"):
        spatial_diagnostics(data, "y", ["x1"], pd.DataFrame(W[:5, :5]))
