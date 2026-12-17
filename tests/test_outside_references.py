"""Estimators whose only checks were against pymetrix itself (or a hand calculation), checked against a library that
implements the same thing: statsmodels and scikit-learn (the latter skipped without the ``[ml]`` extra).

- ``ols`` (the array interface): statsmodels OLS and WLS with each covariance (classic, HC0 to HC3, Newey-West with and
  without the small-sample correction, one- and two-way clusters) and the fit statistics.
- ``quantile_process``: statsmodels QuantReg at each quantile and OLS beside them; the plotted band is the estimate
  plus and minus the normal quantile times QuantReg's standard error (``params.interval`` uses the normal, as for every
  estimator, where statsmodels' ``conf_int`` uses Student's t).
- ``kmeans_k``: scikit-learn KMeans and silhouette_score on the standardised data. pymetrix standardises with the sample
  standard deviation (n - 1), scikit-learn's StandardScaler with n, so its sums of squares are n / (n - 1) times
  ours on the same partition; the silhouette, a ratio of distances, is the same.
- ``PCA``: scikit-learn PCA (eigenvalues, shares, loadings and scores, up to each component's sign).
- ``TargetedPredictors`` with a bridge equation: the indicators kept by statsmodels OLS t-tests (Bai and Ng's hard
  thresholding), then statsmodels OLS of the target on the kept indicators' quarterly averages.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import pymetrix as pm

sm = pytest.importorskip("statsmodels.api")


def _regression(n=80, seed=3):
    rng = np.random.default_rng(seed)
    index = pd.period_range("2000Q1", periods=n, freq="Q", name="time")
    X = pd.DataFrame(rng.normal(size=(n, 2)), columns=["x1", "x2"], index=index)
    e = np.convolve(rng.normal(size=n + 2), [1.0, 0.6, 0.3], "valid") * (1 + np.abs(X["x1"].to_numpy()))
    y = pd.Series(1 + X.to_numpy() @ [0.5, -0.3] + e, index=index, name="y")
    groups = pd.DataFrame({"g": np.repeat(np.arange(n // 5), 5), "h": np.tile(np.arange(4), n // 4)}, index=index)
    return y, X, groups


@pytest.mark.reference("ols", ref="statsmodels OLS and WLS (cov_type nonrobust, HC0-HC3, HAC with and without use_correction, "
                       "cluster one- and two-way)", what="coefficients, standard errors, R-squared, log likelihood, "
                       "information criteria", tol="1e-10")
def test_ols_on_arrays_is_statsmodels():
    y, X, groups = _regression()
    Xc = sm.add_constant(X)
    cases = [("classic", {}, {}), ("hc0", {}, {"cov_type": "HC0"}), ("white", {}, {"cov_type": "HC1"}),
             ("hc2", {}, {"cov_type": "HC2"}), ("hc3", {}, {"cov_type": "HC3"}),
             ("hac", {"hac_lags": 4}, {"cov_type": "HAC", "cov_kwds": {"maxlags": 4, "use_correction": True}}),
             ("hac", {"hac_lags": 3, "hac_correction": False}, {"cov_type": "HAC", "cov_kwds": {"maxlags": 3, "use_correction": False}}),
             (pm.Cluster("g"), {"clusters": groups["g"]}, {"cov_type": "cluster", "cov_kwds": {"groups": groups["g"].to_numpy()}}),
             (pm.Cluster("g", "h"), {"clusters": groups}, {"cov_type": "cluster", "cov_kwds": {"groups": groups.to_numpy()}})]
    for cov, ours, theirs in cases:
        fit = pm.ols(y, X, cov=cov, **ours)
        ref = sm.OLS(y, Xc).fit(**theirs)
        np.testing.assert_allclose(fit.params.values, ref.params.to_numpy(), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(fit.params.se, ref.bse.to_numpy(), rtol=1e-10, err_msg=str(cov))
    ref = sm.OLS(y, Xc).fit()
    for key, value in {"r2": ref.rsquared, "r2_adj": ref.rsquared_adj, "ssr": ref.ssr, "loglike": ref.llf, "aic": ref.aic,
                       "bic": ref.bic, "df_resid": ref.df_resid}.items():
        assert fit.stats[key] == pytest.approx(value, rel=1e-10), key
    weights = pd.Series(np.linspace(0.5, 2.0, len(y)), index=y.index)
    wfit = pm.ols(y, X, weights=weights, cov="white")
    wref = sm.WLS(y, Xc, weights=weights).fit(cov_type="HC1")
    np.testing.assert_allclose(wfit.params.values, wref.params.to_numpy(), rtol=1e-10)
    np.testing.assert_allclose(wfit.params.se, wref.bse.to_numpy(), rtol=1e-10)


@pytest.mark.reference("quantile_process", ref="statsmodels QuantReg at each quantile, OLS",
                       what="coefficients and standard errors at each quantile, OLS line, the plotted band", tol="1e-7")
def test_the_quantile_process_is_quantreg_at_each_quantile():
    from scipy import stats
    from statsmodels.regression.quantile_regression import QuantReg

    rng = np.random.default_rng(0)
    n = 300
    x = rng.uniform(0, 2, n)
    y = 1 + 2 * x + (0.5 + x) * rng.normal(size=n)
    data = pm.Dataset.from_frame(pd.DataFrame({"i": range(n), "x": x, "y": y}), entity="i")
    quantiles = (0.1, 0.25, 0.5, 0.75, 0.9)
    process = pm.quantile_process(pm.Equation("y ~ x"), data, quantiles=quantiles, vcov="robust", alpha=0.1)
    X = sm.add_constant(x)
    z = stats.norm.ppf(0.95)
    est, se = [], []
    for q in quantiles:
        ref = QuantReg(y, X).fit(q=q, vcov="robust")
        np.testing.assert_allclose(process.fits[q].params.values, ref.params, rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(process.fits[q].params.se, ref.bse, rtol=1e-7)
        est.append(ref.params[1])
        se.append(ref.bse[1])
    np.testing.assert_allclose(process.ols.params.values, sm.OLS(y, X).fit().params, rtol=1e-10)
    table = process.table().to_frame()
    np.testing.assert_allclose(table["x"].to_numpy(dtype=float), [*est, sm.OLS(y, X).fit().params[1]], rtol=1e-7)
    pytest.importorskip("matplotlib")
    band = process.plot().panels[1].layers[0]
    np.testing.assert_allclose(band.lower.to_numpy(), np.array(est) - z * np.array(se), rtol=1e-7)
    np.testing.assert_allclose(band.upper.to_numpy(), np.array(est) + z * np.array(se), rtol=1e-7)


def _separated(seed=1, n=150):
    rng = np.random.default_rng(seed)
    centres = np.array([[0.0, 0.0, 0.0], [5.0, 5.0, 0.0], [0.0, 6.0, 6.0]])
    X = centres[rng.integers(0, 3, n)] + 0.5 * rng.standard_normal((n, 3))
    index = pd.period_range("2000-01", periods=n, freq="M", name="time")
    return pd.DataFrame(X, index=index, columns=["a", "b", "c"])


@pytest.mark.reference("kmeans_k", ref="scikit-learn KMeans (n_init=20) and silhouette_score on the data standardised",
                       what="within-cluster sums of squares (times n / (n - 1), scikit-learn's StandardScaler), mean "
                       "silhouettes, the best k", tol="1e-10")
def test_choosing_k_matches_scikit_learn():
    pytest.importorskip("sklearn")
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    frame = _separated()
    n = len(frame)
    choice = pm.kmeans_k(frame, ["a", "b", "c"], k=(2, 3, 4), seed=0)
    Z = StandardScaler().fit_transform(frame.to_numpy())  # divides by the standard deviation with n
    for k in (2, 3, 4):
        sk = KMeans(k, n_init=20, random_state=0).fit(Z)
        assert choice.table_frame.loc[k, "within SS"] * n / (n - 1) == pytest.approx(sk.inertia_, rel=1e-10)
        labels = choice.fits[k].labels.to_numpy()
        assert choice.table_frame.loc[k, "silhouette"] == pytest.approx(silhouette_score(Z, labels), rel=1e-10)
        assert choice.table_frame.loc[k, "silhouette"] == pytest.approx(silhouette_score(Z, sk.labels_), rel=1e-10)
    assert choice.best == 3


@pytest.mark.reference("PCA", ref="scikit-learn PCA", what="eigenvalues, explained shares, loadings and scores (up to sign), "
                       "standardised and not", tol="1e-10")
def test_principal_components_are_scikit_learns():
    pytest.importorskip("sklearn")
    from sklearn.decomposition import PCA as SkPCA

    rng = np.random.default_rng(4)
    n = 120
    index = pd.period_range("2000-01", periods=n, freq="M", name="time")
    f = rng.normal(size=n)
    frame = pd.DataFrame({c: (i + 1) * f * (0.5 + 0.3 * i) + rng.normal(size=n) * (1 + i) for i, c in enumerate("abcd")},
                         index=index)
    data = pm.as_dataset(frame)
    for standardize in (True, False):
        pca = pm.PCA(list("abcd"), n=2, standardize=standardize).fit(data)
        Z = (frame - frame.mean()) / (frame.std(ddof=1) if standardize else 1.0)
        sk = SkPCA().fit(Z.to_numpy())
        np.testing.assert_allclose(pca.eigenvalues.to_numpy(), sk.explained_variance_, rtol=1e-10)
        np.testing.assert_allclose(pca.explained.to_numpy(), sk.explained_variance_ratio_, rtol=1e-10)
        scores = sk.transform(Z.to_numpy())[:, :2]
        for j in range(2):
            sign = np.sign(pca.loadings.iloc[:, j].to_numpy() @ sk.components_[j])
            np.testing.assert_allclose(pca.loadings.iloc[:, j].to_numpy(), sign * sk.components_[j], atol=1e-10)
            np.testing.assert_allclose(pca.scores.iloc[:, j].to_numpy(), sign * scores[:, j], atol=1e-10)


@pytest.mark.reference("TargetedPredictors", ref="statsmodels OLS: the t-tests of hard thresholding, then the bridge "
                       "regression on the kept indicators' quarterly averages", what="indicators kept, coefficients and "
                       "standard errors", tol="1e-10")
def test_targeted_predictors_with_a_bridge_are_statsmodels_ols():
    from pymetrix.nowcast_targeted import TargetedPredictors

    quarterly = pm.Dataset.example("sample_macro").with_series(gy="400*dlog(y)")
    monthly = pm.Dataset.example("sample_monthly").with_series(gr="1200*dlog(retail)", gip="1200*dlog(ip)",
                                                                gemp="1200*dlog(emp)")
    rng = np.random.default_rng(11)
    monthly = monthly.with_series(**{f"n{k}": pd.Series(rng.normal(size=len(monthly.frame)), index=monthly.frame.index)
                                     for k in (1, 2)})
    candidates = ("gr", "gip", "gemp", "pmi", "n1", "n2")
    fit = TargetedPredictors("gy", candidates, model="bridge", threshold=1.65).fit(quarterly, monthly)
    m = monthly.frame[list(candidates)]
    quarter = m.index.asfreq("Q")
    means = m.groupby(quarter).mean().where(m.groupby(quarter).count() == 3)  # complete quarters only
    y = quarterly.frame["gy"]
    frame = pd.concat([y, y.shift(1).rename("l1"), means], axis=1).dropna()
    kept = [c for c in candidates if abs(sm.OLS(frame["gy"], sm.add_constant(frame[["l1", c]])).fit().tvalues[c]) > 1.65]
    assert list(fit.kept) == kept and "n1" not in kept
    bridge = pd.concat([y, means[kept]], axis=1).dropna()
    ref = sm.OLS(bridge["gy"], sm.add_constant(bridge[kept])).fit()
    assert list(fit.model.params.names) == ["const", *kept]
    np.testing.assert_allclose(fit.model.params.values, ref.params.to_numpy(), rtol=1e-10)
    np.testing.assert_allclose(fit.model.params.se, ref.bse.to_numpy(), rtol=1e-10)
