"""Estimators whose only checks were against pymetrix itself (or a hand calculation), checked against a library that
implements the same thing: statsmodels and scikit-learn (the latter skipped without the ``[ml]`` extra).

- ``ols`` (the array interface): statsmodels OLS and WLS with each covariance (classic, HC0 to HC3, Newey-West with and
  without the small-sample correction, one- and two-way clusters) and the fit statistics.
- ``quantile_process``: statsmodels QuantReg at each quantile and OLS beside them; the plotted band is the estimate
  plus and minus the normal quantile times QuantReg's standard error (``params.interval`` uses Student's t, as the
  summary's p-values and statsmodels' ``conf_int``: tests/test_interval_critical_values.py).
- ``kmeans_k``: scikit-learn KMeans and silhouette_score on the standardised data. pymetrix standardises with the sample
  standard deviation (n - 1), scikit-learn's StandardScaler with n, so its sums of squares are n / (n - 1) times
  ours on the same partition; the silhouette, a ratio of distances, is the same.
- ``PCA``: scikit-learn PCA (eigenvalues, shares, loadings and scores, up to each component's sign).
- ``TargetedPredictors`` with a bridge equation: the indicators kept by statsmodels OLS t-tests (Bai and Ng's hard
  thresholding), then statsmodels OLS of the target on the kept indicators' quarterly averages.
- ``predictive_margins`` after a logit and a probit: statsmodels' ``get_prediction(average=True)`` on the design with
  the profile's values set (the delta method with the covariates held fixed, as Stata's ``margins``), and at the means.
- ``binary_scores`` and ``classification_table``: scikit-learn's ``brier_score_loss``, ``log_loss``, ``roc_auc_score``
  (with ties), ``confusion_matrix`` and the scores built on it, an event forecast at or above the threshold.
- ``cumulative_incidence``: lifelines' AalenJohansenFitter, its output recorded (lifelines is not a dependency).
- ``specification_grid``: each equation cell against statsmodels OLS (and its Breusch-Godfrey p-value, on the cells with
  a constant), each VAR cell's orthogonalised response and BIC against statsmodels' VAR.
- ``rdd``: rdrobust's conventional estimate at the same bandwidth, recorded; the standard error is HC1 of the pooled
  regression, rdrobust's HC0 times sqrt(n / (n - 4)).
- ``event_study``: linearmodels' PanelOLS with entity and time effects on the same binned leads and lags, clustered by
  entity (with linearmodels' ``group_debias``).
- ``staggered_did``: csdid and drdid (Python ports of R's did and DRDID), recorded: Callaway and Sant'Anna's
  post-adoption group-time effects and their aggregates.
- ``choice_margins`` after a conditional logit with only case variables, which is a multinomial logit: statsmodels
  MNLogit's ``get_margeff`` and ``predict``.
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


@pytest.mark.reference("predictive_margins", ref="statsmodels Logit and Probit get_prediction(average=True, which='mean')",
                       what="margins at profiles and at the means, delta-method standard errors", tol="1e-10 (s.e. 1e-8)")
@pytest.mark.filterwarnings("ignore")
def test_predictive_margins_are_statsmodels_average_predictions():
    data = pm.Dataset.example("mroz")
    for family, model in ((pm.Logit(), sm.Logit), (pm.Probit(), sm.Probit)):
        fit = pm.Equation("inlf ~ educ + exper + age + kidslt6 + city", family=family).fit(data, method=pm.ML())
        X = fit.design.copy()
        y = data.frame["inlf"].reindex(X.index)
        ref = model(y, X).fit(disp=False)
        np.testing.assert_allclose(fit.params.values, ref.params.to_numpy(), rtol=1e-6)
        table = pm.predictive_margins(fit, at={"kidslt6": [0, 1, 2]})
        rows = dict(zip(table.index, table.rows))
        for k in (0, 1, 2):
            Xk = X.copy()
            Xk["kidslt6"] = k
            pred = ref.get_prediction(Xk, average=True, which="mean")
            assert rows[f"kidslt6={k}"][0] == pytest.approx(float(np.squeeze(pred.predicted)), rel=1e-10)
            assert rows[f"kidslt6={k}"][1] == pytest.approx(float(np.squeeze(pred.se)), rel=1e-8)
        at_means = pm.predictive_margins(fit, at="mean")
        pred = ref.get_prediction(X.mean().to_frame().T, which="mean")
        assert at_means.rows[0][0] == pytest.approx(float(np.squeeze(pred.predicted)), rel=1e-10)
        assert at_means.rows[0][1] == pytest.approx(float(np.squeeze(pred.se)), rel=1e-8)
    # terms built from a variable (a square, a product) rebuilt from the profile's value, as a formula's are
    import statsmodels.formula.api as smf

    fit = pm.Equation("inlf ~ educ + exper + exper^2 + educ*kidslt6", family=pm.Logit()).fit(data, method=pm.ML())
    ref = smf.logit("inlf ~ educ + exper + I(exper**2) + educ:kidslt6", data=data.frame).fit(disp=False, tol=1e-12)
    for name, values in (("exper", [5, 15]), ("kidslt6", [0, 2])):
        table = pm.predictive_margins(fit, at={name: values}, data=data)
        rows = dict(zip(table.index, table.rows))
        for v in values:
            pred = ref.get_prediction(data.frame.assign(**{name: v}), average=True, which="mean")
            assert rows[f"{name}={v}"][0] == pytest.approx(float(np.squeeze(pred.predicted)), rel=1e-10)
            assert rows[f"{name}={v}"][1] == pytest.approx(float(np.squeeze(pred.se)), rel=1e-8)


def _probabilities(ties=False, n=200, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.01, 0.99, n)
    if ties:
        p = np.round(p, 1).clip(0.05, 0.95)
    return pd.Series(p), pd.Series((rng.uniform(size=n) < p).astype(int))


@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.reference("binary_scores", ref="scikit-learn brier_score_loss, log_loss, roc_auc_score, recall_score",
                       what="Brier and log scores, ROC area (with ties), hit and false-alarm rates", tol="1e-12")
def test_binary_scores_are_scikit_learns(ties):
    pytest.importorskip("sklearn")
    from sklearn import metrics

    p, y = _probabilities(ties)
    frame = pm.binary_scores(p, y).to_frame()
    got = dict(zip(frame.iloc[:, 0].astype(str).str.strip(), frame["value"]))
    event = (p >= 0.5).astype(int)
    assert got["Brier score"] == pytest.approx(metrics.brier_score_loss(y, p), abs=1e-12)
    assert got["Brier score of the base rate"] == pytest.approx(metrics.brier_score_loss(y, np.full(len(y), y.mean())), abs=1e-12)
    assert got["log score"] == pytest.approx(-metrics.log_loss(y, p), abs=1e-12)
    assert got["ROC area"] == pytest.approx(metrics.roc_auc_score(y, p), abs=1e-12)
    hit, false_alarm = metrics.recall_score(y, event), 1 - metrics.recall_score(y, event, pos_label=0)
    assert got["hit rate"] == pytest.approx(hit, abs=1e-12) and got["false-alarm rate"] == pytest.approx(false_alarm, abs=1e-12)
    assert got["Kuipers score"] == pytest.approx(hit - false_alarm, abs=1e-12)


@pytest.mark.reference("classification_table", ref="scikit-learn confusion_matrix, recall, precision, f1, accuracy and "
                       "balanced_accuracy scores", what="counts and rates, signal above and below the threshold", tol="1e-12")
def test_the_classification_table_is_scikit_learns_confusion_matrix():
    pytest.importorskip("sklearn")
    from sklearn import metrics

    p, y = _probabilities()
    event = (p >= 0.5).astype(int)
    tn, fp, fn, tp = metrics.confusion_matrix(y, event).ravel()
    for table in (pm.classification_table(p, y), pm.classification_table(-p, y, threshold=-0.5, direction="below")):
        assert (table.tp, table.fp, table.fn, table.tn) == (tp, fp, fn, tn)
        for ours, theirs in ((table.hit_rate, metrics.recall_score(y, event)),
                             (table.specificity, metrics.recall_score(y, event, pos_label=0)),
                             (table.precision, metrics.precision_score(y, event)),
                             (table.npv, metrics.precision_score(y, event, pos_label=0)),
                             (table.f1, metrics.f1_score(y, event)), (table.accuracy, metrics.accuracy_score(y, event)),
                             (table.balanced_accuracy, metrics.balanced_accuracy_score(y, event))):
            assert ours == pytest.approx(theirs, abs=1e-12)
        assert table.false_alarm_rate == pytest.approx(1 - table.specificity, abs=1e-12)
        assert table.kuipers == pytest.approx(table.hit_rate - table.false_alarm_rate, abs=1e-12)


# lifelines 0.30.3, AalenJohansenFitter(calculate_variance=True).fit(_AJ_T, _AJ_CAUSE, event_of_interest=k) for k = 1, 2:
# cumulative_density_, variance_ and confidence_interval_cumulative_density_ at each distinct time (no ties, so lifelines
# does not jitter them). lifelines leaves the variance and interval missing at the last time (everyone left has failed)
# and the interval missing where the incidence is 0; those are left out.
_AJ_T = [9.84, 12.16, 6.2, 2.27, 5.02, 3.72, 4.11, 9.35, 1.03, 10.27, 6.85, 11.59, 8.86, 1.85, 2.51, 10.78, 8.0, 5.7,
        7.17, 0.58, 3.13, 11.32, 7.63, 4.56]
_AJ_CAUSE = [1, 1, 2, 0, 1, 2, 1, 1, 0, 0, 2, 0, 2, 1, 2, 1, 2, 1, 0, 2, 1, 1, 1, 0]
_AJ = {
    1: {
        "incidence": [0.0, 0.0, 0.04356060606060606, 0.04356060606060606, 0.04356060606060606, 0.08929924242424239,
         0.08929924242424239, 0.13503787878787876, 0.13503787878787876, 0.18382575757575753, 0.2326136363636363,
         0.2326136363636363, 0.2326136363636363, 0.2326136363636363, 0.28628030303030294, 0.28628030303030294,
         0.28628030303030294, 0.3399469696969696, 0.3936136363636362, 0.3936136363636362, 0.4606969696969695,
         0.5277803030303028, 0.5277803030303028, 0.6619469696969694],
        "variance": [0.0, 0.0, 0.0018147127481773651, 0.0018147127481773651, 0.0018147127481773651,
         0.0036365438766430645, 0.0036365438766430645, 0.00526580888842801, 0.00526580888842801, 0.006930289246415599,
         0.008355836680119024, 0.008355836680119024, 0.008355836680119024, 0.008355836680119024, 0.009883616784190039,
         0.009883616784190039, 0.009883616784190039, 0.011069922393311555, 0.011914753507483573, 0.011914753507483573,
         0.013165619933342552, 0.013432915099731851, 0.013432915099731851],
        "lower": [np.nan, np.nan, 0.0030986298373703635, 0.0030986298373703635, 0.0030986298373703635,
         0.015324739769495634, 0.015324739769495634, 0.033770973525104185, 0.033770973525104185, 0.057240501695727225,
         0.08432759555306454, 0.08432759555306454, 0.08432759555306454, 0.08432759555306454, 0.11586651481045743,
         0.11586651481045743, 0.11586651481045743, 0.15060390877544874, 0.18821281969696643, 0.18821281969696643,
         0.23340714859404535, 0.2855709074329515, 0.2855709074329515],
        "upper": [np.nan, np.nan, 0.1827179974691388, 0.1827179974691388, 0.1827179974691388, 0.24740649879382146,
         0.24740649879382146, 0.30630232439940625, 0.30630232439940625, 0.3668067685573572, 0.4231548776966139,
         0.4231548776966139, 0.4231548776966139, 0.4231548776966139, 0.48390772152392025, 0.48390772152392025,
         0.48390772152392025, 0.5406668477457236, 0.5942187492646751, 0.5942187492646751, 0.6617782923354201,
         0.7218900194868925, 0.7218900194868925],
    },
    2: {
        "incidence": [0.041666666666666664, 0.041666666666666664, 0.041666666666666664, 0.041666666666666664,
         0.08740530303030301, 0.08740530303030301, 0.13314393939393937, 0.13314393939393937, 0.13314393939393937,
         0.13314393939393937, 0.13314393939393937, 0.18193181818181814, 0.2307196969696969, 0.2307196969696969,
         0.2307196969696969, 0.28438636363636355, 0.3380530303030302, 0.3380530303030302, 0.3380530303030302,
         0.3380530303030302, 0.3380530303030302, 0.3380530303030302, 0.3380530303030302, 0.3380530303030302],
        "variance": [0.0016637731481481482, 0.0016637731481481482, 0.0016637731481481482, 0.0016637731481481482,
         0.0035006982366167696, 0.0035006982366167696, 0.005145057208404636, 0.005145057208404636,
         0.005145057208404636, 0.005145057208404636, 0.005145057208404636, 0.006825637790395342, 0.008267285448101881,
         0.008267285448101881, 0.008267285448101885, 0.009812775798576324, 0.011016791654101271, 0.011016791654101271,
         0.011016791654101268, 0.011016791654101268, 0.011016791654101271, 0.011016791654101271,
         0.011016791654101271],
        "lower": [0.002990092764321853, 0.002990092764321853, 0.002990092764321853, 0.002990092764321853,
         0.014986883401614491, 0.014986883401614491, 0.033240098804043654, 0.033240098804043654, 0.033240098804043654,
         0.033240098804043654, 0.033240098804043654, 0.0565320101503302, 0.083466006149639, 0.083466006149639,
         0.08346600614963896, 0.1148528056305257, 0.14945111981049575, 0.14945111981049575, 0.14945111981049575,
         0.14945111981049575, 0.14945111981049575, 0.14945111981049575, 0.14945111981049575],
        "upper": [0.17593272601087467, 0.17593272601087467, 0.17593272601087467, 0.17593272601087467,
         0.24315010428880887, 0.24315010428880887, 0.30290086335253186, 0.30290086335253186, 0.30290086335253186,
         0.30290086335253186, 0.30290086335253186, 0.3639201094181392, 0.4205930286304022, 0.4205930286304022,
         0.42059302863040227, 0.48161668685240117, 0.5385768101121942, 0.5385768101121942, 0.5385768101121942,
         0.5385768101121942, 0.5385768101121942, 0.5385768101121942, 0.5385768101121942],
    },
}


@pytest.mark.reference("cumulative_incidence", ref="lifelines 0.30.3 AalenJohansenFitter, recorded",
                       what="cumulative incidence of each cause, its delta-method variance and log(-log) interval", tol="1e-12")
def test_cumulative_incidence_is_lifelines_aalen_johansen():
    frame = pd.DataFrame({"id": range(len(_AJ_T)), "t": _AJ_T, "c": np.asarray(_AJ_CAUSE, float)})
    cif = pm.cumulative_incidence(pm.Dataset.from_frame(frame, entity=["id"]), "t", "c")
    times = np.unique(_AJ_T)
    for k, ref in _AJ.items():
        got = cif.incidence_table(k)
        at = np.searchsorted(times, got.index.get_level_values("time"))  # pymetrix lists the times with a failure
        assert np.array_equal(times[at], np.unique(np.asarray(_AJ_T)[np.asarray(_AJ_CAUSE) > 0]))
        np.testing.assert_allclose(got["incidence"], np.asarray(ref["incidence"])[at], rtol=1e-12, atol=1e-15)
        inner = at[:-1]  # lifelines leaves the last time's variance and interval missing
        np.testing.assert_allclose(got["std err"].to_numpy()[:-1] ** 2, np.asarray(ref["variance"])[inner], rtol=1e-12, atol=1e-15)
        lower, upper = np.asarray(ref["lower"])[inner], np.asarray(ref["upper"])[inner]
        known = ~np.isnan(lower)
        np.testing.assert_allclose(got["lower"].to_numpy()[:-1][known], lower[known], rtol=1e-12)
        np.testing.assert_allclose(got["upper"].to_numpy()[:-1][known], upper[known], rtol=1e-12)


@pytest.mark.reference("specification_grid", ref="statsmodels OLS and acorr_breusch_godfrey on each equation cell; statsmodels "
                       "VAR (orthogonalised impulse responses, BIC) on each lag length", what="estimate and standard error "
                       "of the quantity in each cell, Breusch-Godfrey p-values, a VAR's response and BIC", tol="1e-10")
@pytest.mark.filterwarnings("ignore")
def test_specification_grid_cells_are_statsmodels_fits():
    from statsmodels.stats.diagnostic import acorr_breusch_godfrey
    from statsmodels.tsa.api import VAR as SmVAR

    from pymetrix.sensitivity import irf

    data = pm.Dataset.example("sample_macro").derive(dy="100*dlog(y)", dc="100*dlog(c)", di="100*dlog(i)")
    frame = data.frame[["dy", "dc", "di"]]
    grid = pm.specification_grid(pm.Equation("dc ~ dc[-1] + dy").fit(data), data,
                                 vary={"lags": [0, 2], "deterministic": ["c", "n"], "controls": [(), ("di",)]}, quantity="dy")
    k = 0
    for lags in (0, 2):
        for deterministic in ("c", "n"):
            for controls in ((), ("di",)):
                X = pd.concat([frame["dy"], *[frame["dc"].shift(j).rename(f"l{j}") for j in range(1, lags + 1)],
                               *[frame[c] for c in controls]], axis=1)
                if deterministic == "c":
                    X = sm.add_constant(X)
                rows = pd.concat([frame["dc"], X], axis=1).dropna()
                ref = sm.OLS(rows["dc"], rows.drop(columns="dc")).fit()
                assert grid.estimates[k] == pytest.approx(ref.params["dy"], rel=1e-10)
                assert grid.se[k] == pytest.approx(ref.bse["dy"], rel=1e-10)
                if deterministic == "c":  # without a constant statsmodels adds one to the auxiliary regression and
                    # pymetrix does not (see BreuschGodfrey's convention)
                    p_value = acorr_breusch_godfrey(ref, nlags=4)[1]
                    assert grid.checks.loc[k + 1, "autocorrelation p"] == pytest.approx(p_value, rel=1e-10)
                k += 1
    var = pm.specification_grid(pm.VAR(["dy", "dc", "di"], lags=2).fit(data), data, vary={"lags": [1, 2, 3]},
                                quantity=irf("di", "dy", horizon=4))
    for i, lags in enumerate((1, 2, 3)):
        ref = SmVAR(frame.dropna()).fit(lags)
        assert var.estimates[i] == pytest.approx(ref.irf(4).orth_irfs[4][0, 2], rel=1e-10)
        assert var.ic.loc[i + 1, "bic"] == pytest.approx(ref.bic, rel=1e-10)


# rdrobust 2.1.2 (Python), rdrobust(y, score, c=c, h=h, kernel="triangular", p=1, vce="hc0") on Dataset.example("rd_sample"):
# the conventional estimate and standard error (coef and se, first row), and N_h, the observations each side
_RDROBUST = {(0.4, 0.0): (1.4286741841594557, 0.07708038192041514, (363, 427)),
             (0.25, 0.0): (1.455375034328, 0.09660605503993228, (224, 271)),
             (0.3, 0.1): (-0.3844036211186488, 0.09570110946377179, (294, 317))}


@pytest.mark.reference("rdd", ref="rdrobust 2.1.2 (Python), recorded: conventional estimate, triangular kernel, p=1, "
                       "vce='hc0'", what="the jump, its standard error (HC0 times sqrt(n / (n - 4))), the observations "
                       "each side", tol="1e-10")
def test_the_discontinuity_is_rdrobusts_conventional_estimate():
    data = pm.Dataset.example("rd_sample")
    for (h, c), (jump, se, (left, right)) in _RDROBUST.items():
        rd = pm.rdd(data, "y", "score", cutoff=c, bandwidth=h)
        n = left + right
        assert (rd.n_left, rd.n_right) == (left, right)
        assert rd.estimate == pytest.approx(jump, rel=1e-10)
        assert rd.se == pytest.approx(se * np.sqrt(n / (n - 4)), rel=1e-10)


@pytest.mark.reference("event_study", ref="linearmodels PanelOLS (entity and time effects, clustered by entity, group_debias)",
                       what="leads and lags and their standard errors", tol="1e-10")
def test_the_event_study_is_panelols_with_two_way_effects():
    pytest.importorskip("linearmodels")
    from linearmodels import PanelOLS

    data = pm.Dataset.example("policy_panel")
    study = pm.event_study(data, "y", "d", window=(-3, 3))
    frame = data.frame
    year = np.asarray(pd.PeriodIndex(frame.index.get_level_values("year")).year)
    position = pd.Series(year, index=frame.index)
    first = position.where(frame["d"] == 1).groupby(level="state").transform("min")  # each state's first treated year
    relative = (position - first).clip(-3, 3)  # periods beyond the window gathered at its ends
    leads_lags = (-3, -2, 0, 1, 2, 3)  # -1 the reference
    X = pd.DataFrame({f"r{r}": ((relative == r) & first.notna()).astype(float).to_numpy() for r in leads_lags},
                     index=pd.MultiIndex.from_arrays([frame.index.get_level_values("state"), year]))
    y = pd.Series(frame["y"].to_numpy(), index=X.index)
    ref = PanelOLS(y, X, entity_effects=True, time_effects=True).fit(cov_type="clustered", cluster_entity=True,
                                                                     group_debias=True)
    names = list(study.fit.params.names)
    assert names[:6] == ["rel_m3", "rel_m2", "rel_0", "rel_1", "rel_2", "rel_3"]
    np.testing.assert_allclose(study.fit.params.values[:6], ref.params.to_numpy(), rtol=1e-10)
    np.testing.assert_allclose(study.fit.params.se[:6], ref.std_errors.to_numpy(), rtol=1e-10)


def _staggered_panel():
    """40 units over 2001-2006: cohorts adopting in 2003 and 2005 and never-treated units, effects growing with time
    since adoption, a covariate x shifting the trends; y rounded to 6 decimals, as written for the reference."""
    rng = np.random.default_rng(7)
    N, T = 40, 6
    cohort = rng.choice([3, 5, 0], N, p=[0.35, 0.35, 0.3])  # 0: never treated
    x = rng.normal(size=N)
    alpha, lam = rng.normal(size=N) + 0.5 * x, np.cumsum(rng.normal(0, 0.3, T))
    rows = []
    for i in range(N):
        for t in range(1, T + 1):
            e = t - cohort[i] if cohort[i] else -99
            y = alpha[i] + lam[t - 1] + 0.3 * x[i] * t + (1.0 + 0.5 * e if e >= 0 else 0.0) + rng.normal(0, 0.5)
            rows.append({"unit": i, "year": 2000 + t, "d": float(e >= 0), "x": x[i], "y": round(float(y), 6)})
    return pm.Dataset.from_frame(pd.DataFrame(rows), entity="unit", time="year", freq="Y")


# csdid 0.4.5 (Python port of R's did, with drdid 1.1.7): ATTgt(yname="y", gname=<first treated year, 0 never>,
# idname="unit", tname="year", xformla=..., control_group=...).fit(est_method=..., bstrap=False) on _staggered_panel();
# the post-adoption ATT(g, t), cohort 2003 in 2003-2006 then cohort 2005 in 2005-2006. Its pre-adoption cells use the
# period before each (base_period "varying"); pymetrix's use g - 1 for every period (R's base_period "universal"), so
# only the post-adoption cells, which both measure from g - 1, are compared.
_CSDID = {("never", (), "dr"): [0.498118225, 0.509008425, 0.8890577625, 1.0896590999999998, 0.7826695428571429,
                                1.4200405857142855],
          ("never", ("x",), "dr"): [1.0359406018750583, 0.9911313568889168, 1.7944480091079644, 1.9594210716530018,
                                    1.1330776411887218, 1.7250412219161029],
          ("never", ("x",), "or"): [1.0429237238696718, 0.9843344942148912, 1.7706817112960995, 1.950320608119926,
                                    1.1082647078732588, 1.728837067611173],  # est_method="reg"
          ("never", ("x",), "ipw"): [0.7032130541678621, 0.7008367880945491, 1.2560162658684675, 1.4337916615298405,
                                     1.0315144600450032, 1.6287180685121385],
          ("notyet", (), "dr"): [0.7970682083333335, 1.1715649583333334, 0.8890577625, 1.0896590999999998,
                                 0.7826695428571429, 1.4200405857142855]}
# aggte("simple"), aggte("group") and aggte("dynamic") after the first (never-treated controls, no covariates)
_CSDID_SIMPLE, _CSDID_GROUP = 0.8544721521739129, [0.746460878125, 1.1013550642857142]
_CSDID_DYNAMIC = [0.63090884, 0.9341567666666666, 0.8890577625, 1.0896590999999998]  # event times 0 to 3


@pytest.mark.reference("staggered_did", ref="csdid 0.4.5 and drdid 1.1.7 (Python ports of R's did and DRDID), recorded",
                       what="post-adoption ATT(g, t) with never- and not-yet-treated controls, with a covariate by "
                       "doubly robust, outcome regression and IPW; overall, cohort and event-time aggregates",
                       tol="1e-10 (1e-8 with a covariate)")
@pytest.mark.filterwarnings("ignore")
def test_staggered_did_is_csdid():
    data = _staggered_panel()
    for (control, controls, estimator), expected in _CSDID.items():
        cs = pm.staggered_did(data, "y", "d", control=control, controls=controls, estimator=estimator, draws=19)
        post = cs.att[cs.att["event"] >= 0]
        assert [(str(g), str(t)) for g, t in zip(post["cohort"], post["period"])] == [("2003", "2003"), ("2003", "2004"), ("2003", "2005"),
                                                                                   ("2003", "2006"), ("2005", "2005"), ("2005", "2006")]
        np.testing.assert_allclose(post["ATT"].to_numpy(dtype=float), expected, rtol=1e-8 if controls else 1e-10)
    cs = pm.staggered_did(data, "y", "d", draws=19)
    assert cs.overall()["ATT"] == pytest.approx(_CSDID_SIMPLE, rel=1e-10)
    np.testing.assert_allclose(cs.cohorts["ATT"].to_numpy(dtype=float), _CSDID_GROUP, rtol=1e-10)
    np.testing.assert_allclose(cs.event.loc[[0, 1, 2, 3], "estimate"].to_numpy(dtype=float), _CSDID_DYNAMIC, rtol=1e-10)


@pytest.mark.reference("choice_margins", ref="statsmodels MNLogit get_margeff(at='overall', method='dydx', atexog=...) and "
                       "predict (a conditional logit with only case variables is a multinomial logit)",
                       what="average derivatives of each probability, at a profile and over the sample, their "
                       "delta-method standard errors; predicted probabilities at a profile", tol="1e-9 (s.e. 1e-7)")
@pytest.mark.filterwarnings("ignore")
def test_choice_margins_with_case_variables_are_mnlogits():
    from statsmodels.datasets import modechoice

    frame = modechoice.load_pandas().data
    frame["mode"] = frame["mode"].map({1: "air", 2: "train", 3: "bus", 4: "car"})
    frame["individual"] = frame["individual"].astype(int)
    modes = pm.Dataset.from_frame(frame, entity=["individual", "mode"])
    fit = pm.choice_logit(modes, "choice", [], alternative_constants=True, case_variables=["hinc", "psize"])
    alternatives = ["air", "bus", "car", "train"]  # sorted, air the base, as pymetrix orders them
    chosen = frame.pivot(index="individual", columns="mode", values="choice")[alternatives].to_numpy().argmax(1)
    X = sm.add_constant(frame.groupby("individual")[["hinc", "psize"]].first())
    ref = sm.MNLogit(chosen, X).fit(disp=False, tol=1e-12, maxiter=200)
    for at, atexog in ((None, None), ({"hinc": 40}, {1: 40.0})):
        ours = pm.choice_margins(fit, at=at, dydx=["hinc", "psize"]).to_frame()
        theirs = ref.get_margeff(at="overall", method="dydx", atexog=atexog)
        assert ours.index[0] == "dP(air)/dhinc" + (" @ hinc=40" if at else "")
        np.testing.assert_allclose(ours["effect"].to_numpy(), theirs.margeff.ravel(), rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(ours["std err"].to_numpy(), theirs.margeff_se.ravel(), rtol=1e-7)
    profile = X.copy()
    profile["hinc"] = 40.0
    predicted = pm.choice_margins(fit, at={"hinc": 40}, predict=True).to_frame()
    np.testing.assert_allclose(predicted["margin"].to_numpy(), ref.predict(profile).mean(0), rtol=1e-8)
