"""Early-warning signals (pymetrix.stats.signals): classification tables, thresholds, usefulness, ROC inference, event
windows and the ranking of many indicators.

Independent checks: the AUROC, DeLong's variance and interval, DeLong's paired and unpaired tests and the partial AUC
with McClish's correction against R's pROC 1.19.1 (R 4.3.3), recorded below with the script that made them; the AUROC
against scikit-learn's ``roc_auc_score``; DeLong's variance against its definition (the O(m n) kernel, not the midrank
algorithm used); the bootstrap interval against pROC's ``ci.auc(method="bootstrap")`` (another random stream, so
within Monte Carlo error); the rates against counts by hand and the Wilson intervals against statsmodels'
``proportion_confint``; the usefulness against Sarlin's (2013) and Alessi and Detken's (2011) definitions, worked by
hand; the threshold choice against a brute-force search; and the event windows on small hand-built cases."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix.errors import SpecificationError
from pymetrix.stats import signals as sg


def _paired() -> pd.DataFrame:
    """The data the pROC reference was computed on (rounded to one decimal, so there are ties)."""
    rng = np.random.default_rng(2026)
    n = 120
    y = (rng.uniform(size=n) < 0.35).astype(int)
    s1 = np.round(y + rng.normal(size=n), 1)
    s2 = np.round(0.6 * y + rng.normal(size=n), 1)
    return pd.DataFrame({"y": y, "s1": s1, "s2": s2})


def _unpaired() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    m = 90
    y = (rng.uniform(size=m) < 0.4).astype(int)
    return pd.DataFrame({"y": y, "s": np.round(0.8 * y + rng.normal(size=m), 1)})


# pROC 1.19.1 on R 4.3.3, from the two frames above written as CSV:
#   r1 <- roc(d$y, d$s1, direction="<", levels=c(0,1)); r2 <- roc(d$y, d$s2, ...); r3 <- roc(u$y, u$s, ...)
#   auc(r1); var(r1); ci.auc(r1, method="delong"); ci.auc(r2, method="delong", conf.level=0.9)
#   roc.test(r1, r2, method="delong", paired=TRUE); roc.test(r1, r3, method="delong", paired=FALSE)
#   auc(r1, partial.auc=c(1, 0.8), partial.auc.focus="specificity", partial.auc.correct=FALSE / TRUE)
#   auc(r1, partial.auc=c(0.9, 0.7), partial.auc.focus="specificity", partial.auc.correct=TRUE)
#   auc(roc(d$y, d$s1, direction=">", ...)); set.seed(1); ci.auc(r1, method="bootstrap", boot.n=2000)
#   coords(r1, "best", best.method="youden")
PROC = {
    "auc1": 0.705391527599487, "var1": 0.00279558277222273, "ci1": (0.601761820954454, 0.809021234244519),
    "auc2": 0.669768934531451, "var2": 0.002900293446403, "ci2_90": (0.581186374459665, 0.758351494603236),
    "paired_z": 0.501653247815495, "paired_p": 0.615911456522087,
    "unpaired_t": 0.124230150619266, "unpaired_df": 198.225745341909, "unpaired_p": 0.901258933814995,
    "pauc_02": 0.0635173299101412, "pauc_02_mcclish": 0.620881471972614, "pauc_01_03_mcclish": 0.695639441591784,
    "auc_below": 0.294608472400513, "boot_ci": (0.599963896020539, 0.805038510911425),
    "youden_sensitivity": 0.5526316, "youden_specificity": 0.8170732,
}


@pytest.mark.reference("roc_analysis", ref="R pROC 1.19.1 (auc, var, ci.auc with DeLong, partial AUC with McClish's correction)",
                       what="AUROC, DeLong variance and interval, partial AUC", tol="1e-12")
def test_roc_analysis_matches_proc():
    d = _paired()
    r = sg.roc_analysis(d.s1, d.y)
    assert r.auc == pytest.approx(PROC["auc1"], abs=1e-12) and r.se ** 2 == pytest.approx(PROC["var1"], abs=1e-12)
    assert (r.lower, r.upper) == pytest.approx(PROC["ci1"], abs=1e-12)
    r2 = sg.roc_analysis(d.s2, d.y, alpha=0.1)
    assert r2.auc == pytest.approx(PROC["auc2"], abs=1e-12) and r2.se ** 2 == pytest.approx(PROC["var2"], abs=1e-12)
    assert (r2.lower, r2.upper) == pytest.approx(PROC["ci2_90"], abs=1e-12)
    p = sg.roc_analysis(d.s1, d.y, partial=0.2).partial
    assert p["auc"] == pytest.approx(PROC["pauc_02"], abs=1e-12) and p["standardised"] == pytest.approx(PROC["pauc_02_mcclish"], abs=1e-12)
    assert sg.roc_analysis(d.s1, d.y, partial=(0.1, 0.3)).partial["standardised"] == pytest.approx(PROC["pauc_01_03_mcclish"], abs=1e-12)
    low = sg.roc_analysis(d.s1, d.y, direction="below")
    assert low.auc == pytest.approx(PROC["auc_below"], abs=1e-12) and low.direction == "below"
    assert sg.roc_analysis(d.s1, d.y, direction="auto").direction == "above"
    assert sg.roc_analysis(-d.s1, d.y, direction="auto").auc == pytest.approx(PROC["auc1"], abs=1e-12)


@pytest.mark.reference("roc_test", ref="R pROC 1.19.1 (roc.test, method delong, paired and unpaired)", what="statistic, df, p-value",
                       tol="1e-10")
def test_roc_test_matches_proc():
    d, u = _paired(), _unpaired()
    t = sg.roc_test(d.s1, d.s2, d.y)
    assert t.statistic == pytest.approx(PROC["paired_z"], abs=1e-10) and t.p_value == pytest.approx(PROC["paired_p"], abs=1e-10)
    assert t.df is None and t.details["paired"] == "yes"
    t = sg.roc_test(d.s1, u.s, d.y, outcomes2=u.y)
    assert t.statistic == pytest.approx(PROC["unpaired_t"], abs=1e-10) and t.df == pytest.approx(PROC["unpaired_df"], abs=1e-8)
    assert t.p_value == pytest.approx(PROC["unpaired_p"], abs=1e-10) and t.distribution == "t"


def _three() -> pd.DataFrame:
    """Three correlated scores of the same cases, for the K-curve test (rounded, so with ties)."""
    rng = np.random.default_rng(31)
    n = 150
    y = (rng.uniform(size=n) < 0.3).astype(int)
    e = rng.normal(size=n)
    s1 = np.round(y + e, 1)
    s2 = np.round(0.7 * y + 0.6 * e + 0.8 * rng.normal(size=n), 1)
    s3 = np.round(0.3 * y + rng.normal(size=n), 1)
    return pd.DataFrame({"y": y, "s1": s1, "s2": s2, "s3": s3})


# pROC 1.19.1 on R 4.3.3 (installed from CRAN), from _three() and _paired() written as CSV; pROC has no K-curve test, so
# the chi-square contrasts are built by hand in R from pROC's own DeLong variances and covariances:
#   r <- lapply(c("s1","s2","s3"), function(v) roc(d$y, d[[v]], direction="<", levels=c(0,1)))
#   theta <- sapply(r, auc); S[i,j] <- if (i == j) var(r[[i]], method="delong") else cov(r[[i]], r[[j]], method="delong")
#   L <- rbind(c(-1,1,0), c(-1,0,1)); g <- L %*% theta; t(g) %*% solve(L %*% S %*% t(L)) %*% g; pchisq(..., 2, lower=FALSE)
#   the same with L <- rbind(c(1,-1,0), c(0,1,-1)) (successive differences: the same statistic) and with L <- c(1,-.5,-.5)
#   roc.test(r[[1]], r[[2]], method="delong", paired=TRUE); roc.test(r[[1]], r[[3]], ...); p.adjust(c(p12, p13), "holm")
#   a <- roc(p$y, p$s1, ..., partial.auc=c(1, .8), partial.auc.focus="specificity", partial.auc.correct=TRUE); b likewise
#   set.seed(1); roc.test(a, b, method="bootstrap", boot.n=2000, paired=TRUE)   # DeLong: "not supported for partial AUC"
PROC_K = {
    "theta": (0.766093474426808, 0.650352733686067, 0.541446208112875),
    "S": ((1.99842027405456e-03, 0.001189421318255481, -3.77013721121566e-05),
          (1.18942131825548e-03, 0.002270060528534523, -3.44924951933417e-04),
          (-3.77013721121566e-05, -0.000344924951933417, 2.79364165040860e-03)),
    "chi2": 15.0318240211655, "p": 0.000544353334183539, "contrast_chi2": 14.9296697825684, "contrast_p": 0.000111594080272109,
    "z12": 2.66254484627006, "p12": 0.00775522347507712, "z13": 3.21995449508468, "p13": 0.00128210946559729,
    "holm": (0.00775522347507712, 0.00256421893119458),
    "pauc_boot_D": 0.83389791305546, "pauc": (0.620881471972614, 0.570763799743261),
}


@pytest.mark.reference("roc_compare", ref="R pROC 1.19.1 (auc, var and cov with DeLong; the chi-square contrasts built by hand in R "
                       "from them, as DeLong et al. 1988; roc.test for the pairs; p.adjust holm)", what="statistic, p-value, "
                       "pairwise z and Holm p-values", tol="1e-12")
def test_roc_compare_matches_delongs_contrasts_on_procs_covariance():
    d = _three()
    t = sg.roc_compare({"s1": d.s1, "s2": d.s2, "s3": d.s3}, d.y)
    assert t.statistic == pytest.approx(PROC_K["chi2"], abs=1e-10) and t.df == 2 and t.p_value == pytest.approx(PROC_K["p"], abs=1e-12)
    assert [t.details[f"AUROC {n}"] for n in ("s1", "s2", "s3")] == pytest.approx(PROC_K["theta"], abs=1e-12)
    _, cov = sg._delong_cov([d.s1.to_numpy(), d.s2.to_numpy(), d.s3.to_numpy()], d.y.to_numpy(float))
    np.testing.assert_allclose(cov, np.array(PROC_K["S"]), atol=1e-15)
    # each against the reference (the first): pROC's paired tests (our differences are the other less the reference)
    assert abs(t.details["s2 - s1: z"]) == pytest.approx(PROC_K["z12"], abs=1e-10) and t.details["s2 - s1: z"] < 0
    assert t.details["s3 - s1: p-value"] == pytest.approx(PROC_K["p13"], abs=1e-12)
    assert (t.details["s2 - s1: p-value (Holm)"], t.details["s3 - s1: p-value (Holm)"]) == pytest.approx(PROC_K["holm"], abs=1e-12)
    # the all-equal statistic does not depend on the reference; a single contrast has one degree of freedom
    assert sg.roc_compare([d.s1, d.s2, d.s3], d.y, reference="s3").statistic == pytest.approx(PROC_K["chi2"], abs=1e-10)
    c = sg.roc_compare([d.s1, d.s2, d.s3], d.y, contrast=[[1, -0.5, -0.5]])
    assert c.statistic == pytest.approx(PROC_K["contrast_chi2"], abs=1e-10) and c.df == 1
    assert c.p_value == pytest.approx(PROC_K["contrast_p"], abs=1e-12)
    # two scores: the square of DeLong's paired test
    assert sg.roc_compare([d.s1, d.s2], d.y).statistic == pytest.approx(sg.roc_test(d.s1, d.s2, d.y).statistic ** 2, rel=1e-12)
    data = Dataset.from_frame(d.set_index(pd.period_range("1990Q1", periods=len(d), freq="Q")))
    assert sg.roc_compare(["s1", "s2", "s3"], "y", data=data).statistic == pytest.approx(PROC_K["chi2"], abs=1e-10)
    with pytest.raises(SpecificationError, match="at least two"):
        sg.roc_compare([d.s1], d.y)
    with pytest.raises(SpecificationError, match="sum to 0"):
        sg.roc_compare([d.s1, d.s2], d.y, contrast=[[1, 1]])
    with pytest.raises(SpecificationError, match="reference"):
        sg.roc_compare([d.s1, d.s2], d.y, reference="s9")


@pytest.mark.reference("roc_test", ref="R pROC 1.19.1 roc.test(method='bootstrap', boot.n=2000) on partial AUCs (McClish), another "
                       "random stream", what="bootstrap statistic for two partial AUCs", tol="0.05 (Monte Carlo error)")
def test_partial_aucs_compared_by_the_bootstrap_as_proc():
    d = _paired()
    t = sg.roc_test(d.s1, d.s2, d.y, method="bootstrap", partial=0.2, draws=2000, seed=0)
    assert (t.details["partial AUC 1 (standardised)"], t.details["partial AUC 2 (standardised)"]) == pytest.approx(PROC_K["pauc"], abs=1e-12)
    assert t.statistic == pytest.approx(PROC_K["pauc_boot_D"], abs=0.05)
    assert t.provenance.seed == 0 and t.provenance.method["partial"] == [0.0, 0.2]
    again = sg.roc_test(d.s1, d.s2, d.y, method="bootstrap", partial=0.2, draws=2000, seed=0)
    assert again.statistic == t.statistic
    # the K-curve bootstrap test on the same draws: for two curves the square of the pairwise statistic
    k = sg.roc_compare([d.s1, d.s2], d.y, method="bootstrap", partial=(0, 0.2), draws=2000, seed=0)
    assert k.statistic == pytest.approx(t.statistic ** 2, rel=1e-10)
    with pytest.raises(SpecificationError, match="bootstrap"):
        sg.roc_test(d.s1, d.s2, d.y, partial=0.2)
    with pytest.raises(SpecificationError, match="bootstrap"):
        sg.roc_compare([d.s1, d.s2], d.y, partial=0.2)


def test_the_auroc_is_sklearns_and_delongs_variance_its_definition():
    d = _paired()
    x, y = d.s1[d.y == 1].to_numpy(), d.s1[d.y == 0].to_numpy()
    psi = (x[:, None] > y[None, :]) + 0.5 * (x[:, None] == y[None, :])  # DeLong's kernel, every pair
    v10, v01 = psi.mean(axis=1), psi.mean(axis=0)
    var = v10.var(ddof=1) / len(x) + v01.var(ddof=1) / len(y)
    r = sg.roc_analysis(d.s1, d.y)
    assert r.auc == pytest.approx(psi.mean(), abs=1e-14) and r.se ** 2 == pytest.approx(var, abs=1e-14)
    from pymetrix.stats import roc_auc

    assert r.auc == pytest.approx(roc_auc((d.s1 - d.s1.min()) / (d.s1.max() - d.s1.min()), d.y), abs=1e-14)  # the Mann-Whitney one
    sklearn = pytest.importorskip("sklearn.metrics")
    assert r.auc == pytest.approx(sklearn.roc_auc_score(d.y, d.s1), abs=1e-14)
    fpr, tpr, _ = sklearn.roc_curve(d.y, d.s1, drop_intermediate=False)
    np.testing.assert_allclose(r.curve["false-alarm rate"].to_numpy(), fpr, atol=1e-14)
    np.testing.assert_allclose(r.curve["hit rate"].to_numpy(), tpr, atol=1e-14)


@pytest.mark.reference("roc_analysis", ref="R pROC 1.19.1 ci.auc(method='bootstrap', boot.n=2000), another random stream",
                       what="stratified bootstrap interval", tol="0.02 (Monte Carlo error)")
def test_the_bootstrap_interval_is_procs_within_monte_carlo_error():
    d = _paired()
    r = sg.roc_analysis(d.s1, d.y, method="bootstrap", draws=2000, seed=0)
    assert (r.lower, r.upper) == pytest.approx(PROC["boot_ci"], abs=0.02)
    assert r.se == pytest.approx(np.sqrt(PROC["var1"]), rel=0.1)  # the bootstrap's spread is DeLong's, near enough
    again = sg.roc_analysis(d.s1, d.y, method="bootstrap", draws=2000, seed=0)
    assert (again.lower, again.upper) == (r.lower, r.upper)  # the seed fixes the draws
    assert r.provenance.seed == 0 and r.provenance.method["draws"] == 2000 and r.provenance.method["resample"] == "stratified"
    other = sg.roc_analysis(d.s1, d.y, method="bootstrap", draws=2000, seed=5)
    assert (other.lower, other.upper) != (r.lower, r.upper)
    assert r.band is not None and (r.band["lower"] <= r.band["upper"]).all() and len(r.draws) == 2000
    assert sg.roc_analysis(d.s1, d.y).provenance.seed is None  # DeLong draws nothing
    t = sg.roc_test(d.s1, d.s2, d.y, method="bootstrap", draws=1000, seed=1)
    assert t.statistic == pytest.approx(PROC["paired_z"], abs=0.05)  # pROC's bootstrap test: 0.5005 with set.seed(1)


def test_cluster_and_block_bootstraps():
    panel = Dataset.example("crisis_panel")
    w = sg.event_windows("crisis", horizon=8, post=4, data=panel)
    frame = panel.frame.loc[w["include"]]
    target = w.loc[w["include"], "target"]
    r = sg.roc_analysis(frame["credit_gap"], target, method="bootstrap", resample="cluster", draws=300, seed=3)
    s = sg.roc_analysis(frame["credit_gap"], target, method="bootstrap", resample="stratified", draws=300, seed=3)
    d = sg.roc_analysis(frame["credit_gap"], target)
    assert r.upper - r.lower > s.upper - s.lower  # whole countries resampled: wider than treating quarters as independent
    assert r.lower < d.auc < r.upper
    b = sg.roc_analysis(frame["credit_gap"], target, method="bootstrap", resample="block", block=8, draws=300, seed=3)
    assert b.upper - b.lower > s.upper - s.lower and b.provenance.method["block"] == 8
    with pytest.raises(SpecificationError, match="clusters="):
        sg.roc_analysis(np.arange(10.0), [0, 1] * 5, method="bootstrap", resample="cluster", draws=50)
    labels = np.repeat(["a", "b", "c", "d", "e"], 4)
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 10)
    assert sg.roc_analysis(y + rng.normal(size=20), y, method="bootstrap", resample="cluster", clusters=labels, draws=100).draws is not None


def test_youden_threshold_is_procs():
    d = _paired()
    c = sg.choose_threshold(d.s1, d.y, criterion="youden").chosen
    # pROC writes the threshold as the midpoint between two scores (1.05); here it is the score itself (signal at 1.1)
    assert c["threshold"] == 1.1
    assert (c["hit rate"], c["specificity"]) == pytest.approx((PROC["youden_sensitivity"], PROC["youden_specificity"]), abs=1e-7)


# -- classification tables -----------------------------------------------------------------------------------------


@pytest.mark.reference("classification_table", ref="hand calculation; statsmodels proportion_confint (wilson)",
                       what="rates, Wilson intervals, noise-to-signal, odds ratio and usefulness", tol="1e-12")
def test_classification_table_by_hand():
    # A = 8 signals before events, B = 12 false alarms, C = 2 missed events, D = 78 quiet calm periods
    scores = np.array([1] * 8 + [1] * 12 + [0] * 2 + [0] * 78, float)
    outcomes = np.array([1] * 8 + [0] * 12 + [1] * 2 + [0] * 78, float)
    t = sg.classification_table(scores, outcomes, mu=0.8)
    assert (t.tp, t.fp, t.fn, t.tn, t.n) == (8, 12, 2, 78, 100)
    assert t.hit_rate == 0.8 and t.specificity == pytest.approx(78 / 90) and t.false_alarm_rate == pytest.approx(12 / 90)
    assert t.precision == 0.4 and t.npv == pytest.approx(78 / 80) and t.accuracy == pytest.approx(0.86)
    assert t.balanced_accuracy == pytest.approx((0.8 + 78 / 90) / 2) and t.f1 == pytest.approx(16 / 30)
    assert t.kuipers == pytest.approx(0.8 - 12 / 90) and t.noise_to_signal == pytest.approx((12 / 90) / 0.8)  # 1/6
    assert t.odds_ratio == pytest.approx(8 * 78 / (12 * 2))
    # Sarlin (2013): P1 = 0.1, T1 = 0.2, T2 = 2/15; L = 0.8 x 0.2 x 0.1 + 0.2 x 2/15 x 0.9 = 0.04; min(0.08, 0.18) = 0.08
    assert t.usefulness == pytest.approx({"loss": 0.04, "absolute": 0.04, "relative": 0.5}, abs=1e-12)
    # Alessi and Detken (2011): L = 0.8 x 0.2 + 0.2 x 2/15 = 0.18667; usefulness min(0.8, 0.2) - L = 0.01333
    ad = sg.classification_table(scores, outcomes, mu=0.8, loss="alessi_detken")
    assert ad.usefulness == pytest.approx({"loss": 0.16 + 0.4 / 15, "absolute": 0.04 - 0.4 / 15, "relative": (0.04 - 0.4 / 15) / 0.2}, abs=1e-12)
    rates = t.rates()
    smprop = pytest.importorskip("statsmodels.stats.proportion")
    for name, x, n in (("hit rate (sensitivity)", 8, 10), ("specificity", 78, 90), ("false-alarm rate", 12, 90),
                       ("precision (PPV)", 8, 20), ("negative predictive value", 78, 80), ("accuracy", 86, 100)):
        lo, hi = smprop.proportion_confint(x, n, alpha=0.05, method="wilson")
        assert (rates.loc[name, "lower"], rates.loc[name, "upper"]) == pytest.approx((lo, hi), abs=1e-12), name
        assert (rates.loc[name, "numerator"], rates.loc[name, "denominator"]) == (x, n)
    lo, hi = np.exp(np.log(26) + np.array([-1, 1]) * 1.959963984540054 * np.sqrt(1 / 8 + 1 / 12 + 1 / 2 + 1 / 78))  # Woolf
    assert (rates.loc["odds ratio", "lower"], rates.loc["odds ratio", "upper"]) == pytest.approx((lo, hi), rel=1e-12)
    assert t.counts().loc["signal", "event"] == 8 and t.counts().loc["total", "total"] == 100
    assert sg.wilson_interval(0, 0) != sg.wilson_interval(0, 0)  # no trials: no interval (nan)
    assert sg.wilson_interval(0, 10)[0] == 0.0 and sg.wilson_interval(10, 10)[1] == pytest.approx(1.0)


def test_classification_table_from_scores_and_data():
    frame = pd.DataFrame({"p": [0.9, 0.2, 0.6, 0.4, 0.7, 0.1], "y": [1, 0, 0, 1, 1, 0]},
                         index=pd.period_range("2020Q1", periods=6, freq="Q"))
    data = Dataset.from_frame(frame)
    t = sg.classification_table("p", "y", data=data)
    assert (t.tp, t.fp, t.fn, t.tn) == (2, 1, 1, 2) and t.label == "p"
    below = sg.classification_table(frame["p"], frame["y"], threshold=0.4, direction="below")
    assert (below.tp, below.fp, below.fn, below.tn) == (1, 2, 2, 1)
    assert t.provenance.sample == ("2020Q1", "2021Q2") and t.provenance.nobs == 6
    with pytest.raises(SpecificationError, match="0 or 1"):
        sg.classification_table([0.1, 0.2], [0, 2])
    with pytest.raises(SpecificationError, match="data="):
        sg.classification_table("p", "y")


# -- thresholds ----------------------------------------------------------------------------------------------------


@pytest.mark.reference("choose_threshold", ref="brute-force search of the definitions (KLR 1998, Sarlin 2013, Youden 1950)",
                       what="chosen threshold and trade-off", tol="exact")
def test_choose_threshold_by_brute_force():
    rng = np.random.default_rng(11)
    y = (rng.uniform(size=300) < 0.15).astype(float)
    s = np.round(y * 1.2 + rng.normal(size=300), 2)
    for criterion, mu in (("usefulness", 0.5), ("usefulness", 0.9), ("youden", 0.5), ("noise_to_signal", 0.5)):
        c = sg.choose_threshold(s, y, criterion=criterion, mu=mu)
        best, best_value = None, None
        for t in np.unique(s)[::-1]:  # fewest signals first: ties go to the first
            sig = s >= t
            a, b = np.sum(sig & (y == 1)), np.sum(sig & (y == 0))
            cc, dd = np.sum(~sig & (y == 1)), np.sum(~sig & (y == 0))
            hit, far = a / (a + cc), b / (b + dd)
            p1 = (a + cc) / len(y)
            if criterion == "usefulness":
                value = min(mu * p1, (1 - mu) * (1 - p1)) - (mu * (1 - hit) * p1 + (1 - mu) * far * (1 - p1))
            elif criterion == "youden":
                value = hit - far
            else:
                if a == 0 or a + b < 30:  # KLR's guard: a tenth of the 300 observations must signal
                    continue
                value = -far / hit
            if best_value is None or value > best_value + 1e-15:
                best, best_value = t, value
        assert c.threshold == best, (criterion, mu)
        assert len(c.trade_off) == len(np.unique(s)) and c.direction == "above"
    nsr = sg.choose_threshold(s, y, criterion="noise_to_signal")
    assert nsr.min_signals == 30 and nsr.chosen["signals"] >= 30
    loose = sg.choose_threshold(s, y, criterion="noise_to_signal", min_signals=1)
    assert loose.chosen["noise-to-signal"] <= nsr.chosen["noise-to-signal"]
    assert sg.choose_threshold(s, y, cost_ratio=4).mu == pytest.approx(0.8)  # a miss costs four false alarms
    grid = sg.choose_threshold(s, y, thresholds=10)  # KLR's percentile grid: the deciles
    np.testing.assert_allclose(np.sort(grid.trade_off["threshold"]), np.unique(np.quantile(s, np.arange(1, 10) / 10)))
    low = sg.choose_threshold(-s, y, direction="auto")
    assert low.direction == "below" and low.threshold == -sg.choose_threshold(s, y).threshold
    assert low.provenance.resolved["direction"] == "below"
    cls = sg.choose_threshold(s, y).classification()
    assert cls.tp + cls.fp == sg.choose_threshold(s, y).chosen["signals"]


# -- event windows -------------------------------------------------------------------------------------------------


def _q(values, start="2000Q1"):
    return pd.Series(values, index=pd.period_range(start, periods=len(values), freq="Q"), dtype=float)


@pytest.mark.reference("event_windows", ref="hand-built cases (Bussiere and Fratzscher 2006)", what="target, sample and status",
                       tol="exact")
def test_event_windows_by_hand():
    #            0  1  2  3  4  5  6  7  8  9 10 11 12 13
    e = _q([0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0])
    w = sg.event_windows(e, horizon=2, post=2)
    assert list(w["status"]) == ["calm", "pre-event", "pre-event", "event", "event", "post-event", "pre-event", "pre-event",
                                 "event", "post-event", "post-event", "calm", "unknown", "unknown"]
    # the second crisis starts within the first one's post-crisis window: periods 6 and 7 precede it, so they count
    assert list(w["target"]) == [0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0]
    assert list(w["include"]) == [True, True, True, False, False, False, True, True, False, False, False, True, False, False]
    assert list(w["onset"]) == [0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0]
    assert w["periods to event"].iloc[1] == 2 and w["next event"].iloc[6] == "2002Q1"
    # without censoring the last two periods are calm (assumed: no event after the data end)
    assert list(sg.event_windows(e, horizon=2, post=2, censor=False)["status"].iloc[-2:]) == ["calm", "calm"]
    # the events kept in the sample, with a target of 0
    kept = sg.event_windows(e, horizon=2, post=0, exclude_events=False)
    assert kept["include"].iloc[3] and kept["target"].iloc[3] == 0 and kept["status"].iloc[6] == "pre-event"


def test_event_windows_edges_gaps_and_ranges():
    # an event in the first period (its start not seen), one at the end, and a missing reading
    e = _q([1, 0, 0, np.nan, 0, 0, 0, 1])
    w = sg.event_windows(e, horizon=2)
    assert list(w["status"]) == ["event", "unknown", "unknown", "unknown", "calm", "pre-event", "pre-event", "event"]
    assert w["onset"].iloc[0] == 1 and np.isnan(w["target"].iloc[3])
    # a window from 2 to 3 periods ahead: the period just before is too close to call
    w = sg.event_windows(_q([0, 0, 0, 0, 1, 0]), horizon=(2, 3))
    assert list(w["status"]) == ["calm", "pre-event", "pre-event", "too close", "event", "unknown"]
    # horizon 0: the events themselves are the target, every known period evaluated
    w = sg.event_windows(_q([0, 1, 1, 0]), horizon=0)
    assert list(w["target"]) == [0, 1, 1, 0] and w["include"].all()
    with pytest.raises(SpecificationError, match="0 or 1"):
        sg.event_windows(_q([0, 2]))
    with pytest.raises(SpecificationError, match="horizon"):
        sg.event_windows(_q([0, 1]), horizon=(3, 1))


def test_event_windows_per_entity_in_a_panel():
    idx = pd.MultiIndex.from_tuples([(c, p) for c in ("A", "B") for p in pd.period_range("2000Q1", periods=6, freq="Q")],
                                    names=["country", "quarter"])
    # A's crisis starts in 2000Q4; B's in 2000Q1, and B has no row for 2000Q3 (a gap in its calendar)
    e = pd.Series([0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0], index=idx, dtype=float).drop(("B", pd.Period("2000Q3", "Q")))
    w = sg.event_windows(e, horizon=2, post=1)
    a, b = w.xs("A"), w.xs("B")
    assert list(a["status"]) == ["calm", "pre-event", "pre-event", "event", "post-event", "unknown"]
    # B: 2000Q1 is an event; nothing of A's crisis leaks into B, and the gap counts as a period (2000Q2 is post-event)
    assert list(b["status"]) == ["event", "post-event", "calm", "unknown", "unknown"]
    assert list(w.index) == list(e.index)
    panel = Dataset.example("crisis_panel")
    w = sg.event_windows("crisis", horizon=8, post=4, data=panel)
    f = panel.frame
    onsets = (f["crisis"] == 1) & (f.groupby(level=0)["crisis"].shift(1).fillna(0) == 0)
    assert w["onset"].sum() == onsets.sum() == 17
    first = onsets[onsets].index[0]  # each crisis has 8 pre-event quarters before it, in its own country
    before = w.xs(first[0]).loc[first[1] - 8:first[1] - 1]
    assert (before["status"] == "pre-event").all() and (before["next event"] == str(first[1])).all()


# -- many indicators -----------------------------------------------------------------------------------------------


@pytest.mark.reference("early_warning", ref="the pieces it is made of (roc_analysis, choose_threshold, roc_test) and lead times "
                       "counted by hand on the simulated crisis panel", what="ranking, thresholds, lead times", tol="1e-12")
def test_early_warning_on_the_crisis_panel():
    panel = Dataset.example("crisis_panel")
    names = ["credit_gap", "dsr", "house_gap", "reserves", "spread"]
    ew = sg.early_warning(panel, names, "crisis", horizon=8, post=4, mu=0.9)
    assert ew.indicators[0] == "credit_gap" and ew.indicators[-1] == "spread"  # the cause first, the noise last
    assert list(ew.ranking["AUROC"]) == sorted(ew.ranking["AUROC"], reverse=True)
    assert ew.ranking.loc["reserves", "direction"] == "below"  # reserves fall before crises
    assert ew.ranking.loc["spread", "AUROC lower"] < 0.5 < ew.ranking.loc["credit_gap", "AUROC lower"]
    w = sg.event_windows("crisis", horizon=8, post=4, data=panel)
    keep = w["include"]
    target = w.loc[keep, "target"]
    roc = sg.roc_analysis(panel.frame.loc[keep, "dsr"], target)
    assert ew.rocs["dsr"].auc == pytest.approx(roc.auc, abs=1e-12) and ew.rocs["dsr"].lower == pytest.approx(roc.lower, abs=1e-12)
    choice = sg.choose_threshold(panel.frame.loc[keep, "credit_gap"], target, mu=0.9)
    assert ew.thresholds["credit_gap"].threshold == choice.threshold
    assert ew.ranking.loc["credit_gap", "hit rate"] == pytest.approx(choice.chosen["hit rate"])
    test = sg.roc_test(panel.frame.loc[keep, "credit_gap"], panel.frame.loc[keep, "house_gap"], target)
    assert ew.ranking.loc["house_gap", "p-value against the best"] == pytest.approx(test.p_value, rel=1e-10)
    assert ew.compare("credit_gap", "house_gap").p_value == pytest.approx(test.p_value, rel=1e-10)
    # lead times by hand: for each crisis, the first quarter of its 8 before it with the credit gap at the threshold
    thr = choice.threshold
    leads, called = [], 0
    f = panel.frame
    onsets = (f["crisis"] == 1) & (f.groupby(level=0)["crisis"].shift(1).fillna(0) == 0)
    for country, start in onsets[onsets].index:
        window = f.xs(country).loc[start - 8:start - 1, "credit_gap"]
        hits = window[window >= thr]
        if len(hits):
            called += 1
            leads.append(start - hits.index[0])
    lead = [x.n for x in leads]
    assert ew.ranking.loc["credit_gap", "events called"] == called and ew.ranking.loc["credit_gap", "events"] == 17
    assert ew.ranking.loc["credit_gap", "average lead time"] == pytest.approx(np.mean(lead))
    assert ew.leads["credit_gap"]["lead time"].dropna().tolist() == pytest.approx(lead)
    prov = ew.provenance
    assert prov.method["horizon"] == 8 and prov.resolved["direction"]["reserves"] == "below" and prov.seed is None
    assert ew.classification().tp == choice.classification().tp


def test_early_warning_options():
    panel = Dataset.example("crisis_panel")
    ew = sg.early_warning(panel, ["credit_gap", "reserves"], "crisis", horizon=(1, 8), post=4, direction={"reserves": "above"},
                          criterion="noise_to_signal", sort="noise_to_signal")
    assert ew.ranking.loc["reserves", "direction"] == "above" and ew.ranking.loc["reserves", "AUROC"] < 0.5
    assert list(ew.ranking["noise-to-signal"]) == sorted(ew.ranking["noise-to-signal"])
    boot = sg.early_warning(panel, ["credit_gap", "dsr"], "crisis", post=4, method="bootstrap", resample="cluster", draws=200, seed=4)
    assert boot.provenance.seed == 4 and boot.provenance.method["resample"] == "cluster"
    assert boot.rocs["credit_gap"].method == "bootstrap"
    with pytest.raises(SpecificationError, match="no series"):
        sg.early_warning(panel, ["nothing"], "crisis")
    with pytest.raises(SpecificationError, match="criterion"):
        sg.early_warning(panel, ["dsr"], "crisis", criterion="best")


def test_a_logit_composes_with_the_signals():
    """A multivariate early-warning model: a logit of the pre-event target on two indicators, its fitted probability
    evaluated as one more indicator."""
    from pymetrix import Equation, Logit, ML

    panel = Dataset.example("crisis_panel")
    w = sg.event_windows("crisis", horizon=8, post=4, data=panel)
    data = panel.add_series("pre_crisis", w["target"].where(w["include"]))
    fit = Equation("pre_crisis ~ credit_gap + dsr", family=Logit()).fit(data, method=ML())
    data = data.add_series("p_model", fit.predict(data))
    ew = sg.early_warning(data, ["p_model", "credit_gap"], "crisis", horizon=8, post=4)
    assert set(ew.indicators) == {"p_model", "credit_gap"} and ew.ranking.loc["p_model", "AUROC"] > 0.8


def test_the_views_and_figures():
    from pymetrix.views import sections

    panel = Dataset.example("crisis_panel")
    ew = sg.early_warning(panel, ["credit_gap", "dsr"], "crisis", horizon=8, post=4, mu=0.9)
    titles = [t for t, _ in sections(ew)]
    assert titles[:4] == ["Ranking", "ROC curves", "Signals", "Thresholds"] and titles[-1] == "Provenance"
    assert [t for t, _ in sections(ew.rocs["dsr"])] == ["Summary", "Graph", "Curve", "Provenance"]
    assert [t for t, _ in sections(ew.thresholds["dsr"])][:3] == ["Threshold", "Graph", "Trade-off"]
    assert [t for t, _ in sections(ew.classification())] == ["Rates", "Counts", "Provenance"]
    fig = ew.signal_plot("dsr", entity="C05")
    assert "C05" in fig.title and fig.shade
    assert len(ew.roc_plot().panels[0].layers) == 5  # the diagonal, two curves and their thresholds
    for obj in (ew, ew.rocs["dsr"], ew.thresholds["dsr"], ew.classification()):
        assert obj.summary().rows and isinstance(obj.to_frame(), pd.DataFrame) and repr(obj)


def test_the_dialog_records_and_replays_the_call():
    from pymetrix.commands import COMMANDS, EvaluateEarlyWarning, Session
    from pymetrix.commands.menus import menu_order

    def start():
        s = Session()
        s.objects["panel"] = Dataset.example("crisis_panel")
        return s

    s = start()
    s.run(EvaluateEarlyWarning("credit_gap, dsr, reserves", "crisis", data="panel", post=4, mu=0.9, below="reserves", name="ew"))
    assert s.history[-1].code == ("ew = early_warning(panel, ['credit_gap', 'dsr', 'reserves'], 'crisis', post=4, "
                                  "direction={'credit_gap': 'auto', 'dsr': 'auto', 'reserves': 'below'}, mu=0.9)")
    direct = sg.early_warning(s["panel"], ["credit_gap", "dsr", "reserves"], "crisis", post=4, mu=0.9, direction={"reserves": "below"})
    pd.testing.assert_frame_equal(s["ew"].ranking, direct.ranking)
    s.run(EvaluateEarlyWarning("credit_gap, dsr", "crisis", data="panel", method="bootstrap", resample="cluster", draws=200, seed=2,
                               criterion="noise_to_signal", min_signals=0.05, name="boot"))
    assert "resample='cluster'" in s.history[-1].code and "min_signals=0.05" in s.history[-1].code
    assert s["boot"].provenance.seed == 2 and s["boot"].thresholds["dsr"].min_signals == 63  # 5% of 1244 (no post-event periods left out), rounded up
    ns = {**s.initial, "panel": Dataset.example("crisis_panel")}
    exec(s.script(), ns)  # noqa: S102 - the recorded script replays
    pd.testing.assert_frame_equal(ns["ew"].ranking, s["ew"].ranking)
    pd.testing.assert_frame_equal(ns["boot"].ranking, s["boot"].ranking)
    assert EvaluateEarlyWarning("credit_gap", "nothing", data="panel").validate(s)
    assert EvaluateEarlyWarning("crisis", "crisis", data="panel").validate(s)
    assert EvaluateEarlyWarning("dsr", "crisis", data="panel", below="reserves").validate(s)
    places = {info.cls.__name__: path for info, path in menu_order(list(COMMANDS.values()))}
    assert places["EvaluateEarlyWarning"] == "Forecast → Evaluate → Evaluate early-warning signals…"
