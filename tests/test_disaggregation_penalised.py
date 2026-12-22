"""Penalised and sparse temporal disaggregation, and averages of disaggregations (P8)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import pymetrix as pm
from pymetrix._penalised import _elastic_net_at, _Whitened
from pymetrix.disaggregation import _ar1_cov

T = pm.TemporalDisaggregation
DTS = json.loads((Path(__file__).parent / "fixtures" / "reference" / "disaggregatets_reference.json").read_text(encoding="utf-8"))
GLMNET = json.loads((Path(__file__).parent / "fixtures" / "reference" / "penalised_disaggregation_glmnet.json").read_text(encoding="utf-8"))


def _stationary(seed: int, p: int = 15, years: int = 20):
    """y = 10 + 3 x0 - 2 x1 + AR(1) noise, with p AR(1) indicators of which two matter, observed as annual sums."""
    rng = np.random.default_rng(seed)
    n = 4 * years
    idx = pd.period_range("2000Q1", periods=n, freq="Q")
    X = np.zeros((n, p))
    e = rng.normal(0, 1, (n, p))
    for t in range(n):
        X[t] = 0.8 * (X[t - 1] if t else 0) + e[t]
    X += 20
    u = np.zeros(n)
    eu = rng.normal(0, 0.5, n)
    for t in range(n):
        u[t] = 0.6 * (u[t - 1] if t else 0) + eu[t]
    y = 10 + 3 * X[:, 0] - 2 * X[:, 1] + u
    q = pm.Dataset.from_frame(pd.DataFrame({f"x{j}": X[:, j] for j in range(p)}, index=idx))
    a = pm.Dataset.from_frame(pd.DataFrame({"y": y.reshape(-1, 4).sum(1)}, index=pd.period_range("2000", periods=years, freq="Y")))
    return q, a, y, "y ~ " + " + ".join(f"x{j}" for j in range(p))


@pytest.fixture(scope="module")
def macro():
    return pm.Dataset.example("sample_macro")


@pytest.mark.reference("TemporalDisaggregation", ref="R glmnet 4.1 (lasso on a Chow-Lin regression whitened in R)",
                       what="coefficients and disaggregated series at three penalties, rho fixed", tol="1e-5")
def test_lasso_matches_glmnet_on_the_whitened_regression():
    X = np.array(GLMNET["X"])
    idx = pd.period_range("2000Q1", periods=len(X), freq="Q")
    q = pm.Dataset.from_frame(pd.DataFrame({f"x{j + 1}": X[:, j] for j in range(X.shape[1])}, index=idx))
    a = pm.Dataset.from_frame(pd.DataFrame({"y": GLMNET["Y"]}, index=pd.period_range("2000", periods=GLMNET["years"], freq="Y")))
    formula = "y ~ " + " + ".join(f"x{j + 1}" for j in range(X.shape[1]))
    for case in GLMNET["cases"]:
        fit = T(formula, penalty="lasso", rho=GLMNET["rho"], alpha=case["alpha"]).fit(a, q)
        np.testing.assert_allclose(fit.params, case["coefficients"], atol=1e-5)
        np.testing.assert_allclose(fit.series.to_numpy(), case["series"], atol=1e-5)
        assert np.array_equal(fit.params == 0, np.array(case["coefficients"]) == 0)
        assert fit.check < 1e-8


@pytest.mark.reference("TemporalDisaggregation", ref="R DisaggregateTS 3.0.1 (spTD, adaptive-spTD, Chow-Lin)",
                       what="sparse Chow-Lin's coefficients, series and rho, 12 and 30 indicators (30 > 20 annual values)",
                       tol="1e-7 (1e-12 at DisaggregateTS's rho)")
def test_sparse_chow_lin_matches_disaggregatets():
    methods = {"spTD": "sparse-chow-lin", "adaptive-spTD": "sparse-chow-lin-adaptive", "Chow-Lin": "chow-lin"}
    for case in DTS["cases"]:
        X = np.array(case["X"])
        q = pm.Dataset.from_frame(pd.DataFrame({f"x{j + 1}": X[:, j] for j in range(X.shape[1])},
                                               index=pd.period_range("2000Q1", periods=len(X), freq="Q")))
        a = pm.Dataset.from_frame(pd.DataFrame({"y": case["Y"]}, index=pd.period_range("2000", periods=case["years"], freq="Y")))
        formula = "y ~ " + " + ".join(f"x{j + 1}" for j in range(X.shape[1]))
        for r in case["results"]:
            at_theirs = T(formula, method=methods[r["method"]], rho=r["rho"]).fit(a, q)
            np.testing.assert_allclose(at_theirs.params, r["coefficients"], atol=1e-10)
            np.testing.assert_allclose(at_theirs.series, r["series"], atol=1e-10)
            if r["method"] == "Chow-Lin":
                # DisaggregateTS's Brent search stops at a local maximum (rho near 0); pymetrix's grid finds the larger
                # one, rho 0.988: a documented difference, not an error
                ours = T(formula).fit(a, q)
                assert ours.info["loglike"] > at_theirs.info["loglike"] + 1
                continue
            fit = T(formula, method=methods[r["method"]]).fit(a, q)
            assert fit.rho == pytest.approx(r["rho"], abs=1e-6)
            np.testing.assert_allclose(fit.params, r["coefficients"], atol=1e-7)
            np.testing.assert_allclose(fit.series, r["series"], atol=1e-6)
            assert fit.check < 1e-8


def test_no_penalty_is_gls_and_a_large_one_keeps_only_unpenalised_terms(macro):
    annual = macro.to_freq("Y")
    gls = T("y ~ c + i", rho=0.6).fit(annual, macro)
    for penalty in ("ridge", "lasso", "elastic-net"):
        fit = T("y ~ c + i", penalty=penalty, rho=0.6, alpha=0.0).fit(annual, macro)
        np.testing.assert_allclose(fit.params, gls.params, rtol=1e-7)
        np.testing.assert_allclose(fit.series, gls.series, rtol=1e-9)
    big = T("y ~ c + i + obsnum()", penalty="lasso", rho=0.6, alpha=1e6).fit(annual, macro)
    const_trend = T("y ~ obsnum()", rho=0.6).fit(annual, macro)
    assert big.params[1] == 0 and big.params[2] == 0  # the indicators are penalised away
    np.testing.assert_allclose(big.params[[0, 3]], const_trend.params, rtol=1e-7)  # the constant and obsnum() are not penalised
    kept = T("y ~ c + i", penalty="lasso", rho=0.6, alpha=1e6, penalty_weights={"c": 0}).fit(annual, macro)
    np.testing.assert_allclose(kept.params, T("y ~ c", rho=0.6).fit(annual, macro).params.tolist() + [0.0], rtol=1e-7, atol=1e-12)


def test_elastic_net_meets_its_optimality_conditions(macro):
    """Karush-Kuhn-Tucker: for a non-zero coefficient the gradient of the smooth part equals alpha l1 w sign(b); for a
    zero one it is at most alpha l1 w in absolute value."""
    annual = macro.to_freq("Y")
    fit = T("y ~ c + i + g", rho=0.5).fit(annual, macro)
    X, C = fit.info["indicators"], fit.C
    SC = _ar1_cov(len(fit.series), 0.5) @ C.T
    W = _Whitened(fit.low_values, X, C, SC, np.array([0.0, 1.0, 1.0, 1.0]), True)
    for alpha in (0.5, 0.05, 0.005):
        b = _elastic_net_at(W, alpha, 0.5)
        grad = W.A.T @ (W.tr - W.A @ b) / W.m - alpha * 0.5 * W.w * b
        nz = b != 0
        np.testing.assert_allclose(grad[nz], alpha * 0.5 * W.w[nz] * np.sign(b[nz]), atol=1e-8)
        assert np.all(np.abs(grad[~nz]) <= alpha * 0.5 * W.w[~nz] + 1e-8)


def test_sparse_chow_lin_keeps_the_signal_and_beats_unpenalised_gls():
    wins = 0
    for seed in range(6):
        q, a, y, formula = _stationary(seed)
        sparse = T(formula, method="sparse-chow-lin").fit(a, q)
        full = T(formula).fit(a, q)
        assert sparse.params[1] != 0 and sparse.params[2] != 0
        assert sparse.check < 1e-8
        rmse = [np.sqrt(np.mean((f.series.to_numpy() - y) ** 2)) for f in (sparse, full)]
        wins += rmse[0] < rmse[1]
        assert sparse.info["penalty"]["nonzero"] < 15
    assert wins >= 5
    adaptive = T(formula, method="sparse-chow-lin-adaptive").fit(a, q)
    assert adaptive.params[1] != 0 and adaptive.params[2] != 0 and adaptive.info["penalty"]["refit"]


def test_tuning_rules_summary_and_uncertainty(macro):
    annual = macro.to_freq("Y")
    q, a, _, formula = _stationary(3)
    for tuning in ("bic", "aic", "rolling"):
        fit = T(formula, penalty="lasso", tuning=tuning).fit(a, q)
        assert fit.info["penalty"]["tuning"] == tuning and fit.check < 1e-8
    rolling = T(formula, penalty="lasso", tuning="rolling").fit(a, q)
    assert "rolling_mse" in rolling.info["penalty"]["path"] and "rho_grid" in rolling.info["penalty"]["path"]
    ridge = T("y ~ c + i", penalty="ridge").fit(annual, macro)
    notes = " ".join(ridge.summary().notes)
    assert "Penalised GLS: ridge" in notes and "No standard errors" in notes
    assert np.isnan(ridge.cov).all()
    iv = ridge.intervals(0.9)
    assert (iv["upper"] >= iv["lower"]).all()
    with pytest.raises(pm.errors.NotSupportedError, match="no standard errors"):
        ridge.intervals(0.9, parameters=True)
    assert ridge.draws(20, seed=1).check() < 1e-8
    sparse = T("y ~ c + i + g", method="sparse-chow-lin").fit(annual, macro)
    assert "sparse Chow-Lin (Mosley, Eckley and Gibberd 2022)" in " ".join(sparse.summary().notes)
    assert np.isnan(sparse.cov).all() and sparse.info["penalty"]["df"] == np.sum(sparse.params != 0)
    assert sparse.provenance.spec["method"] == "sparse-chow-lin"


def test_penalty_arguments_are_checked():
    with pytest.raises(pm.SpecificationError, match="penalty= is for"):
        T("y ~ x", method="denton", penalty="lasso")
    with pytest.raises(pm.SpecificationError, match="for penalised fits"):
        T("y ~ x", alpha=0.1)
    with pytest.raises(pm.SpecificationError, match="l1_ratio is for"):
        T("y ~ x", penalty="lasso", l1_ratio=0.3)
    with pytest.raises(pm.SpecificationError, match="exact constraints"):
        T("y ~ x", penalty="ridge", soft=1.0)
    with pytest.raises(pm.SpecificationError, match="lasso by definition"):
        T("y ~ x", method="sparse-chow-lin", penalty="ridge")
    with pytest.raises(pm.SpecificationError, match="published estimator"):
        T("y ~ x", method="sparse-chow-lin", alpha=0.1)
    with pytest.raises(pm.SpecificationError, match="tuning is one of"):
        T("y ~ x", penalty="lasso", tuning="cv")
    q, a, _, _ = _stationary(0, p=3)
    with pytest.raises(pm.NotFoundError, match="penalty_weights names"):
        T("y ~ x0 + x1", penalty="lasso", penalty_weights={"x9": 1}).fit(a, q)


def test_dialog_writes_the_penalty():
    from pymetrix.commands.disaggregation import Disaggregate

    code = Disaggregate("y ~ c + i", "a", penalty="lasso", tuning="rolling").to_code()
    assert "penalty='lasso', tuning='rolling'" in code
    assert "penalty" not in Disaggregate("y ~ c", "a", method="denton", penalty="lasso").to_code()  # hidden for Denton
    assert "method='sparse-chow-lin'" in Disaggregate("y ~ c", "a", method="sparse-chow-lin").to_code()


# -- averages ---------------------------------------------------------------------------------------------------------


def test_average_meets_the_benchmarks_under_every_weighting(macro):
    annual = macro.to_freq("Y")
    specs = [T("y ~ c"), T("y ~ c + i"), T("y ~ c", method="fernandez"), T("y ~ c", method="denton")]
    for weights in ("equal", "validation", [1, 2, 3, 4], {"denton: y ~ c": 1, "chow-lin: y ~ c": 3}):
        avg = pm.average_disaggregations(specs, annual, macro, weights=weights)
        assert avg.check < 1e-8 and avg.weights.sum() == pytest.approx(1)
        np.testing.assert_allclose(avg.series, sum(avg.weights[n] * f.series for n, f in avg.fits.items()))
    assert avg.weights["fernandez: y ~ c"] == 0 and avg.weights["chow-lin: y ~ c"] == pytest.approx(0.75)
    val = pm.average_disaggregations(specs, annual, macro, weights="validation", origins=4)
    assert val.validation.shape == (4, 4)
    mse = (val.validation ** 2).mean()
    np.testing.assert_allclose(val.weights, (1 / mse) / (1 / mse).sum())
    years = annual["y"].dropna().index
    span = (str(years[4]), str(years[-1]))  # validation refits use only the values the averaged fits use
    inside = pm.average_disaggregations(specs, annual, macro, weights="validation", origins=3, span=span)
    trimmed = pm.average_disaggregations(specs, annual.select(span=span), macro, weights="validation", origins=3, span=span)
    pd.testing.assert_frame_equal(inside.validation, trimmed.validation)
    bic = pm.average_disaggregations(specs[:3], annual, macro, weights="bic")
    assert bic.weights.idxmax() in bic.fits
    with pytest.raises(pm.errors.NotSupportedError, match="no likelihood"):
        pm.average_disaggregations(specs, annual, macro, weights="bic")
    s = val.summary()
    assert "validation RMSE" in s.columns and any("not the high-frequency path" in n for n in s.notes)
    data = val.to_dataset(macro)
    rec = data.variables["y"].extra["disaggregation"]
    assert rec["method"] == "average" and rec["indicators"] == ["c", "i"] and set(rec["average"]) == set(val.fits)
    assert val.plot() is not None


def test_average_refuses_what_it_cannot_average(macro):
    annual = macro.to_freq("Y")
    specs = [T("y ~ c"), T("y ~ c", method="denton")]
    first = str(annual["y"].dropna().index[0])
    with pytest.raises(pm.SpecificationError, match="three or more"):
        pm.average_disaggregations(specs, annual, macro, weights="validation", origins=[first])
    with pytest.raises(pm.SpecificationError, match="two or more"):
        pm.average_disaggregations([T("y ~ c")], annual, macro)
    with pytest.raises(pm.SpecificationError, match="soft"):
        pm.average_disaggregations([T("y ~ c"), T("y ~ c", soft=1.0)], annual, macro)
    with pytest.raises(pm.SpecificationError, match="different series"):
        pm.average_disaggregations([T("y ~ c"), T("c ~ y")], annual, macro)
    with pytest.raises(pm.SpecificationError, match="same periods"):
        pm.average_disaggregations([T("y ~ c"), T("y ~ dlog(c)")], annual, macro)


@pytest.mark.slow
def test_sparse_beats_unpenalised_and_matches_its_own_best_in_pseudo_disaggregation():
    """Monte Carlo through pseudo_disaggregation (P7): 15 indicators, 2 relevant, 20 years. Sparse Chow-Lin's growth
    RMSE is below unpenalised Chow-Lin's on average, by more than three Monte Carlo standard errors."""
    diffs = []
    for seed in range(40):
        q, a, y, formula = _stationary(100 + seed)
        data = q.with_series(y=pd.Series(y, index=q.frame.index))
        study = pm.pseudo_disaggregation(data, [T(formula), T(formula, method="sparse-chow-lin")])
        t = study.table()["growth_rmse"].to_numpy()
        diffs.append(t[0] - t[1])
    diffs = np.array(diffs)
    assert diffs.mean() > 3 * diffs.std(ddof=1) / np.sqrt(len(diffs))
