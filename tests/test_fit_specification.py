"""One fitted specification that every refit consumes (``pymetrix.estimation.specification.FitSpecification``).

A refit re-estimates exactly what the original fit estimated: the equation and the method with its covariance
settings (clustered, or HAC with ``hac_lags``) and, for a likelihood model, its ``weight_kind``; the weights; and the
sample rule (requested start, row condition, levels and windows). A path that changes something on purpose (a
backtest origin moves the end, a rolling window the start, conformal training keeps the first rows, GETS deletes
terms, the specification grid varies a dimension) changes only that. Each path is checked here against fitting the
same equation directly, with the same options, on the same rows.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from pymetrix import VAR, Dataset, Equation, Restricted, backtest
from pymetrix.data import Sample
from pymetrix.errors import SpecificationError
from pymetrix.estimation import ML, OLS, Cluster, Logit
from pymetrix.estimation.specification import FitSpecification

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")

WHERE = "flag == 1"


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(11)
    n = 160
    index = pd.period_range("1980Q1", periods=n, freq="Q", name="time")
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    w = rng.integers(1, 4, size=n).astype(float)
    y = 1.0 + 0.6 * x - 0.3 * z + rng.normal(size=n) / np.sqrt(w)
    d = (0.4 * x + rng.logistic(size=n) > 0).astype(float)
    flag = (rng.uniform(size=n) > 0.15).astype(float)
    g = np.repeat(np.arange(n // 8), 8).astype(float)  # clusters of eight consecutive quarters
    frame = pd.DataFrame({"y": y, "x": x, "z": z, "w": w, "d": d, "flag": flag, "g": g, "noise": rng.normal(size=n)}, index=index)
    return Dataset.from_frame(frame)


# the fits whose specification every path must carry: (equation, method, weights)
CASES = {
    "clustered WLS": ("y ~ x + z + noise", lambda: OLS(cov=Cluster("g")), "w"),
    "HAC WLS": ("y ~ x + z + noise", lambda: OLS(cov="hac", hac_lags=3), "w"),
    "frequency-weighted logit": ("d ~ x + z", lambda: ML(weight_kind="frequency"), "w"),
}


def _fit(data, case, span=("1982Q1", None), where=WHERE):
    formula, method, weights = CASES[case]
    eq = Equation(formula, family=Logit()) if formula.startswith("d ") else Equation(formula)
    return eq.fit(data, span=span, where=where, method=method(), weights=weights)


def _direct(data, case, span, where=WHERE, rows=None, formula=None):
    """The same equation and options fitted directly; on ``rows`` only when given (by a flag series)."""
    f, method, weights = CASES[case]
    formula = formula or f
    eq = Equation(formula, family=Logit()) if formula.startswith("d ") else Equation(formula)
    if rows is not None:
        data = data.with_series(only=pd.Series(data.frame.index.isin(rows).astype(float), index=data.frame.index))
        where = f"({where}) * only == 1" if where else "only == 1"
    return eq.fit(data, span=span, where=where, method=method(), weights=weights)


def _same(a, b, rtol=1e-9):
    assert list(a.params.names) == list(b.params.names)
    np.testing.assert_allclose(np.asarray(a.params.values, float), np.asarray(b.params.values, float), rtol=rtol, atol=1e-12)
    np.testing.assert_allclose(np.asarray(a.params.se, float), np.asarray(b.params.se, float), rtol=rtol, atol=1e-12)
    assert list(a.resid.index) == list(b.resid.index)
    assert a.weights == b.weights
    assert type(a.method) is type(b.method) and getattr(a.method, "cov", None) == getattr(b.method, "cov", None)
    assert getattr(a.method, "hac_lags", None) == getattr(b.method, "hac_lags", None)
    assert getattr(a.method, "weight_kind", None) == getattr(b.method, "weight_kind", None)


# -- the specification ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("case", list(CASES))
def test_the_specification_records_what_was_estimated(data, case):
    fit = _fit(data, case)
    spec = FitSpecification.from_fit(fit)
    assert spec.kind == "equation" and spec.model is fit.equation and spec.method is fit.method
    assert (spec.start, spec.end, spec.where, spec.weights) == ("1982Q1", None, WHERE, "w")
    assert spec.weight_kind == ("frequency" if "logit" in case else "relative inverse variance")
    _same(spec.refit(data), fit)  # refitted on the same data: the same fit
    _same(spec.refit(data, span=("1985Q1", "2010Q4")), _direct(data, case, ("1985Q1", "2010Q4")))


def test_the_specification_is_still_importable_from_forecasting():
    from pymetrix.forecasting import FitSpecification as Old

    assert Old is FitSpecification


def test_a_combined_sample_is_refitted_whole_but_cannot_move(data):
    sample = Sample(start="1982Q1", where=WHERE) & Sample(end="2015Q4")
    fit = Equation("y ~ x").fit(data, span=sample)
    spec = FitSpecification.from_fit(fit)
    assert spec.combined is not None
    _same(spec.refit(data), fit)
    with pytest.raises(SpecificationError, match="combines samples"):
        spec.refit(data, span=("1990Q1", "2000Q4"))
    with pytest.raises(SpecificationError, match="combines samples"):
        backtest(fit, data, ("2010Q1", "2010Q4"), horizon=1)


def test_an_active_sample_is_kept_as_a_rule(data):
    fit = Equation("y ~ x").fit(data.with_sample(Sample(start="1990Q1", where=WHERE)), method=OLS(cov="hac", hac_lags=2))
    spec = FitSpecification.from_fit(fit)
    assert (spec.start, spec.where) == ("1990Q1", WHERE)
    _same(spec.refit(data), fit)  # on data without the active sample: the same rows


def test_refits_refuse_data_without_the_weights_or_the_condition(data):
    spec = FitSpecification.from_fit(_fit(data, "HAC WLS"))
    with pytest.raises(SpecificationError, match="weights"):
        spec.refit(Dataset.from_frame(data.frame.drop(columns=["w"])))
    with pytest.raises(SpecificationError, match="row condition"):
        spec.refit(Dataset.from_frame(data.frame.drop(columns=["flag"])))


# -- each refit path ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("window", [None, 60])
def test_backtest_refits_carry_everything(data, case, window):
    from pymetrix.forecasting import _refit

    fit = _fit(data, case)
    refit, spec = _refit(fit, window)
    origin = pd.Period("2010Q4", freq="Q")
    start = "1982Q1" if window is None else str(origin - window + 1)
    _same(refit(data, origin), _direct(data, case, (start, "2010Q4")))
    bt = backtest(fit, data, ("2010Q4", "2011Q1"), horizon=1, window=window)
    assert bt.provenance.spec["fit specification"] == spec.to_dict()


def test_a_restricted_var_is_backtested_under_its_restrictions(data):
    restriction = Restricted(block_exogenous=["x"])
    fit = VAR(["x", "z"], lags=2).fit(data, span=("1981Q1", "2010Q4"), method=restriction)
    spec = FitSpecification.from_fit(fit)
    assert spec.kind == "var" and spec.method is restriction
    again = spec.refit(data, span=("1981Q1", "2012Q4"))
    direct = VAR(["x", "z"], lags=2).fit(data, span=("1981Q1", "2012Q4"), method=restriction)
    np.testing.assert_allclose(again.estimate.B, direct.estimate.B, rtol=1e-12)
    bt = backtest(fit, data, ("2012Q4", "2012Q4"), horizon=1)
    fc = direct.forecast(data, ("2013Q1", "2013Q1")).frame
    row = bt.errors.set_index("variable")
    assert row.loc["x", "forecast"] == pytest.approx(float(fc["x"].iloc[0]), rel=1e-10)


@pytest.mark.parametrize("case", list(CASES))
def test_conformal_training_refits_carry_everything(data, case):
    from pymetrix.ml_conformal import _refit, _sample

    fit = _fit(data, case)
    sample = _sample(fit)
    train = sample[:90]
    again = _refit(fit, data, train)
    _same(again, _direct(data, case, (str(train[0]), str(train[-1]))))
    assert list(again.resid.index) == list(train)


def test_conformal_intervals_come_from_the_carried_specification(data):
    from pymetrix.ml_conformal import conformal

    fit = Equation("y ~ x + z + noise").fit(data, where=WHERE, method=OLS(cov="hac", hac_lags=3))
    out = conformal(fit, data, ("2018Q1", "2019Q4"), calibration=0.25)
    train = fit.resid.index[: len(fit.resid) - int(round(0.25 * len(fit.resid)))]
    direct = Equation("y ~ x + z + noise").fit(data, span=(str(train[0]), str(train[-1])), where=WHERE,
                                               method=OLS(cov="hac", hac_lags=3))
    np.testing.assert_allclose(out.frame["forecast"].to_numpy(float),
                               direct.predict(data, ("2018Q1", "2019Q4")).to_numpy(float), rtol=1e-10)


@pytest.mark.parametrize("case", ["clustered WLS", "HAC WLS"])
def test_gets_keeps_the_fitted_gums_specification(data, case):
    from pymetrix.gets import gets

    fit = _fit(data, case)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sel = gets(fit, data, diagnostics=None)
    _same(sel.gum, fit)
    kept = [c for c in sel.kept if c != "const"]
    formula = "y ~ " + (" + ".join(kept) if kept else "1")
    _same(sel.fit, _direct(data, case, ("1982Q1", None), formula=formula, rows=fit.resid.index))
    assert "noise" in sel.deleted  # the search ran on the weighted model and deleted the irrelevant term


def test_gets_refuses_a_gum_it_would_estimate_differently(data):
    from pymetrix.gets import gets

    logit = _fit(data, "frequency-weighted logit")
    with pytest.raises(SpecificationError, match="least squares"):
        gets(logit, data)


@pytest.mark.parametrize("case", list(CASES))
def test_rolling_and_recursive_windows_carry_everything(data, case):
    formula, method, weights = CASES[case]
    eq = Equation(formula, family=Logit()) if formula.startswith("d ") else Equation(formula)
    rolling = eq.fit_rolling(data, 60, span=("1982Q1", None), method=method(), where=WHERE, weights=weights, step=40)
    for end, fit in rolling.fits.items():
        _same(fit, _direct(data, case, (str(end - 59), str(end))))
    recursive = eq.fit_recursive(data, min_obs=60, span=("1982Q1", None), method=method(), where=WHERE, weights=weights, step=40)
    for end, fit in recursive.fits.items():
        _same(fit, _direct(data, case, ("1982Q1", str(end))))


@pytest.mark.parametrize("case", list(CASES))
def test_the_specification_grid_keeps_the_fitted_bases_specification(data, case):
    from pymetrix import specification_grid

    fit = _fit(data, case)
    grid = specification_grid(fit, data, vary={"sample": [("1982Q1", "2005Q4"), ("1990Q1", None)]}, quantity="x",
                              keep_fits=True)
    fits = [f for f in grid.fits if f is not None]
    assert len(fits) == 3  # the two samples, and the base beside them
    _same(fits[-1], fit)
    for span, match in zip([("1982Q1", "2005Q4"), ("1990Q1", None)], fits[:2]):
        _same(match, _direct(data, case, span))


def test_the_specification_grid_chooses_lags_with_the_fitted_bases_rows_and_weights(data):
    from pymetrix import specification_grid

    fit = Equation("y ~ x + z").fit(data, span=("1982Q1", None), where=WHERE, method=OLS(), weights="w")
    grid = specification_grid(fit, data, vary={"lags": ["aic"]}, quantity="x", keep_fits=True, max_lags=4)
    chosen = [f for f in grid.fits if f is not None][0]
    search = Equation("y ~ x + z").select_lags(data, max_lags=4, span=("1982Q1", None), where=WHERE, weights="w")
    unweighted = Equation("y ~ x + z").select_lags(data, max_lags=4, span=("1982Q1", None))
    assert not search.table.to_frame().equals(unweighted.table.to_frame())  # the row condition and weights change the criteria
    assert chosen.equation.text == search.equation("aic").text
    assert "where flag == 1, weighted by w" in " ".join(search.table.notes)
    _same(chosen, Equation(chosen.equation.text).fit(data, span=("1982Q1", None), where=WHERE, method=OLS(), weights="w"))


def test_the_specification_grid_keeps_a_bayesian_vars_prior(data):
    from pymetrix import specification_grid
    from pymetrix.estimation import Bayes
    from pymetrix.bvar import Minnesota

    fit = VAR(["x", "z"], lags=1).fit(data, span=("1981Q1", None), method=Bayes(prior=Minnesota(tightness=0.05)))
    grid = specification_grid(fit, data, vary={"lags": [1, 2]}, quantity=lambda f: float(f.estimate.B[1, 0]), keep_fits=True)
    two = [f for f in grid.fits if f is not None and f.lags == 2][0]
    direct = VAR(["x", "z"], lags=2).fit(data, span=("1981Q1", None), method=Bayes(prior=Minnesota(tightness=0.05)))
    np.testing.assert_allclose(two.estimate.B, direct.estimate.B, rtol=1e-10)


def test_the_equation_bootstrap_uses_the_fits_rows_and_covariance_or_refuses(data):
    fit = Equation("y ~ x + z").fit(data, span=("1982Q1", None), where=WHERE, method=OLS(cov="hac", hac_lags=3))
    boot = fit.bootstrap(draws=19, seed=1)
    np.testing.assert_allclose(boot.estimate, fit.params.values, rtol=1e-12)
    np.testing.assert_allclose(boot.se, fit.params.se, rtol=1e-12)
    assert boot.bootstrap is not None
    for case in ("clustered WLS", "HAC WLS"):
        with pytest.raises(SpecificationError, match="weights"):
            _fit(data, case).bootstrap(draws=9)


def test_the_nowcast_backtest_keeps_a_fitted_bridges_start():
    from pymetrix.nowcast import Bridge
    from pymetrix.nowcast_backtest import _model

    rng = np.random.default_rng(5)
    months = pd.period_range("2010-01", "2020-12", freq="M", name="time")
    quarters = pd.period_range("2010Q1", "2020Q4", freq="Q", name="time")
    x = rng.normal(size=len(months))
    g = 1.0 + 1.2 * x.reshape(-1, 3).mean(axis=1) + rng.normal(scale=0.3, size=len(quarters))
    low = Dataset.from_frame(pd.DataFrame({"g": g}, index=quarters))
    high = Dataset.from_frame(pd.DataFrame({"x": x}, index=months))
    bridge = Bridge("g ~ x", method=OLS(cov="hac", hac_lags=2))
    fitted = bridge.fit(low, high, span=("2013Q1", "2019Q4"))
    model = _model(fitted, "g")
    assert model.start == "2013Q1"
    again = model.fit(low, high)
    direct = bridge.fit(low, high, span=("2013Q1", "2020Q4"))
    np.testing.assert_allclose(again.equation.params.values, direct.equation.params.values, rtol=1e-12)
    assert again.equation.resid.index[0] == pd.Period("2013Q1", freq="Q")
    assert _model(bridge, "g").start is None  # a specification: the data's own sample


# -- status and uncertainty in summaries and exports ------------------------------------------------------------------


def test_summaries_say_how_the_standard_errors_were_computed(data):
    clustered = _fit(data, "clustered WLS")
    groups = data.frame.loc[clustered.resid.index, "g"].nunique()
    assert f"standard errors clustered by g ({groups} clusters)" in clustered.summary().notes[0]
    assert clustered.provenance.resolved["clusters"] == {"g": groups}
    rolling = Equation("y ~ x").fit_rolling(data, 60, method=OLS(cov="hac"), weights="w", step=40)
    notes = " ".join(rolling.summary().notes)
    assert "HAC standard errors" in notes and "HAC lags chosen in each window" in notes and "Weights: w" in notes
    from pymetrix.gets import gets

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sel = gets(_fit(data, "HAC WLS"), data, diagnostics=None)
    notes = " ".join(sel.summary().notes)
    assert "Standard errors of the final model: HAC standard errors" in notes and "on the weighted model" in notes


def test_a_summary_says_when_the_fit_did_not_converge(data):
    from dataclasses import replace

    from pymetrix.bootstrap import bootstrap_equation
    from pymetrix.metadata import NOT_CONVERGED

    fit = Equation("y ~ x").fit(data)
    stuck = replace(fit, provenance=replace(fit.provenance, converged=False))
    assert bootstrap_equation(stuck, draws=9).summary().notes[0] == NOT_CONVERGED
    from pymetrix.ml_conformal import conformal

    assert conformal(stuck, data, ("2015Q1", "2015Q4")).summary().notes[0] == NOT_CONVERGED


def test_the_report_appendix_gives_status_and_uncertainty(data):
    from pymetrix.report import Report

    report = Report("specification")
    report.add(_fit(data, "clustered WLS"), caption="clustered")
    report.add(_fit(data, "HAC WLS"), caption="hac")
    report.add(Equation("y ~ x").fit(data).bootstrap(draws=9), caption="boot")
    table = report._appendix()
    assert table.columns[-2:] == ["converged", "uncertainty"]
    rows = {r[0]: r for r in table.rows}
    groups = data.frame.loc[_fit(data, "clustered WLS").resid.index, "g"].nunique()
    assert rows["clustered"][-1] == f"clustered by g ({groups} clusters)" and rows["clustered"][-2] == "not iterative"
    report.add(_fit(data, "frequency-weighted logit"), caption="logit")
    assert {r[0]: r for r in report._appendix().rows}["logit"][-2] == "yes"
    assert rows["hac"][-1] == "HAC (Newey-West), 3 lags"
    assert rows["boot"][-1].startswith("pairs bootstrap") and "9 draws" in rows["boot"][-1]


# -- forecast options that cannot be applied are refused ----------------------------------------------------------------


def test_univariate_models_refuse_static_forecasts():
    from pymetrix.ets import ExponentialSmoothing

    macro = Dataset.example("sample_macro")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ExponentialSmoothing("y").fit(macro, span=(None, "2020Q4"))
    assert len(fit.forecast(macro, ("2021Q1", "2021Q4")).frame) == 4
    with pytest.raises(SpecificationError, match="dynamic"):
        fit.forecast(macro, ("2021Q1", "2021Q4"), dynamic=False)


def test_bma_refuses_dynamic_forecasts_it_cannot_make():
    from pymetrix import BMA

    macro = Dataset.example("sample_macro")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        own = BMA("dlog(c)", ["dlog(y)", "dlog(c)[-1]"]).fit(macro, span=(None, "2015Q4"))
        other = BMA("dlog(c)", ["dlog(y)", "dlog(i)"]).fit(macro, span=(None, "2015Q4"))
    with pytest.raises(SpecificationError, match="static"):
        own.forecast(macro, ("2016Q1", "2016Q4"), dynamic=True)
    one = own.forecast(macro, ("2016Q1", "2016Q1"), dynamic=True).frame  # one period: static and dynamic agree
    assert float(one["forecast"].iloc[0]) == pytest.approx(float(own.forecast(macro, ("2016Q1", "2016Q1")).frame["forecast"].iloc[0]))
    assert len(other.forecast(macro, ("2016Q1", "2016Q4"), dynamic=True).frame) == 4  # no lag of the outcome: the same


def test_mean_group_cce_and_principal_components_say_how_they_were_made():
    from pymetrix import PCA, cce, mean_group

    rng = np.random.default_rng(3)
    rows = [{"unit": u, "time": t} for u in "ABCDEF" for t in range(1990, 2020)]
    frame = pd.DataFrame(rows)
    frame["x"] = rng.normal(size=len(frame))
    frame["y"] = 1 + 0.5 * frame["x"] + rng.normal(size=len(frame))
    panel = Dataset.from_frame(frame, entity="unit", time="time", freq="Y")
    for fit, says in [(mean_group(panel, "y", ["x"]), "nonparametric standard errors"),
                      (cce(panel, "y", ["x"]), "nonparametric standard errors"),
                      (cce(panel, "y", ["x"], pooled=True), "Pesaran's (2006) nonparametric variance")]:
        notes = " ".join(fit.summary().notes)
        assert "closed form (no iteration)" in notes and f"Uncertainty: {says}" in notes
    one = frame[frame.unit == "A"].assign(time=lambda f: pd.PeriodIndex(f.time, freq="Y")).set_index("time")[["x", "y"]]
    components = PCA(["x", "y"], n=1).fit(Dataset.from_frame(one))
    assert "no standard errors" in " ".join(components.summary().notes)
