"""Tail forecasts on a panel against simpler baselines, and joint tail frequencies (issue #33): independent and
correlated draws with identical margins, each model's forecast rebuilt by hand, past-only origins with late releases
and missing countries, matched cells and exclusions, the bootstrap bands and the decision rule."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, evaluate_tail_models, joint_tail_frequencies
from pymetrix.errors import NotFoundError, SpecificationError

START = pd.Period("1990Q1", freq="Q")


def _panel(N=4, T=90, seed=0, missing_until=None):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(N):
        x = rng.normal(0, 0.5, T)
        y = np.zeros(T)
        for t in range(1, T):
            y[t] = 2 + 0.4 * i - 0.5 * x[t - 1] + (1 + 0.5 * max(x[t - 1], -1.5)) * rng.normal()
        rows += [(f"c{i}", START + t, y[t], x[t]) for t in range(T)]
    frame = pd.DataFrame(rows, columns=["country", "time", "g", "nfci"])
    if missing_until is not None:  # the last country's data start late
        late = (frame["country"] == f"c{N - 1}") & (frame["time"] < pd.Period(missing_until, freq="Q"))
        frame.loc[late, ["g", "nfci"]] = np.nan
    return frame


def _data(frame):
    return Dataset.from_frame(frame, time="time", entity="country")


@pytest.mark.reference("joint_tail_frequencies", ref="SciPy's bivariate normal distribution function "
                       "(scipy.stats.multivariate_normal.cdf) at the two 5% quantiles", what="joint breach frequencies of "
                       "independent and correlated draws with identical margins", tol="three binomial standard errors")
def test_independent_and_correlated_draws_with_identical_margins():
    from scipy import stats

    rng = np.random.default_rng(1)
    n = 200_000
    z = rng.standard_normal((n, 2))
    rho = 0.8
    independent = pd.DataFrame(z, columns=["gdp", "credit"])
    correlated = pd.DataFrame({"gdp": z[:, 0], "credit": rho * z[:, 0] + np.sqrt(1 - rho**2) * z[:, 1]})
    cut = stats.norm.ppf(0.05)
    a = joint_tail_frequencies(independent, {"gdp": cut, "credit": cut})
    b = joint_tail_frequencies(correlated, {"gdp": cut, "credit": cut})
    # the same margins...
    for jf in (a, b):
        assert np.allclose(jf.marginal["frequency"], 0.05, atol=3 * jf.marginal["std error"].max())
    # ...and different joint frequencies: the product of the margins, and the bivariate normal's
    assert a.joint == pytest.approx(0.0025, abs=3 * a.joint_se) and a.ratio == pytest.approx(1, abs=0.25)
    exact = stats.multivariate_normal(mean=[0, 0], cov=[[1, rho], [rho, 1]]).cdf([cut, cut])
    assert b.joint == pytest.approx(exact, abs=3 * b.joint_se) and b.ratio > 5
    assert b.pairs.loc["gdp", "credit"] == b.joint and b.pairs.loc["gdp", "gdp"] == b.marginal.loc["gdp", "frequency"]
    # levels set each threshold at the variable's own quantile in the draws
    lv = joint_tail_frequencies(correlated, levels={"gdp": 0.05, "credit": 0.05})
    assert lv.marginal["frequency"].tolist() == pytest.approx([0.05, 0.05], abs=1e-4)
    assert "do not give the joint one" in str(b.summary())
    with pytest.raises(SpecificationError, match="one of them"):
        joint_tail_frequencies(correlated)
    with pytest.raises(NotFoundError, match="'gap'"):
        joint_tail_frequencies(correlated, {"gap": 0})


@pytest.mark.reference("evaluate_tail_models", ref="hand calculation: each forecast rebuilt from the targets known at its "
                       "origin (empirical quantile; quantile regression; a common-intercept quantile regression for a large "
                       "penalty)", what="historical, country and pooled tail forecasts at past-only origins", tol="1e-8")
def test_each_models_forecast_by_hand():
    frame = _panel()
    data = _data(frame)
    ev = evaluate_tail_models(data, "g", ["nfci"], origins=("2005Q1", "2006Q4"), horizons=(2,), level=0.1,
                              penalties=(1e6,), draws=49, future="point")
    f = ev.forecasts.set_index(["entity", "origin", "horizon", "model"])
    o, h, e = pd.Period("2006Q1", freq="Q"), 2, "c1"
    one = frame[frame["country"] == e].set_index("time")
    target = one["g"].shift(-h)  # the value h ahead
    known = [t for t in one.index if t + h <= o and not np.isnan(target[t])]
    ys, xs = target[known].to_numpy(), one.loc[known, "nfci"].to_numpy()
    assert f.loc[(e, o, h, "historical"), "forecast"] == pytest.approx(np.quantile(ys, 0.1, method="inverted_cdf"))
    import statsmodels.api as sm

    beta = sm.QuantReg(ys, sm.add_constant(xs)).fit(q=0.1).params
    assert f.loc[(e, o, h, "country"), "forecast"] == pytest.approx(beta[0] + beta[1] * one.loc[o, "nfci"], abs=1e-5)
    # every country's known targets together
    pooled = []
    for c, g in frame.groupby("country"):
        s = g.set_index("time")
        t2 = s["g"].shift(-h)
        pooled += [(t2[t], s.loc[t, "nfci"]) for t in s.index if t + h <= o and not np.isnan(t2[t])]
    py, px = np.array(pooled).T
    assert f.loc[(e, o, h, "pooled historical"), "forecast"] == pytest.approx(np.quantile(py, 0.1, method="inverted_cdf"))
    # a huge penalty shrinks the countries' effects away: one intercept for all
    common = sm.QuantReg(py, sm.add_constant(px)).fit(q=0.1).params
    assert f.loc[(e, o, h, "pooled, penalty 1e+06"), "forecast"] == pytest.approx(common[0] + common[1] * one.loc[o, "nfci"], abs=1e-4)
    # the actual is the target at the origin, and the loss the quantile loss
    row = f.loc[(e, o, h, "country")]
    assert row["actual"] == pytest.approx(target[o])
    u = row["actual"] - row["forecast"]
    assert row["loss"] == pytest.approx(u * (0.1 - (u < 0))) and row["breach"] == (u < 0)


def test_losses_bands_coverage_pooling_and_the_decision():
    data = _data(_panel(N=4, T=100, seed=3))
    ev = evaluate_tail_models(data, "g", ["nfci"], origins=("2004Q1", "2013Q4"), horizons=(1, 4), penalties=(1, 10),
                              draws=199, seed=2)
    t = ev.losses()
    cells = ev.forecasts[ev.forecasts["matched"]]
    for (h, m), g in cells.groupby(["horizon", "model"]):
        r = t[(t["horizon"] == h) & (t["model"] == m)].iloc[0]
        assert r["mean loss"] == pytest.approx(g["loss"].mean()) and r["cells"] == len(g)
        assert (r["std error"] > 0) and r["5%"] <= r["mean loss"] <= r["95%"]
    ref = t[t["model"] == "historical"]
    assert (ref["difference"] == 0).all() and (ref["difference 5%"] == 0).all()
    d = ev.decision()
    assert set(d["verdict"]) <= {"improves", "keep historical"}
    assert ((d["verdict"] == "improves") == (d["difference 95%"] < 0)).all()
    assert set(ev.pooling()["model"]) == {"country", "pooled", "pooled, penalty 1", "pooled, penalty 10"}
    cov = ev.coverage()
    assert ((cov["hit rate"] >= 0) & (cov["hit rate"] <= 1)).all() and cov["kupiec p"].between(0, 1).all()
    assert list(ev.by_entity(1).columns) == list(ev.models)
    j = ev.joint("pooled")
    assert set(j.columns) >= {"at least", "observed", "independent"} and (j["at least"] >= 1).all()
    assert int(ev.matched.sum()) == len(cells) / len(ev.models)
    # the same seed gives the same bands
    again = evaluate_tail_models(data, "g", ["nfci"], origins=("2004Q1", "2013Q4"), horizons=(1, 4), penalties=(1, 10),
                                 draws=199, seed=2)
    pd.testing.assert_frame_equal(again.losses(), t)
    assert "Tail models against simpler baselines" in str(ev.summary())


def test_no_future_data_leaks_and_late_releases_and_missing_countries_are_recorded():
    frame = _panel(N=4, T=90, seed=5, missing_until="2003Q1")
    kw = dict(origins=("2002Q1", "2006Q4"), horizons=(1, 4), release_lags={"c2": 2}, draws=19, min_obs=20)
    ev = evaluate_tail_models(_data(frame), "g", ["nfci"], **kw)
    # replacing every value after a cutoff leaves the forecasts made by then unchanged
    cut = pd.Period("2004Q2", freq="Q")
    poisoned = frame.copy()
    later = poisoned["time"] > cut
    poisoned.loc[later, "g"] = 1e6
    poisoned.loc[later, "nfci"] = -1e6
    ev2 = evaluate_tail_models(_data(poisoned), "g", ["nfci"], **kw)
    a = ev.forecasts[ev.forecasts["origin"] <= cut].set_index(["entity", "origin", "horizon", "model"])["forecast"]
    b = ev2.forecasts[ev2.forecasts["origin"] <= cut].set_index(["entity", "origin", "horizon", "model"])["forecast"]
    pd.testing.assert_series_equal(a, b)
    # c2 publishes two periods late: it conditions on its data of two periods before the origin
    f = ev.forecasts
    c2 = f[(f["entity"] == "c2") & (f["model"] == "historical")]
    assert ((c2["origin"] - c2["period"]).apply(lambda d: d.n) == 2).all()
    other = f[(f["entity"] == "c0") & (f["model"] == "historical")]
    assert (other["origin"] == other["period"]).all()
    # c3's data start in 2003: its early origins have too little history, and are excluded and counted
    ex = ev.exclusions
    assert ex.loc["c3", "too little history"] > 0 and ex.loc[["c0", "c1", "c2"], "too little history"].sum() == 0
    assert not f[(f["entity"] == "c3") & (f["origin"] < pd.Period("2006Q1", freq="Q"))]["matched"].any()
    # c3's early targets are missing (its data start late): no outcome; the others' are all known (data to 2012)
    assert ex.loc["c3", "no outcome"] > 0 and ex.loc[["c0", "c1", "c2"], "no outcome"].sum() == 0
    assert ev.matched.loc[1] == f[(f["model"] == "historical") & f["matched"] & (f["horizon"] == 1)].shape[0]
    assert ev.provenance.spec["release_lags"] == {"c2": 2}


def test_a_missing_regressor_at_the_origin_is_an_exclusion_and_bad_arguments_are_refused():
    frame = _panel(N=3, T=80, seed=7)
    gap = (frame["country"] == "c1") & (frame["time"] == pd.Period("2003Q2", freq="Q"))
    frame.loc[gap, "nfci"] = np.nan
    data = _data(frame)
    ev = evaluate_tail_models(data, "g", ["nfci"], origins=("2003Q1", "2004Q4"), draws=9)
    assert ev.exclusions.loc["c1", "regressors missing"] == 1
    assert not ev.forecasts.set_index(["entity", "origin", "model"]).loc[("c1", pd.Period("2003Q2", freq="Q"), "historical"), "matched"]
    hist = evaluate_tail_models(data, "g", origins=("2003Q1", "2004Q4"), models=("historical", "pooled historical"), draws=9)
    assert hist.exclusions.to_numpy().sum() == 0  # no regressors: nothing missing
    with pytest.raises(SpecificationError, match="need regressors"):
        evaluate_tail_models(data, "g", origins=("2003Q1", "2004Q4"))
    with pytest.raises(SpecificationError, match="a model is one of"):
        evaluate_tail_models(data, "g", ["nfci"], origins=("2003Q1", "2004Q4"), models=("garch",))
    with pytest.raises(NotFoundError, match="'zz'"):
        evaluate_tail_models(data, "g", ["nfci"], origins=("2003Q1", "2004Q4"), release_lags={"zz": 1})
    with pytest.raises(SpecificationError, match="panel"):
        evaluate_tail_models(Dataset.from_frame(pd.DataFrame({"g": np.arange(10.0)}, index=pd.period_range("2000Q1", periods=10, freq="Q"))),
                             "g", origins=("2001Q1", "2001Q4"), models=("historical",))


def test_the_call_records_saves_and_replays(tmp_path):
    from pymetrix.commands import Session, load_project, save_project

    s = Session()
    s.objects["panel"] = _data(_panel(N=3, T=70, seed=9))
    s.run_code("ev = evaluate_tail_models(panel, 'g', ['nfci'], origins=('2003Q1', '2004Q4'), draws=19, seed=1)")
    assert s.history[-1].command.function == "pymetrix:evaluate_tail_models"
    reopened = load_project(save_project(s, tmp_path / "tails.pymx"))
    pd.testing.assert_frame_equal(reopened["ev"].losses(), s["ev"].losses())
