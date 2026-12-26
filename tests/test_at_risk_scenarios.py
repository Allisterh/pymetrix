"""At-risk scenarios (phase 5 of docs/design/growth-at-risk.md): the conditions moved with the coefficients held, the
mixture of distributions behind correlated shocks, the ScenarioSet with its densities, and the dialog."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

from pymetrix import at_risk
from pymetrix.errors import NotFoundError, SpecificationError
from pymetrix.stats.predictive import Mixture, Predictive

sys.path.insert(0, str(Path(__file__).parent))
from _gallery import _gar_data  # noqa: E402


@pytest.fixture(scope="module")
def gar():
    return at_risk(_gar_data(), "g", ["nfci"], horizons=(1, 4))


@pytest.fixture(scope="module")
def two():
    rng = np.random.default_rng(4)
    data = _gar_data()
    frame = data.frame.assign(credit=rng.normal(size=len(data.frame)).cumsum() * 0.2)
    from pymetrix import Dataset

    return at_risk(Dataset.from_frame(frame), "g", ["nfci", "credit"], horizons=(1, 4), fit="normal")


# -- the scenario ------------------------------------------------------------------------------------------------------


@pytest.mark.reference("at_risk", "ScenarioDensity", ref="by construction", what="a scenario with nothing moved is the model's prediction", tol="0")
def test_nothing_moved_is_the_baseline(gar):
    s = gar.scenario()
    assert s.period == gar.design.index[-1] and s.described() == "the conditions as they are"
    for h in gar.horizons:
        assert s.predictives[h] is s.baselines[h]
        np.testing.assert_array_equal(s.quantiles.loc[h].to_numpy(), gar.quantiles(h).iloc[-1].to_numpy())
    assert (s.change().abs().to_numpy() == 0).all()
    r = gar.at_risk(4).iloc[-1]
    assert s.risk().loc[4, "lower at risk"] == r["at risk"] and s.risk().loc[4, "expected shortfall"] == r["expected shortfall"]


@pytest.mark.reference("at_risk", "ScenarioDensity", ref="by construction: the quantile regressions' coefficients",
                       what="moved conditions: set, scale (the IMF's X(1 + s)) and shift; quantiles and the refitted distribution", tol="1e-12")
def test_the_moved_quantiles_and_the_refit(two):
    p = "2010Q2"
    s = two.scenario(set={"credit": 0.3}, scale={"credit": 0.5}, shift={"nfci": {1: 0.4, 4: 1.2}, "credit": -0.1}, period=p, below=1.0, above=3.0)
    x = two.design.loc[p]
    for h, dn in ((1, 0.4), (4, 1.2)):
        want = np.array([x["nfci"] + dn, 0.3 * 1.5 - 0.1])
        np.testing.assert_allclose(s.conditions.loc[h].to_numpy(), want, atol=1e-15)
        qs = np.sort([float(two.fits[(h, q)].params.values @ np.r_[1.0, want]) for q in two.levels])
        np.testing.assert_allclose(s.quantiles.loc[h].to_numpy(), qs, atol=1e-12)
        idx = [two.levels.index(m) for m in two.matched]
        ref = Predictive.fit(two.matched, qs[idx], "normal")
        np.testing.assert_allclose(s.predictives[h].params, ref.params, atol=1e-10)
        assert s.risk().loc[h, "P(< 1)"] == pytest.approx(ref.cdf(1.0), abs=1e-10)
        assert s.risk().loc[h, "P(> 3)"] == pytest.approx(1 - ref.cdf(3.0), abs=1e-10)
    assert s.baseline_conditions.equals(x.astype(float).rename(None)) or np.allclose(s.baseline_conditions, x)
    assert list(s.frame.columns[:5]) == ["q0.05", "q0.25", "q0.5", "q0.75", "q0.95"]
    assert "credit set to 0.3" in s.described() and "credit times (1 + 0.5)" in s.described()
    pr = s.probability(below=0.0)
    assert list(pr.columns) == ["P(< 0), scenario", "P(< 0), baseline"]


def test_a_path_from_another_model_and_held_modes(gar):
    path = gar.design["nfci"] * 0 + 0.75
    s = gar.scenario(set={"nfci": path}, period="2010Q1", mode={4: 2.0})
    assert (s.conditions["nfci"] == 0.75).all()
    assert s.predictives[4].mode() == pytest.approx(2.0, abs=1e-6)
    assert s.predictives[1].mode() != pytest.approx(2.0, abs=1e-3)
    with pytest.raises(SpecificationError, match="no value at"):
        gar.scenario(set={"nfci": path.iloc[:5]}, period="2010Q1")


def test_the_refusals(gar):
    with pytest.raises(NotFoundError, match="not a regressor"):
        gar.scenario(shift={"nope": 1})
    with pytest.raises(SpecificationError, match="mapping of regressor"):
        gar.scenario(shift=1.0)
    with pytest.raises(SpecificationError, match="give covariance"):
        gar.scenario(draws=10)
    with pytest.raises(SpecificationError, match="'sample'"):
        gar.scenario(covariance="other")
    with pytest.raises(SpecificationError, match="positive semi-definite"):
        gar.scenario(covariance=[[-1.0]])
    with pytest.raises(SpecificationError, match="not estimated|horizon 2"):
        gar.scenario(horizons=(2,))
    with pytest.raises(SpecificationError, match="entity="):
        gar.scenario(entity="x")
    with pytest.raises(SpecificationError, match="has stray|takes"):
        gar.scenarios({"x": {"shfit": {"nfci": 1}}})


# -- the mixture -------------------------------------------------------------------------------------------------------


@pytest.mark.reference("ScenarioDensity", ref="closed forms of a two-normal mixture; quadrature of x f(x) for skewed-t mixtures",
                       what="the mixture of predictive distributions: quantiles, distribution, shortfall, longrise, moments",
                       tol="1e-8 (normal); 1e-6 (skewed t, 5+ degrees of freedom)")
def test_the_mixture():
    a, b = Predictive("normal", (0, 1)), Predictive("normal", (3, 0.5))
    m = Mixture((a, b), (0.3, 0.7))
    q = m.quantile([0.05, 0.5, 0.95])
    np.testing.assert_allclose(0.3 * stats.norm.cdf(q) + 0.7 * stats.norm.cdf(q, 3, 0.5), [0.05, 0.5, 0.95], atol=1e-10)
    lo, hi = q[0], q[2]
    es = (0.3 * -stats.norm.pdf(lo) + 0.7 * (3 * stats.norm.cdf(lo, 3, 0.5) - 0.25 * stats.norm.pdf(lo, 3, 0.5))) / 0.05
    lr = (0.3 * stats.norm.pdf(hi) + 0.7 * (3 * stats.norm.sf(hi, 3, 0.5) + 0.25 * stats.norm.pdf(hi, 3, 0.5))) / 0.05
    assert m.shortfall(0.05) == pytest.approx(es, abs=1e-7) and m.longrise(0.05) == pytest.approx(lr, abs=1e-7)
    mean, var = 2.1, 0.3 * 1 + 0.7 * 0.25 + 0.7 * 9 - 2.1**2
    assert m.moments()["mean"] == pytest.approx(mean, abs=1e-12) and m.moments()["sd"] == pytest.approx(np.sqrt(var), abs=1e-12)
    assert m.cdf(0.7) == pytest.approx(0.3 * stats.norm.cdf(0.7) + 0.7 * stats.norm.cdf(0.7, 3, 0.5), abs=1e-10)
    assert m.weights == (0.3, 0.7) and m.kind == "mixture" and "mixture of 2 normal" in repr(m)
    draws = m.sample(100000, seed=3)
    assert abs(draws.mean() - mean) < 0.02
    for nu in (60.0, 5.0):
        comps = tuple(Predictive("skewt", (3.0 + d, 1.1, -3.0, nu)) for d in np.linspace(-1, 1, 25))
        mx = Mixture(comps)
        qs = mx.quantile([0.05, 0.95])
        exact = np.mean([np.asarray(c.cdf(qs)) for c in comps], axis=0)
        np.testing.assert_allclose(exact, [0.05, 0.95], atol=1e-9)

        def xf(x, mx=mx):
            return x * float(mx._exact_pdf(np.array([x]))[0])

        ref_es = integrate.quad(xf, -np.inf, qs[0], limit=1000)[0] / 0.05
        ref_lr = integrate.quad(xf, qs[1], np.inf, limit=1000)[0] / 0.05
        assert mx.shortfall(0.05) == pytest.approx(ref_es, abs=1e-6) and mx.longrise(0.05) == pytest.approx(ref_lr, abs=1e-6)
    one = Predictive("skewt", (3, 1.1, -3, 8))
    same = Mixture((one, one, one))
    # the mixture inverts the distribution function; the skewed t's own quantile function is good to about 1e-6 of it
    assert same.quantile(0.05) == pytest.approx(one.quantile(0.05), abs=1e-6)
    assert one.cdf(same.quantile(0.05)) == pytest.approx(0.05, abs=1e-10)
    assert same.shortfall(0.05) == pytest.approx(one.shortfall(0.05), abs=1e-5)
    with pytest.raises(SpecificationError):
        Mixture(())
    with pytest.raises(SpecificationError):
        Mixture((a, b), (1.0, -1.0))


def test_correlated_shocks_pool_the_draws(two):
    s = two.scenario(shift={"nfci": 1.0}, covariance={"nfci": 0.4, "credit": 0.2}, draws=30, seed=5)
    assert s.draws == 30 and isinstance(s.predictives[4], Mixture) and len(s.predictives[4].components) == 30
    # each component is the scenario's fit at shocked conditions: the mixture mean is the components' average
    assert s.risk().loc[4, "mean"] == pytest.approx(np.mean([c.params[0] for c in s.predictives[4].components]), abs=1e-10)
    assert np.allclose(s.covariance.to_numpy(), np.diag([0.16, 0.04]))
    again = two.scenario(shift={"nfci": 1.0}, covariance={"nfci": 0.4, "credit": 0.2}, draws=30, seed=5)
    assert again.risk().equals(s.risk())
    tiny = two.scenario(shift={"nfci": 1.0}, covariance={"nfci": 1e-9}, draws=5)
    point = two.scenario(shift={"nfci": 1.0})
    np.testing.assert_allclose(tiny.risk().to_numpy(), point.risk().to_numpy(), atol=1e-6)
    sample = two.scenario(covariance="sample", draws=3)
    np.testing.assert_allclose(sample.covariance.to_numpy(), np.cov(two.design.to_numpy(float), rowvar=False), atol=1e-12)
    wide = two.scenario(shift={"nfci": 1.0}, covariance="sample", draws=40)
    assert wide.risk().loc[4, "upper at risk"] - wide.risk().loc[4, "lower at risk"] > \
        point.risk().loc[4, "upper at risk"] - point.risk().loc[4, "lower at risk"]  # shocks widen the distribution


# -- sets, panels, views and the dialog -------------------------------------------------------------------------------


def test_a_scenario_set(gar):
    from pymetrix import ScenarioSet

    ss = gar.scenarios({"tight": {"shift": {"nfci": 1}}, "easy": {"shift": {"nfci": -1}}}, below=0.5)
    assert isinstance(ss, ScenarioSet) and ss.names == ["baseline", "tight", "easy"] and ss.baseline == "baseline"
    tight = ss["tight"]
    np.testing.assert_allclose(ss.deviations("lower at risk")["tight"].to_numpy(), tight.change()["lower at risk"].to_numpy(), atol=1e-12)
    assert "P(< 0.5)" in ss.variables and ss.density_horizons == [1, 4]
    assert ss.impact(["lower at risk"]).to_frame().loc["tight", "lower at risk"] < 0 < ss.impact(["lower at risk"]).to_frame().loc["easy", "lower at risk"]
    assert len(ss.plot_densities(1).panels[0].layers) == 3 and ss.shown[0] == "lower at risk"
    named = gar.scenarios({"now": {}, "tight": {"shift": {"nfci": 1}}}, baseline="now")
    assert named.names == ["now", "tight"] and named.baseline == "now"
    assert ss.provenance is not None and tight.provenance is not None


def test_a_panel_entitys_scenarios():
    from test_at_risk_panel import _panel as at_risk_panel

    par = at_risk(at_risk_panel(), "g", ["nfci"], horizons=(1, 2), fit="normal")
    s = par.scenario(shift={"nfci": 1.0}, entity="c1")
    fit = par.fits[(2, 0.05)]
    x = par.entity("c1").design["nfci"].iloc[-1] + 1.0
    assert s.quantiles.loc[2].min() == pytest.approx(min(float(par.fits[(2, q)].effects["c1"] + par.fits[(2, q)].params.values[0] * x)
                                                         for q in par.levels), abs=1e-12)
    assert fit.effects["c1"] is not None and s.entity == "c1" and "c1" in repr(s)
    assert (par.scenario(entity="c1").change().abs().to_numpy() == 0).all()
    ss = par.scenarios({"tight": {"shift": {"nfci": 1}}}, entity="c2")
    assert ss["tight"].entity == "c2"


def test_the_views_and_the_dialog(gar):
    from pymetrix.commands.projections import AtRiskScenarios
    from pymetrix.commands.session import Session
    from pymetrix.views import sections

    s = gar.scenario(shift={"nfci": 1})
    assert [t for t, _ in sections(s)] == ["Summary", "Density, h=1", "Density, h=4", "Risk", "Less the baseline", "Baseline", "Quantiles",
                                           "Conditions", "Provenance"]
    ss = gar.scenarios({"tight": {"shift": {"nfci": 1}}})
    titles = [t for t, _ in sections(ss)]
    assert "Densities, h=1" in titles and "Impact" in titles
    session = Session()
    session.objects["gar"] = gar
    c = AtRiskScenarios(model="gar", scenarios="tight: nfci + 1; easy: nfci - 0.5; imf: nfci * 1.5; held: nfci = 0", threshold=1.0)
    assert c.validate(session) == []
    assert c.to_code() == ("atrisk_scenarios = gar.scenarios({'tight': {'shift': {'nfci': 1.0}}, 'easy': {'shift': {'nfci': -0.5}}, "
                           "'imf': {'scale': {'nfci': 0.5}}, 'held': {'set': {'nfci': 0.0}}}, below=1.0)")
    out = c.run(session)
    assert session["atrisk_scenarios"] is out and out.names == ["baseline", "tight", "easy", "imf", "held"]
    assert AtRiskScenarios(model="gar", scenarios="t: nope + 1").validate(session) == [
        "scenario 't' moves 'nope', which is not a regressor of gar (nfci)"]
    assert "name: change" in AtRiskScenarios(model="gar", scenarios="t nfci + 1").validate(session)[0]
    assert AtRiskScenarios(model="gar", scenarios="t: nfci + 1", entity="us").validate(session) == [
        "an entity is for an at-risk model of a panel; this one is of a time series"]
    d = AtRiskScenarios(model="gar", scenarios="t: nfci + 1", draws=10, covariance="nfci: 0.5")
    assert d.validate(session) == [] and d.to_code().endswith("draws=10, covariance={'nfci': 0.5})")
    assert AtRiskScenarios(model="gar", scenarios="t: nfci + 1", draws=10, covariance="credit: 0.5").validate(session) == [
        "the covariance names 'credit', which is not a regressor"]
