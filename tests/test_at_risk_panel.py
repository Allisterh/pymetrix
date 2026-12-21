"""At risk on a panel (phase 3 of docs/design/growth-at-risk.md): fixed effects as dummies, Koenker's penalty and
Canay's two-step, each entity's distributions and measures, and the block bootstrap that draws the same periods for
every entity. quantreg's recorded fits (tests/fixtures/reference/at_risk_panel_reference.R) check the linear
programmes, and pqrfe's (at_risk_panel_pqrfe.R) check the fixed effects against a second implementation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pymetrix import Bootstrap, Dataset, at_risk
from pymetrix.errors import SpecificationError
from pymetrix.estimation.quantile import canay_effects, panel_quantile_lp, quantile_lp

REF = json.loads((Path(__file__).parent / "fixtures" / "reference" / "at_risk_panel_reference.json").read_text(encoding="utf-8"))
PQRFE = json.loads((Path(__file__).parent / "fixtures" / "reference" / "at_risk_panel_pqrfe.json").read_text(encoding="utf-8"))
LEVELS = (0.05, 0.25, 0.5, 0.75, 0.95)


def _ref_arrays():
    d = REF["data"]
    g = np.array([int(e[1:]) - 1 for e in d["entity"]])
    return np.asarray(d["y"], float), np.column_stack([d["x"], d["z"]]), g


def _check(u, q):
    return float(np.sum(u * (q - (u < 0))))


def _panel(N=3, T=80, seed=0, scale=(1.0, 1.4, 0.7)):
    """Entities with their own location and scale; the scale moves with x (so the slopes differ by quantile)."""
    rng = np.random.default_rng(seed)
    rows = []
    start = pd.Period("1990Q1", freq="Q")
    for i in range(N):
        x = np.maximum(rng.normal(0, 0.5, T), -1.2)
        y = np.zeros(T)
        for t in range(1, T):
            y[t] = 2 + 0.6 * i - 0.5 * x[t - 1] + scale[i % len(scale)] * (1 + 0.5 * x[t - 1]) * rng.normal()
        rows += [(f"c{i}", start + t, y[t], x[t]) for t in range(T)]
    frame = pd.DataFrame(rows, columns=["country", "time", "g", "nfci"])
    return Dataset.from_frame(frame, time="time", entity="country")


@pytest.fixture(scope="module")
def panel():
    return _panel()


@pytest.fixture(scope="module")
def par(panel):
    return at_risk(panel, "g", ["nfci"], horizons=(1, 2), fit="normal")


# -- the linear programmes ----------------------------------------------------------------------------------------------


@pytest.mark.reference("at_risk", ref="R quantreg 6.1 rq(y ~ x + z + factor(entity) - 1, method = 'br')",
                       what="panel quantile regressions with entity dummies", tol="objective 1e-8 relative; coefficients 1e-6 where unique")
def test_entity_dummies_against_quantreg():
    y, X, g = _ref_arrays()
    for f in REF["dummies"]:
        b, a, obj = panel_quantile_lp(y, X, g, f["tau"])
        assert obj == pytest.approx(f["objective"], rel=1e-8)
        assert _check(y - X @ b - a[g], f["tau"]) == pytest.approx(obj, rel=1e-12)
        if f["tau"] != 0.5:  # the median's solution is not unique here (quantreg warns so): its objective is checked above
            np.testing.assert_allclose(np.r_[b, a], f["coef"], atol=1e-6)


@pytest.mark.reference("at_risk", ref="R quantreg 6.1 rq.fit.lasso, lambda zero except on the entity dummies",
                       what="Koenker's penalised fixed effects", tol="objective 1e-8 relative; common coefficients 1e-6")
def test_the_koenker_penalty_against_rq_fit_lasso():
    y, X, g = _ref_arrays()
    for f in REF["lasso"]:  # rq.fit.lasso's lambda is twice pymetrix's penalty (it minimises twice the check loss)
        b, a, obj = panel_quantile_lp(y, X, g, f["tau"], penalty=f["penalty"])
        assert obj == pytest.approx(f["objective"], rel=1e-8)
        assert obj <= f["objective"] * (1 + 1e-10)
        np.testing.assert_allclose(b, f["coef"][1:3], atol=1e-6)


@pytest.mark.reference("at_risk", ref="R pqrfe 1.3 pqr(effect = 'fixed')", what="panel quantile regressions with fixed effects",
                       tol="objective no worse, within 1e-3 relative; common coefficients 0.05")
def test_fixed_effects_against_pqrfe():
    y, X, g = _ref_arrays()
    np.testing.assert_array_equal(PQRFE["y"], y)  # the same synthetic panel
    for f in PQRFE["fixed"]:  # pqrfe's L-BFGS-B reaches an approximate optimum: the exact programme does no worse
        b, a, obj = panel_quantile_lp(y, X, g, f["tau"])
        assert obj <= f["objective"] * (1 + 1e-12)
        assert obj == pytest.approx(f["objective"], rel=1e-3)
        np.testing.assert_allclose(b, f["coef"][:2], atol=0.05)


@pytest.mark.reference("at_risk", ref="by construction", what="panel quantile regressions: dummies, penalty and Canay's two-step", tol="1e-9")
def test_the_panel_programmes_by_construction():
    y, X, g = _ref_arrays()
    N = int(g.max()) + 1
    D = np.eye(N)[g]
    for q in (0.1, 0.5, 0.9):
        # the dummies' programme is the pooled one on dummies built by hand
        b, a, obj = panel_quantile_lp(y, X, g, q)
        c, o = quantile_lp(y, np.column_stack([X, D]), q)
        assert obj == pytest.approx(o, rel=1e-10)
        # Koenker's penalty: zero gives the dummies' objective; a large one gives one intercept for every entity
        assert panel_quantile_lp(y, X, g, q, penalty=0.0)[2] == pytest.approx(obj, rel=1e-10)
        b_big, a_big, _ = panel_quantile_lp(y, X, g, q, penalty=1e4)
        assert np.ptp(a_big) < 1e-8
        pooled, _ = quantile_lp(y, np.column_stack([np.ones(len(y)), X]), q)
        assert b_big == pytest.approx(pooled[1:], abs=1e-8) and a_big[0] == pytest.approx(pooled[0], abs=1e-8)
        # Canay's two-step by hand: the within regression's effects, then a pooled quantile regression on y minus them
        Xd = X - np.vstack([X[g == i].mean(axis=0) for i in range(N)])[g]
        yd = y - np.array([y[g == i].mean() for i in range(N)])[g]
        beta = np.linalg.lstsq(Xd, yd, rcond=None)[0]
        alpha = np.array([y[g == i].mean() - X[g == i].mean(axis=0) @ beta for i in range(N)])
        assert canay_effects(y, X, g) == pytest.approx(alpha, abs=1e-10)
        two, _ = quantile_lp(y - alpha[g], np.column_stack([np.ones(len(y)), X]), q)
        b_c, a_c, _ = panel_quantile_lp(y, X, g, q, "canay")
        assert b_c == pytest.approx(two[1:], abs=1e-9) and a_c == pytest.approx(alpha + two[0], abs=1e-9)
    # an entity with no rows (a bootstrap draw without its periods) has no effect
    keep = g != 2
    b, a, _ = panel_quantile_lp(y[keep], X[keep], g[keep], 0.5, n_groups=N)
    assert np.isnan(a[2]) and np.isfinite(np.delete(a, 2)).all()


# -- the result -----------------------------------------------------------------------------------------------------------


@pytest.mark.reference("at_risk", ref="by construction", what="panel at risk: each entity's quantiles from the common coefficients and its effects", tol="1e-10")
def test_each_entity_quantiles_are_the_common_slope_plus_its_effect(panel, par):
    assert par.entities == ("c0", "c1", "c2") and par.effects_method == "dummies"
    f = panel.frame
    for h in par.horizons:
        fx = par.fixed_effects(h)
        assert list(fx.index) == ["c0", "c1", "c2"] and list(fx.columns) == list(LEVELS)
        for e in par.entities:
            x = f.xs(e, level="country")["nfci"]
            raw = np.column_stack([x.to_numpy() * par.fits[(h, q)].params.values[0] + fx.loc[e, q] for q in LEVELS])
            np.testing.assert_allclose(par.quantiles(h, entity=e).to_numpy(), np.sort(raw, axis=1), atol=1e-10)
            assert par.entity(e).quantiles(h).equals(par.quantiles(h, entity=e))
    # the targets: g averaged over the next h quarters within each entity, never across entities
    row = par.fits[(2, 0.5)].rows
    assert all(p <= pd.Period("2009Q2", freq="Q") for p in row.get_level_values(1))  # 80 quarters from 1990Q1: two lost
    one = par.entity("c1")
    assert one.entities == () and one.entity_name == "c1" and "c1" in repr(one) and "panel of 3" in repr(par)
    assert par.at_risk(2, entity="c1").equals(one.at_risk(2))
    by = par.by_entity(2)
    assert list(by.columns) == ["c0", "c1", "c2"]
    assert by["c2"].equals(par.entity("c2").at_risk(2)["at risk"].rename("at risk"))
    assert par.at_risk(2).equals(par.entity("c0").at_risk(2))  # the first entity by default
    assert par.to_frame().equals(par.by_entity())
    # each entity's unconditional distribution is its own targets' quantiles
    assert par.entity("c0").unconditional[1].quantile(0.5) != pytest.approx(par.entity("c2").unconditional[1].quantile(0.5))
    s = str(par.summary())
    assert "panel" in s and "nfci" in s and "effect:" not in s and "fixed_effects(h)" in s
    assert par.provenance.method["fixed effects"].startswith("a dummy per entity")
    assert par.provenance.spec["fixed_effects"] == "dummies"


def test_the_options_and_refusals(panel, par):
    canay = at_risk(panel, "g", ["nfci"], horizons=(1,), fit="normal", fixed_effects="canay")
    fx = canay.fixed_effects(1)  # a location shift: every entity's effects differ by the same amount at each quantile
    np.testing.assert_allclose(fx.sub(fx[0.5], axis=0).std().to_numpy(), 0, atol=1e-10)
    assert "location alone" in canay.provenance.method["assumes"] and "Canay" in str(canay.summary())
    shrunk = at_risk(panel, "g", ["nfci"], horizons=(1,), fit="normal", penalty=50.0)
    assert np.ptp(shrunk.fixed_effects(1).to_numpy(), axis=0).max() < np.ptp(par.fixed_effects(1).to_numpy(), axis=0).max()
    assert "penalty 50" in str(shrunk.summary()) and shrunk.provenance.spec["penalty"] == 50.0
    constrained = at_risk(panel, "g", ["nfci"], horizons=(1,), fit="normal", bounds={"nfci": (-0.3, None)})
    assert all(constrained.fits[(1, q)].params.values[0] >= -0.3 - 1e-9 for q in LEVELS)
    ts = Dataset.from_frame(panel.frame.xs("c0", level="country"))
    with pytest.raises(SpecificationError, match="for a panel"):
        at_risk(ts, "g", ["nfci"], fixed_effects="canay")
    with pytest.raises(SpecificationError, match="Canay's two-step has no dummies"):
        at_risk(panel, "g", ["nfci"], fixed_effects="canay", penalty=1.0)
    with pytest.raises(SpecificationError, match="fixed_effects is one of"):
        at_risk(panel, "g", ["nfci"], fixed_effects="random")
    with pytest.raises(SpecificationError, match="mode= is for"):
        at_risk(panel, "g", ["nfci"], mode={"latest": 2.0})
    with pytest.raises(SpecificationError, match="intercepts are the fixed effects"):
        at_risk(panel, "g", ["nfci"], bounds={"const": (0, 1)})
    with pytest.raises(SpecificationError, match="no entity 'xx'"):
        par.entity("xx")
    with pytest.raises(SpecificationError, match="backtest one entity"):
        par.backtest(panel, ("2000Q1", "2001Q4"))
    gar = at_risk(ts, "g", ["nfci"], horizons=(1,), fit="normal")
    with pytest.raises(SpecificationError, match="entity= is for"):
        gar.quantiles(1, entity="c0")
    with pytest.raises(SpecificationError, match="time series"):
        gar.fixed_effects(1)
    with pytest.raises(SpecificationError, match="too few targets"):
        short = panel.frame.drop(index=[("c2", pd.Period("1990Q1", freq="Q") + t) for t in range(76)])
        at_risk(Dataset.from_frame(short.reset_index(), time="time", entity="country"), "g", ["nfci"], horizons=(1,), fit="normal")


@pytest.mark.reference("at_risk", ref="a simulated panel with known conditional quantiles", what="panel fixed effects recovered (location and scale by entity)",
                       tol="0.15 at T = 1500")
def test_the_effects_are_recovered():
    from scipy import stats as sps

    data = _panel(N=3, T=1500, seed=4)
    m = at_risk(data, "g", ["nfci"], horizons=(1,), fit="normal", quantiles=(0.1, 0.5, 0.9))
    # y_t+1 = 2 + 0.6 i - 0.5 x + s_i (1 + 0.5 x) e: at x = 0 the q-quantile is 2 + 0.6 i + s_i z_q; the slope -0.5 + 0.5 s z_q
    for i, s in enumerate((1.0, 1.4, 0.7)):
        for q in (0.1, 0.5, 0.9):
            assert m.fixed_effects(1).loc[f"c{i}", q] == pytest.approx(2 + 0.6 * i + s * sps.norm.ppf(q), abs=0.15)
    assert m.fits[(1, 0.5)].params.values[0] == pytest.approx(-0.5, abs=0.1)


def test_the_bootstrap_draws_the_same_periods_for_every_entity(panel, monkeypatch):
    from pymetrix import bootstrap as bs

    seen = []
    real = bs._quantile_fit

    def spy(p, idx):
        if p.groups is not None:
            seen.append((p.times[idx], p.groups[idx]))
        return real(p, idx)

    monkeypatch.setattr(bs, "_quantile_fit", spy)
    m = at_risk(panel, "g", ["nfci"], horizons=(1,), fit="normal", bootstrap=Bootstrap("block", draws=9, block_length=4))
    assert len(seen) == 9
    for times, groups in seen:
        for t in np.unique(times):  # each drawn period brings every entity's row of it
            assert sorted(groups[times == t]) == sorted(list(range(3)) * int(np.sum(times == t) // 3))
    b = m.bootstrap
    assert b.draws[1].shape == (9, len(LEVELS), 1 + 3)
    cb = m.coefficient_bands()
    assert set(cb.index.get_level_values("coefficient")) == {"nfci", "effect: c0", "effect: c1", "effect: c2"}
    est = cb["estimate"]
    assert ((cb["lower"] <= est + 1e-9) | cb["lower"].isna()).mean() > 0.8
    bands = m.bands(1, entity="c1")
    assert bands.shape[1] == 2 * len(LEVELS) and (bands.xs("upper", axis=1, level="band") >= bands.xs("lower", axis=1, level="band")).all().all()
    rb = m.risk_bands(1, entity="c2")
    assert (rb["lower"] <= rb["upper"]).all()
    assert m.provenance.method["bootstrap"]["requested"] == 9
    assert "nfci (90% band)" in str(m.summary())


def _coverage_panel(rng, T, scale):
    """y_i,t+1 = a_i + b x_i,t + s_i e: a common slope at every quantile, and effects a_i + s_i z_q."""
    rows = []
    start = pd.Period("1990Q1", freq="Q")
    for i in range(3):
        x = np.zeros(T)
        for t in range(1, T):
            x[t] = 0.5 * x[t - 1] + rng.normal(0, 0.5)
        y = np.r_[0.0, 2 + 0.6 * i - 0.5 * x[:-1] + scale[i] * rng.normal(size=T - 1)]
        rows += [(f"c{i}", start + t, y[t], x[t]) for t in range(1, T)]
    return Dataset.from_frame(pd.DataFrame(rows, columns=["country", "time", "g", "nfci"]), time="time", entity="country")


def _panel_coverage(fixed_effects, scale, reps=30, T=120):
    from scipy import stats as sps

    slope, effects = [], []
    for r in range(reps):
        data = _coverage_panel(np.random.default_rng(1000 + r), T, scale)
        m = at_risk(data, "g", ["nfci"], horizons=(1,), quantiles=(0.1, 0.25, 0.5, 0.75, 0.9), fit="interpolated",
                    fixed_effects=fixed_effects, bootstrap=Bootstrap("block", draws=99, block_length=4, seed=r))
        cb = m.coefficient_bands(0.9)
        for q in (0.25, 0.5, 0.75):  # the tails of 120 periods are too thin for a percentile band to cover reliably
            lo, hi = cb.loc[(1, q, "nfci"), ["lower", "upper"]]
            slope.append(lo <= -0.5 <= hi)
            for i in range(3):
                lo, hi = cb.loc[(1, q, f"effect: c{i}"), ["lower", "upper"]]
                effects.append(lo <= 2 + 0.6 * i + scale[i] * sps.norm.ppf(q) <= hi)
    return float(np.mean(slope)), float(np.mean(effects))


@pytest.mark.slow  # 60 panels bootstrapped 99 times: some 5 minutes
@pytest.mark.reference("at_risk", ref="a simulated panel with known conditional quantiles",
                       what="panel block-bootstrap bands: Monte Carlo coverage of the common slope and the effects",
                       tol="90% bands cover 0.78 to 0.98 (30 panels each)")
def test_the_panel_bootstrap_bands_cover_near_nominal():
    # dummies, with effects that differ in location and scale (so by quantile); 100 panels gave 0.90 and 0.88
    for got in _panel_coverage("dummies", (1.0, 1.4, 0.7)):
        assert 0.78 < got < 0.98
    # Canay's two-step assumes the effects shift location alone, so its panels share a scale; 100 gave 0.89 and 0.87
    # (with the scales above its effects cover 0.62: the assumption the summary states, not the bootstrap, fails)
    for got in _panel_coverage("canay", (1.0, 1.0, 1.0)):
        assert 0.78 < got < 0.98


def test_workers_give_the_same_numbers():
    data = _panel(N=2, T=40, seed=1)
    one = at_risk(data, "g", ["nfci"], horizons=(1,))
    two = at_risk(data, "g", ["nfci"], horizons=(1,), workers=2)
    np.testing.assert_array_equal(one.parameters[1].to_numpy(), two.parameters[1].to_numpy())


def test_the_views_of_a_panel(par):
    from pymetrix.views import sections

    titles = [t for t, _ in sections(par)]
    assert titles[0] == "Summary" and "At risk by entity, h=2" in titles and "Fixed effects, h=1" in titles
    assert "Median by entity, h=1" in titles and titles[-1] == "Provenance"
    fig = par.plot()
    assert len(fig.panels[0].layers) == 3
    assert "c1" in par.plot(entity="c1").panels[0].title
