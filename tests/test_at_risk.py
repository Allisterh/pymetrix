"""At risk (pymetrix.at_risk, pymetrix.quantile_risk), checked independently.

The skewed t: integrates to one, is Student's t without skew and the skew normal with many degrees of freedom; its
quantiles, distribution function, expected shortfall and longrise, and moments against R's sn 2.1.3 at the 188 skewed-t
fits atRisk 0.2.0 ships (data_param_histo_US) and five more parameter sets; those fits' quantiles recovered by
``fit_skewt``. The quantile regressions: the exact linear programme against quantreg 6.1's rq (Barrodale-Roberts) and,
with an inflation-at-risk constraint, its rq.fit.fnc, on synthetic data; the default solver against statsmodels'
QuantReg; each quantile's slope in a location-scale model. The measures: identities (longrise is the reflection's
shortfall; moments by quadrature; the alternative fits against SciPy), targets built by hand, constraints holding,
the mode held, bands, the backtest's scores against the predictive distributions, and the dialogs.
"""

import json
import warnings
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, optimize, stats

from pymetrix import Bootstrap, Dataset, Equation, at_risk, backtest
from pymetrix.errors import NotFoundError, SpecificationError
from pymetrix.estimation.quantile import Quantile, quantile_lp
from pymetrix.quantile_risk import suggested_tail
from pymetrix.stats import predictive as g
from pymetrix.stats.predictive import Predictive

REF = json.loads((Path(__file__).parent / "fixtures" / "reference" / "at_risk_reference.json").read_text(encoding="utf-8"))


# -- the skewed t and the other fits ----------------------------------------------------------------------------------


def test_the_skewed_t():
    assert integrate.quad(lambda x: g.skewt_pdf(x, 0.3, 1.2, 2.0, 5.0), -np.inf, np.inf)[0] == pytest.approx(1, abs=1e-8)
    x = np.linspace(-4, 4, 9)
    assert g.skewt_pdf(x, 0.5, 2.0, 0.0, 7.0) == pytest.approx(stats.t.pdf(x, 7, 0.5, 2.0), rel=1e-12)
    assert g.skewt_pdf(x, 0.0, 1.0, 3.0, 1e6) == pytest.approx(stats.skewnorm.pdf(x, 3.0), abs=1e-5)
    p = (1.0, 2.0, -3.0, 6.0)
    cdf = lambda v: integrate.quad(lambda u: g.skewt_pdf(u, *p), -np.inf, v, epsabs=1e-12)[0]  # noqa: E731
    for q in (0.01, 0.05, 0.5, 0.9, 0.99):  # the grid with its Newton step, against SciPy root finding (note 4.2: 1e-6)
        root = optimize.brentq(lambda v: cdf(v) - q, -60, 20, xtol=1e-12)
        assert g.skewt_quantiles([q], *p)[0] == pytest.approx(root, abs=1e-6)
    q05 = optimize.brentq(lambda v: cdf(v) - 0.05, -30, 10, xtol=1e-12)
    tail = integrate.quad(lambda u: u * g.skewt_pdf(u, *p), -np.inf, q05)[0] / 0.05
    assert g.skewt_shortfall(0.05, *p) == pytest.approx(tail, rel=1e-7)


@pytest.mark.parametrize("alpha, nu", [(-10.0, 2.0), (-2.0, 2.0), (0.0, 2.0), (10.0, 2.0), (-5.0, 2.2)])
def test_the_skewed_t_tail_quantiles_at_the_fits_lowest_degrees_of_freedom(alpha, nu):
    """At nu = 2, the fit's lower bound, the 1% and 99% quantiles lie far out (to about -10 scales); 0.1.0a30's
    trapezoid grid put them up to 0.11 of the scale away (-9.8142 for -9.9238 at alpha -10). Checked by quadrature."""
    p = (0.0, 1.0, alpha, nu)
    for q in (0.01, 0.05, 0.99):
        x = g.skewt_quantiles([q], *p)[0]
        below = integrate.quad(lambda u: g.skewt_pdf(u, *p), -np.inf, x, epsabs=1e-12, limit=500)[0]
        assert below == pytest.approx(q, abs=1e-8)


@pytest.mark.reference("at_risk", ref="R sn 2.1.3 (qst, pst, st.cumulants) at atRisk 0.2.0's recorded fits",
                       what="quantiles, distribution function, shortfall, longrise, moments", tol="1e-6")
def test_the_skewed_t_against_sn_at_atrisks_recorded_fits():
    levels = np.array(REF["levels"])
    assert len(REF["skewt"]) == 188 + 5
    for d in REF["skewt"]:
        p = d["params"]
        scale = p[1]
        assert g.skewt_quantiles(levels, *p) == pytest.approx(d["quantiles"], abs=1e-6 * scale)
        assert g.skewt_cdf(d["points"], *p) == pytest.approx(d["cdf"], abs=1e-8)
        assert g.skewt_shortfall(0.05, *p) == pytest.approx(d["shortfall"], abs=1e-6 * scale)
        assert g.skewt_longrise(0.05, *p) == pytest.approx(d["longrise"], abs=1e-6 * scale)
        if d.get("moments"):
            m = g.skewt_moments(*p)
            assert [m["mean"], m["sd"], m["skewness"], m["kurtosis"]] == pytest.approx(d["moments"], rel=1e-10)
    sn = REF["skewnormal"]
    for alpha, q in zip(sn["alpha"], sn["quantiles"]):
        assert Predictive("skewnormal", (sn["xi"], sn["omega"], alpha)).quantile(levels) == pytest.approx(q, abs=1e-6)


@pytest.mark.reference("at_risk", ref="atRisk 0.2.0's recorded skewed-t fits (data_param_histo_US), quantiles by sn's qst",
                       what="the skewed t matched to 5/25/75/95% quantiles", tol="1e-6")
def test_atrisks_recorded_fits_are_recovered_from_their_quantiles():
    """atRisk fits each period's 5, 25, 75 and 95% quantiles with shape bounded in [-1, 1]; its fits' own quantiles are
    matched exactly by the unbounded search, which recovers them (to the quantiles they imply, as the note asks)."""
    levels = np.array(REF["levels"])
    knots = [list(levels).index(m) for m in g.MATCHED]
    previous = None
    for d in REF["skewt"][:188]:
        q = np.array(d["quantiles"])[knots]
        previous = g.fit_skewt(g.MATCHED, q, previous)
        assert g.skewt_quantiles(g.MATCHED, *previous) == pytest.approx(q, abs=1e-6 * d["params"][1])
        assert g.skewt_quantiles([0.5], *previous)[0] == pytest.approx(d["quantiles"][4], abs=1e-3 * d["params"][1])


def test_parameters_from_their_quantiles():
    for p in ((1.0, 2.0, -3.0, 6.0), (0.0, 0.5, 1.5, 20.0), (-2.0, 1.0, 0.0, 4.0)):
        qs = g.skewt_quantiles(g.MATCHED, *p)
        assert g.fit_skewt(g.MATCHED, qs) == pytest.approx(p, rel=1e-4, abs=1e-4)
    # any four or more levels: the IMF country tool's 10/25/75/90
    p = (0.5, 1.5, -2.0, 8.0)
    imf = (0.1, 0.25, 0.75, 0.9)
    assert g.fit_skewt(imf, g.skewt_quantiles(imf, *p)) == pytest.approx(p, rel=1e-3, abs=1e-3)


def test_a_warm_start_in_a_flat_corner_still_finds_the_quantiles():
    """at_risk starts each period's fit from the previous period's; one that ended at nu = 60 held the next one there,
    with alpha run to its bound of -50 and the 5% quantile 0.18 above its target."""
    levels, values = (0.05, 0.25, 0.75, 0.95), [-0.4244, 1.7720, 2.9974, 3.5784]
    warm = Predictive("skewt", tuple(g.fit_skewt(levels, values, start=(1.6, 1.3, 1.48, 60.0))))
    assert warm.quantile(levels) == pytest.approx(values, abs=1e-4)
    assert warm.params == pytest.approx(Predictive.fit(levels, values).params, rel=1e-4, abs=1e-4)


def test_levels_in_any_order_keep_their_values():
    down = Predictive.fit((0.95, 0.75, 0.25, 0.05), [3.4, 2.6, 0.9, -1.2], "normal")
    up = Predictive.fit((0.05, 0.25, 0.75, 0.95), [-1.2, 0.9, 2.6, 3.4], "normal")
    assert down.quantile([0.05, 0.95]) == pytest.approx(up.quantile([0.05, 0.95]), abs=1e-12)  # was reflected


def test_the_measures_identities():
    p = (0.7, 1.3, 2.5, 5.0)
    # longrise of y is minus the shortfall of -y (location -xi, shape -alpha)
    assert g.skewt_longrise(0.05, *p) == pytest.approx(-g.skewt_shortfall(0.05, -p[0], p[1], -p[2], p[3]), abs=1e-8)
    q95 = g.skewt_quantiles([0.95], *p)[0]
    direct = integrate.quad(lambda u: u * g.skewt_pdf(u, *p), q95, np.inf)[0] / 0.05
    assert g.skewt_longrise(0.05, *p) == pytest.approx(direct, rel=1e-7)
    # moments by quadrature
    pdf = lambda x: g.skewt_pdf(x, *p)  # noqa: E731
    mean = integrate.quad(lambda x: x * pdf(x), -np.inf, np.inf)[0]
    var = integrate.quad(lambda x: (x - mean) ** 2 * pdf(x), -np.inf, np.inf)[0]
    m = g.skewt_moments(*p)
    assert (m["mean"], m["sd"]) == pytest.approx((mean, np.sqrt(var)), rel=1e-8)
    assert np.isnan(g.skewt_moments(0, 1, 1, 3.5)["kurtosis"])  # nu <= 4: no fourth moment
    # the skew normal and the normal against SciPy
    sn = Predictive("skewnormal", (1.0, 2.0, -4.0))
    x = np.linspace(-6, 4, 7)
    assert sn.pdf(x) == pytest.approx(stats.skewnorm.pdf(x, -4.0, 1.0, 2.0), rel=1e-10)
    assert sn.cdf(x) == pytest.approx(stats.skewnorm.cdf(x, -4.0, 1.0, 2.0), abs=1e-9)
    assert sn.quantile([0.05, 0.5, 0.95]) == pytest.approx(stats.skewnorm.ppf([0.05, 0.5, 0.95], -4.0, 1.0, 2.0), abs=1e-7)
    assert list(sn.moments().values()) == pytest.approx([*stats.skewnorm.stats(-4.0, 1.0, 2.0, moments="ms")[:1],
                                                         np.sqrt(stats.skewnorm.var(-4.0, 1.0, 2.0)),
                                                         float(stats.skewnorm.stats(-4.0, moments="s")),
                                                         float(stats.skewnorm.stats(-4.0, moments="k")) + 3], rel=1e-9)
    n = Predictive("normal", (1.0, 2.0))
    assert n.shortfall(0.05) == pytest.approx(stats.norm.expect(lambda v: v, loc=1, scale=2, ub=stats.norm.ppf(0.05, 1, 2)) / 0.05, rel=1e-8)
    assert n.longrise(0.05) == pytest.approx(2 - n.shortfall(0.05), rel=1e-12)
    assert n.crps(0.4) == pytest.approx(Predictive("skewt", (1.0, 2.0, 0.0, 1e8)).crps(0.4), rel=1e-4)
    # the interpolated fit passes through its knots, integrates to one, and its tails are the normals through the outer pairs
    levels, values = (0.05, 0.25, 0.5, 0.75, 0.95), (-1.2, 0.9, 2.0, 2.6, 3.4)
    ip = Predictive.fit(levels, values, "interpolated")
    assert ip.quantile(levels) == pytest.approx(values, abs=1e-9)
    assert ip.cdf(np.array(values)) == pytest.approx(levels, abs=1e-6)
    assert integrate.quad(lambda v: ip.pdf(v), -40, 40, points=list(values), limit=400)[0] == pytest.approx(1, abs=1e-5)
    s = (0.9 - -1.2) / (stats.norm.ppf(0.25) - stats.norm.ppf(0.05))
    assert ip.quantile(0.01) == pytest.approx(-1.2 + s * (stats.norm.ppf(0.01) - stats.norm.ppf(0.05)), rel=1e-12)
    # scores: the PIT is the distribution function at the outturn; CRPS against its integral form
    p = Predictive("skewt", (0.7, 1.3, 2.5, 5.0))
    crps = integrate.quad(lambda z: (p.cdf(z) - (z >= 1.1)) ** 2, -60, 60, points=[1.1], limit=500)[0]
    assert p.crps(1.1) == pytest.approx(crps, rel=2e-3)
    assert p.pit(1.1) == p.cdf(1.1)
    assert p.sample(20000, seed=1).mean() == pytest.approx(p.moments()["mean"], abs=0.03)


# -- quantile regressions ----------------------------------------------------------------------------------------------


@pytest.mark.reference("Quantile", ref="R quantreg 6.1 rq(method = 'br') and rq.fit.fnc", what="coefficients and objective, unconstrained and constrained",
                       tol="1e-8 (objective), 1e-6 (coefficients)")
def test_the_linear_programme_against_quantreg():
    d = REF["data"]
    y = np.array(d["y"])
    X = np.column_stack([np.ones(len(y)), d["a"], d["b"], d["c"]])
    frame = pd.DataFrame({"y": y, "a": d["a"], "b": d["b"], "c": d["c"]}, index=pd.period_range("1980Q1", periods=len(y), freq="Q"))
    data = Dataset.from_frame(frame)
    for f in REF["quantreg"]:
        tau = f["tau"]
        b, objective = quantile_lp(y, X, tau)
        assert objective == pytest.approx(f["objective"], rel=1e-8)
        assert b == pytest.approx(f["coef"], abs=1e-6)
        fit = Equation("y ~ a + b + c").fit(data, method=Quantile(q=tau, solver="highs"))
        assert fit.params.values == pytest.approx(f["coef"], abs=1e-6)
        assert fit.stats["objective"] == pytest.approx(f["objective"], rel=1e-8)
        # inflation at risk's constraint: a + b = 1 with both in [0, 1] (rq.fit.fnc: an interior-point solver, to 1e-6)
        con = Equation("y ~ a + b + c").fit(data, method=Quantile(q=tau, restrictions="a + b = 1", bounds={"a": (0, 1), "b": (0, 1)}))
        assert con.params.values == pytest.approx(f["constrained"], abs=1e-5)
        assert con.stats["objective"] == pytest.approx(f["constrained_objective"], rel=1e-7)
        assert con.stats["objective"] <= f["constrained_objective"] * (1 + 1e-10)
        assert con.params["a"] + con.params["b"] == pytest.approx(1, abs=1e-9)
        assert any("not adjusted for the constraints" in n for n in con.extra["notes"])


def test_the_exact_solver_and_statsmodels_agree_where_unique():
    rng = np.random.default_rng(4)
    frame = pd.DataFrame({"x": rng.normal(size=300)}, index=pd.period_range("1950Q1", periods=300, freq="Q"))
    frame["y"] = 1 + 0.5 * frame["x"] + rng.standard_t(5, 300)
    data = Dataset.from_frame(frame)
    for q in (0.1, 0.5, 0.9):
        a = Equation("y ~ x").fit(data, method=Quantile(q=q))
        b = Equation("y ~ x").fit(data, method=Quantile(q=q, solver="highs"))
        assert b.params.values == pytest.approx(a.params.values, abs=1e-4)
    with pytest.raises(Exception, match="not a coefficient"):
        Equation("y ~ x").fit(data, method=Quantile(q=0.5, bounds={"z": (0, 1)}))


# -- at_risk ----------------------------------------------------------------------------------------------------------


def _data(T=160, seed=0):
    rng = np.random.default_rng(seed)
    x = np.maximum(rng.normal(0, 0.5, T), -1.6)  # the scale 1 + 0.6 x stays positive (clipped beyond 3 s.d.)
    y = np.zeros(T)
    for t in range(1, T):  # location and scale both move with x: the q quantile's slope is -0.5 + 0.6 F^-1(q)
        y[t] = 2 - 0.5 * x[t - 1] + (1 + 0.6 * x[t - 1]) * rng.normal()
    return Dataset.from_frame(pd.DataFrame({"g": y, "nfci": x}, index=pd.period_range("1980Q1", periods=T, freq="Q", name="time")))


@pytest.fixture(scope="module")
def gar():
    return at_risk(_data(), "g", ["nfci"], horizons=(1,))


@pytest.mark.reference("at_risk", ref="statsmodels QuantReg", what="quantile projections", tol="1e-6")
def test_the_projections_against_quantreg_and_by_construction(gar):
    from statsmodels.regression.quantile_regression import QuantReg

    data = _data()
    f = data.frame
    future, x = f["g"].shift(-1), f["nfci"]
    ok = future.notna() & x.notna()
    X = np.column_stack([np.ones(ok.sum()), x[ok]])
    for q in (0.05, 0.5, 0.95):
        ref = QuantReg(future[ok].to_numpy(), X).fit(q=q)
        assert gar.fits[(1, q)].params.values == pytest.approx(ref.params, rel=1e-6, abs=1e-8)
    # in a large sample, each quantile's slope is the location-scale model's (the regressions alone, without the skewed t)
    d2 = _data(T=4000, seed=1).frame
    work = Dataset.from_frame(pd.DataFrame({"future": d2["g"].shift(-1), "x": d2["nfci"]}).dropna())
    for q in (0.1, 0.5, 0.9):
        slope = Equation("future ~ x").fit(work, method=Quantile(q=q)).params["x"]
        assert slope == pytest.approx(-0.5 + 0.6 * stats.norm.ppf(q), abs=0.08)
    P = gar.quantiles(1).to_numpy()
    assert np.all(np.diff(P, axis=1) >= 0)  # rearranged: never crossing
    risk = gar.at_risk(1)
    assert list(risk.columns) == ["at risk", "expected shortfall", "median"]
    assert (risk["expected shortfall"] <= risk["at risk"] + 1e-9).all()
    assert np.corrcoef(risk["at risk"], data.frame["nfci"].loc[risk.index])[0, 1] < -0.5  # tighter conditions, more risk


def test_the_measures_by_period(gar):
    r = gar.risk(1)
    assert list(r.columns) == ["median", "lower at risk", "expected shortfall", "upper at risk", "expected longrise",
                               "downside entropy", "upside entropy"]
    assert (r["expected shortfall"] <= r["lower at risk"]).all() and (r["lower at risk"] <= r["median"]).all()
    assert (r["median"] <= r["upper at risk"]).all() and (r["upper at risk"] <= r["expected longrise"]).all()
    p = gar.predictive("2000Q1", 1)
    row = r.loc[pd.Period("2000Q1", "Q")]
    assert row["lower at risk"] == pytest.approx(p.quantile(0.05)) and row["expected longrise"] == pytest.approx(p.longrise(0.05))
    # the entropies by quadrature of their definition, against the unconditional fit's median
    u = gar.unconditional[1]
    m = u.quantile(0.5)
    f = lambda y: p.pdf(y) * (np.log(u.pdf(y)) - np.log(p.pdf(y)))  # noqa: E731
    assert row["downside entropy"] == pytest.approx(-integrate.quad(f, -40, m, limit=400)[0], abs=1e-6)
    assert row["upside entropy"] == pytest.approx(-integrate.quad(f, m, 40, limit=400)[0], abs=1e-6)
    from pymetrix.quantile_risk import _entropy

    assert _entropy(u, u, True) == pytest.approx(0, abs=1e-10)
    # the unconditional fit: the target's sample quantiles (a constant alone)
    target = _data().frame["g"].shift(-1).dropna()
    for q in (0.25, 0.75):
        assert u.quantile(q) == pytest.approx(quantile_lp(target.to_numpy(), np.ones((len(target), 1)), q)[0][0], abs=1e-3)
    pr = gar.probability(1, below=0.0, above=4.0)
    assert pr.loc[pd.Period("2000Q1", "Q")].tolist() == pytest.approx([p.cdf(0.0), 1 - p.cdf(4.0)])
    mo = gar.moments(1)
    assert mo.loc[pd.Period("2000Q1", "Q"), "mean"] == pytest.approx(p.moments()["mean"])
    ts = gar.term_structure("expected shortfall")
    assert list(ts.columns) == [1]
    assert ts.loc[pd.Period("2000Q1", "Q"), 1] == pytest.approx(row["expected shortfall"])
    gap = gar.knot_gap(1)
    assert (gap["knot gap"] >= 0).all() and gap["flagged"].dtype == bool
    with pytest.raises(Exception, match="measures are"):
        gar.term_structure("nonsense")
    with pytest.raises(Exception, match="no bootstrap"):
        gar.bands(1)


@pytest.mark.parametrize("dist", [Predictive("skewt", (1.0, 2.0, -1.5, 5.0)), Predictive("skewt", (-0.5, 0.7, 3.0, 2.2)),
                                  Predictive("skewnormal", (0.3, 1.4, -2.0)), Predictive("normal", (2.0, 0.8)),
                                  Predictive("interpolated", (), (0.05, 0.25, 0.5, 0.75, 0.95), (-1.0, 0.5, 1.0, 1.8, 4.0))],
                         ids=["skewt", "skewt heavy", "skewnormal", "normal", "interpolated"])
def test_the_entropies_scalar_density_is_the_distributions(dist):
    """The relative entropies' quadrature reads each density through a scalar function with its constants worked out
    once; it is ``Predictive.pdf`` to rounding, in both tails, at the interpolated fit's knots and between them."""
    from pymetrix.quantile_risk import _scalar_density

    y = np.concatenate([dist.quantile(np.linspace(1e-6, 1 - 1e-6, 401)), dist.values, [-30.0, 30.0]])
    pdf = _scalar_density(dist)
    got = np.array([pdf(float(v)) for v in y])
    assert np.allclose(got, dist.pdf(y), rtol=1e-12, atol=1e-300)


def test_targets_tails_fits_and_matched_levels():
    data = _data(T=90)
    y = data.frame["g"]
    for future, built in (("point", y.shift(-2)), ("change", y.shift(-2) - y), ("average", (y.shift(-1) + y.shift(-2)) / 2)):
        r = at_risk(data, "g", ["nfci"], horizons=(2,), future=future, fit="normal")
        fit = r.fits[(2, 0.5)]
        assert (fit.fitted + fit.resid).to_numpy() == pytest.approx(built.dropna().reindex(fit.resid.index).to_numpy())
    up = at_risk(data, "g", ["nfci"], horizons=(1,), tail="upper", fit="skewnormal")
    assert list(up.at_risk(1).columns) == ["at risk", "expected longrise", "median"]
    assert up.at_risk(1)["at risk"].iloc[-1] == pytest.approx(up.predictive(horizon=1).quantile(0.95))
    both = at_risk(data, "g", ["nfci"], horizons=(1,), tail="both", fit="interpolated")
    assert list(both.at_risk(1).columns) == ["lower at risk", "expected shortfall", "upper at risk", "expected longrise", "median"]
    assert both.predictive(horizon=1).quantile(list(both.levels)) == pytest.approx(both.quantiles(1).iloc[-1].to_numpy())
    imf = at_risk(data, "g", ["nfci"], horizons=(1,), quantiles=(0.1, 0.25, 0.5, 0.75, 0.9))
    assert imf.matched == (0.1, 0.25, 0.75, 0.9)
    with pytest.raises(Exception, match="needs at least 4 matched"):
        at_risk(data, "g", ["nfci"], horizons=(1,), quantiles=(0.1, 0.5, 0.9))
    with pytest.raises(Exception, match="future is one of"):
        at_risk(data, "g", ["nfci"], future="mean")


def test_constraints_and_the_mode():
    rng = np.random.default_rng(7)
    T = 140
    frame = pd.DataFrame({"lag": rng.normal(2, 1, T), "exp": rng.normal(2, 0.3, T), "gap": rng.normal(size=T)},
                         index=pd.period_range("1985Q1", periods=T, freq="Q"))
    frame["infl"] = 0.6 * frame["lag"].shift(4) + 0.5 * frame["exp"] - 0.2 * frame["gap"] + rng.normal(0, 0.5, T)
    data = Dataset.from_frame(frame)
    r = at_risk(data, "infl", ["lag", "exp", "gap"], horizons=(1,), tail="both", restrictions="lag + exp = 1",
                bounds={"lag": (0, 1), "exp": (0, 1)})
    for q in r.levels:
        params = r.fits[(1, q)].params
        assert params["lag"] + params["exp"] == pytest.approx(1, abs=1e-9)
        assert -1e-9 <= params["lag"] <= 1 + 1e-9
    assert "Constrained" in " ".join(r.summary().notes)
    m = at_risk(data, "infl", ["lag", "gap"], horizons=(1,), mode={"latest": 2.0})
    assert m.predictive(horizon=1).mode() == pytest.approx(2.0, abs=1e-6)
    assert m.modes == {str(m.quantiles(1).index[-1]): {1: 2.0}}
    # a series named like a generated coefficient name (x1) beside an expression: distinct names, no repeated terms
    named = Dataset.from_frame(frame.rename(columns={"gap": "x1"}))
    clash = at_risk(named, "infl", ["x1", "lag * 2"], horizons=(1,))
    names = list(clash.fits[(1, 0.5)].params.names)
    assert "x1" in names and len(set(names)) == len(names) == 3


def test_bootstrap_bands():
    data = _data(T=100)
    r = at_risk(data, "g", ["nfci"], horizons=(1, 2), bootstrap=Bootstrap("block", draws=40, seed=3))
    assert r.bootstrap.report.succeeded == 40 and r.bootstrap.draws[2].shape == (40, 5, 2)
    assert r.bootstrap.report.block_length == 4 and "fixed design" in r.bootstrap.report.procedure
    again = at_risk(data, "g", ["nfci"], horizons=(1, 2), bootstrap=Bootstrap("block", draws=40, seed=3))
    assert np.array_equal(r.bootstrap.draws[2], again.bootstrap.draws[2])  # the seed fixes the draws
    b = r.bands(2)
    est = r.quantiles(2)
    for q in r.levels:  # percentile bands around the median of the draws; the estimate lies within them nearly always
        inside = (b[(q, "lower")] <= est[q] + 1e-9) & (est[q] <= b[(q, "upper")] + 1e-9)
        assert inside.mean() > 0.8
    cb = r.coefficient_bands()
    assert (cb["lower"] <= cb["upper"]).all()
    assert "Bootstrap" in r.summary().notes[-1]
    rb = r.risk_bands(2, level=0.05)
    assert (rb["lower"] <= rb["upper"]).all()
    assert rb.loc["lower at risk", "estimate"] == pytest.approx(r.at_risk(2)["at risk"].iloc[-1])
    held = at_risk(data, "g", ["nfci"], horizons=(2,), mode={"latest": 1.5}, bootstrap=Bootstrap("block", draws=40, seed=3))
    hb = held.risk_bands(2)  # each draw holds the mode too, so the band is around the estimate (it was the unheld one's)
    assert held.predictive(horizon=2).mode() == pytest.approx(1.5, abs=1e-6)
    assert hb.loc["median", "lower"] - 1e-9 <= hb.loc["median", "estimate"] <= hb.loc["median", "upper"] + 1e-9
    with pytest.raises(Exception, match="kind 'block' or 'pairs'"):
        at_risk(data, "g", ["nfci"], horizons=(1,), bootstrap=Bootstrap("wild", draws=5))


def test_the_backtest_scores_each_predictive_distribution():
    from pymetrix.stats import christoffersen, kupiec

    data = _data(T=110)
    r = at_risk(data, "g", ["nfci"], horizons=(1, 4), fit="skewnormal")
    bt = r.backtest(data, ("2001Q1", "2006Q4"))
    e = bt.errors
    assert set(e["horizon"]) == {1, 4} and (e["density"] == "skewnormal").all()
    row = e[(e["horizon"] == 4)].iloc[0]
    o = pd.Period(row["origin"], "Q")
    y = data.frame["g"]
    assert row["target"] == o + 4 and row["actual"] == pytest.approx(y.loc[o + 1 : o + 4].mean())
    assert row["pit"] == pytest.approx(row["predictive"].cdf(row["actual"]))
    assert row["crps"] == pytest.approx(row["predictive"].crps(row["actual"]))
    assert row["forecast"] == pytest.approx(row["predictive"].quantile(0.5))
    # the origin's refit used only the targets known by then: the last average ends at the origin
    first, last, n = bt.provenance.spec["estimation samples"][f"{o}, h=4"]
    assert pd.Period(last, "Q") == o - 4
    assert bt.density_accuracy().rows and len(bt.losses("g", 1, "crps")) > 10
    hits = (e[e["horizon"] == 1]["pit"] < 0.05).astype(int)
    assert 0 <= kupiec(hits, 0.05).p_value <= 1 and christoffersen(hits, 0.95).statistic >= 0
    again = bt.with_outturn(data)  # rescored from the kept distributions (the variable names the outcome, h = 1 only)
    one = again.errors[again.errors["horizon"] == 1]
    assert one["crps"].to_numpy() == pytest.approx(e[e["horizon"] == 1]["crps"].to_numpy())
    rolling = r.backtest(data, ("2001Q1", "2001Q4"), window=40, horizons=(1,))
    assert all(v[2] == 40 for v in rolling.provenance.spec["estimation samples"].values())


def test_kupiec_and_the_dynamic_quantile_test():
    from pymetrix.stats import dynamic_quantile, kupiec

    rng = np.random.default_rng(1)
    hits = (rng.random(300) < 0.08).astype(float)
    q = rng.normal(size=300)
    n, x = 300, hits.sum()
    lr = -2 * ((n - x) * np.log(0.95) + x * np.log(0.05) - (n - x) * np.log(1 - x / n) - x * np.log(x / n))
    assert kupiec(hits, 0.05).statistic == pytest.approx(lr)
    dq = dynamic_quantile(hits, q, 0.05)
    h = hits - 0.05
    X = np.column_stack([np.ones(296), *[h[4 - j : 300 - j] for j in range(1, 5)], q[4:]])
    b = np.linalg.lstsq(X, h[4:], rcond=None)[0]
    assert dq.statistic == pytest.approx(b @ X.T @ X @ b / (0.05 * 0.95)) and dq.df == 6
    # dated hits with missing periods: the lags join the rows either side of each gap, which is warned about
    idx = pd.period_range("1950Q1", periods=300, freq="Q")
    dated, quant = pd.Series(hits, idx), pd.Series(q, idx)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert dynamic_quantile(dated, quant, 0.05).statistic == pytest.approx(dq.statistic)  # no gap, no warning
    keep = np.ones(300, bool)
    keep[[100, 200]] = False
    with pytest.warns(UserWarning, match="2 gaps"):
        gapped = dynamic_quantile(dated[keep], quant[keep], 0.05)
    assert gapped.details["calendar gaps"] == 2


def test_the_hit_tests_of_an_at_risk_backtest():
    """quantile_hits: Kupiec's and the dynamic quantile test of each kept quantile's hits, by horizon, as the stats
    functions give them; an upper quantile's hits are the outturns above it, with tail 1 - q."""
    from pymetrix.stats import dynamic_quantile, kupiec

    data = _data(T=110)
    bt = at_risk(data, "g", ["nfci"], horizons=(1, 4), fit="skewnormal").backtest(data, ("2001Q1", "2006Q4"))
    table = bt.quantile_hits()
    assert table.index == [f"g, h={h}, q={q}{' (above)' if q in ('0.75', '0.95') else ''}"
                           for h in (1, 4) for q in ("0.05", "0.25", "0.5", "0.75", "0.95")]
    e = bt.errors[bt.errors["horizon"] == 1].dropna(subset=["actual"]).sort_values("target")
    idx = pd.PeriodIndex(e["target"])
    low = pd.Series((e["actual"] < e["q0.05"]).astype(float).to_numpy(), idx)
    row = table.rows[0]
    assert row[:4] == [len(e), int(low.sum()), pytest.approx(low.mean()), 0.05]
    assert row[4] == pytest.approx(kupiec(low, 0.05).statistic) and row[5] == pytest.approx(kupiec(low, 0.05).p_value)
    dq = dynamic_quantile(low, pd.Series(e["q0.05"].to_numpy(), idx), 0.05, 4)
    assert row[6] == pytest.approx(dq.statistic) and row[7] == pytest.approx(dq.p_value)
    high = (e["actual"] > e["q0.95"]).astype(float).to_numpy()
    assert table.rows[4][1] == int(high.sum()) and table.rows[4][3] == pytest.approx(0.05)
    assert table.rows[4][4] == pytest.approx(kupiec(high, 0.05).statistic)
    one = bt.quantile_hits(quantiles=[0.05], lags=1)
    assert one.index == ["g, h=1, q=0.05", "g, h=4, q=0.05"] and "1 lag of themselves" in " ".join(one.notes)
    with pytest.raises(NotFoundError, match="no 0.1 quantile kept"):
        bt.quantile_hits(quantiles=[0.1])
    plain = backtest(Equation("g ~ g[-1]").fit(data), data, ("2001Q1", "2002Q4"), horizon=1)
    with pytest.raises(SpecificationError, match="keep no quantiles"):
        plain.quantile_hits()
    from pymetrix.views import sections

    titles = [t for t, _ in sections(bt)]
    assert "Hit tests" in titles and "Hit tests" not in [t for t, _ in sections(plain)]


def test_the_hit_tests_dialog():
    from pymetrix.commands import QuantileHitTests, Session
    from pymetrix.commands.registry import COMMANDS

    s = Session()
    s.objects["data"] = _data(T=90)
    s.run(COMMANDS["FitAtRisk"].cls("g", "nfci", horizons="1"))
    s.run(COMMANDS["BacktestAtRisk"].cls("gar", "2000Q1", "2001Q4"))
    assert QuantileHitTests("nothing").validate(s)
    assert "keeps no 0.1 quantile" in QuantileHitTests("atrisk_backtest", quantiles="0.1").validate(s)[0]
    assert QuantileHitTests("atrisk_backtest", variables="zz").validate(s)
    step = QuantileHitTests("atrisk_backtest", quantiles="0.05, 0.95", lags=1)
    assert step.validate(s) == []
    s.run(step)
    assert s.history[-1].ok and s.history[-1].code == "hit_tests = atrisk_backtest.quantile_hits(quantiles=[0.05, 0.95], lags=1)"
    assert s["hit_tests"].index == ["g, h=1, q=0.05", "g, h=1, q=0.95 (above)"]
    namespace = {"atrisk_backtest": s["atrisk_backtest"]}
    exec(s.history[-1].code, namespace)  # noqa: S102 - the step's own code, replayed
    assert str(namespace["hit_tests"]) == str(s["hit_tests"])
    assert QuantileHitTests("atrisk_backtest").to_code() == "hit_tests = atrisk_backtest.quantile_hits()"
    s.objects["fit"] = Equation("g ~ g[-1]").fit(s["data"])
    s.run(COMMANDS["RunBacktest"].cls("fit", "2000Q1", "2000Q4", horizon=1, name="plain"))
    assert "keeps no quantiles" in QuantileHitTests("plain").validate(s)[0]


# -- the dialogs ------------------------------------------------------------------------------------------------------


def test_the_dialogs():
    from pymetrix.commands import Session
    from pymetrix.commands.registry import COMMANDS, from_json
    from pymetrix.views import sections

    s = Session()
    s.objects["data"] = _data(T=90)
    s.run(COMMANDS["FitAtRisk"].cls("g", "nfci", horizons="1"))
    assert s.history[-1].code == "gar = at_risk(data, 'g', ['nfci'], horizons=[1])"
    titles = [t for t, _ in sections(s.objects["gar"])]
    assert titles[0] == "Summary" and "Risk, h=1" in titles and "Fit, h=1" in titles
    cmd = COMMANDS["FitAtRisk"].cls("pch(cpi, 4)", "nfci, g", horizons="4", tail="both", restrictions="nfci + g = 1",
                                    bounds="nfci: 0, 1; g: , 1", draws=99)
    code = cmd.to_code()
    assert "tail='both'" in code and "restrictions=['nfci + g = 1']" in code and "bounds={'nfci': [0.0, 1.0], 'g': [None, 1.0]}" in code
    assert "Bootstrap('block', draws=99)" in code
    s.run(COMMANDS["BacktestAtRisk"].cls("gar", "2000Q1", "2001Q4"))
    assert s.history[-1].code == "atrisk_backtest = gar.backtest(data, ('2000Q1', '2001Q4'))"
    assert type(cmd).command_id == "pymetrix:fit_at_risk" and type(cmd).schema_version == 1
    assert suggested_tail("pch(cpi, 4)") == "both" and suggested_tail("d(urate, 4)") == "upper"
    assert suggested_tail("dlog(gdp)*400") == "lower" and suggested_tail("dlog(house_prices)") == "lower"
    assert COMMANDS["FitAtRisk"].cls.guess_fields({"outcome": "core_pce"}) == {"tail": "both"}


# -- atRisk's own pipeline, where R and atRisk are installed (its data stay in R: nothing is written) -------------------


def _atrisk_available() -> bool:
    if shutil.which("Rscript") is None:
        return False
    return subprocess.run(["Rscript", "-e", "library(atRisk); library(jsonlite)"], capture_output=True).returncode == 0


@pytest.mark.skipif(not _atrisk_available(), reason="R with atRisk and jsonlite")
def test_against_atrisks_us_example_live():
    """atRisk's data_US: one-quarter-ahead growth on the NFCI at the 5/25/75/95% quantiles (its f_compile_quantile and
    the skew-t fit). Our quantile regressions (exact, future="point" at h = 1) equal quantreg's fitted quantiles, and our
    skewed t matches them at least as closely as atRisk's (whose shape is bounded in [-1, 1])."""
    script = """
    library(atRisk); library(jsonlite); data(data_US); data(data_param_histo_US)
    y <- data_US$GDP[-1]; x <- data_US$NFCI[-nrow(data_US)]
    cq <- f_compile_quantile(c(0.05, 0.25, 0.75, 0.95), y, x)
    cat(toJSON(list(gdp = data_US$GDP, nfci = data_US$NFCI, qt = cq$res_qt, params = as.matrix(data_param_histo_US)), digits = NA))
    """
    out = json.loads(subprocess.run(["Rscript", "-e", script], capture_output=True, text=True, check=True).stdout)
    frame = pd.DataFrame({"gdp": out["gdp"], "nfci": out["nfci"]}, index=pd.period_range("1973Q1", periods=len(out["gdp"]), freq="Q"))
    r = at_risk(Dataset.from_frame(frame), "gdp", ["nfci"], horizons=(1,), quantiles=(0.05, 0.25, 0.75, 0.95), future="point",
                bounds={"const": (None, None)})  # a (vacuous) bound selects the exact linear programme, as quantreg's rq
    ours = r.quantiles(1).iloc[:-1].to_numpy()
    theirs = np.array(out["qt"])
    assert ours == pytest.approx(theirs, abs=1e-6)
    for row, p in zip(theirs, out["params"]):
        fitted = g.fit_skewt(g.MATCHED, row)
        ours_loss = np.sum((g.skewt_quantiles(g.MATCHED, *fitted) - row) ** 2)
        theirs_loss = np.sum((g.skewt_quantiles(g.MATCHED, *p) - row) ** 2)
        assert ours_loss <= theirs_loss + 1e-8


def test_the_dialogs_check_series_periods_and_settings_before_ok():
    from pymetrix.commands import Session
    from pymetrix.commands.projections import BacktestAtRisk, FitAtRisk

    s = Session()
    s.objects["data"] = Dataset.example("sample_macro").derive(gy="400*dlog(y)")
    assert FitAtRisk("dlog(y)*400", "c, i", start="2001Q1").validate(s) == []
    assert FitAtRisk("dlog(gdp)*400", "c, zz").validate(s) == ["no series 'gdp' in data", "no series 'zz' in data"]
    assert FitAtRisk("gy", "c", start="spring").validate(s)[0].startswith("the sample's start is a period of the data's frequency (Q)")
    assert FitAtRisk("gy", "c", start="2010Q1", end="2005Q1").validate(s) == ["the sample's start (2010Q1) is after the sample's end (2005Q1)"]
    assert FitAtRisk("gy", "c", horizons="0, 4").validate(s) == ["the horizons are 1 or more periods ahead"]
    assert FitAtRisk("gy", "c", quantiles="0.05, 1.5").validate(s) == ["the quantiles are between 0 and 1"]
    assert "whole numbers" in FitAtRisk("gy", "c", horizons="one").validate(s)[0]
    assert FitAtRisk("gy", "", data="nodata").validate(s) == ["no dataset named 'nodata' for the data", "choose at least one regressor"]
    s.run(FitAtRisk("gy", "c", horizons="1", name="gar"))
    assert BacktestAtRisk("gar", "2015Q1", "2018Q4").validate(s) == []
    assert BacktestAtRisk("nope", "2015Q1", "2018Q4").validate(s) == ["no at-risk model named 'nope'"]
    assert BacktestAtRisk("data", "2015Q1", "2018Q4").validate(s)[0].startswith("data is a Dataset, not an at-risk model")
    assert BacktestAtRisk("gar", "2018Q4", "2015Q1").validate(s) == ["the first origin (2018Q4) is after the last origin (2015Q1)"]
    assert BacktestAtRisk("gar", "spring", "2018Q4").validate(s)[0].startswith("the first origin is a period of the data's frequency (Q)")


def test_workers_fit_the_horizons_distributions_to_the_same_numbers(monkeypatch):
    """With workers, each horizon's chain of distribution fits runs in its own process: the same parameters, quantiles
    and measures as one after another, and the pool is used only where the fits take time."""
    from pymetrix import _processes

    data = _data(T=80, seed=3)
    one = at_risk(data, "g", ["nfci"], horizons=(1, 4), fit="skewnormal")
    two = at_risk(data, "g", ["nfci"], horizons=(1, 4), fit="skewnormal", workers=2)
    for h in (1, 4):
        np.testing.assert_array_equal(one.parameters[h].to_numpy(), two.parameters[h].to_numpy())
        pd.testing.assert_frame_equal(one.risk(h), two.risk(h), check_exact=True)
    pooled = []
    monkeypatch.setattr(_processes, "run_in_pool", lambda jobs, *a, **k: pooled.append(len(jobs)))
    at_risk(data, "g", ["nfci"], horizons=(1, 4), fit="skewnormal", workers=2)  # None from the pool: fitted here
    at_risk(data, "g", ["nfci"], horizons=(1, 4), fit="normal", workers=2)
    at_risk(data, "g", ["nfci"], horizons=(1,), fit="skewnormal", workers=2)
    assert pooled == [2]
