"""PanelPoisson: Poisson counts on a panel with fixed (conditional likelihood) or gamma random effects.

Fixed effects: the conditional estimates and their standard errors are those of a pooled Poisson with a dummy for
each entity (Cameron and Trivedi 2013, section 9.4), here statsmodels' GLM; the sandwich ("white") is its covariance
clustered by entity, without a small-sample factor. Random effects: the likelihood is the gamma mixture's, checked by
numerical integration; with one observation per entity it is the NB2 negative binomial's (statsmodels').
"""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import integrate
from scipy import stats as st

import pymetrix as pmx
from pymetrix.errors import SpecificationError

FIXED, RANDOM = pmx.PanelPoisson(effects="fixed"), pmx.PanelPoisson(effects="random")


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(3)
    G, T = 300, 5
    entity, year = np.repeat(np.arange(G), T), np.tile(np.arange(2000, 2000 + T), G)
    a = rng.normal(size=G)
    x = rng.normal(size=G * T) + 0.5 * a[entity]  # correlated with the effect: only fixed effects are consistent
    z = rng.normal(size=G * T)
    u = rng.gamma(2.0, 0.5, size=G)  # mean 1, variance 0.5
    frame = pd.DataFrame({"firm": entity, "year": year, "x": x, "z": z, "size": a[entity],
                          "yfe": rng.poisson(np.exp(0.3 + 0.5 * x - 0.2 * z + a[entity])),
                          "yre": rng.poisson(u[entity] * np.exp(0.3 + 0.5 * x - 0.2 * z))})
    data = pmx.Dataset.from_frame(frame.assign(year=pd.PeriodIndex(frame["year"], freq="Y")), entity="firm", time="year")
    return frame, data


def _dummies(frame, cov_type="nonrobust", **kw):
    keep = (frame.groupby("firm")["yfe"].transform("sum") > 0).to_numpy()
    X = pd.concat([frame[["x", "z"]], pd.get_dummies(frame["firm"], prefix="f", dtype=float)], axis=1)[keep]
    X = X.loc[:, X.sum() != 0]
    return sm.GLM(frame["yfe"][keep], X, family=sm.families.Poisson()).fit(tol=1e-13, cov_type=cov_type, **kw), keep


def test_fixed_effects_are_the_dummy_variable_poisson(panel):
    frame, data = panel
    fit = pmx.Equation("yfe ~ x + z", family=FIXED).fit(data, method=pmx.ML())
    reference, keep = _dummies(frame)
    assert fit.params.names == ("x", "z")  # the constant drops out
    np.testing.assert_allclose(fit.params.values, reference.params[["x", "z"]], rtol=1e-9)
    np.testing.assert_allclose(fit.params.se, reference.bse[["x", "z"]], rtol=1e-8)
    # the fitted values are the dummy model's: each entity's effect at its estimate
    np.testing.assert_allclose(fit.fitted.to_numpy(), reference.fittedvalues.to_numpy(), rtol=1e-6)
    assert fit.stats["nobs"] == keep.sum() and fit.stats["entities"] == frame["firm"][keep].nunique()
    assert any("only zero counts" in note for note in fit.extra["notes"])


def test_fixed_effects_sandwich_is_clustered_by_entity(panel):
    frame, data = panel
    fit = pmx.Equation("yfe ~ x + z", family=FIXED).fit(data, method=pmx.ML(cov="white"))
    keep = (frame.groupby("firm")["yfe"].transform("sum") > 0).to_numpy()
    reference, _ = _dummies(frame, "cluster", cov_kwds={"groups": frame["firm"][keep].to_numpy(), "use_correction": False})
    np.testing.assert_allclose(fit.params.se, reference.bse[["x", "z"]], rtol=1e-8)


def test_random_effects_likelihood_is_the_gamma_mixture(panel):
    frame, data = panel
    fit = pmx.Equation("yre ~ x + z", family=RANDOM).fit(data, method=pmx.ML())
    assert fit.params.names == ("const", "x", "z", "alpha")
    assert fit.params["alpha"] == pytest.approx(0.5, abs=0.1) and fit.params["x"] == pytest.approx(0.5, abs=0.05)
    b, alpha = fit.params.values[:3], fit.params["alpha"]
    total = 0.0
    for _, rows in frame.groupby("firm"):
        lam = np.exp(b[0] + b[1] * rows["x"] + b[2] * rows["z"]).to_numpy()
        counts = rows["yre"].to_numpy()
        density = lambda u, lam=lam, counts=counts: (np.prod(st.poisson.pmf(counts, u * lam))
                                                    * st.gamma.pdf(u, 1 / alpha, scale=alpha))
        total += np.log(integrate.quad(density, 0, np.inf, limit=200, epsabs=0, epsrel=1e-12)[0])
    assert fit.stats["loglike"] == pytest.approx(total, rel=1e-10)


def test_random_effects_with_one_observation_each_are_the_negative_binomial(panel):
    frame, _ = panel
    first = frame.groupby("firm").head(1)
    data = pmx.Dataset.from_frame(first.assign(year=pd.PeriodIndex(first["year"], freq="Y")), entity="firm", time="year")
    fit = pmx.Equation("yre ~ x + z", family=RANDOM).fit(data, method=pmx.ML())
    nb = pmx.Equation("yre ~ x + z", family=pmx.NegativeBinomial()).fit(data, method=pmx.ML())
    np.testing.assert_allclose(fit.params.values, nb.params.values, rtol=1e-6)
    np.testing.assert_allclose(fit.params.se, nb.params.se, rtol=1e-5)
    assert fit.stats["loglike"] == pytest.approx(nb.stats["loglike"], rel=1e-10)
    reference = sm.NegativeBinomial(first["yre"], sm.add_constant(first[["x", "z"]])).fit(disp=0, maxiter=500)
    np.testing.assert_allclose(fit.params.values, reference.params, rtol=1e-4)


def test_refusals(panel):
    frame, data = panel
    with pytest.raises(SpecificationError, match="does not vary within an entity"):
        pmx.Equation("yfe ~ x + size", family=FIXED).fit(data, method=pmx.ML())
    flat = pmx.Dataset.from_frame(frame.drop(columns="year").reset_index(names="obs"), entity="obs")
    with pytest.raises(SpecificationError, match="panel dataset"):
        pmx.Equation("yfe ~ x", family=FIXED).fit(flat, method=pmx.ML())
    with pytest.raises(SpecificationError, match="effects is"):
        pmx.PanelPoisson(effects="mixed")
    fit = pmx.Equation("yfe ~ x + z", family=FIXED).fit(data, method=pmx.ML())
    with pytest.raises(SpecificationError, match="conditions out"):
        fit.predict(data)
    with pytest.raises(SpecificationError, match="conditions out"):
        fit.marginal_effects()
    with pytest.raises(SpecificationError, match="independent observations"):
        pmx.vuong(fit, fit)


def test_random_effects_predict_and_margins(panel):
    _, data = panel
    fit = pmx.Equation("yre ~ x + z", family=RANDOM).fit(data, method=pmx.ML())
    np.testing.assert_allclose(fit.predict(data).reindex(fit.fitted.index).to_numpy(), fit.fitted.to_numpy(), rtol=1e-10)
    effects = fit.marginal_effects().to_frame()["effect"]
    assert effects["x"] == pytest.approx(fit.params["x"] * fit.fitted.mean(), rel=1e-6)


def test_from_the_equation_dialog(panel):
    from pymetrix.commands.builtin import FitEquation

    _, data = panel
    for choice, effects in (("poisson fixed effects", "fixed"), ("poisson random effects", "random")):
        family = FitEquation(name="m", formula="yre ~ x + z", method="ML", family=choice)._family()
        assert family == pmx.PanelPoisson(effects=effects)


@pytest.mark.parametrize("effects", ["fixed", "random"])
def test_scores_are_the_likelihood_s_derivatives(panel, effects):
    """The analytic scores the covariance differentiates, against central differences of each row's likelihood."""
    from pymetrix.estimation.limited import build
    from pymetrix.estimation.numdiff import jacobian

    frame, _ = panel
    keep = (frame.groupby("firm")["yfe"].transform("sum") > 0).to_numpy()
    rows = frame[keep]
    y, groups = rows["yfe"].to_numpy(float), pd.factorize(rows["firm"])[0]
    X = rows[["x", "z"]].to_numpy() if effects == "fixed" else np.column_stack([np.ones(len(rows)), rows[["x", "z"]]])
    offset = np.random.default_rng(5).normal(size=len(rows))
    model = build(pmx.PanelPoisson(effects=effects), y, X, ["x", "z"] if effects == "fixed" else ["const", "x", "z"],
                  groups=groups, offset=offset)
    theta = np.r_[model.start[:-1], np.log(0.3)] if effects == "random" else model.start + 0.1
    np.testing.assert_allclose(model.score(theta), jacobian(model.loglike, theta), rtol=1e-6, atol=1e-7)
