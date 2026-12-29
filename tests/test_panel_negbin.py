"""PanelNegativeBinomial: Hausman, Hall and Griliches's (1984) negative binomials on a panel, with fixed
(conditional on each entity's total) or Beta random effects on the dispersion.

Each likelihood is rebuilt here from scipy's negative binomial, independently of pymetrix's closed forms. Given its
dispersion delta_i, y_it is negative binomial with size l_it = exp(x_it b) and probability p_i = 1 / (1 + delta_i).
Random effects: the entity's probability is integrated numerically over p_i ~ Beta(r, s). Fixed effects: the sum of
an entity's counts is negative binomial with size sum_t l_it and the same p_i, so its counts given their total are
the joint probability over the total's, which must not depend on p_i. The estimates are those that maximise the
rebuilt likelihood (scipy's optimiser), and the standard errors its numerical Hessian's.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, optimize
from scipy import stats as st
from statsmodels.tools.numdiff import approx_hess

import pymetrix as pmx
from pymetrix.errors import SpecificationError

FIXED, RANDOM = pmx.PanelNegativeBinomial(effects="fixed"), pmx.PanelNegativeBinomial(effects="random")


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(11)
    G, T = 150, 4
    entity, year = np.repeat(np.arange(G), T), np.tile(np.arange(2000, 2000 + T), G)
    x = rng.normal(size=G * T)
    size = rng.normal(size=G)[entity]  # constant within an entity: the model can still estimate it
    p = rng.beta(6.0, 3.0, size=G)[entity]  # 1 / (1 + delta_i) ~ Beta(6, 3)
    lam = np.exp(0.8 + 0.4 * x + 0.3 * size)
    frame = pd.DataFrame({"firm": entity, "year": year, "x": x, "size": size, "y": rng.negative_binomial(lam, p)})
    data = pmx.Dataset.from_frame(frame.assign(year=pd.PeriodIndex(frame["year"], freq="Y")), entity="firm", time="year")
    return frame, data


def _lam(b, frame):
    return np.exp(b[0] + b[1] * frame["x"].to_numpy() + b[2] * frame["size"].to_numpy())


def _fixed_ll(b, frame, p=0.37):
    """The conditional log likelihood from scipy's negative binomial, at an arbitrary p (it cancels)."""
    lam = _lam(b, frame)
    joint = pd.Series(st.nbinom.logpmf(frame["y"], lam, p)).groupby(frame["firm"].to_numpy()).sum()
    totals = frame.groupby("firm")["y"].sum()
    sizes = pd.Series(lam).groupby(frame["firm"].to_numpy()).sum()
    return float(np.sum(joint - st.nbinom.logpmf(totals, sizes, p)))


def _random_ll(t, frame):
    b, r, s = t[:3], np.exp(t[3]), np.exp(t[4])
    lam, y, total = _lam(b, frame), frame["y"].to_numpy(), 0.0
    for firm in np.unique(frame["firm"]):
        rows = frame["firm"].to_numpy() == firm
        density = lambda p, l=lam[rows], c=y[rows]: np.exp(np.sum(st.nbinom.logpmf(c, l, p))) * st.beta.pdf(p, r, s)
        total += np.log(integrate.quad(density, 0, 1, limit=200, epsabs=0, epsrel=1e-11)[0])
    return total


def test_fixed_effects_maximise_the_conditional_likelihood(panel):
    frame, data = panel
    fit = pmx.Equation("y ~ x + size", family=FIXED).fit(data, method=pmx.ML())
    assert fit.params.names == ("const", "x", "size")
    assert fit.stats["loglike"] == pytest.approx(_fixed_ll(fit.params.values, frame), rel=1e-12)
    assert _fixed_ll(fit.params.values, frame, p=0.81) == pytest.approx(fit.stats["loglike"], rel=1e-12)
    best = optimize.minimize(lambda b: -_fixed_ll(b, frame), np.zeros(3), method="BFGS", options={"gtol": 1e-9})
    np.testing.assert_allclose(fit.params.values, best.x, atol=2e-5)
    se = np.sqrt(np.diag(np.linalg.inv(-approx_hess(fit.params.values, lambda b: _fixed_ll(b, frame)))))
    np.testing.assert_allclose(fit.params.se, se, rtol=1e-4)


def test_random_effects_likelihood_is_the_beta_mixture(panel):
    frame, data = panel
    fit = pmx.Equation("y ~ x + size", family=RANDOM).fit(data, method=pmx.ML())
    assert fit.params.names == ("const", "x", "size", "r", "s")
    assert abs(fit.params["x"] - 0.4) < 3 * fit.params.se[1]  # sampling error: over 200 samples the mean is 0.402
    t = np.r_[fit.params.values[:3], np.log(fit.params["r"]), np.log(fit.params["s"])]
    assert fit.stats["loglike"] == pytest.approx(_random_ll(t, frame), rel=1e-10)
    step = np.r_[np.zeros(3), 1e-3, -1e-3]  # a maximum: moving r or s lowers it
    assert _random_ll(t + step, frame) < fit.stats["loglike"] and _random_ll(t - step, frame) < fit.stats["loglike"]


def test_random_effects_predictions_are_the_mean(panel):
    frame, data = panel
    fit = pmx.Equation("y ~ x + size", family=RANDOM).fit(data, method=pmx.ML())
    r, s = fit.params["r"], fit.params["s"]
    expected = _lam(fit.params.values, frame) * s / (r - 1)  # E[delta] = E[(1 - p) / p] = s / (r - 1)
    np.testing.assert_allclose(fit.predict(data).to_numpy(), expected, rtol=1e-10)
    assert frame["y"].mean() == pytest.approx(expected.mean(), rel=0.1)


def test_refusals_and_the_dialog(panel):
    from pymetrix.commands.builtin import FitEquation

    frame, data = panel
    with pytest.raises(SpecificationError, match="effects is"):
        pmx.PanelNegativeBinomial(effects="pooled")
    flat = pmx.Dataset.from_frame(frame.drop(columns="year").reset_index(names="obs"), entity="obs")
    with pytest.raises(SpecificationError, match="panel dataset"):
        pmx.Equation("y ~ x", family=FIXED).fit(flat, method=pmx.ML())
    fit = pmx.Equation("y ~ x + size", family=FIXED).fit(data, method=pmx.ML())
    with pytest.raises(SpecificationError, match="conditions out"):
        fit.predict(data)
    with pytest.raises(SpecificationError, match="independent observations"):
        pmx.vuong(fit, fit)
    for choice, effects in (("negative binomial fixed effects", "fixed"), ("negative binomial random effects", "random")):
        family = FitEquation(name="m", formula="y ~ x", method="ML", family=choice)._family()
        assert family == pmx.PanelNegativeBinomial(effects=effects)


@pytest.mark.parametrize("effects", ["fixed", "random"])
def test_scores_are_the_likelihood_s_derivatives(panel, effects):
    """The analytic scores the covariance differentiates, against central differences of each row's likelihood."""
    from pymetrix.estimation.limited import build
    from pymetrix.estimation.numdiff import jacobian

    frame, _ = panel
    y, groups = frame["y"].to_numpy(float), frame["firm"].to_numpy()
    X = np.column_stack([np.ones(len(frame)), frame[["x", "size"]]])
    offset = np.random.default_rng(5).normal(size=len(frame))
    model = build(pmx.PanelNegativeBinomial(effects=effects), y, X, ["const", "x", "size"], groups=groups, offset=offset)
    theta = model.start + 0.1
    np.testing.assert_allclose(model.score(theta), jacobian(model.loglike, theta), rtol=1e-6, atol=1e-7)
