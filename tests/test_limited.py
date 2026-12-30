"""Limited dependent variables, checked independently: Tobit and Heckman against Wooldridge's published Mroz
results; the negative binomial, zero-inflated Poisson, ordered and multinomial models against statsmodels' own
implementations (pymetrix writes its own likelihoods); marginal effects against finite differences done by hand
and, for the probit, the textbook formula."""

import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")

from pymetrix import ML, Dataset, Equation, Heckman  # noqa: E402
from pymetrix.errors import SpecificationError  # noqa: E402
from pymetrix.estimation import Multinomial, NegativeBinomial, OrderedLogit, OrderedProbit, Probit, Tobit, ZeroInflatedPoisson  # noqa: E402


@pytest.fixture(scope="module")
def mroz():
    return Dataset.example("mroz")  # bundled: Mroz (1987), as in Wooldridge


@pytest.fixture(scope="module")
def sim():
    rng = np.random.default_rng(11)
    n = 1500
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    d = rng.integers(0, 2, n).astype(float)
    mu = np.exp(0.4 + 0.5 * x1 - 0.3 * x2)
    nb = rng.negative_binomial(1 / 0.6, 1 / (1 + 0.6 * mu))  # NB2 with alpha 0.6
    zero = rng.random(n) < 1 / (1 + np.exp(-(-0.5 + 0.8 * x2)))
    zip_y = np.where(zero, 0, rng.poisson(mu))
    latent = 0.8 * x1 - 0.5 * x2 + 0.4 * d + rng.logistic(size=n)
    ordered = np.digitize(latent, [-1.0, 0.5, 1.5]).astype(float)  # four outcomes, 0 to 3
    u = rng.gumbel(size=(n, 3))
    choice = np.argmax(np.column_stack([u[:, 0], 0.5 + 1.0 * x1 + u[:, 1], -0.3 - 0.7 * x2 + u[:, 2]]), axis=1).astype(float)
    frame = pd.DataFrame({"obs": range(n), "x1": x1, "x2": x2, "d": d, "nb": nb.astype(float), "zip": zip_y.astype(float),
                          "ord": ordered, "choice": choice})
    return Dataset.from_frame(frame, entity="obs")


def _fit(eq, data, method=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return eq.fit(data, method=method or ML())


def _sm(model, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(disp=False, maxiter=2000, **kw)


@pytest.mark.reference("Tobit", ref="published (Wooldridge, MROZ hours equation)",
                       what="coefficients and standard errors as printed", tol="0.01")
def test_tobit_matches_wooldridge(mroz):
    # Wooldridge, Introductory Econometrics, Table 17.2: hours of married women, censored at zero
    fit = _fit(Equation("hours ~ nwifeinc + educ + exper + expersq + age + kidslt6 + kidsge6", family=Tobit(left=0)), mroz)
    p = fit.params.as_dict()
    expected = {"const": 965.31, "nwifeinc": -8.81, "educ": 80.65, "exper": 131.56, "expersq": -1.86, "age": -54.41,
                "kidslt6": -894.02, "kidsge6": -16.22, "sigma": 1122.02}
    for name, value in expected.items():
        assert p[name] == pytest.approx(value, abs=0.01 + 1e-5 * abs(value)), name
    assert fit.stats["loglike"] == pytest.approx(-3819.09, abs=0.01)
    se = dict(zip(fit.params.names, fit.params.se))
    assert se["educ"] == pytest.approx(21.58, abs=0.05) and se["kidslt6"] == pytest.approx(111.88, abs=0.1)  # Table 17.2's
    assert np.all(fit.fitted >= 0)  # E[y] of a variable censored at zero


@pytest.mark.reference("Heckman", ref="published (Wooldridge, MROZ)",
                       what="two-step coefficients and standard errors", tol="5e-4")
def test_heckman_two_step_matches_wooldridge(mroz):
    # Wooldridge, Example 17.5: log wage, selected by labour-force participation
    fit = _fit(Equation("lwage ~ educ + exper + expersq"), mroz,
               Heckman(selection="inlf ~ nwifeinc + educ + exper + expersq + age + kidslt6 + kidsge6"))
    p, se = fit.params.as_dict(), dict(zip(fit.params.names, fit.params.se))
    assert p["educ"] == pytest.approx(0.1091, abs=5e-4) and se["educ"] == pytest.approx(0.0156, abs=5e-4)
    assert p["exper"] == pytest.approx(0.0439, abs=5e-4) and p["expersq"] == pytest.approx(-0.00086, abs=2e-5)
    assert p["const"] == pytest.approx(-0.5781, abs=1e-3) and p["lambda"] == pytest.approx(0.0323, abs=1e-3)
    assert se["lambda"] == pytest.approx(0.1336, abs=2e-3)
    assert fit.stats["nobs_selected"] == 428 and fit.stats["nobs"] == 753
    ml = _fit(Equation("lwage ~ educ + exper + expersq"), mroz,
              Heckman(selection="inlf ~ nwifeinc + educ + exper + expersq + age + kidslt6 + kidsge6", estimator="ml"))
    assert ml.params["educ"] == pytest.approx(p["educ"], abs=0.01)  # close to the two-step estimate
    assert abs(ml.params["rho"]) < 0.5 and ml.stats["lambda"] == pytest.approx(ml.params["rho"] * ml.params["sigma"])


@pytest.mark.reference("Heckman", ref="recovery from simulation",
                       what="ML coefficients, rho and sigma near the true values", tol="0.08")
def test_heckman_ml_recovers_a_simulated_selection():
    rng = np.random.default_rng(5)
    n = 4000
    z, x = rng.normal(size=n), rng.normal(size=n)
    e = rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], size=n)  # selection and outcome errors, rho = 0.6
    s = (0.3 + 1.0 * z + 0.5 * x + e[:, 0] > 0).astype(float)
    y = np.where(s == 1, 1.0 + 2.0 * x + 1.5 * e[:, 1], np.nan)  # sigma 1.5
    data = Dataset.from_frame(pd.DataFrame({"i": range(n), "y": y, "s": s, "z": z, "x": x}), entity="i")
    fit = _fit(Equation("y ~ x"), data, Heckman(selection="s ~ z + x", estimator="ml"))
    assert fit.params["x"] == pytest.approx(2.0, abs=0.08) and fit.params["rho"] == pytest.approx(0.6, abs=0.08)
    assert fit.params["sigma"] == pytest.approx(1.5, abs=0.06)
    ols = Equation("y ~ x").fit(data)
    assert abs(ols.params["const"] - 1.0) > abs(fit.params["const"] - 1.0)  # least squares on the selected is biased


@pytest.mark.reference("Heckman", ref="the outer product of scores written here (BHHH)",
                       what="cov='opg' standard errors of the ML fit, rho and sigma included", tol="1e-5 relative")
def test_heckman_ml_opg_is_the_outer_product_of_the_scores(mroz):
    from scipy.stats import norm

    eq, sel = Equation("lwage ~ educ + exper"), "inlf ~ educ + exper + kidslt6 + nwifeinc"
    fit = _fit(eq, mroz, Heckman(sel, estimator="ml", cov="opg"))
    f = mroz.frame.reset_index(drop=True)
    X = np.column_stack([np.ones(len(f)), f[["educ", "exper"]]])
    Z = np.column_stack([np.ones(len(f)), f[["educ", "exper", "kidslt6", "nwifeinc"]]])
    s, y = f["inlf"].to_numpy() == 1, f["lwage"].fillna(0).to_numpy()

    def loglike(t):  # each woman's log likelihood, in (beta, gamma, rho, sigma) as reported
        b, g, rho, sigma = t[:3], t[3:8], t[8], t[9]
        u = (y - X @ b) / sigma
        on = norm.logpdf(u) - np.log(sigma) + norm.logcdf((Z @ g + rho * u) / np.sqrt(1 - rho**2))
        return np.where(s, on, norm.logcdf(-(Z @ g)))

    t = np.asarray(fit.params.values, float)
    h = 1e-6 * np.maximum(1.0, np.abs(t))
    S = np.column_stack([(loglike(t + h[i] * np.eye(10)[i]) - loglike(t - h[i] * np.eye(10)[i])) / (2 * h[i])
                         for i in range(10)])
    assert fit.params.se == pytest.approx(np.sqrt(np.diag(np.linalg.inv(S.T @ S))), rel=1e-5)
    classic = _fit(eq, mroz, Heckman(sel, estimator="ml"))
    assert fit.params.values == pytest.approx(classic.params.values, rel=1e-10)  # only the covariance changes


@pytest.mark.reference("NegativeBinomial", ref="the outer product of scores written here (BHHH)",
                       what="ML(cov='opg') standard errors of the NB2 model, alpha included", tol="1e-5 relative")
def test_negative_binomial_opg_is_the_outer_product_of_the_scores(sim):
    from scipy.special import gammaln

    fit = _fit(Equation("nb ~ x1 + x2", family=NegativeBinomial()), sim, ML(cov="opg"))
    f = sim.frame.reset_index(drop=True)
    X, y = np.column_stack([np.ones(len(f)), f[["x1", "x2"]]]), f["nb"].to_numpy(float)

    def loglike(t):  # NB2, in (beta, alpha) as reported
        mu, theta = np.exp(X @ t[:3]), 1 / t[3]
        return (gammaln(y + theta) - gammaln(theta) - gammaln(y + 1) + theta * np.log(theta / (theta + mu))
                + y * np.log(mu / (theta + mu)))

    t = np.asarray(fit.params.values, float)
    h = 1e-6 * np.maximum(1.0, np.abs(t))
    S = np.column_stack([(loglike(t + h[i] * np.eye(4)[i]) - loglike(t - h[i] * np.eye(4)[i])) / (2 * h[i])
                         for i in range(4)])
    assert fit.params.se == pytest.approx(np.sqrt(np.diag(np.linalg.inv(S.T @ S))), rel=1e-5)
    classic = _fit(Equation("nb ~ x1 + x2", family=NegativeBinomial()), sim)
    assert fit.params.values == pytest.approx(classic.params.values, rel=1e-10)  # only the covariance changes


@pytest.mark.reference("NegativeBinomial", ref="statsmodels NegativeBinomial",
                       what="coefficients, standard errors, log likelihood", tol="1e-4 (s.e. 2e-3)")
def test_negative_binomial_matches_statsmodels(sim):
    import statsmodels.api as sm

    fit = _fit(Equation("nb ~ x1 + x2", family=NegativeBinomial()), sim)
    f = sim.frame.reset_index(drop=True)
    ref = _sm(sm.NegativeBinomial(f["nb"], sm.add_constant(f[["x1", "x2"]]), loglike_method="nb2"))
    assert fit.params.values == pytest.approx(ref.params.to_numpy(), rel=1e-4)
    assert fit.params.se == pytest.approx(ref.bse.to_numpy(), rel=2e-3)
    assert fit.stats["loglike"] == pytest.approx(ref.llf, rel=1e-8)
    assert fit.params["alpha"] == pytest.approx(0.6, abs=0.1)


@pytest.mark.reference("NegativeBinomial", ref="statsmodels NegativeBinomial (loglike_method='nb1')",
                       what="NB1 (form='nb1'): coefficients, standard errors, log likelihood", tol="1e-4 (s.e. 2e-3)")
def test_negative_binomial_nb1_matches_statsmodels(sim):
    import statsmodels.api as sm

    fit = _fit(Equation("nb ~ x1 + x2", family=NegativeBinomial(form="nb1")), sim)
    f = sim.frame.reset_index(drop=True)
    ref = _sm(sm.NegativeBinomial(f["nb"], sm.add_constant(f[["x1", "x2"]]), loglike_method="nb1"))
    assert fit.params.names[-1] == "alpha"
    assert fit.params.values == pytest.approx(ref.params.to_numpy(), rel=1e-4)
    assert fit.params.se == pytest.approx(ref.bse.to_numpy(), rel=2e-3)
    assert fit.stats["loglike"] == pytest.approx(ref.llf, rel=1e-8)


@pytest.mark.reference("NegativeBinomial", ref="the NEGBIN P likelihood written here (Greene 2008, eq. 2-14)",
                       what="NBP (form='nbp'): the log likelihood at the estimates, its maximum, and P = 2 giving NB2",
                       tol="1e-8 relative")
def test_negative_binomial_nbp_maximises_greenes_likelihood(sim):
    from scipy import optimize
    from scipy.special import gammaln

    f = sim.frame.reset_index(drop=True)
    X, y = np.column_stack([np.ones(len(f)), f[["x1", "x2"]]]), f["nb"].to_numpy(float)

    def loglike(t):  # beta, theta and P, as Greene writes it: shape theta lambda^(2-P), s = shape / (shape + lambda)
        lam = np.exp(X @ t[:3])
        shape = t[3] * lam ** (2 - t[4])
        return np.sum(gammaln(shape + y) - gammaln(y + 1) - gammaln(shape) + shape * np.log(shape / (shape + lam))
                      + y * np.log(lam / (shape + lam)))

    fit = _fit(Equation("nb ~ x1 + x2", family=NegativeBinomial(form="nbp")), sim)
    assert list(fit.params.names[-2:]) == ["alpha", "P"]
    b, alpha, power = np.asarray(fit.params.values[:3]), fit.params["alpha"], fit.params["P"]
    ours = np.r_[b, 1 / alpha, power]
    assert fit.stats["loglike"] == pytest.approx(loglike(ours), rel=1e-10)
    best = optimize.minimize(lambda t: -loglike(t), ours + 0.01, method="Nelder-Mead",
                             options={"xatol": 1e-9, "fatol": 1e-9, "maxiter": 20000})
    assert -best.fun <= fit.stats["loglike"] + 1e-6  # nothing higher nearby
    assert power == pytest.approx(2, abs=0.3)  # the data are NB2
    nb2 = _fit(Equation("nb ~ x1 + x2", family=NegativeBinomial()), sim)
    assert nb2.stats["loglike"] == pytest.approx(loglike(np.r_[nb2.params.values[:3], 1 / nb2.params["alpha"], 2.0]),
                                                 rel=1e-10)


def test_negative_binomial_form_is_checked():
    with pytest.raises(ValueError, match="nb2"):
        NegativeBinomial(form="nb3")


@pytest.mark.reference("ZeroInflatedPoisson", ref="statsmodels ZeroInflatedPoisson",
                       what="coefficients and standard errors", tol="1e-4 (s.e. 1e-3)")
def test_zero_inflated_poisson_matches_statsmodels(sim):
    import statsmodels.api as sm
    from statsmodels.discrete.count_model import ZeroInflatedPoisson as SMZIP

    fit = _fit(Equation("zip ~ x1 + x2", family=ZeroInflatedPoisson(inflate="x2")), sim)
    f = sim.frame.reset_index(drop=True)
    ref = _sm(SMZIP(f["zip"], sm.add_constant(f[["x1", "x2"]]), exog_infl=sm.add_constant(f[["x2"]]), inflation="logit"))
    ours = fit.params.as_dict()
    theirs = dict(zip(ref.params.index, ref.params.to_numpy()))
    assert ours["x1"] == pytest.approx(theirs["x1"], rel=1e-4) and ours["inflate: x2"] == pytest.approx(theirs["inflate_x2"], rel=1e-3)
    assert fit.stats["loglike"] == pytest.approx(ref.llf, rel=1e-8)


@pytest.mark.parametrize("family, distr", [(OrderedLogit(), "logit"), (OrderedProbit(), "probit")])
@pytest.mark.reference("OrderedLogit", "OrderedProbit", ref="statsmodels OrderedModel",
                       what="coefficients, cut points, standard errors", tol="1e-4")
def test_ordered_models_match_statsmodels(sim, family, distr):
    from statsmodels.miscmodels.ordinal_model import OrderedModel

    fit = _fit(Equation("ord ~ x1 + x2 + d", family=family), sim)
    f = sim.frame.reset_index(drop=True)
    ref = _sm(OrderedModel(f["ord"], f[["x1", "x2", "d"]], distr=distr), method="bfgs")
    beta = fit.params.values[:3]
    assert beta == pytest.approx(ref.params.to_numpy()[:3], rel=1e-4)
    thresholds = ref.model.transform_threshold_params(ref.params.to_numpy())[1:-1]
    assert fit.params.values[3:] == pytest.approx(thresholds, rel=1e-4)  # the cut points
    assert fit.stats["loglike"] == pytest.approx(ref.llf, rel=1e-8)
    assert "const" not in fit.params.names and list(fit.params.names[3:]) == ["cut1", "cut2", "cut3"]


@pytest.mark.reference("Multinomial", ref="statsmodels MNLogit",
                       what="coefficients and standard errors", tol="1e-4 (s.e. 2e-3)")
def test_multinomial_logit_matches_statsmodels(sim):
    import statsmodels.api as sm

    fit = _fit(Equation("choice ~ x1 + x2", family=Multinomial()), sim)
    f = sim.frame.reset_index(drop=True)
    ref = _sm(sm.MNLogit(f["choice"], sm.add_constant(f[["x1", "x2"]])))
    assert fit.params.values == pytest.approx(ref.params.to_numpy().T.ravel(), rel=1e-4)
    assert fit.params.se == pytest.approx(ref.bse.to_numpy().T.ravel(), rel=2e-3)
    assert fit.params.names[0] == "1: const"
    probs = fit.predict(sim)
    assert probs.shape == (1500, 3) and np.allclose(probs.sum(axis=1), 1.0)


@pytest.mark.reference("Multinomial", ref="hand formula", what="score and standard errors",
                       tol="1e-6 (score against finite differences), 1e-9 (s.e.)")
def test_multinomial_score_and_standard_errors_by_the_closed_forms(sim):
    """The multinomial logit climbs with its analytic score, (d_j - p_j) x for each outcome but the base: it equals the
    log likelihood's finite-difference gradient, and the standard errors equal those of the closed-form information
    matrix, sum of (diag(p) - p p') kron x x' over the rows (classic), and of the sandwich with the scores (white)."""
    from pymetrix.estimation.limited import build
    from pymetrix.estimation.numdiff import jacobian

    f = sim.frame.reset_index(drop=True)
    y = f["choice"].to_numpy()
    X = np.column_stack([np.ones(len(f)), f["x1"], f["x2"]])
    model = build(Multinomial(base=1), y, X, ["const", "x1", "x2"])
    theta = np.random.default_rng(3).normal(scale=0.5, size=len(model.start))
    numeric = jacobian(lambda t: np.atleast_1d(model.loglike(t).sum()), theta)[0]
    assert model.score(theta).sum(axis=0) == pytest.approx(numeric, rel=1e-6, abs=1e-6)
    for cov in ("classic", "white"):
        fit = _fit(Equation("choice ~ x1 + x2", family=Multinomial(base=1)), sim, ML(cov=cov))
        b = fit.params.values
        P = model.response(b, {"X": X})[:, [0, 2]]  # the outcomes other than the base, in the parameters' order
        D = (y[:, None] == np.array([0.0, 2.0])[None, :]).astype(float)
        info = np.block([[(X * (P[:, a] * ((a == c) - P[:, c]))[:, None]).T @ X for c in range(2)] for a in range(2)])
        bread = np.linalg.inv(info)
        S = ((D - P)[:, :, None] * X[:, None, :]).reshape(len(y), -1)
        V = bread if cov == "classic" else bread @ (S.T @ S) @ bread
        assert fit.params.se == pytest.approx(np.sqrt(np.diag(V)), rel=1e-9)
        assert np.abs(S.sum(axis=0)).max() < 1e-6  # the score is zero at the estimates


@pytest.mark.reference("ZeroInflatedPoisson", ref="hand formula", what="score and standard errors",
                       tol="1e-6 (score against finite differences), 1e-9 (s.e.)")
def test_zero_inflated_poisson_score_and_standard_errors_by_the_closed_forms(sim):
    """The zero-inflated Poisson climbs with its analytic score: with pi the inflation probability, mu the Poisson
    mean and w0 = (1 - pi) exp(-mu) / P(y = 0), (y - mu) x and -pi z where y > 0, -mu w0 x and (1 - pi - w0) z where
    y = 0. It equals the log likelihood's finite-difference gradient, and the standard errors equal those of the
    closed-form Hessian (classic) and of the sandwich with the scores (white)."""
    from scipy.special import expit

    from pymetrix.estimation.limited import build
    from pymetrix.estimation.numdiff import jacobian

    f = sim.frame.reset_index(drop=True)
    y = f["zip"].to_numpy()
    X = np.column_stack([np.ones(len(f)), f["x1"], f["x2"]])
    Z = np.column_stack([np.ones(len(f)), f["x2"]])
    model = build(ZeroInflatedPoisson(inflate="x2"), y, X, ["const", "x1", "x2"], Z, ["const", "x2"])
    theta = np.random.default_rng(3).normal(scale=0.3, size=len(model.start))
    numeric = jacobian(lambda t: np.atleast_1d(model.loglike(t).sum()), theta)[0]
    assert model.score(theta).sum(axis=0) == pytest.approx(numeric, rel=1e-6, abs=1e-6)
    zero = y == 0
    for cov in ("classic", "white"):
        fit = _fit(Equation("zip ~ x1 + x2", family=ZeroInflatedPoisson(inflate="x2")), sim, ML(cov=cov))
        b = fit.params.values
        mu, pi = np.exp(X @ b[:3]), expit(Z @ b[3:])
        w0 = (1 - pi) * np.exp(-mu) / (pi + (1 - pi) * np.exp(-mu))
        hee = np.where(zero, -mu * w0 + mu**2 * w0 * (1 - w0), -mu)
        heg = np.where(zero, mu * w0 * (1 - w0), 0.0)
        hgg = np.where(zero, w0 * (1 - w0), 0.0) - pi * (1 - pi)
        H = np.block([[(X * hee[:, None]).T @ X, (X * heg[:, None]).T @ Z], [(Z * heg[:, None]).T @ X, (Z * hgg[:, None]).T @ Z]])
        S = np.column_stack([np.where(zero, -mu * w0, y - mu)[:, None] * X, np.where(zero, 1 - pi - w0, -pi)[:, None] * Z])
        bread = np.linalg.inv(-H)
        V = bread if cov == "classic" else bread @ (S.T @ S) @ bread
        assert fit.params.se == pytest.approx(np.sqrt(np.diag(V)), rel=1e-9)
        assert np.abs(S.sum(axis=0)).max() < 1e-6  # the score is zero at the estimates


def _tobit_closed_forms(y, X, b, log_s, left, right):
    """Tobit's scores and Hessian in (beta, log sigma), by hand: for a censored row with log likelihood log Phi(c),
    the score is lambda dc and the Hessian lambda' dc dc' + lambda d2c, lambda = phi(c) / Phi(c), lambda' = -lambda
    (c + lambda); for an observed row, z = (y - x'b) / sigma, the score (z x / sigma, z^2 - 1) and the Hessian
    [[-x x' / sigma^2, -2 z x / sigma], [., -2 z^2]]."""
    from scipy.stats import norm

    s, xb = np.exp(log_s), X @ b
    n, k = X.shape
    S, H = np.zeros((n, k + 1)), np.zeros((k + 1, k + 1))
    for i in range(n):
        x = X[i]
        if y[i] <= left or y[i] >= right:
            sign = -1.0 if y[i] <= left else 1.0
            c = sign * (xb[i] - (left if sign < 0 else right)) / s
            lam = norm.pdf(c) / norm.cdf(c)
            dc = np.r_[sign * x / s, -c]
            d2c = np.zeros((k + 1, k + 1))
            d2c[:k, k] = d2c[k, :k] = -sign * x / s
            d2c[k, k] = c
            S[i] = lam * dc
            H += -lam * (c + lam) * np.outer(dc, dc) + lam * d2c
        else:
            z = (y[i] - xb[i]) / s
            S[i] = np.r_[z * x / s, z * z - 1]
            block = np.zeros((k + 1, k + 1))
            block[:k, :k] = -np.outer(x, x) / s**2
            block[:k, k] = block[k, :k] = -2 * z * x / s
            block[k, k] = -2 * z * z
            H += block
    return S, H


@pytest.mark.reference("Tobit", ref="hand formula", what="score and standard errors (left, right and two-sided censoring)",
                       tol="1e-6 (score against finite differences), 1e-8 (s.e.)")
@pytest.mark.parametrize("left, right", [(0.0, None), (None, 1.5), (-1.0, 1.0)])
def test_tobit_score_and_standard_errors_by_the_closed_forms(left, right):
    """Tobit climbs with its analytic score: it equals the log likelihood's finite-difference gradient, also far in
    a censored tail, and the standard errors (classic, white, opg) equal those of the closed-form Hessian and scores."""
    from pymetrix.estimation.limited import build
    from pymetrix.estimation.numdiff import jacobian

    rng = np.random.default_rng(5)
    n = 800
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    star = 0.2 + 0.9 * x1 - 0.6 * x2 + rng.normal(size=n)
    lo, hi = (-np.inf if left is None else left), (np.inf if right is None else right)
    y = np.clip(star, lo, hi)
    X = np.column_stack([np.ones(n), x1, x2])
    model = build(Tobit(left=left, right=right), y, X, ["const", "x1", "x2"])
    for theta in (np.r_[0.1, 0.8, -0.5, 0.05], np.r_[3.0, 4.0, -4.0, np.log(0.2)]):  # the second: censored rows deep in a tail
        numeric = jacobian(lambda t: np.atleast_1d(model.loglike(t).sum()), theta)[0]
        assert model.score(theta).sum(axis=0) == pytest.approx(numeric, rel=1e-6, abs=1e-6)
        assert np.all(np.isfinite(model.score(theta)))
    data = Dataset.from_frame(pd.DataFrame({"obs": range(n), "y": y, "x1": x1, "x2": x2}), entity="obs")
    for cov in ("classic", "white", "opg"):
        fit = _fit(Equation("y ~ x1 + x2", family=Tobit(left=left, right=right)), data, ML(cov=cov))
        b, s = fit.params.values[:3], fit.params.values[3]
        S, H = _tobit_closed_forms(y, X, b, np.log(s), lo, hi)
        assert np.abs(S.sum(axis=0)).max() < 1e-6  # the score is zero at the estimates
        bread = np.linalg.inv(-H)
        V = {"classic": bread, "white": bread @ (S.T @ S) @ bread, "opg": np.linalg.inv(S.T @ S)}[cov]
        J = np.diag(np.r_[np.ones(3), s])  # sigma's standard error from log sigma's, by the delta method
        assert fit.params.se == pytest.approx(np.sqrt(np.diag(J @ V @ J)), rel=1e-8)


@pytest.mark.reference("NegativeBinomial", ref="hand formula", what="score and standard errors",
                       tol="1e-6 (score against finite differences), 1e-8 (s.e.)")
def test_negative_binomial_score_and_standard_errors_by_the_closed_forms(sim):
    """The negative binomial climbs with its analytic score in all three forms: it equals the log likelihood's
    finite-difference gradient, NB2's in the P = 2 corner of NBP's; and NB2's standard errors equal those of the
    closed-form observed information, with eta = x'b, r = 1/alpha, m = exp(eta): d2l/deta2 = -r m (r + y) / (r + m)^2,
    d2l/deta dlog(alpha) = -r m (y - m) / (r + m)^2, d2l/dlog(alpha)2 = r D + r^2 D' with D = dl/dr (classic), and of
    the sandwich with the scores (white)."""
    from scipy.special import digamma, polygamma

    from pymetrix.estimation.limited import build
    from pymetrix.estimation.numdiff import jacobian

    f = sim.frame.reset_index(drop=True)
    y = f["nb"].to_numpy(float)
    X = np.column_stack([np.ones(len(f)), f["x1"], f["x2"]])
    rng = np.random.default_rng(5)
    for form in ("nb2", "nb1", "nbp"):
        model = build(NegativeBinomial(form=form), y, X, ["const", "x1", "x2"])
        theta = model.start + rng.normal(scale=0.1, size=len(model.start))
        numeric = jacobian(lambda t: np.atleast_1d(model.loglike(t).sum()), theta)[0]
        assert model.score(theta).sum(axis=0) == pytest.approx(numeric, rel=1e-6, abs=1e-6)
    nb2, nbp = (build(NegativeBinomial(form=f), y, X, ["const", "x1", "x2"]) for f in ("nb2", "nbp"))
    assert np.array_equal(nbp.score(np.r_[theta[:4], 2.0])[:, :4], nb2.score(theta[:4]))
    for cov in ("classic", "white"):
        fit = _fit(Equation("nb ~ x1 + x2", family=NegativeBinomial()), sim, ML(cov=cov))
        b, alpha = fit.params.values[:3], fit.params.values[3]
        m, r = np.exp(X @ b), 1 / alpha
        D = digamma(y + r) - digamma(r) + np.log(r / (r + m)) + (m - y) / (r + m)
        dD = polygamma(1, y + r) - polygamma(1, r) + 1 / r - 1 / (r + m) - (m - y) / (r + m) ** 2
        H = np.block([[(X * (-r * m * (r + y) / (r + m) ** 2)[:, None]).T @ X, (X.T @ (-r * m * (y - m) / (r + m) ** 2))[:, None]],
                      [(X.T @ (-r * m * (y - m) / (r + m) ** 2))[None, :], np.array([[np.sum(r * D + r**2 * dD)]])]])
        bread = np.linalg.inv(-H)
        S = np.column_stack([(r * (y - m) / (r + m))[:, None] * X, -r * D])
        V = bread if cov == "classic" else bread @ (S.T @ S) @ bread
        J = np.diag([1.0, 1.0, 1.0, alpha])  # log(alpha) to alpha
        assert fit.params.se == pytest.approx(np.sqrt(np.diag(J @ V @ J)), rel=1e-8)
        assert np.abs(S.sum(axis=0)).max() < 1e-6  # the score is zero at the estimates


def test_marginal_effects_by_hand_and_the_probit_formula(sim, mroz):
    probit = _fit(Equation("inlf ~ nwifeinc + educ + kidslt6", family=Probit()), mroz)
    me = probit.marginal_effects()
    from scipy.stats import norm

    X = probit.design.to_numpy(float)
    b = probit.params.values
    ame_educ = np.mean(norm.pdf(X @ b) * b[2])  # dP/dx = phi(x b) b: the textbook formula
    rows = dict(zip(me.index, (r[0] for r in me.rows)))
    assert rows["educ"] == pytest.approx(ame_educ, rel=1e-6)
    assert rows["kidslt6"] == pytest.approx(ame := np.mean(norm.pdf(X @ b) * b[3]), rel=1e-5) and ame < 0
    at_mean = probit.marginal_effects(at="mean")
    xbar = X.mean(axis=0)
    assert dict(zip(at_mean.index, (r[0] for r in at_mean.rows)))["educ"] == pytest.approx(norm.pdf(xbar @ b) * b[2], rel=1e-6)
    nb = _fit(Equation("nb ~ x1 + d", family=NegativeBinomial()), sim)
    effects = dict(zip(nb.marginal_effects().index, (r[0] for r in nb.marginal_effects().rows)))
    mu = np.exp(nb.design.to_numpy(float) @ nb.params.values[:3])
    assert effects["x1"] == pytest.approx(np.mean(mu) * nb.params["x1"], rel=1e-5)  # dE[y]/dx = mu b
    X1, X0 = nb.design.to_numpy(float).copy(), nb.design.to_numpy(float).copy()
    X1[:, 2], X0[:, 2] = 1.0, 0.0
    b_nb = nb.params.values[:3]
    assert effects["d"] == pytest.approx(np.mean(np.exp(X1 @ b_nb) - np.exp(X0 @ b_nb)), rel=1e-8)  # a 0/1 regressor: 0 to 1
    ordered = _fit(Equation("ord ~ x1 + x2", family=OrderedLogit()), sim)
    me_o = ordered.marginal_effects()
    by = dict(zip(me_o.index, (r[0] for r in me_o.rows)))
    assert sum(by[f"x1: P({j})"] for j in range(4)) == pytest.approx(0.0, abs=1e-8)  # probabilities still add to one
    linear = Equation("nb ~ x1").fit(sim)  # a linear equation's margins (estimation.margins): its coefficients
    assert linear.marginal_effects().rows[0][0] == pytest.approx(linear.params["x1"], rel=1e-8)


def test_refusals_and_prediction(sim, mroz):
    with pytest.raises(SpecificationError, match="non-negative count"):
        _fit(Equation("x1 ~ x2", family=NegativeBinomial()), sim)
    with pytest.raises(SpecificationError, match="outside the limits"):
        _fit(Equation("x1 ~ x2", family=Tobit(left=0)), sim)
    with pytest.raises(SpecificationError, match="selection equation"):
        _fit(Equation("lwage ~ educ"), mroz, Heckman())
    tobit = _fit(Equation("hours ~ educ + kidslt6", family=Tobit(left=0)), mroz)
    assert tobit.predict(mroz).to_numpy() == pytest.approx(tobit.fitted.to_numpy(), rel=1e-10)
    assert (tobit.predict(mroz, kind="index") < 0).any()  # the latent index goes below the limit
    zipfit = _fit(Equation("zip ~ x1", family=ZeroInflatedPoisson()), sim)
    assert zipfit.params.names[-1] == "inflate: const"


def test_the_dialog(mroz):
    from pymetrix.commands import FitEquation, Session

    s = Session()
    s.objects["mroz"] = mroz
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s.run(FitEquation("hours ~ educ + kidslt6", data="mroz", method="ML", family="tobit", censor_left="0", name="tob"))
        s.run(FitEquation("lwage ~ educ + exper", data="mroz", method="Heckman", method_settings="selection='inlf ~ educ + kidslt6'",
                          name="heck"))
    assert "family=Tobit()" in s.history[0].code  # censored at zero, the default
    assert "Heckman(selection='inlf ~ educ + kidslt6')" in s.history[1].code
    assert s.objects["heck"].stats["nobs_selected"] == 428


def test_the_window_shows_marginal_effects_and_a_fit_saves(mroz, tmp_path):
    from pymetrix import load_result, save_result
    from pymetrix.views import sections

    tobit = _fit(Equation("hours ~ educ + kidslt6", family=Tobit(left=0)), mroz)
    titles = [title for title, _ in sections(tobit)]
    assert "Marginal effects" in titles and "Summary" in titles
    back = load_result(save_result(tobit, tmp_path / "tobit"))  # a saved result keeps its views
    saved = back.to_frame("Marginal effects")
    assert saved["effect"].to_numpy() == pytest.approx(tobit.marginal_effects().to_frame()["effect"].to_numpy(), rel=1e-10)


@pytest.mark.reference("OrderedProbit", ref="hand formula", what="score; standard errors against a five-point Hessian of it",
                       tol="1e-6 (score against finite differences), 1e-8 (s.e.)")
@pytest.mark.parametrize("link", ["probit", "logit", "cloglog"])
def test_ordered_score_and_standard_errors(link):
    """The ordered models climb with their analytic score: d log P / d beta = (f(c_(y-1) - xb) - f(c_y - xb)) x / P, and
    through each cut point c_j = theta_k + exp(theta_(k+1)) + ... + exp(theta_(k+j)) for the cut parameters. It equals
    the log likelihood's finite-difference gradient, and the classic standard errors equal those of a five-point
    (fourth-order) derivative of the score at the estimates."""
    from pymetrix.estimation import OrderedCLogLog
    from pymetrix.estimation.limited import build, covariance, maximise
    from pymetrix.estimation.numdiff import jacobian

    family = {"probit": OrderedProbit(), "logit": OrderedLogit(), "cloglog": OrderedCLogLog()}[link]
    rng = np.random.default_rng(11)
    n = 2000
    X = np.column_stack([np.ones(n), rng.normal(size=(n, 2))])
    y = np.digitize(0.8 * X[:, 1] - 0.5 * X[:, 2] + rng.logistic(size=n), [-1.0, 0.0, 1.2]).astype(float)
    model = build(family, y, X, ["const", "a", "b"])
    theta = model.start + rng.normal(scale=0.3, size=len(model.start))
    numeric = jacobian(lambda t: np.atleast_1d(model.loglike(t).sum()), theta)[0]
    assert model.score(theta).sum(axis=0) == pytest.approx(numeric, rel=1e-6, abs=1e-6)
    w = np.ones(n)
    est, _, _ = maximise(model.loglike, model.start, w, 100, 1e-10, model.score)
    assert np.abs(model.score(est).sum(axis=0)).max() < 1e-6  # the score is zero at the estimates

    def gradient(t):
        return model.score(t).sum(axis=0)

    H = np.empty((len(est), len(est)))
    for i in range(len(est)):
        e = np.zeros(len(est))
        e[i] = 5e-4 * max(abs(est[i]), 0.1)
        H[:, i] = (-gradient(est + 2 * e) + 8 * gradient(est + e) - 8 * gradient(est - e) + gradient(est - 2 * e)) / (12 * e[i])
    want = np.sqrt(np.diag(np.linalg.inv(-(H + H.T) / 2)))
    got = np.sqrt(np.diag(covariance("classic", model.loglike, est, w, [], score=model.score)))
    assert got == pytest.approx(want, rel=1e-8)
