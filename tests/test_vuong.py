"""Vuong's (1989) test of non-nested models fitted by ML() (pymetrix.vuong), against statsmodels' log likelihoods
per observation; Greene's (2008) published statistic is in tests/test_replication_greene_count.py."""

import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")

from pymetrix import ML, Dataset, Equation, Logit, OLS, Poisson, Probit, vuong  # noqa: E402
from pymetrix.errors import SpecificationError  # noqa: E402
from pymetrix.estimation import NegativeBinomial, OrderedProbit  # noqa: E402


@pytest.fixture(scope="module")
def sim():
    rng = np.random.default_rng(5)
    n = 2000
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    mu = np.exp(0.3 + 0.4 * x1 - 0.2 * x2)
    y = rng.negative_binomial(1 / 0.8, 1 / (1 + 0.8 * mu)).astype(float)  # NB2, alpha 0.8
    d = (0.2 + 0.7 * x1 + rng.logistic(size=n) > 0).astype(float)
    frame = pd.DataFrame({"obs": range(n), "x1": x1, "x2": x2, "y": y, "d": d, "w": rng.uniform(0.5, 2, n),
                          "rank": np.digitize(x1 + rng.normal(size=n), [-1, 0, 1]).astype(float)})
    return Dataset.from_frame(frame, entity="obs")


def _fit(formula, family, data, **kw):
    return Equation(formula, family=family).fit(data, method=ML(), **kw)


def _by_hand(l1, l2, penalty=0.0):
    m = np.asarray(l1, float) - np.asarray(l2, float)
    return (m.sum() - penalty) / (np.sqrt(len(m)) * m.std())  # numpy's std divides by n, as Vuong's omega


@pytest.mark.reference("vuong", ref="statsmodels NegativeBinomial and Poisson loglikeobs",
                       what="Vuong's statistic, NB2 against Poisson, with and without Vuong's corrections",
                       tol="1e-9 relative at pymetrix's estimates")
def test_negative_binomial_against_poisson_matches_statsmodels(sim):
    import statsmodels.api as sm

    nb, po = _fit("y ~ x1 + x2", NegativeBinomial(), sim), _fit("y ~ x1 + x2", Poisson(), sim)
    f = sim.frame.reset_index(drop=True)
    X = sm.add_constant(f[["x1", "x2"]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        snb = sm.NegativeBinomial(f["y"], X, loglike_method="nb2").fit(disp=False, maxiter=500)
        spo = sm.Poisson(f["y"], X).fit(disp=False)
    # statsmodels' log likelihoods at pymetrix's estimates (its parameters in the same order, alpha last), so that
    # the statistic is checked apart from where each optimiser stops; and at its own estimates, more loosely
    l1, l2 = snb.model.loglikeobs(np.asarray(nb.params.values)), spo.model.loglikeobs(np.asarray(po.params.values))
    n = len(f)
    result = vuong(nb, po)
    assert result.statistic == pytest.approx(_by_hand(l1, l2), rel=1e-9)
    own = _by_hand(snb.model.loglikeobs(np.asarray(snb.params)), spo.model.loglikeobs(np.asarray(spo.params)))
    assert result.statistic == pytest.approx(own, rel=1e-5)
    assert result.statistic > 3 and result.details["favours"] == "the first"  # the data are NB2
    assert result.p_value == pytest.approx(2 * (1 - __import__("scipy").stats.norm.cdf(abs(result.statistic))))
    assert vuong(nb, po, correction="aic").statistic == pytest.approx(_by_hand(l1, l2, 1.0), rel=1e-9)
    assert vuong(nb, po, correction="bic").statistic == pytest.approx(_by_hand(l1, l2, 0.5 * np.log(n)), rel=1e-9)
    assert vuong(po, nb).statistic == pytest.approx(-result.statistic)


@pytest.mark.reference("vuong", ref="statsmodels Logit and Probit loglikeobs",
                       what="Vuong's statistic, logit against probit", tol="1e-9 relative at pymetrix's estimates")
def test_logit_against_probit_matches_statsmodels(sim):
    import statsmodels.api as sm

    lo, pr = _fit("d ~ x1", Logit(), sim), _fit("d ~ x1", Probit(), sim)
    f = sim.frame.reset_index(drop=True)
    X = sm.add_constant(f[["x1"]])
    slo, spr = sm.Logit(f["d"], X).fit(disp=False), sm.Probit(f["d"], X).fit(disp=False)
    expected = _by_hand(slo.model.loglikeobs(np.asarray(lo.params.values)), spr.model.loglikeobs(np.asarray(pr.params.values)))
    assert vuong(lo, pr).statistic == pytest.approx(expected, rel=1e-9)


def test_the_fits_must_share_observations_outcome_and_weights(sim):
    nb = _fit("y ~ x1 + x2", NegativeBinomial(), sim)
    with pytest.raises(SpecificationError, match="same observations"):
        vuong(nb, _fit("y ~ x1 + x2", Poisson(), sim, where="x1 > -2"))
    with pytest.raises(SpecificationError, match="same dependent variable"):
        vuong(_fit("d ~ x1", Poisson(), sim), _fit("y ~ x1", Poisson(), sim))
    with pytest.raises(SpecificationError, match="unweighted"):
        vuong(nb, _fit("y ~ x1 + x2", Poisson(), sim, weights="w"))
    with pytest.raises(SpecificationError, match="log likelihood"):
        vuong(nb, Equation("y ~ x1 + x2").fit(sim, method=OLS()))
    with pytest.raises(SpecificationError, match="correction"):
        vuong(nb, nb, correction="hq")
    with pytest.raises(SpecificationError, match="same model"):
        vuong(nb, nb)


def test_limited_families_other_than_counts(sim):
    a = _fit("rank ~ x1", OrderedProbit(), sim)
    b = _fit("rank ~ x2", OrderedProbit(), sim)
    result = vuong(a, b)
    assert result.statistic > 3  # x1 drives the ranks
    assert result.details["first"] == "OrderedProbit(): rank ~ x1"  # the formulas differ, so the table gives them
