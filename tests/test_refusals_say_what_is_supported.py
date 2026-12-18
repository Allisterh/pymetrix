"""Refusals that once said a feature was "planned for build stage n" now say what is supported (0.1.0a30)."""

from __future__ import annotations

import pytest

from pymetrix import VAR, Equation, SpecificationError
from pymetrix.estimation import ML


class _OwnFamily:
    """A family object ML does not know."""


class _OwnScheme:
    """An identification object a VAR does not know."""


class _OwnMethod:
    """An estimator object a VAR does not know."""


def test_ml_names_the_families_it_takes(ts):
    eq = Equation("y ~ x + z", family=_OwnFamily())
    with pytest.raises(SpecificationError, match="Logit, Probit") as err:
        eq.fit(ts, method=ML())
    assert "planned" not in str(err.value)


def test_var_names_the_methods_it_takes(ts):
    with pytest.raises(SpecificationError, match=r"OLS\(\), Bayes") as err:
        VAR(["y", "x"], lags=1).fit(ts, method=_OwnMethod())
    assert "planned" not in str(err.value)


def test_panel_var_says_it_is_estimated_by_gmm(panel):
    with pytest.raises(SpecificationError, match="GMM only"):
        VAR(["y", "x"], lags=1, by="country").fit(panel, method=_OwnMethod())


def test_var_names_the_identifications_it_takes(ts):
    fit = VAR(["y", "x"], lags=1).fit(ts)
    with pytest.raises(SpecificationError, match="Cholesky, LongRun") as err:
        fit.identify(_OwnScheme())
    assert "planned" not in str(err.value)


# Limits once refused with NotImplementedError or RuntimeError, which read as a crash: now SpecificationError,
# saying what is taken.

def _weighted(ts):
    return ts.with_series(wt="1 + 0*x")


def test_weights_with_arma_errors(ts):
    from pymetrix.estimation import ARMA

    with pytest.raises(SpecificationError, match="without weights"):
        Equation("y ~ x", errors=ARMA(1, 0)).fit(_weighted(ts), weights="wt")


def test_weights_with_fixed_effects(panel):
    with pytest.raises(SpecificationError, match="weights with fe"):
        Equation("y ~ x + fe(country)").fit(panel.with_series(wt="1 + 0*x"), weights="wt")


def test_fixed_effects_in_ml_and_limited_models(panel):
    from pymetrix.estimation.families import Logit, OrderedLogit

    data = panel.with_series(d="iif(y > 0, 1, 0)")
    with pytest.raises(SpecificationError, match="incidental-parameters"):
        Equation("d ~ x + fe(country)", family=Logit()).fit(data, method=ML())
    with pytest.raises(SpecificationError, match="incidental-parameters"):
        Equation("d ~ x + fe(country)", family=OrderedLogit()).fit(data, method=ML())


def test_two_way_clusters_in_ml_and_limited_models(panel):
    from pymetrix.estimation import Cluster
    from pymetrix.estimation.families import Logit, OrderedLogit

    data = panel.with_series(d="iif(y > 0, 1, 0)")
    for family in (Logit(), OrderedLogit()):
        with pytest.raises(SpecificationError, match="one dimension"):
            Equation("d ~ x", family=family).fit(data, method=ML(cov=Cluster("country", "region")))


def test_gmm_with_fixed_effects(panel):
    from pymetrix.estimation import GMM

    with pytest.raises(SpecificationError, match="no fe"):
        Equation("y ~ x + fe(country)").fit(panel, method=GMM(instruments=["x", "w"]))


def test_a_diagnostic_test_of_a_weighted_fit(ts):
    fit = Equation("y ~ x + z").fit(_weighted(ts), weights="wt")
    with pytest.raises(SpecificationError, match="unweighted fits only"):
        fit.test("white")

