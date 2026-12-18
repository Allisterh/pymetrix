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
