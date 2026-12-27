"""The omitted-variables test (EViews' ``testadd``): are regressors left out of an equation jointly significant?

    from pymetrix import Dataset, Equation, omitted_variables

    mroz = Dataset.example("mroz")
    omitted_variables(Equation("lwage ~ educ + exper"), mroz, "expersq, kidslt6")

The equation is fitted as given (``span``, ``where``, ``weights``, ``method``) and again with the added regressors on
exactly the same observations; a row the added regressors are missing on is an error, not a smaller sample. Three
forms of the test that the added coefficients are all zero:

- Wald: the added coefficients' Wald statistic from the augmented fit, with its covariance (robust, HAC or clustered
  if the method uses one), chi-squared with q degrees of freedom; the F form (Wald / q, on q and the augmented fit's
  residual degrees of freedom) is the headline, as EViews reports it;
- LR: twice the difference in log likelihood, chi-squared(q) (fits with a likelihood);
- LM: n R-squared of the restricted residuals regressed on all the augmented regressors, chi-squared(q) (unweighted
  least squares; it is the score test with conventional errors).

With conventional standard errors and least squares, the F form is the F test comparing the two sums of squared
residuals. ``C()`` terms may be added (each dummy is a coefficient); ``fe()`` terms may not.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from .._api import api
from .._lazy import stats as sps
from ..errors import SpecificationError
from .base import TestResult
from .._maturity import maturity

__all__ = ["omitted_variables"]

_FLAG = "omitted_variables_sample"


def _terms(add: str | Sequence[str]) -> list[str]:
    from .equation_tests import _split_top_level

    parts = _split_top_level(add) if isinstance(add, str) else [str(a).strip() for a in add]
    parts = [p for p in parts if p]
    if not parts:
        raise SpecificationError("give the regressors to add, e.g. \"x2, x3[-1]\"")
    return parts


@maturity("beta")
@api("pymetrix:omitted_variables")
def omitted_variables(eq: Any, data: Any, add: str | Sequence[str], method: Any = None, span: Any = None,
                      where: str | None = None, weights: str | None = None) -> TestResult:
    """Test that the regressors ``add`` (expressions, comma-separated or a list) are jointly zero when added to the
    linear-form equation ``eq``: Wald F (the headline), Wald chi-squared, likelihood-ratio and LM forms (see the module
    docstring). ``method`` is the equation's estimation method (OLS when None); both fits use it."""
    if eq.form != "linear" or eq.is_identity:
        raise SpecificationError("the omitted-variables test is for linear-form estimated equations: for an explicit-form "
                                 "equation, fit both and use compare(..., test='lr')")
    if any(t.startswith("fe(") for t in (s.replace(" ", "") for s in _terms(add))):
        raise SpecificationError("fixed effects cannot be added by the omitted-variables test: fit both equations and compare")
    terms = _terms(add)
    restricted = eq.fit(data, method=method, span=span, where=where, weights=weights)
    augmented_eq = replace(eq, text=f"{eq.text} + {' + '.join(terms)}")
    if _FLAG in data.variables:
        raise SpecificationError(f"the data have a series named {_FLAG}, which the test uses itself; rename it")
    used = data.frame.index.isin(restricted.resid.index)
    flagged = data.with_series(**{_FLAG: pd.Series(used.astype(float), index=data.frame.index)})
    augmented = augmented_eq.fit(flagged, method=restricted.method, where=f"{_FLAG} == 1", weights=weights)
    n, n_aug = len(restricted.resid), len(augmented.resid)
    if n_aug != n:
        raise SpecificationError(f"the added regressors are missing on {n - n_aug} of the equation's {n} observations; "
                                 "the test needs them on all of them (shorten the sample)")
    old = set(restricted.params.names)
    new = [i for i, name in enumerate(augmented.params.names) if name not in old]
    q = len(new)
    if not q:
        raise SpecificationError(f"{', '.join(terms)} add no coefficient: the equation has them already")
    b = np.asarray(augmented.params.values, float)[new]
    V = np.asarray(augmented.params.cov, float)[np.ix_(new, new)]
    wald = float(b @ np.linalg.solve(V, b))
    df = augmented.stats.get("df_resid")
    details: dict[str, Any] = {"Wald (chi-squared)": wald, "Wald p-value": float(sps.chi2.sf(wald, q))}
    if "loglike" in restricted.stats and "loglike" in augmented.stats:
        lr = 2 * (float(augmented.stats["loglike"]) - float(restricted.stats["loglike"]))
        details |= {"LR": lr, "LR p-value": float(sps.chi2.sf(lr, q))}
    lm = _lm(restricted, augmented, weights)
    if lm is not None:
        details |= {"LM (n R-squared)": lm, "LM p-value": float(sps.chi2.sf(lm, q))}
    details |= {"observations": n, "added": ", ".join(augmented.params.names[i] for i in new)}
    null = f"the coefficients of {', '.join(terms)} are zero in {eq.text}"
    if df:
        F = wald / q
        return TestResult("Omitted variables", null, F, (q, int(df)), float(sps.f.sf(F, q, df)), "F", details=details)
    return TestResult("Omitted variables", null, wald, q, details.pop("Wald p-value"), "chi2",
                      details={k: v for k, v in details.items() if k != "Wald (chi-squared)"})


def _lm(restricted: Any, augmented: Any, weights: str | None) -> float | None:
    """n R-squared of the restricted residuals on the augmented regressors (unweighted least squares only)."""
    from ..estimation import OLS

    if weights or not isinstance(restricted.method, OLS) or augmented.design is None:
        return None
    u = restricted.resid.to_numpy(float)
    X = augmented.design.to_numpy(float)
    e = u - X @ np.linalg.lstsq(X, u, rcond=None)[0]
    return float(len(u) * (1 - (e @ e) / (u @ u)))
