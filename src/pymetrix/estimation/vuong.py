"""Vuong's (1989) test for choosing between two models fitted by maximum likelihood that need not nest.

    fit1 = Equation("visits ~ age + income", family=NegativeBinomial()).fit(data, method=ML())
    fit2 = Equation("visits ~ age + income", family=NegativeBinomial(form="nb1")).fit(data, method=ML())
    vuong(fit1, fit2)   # large positive values favour fit1, large negative fit2
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.special import gammaln

from pymetrix._lazy import stats as sps

from .._api import api
from .._maturity import maturity
from ..errors import SpecificationError


def observation_loglike(fit: Any) -> pd.Series:
    """Each observation's contribution to the log likelihood of a fit by ``ML()`` of a Poisson, logit, probit,
    complementary log-log or limited dependent variable family, on the rows it was estimated on."""
    from . import limited
    from .families import CLogLog, Logit, Poisson, Probit

    family = getattr(getattr(fit, "equation", None), "family", None)
    extra = getattr(fit, "extra", None) or {}
    if getattr(fit, "weights", None) is not None:
        raise SpecificationError("the Vuong test compares unweighted fits: each observation's log likelihood counts once")
    if "limited" in extra and "groups" in extra["limited"]:
        raise SpecificationError("the Vuong test needs independent observations: a panel Poisson's are not (an entity's "
                                 "counts share its effect)")
    if "limited" in extra:
        model, theta, _ = limited._rebuild(fit)
        return pd.Series(model.loglike(theta), index=fit.resid.index, name="loglike")
    if isinstance(family, (Poisson, Logit, Probit, CLogLog)) and getattr(fit.method, "kind", "") == "ml":
        mu = fit.fitted.to_numpy(float)
        y = mu + fit.resid.to_numpy(float)
        if isinstance(family, Poisson):
            ll = y * np.log(np.maximum(mu, 1e-300)) - mu - gammaln(y + 1)
        else:
            p = np.clip(mu, 1e-300, 1 - 1e-16)
            ll = y * np.log(p) + (1 - y) * np.log1p(-p)
        return pd.Series(ll, index=fit.resid.index, name="loglike")
    raise SpecificationError("the Vuong test needs each observation's log likelihood: it takes fits by ML() of the "
                             "Poisson, logit, probit, complementary log-log, negative binomial, zero-inflated Poisson, "
                             "ordered, multinomial and Tobit families")


@maturity("beta")
@api("pymetrix:vuong")
def vuong(fit1: Any, fit2: Any, correction: Literal["none", "aic", "bic"] = "none") -> Any:
    """Vuong's (1989) test of two non-nested models of the same dependent variable fitted by ``ML()``: with m_i the
    first fit's log likelihood for observation i less the second's, V = sqrt(n) mean(m) / sd(m), standard normal when
    the two are equally close to the truth. Large positive values favour the first model, large negative the second;
    between -1.96 and 1.96 the test cannot choose at 5 per cent. ``correction`` takes from the sum of m the difference
    of the numbers of parameters ("aic") or half of it times log n ("bic"), as Vuong suggests, so that the larger
    model is not favoured for its size. The models need not be nested, but if they are, V is not normal: use a
    likelihood ratio test. Both fits must use the same observations."""
    from ..stats.base import TestResult

    if correction not in ("none", "aic", "bic"):
        raise SpecificationError(f"correction is 'none', 'aic' or 'bic', not {correction!r}")
    l1, l2 = observation_loglike(fit1), observation_loglike(fit2)
    if not l1.index.equals(l2.index):
        raise SpecificationError(f"the two fits must use the same observations (they have {len(l1)} and {len(l2)}, "
                                 "not all the same): fit both on the same rows")
    y1, y2 = fit1.fitted + fit1.resid, fit2.fitted + fit2.resid
    if fit1.fitted.ndim == 1 and fit2.fitted.ndim == 1 and not np.allclose(y1.to_numpy(float), y2.to_numpy(float)):
        raise SpecificationError("the two fits must model the same dependent variable")
    m = (l1 - l2).to_numpy(float)
    n = len(m)
    p1, p2 = len(fit1.params.values), len(fit2.params.values)
    penalty = {"none": 0.0, "aic": float(p1 - p2), "bic": (p1 - p2) / 2 * np.log(n)}[correction]
    sd = float(np.sqrt(np.mean(m**2) - np.mean(m) ** 2))  # Vuong's omega: the variance with n, not n - 1
    if sd == 0:
        raise SpecificationError("the two fits give every observation the same log likelihood: they are the same model")
    v = (m.sum() - penalty) / (np.sqrt(n) * sd)
    first, second = fit1.equation.text, fit2.equation.text
    return TestResult("Vuong test", "the two models are equally close to the truth", float(v), None,
                      float(2 * sps.norm.sf(abs(v))), "normal",
                      details={"observations": n, "mean difference": float(np.mean(m)), "sd of differences": sd,
                               "correction": correction, "favours": "the first" if v > 0 else "the second",
                               "first": _describe(fit1, first == second), "second": _describe(fit2, first == second)})


def _describe(fit: Any, same_formula: bool) -> str:
    """The family, and the formula too where the two differ: the table says which fit is which."""
    family = repr(fit.equation.family)
    return family if same_formula else f"{family}: {fit.equation.text}"
