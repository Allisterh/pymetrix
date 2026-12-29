"""Murphy and Topel's (1985) standard errors for a model fitted with a regressor that another model estimated.

    kids = Equation("kids ~ wa + we + income", family=Poisson()).fit(data, method=ML())
    data = data.with_series(lam=kids.fitted)                        # the first model's prediction, a regressor
    lfp = Equation("lfp ~ wa + we + income + lam", family=Logit()).fit(data, method=ML())
    lfp = murphy_topel(kids, lfp, generated="lam")                  # the same estimates, corrected standard errors
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Literal

import numpy as np

from pymetrix._lazy import stats as sps

from .._api import api
from .._maturity import maturity
from ..errors import SpecificationError

_OF = ("mean", "index", "resid")


def _index_model(fit: Any, role: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A fit's regressors X, estimates, covariance, and for each observation the derivative of its log likelihood
    with respect to the index x'b and of its mean with respect to the index. Least squares counts as a normal
    likelihood with the fit's error variance, whose scores and covariance then agree."""
    from .families import CLogLog, Gaussian, Logit, Poisson, Probit

    family = getattr(getattr(fit, "equation", None), "family", None)
    method = getattr(fit, "method", None)
    kind = getattr(method, "kind", "")
    gaussian = isinstance(family, Gaussian) and kind == "ls"
    if not (gaussian or (isinstance(family, (Poisson, Logit, Probit, CLogLog)) and kind == "ml")):
        raise SpecificationError(f"the {role} fit must be least squares, or a fit by ML() of the Poisson, logit, probit "
                                 "or complementary log-log family")
    if getattr(fit, "weights", None) is not None:
        raise SpecificationError(f"the {role} fit is weighted: Murphy and Topel's correction is for unweighted fits")
    if getattr(fit.equation, "form", "linear") != "linear" or fit.design is None:
        raise SpecificationError(f"the {role} fit must have a linear index (a formula, not an explicit form)")
    cov = getattr(method, "cov", "classic")
    if not (isinstance(cov, str) and cov in ("classic", "opg")):
        raise SpecificationError(f"the {role} fit's standard errors must be classic or opg (both estimate the inverse "
                                 f"information, which the correction assumes), not {cov!r}")
    names = list(fit.params.names)
    if list(fit.design.columns) != names or fit.params.cov is None:
        raise SpecificationError(f"the {role} fit's coefficients do not match its regressors")
    X = fit.design.to_numpy(float)
    b = np.asarray(fit.params.values, float)
    eta = X @ b
    y = (fit.fitted + fit.resid).reindex(fit.design.index).to_numpy(float)
    if gaussian:
        s2 = float(fit.stats.get("se_regression", np.nan)) ** 2
        mean, dmean, dll = eta, np.ones_like(eta), (y - eta) / s2
    elif isinstance(family, Poisson):
        mean = np.exp(eta)
        dmean, dll = mean, y - mean
    else:
        if isinstance(family, Logit):
            mean = 1 / (1 + np.exp(-eta))
            dmean = mean * (1 - mean)
        elif isinstance(family, Probit):
            mean, dmean = sps.norm.cdf(eta), sps.norm.pdf(eta)
        else:
            mean = -np.expm1(-np.exp(eta))
            dmean = np.exp(eta - np.exp(eta))
        p = np.clip(mean, 1e-300, 1 - 1e-16)
        dll = dmean * (y - p) / (p * (1 - p))
    if not np.allclose(mean, fit.fitted.reindex(fit.design.index).to_numpy(float), rtol=1e-6, atol=1e-10):
        raise SpecificationError(f"the {role} fit's fitted values are not its family's mean of the index: "
                                 "Murphy and Topel's correction takes a fit with a standard link")
    return X, b, np.asarray(fit.params.cov, float), np.column_stack([mean, dmean, y]), dll


@maturity("beta")
@api("pymetrix:murphy_topel")
def murphy_topel(first: Any, second: Any, generated: str, of: Literal["mean", "index", "resid"] = "mean") -> Any:
    """The second fit with Murphy and Topel's (1985) standard errors: the second model has a regressor,
    ``generated``, that is the first fit's prediction, and its usual standard errors treat that regressor as known,
    so they are too small. ``of`` says which prediction: ``"mean"`` (the fitted values: a Poisson's expected count,
    a logit's probability), ``"index"`` (x'b) or ``"resid"`` (the residual, as a control function). The column is
    checked against it.

    With V1 and V2 the two fits' covariances times n, the corrected covariance is (V2 + V2 (C V1 C' - R V1 C'
    - C V1 R') V2) / n, where C averages the second model's scores times their derivative with respect to the first
    model's estimates, and R the second model's scores times the first's (Greene's form, with outer products of the
    scores). The estimates are the second fit's. Both fits must use the same observations, be unweighted and have
    classic or opg standard errors; each is least squares or a fit by ``ML()`` of the Poisson, logit, probit or
    complementary log-log family."""
    if of not in _OF:
        raise SpecificationError(f"of is 'mean', 'index' or 'resid', not {of!r}")
    names = list(second.params.names) if getattr(second, "params", None) is not None else []
    if generated not in names:
        raise SpecificationError(f"{generated!r} is not a regressor of the second fit (its regressors: {', '.join(names)})")
    X1, _, cov1, m1, d1 = _index_model(first, "first")
    Z2, b2, cov2, _, d2 = _index_model(second, "second")
    if not first.design.index.equals(second.design.index):
        raise SpecificationError(f"the two fits must use the same observations (they have {len(X1)} and {len(Z2)}, not all "
                                 "the same): fit both on the same rows")
    mean, dmean, y1 = m1.T
    prediction, slope = {"mean": (mean, dmean), "index": (X1 @ np.asarray(first.params.values, float), 1.0),
                         "resid": (y1 - mean, -dmean)}[of]
    column = Z2[:, names.index(generated)]
    if not np.allclose(column, prediction, rtol=1e-6, atol=1e-8 * (1 + np.max(np.abs(prediction)))):
        raise SpecificationError(f"{generated!r} is not the first fit's {'fitted values' if of == 'mean' else of}: "
                                 f"add it with data.with_series({generated}=first.{'fitted' if of == 'mean' else '...'})"
                                 " and refit the second model on that data")
    n = len(Z2)
    s2 = d2[:, None] * Z2                                       # the second model's scores
    g1 = d1[:, None] * X1                                       # the first's
    h = (d2 * b2[names.index(generated)] * slope)[:, None] * X1  # the second's log likelihood by the first's estimates
    C, R = s2.T @ h / n, s2.T @ g1 / n
    V1, V2 = n * cov1, n * cov2
    cov = (V2 + V2 @ (C @ V1 @ C.T - R @ V1 @ C.T - C @ V1 @ R.T) @ V2) / n
    cov = (cov + cov.T) / 2
    params = replace(second.params, cov=cov)
    df = getattr(second.params, "_df", None)
    if df:
        params.with_df(df)
    extra = {**dict(second.extra or {}), "murphy_topel": {
        "generated": generated, "of": of, "first": f"{type(first.equation.family).__name__}: {first.equation.text}",
        "uncorrected_se": [float(v) for v in np.sqrt(np.diag(cov2))]}}
    return replace(second, params=params, extra=extra)
