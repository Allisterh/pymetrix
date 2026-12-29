"""Maximum likelihood for linear-index models: Logit, Probit and Poisson (and, in ``estimation.limited``, the
negative binomial, zero-inflated Poisson, ordered, multinomial and Tobit models).

The equation's ``family`` says which likelihood; ``ML`` says how to estimate
and which covariance to report. Estimation is Newton-Raphson with analytic
score and Hessian, and step halving when the log likelihood would fall.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

import numpy as np
import pandas as pd
from scipy.special import expit, gammaln, log_ndtr

from pymetrix._lazy import stats as sps

from ..errors import SpecificationError
from ..forms import Widget
from ..plugins import register
from . import criteria
from .covariance import Cluster
from .design import cov_groups, linear_design, provenance
from .families import CLogLog, Gaussian, Logit, Poisson, Probit
from .fitted import FittedEquation
from .params import point
from .._api import renamed_arguments
from .._positional import positional

if TYPE_CHECKING:
    from ..data import Dataset
    from .equation import Equation


@positional()
@dataclass(frozen=True)
class ML:
    """Maximum likelihood: Logit, Probit, Poisson, negative binomial, zero-inflated Poisson, ordered, multinomial and
    Tobit families, ARMA errors and GARCH variance.

    The estimates are consistent and efficient when the family's likelihood is the right one. Logit and probit
    coefficients act on a latent index, so their size is not an effect on the probability: use
    ``fit.marginal_effects()`` for that, and compare signs and ratios, not levels, across the two. The Poisson
    coefficients stay consistent for the conditional mean when the counts are over-dispersed, but then only the
    white (sandwich) standard errors are right. The statistics give the log likelihood, McFadden's pseudo
    R-squared (one minus its ratio to the intercept-only model's) and the LR test that every slope is zero.
    Estimates that grow without bound or a singular information matrix usually mean perfect prediction
    (separation) by a regressor: a Logit, Probit or CLogLog fit whose outcome a linear index separates completely or
    quasi-completely (formula or explicit form) is refused, as is an explicit-form fit that predicts every
    observation exactly; one that predicts only some exactly is marked as not converged, with a warning. Fixed effects are not supported, since in short panels they bias the other
    coefficients (the incidental-parameters problem). ARMA errors and GARCH variance have their own optimiser, so
    the optimiser settings below do not apply to them, and their standard errors are classic or white. An
    explicit-form equation (``y ~ a + b*exp(c*x)`` as the index) is fitted by quasi-Newton from ``start_params``; the
    optimiser choice does not apply to it.

    With ``weights=``, each row's log likelihood is multiplied by its weight, so the estimates are those of the data
    with each row repeated w times, and ``weight_kind`` says what the weights are, as Stata's pweight and fweight.
    ``"sampling"`` (the default): inverse probabilities of selection. The weighted log likelihood is then a
    pseudo-likelihood, so AIC, BIC, Hannan-Quinn and the LR statistic are NaN (not valid), as is
    ``compare(..., test="lr")``; use white or clustered standard errors, which allow for the weights (the classic
    ones treat them as frequencies). ``"frequency"``: each row stands for w identical observations (statsmodels'
    freq_weights): BIC and Hannan-Quinn count n = sum of w, given as ``stats["nobs_effective"]`` beside ``nobs``
    (the rows), and the white covariance sums w s s' over the rows, the replicated data's. Clustered standard errors
    sum each row's w s by group under either kind (the copies of a row share its group). Marginal effects average
    with the weights under both kinds.
    """

    maturity: ClassVar[str] = "stable"
    example: ClassVar[str] = """
        from pymetrix import ML, Dataset, Equation, Logit, Probit

        mroz = Dataset.example("mroz")                           # inlf: 1 if the woman was in the labour force in 1975
        fit = Equation("inlf ~ educ + exper + kidslt6 + nwifeinc", family=Probit()).fit(mroz, method=ML())
        print(fit.summary())                                     # coefficients act on the latent index; pseudo R-squared and the LR test of all slopes
        print(fit.marginal_effects())                            # the change in the probability of working, averaged over the women
        logit = Equation("inlf ~ educ + exper + kidslt6 + nwifeinc", family=Logit()).fit(mroz, method=ML())
        print(logit.marginal_effects())                          # compare marginal effects, not coefficients, across logit and probit
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("coef, std err, z", ("logit and probit coefficients act on the latent index; classic standard errors "
                              "(inverse Hessian) assume the likelihood is right, white does not")),
        ("Pseudo R-squared", ("McFadden's: one minus the log likelihood over the constant-only one; not comparable "
                              "with a least-squares R-squared")),
        ("Log likelihood (constant only)", ("the model with only a constant: the base for the pseudo R-squared and "
                                            "the LR test")),
        ("LR statistic", ("twice the log-likelihood gain over the constant-only model, chi-squared with as many df as "
                          "slopes; fit.stats['lr_pvalue'] tests that all slopes are zero")),
        ("fit.marginal_effects()", ("average effects on the probability, with delta-method standard errors; for a 0/1 "
                                    "regressor the change from 0 to 1")),
        ("fit.stats", "loglike, ll_null, pseudo_r2, lr, lr_pvalue, iterations, aic, bic and hq (NaN with sampling "
                      "weights); nobs_effective, the sum of the frequency weights"),
    )

    label: ClassVar[str] = "ML"
    topics: ClassVar[tuple[str, ...]] = ('maximum-likelihood',)
    references: ClassVar[tuple[str, ...]] = (
        "Greene, W. H. (2018). Econometric Analysis, 8th ed., chapter 14, \"Maximum likelihood estimation\". Pearson.",
        ("McFadden, D. (1974). Conditional logit analysis of qualitative choice behavior. In Zarembka, P. (ed.), Frontiers in Econometrics. Academic Press."),
    )
    kind: ClassVar[str] = "ml"

    cov: Annotated[str | Cluster, Widget("", help="classic: inverse Hessian; white: sandwich, robust to a wrong variance; "
                                         "Cluster(...); opg: the outer product of the scores (BHHH, as NLOGIT reports)")] = "classic"
    optimizer: Annotated[Literal["newton", "bhhh"], Widget("choice", advanced=True,
                         help="newton: the Hessian; bhhh: the outer product of the scores (Berndt, Hall, Hall and "
                              "Hausman); linear logit, probit and Poisson only")] = "newton"
    max_iter: Annotated[int, Widget("", min=1, max=10000, advanced=True,
                                    help="iterations of the likelihood search; raise it if a fit fails to converge")] = 100
    tol: Annotated[float, Widget("", min=1e-14, max=1e-2, advanced=True,
                                 help="relative change in the estimates and log likelihood at which the search stops "
                                      "(not explicit-form equations)")] = 1e-10
    start_params: Annotated[Mapping[str, float] | None, Widget("", advanced=True,
                     help="starting values for explicit-form equations, e.g. b0=0.5, b1=0.1")] = None
    weight_kind: Annotated[Literal["sampling", "frequency"], Widget("choice", advanced=True,
                           help="what weights= are (with weights only): sampling, inverse probabilities of selection "
                                "(Stata's pweight: AIC, BIC and the LR test are not reported); frequency, each row "
                                "stands for w identical observations (Stata's fweight)")] = "sampling"

    def estimate(self, eq: Equation, data: Dataset, *, span=None, where=None, weights=None, missing="drop") -> FittedEquation:
        check_weight_kind(self)
        if eq.has_error_model:
            from . import timeseries

            if isinstance(self.cov, Cluster):
                raise SpecificationError("ARMA and GARCH fits support cov='classic' or 'white'")
            return timeseries.estimate(self, eq, data, span, where, weights, missing)
        family = eq.family
        if isinstance(family, Gaussian):
            raise SpecificationError("for a Gaussian equation use OLS, which gives the maximum-likelihood coefficients")
        from . import limited

        if isinstance(family, limited.LIMITED):
            return limited.estimate(self, eq, data, span, where, weights, missing)
        if not isinstance(family, (Logit, Probit, Poisson, CLogLog)):
            raise SpecificationError(f"ML does not estimate the {type(family).__name__} family: it takes Logit, Probit, "
                                     "Poisson, CLogLog and the limited dependent variable families (use OLS for a "
                                     "Gaussian equation)")
        if self.cov == "hac":
            raise SpecificationError("ML supports cov='classic', 'white', 'opg' or Cluster(...)")
        if eq.form != "linear":
            return _ml_explicit(self, eq, data, span, where, weights, missing)
        if eq.fixed_effects:
            raise SpecificationError("fe() terms are not taken by ML (the incidental-parameters problem): use C() dummies "
                                     "for a few groups, or a conditional or panel logit")
        if self.optimizer not in ("newton", "bhhh"):
            raise SpecificationError("optimizer is 'newton' or 'bhhh'")
        d = linear_design(eq, data, span, where, weights, missing, cov=self.cov)
        y, X = d.y, d.X
        _check_outcome(family, y)
        w = d.w if d.w is not None else np.ones(len(y))
        frequency = d.w if d.w is not None and self.weight_kind == "frequency" else None
        try:
            beta, ll, iterations = _newton(family, y, X, w, self.max_iter, self.tol, bhhh=self.optimizer == "bhhh",
                                           frequency=frequency)
        except (SpecificationError, RuntimeError):
            _refuse_separation(family, y, X, w, list(d.names))  # say so when the outcome is perfectly predicted
            raise
        eta = X @ beta
        s, h = _score_hessian(family, y, eta)
        H = (X * (w * h)[:, None]).T @ X
        inv_info = np.linalg.inv(-H)
        cov = _ml_covariance(self.cov, X, w * s, inv_info, cov_groups(self.cov, data, d.index), frequency)
        mu = family.mean(eta)
        n, k = X.shape
        ll0 = _null_loglike(family, y, w, eq.intercept)
        lr = 2 * (ll - ll0)
        stats = {
            "nobs": float(n),
            "k": float(k),
            "loglike": float(ll),
            "ll_null": float(ll0),
            "pseudo_r2": float(1 - ll / ll0),
            "lr": float(lr),
            "lr_pvalue": float(sps.chi2.sf(lr, k - int(eq.intercept))),
            "aic": criteria.aic(ll, k),
            "bic": criteria.bic(ll, k, n),
            "hq": criteria.hq(ll, k, n),
            "iterations": float(iterations),
        }
        weighted_criteria(stats, self, d.w)
        return FittedEquation(
            equation=eq,
            params=point(d.names, beta, cov),
            method=self,
            resid=pd.Series(y - mu, index=d.index, name="resid"),
            fitted=pd.Series(mu, index=d.index, name="fitted"),
            stats=stats,
            provenance=provenance(eq, self, data, d.index, d.dropped),
            design=pd.DataFrame(X, index=d.index, columns=d.names),
            weights=weights,
            extra={"converged": True},  # Newton's method raises if it does not converge
        )


def _ml_explicit(m: ML, eq: Equation, data: Dataset, span: Any, where: Any, weights: Any, missing: str) -> FittedEquation:
    """An explicit-form equation's right-hand side as the family's index, eta(x; theta): ``y ~ a + b*exp(c*x)`` with
    ``family=Logit()`` (or Probit, Poisson). Quasi-Newton on the log likelihood with its analytic score, from ``start_params``
    (or each parameter's start, else 0.1), within any bounds; the classic covariance is the inverse of the exact
    Hessian, which includes the index's second derivatives; white, OPG and clustered ones use the scores."""
    from scipy.optimize import minimize

    from ..expr import Coef, diff, evaluate
    from .design import explicit_design
    from .methods import _start

    d = explicit_design(eq, data, span, where, weights, missing, cov=m.cov)
    names = list(eq.param_names)
    family = eq.family
    y = np.broadcast_to(np.asarray(evaluate(eq.lhs, d.resolve), dtype=float), (d.n,)).copy()
    _check_outcome(family, y)
    w = d.w if d.w is not None else np.ones(d.n)
    grads = [diff(eq.rhs, Coef(p)) for p in names]
    second = [[diff(g, Coef(q)) for q in names] for g in grads]

    def column(expr: Any, theta: np.ndarray) -> np.ndarray:
        return np.broadcast_to(np.asarray(evaluate(expr, d.resolve, dict(zip(names, theta))), dtype=float), (d.n,))

    def negloglike(theta: np.ndarray) -> float:
        value = -float(np.sum(w * _loglike(family, y, column(eq.rhs, theta))))
        return value if np.isfinite(value) else 1e300

    def negscore(theta: np.ndarray) -> np.ndarray:
        s, _ = _score_hessian(family, y, column(eq.rhs, theta))
        return -np.array([np.sum(w * s * column(g, theta)) for g in grads])

    theta0 = _start(eq, m.start_params)
    if not np.isfinite(negloglike(theta0)) or negloglike(theta0) >= 1e300:
        raise SpecificationError("the likelihood cannot be evaluated at the starting values; set start_params={...} or Param(start=...)")
    # a right-hand side linear in its parameters is a linear index on the design d eta / d theta: perfect
    # prediction there means the likelihood has no finite maximum, whatever the optimiser reports
    probe = theta0 + np.linspace(0.37, 1.13, len(names))
    if all(not np.any(column(second[i][j], t)) for t in (theta0, probe) for i in range(len(names)) for j in range(len(names))):
        _refuse_separation(family, y, np.column_stack([column(g, theta0) for g in grads]), w, names)
    bounds = [p.bounds for p in eq.param_specs]
    bounded = any(np.isfinite(b).any() for b in bounds)
    result = minimize(negloglike, theta0, jac=negscore, method="L-BFGS-B" if bounded else "BFGS",
                      bounds=bounds if bounded else None, options={"maxiter": 20 * m.max_iter, "gtol": 1e-10})
    theta = result.x
    eta = column(eq.rhs, theta)
    s, h = _score_hessian(family, y, eta)
    G = np.column_stack([column(g, theta) for g in grads])  # d eta / d theta
    H = (G * (w * h)[:, None]).T @ G + np.array([[np.sum(w * s * column(second[i][j], theta)) for j in range(len(names))]
                                                  for i in range(len(names))])
    inv_info = np.linalg.inv(-H)
    frequency = d.w if d.w is not None and m.weight_kind == "frequency" else None
    cov = _ml_covariance(m.cov, G, w * s, inv_info, cov_groups(m.cov, data, d.index), frequency)
    ll = -negloglike(theta)
    n, k = d.n, len(names)
    mu = family.mean(eta)
    ll0 = _null_loglike(family, y, w, True)
    lr = 2 * (ll - ll0)
    stats = {"nobs": float(n), "k": float(k), "loglike": float(ll), "ll_null": float(ll0), "pseudo_r2": float(1 - ll / ll0),
             "lr": float(lr), "lr_pvalue": float(sps.chi2.sf(lr, k - 1)) if k > 1 else float("nan"),
             "aic": criteria.aic(ll, k), "bic": criteria.bic(ll, k, n), "hq": criteria.hq(ll, k, n), "iterations": float(result.nit)}
    weighted_criteria(stats, m, d.w)
    gradient = float(np.max(np.abs(negscore(theta)))) / max(1.0, abs(ll))
    converged = bool(result.success or gradient < 1e-6)
    saturated = _saturated(family, y, mu, w)
    if saturated and saturated == int(np.sum(w > 0)):
        raise SpecificationError(_separation_message(family, "complete", names))
    if saturated:  # some probabilities at 0 or 1: the likelihood still rises as parameters run off, not a finite maximum
        import warnings

        warnings.warn(f"{saturated} of {len(y)} observations are perfectly predicted (fitted probabilities of 0 or 1): "
                      "the likelihood has no finite maximum in some direction (quasi-separation), so the estimates "
                      "did not converge to one and their standard errors are not valid", RuntimeWarning, stacklevel=3)
        converged = False
    return FittedEquation(
        equation=eq,
        params=point(names, theta, cov),
        method=m,
        resid=pd.Series(y - mu, index=d.index, name="resid"),
        fitted=pd.Series(mu, index=d.index, name="fitted"),
        stats=stats,
        provenance=provenance(eq, m, data, d.index, d.dropped),
        design=pd.DataFrame(G, index=d.index, columns=names),
        weights=weights,
        extra={"converged": converged},
    )


BINARY = (Logit, Probit, CLogLog)


def _separation_message(family: Any, kind: str, names: list[str]) -> str:
    if kind == "complete":
        what = "complete separation: every 0 and every 1 can be fitted exactly"
    else:
        what = "quasi-complete separation: every 0 and every 1 but those tied at the boundary can be fitted exactly"
    return (f"the outcome is perfectly predicted ({what}). The {type(family).__name__} likelihood keeps rising as the "
            f"coefficients ({', '.join(names)}) grow, so there is no finite maximum and no valid estimates or standard "
            "errors. Drop or combine the terms that separate the outcome, or use more data")


def separation(family: Any, y: np.ndarray, X: np.ndarray, w: np.ndarray | None = None) -> str | None:
    """Whether a binary outcome is perfectly predicted by a linear index on ``X``: ``"complete"`` (some b with
    (2y - 1) x'b > 0 for every row), ``"quasi"`` (some b with (2y - 1) x'b >= 0 for every row, > 0 for some, as
    Albert and Anderson 1984), or None. A linear programme on the rows with positive weight; X of full column rank."""
    from scipy.optimize import linprog

    if not isinstance(family, BINARY):
        return None
    keep = np.ones(len(y), bool) if w is None else np.asarray(w) > 0
    X = np.asarray(X, float)[keep]
    if not len(X) or not np.all(np.isfinite(X)):
        return None
    scale = np.max(np.abs(X), axis=0)
    scale[scale == 0] = 1.0
    A = (2 * y[keep] - 1)[:, None] * (X / scale)  # rescaled columns: the tolerance does not depend on units
    n, k = A.shape
    if np.linalg.matrix_rank(A) < k:
        return None
    tol = 1e-7
    # complete: max t subject to A b >= t, |b| <= 1, t <= 1
    res = linprog(np.r_[np.zeros(k), -1.0], A_ub=np.column_stack([-A, np.ones(n)]), b_ub=np.zeros(n),
                  bounds=[(-1, 1)] * k + [(None, 1)], method="highs")
    if res.status == 0 and -res.fun > tol:
        return "complete"
    # quasi: max sum(A b) subject to A b >= 0, |b| <= 1
    res = linprog(-A.sum(axis=0), A_ub=-A, b_ub=np.zeros(n), bounds=[(-1, 1)] * k, method="highs")
    if res.status == 0 and -res.fun > tol * n:
        return "quasi"
    return None


def _refuse_separation(family: Any, y: np.ndarray, X: np.ndarray, w: np.ndarray | None, names: list[str]) -> None:
    kind = separation(family, y, X, w)
    if kind is not None:
        raise SpecificationError(_separation_message(family, kind, names))


def _saturated(family: Any, y: np.ndarray, mu: np.ndarray, w: np.ndarray) -> int:
    """How many observations (with positive weight) a binary model predicts perfectly: fitted probability within
    1e-8 of the outcome, a likelihood contribution of essentially zero."""
    if not isinstance(family, BINARY):
        return 0
    return int(np.sum((np.abs(y - mu) < 1e-8) & (w > 0)))


def _check_outcome(family: Any, y: np.ndarray) -> None:
    if isinstance(family, (Logit, Probit, CLogLog)) and not np.isin(y, (0.0, 1.0)).all():
        raise SpecificationError(f"{type(family).__name__} needs a 0/1 dependent variable")
    if isinstance(family, Poisson) and (np.any(y < 0) or not np.allclose(y, np.round(y))):
        raise SpecificationError("Poisson needs a non-negative count dependent variable")


def _loglike(family: Any, y: np.ndarray, eta: np.ndarray) -> np.ndarray:
    if isinstance(family, Logit):
        return y * eta - np.logaddexp(0, eta)
    if isinstance(family, Probit):
        return log_ndtr((2 * y - 1) * eta)
    if isinstance(family, CLogLog):  # log P = log(1 - exp(-lambda)), log(1 - P) = -lambda, lambda = exp(eta)
        lam = np.exp(eta)
        return np.where(y > 0, np.log(-np.expm1(-lam)), -lam)
    return y * eta - np.exp(eta) - gammaln(y + 1)


def _score_hessian(family: Any, y: np.ndarray, eta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First and second derivatives of each observation's log likelihood with respect to eta."""
    if isinstance(family, Logit):
        mu = expit(eta)
        return y - mu, -mu * (1 - mu)
    if isinstance(family, Probit):
        q = 2 * y - 1
        a = q * eta
        r = np.exp(sps.norm.logpdf(a) - log_ndtr(a))  # phi(a) / Phi(a), stable in the tails
        return q * r, -r * (a + r)
    if isinstance(family, CLogLog):
        lam = np.exp(eta)
        one = -np.expm1(-lam)  # P = 1 - exp(-lambda)
        r = lam * np.exp(-lam) / one  # d log P / d eta = lambda / (exp(lambda) - 1), stable for large and small lambda
        return np.where(y > 0, r, -lam), np.where(y > 0, r * (1 - lam / one), -lam)
    mu = np.exp(eta)
    return y - mu, -mu


def _newton(family: Any, y: np.ndarray, X: np.ndarray, w: np.ndarray, max_iter: int, tol: float,
            bhhh: bool = False, frequency: np.ndarray | None = None) -> tuple[np.ndarray, float, int]:
    """Newton's method with a line search; with ``bhhh``, minus the outer product of the scores in place of the Hessian
    (Berndt, Hall, Hall and Hausman 1974): always negative definite, but slower near the maximum. With ``frequency``
    weights the outer product is that of the replicated observations' scores, sum of w s s'."""
    beta = np.zeros(X.shape[1])
    ll = float(np.sum(w * _loglike(family, y, X @ beta)))
    for it in range(1, max_iter + 1):
        s, h = _score_hessian(family, y, X @ beta)
        g = X.T @ (w * s)
        if bhhh:
            G = X * (w * s)[:, None]
            H = -(G.T @ (G if frequency is None else G / frequency[:, None]))
        else:
            H = (X * (w * h)[:, None]).T @ X
        try:
            step = np.linalg.solve(-H, g)
        except np.linalg.LinAlgError:
            raise SpecificationError("the information matrix is singular (perfect prediction or collinear regressors?)") from None
        t = 1.0
        for _ in range(40):
            new = beta + t * step
            new_ll = float(np.sum(w * _loglike(family, y, X @ new)))
            if np.isfinite(new_ll) and new_ll >= ll - 1e-12 * abs(ll):
                break
            t /= 2
        else:
            raise RuntimeError("ML line search failed")
        beta, change = new, new_ll - ll
        ll = new_ll
        if np.max(np.abs(t * step)) < tol * (1 + np.max(np.abs(beta))) and abs(change) < tol * (1 + abs(ll)):
            return beta, ll, it
    raise RuntimeError(f"ML did not converge in {max_iter} iterations")


def _ml_covariance(kind: Any, X: np.ndarray, scores: np.ndarray, inv_info: np.ndarray, groups: list[np.ndarray],
                   frequency: np.ndarray | None = None) -> np.ndarray:
    """``scores``: each row's weighted score, w s. With ``frequency`` weights (each row stands for w identical
    observations) the white and OPG covariances sum the replicated observations' outer products, w s s' (statsmodels'
    freq_weights); with sampling weights, (w s)(w s)'. Clustered: the rows' w s summed by group under either kind
    (copies of a row share its group, so the two coincide)."""
    if kind == "classic":
        return inv_info
    if kind in ("white", "opg"):
        S = X * scores[:, None]
        meat = score_outer(S, frequency)
        return inv_info @ meat @ inv_info if kind == "white" else np.linalg.inv(meat)  # opg: the BHHH estimate of the information
    if isinstance(kind, Cluster):
        if len(groups) != 1:
            raise SpecificationError("ML clusters in one dimension: Cluster('g'), not two-way")
        codes = pd.factorize(groups[0])[0]
        G = codes.max() + 1
        sums = np.zeros((G, X.shape[1]))
        np.add.at(sums, codes, X * scores[:, None])
        return G / (G - 1) * inv_info @ (sums.T @ sums) @ inv_info
    raise SpecificationError(f"unknown covariance {kind!r}")


def score_outer(S: np.ndarray, frequency: np.ndarray | None) -> np.ndarray:
    """The sum of the observations' score outer products from the rows' weighted scores ``S`` (one row each, w s):
    (w s)(w s)' under sampling weights (or none), w s s' = (w s)(w s)' / w under ``frequency`` weights."""
    return S.T @ S if frequency is None else S.T @ (S / np.asarray(frequency, float)[:, None])


WEIGHT_KINDS = ("sampling", "frequency")
NOT_WITH_SAMPLING_WEIGHTS = ("aic", "bic", "hq", "lr", "lr_pvalue")


def check_weight_kind(method: Any) -> None:
    kind = getattr(method, "weight_kind", "sampling")
    if kind not in WEIGHT_KINDS:
        raise SpecificationError(f"weight_kind is 'sampling' or 'frequency', not {kind!r}")


def weighted_criteria(stats: dict[str, float], method: Any, w: np.ndarray | None) -> None:
    """A weighted likelihood fit's statistics, by the kind of weight. Frequency weights: the fit is that of the
    replicated data, so the information criteria count its observations, n = sum of w (BIC, Hannan-Quinn), and
    ``nobs_effective`` gives that n beside ``nobs``, the rows. Sampling weights: the weighted log likelihood is a
    pseudo-likelihood, whose level depends on the weights' scale, so AIC, BIC, Hannan-Quinn and the LR test against
    the constant-only model are not valid; they are NaN (and the summary says why), as Stata reports no LR test or
    information criteria with pweights. Unweighted fits are left as they are."""
    if w is None:
        return
    if getattr(method, "weight_kind", "sampling") == "frequency":
        n = float(np.sum(w))
        stats["nobs_effective"] = n
        stats["bic"] = criteria.bic(stats["loglike"], stats["k"], n)
        stats["hq"] = criteria.hq(stats["loglike"], stats["k"], n)
    else:
        for key in NOT_WITH_SAMPLING_WEIGHTS:
            if key in stats:
                stats[key] = float("nan")


def weight_kind_of(fit: Any) -> str | None:
    """'sampling' or 'frequency' for a weighted fit of a likelihood model estimated by ``ML`` (the method's
    ``weight_kind``), else None (unweighted, or weights of another meaning)."""
    if not getattr(fit, "weights", None):
        return None
    family = getattr(getattr(fit, "equation", None), "family", None)
    if family is None or isinstance(family, Gaussian):
        return None
    kind = getattr(getattr(fit, "method", None), "weight_kind", None)
    return kind if kind in WEIGHT_KINDS else None


def _null_loglike(family: Any, y: np.ndarray, w: np.ndarray, intercept: bool) -> float:
    """Log likelihood of the intercept-only model (or eta = 0 without an intercept)."""
    if not intercept:
        return float(np.sum(w * _loglike(family, y, np.zeros_like(y))))
    ybar = np.sum(w * y) / np.sum(w)
    if isinstance(family, Logit):
        eta0 = np.log(ybar / (1 - ybar))
    elif isinstance(family, Probit):
        eta0 = sps.norm.ppf(ybar)
    elif isinstance(family, CLogLog):
        eta0 = np.log(-np.log1p(-ybar))
    else:
        eta0 = np.log(ybar)
    return float(np.sum(w * _loglike(family, y, np.full_like(y, eta0))))


register("methods", ML)


# P1 (docs/notes/api-conventions.md): the starting values were `start` until this release, which deprecates it
ML.__init__ = renamed_arguments(start="start_params")(ML.__init__)  # type: ignore[method-assign]
