"""Limited dependent variables by maximum likelihood, and marginal effects.

    Equation("visits ~ age + income", family=NegativeBinomial()).fit(data, method=ML())
    Equation("visits ~ age + income", family=ZeroInflatedPoisson(inflate="age")).fit(data, method=ML())
    Equation("rating ~ x1 + x2", family=OrderedProbit()).fit(data, method=ML())        # cut points, no constant
    Equation("mode ~ cost + time", family=Multinomial()).fit(data, method=ML())         # against the first outcome
    Equation("hours ~ educ + exper", family=Tobit(left=0)).fit(data, method=ML())        # censored at zero
    Equation("lwage ~ educ + exper", ).fit(data, method=Heckman("inlf ~ educ + kids"))  # sample selection
    fit.marginal_effects()                                                               # average marginal effects

The likelihoods are written here and maximised by BFGS, then polished by Newton steps with a numerical Hessian.
Parameters with a range (the negative binomial's alpha, Tobit's sigma, ordered cut points, Heckman's rho and
sigma) are estimated on an unrestricted scale and reported on their own, with delta-method standard errors.
Covariances: "classic" (inverse Hessian), "white" (sandwich), "opg" (the inverse of the scores' outer product, BHHH)
or Cluster(...), from numerical scores.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

import numpy as np
import pandas as pd
from scipy import optimize
from scipy.special import digamma, expit, gammaln, log_ndtr, ndtr

from pymetrix._lazy import stats as sps

from ..errors import SpecificationError
from ..forms import Widget
from .covariance import Cluster
from .families import (
    Multinomial,
    NegativeBinomial,
    OrderedLogit,
    OrderedProbit,
    OrderedCLogLog,
    PanelNegativeBinomial,
    PanelPoisson,
    Poisson,
    Probit,
    Tobit,
    ZeroInflatedPoisson,
)
from .numdiff import hessian, jacobian
from .._positional import positional

if TYPE_CHECKING:
    from ..data import Dataset
    from .equation import Equation
    from .fitted import FittedEquation

LIMITED = (NegativeBinomial, PanelPoisson, PanelNegativeBinomial, ZeroInflatedPoisson, OrderedLogit, OrderedProbit, Multinomial, Tobit, OrderedCLogLog)
ORDERED = (OrderedLogit, OrderedProbit, OrderedCLogLog)
_TINY = 1e-300


@dataclass
class _Model:
    """One model's likelihood on its data: ``theta`` is the unrestricted vector the optimiser moves."""

    names: list[str]  # reported parameter names
    start: np.ndarray
    loglike: Callable[[np.ndarray], np.ndarray]  # per observation
    report: Callable[[np.ndarray], np.ndarray]  # theta -> reported values
    response: Callable[[np.ndarray, Mapping[str, np.ndarray]], np.ndarray]  # E[y] (n,) or probabilities (n, J)
    inputs: dict[str, np.ndarray]  # "X" (and "Z"): the data the response is computed from
    input_names: dict[str, list[str]]
    categories: list[float] = field(default_factory=list)  # ordered and multinomial outcomes
    fitted: Callable[[np.ndarray], np.ndarray] | None = None  # in-sample fitted values (default: the response)
    # each row's analytic score (n, p) with respect to theta, where the model has one: the covariance then
    # differentiates it rather than the log likelihood twice (see ``covariance``)
    score: Callable[[np.ndarray], np.ndarray] | None = None
    # the optimiser also climbs with ``score`` (BFGS's gradient, and the Newton polish's gradient and, from the score's
    # derivative, Hessian), in place of finite differences of the log likelihood
    score_in_fit: bool = False


def _label(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


# -- the models -------------------------------------------------------------------------------------------------------

def _negbin(y: np.ndarray, X: np.ndarray, names: list[str], form: str = "nb2") -> _Model:
    """Var(y) = mu + alpha mu^P: the gamma mixture with shape r = mu^(2-P) / alpha (Greene 2008, eq. 2-14), P = 2
    (NB2), 1 (NB1) or estimated (NBP, theta's last element, unrestricted)."""
    if np.any(y < 0) or not np.allclose(y, np.round(y)):
        raise SpecificationError("the negative binomial needs a non-negative count dependent variable")
    k = X.shape[1]
    fixed = {"nb2": 2.0, "nb1": 1.0}.get(form)

    def mu(t: np.ndarray, inp: Mapping[str, np.ndarray]) -> np.ndarray:
        return np.exp(np.clip(inp["X"] @ t[:k], -700, 700))

    def ll(t: np.ndarray) -> np.ndarray:
        m = mu(t, {"X": X})
        power = fixed if fixed is not None else t[k + 1]
        log_r = (2 - power) * np.log(m) - t[k]
        r = np.exp(np.clip(log_r, -700, 700))
        # log(r / (r + m)) and log(m / (r + m)), written to stay finite when r is far from m
        log_rm = np.logaddexp(log_r, np.log(m))
        return gammaln(y + r) - gammaln(r) - gammaln(y + 1) + r * (log_r - log_rm) + y * (np.log(m) - log_rm)

    def score(t: np.ndarray) -> np.ndarray:
        """Each row's derivative of the log likelihood with respect to theta. With dl/dr = digamma(y + r) - digamma(r)
        + log(r / (r + m)) + (m - y) / (r + m) and dl/dm = r (y - m) / (m (r + m)): beta through log m (which also
        moves r = m^(2-P) / alpha), log alpha and P through r alone."""
        eta = X @ t[:k]
        log_m = np.clip(eta, -700, 700)
        m = np.exp(log_m)
        power = fixed if fixed is not None else t[k + 1]
        raw_log_r = (2 - power) * log_m - t[k]
        log_r = np.clip(raw_log_r, -700, 700)
        r = np.exp(log_r)
        log_rm = np.logaddexp(log_r, log_m)
        # each row's r dl/dr (zero where r is clipped, as the log likelihood is flat there)
        r_dr = np.where(np.abs(raw_log_r) < 700,
                        r * (digamma(y + r) - digamma(r) + (log_r - log_rm) + (m - y) / (r + m)), 0.0)
        d_log_m = np.where(np.abs(eta) < 700, np.exp(log_r - log_rm) * (y - m) + (2 - power) * r_dr, 0.0)
        cols = [d_log_m[:, None] * X, -r_dr[:, None]]
        if fixed is None:
            cols.append((-log_m * r_dr)[:, None])
        return np.hstack(cols)

    start = np.r_[_poisson_start(y, X), np.log(0.5)]
    if fixed is None:
        return _Model(names + ["alpha", "P"], np.r_[start, 1.5], ll, lambda t: np.r_[t[:k], np.exp(t[k]), t[k + 1]], mu,
                      {"X": X}, {"X": names}, score=score, score_in_fit=True)
    return _Model(names + ["alpha"], start, ll, lambda t: np.r_[t[:k], np.exp(t[k])], mu, {"X": X}, {"X": names},
                  score=score, score_in_fit=True)


def _panel_poisson(y: np.ndarray, X: np.ndarray, names: list[str], groups: np.ndarray, effects: str,
                   offset: np.ndarray | None = None) -> _Model:
    """Poisson counts with an entity effect u_i multiplying the mean. Each entity's log likelihood is spread over its
    rows (its terms that are not one row's, divided equally), so the rows sum to the entity's; the covariance sums
    the scores by entity (``units``).

    Fixed effects (Hausman, Hall and Griliches 1984): given the entity's total n_i, its counts are multinomial with
    probabilities p_it = exp(x_it b) / sum_s exp(x_is b). Random effects: u_i gamma with mean 1 and variance alpha,
    theta = 1 / alpha: log G(theta + n_i) - log G(theta) + theta log theta - (theta + n_i) log(theta + L_i)
    + sum_t (y_it log l_it - log y_it!), with l_it = exp(x_it b) and L_i their sum."""
    if np.any(y < 0) or not np.allclose(y, np.round(y)):
        raise SpecificationError("the panel Poisson needs a non-negative count dependent variable")
    k = X.shape[1]
    G = int(groups.max()) + 1 if len(groups) else 0
    size = np.bincount(groups, minlength=G).astype(float)
    total = np.bincount(groups, weights=y, minlength=G)
    rows = size[groups]
    off = np.zeros(len(y)) if offset is None else np.asarray(offset, float)
    inputs = {"X": X, "offset": off}

    def mu(t: np.ndarray, inp: Mapping[str, np.ndarray]) -> np.ndarray:
        return np.exp(np.clip(inp["X"] @ t[:k] + inp.get("offset", 0.0), -700, 700))

    if effects == "fixed":
        constant = (gammaln(total + 1))[groups] / rows - gammaln(y + 1)

        def ll(t: np.ndarray) -> np.ndarray:
            eta = np.clip(X @ t[:k] + off, -700, 700)
            top = np.full(G, -np.inf)
            np.maximum.at(top, groups, eta)
            log_sum = top + np.log(np.bincount(groups, weights=np.exp(eta - top[groups]), minlength=G))
            return y * (eta - log_sum[groups]) + constant

        def fitted(t: np.ndarray) -> np.ndarray:  # E[y_it | n_i] = n_i p_it, the mean with the entity's effect estimated
            eta = X @ t[:k] + off
            e = np.exp(eta - eta.max())
            return total[groups] * e / np.bincount(groups, weights=e, minlength=G)[groups]

        def score(t: np.ndarray) -> np.ndarray:  # y_it (x_it - sum_s p_is x_is)
            p = fitted(t) / np.where(total > 0, total, 1.0)[groups]
            means = np.zeros((G, k))
            np.add.at(means, groups, p[:, None] * X)
            return y[:, None] * (X - means[groups])

        return _Model(list(names), _poisson_start(y, X), ll, lambda t: np.asarray(t, float), mu, inputs, {"X": names},
                      fitted=fitted, score=score)

    def ll_random(t: np.ndarray) -> np.ndarray:
        eta = np.clip(X @ t[:k] + off, -700, 700)
        theta = np.exp(-np.clip(t[k], -30, 30))
        lam = np.bincount(groups, weights=np.exp(eta), minlength=G)
        entity = (gammaln(theta + total) - gammaln(theta) + theta * np.log(theta)
                  - (theta + total) * np.log(theta + lam))
        return y * eta - gammaln(y + 1) + entity[groups] / rows

    def score_random(t: np.ndarray) -> np.ndarray:  # theta's derivative times d theta / d log alpha = -theta
        eta = np.clip(X @ t[:k] + off, -700, 700)
        theta = np.exp(-np.clip(t[k], -30, 30))
        lam = np.exp(eta)
        L = np.bincount(groups, weights=lam, minlength=G)
        sums = np.zeros((G, k))
        np.add.at(sums, groups, lam[:, None] * X)
        slopes = y[:, None] * X - (((theta + total) / (theta + L))[groups] / rows)[:, None] * sums[groups]
        d_theta = (digamma(theta + total) - digamma(theta) + np.log(theta) + 1 - np.log(theta + L)
                   - (theta + total) / (theta + L))
        return np.column_stack([slopes, -theta * d_theta[groups] / rows])

    start = np.r_[_poisson_start(y, X), np.log(0.5)]
    return _Model(names + ["alpha"], start, ll_random, lambda t: np.r_[t[:k], np.exp(t[k])], mu, inputs, {"X": names},
                  score=score_random)


def _panel_negbin(y: np.ndarray, X: np.ndarray, names: list[str], groups: np.ndarray, effects: str,
                  offset: np.ndarray | None = None) -> _Model:
    """Hausman, Hall and Griliches's (1984) negative binomials, with l_it = exp(x_it b + offset), n_i and L_i the
    entity's sums of y and l. Every row has sum_t [log G(l_it + y_it) - log G(l_it) - log G(y_it + 1)]; the entity
    adds, spread over its rows as in ``_panel_poisson``: fixed effects, log G(L_i) + log G(n_i + 1) - log G(L_i + n_i)
    (its counts given their total); random effects, with 1 / (1 + delta_i) ~ Beta(r, s), log G(r + s) + log G(r + L_i)
    + log G(s + n_i) - log G(r) - log G(s) - log G(r + s + L_i + n_i)."""
    if np.any(y < 0) or not np.allclose(y, np.round(y)):
        raise SpecificationError("the panel negative binomial needs a non-negative count dependent variable")
    k = X.shape[1]
    G = int(groups.max()) + 1 if len(groups) else 0
    size = np.bincount(groups, minlength=G).astype(float)
    total = np.bincount(groups, weights=y, minlength=G)
    rows = size[groups]
    off = np.zeros(len(y)) if offset is None else np.asarray(offset, float)
    inputs = {"X": X, "offset": off}

    def shape(t: np.ndarray, inp: Mapping[str, np.ndarray]) -> np.ndarray:
        return np.exp(np.clip(inp["X"] @ t[:k] + inp.get("offset", 0.0), -700, 700))

    def parts(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lam = np.maximum(shape(t, inputs), _TINY)
        own = gammaln(lam + y) - gammaln(lam) - gammaln(y + 1)
        return lam, own, np.bincount(groups, weights=lam, minlength=G)

    def own_score(lam: np.ndarray) -> np.ndarray:  # d own / d b, (n, k)
        return ((digamma(lam + y) - digamma(lam)) * lam)[:, None] * X

    def entity_sum(lam: np.ndarray) -> np.ndarray:  # sum_t l_it x_it, each entity's, on its rows
        sums = np.zeros((G, k))
        np.add.at(sums, groups, lam[:, None] * X)
        return sums[groups]

    start = _poisson_start(y, X)
    if effects == "fixed":
        def ll(t: np.ndarray) -> np.ndarray:
            _, own, L = parts(t)
            entity = gammaln(L) + gammaln(total + 1) - gammaln(L + total)
            return own + entity[groups] / rows

        def score(t: np.ndarray) -> np.ndarray:
            lam, _, L = parts(t)
            return own_score(lam) + ((digamma(L) - digamma(L + total))[groups] / rows)[:, None] * entity_sum(lam)

        def fitted(t: np.ndarray) -> np.ndarray:  # E[y_it | n_i] = n_i l_it / L_i
            lam, _, L = parts(t)
            return total[groups] * lam / L[groups]

        return _Model(list(names), start, ll, lambda t: np.asarray(t, float), shape, inputs, {"X": names},
                      fitted=fitted, score=score)

    def ll_random(t: np.ndarray) -> np.ndarray:
        _, own, L = parts(t)
        r, s = np.exp(np.clip(t[k], -30, 30)), np.exp(np.clip(t[k + 1], -30, 30))
        entity = (gammaln(r + s) + gammaln(r + L) + gammaln(s + total) - gammaln(r) - gammaln(s)
                  - gammaln(r + s + L + total))
        return own + entity[groups] / rows

    def score_random(t: np.ndarray) -> np.ndarray:
        lam, _, L = parts(t)
        r, s = np.exp(np.clip(t[k], -30, 30)), np.exp(np.clip(t[k + 1], -30, 30))
        last = digamma(r + s + L + total)
        slopes = own_score(lam) + ((digamma(r + L) - last)[groups] / rows)[:, None] * entity_sum(lam)
        d_r = r * (digamma(r + s) + digamma(r + L) - digamma(r) - last)
        d_s = s * (digamma(r + s) + digamma(s + total) - digamma(s) - last)
        return np.column_stack([slopes, d_r[groups] / rows, d_s[groups] / rows])

    def mean(t: np.ndarray, inp: Mapping[str, np.ndarray]) -> np.ndarray:
        r, s = np.exp(t[k]), np.exp(t[k + 1])  # E[delta] = s / (r - 1), finite for r > 1
        return shape(t, inp) * (s / (r - 1) if r > 1 else np.nan)

    return _Model(names + ["r", "s"], np.r_[start, np.log(2.0), np.log(1.0)], ll_random,
                  lambda t: np.r_[t[:k], np.exp(t[k]), np.exp(t[k + 1])], mean, inputs, {"X": names},
                  score=score_random)


def _zip(y: np.ndarray, X: np.ndarray, names: list[str], Z: np.ndarray, z_names: list[str]) -> _Model:
    if np.any(y < 0) or not np.allclose(y, np.round(y)):
        raise SpecificationError("the zero-inflated Poisson needs a non-negative count dependent variable")
    k = X.shape[1]
    zero = y == 0

    def parts(t: np.ndarray, inp: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        eta = np.clip(inp["X"] @ t[:k], -700, 700)
        return eta, inp["Z"] @ t[k:]

    def ll(t: np.ndarray) -> np.ndarray:
        eta, g = parts(t, {"X": X, "Z": Z})
        log_pi, log_1mpi = -np.logaddexp(0, -g), -np.logaddexp(0, g)
        mu = np.exp(eta)
        positive = log_1mpi + y * eta - mu - gammaln(y + 1)
        return np.where(zero, np.logaddexp(log_pi, log_1mpi - mu), positive)

    def mean(t: np.ndarray, inp: Mapping[str, np.ndarray]) -> np.ndarray:
        eta, g = parts(t, inp)
        return (1 - expit(g)) * np.exp(eta)

    def score(t: np.ndarray) -> np.ndarray:
        """Each row's derivative of its log likelihood with respect to theta. With pi the inflation probability, mu
        the Poisson mean and w0 = (1 - pi) exp(-mu) / P(y = 0), the share of a zero that is a Poisson zero: for y > 0,
        (y - mu) x and -pi z; for y = 0, -mu w0 x and (1 - pi - w0) z."""
        eta, g = parts(t, {"X": X, "Z": Z})
        log_pi, log_1mpi = -np.logaddexp(0, -g), -np.logaddexp(0, g)
        mu = np.exp(eta)
        w0 = np.exp(log_1mpi - mu - np.logaddexp(log_pi, log_1mpi - mu))
        d_eta = np.where(zero, -mu * w0, y - mu)
        d_g = np.where(zero, np.exp(log_1mpi) - w0, -np.exp(log_pi))
        return np.column_stack([d_eta[:, None] * X, d_g[:, None] * Z])

    start = np.r_[_poisson_start(y, X), np.zeros(Z.shape[1])]
    return _Model(names + [f"inflate: {n}" for n in z_names], start, ll, lambda t: np.asarray(t, float), mean,
                  {"X": X, "Z": Z}, {"X": names, "Z": z_names}, score=score, score_in_fit=True)


def _ordered(y: np.ndarray, X: np.ndarray, names: list[str], family: Any) -> _Model:
    keep = [i for i, n in enumerate(names) if n != "const"]  # the cut points take the constant's place
    X, names = X[:, keep], [names[i] for i in keep]
    cats = sorted(set(y.tolist()))
    if len(cats) < 2:
        raise SpecificationError("an ordered model needs at least two outcomes")
    J, k = len(cats), X.shape[1]
    code = np.searchsorted(cats, y)
    if isinstance(family, OrderedLogit):
        cdf, ppf = expit, (lambda p: np.log(p / (1 - p)))
        pdf = lambda z: expit(z) * expit(-z)  # noqa: E731
    elif isinstance(family, OrderedCLogLog):  # the minimum extreme-value distribution
        cdf, ppf = (lambda z: -np.expm1(-np.exp(z))), (lambda p: np.log(-np.log1p(-p)))
        pdf = lambda z: np.exp(z - np.exp(z))  # noqa: E731
    else:
        cdf, ppf, pdf = ndtr, sps.norm.ppf, sps.norm.pdf

    def cuts(t: np.ndarray) -> np.ndarray:
        return t[k] + np.r_[0.0, np.cumsum(np.exp(t[k + 1:]))]

    def probs(t: np.ndarray, inp: Mapping[str, np.ndarray]) -> np.ndarray:
        xb = inp["X"] @ t[:k]
        edges = np.column_stack([np.zeros(len(xb)), cdf(cuts(t)[None, :] - xb[:, None]), np.ones(len(xb))])
        return np.clip(np.diff(edges, axis=1), _TINY, 1.0)

    def ll(t: np.ndarray) -> np.ndarray:
        return np.log(probs(t, {"X": X})[np.arange(len(y)), code])

    rows, upper, lower = np.arange(len(y)), code < J - 1, code > 0  # the outcome's upper and lower cut points, if any
    after = np.tril(np.ones((J - 1, J - 1)))  # after[j, m]: cut j moves with exp(theta[k + m]) for 1 <= m <= j

    def score(t: np.ndarray) -> np.ndarray:
        """Each row's derivative of log P(y) with respect to theta: P = F(c_y - xb) - F(c_(y-1) - xb), with each cut
        point c_j = theta[k] + exp(theta[k + 1]) + ... + exp(theta[k + j]); zero where P is held at its floor."""
        xb = X @ t[:k]
        z = cuts(t)[None, :] - xb[:, None]  # (n, J - 1)
        f = pdf(z)
        hi = np.where(upper, f[rows, np.minimum(code, J - 2)], 0.0)  # the density at the outcome's upper cut
        lo = np.where(lower, f[rows, np.maximum(code - 1, 0)], 0.0)  # and at its lower one
        p = np.diff(np.column_stack([np.zeros(len(y)), cdf(z), np.ones(len(y))]), axis=1)[rows, code]
        held = p < _TINY
        p = np.where(held, 1.0, p)
        by_cut = np.zeros((len(y), J - 1))  # d log P / d c_j
        by_cut[rows[upper], code[upper]] = hi[upper] / p[upper]
        by_cut[rows[lower], code[lower] - 1] = -lo[lower] / p[lower]
        out = np.column_stack([((lo - hi) / p)[:, None] * X, by_cut.sum(axis=1),
                               (by_cut @ after)[:, 1:] * np.exp(t[k + 1:])[None, :]])
        out[held] = 0.0
        return out

    shares = np.cumsum(np.bincount(code, minlength=J))[:-1] / len(y)
    c0 = ppf(np.clip(shares, 1e-6, 1 - 1e-6))
    start = np.r_[np.zeros(k), c0[0], np.log(np.maximum(np.diff(c0), 1e-3))]
    values = np.asarray(cats, float)
    return _Model(names + [f"cut{j}" for j in range(1, J)], start, ll, lambda t: np.r_[t[:k], cuts(t)], probs, {"X": X},
                  {"X": names}, list(cats), fitted=lambda t: probs(t, {"X": X}) @ values, score=score, score_in_fit=True)


def _multinomial(y: np.ndarray, X: np.ndarray, names: list[str], family: Multinomial) -> _Model:
    cats = sorted(set(y.tolist()))
    if len(cats) < 2:
        raise SpecificationError("a multinomial model needs at least two outcomes")
    base = cats[0] if family.base is None else float(family.base)
    if base not in cats:
        raise SpecificationError(f"the base outcome {family.base!r} is not among the outcomes ({', '.join(map(_label, cats))})")
    others = [c for c in cats if c != base]
    k = X.shape[1]
    code = np.searchsorted(cats, y)
    base_index = cats.index(base)
    order = [base_index] + [cats.index(c) for c in others]  # columns of eta: the base (zeros), then the others

    chosen = (code[:, None] == np.array(order[1:])[None, :]).astype(float)  # (n, J-1): the outcome, by other outcome

    def probs(t: np.ndarray, inp: Mapping[str, np.ndarray]) -> np.ndarray:
        eta = np.zeros((len(inp["X"]), len(others) + 1))
        eta[:, 1:] = inp["X"] @ t.reshape(len(others), k).T
        top = eta.max(axis=1, keepdims=True)  # log-sum-exp, shifted by each row's largest index
        logp = eta - (top + np.log(np.exp(eta - top).sum(axis=1, keepdims=True)))
        out = np.empty_like(logp)
        out[:, order] = np.exp(logp)
        return out

    def ll(t: np.ndarray) -> np.ndarray:
        return np.log(np.clip(probs(t, {"X": X})[np.arange(len(y)), code], _TINY, 1.0))

    def score(t: np.ndarray) -> np.ndarray:
        """Each row's derivative of log P(y) with respect to theta: (d_j - p_j) x for every outcome j but the base."""
        resid = chosen - probs(t, {"X": X})[:, order[1:]]
        return (resid[:, :, None] * X[:, None, :]).reshape(len(y), -1)

    values = np.asarray(cats, float)
    labels = [f"{_label(c)}: {n}" for c in others for n in names]
    return _Model(labels, np.zeros(len(others) * k), ll, lambda t: np.asarray(t, float), probs, {"X": X}, {"X": names}, list(cats),
                  fitted=lambda t: values[np.argmax(probs(t, {"X": X}), axis=1)], score=score, score_in_fit=True)


def _tobit(y: np.ndarray, X: np.ndarray, names: list[str], family: Tobit) -> _Model:
    left = -np.inf if family.left is None else float(family.left)
    right = np.inf if family.right is None else float(family.right)
    if left >= right:
        raise SpecificationError("Tobit's left limit must be below its right limit")
    if np.any(y < left - 1e-12) or np.any(y > right + 1e-12):
        raise SpecificationError(f"the dependent variable has values outside the limits ({left:g}, {right:g})")
    low, high = y <= left, y >= right
    mid = ~(low | high)
    k = X.shape[1]

    def ll(t: np.ndarray) -> np.ndarray:
        xb, s = X @ t[:k], np.exp(t[k])
        out = np.empty(len(y))
        out[mid] = sps.norm.logpdf((y[mid] - xb[mid]) / s) - np.log(s)
        out[low] = log_ndtr((left - xb[low]) / s)
        out[high] = log_ndtr((xb[high] - right) / s)
        return out

    def mean(t: np.ndarray, inp: Mapping[str, np.ndarray]) -> np.ndarray:  # E[y], censored as observed
        xb, s = inp["X"] @ t[:k], np.exp(t[k])
        a = (left - xb) / s if np.isfinite(left) else np.full_like(xb, -np.inf)
        b = (right - xb) / s if np.isfinite(right) else np.full_like(xb, np.inf)
        Pa, Pb = ndtr(a), ndtr(b)
        out = (Pb - Pa) * xb + s * (sps.norm.pdf(a) - sps.norm.pdf(b))
        if np.isfinite(left):
            out = out + left * Pa
        if np.isfinite(right):
            out = out + right * (1 - Pb)
        return out

    def score(t: np.ndarray) -> np.ndarray:
        """Each row's derivative of its log likelihood with respect to (beta, log sigma): z x / sigma and z^2 - 1 for
        an observed value, z = (y - x'b) / sigma; for a censored one, with c its standardised limit as the log
        likelihood reads it (log Phi(c)), the inverse Mills ratio lambda = phi(c) / Phi(c), taken in logs to stay
        finite far in the tail, times dc: -x / sigma and -c below the left limit, x / sigma and -c above the right."""
        xb, s = X @ t[:k], np.exp(t[k])
        d_xb, d_log_s = np.empty(len(y)), np.empty(len(y))  # each row's derivative in x'b (times sigma) and log sigma
        z = (y[mid] - xb[mid]) / s
        d_xb[mid], d_log_s[mid] = z, z * z - 1
        for rows, c, sign in ((low, (left - xb[low]) / s, -1.0), (high, (xb[high] - right) / s, 1.0)):
            mills = np.exp(sps.norm.logpdf(c) - log_ndtr(c))
            d_xb[rows], d_log_s[rows] = sign * mills, -mills * c
        return np.column_stack([X * (d_xb / s)[:, None], d_log_s])

    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    start = np.r_[beta, np.log(max(np.std(y - X @ beta), 1e-6))]
    return _Model(names + ["sigma"], start, ll, lambda t: np.r_[t[:k], np.exp(t[k])], mean, {"X": X}, {"X": names},
                  score=score, score_in_fit=True)


def _poisson_start(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    from .ml import _newton

    try:
        return _newton(Poisson(), y, X, np.ones(len(y)), 100, 1e-8)[0]
    except Exception:  # noqa: BLE001 - a start value only
        beta = np.zeros(X.shape[1])
        return beta


def build(family: Any, y: np.ndarray, X: np.ndarray, names: list[str], Z: np.ndarray | None = None,
          z_names: list[str] | None = None, groups: np.ndarray | None = None, offset: np.ndarray | None = None) -> _Model:
    if isinstance(family, PanelPoisson):
        if groups is None:
            raise SpecificationError("the panel Poisson needs each observation's entity")
        return _panel_poisson(y, X, names, groups, family.effects, offset)
    if isinstance(family, PanelNegativeBinomial):
        if groups is None:
            raise SpecificationError("the panel negative binomial needs each observation's entity")
        return _panel_negbin(y, X, names, groups, family.effects, offset)
    if isinstance(family, NegativeBinomial):
        return _negbin(y, X, names, family.form)
    if isinstance(family, ZeroInflatedPoisson):
        return _zip(y, X, names, Z if Z is not None else np.ones((len(y), 1)), z_names or ["const"])
    if isinstance(family, ORDERED):
        return _ordered(y, X, names, family)
    if isinstance(family, Multinomial):
        return _multinomial(y, X, names, family)
    if isinstance(family, Tobit):
        return _tobit(y, X, names, family)
    raise SpecificationError(f"no likelihood for {type(family).__name__}")


# -- maximisation and covariance --------------------------------------------------------------------------------------

_ROUNDING = 64 * np.finfo(float).eps  # relative error of a log likelihood summed over many observations


def _gradient(f: Callable[[np.ndarray], float], x: np.ndarray) -> np.ndarray:
    h = 1e-5 * np.maximum(np.abs(x), 0.1)
    g = np.empty(len(x))
    for i in range(len(x)):
        e = np.zeros(len(x))
        e[i] = h[i]
        g[i] = (f(x + e) - f(x - e)) / (2 * h[i])
    return g


def maximise(loglike: Callable[[np.ndarray], np.ndarray], start: np.ndarray, w: np.ndarray, max_iter: int = 100,
             tol: float = 1e-10, score: Callable[[np.ndarray], np.ndarray] | None = None) -> tuple[np.ndarray, float, int]:
    """The maximum of sum(w * loglike(theta)): BFGS from ``start``, then Newton steps with a numerical Hessian. With
    ``score`` (each row's analytic score), the gradient is the weighted sum of the scores and the Hessian its
    numerical derivative, in place of finite differences of the log likelihood."""
    from ..progress import check

    def total(t: np.ndarray) -> float:
        value = float(np.sum(w * loglike(t)))
        return value if np.isfinite(value) else -1e300

    def objective(t: np.ndarray) -> float:
        check()  # Cancel in the app stops here
        return -total(t)

    def gradient(t: np.ndarray) -> np.ndarray:
        return _gradient(total, t) if score is None else (w[:, None] * score(t)).sum(axis=0)

    def curvature(t: np.ndarray) -> np.ndarray:
        if score is None:
            return hessian(total, t)
        H = jacobian(gradient, t)
        return (H + H.T) / 2

    found = optimize.minimize(objective, np.asarray(start, float), jac=lambda t: -gradient(t), method="BFGS",
                              options={"gtol": 1e-7, "maxiter": max(200, 20 * max_iter)})
    theta, ll, iterations = found.x, total(found.x), int(found.nit)
    for _ in range(max_iter):  # Newton polish: the BFGS result to full precision
        g = gradient(theta)
        H = curvature(theta)
        try:
            step = np.linalg.solve(-H, g)
        except np.linalg.LinAlgError:
            break
        # the gain this step promises, g' (-H)^-1 g / 2: once it is below the log likelihood's rounding error the
        # numerical derivatives' noise is all that is left to chase, so this step is the last
        last = 0.5 * float(g @ step) < _ROUNDING * (1 + abs(ll))
        t = 1.0
        while t > 1e-6:
            new = theta + t * step
            new_ll = total(new)
            if new_ll >= ll - 1e-12 * abs(ll):
                break
            t /= 2
        else:
            break
        change, theta, ll = new_ll - ll, new, new_ll
        iterations += 1
        if last or (np.max(np.abs(t * step)) < tol * (1 + np.max(np.abs(theta))) and abs(change) < tol * (1 + abs(ll))):
            break
    if not np.isfinite(ll) or ll <= -1e299:
        raise SpecificationError("maximum likelihood failed: the likelihood is not finite at any point tried")
    return theta, ll, iterations


def covariance(kind: Any, loglike: Callable[[np.ndarray], np.ndarray], theta: np.ndarray, w: np.ndarray,
               groups: list[np.ndarray], frequency: bool = False, units: np.ndarray | None = None,
               score: Callable[[np.ndarray], np.ndarray] | None = None) -> np.ndarray:
    """``classic``: inverse of minus the Hessian; ``white``: the sandwich; ``opg``: the inverse of the scores' outer
    product (BHHH, as NLOGIT reports); ``Cluster(...)``: scores summed by group.
    With ``frequency`` weights the sandwich's meat is the replicated observations' sum of w s s' (as in
    ``estimation.ml``); otherwise (sampling weights, or none) that of the weighted scores, (w s)(w s)'. Clustered
    covariances sum the rows' w s by group under either kind. ``units`` (each row's entity, for a likelihood whose
    independent contributions are entities, not rows): the scores are summed by entity first, so opg and white are
    those of the entities' scores, white being clustered by entity. With an analytic ``score`` (each row's), the
    Hessian is its numerical derivative: a likelihood built from differences of large log-gamma terms keeps rounding
    errors near 1e-13 that a second difference with small steps magnifies (the panel Poisson's standard errors moved
    at 1e-6, the panel negative binomial's at 2e-5), where their scores are accurate."""
    if score is not None:
        H = jacobian(lambda t: (w[:, None] * score(t)).sum(axis=0), theta)
        H = (H + H.T) / 2
    else:
        H = hessian(lambda t: float(np.sum(w * loglike(t))), theta)
    try:
        inv_info = np.linalg.inv(-H)
    except np.linalg.LinAlgError:
        raise SpecificationError("the information matrix is singular (perfect prediction, or collinear regressors?)") from None
    if kind == "classic":
        return inv_info
    S = w[:, None] * score(theta) if score is not None else jacobian(lambda t: w * loglike(t), theta)  # (n, p)
    if units is not None:
        summed = np.zeros((int(units.max()) + 1, S.shape[1]))
        np.add.at(summed, units, S)
        S, w = summed, np.ones(len(summed))
    if kind == "opg":
        from .ml import score_outer

        try:
            return np.linalg.inv(score_outer(S, w if frequency else None))
        except np.linalg.LinAlgError:
            raise SpecificationError("the scores' outer product is singular (collinear regressors?)") from None
    if kind == "white":
        from .ml import score_outer

        return inv_info @ score_outer(S, w if frequency else None) @ inv_info
    if isinstance(kind, Cluster):
        if len(groups) != 1:
            raise SpecificationError("these models cluster in one dimension: Cluster('g'), not two-way")
        codes = pd.factorize(groups[0])[0]
        G = codes.max() + 1
        sums = np.zeros((G, S.shape[1]))
        np.add.at(sums, codes, S)
        return G / (G - 1) * inv_info @ (sums.T @ sums) @ inv_info
    raise SpecificationError(f"these models take cov='classic', 'white', 'opg' or Cluster(...), not {kind!r}")


def _reported(model: _Model, theta: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = model.report(theta)
    J = jacobian(model.report, theta)  # delta method: the reported scale's covariance
    return values, J @ cov @ J.T


# -- estimation ------------------------------------------------------------------------------------------------------

def _second_design(eq: Equation, rhs: str, data: Dataset, span: Any, where: Any, weights: Any, missing: str) -> Any:
    from .design import linear_design
    from .equation import Equation as Eq

    return linear_design(Eq(f"{eq.lhs} ~ {rhs}" if rhs.strip() else f"{eq.lhs} ~ 1"), data, span, where, weights, missing)


def estimate(method: Any, eq: Equation, data: Dataset, span: Any, where: Any, weights: Any, missing: str) -> FittedEquation:
    from . import criteria
    from .design import cov_groups, linear_design, provenance
    from .fitted import FittedEquation
    from .ml import check_weight_kind, weighted_criteria
    from .params import point

    check_weight_kind(method)
    family = eq.family
    if eq.form != "linear":
        raise SpecificationError(f"{type(family).__name__} equations are linear in their coefficients: y ~ x1 + x2")
    if eq.fixed_effects:
        raise SpecificationError("fe() terms are not taken by these models (the incidental-parameters problem): use C() "
                                 "dummies for a few groups")
    if method.cov == "hac":
        raise SpecificationError("these models take cov='classic', 'white', 'opg' or Cluster(...)")
    d = linear_design(eq, data, span, where, weights, missing, cov=method.cov)
    y, X, names, index = d.y, d.X, list(d.names), d.index
    Z = z_names = None
    if isinstance(family, ZeroInflatedPoisson):
        dz = _second_design(eq, family.inflate, data, span, where, weights, missing)
        common = index.intersection(dz.index)
        rows, zrows = index.get_indexer(common), dz.index.get_indexer(common)
        y, X, index = y[rows], X[rows], common
        Z, z_names = dz.X[zrows], list(dz.names)
        d_w = d.w[rows] if d.w is not None else None
    else:
        d_w = d.w
    units = offset = None
    panel_notes: list[str] = []
    if isinstance(family, (PanelPoisson, PanelNegativeBinomial)):
        y, X, names, index, units, offset, panel_notes = _panel_sample(family, eq, data, y, X, names, index, d_w)
    w = d_w if d_w is not None else np.ones(len(y))
    model = build(family, y, X, names, Z, z_names, units, offset)
    theta, ll, iterations = maximise(model.loglike, model.start, w, method.max_iter, method.tol,
                                     model.score if model.score_in_fit else None)
    frequency = d_w is not None and getattr(method, "weight_kind", "sampling") == "frequency"
    cov_internal = covariance(method.cov, model.loglike, theta, w, cov_groups(method.cov, data, index), frequency, units,
                              model.score)
    values, cov = _reported(model, theta, cov_internal)
    if isinstance(family, PanelPoisson) and family.effects == "fixed":
        ll0 = float(np.sum(_panel_poisson(y, np.zeros((len(y), 0)), [], units, "fixed", offset).loglike(np.zeros(0))))
        null_k = 0
    elif isinstance(family, PanelNegativeBinomial) and family.effects == "fixed":
        null = _panel_negbin(y, np.ones((len(y), 1)), ["const"], units, "fixed", offset)
        _, ll0, _ = maximise(null.loglike, null.start, w, method.max_iter, method.tol)
        null_k = 1
    else:
        null = _null_model(family, y, units, offset)
        _, ll0, _ = maximise(null.loglike, null.start, w, method.max_iter, method.tol, null.score if null.score_in_fit else None)
        null_k = len(null.start)
    n, p = len(y), len(theta)
    lr = 2 * (ll - ll0)
    fitted = model.fitted(theta) if model.fitted is not None else model.response(theta, model.inputs)
    if isinstance(family, Multinomial):
        resid = (y != fitted).astype(float)  # 1 where the most likely outcome is not the one observed
    else:
        resid = y - fitted
    stats = {"nobs": float(n), "k": float(p), "loglike": float(ll), "ll_null": float(ll0), "pseudo_r2": float(1 - ll / ll0),
             "lr": float(lr), "lr_pvalue": float(sps.chi2.sf(lr, p - null_k)), "aic": criteria.aic(ll, p),
             "bic": criteria.bic(ll, p, n), "hq": criteria.hq(ll, p, n), "iterations": float(iterations)}
    weighted_criteria(stats, method, d_w)
    notes = [*_notes(family, model, theta), *panel_notes]
    if units is not None:
        stats["entities"] = float(units.max() + 1)
    return FittedEquation(
        equation=eq, params=point(model.names, values, cov), method=method,
        resid=pd.Series(resid, index=index, name="resid"), fitted=pd.Series(fitted, index=index, name="fitted"),
        # the design the model was estimated on: for ordered models the cut points take the constant's place, so a
        # default formula (y ~ x, with its implicit constant) keeps the slopes' columns only, and predict() rebuilds those
        stats=stats, provenance=provenance(eq, method, data, index, d.dropped),
        design=pd.DataFrame(model.inputs["X"], index=index, columns=model.input_names["X"]),
        weights=weights,
        extra={"converged": True, "notes": notes,
               "limited": {"theta": theta, "cov": cov_internal, "y": y, "Z": Z, "z_names": z_names, "categories": model.categories,
                           **({"groups": units, "offset": offset} if units is not None else {})}})


def _exposure(family: Any, eq: Equation, data: Dataset) -> pd.Series | None:
    """The log of a panel Poisson's exposure on every row of ``data`` (missing where it is missing or not positive),
    or None without one."""
    from ..expr import evaluate
    from .equation import Equation as Eq

    text = getattr(family, "exposure", "") or ""
    if not text.strip():
        return None
    terms = [t for t in Eq(f"{eq.lhs} ~ {text}").terms if t.label != "const"]
    if len(terms) != 1:
        raise SpecificationError(f"exposure is one variable or expression, not {text!r}")
    values = pd.Series(np.asarray(evaluate(terms[0].expr, data.lagged), float), index=data.frame.index)
    return np.log(values.where(values > 0))


def _panel_sample(family: PanelPoisson | PanelNegativeBinomial, eq: Equation, data: Dataset, y: np.ndarray, X: np.ndarray, names: list[str],
                  index: pd.Index, weights: np.ndarray | None
                  ) -> tuple[np.ndarray, np.ndarray, list[str], pd.Index, np.ndarray, np.ndarray | None, list[str]]:
    """The rows a panel count model is estimated on and each one's entity (0, 1, ...). With fixed effects, entities
    with one row or with every count zero add nothing to the conditional likelihood and are left out; the Poisson's
    constant goes too, and a regressor that does not vary within any entity cannot be estimated and is refused (the
    negative binomial of Hausman, Hall and Griliches keeps both)."""
    what = "panel Poisson" if isinstance(family, PanelPoisson) else "panel negative binomial"
    if getattr(data, "kind", None) != "panel" or not isinstance(index, pd.MultiIndex):
        raise SpecificationError(f"the {what} needs a panel dataset (an entity axis and a time axis)")
    if weights is not None:
        raise SpecificationError(f"the {what} takes no weights")
    notes: list[str] = []
    exposure = _exposure(family, eq, data)
    offset = None
    if exposure is not None:
        offset = exposure.reindex(index).to_numpy(float)
        known = np.isfinite(offset)
        if not known.all():
            notes.append(f"{int(np.sum(~known))} observations without a positive {family.exposure} are left out.")
            y, X, index, offset = y[known], X[known], index[known], offset[known]
    codes = pd.factorize(index.get_level_values(0))[0]
    if family.effects == "fixed":
        size = np.bincount(codes)
        total = np.bincount(codes, weights=y)
        keep = (size[codes] > 1) & (total[codes] > 0)
        dropped = int(np.sum((size == 1) | (total == 0)))
        if dropped:
            notes.append(f"{dropped} entities with a single observation or only zero counts add nothing to the "
                         f"conditional likelihood and are left out ({int(np.sum(~keep))} observations).")
        y, X, index, codes = y[keep], X[keep], index[keep], pd.factorize(codes[keep])[0]
        offset = offset[keep] if offset is not None else None
        if not len(y):
            raise SpecificationError("no entity has more than one observation and a count above zero")
    if isinstance(family, PanelNegativeBinomial):
        notes.insert(0, {"fixed": "Negative binomial with fixed effects on the dispersion (Hausman, Hall and "
                                  "Griliches): conditional on each entity's total; the constant and regressors that do not "
                                  "vary within an entity stay; the fitted values are E[y | the entity's total].",
                         "random": "Negative binomial with random effects on the dispersion (Hausman, Hall and "
                                   "Griliches): 1 / (1 + delta) ~ Beta(r, s); the fitted values are E[y] = exp(x b) s / "
                                   "(r - 1)."}[family.effects])
    elif family.effects == "fixed":
        G = codes.max() + 1
        means = np.zeros((G, X.shape[1]))
        np.add.at(means, codes, X)
        means /= np.bincount(codes)[:, None]
        varies = np.any(np.abs(X - means[codes]) > 1e-12 * (1 + np.abs(X)), axis=0)
        fixed = [n for n, v in zip(names, varies) if not v and n != "const"]
        if fixed:
            raise SpecificationError(f"with fixed effects a regressor that does not vary within an entity cannot be "
                                     f"estimated (the entity's effect absorbs it): {', '.join(fixed)}")
        X, names = X[:, varies], [n for n, v in zip(names, varies) if v]
        notes.insert(0, "Poisson with fixed effects (conditional likelihood): no constant, the entities' effects take "
                        "its place; the fitted values are E[y | the entity's total].")
    else:
        notes.insert(0, "Poisson with gamma random effects: Var(u) = alpha; alpha = 0 is the pooled Poisson; "
                        "the fitted values are E[y] = exp(x b).")
    if offset is not None:
        notes.append(f"Exposure: log({family.exposure}) enters the index with coefficient 1.")
    return y, X, names, index, codes, offset, notes


def _null_model(family: Any, y: np.ndarray, groups: np.ndarray | None = None, offset: np.ndarray | None = None) -> _Model:
    one = np.ones((len(y), 1))
    if isinstance(family, (PanelPoisson, PanelNegativeBinomial)):
        return build(family, y, one, ["const"], groups=groups, offset=offset)
    if isinstance(family, ZeroInflatedPoisson):
        return build(family, y, one, ["const"], one, ["const"])
    return build(family, y, one, ["const"])


def _notes(family: Any, model: _Model, theta: np.ndarray) -> list[str]:
    if isinstance(family, NegativeBinomial):
        return [{"nb2": "Negative binomial (NB2): Var(y) = mu + alpha mu^2; alpha = 0 is the Poisson.",
                 "nb1": "Negative binomial (NB1): Var(y) = mu (1 + alpha); alpha = 0 is the Poisson.",
                 "nbp": "Negative binomial (NBP): Var(y) = mu + alpha mu^P; P = 2 is NB2, P = 1 is NB1."}[family.form]]
    if isinstance(family, ZeroInflatedPoisson):
        return ["Zero-inflated Poisson: the inflate terms give the log odds of a structural zero."]
    if isinstance(family, ORDERED):
        return [f"Outcomes {', '.join(map(_label, model.categories))}: P(y <= j) = F(cut_j - x b); no constant, the cut points take its place."]
    if isinstance(family, Multinomial):
        return [f"Outcomes {', '.join(map(_label, model.categories))}; coefficients against the base outcome "
                f"{_label(model.categories[0] if family.base is None else family.base)}."]
    if isinstance(family, Tobit):
        limits = [f"left at {family.left:g}" for _ in [0] if family.left is not None] + [f"right at {family.right:g}" for _ in [0] if family.right is not None]
        return [f"Tobit: censored {' and '.join(limits) or 'nowhere'}; fitted values are E[y], censored as observed."]
    return []


def _rebuild(fit: FittedEquation) -> tuple[_Model, np.ndarray, np.ndarray]:
    info = fit.extra["limited"]
    X = fit.design.to_numpy(float)
    model = build(fit.equation.family, np.asarray(info["y"], float), X, list(fit.design.columns), info["Z"], info["z_names"],
                  info.get("groups"), info.get("offset"))
    return model, np.asarray(info["theta"], float), np.asarray(info["cov"], float)


# -- prediction ------------------------------------------------------------------------------------------------------

def _inputs(fit: FittedEquation, data: Dataset) -> tuple[dict[str, np.ndarray], pd.Index]:
    """The regressors (and inflate terms) of the fit evaluated on ``data``, on the rows where all are known."""
    from ..expr import evaluate

    def columns(eq: Any, names: Sequence[str]) -> pd.DataFrame:
        exprs = {t.label: t.expr for t in eq.terms}
        out = {}
        for n in names:
            out[n] = pd.Series(1.0, index=data.frame.index) if n == "const" else pd.Series(
                np.asarray(evaluate(exprs[n], data.lagged), float), index=data.frame.index)
        return pd.DataFrame(out)

    frames = {"X": columns(fit.equation, list(fit.design.columns))}
    info = fit.extra["limited"]
    if info.get("z_names"):
        from .equation import Equation as Eq

        family = fit.equation.family
        frames["Z"] = columns(Eq(f"{fit.equation.lhs} ~ {family.inflate or '1'}"), info["z_names"])
    exposure = _exposure(fit.equation.family, fit.equation, data)
    if exposure is not None:
        frames["offset"] = exposure.to_frame()
    ok = np.logical_and.reduce([f.notna().all(axis=1).to_numpy() for f in frames.values()])
    index = data.frame.index[ok]
    out = {k: f.to_numpy(float)[ok] for k, f in frames.items()}
    if "offset" in out:
        out["offset"] = out["offset"][:, 0]
    return out, index


def predict(fit: FittedEquation, data: Dataset, span: Any, kind: str) -> pd.Series | pd.DataFrame:
    """E[y] (counts, Tobit), the probabilities of each outcome (ordered, multinomial: a table), or the linear index."""
    _refuse_fixed_effects(fit, "predictions")
    model, theta, _ = _rebuild(fit)
    inputs, index = _inputs(fit, data)
    mask = pd.Series(np.asarray(data.sample_mask(span)), index=data.frame.index).reindex(index).to_numpy(bool)
    k = inputs["X"].shape[1]
    if kind == "index":
        if isinstance(fit.equation.family, Multinomial):
            raise SpecificationError("a multinomial model has one index per outcome: use kind='response' for the probabilities")
        return pd.Series(inputs["X"] @ theta[:k], index=index, name="predicted")[mask]
    out = model.response(theta, inputs)
    if out.ndim == 2:
        return pd.DataFrame(out, index=index, columns=[f"P({_label(c)})" for c in model.categories])[mask]
    return pd.Series(out, index=index, name="predicted")[mask]


def _refuse_fixed_effects(fit: FittedEquation, what: str) -> None:
    family = fit.equation.family
    if isinstance(family, PanelPoisson) and family.effects == "fixed":
        raise SpecificationError(f"{what} need each entity's effect, which a fixed-effects Poisson conditions out: the "
                                 "coefficients are themselves the effects on log E[y] (exp(b) - 1 the proportional change)")
    if isinstance(family, PanelNegativeBinomial) and family.effects == "fixed":
        raise SpecificationError(f"{what} need each entity's dispersion, which this fixed-effects negative binomial "
                                 "conditions out")


# -- marginal effects ------------------------------------------------------------------------------------------------

# The calculation is in estimation.margins (effects at chosen values, discrete changes, interactions, linear
# equations and predictive margins too); the name stays importable from here.
from .margins import marginal_effects  # noqa: F401


# -- Heckman's sample selection --------------------------------------------------------------------------------------

@positional(1)  # Heckman("inlf ~ educ + kids")
@dataclass(frozen=True)
class Heckman:
    """Heckman's sample-selection model, for an outcome observed only where ``selection`` is 1.

    The outcome equation allows for the selection's correlation with the outcome. ``twostep``: a probit of the
    selection, then least squares with the inverse Mills ratio (lambda), with Heckman's corrected covariance;
    ``ml``: full maximum likelihood (rho and sigma estimated).

    Least squares on the selected observations alone is biased when the unobservables that decide selection
    also move the outcome (rho not zero, e.g. wage offers seen only for those who work). The correction rests on
    joint normality of the two errors; it is credible only with an exclusion restriction, a variable in the
    selection equation that is not in the outcome equation. Without one, identification comes from the probit's
    nonlinearity alone, lambda is nearly collinear with the regressors and the estimates are fragile. The
    coefficient on lambda (rho times sigma) measures the selection: a significant one says the uncorrected
    regression would be biased. The outcome coefficients describe the whole population, not only the selected.
    Maximum likelihood is more efficient if normality holds; the two-step is simpler and a useful check. Its
    standard errors are from the inverse Hessian by default; ``cov="opg"`` gives the outer product of the scores
    (BHHH), which NLOGIT reports, and ``cov="white"`` the sandwich. The three agree in large samples if the model is
    right, but can differ a lot in samples of a few hundred (on Mroz's data, rho's by a factor of two).
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        from pymetrix import Dataset, Equation, Heckman

        mroz = Dataset.example("mroz")                           # wages are observed only for the 428 women who worked (inlf = 1)
        eq = Equation("lwage ~ educ + exper")
        fit = eq.fit(mroz, method=Heckman("inlf ~ educ + exper + kidslt6 + nwifeinc"))
        print(fit.summary())                                     # lambda (rho times sigma) measures the selection; kidslt6 and nwifeinc are excluded from the wage equation
        print(eq.fit(mroz, method=Heckman("inlf ~ educ + exper + kidslt6 + nwifeinc", estimator="ml")).summary())  # rho and sigma by maximum likelihood
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("coef, std err, z", ("the outcome equation, for the whole population; two-step standard errors are Heckman's "
                              "corrected ones, ml's from the inverse Hessian (or white, or opg)")),
        ("select: ...", ("the probit of the selection equation: effects on the index of being observed, not on the "
                         "outcome")),
        ("lambda", ("two-step: the coefficient on the inverse Mills ratio, rho times sigma; significant means least "
                    "squares on the selected sample is biased")),
        ("rho, sigma", ("ml: the errors' correlation and the outcome error's standard deviation, with standard "
                        "errors; the two-step note gives them as point values")),
        ("Sample", "the selected observations of the outcome equation; the note gives the total used by the probit"),
        ("fit.stats", "rho, sigma, lambda, nobs (every observation) and nobs_selected"),
    )

    label: ClassVar[str] = "Heckman selection"
    topics: ClassVar[tuple[str, ...]] = ("maximum-likelihood",)
    references: ClassVar[tuple[str, ...]] = (
        "Heckman, J. J. (1979). Sample selection bias as a specification error. Econometrica 47(1), 153-161. doi:10.2307/1912352",
    )
    kind: ClassVar[str] = "heckman"

    selection: Annotated[str, Widget("text", help="the selection equation: a 0/1 variable on its regressors, e.g. inlf ~ educ + kids")] = ""
    estimator: Annotated[Literal["twostep", "ml"], Widget("choice", help="two-step (probit, then least squares with lambda) or maximum likelihood")] = "twostep"
    cov: Annotated[str | Cluster, Widget("", help="ml: classic (inverse Hessian), white (sandwich) or opg (outer "
                                         "product of the scores, BHHH, as NLOGIT reports); the two-step uses "
                                         "Heckman's corrected covariance")] = "classic"
    max_iter: Annotated[int, Widget("", min=1, max=10000, advanced=True,
                                    help="maximum likelihood only: Newton steps after the quasi-Newton search, which may take 20 times as many")] = 100
    tol: Annotated[float, Widget("", min=1e-14, max=1e-2, advanced=True,
                                 help="maximum likelihood only: relative change in the estimates and likelihood that stops it")] = 1e-10

    def estimate(self, eq: Equation, data: Dataset, *, span: Any = None, where: Any = None, weights: Any = None,
                 missing: str = "drop") -> FittedEquation:
        return _heckman(self, eq, data, span, where, weights, missing)


def _heckman(m: Heckman, eq: Equation, data: Dataset, span: Any, where: Any, weights: Any, missing: str) -> FittedEquation:
    from . import criteria
    from .design import linear_design, provenance
    from .equation import Equation as Eq
    from .families import Gaussian
    from .fitted import FittedEquation
    from .ml import _newton, _score_hessian
    from .params import point

    if not isinstance(eq.family, Gaussian) or eq.form != "linear":
        raise SpecificationError("Heckman's outcome equation is a linear regression: y ~ x1 + x2")
    if weights:
        raise SpecificationError("Heckman selection does not take weights")
    if not m.selection or "~" not in m.selection:
        raise SpecificationError("give the selection equation: Heckman(selection='inlf ~ educ + kids')")
    if m.estimator not in ("twostep", "ml"):
        raise SpecificationError("estimator='twostep' or 'ml'")
    sel_eq = Eq(m.selection)
    ds = linear_design(sel_eq, data, span, where, None, missing)
    s = ds.y
    if not np.isin(s, (0.0, 1.0)).all():
        raise SpecificationError(f"the selection variable {sel_eq.lhs} must be 0 or 1")
    Zall, z_names = ds.X, list(ds.names)
    gamma, _, _ = _newton(Probit(), s, Zall, np.ones(len(s)), 100, 1e-10)
    _, h = _score_hessian(Probit(), s, Zall @ gamma)
    V_gamma = np.linalg.inv(-(Zall * h[:, None]).T @ Zall)
    do = linear_design(eq, data, span, where, None, "drop")  # rows where the outcome and its regressors are known
    selected = ds.index[s == 1]
    common = selected.intersection(do.index)
    if len(common) < len(selected):
        raise SpecificationError(f"{len(selected) - len(common)} selected observations lack the outcome or a regressor")
    rows, zrows = do.index.get_indexer(common), ds.index.get_indexer(common)
    y, X, x_names = do.y[rows], do.X[rows], list(do.names)
    Z = Zall[zrows]
    zg = Z @ gamma
    lam = np.exp(sps.norm.logpdf(zg) - log_ndtr(zg))  # inverse Mills ratio
    delta = lam * (lam + zg)
    Xs = np.column_stack([X, lam])
    XtX_inv = np.linalg.inv(Xs.T @ Xs)
    b = XtX_inv @ Xs.T @ y
    e = y - Xs @ b
    n_sel = len(y)
    b_lam = b[-1]
    sigma2 = e @ e / n_sel + b_lam**2 * delta.mean()
    rho = float(np.clip(b_lam / np.sqrt(sigma2), -1, 1))
    names = x_names + ["lambda"] + [f"select: {n}" for n in z_names]
    if m.estimator == "twostep":
        F = (Xs * delta[:, None]).T @ Z
        Q = rho**2 * F @ V_gamma @ F.T
        V_b = sigma2 * XtX_inv @ ((Xs * (1 - rho**2 * delta)[:, None]).T @ Xs + Q) @ XtX_inv
        values = np.r_[b, gamma]
        cov = np.zeros((len(values), len(values)))
        cov[: len(b), : len(b)] = V_b
        cov[len(b):, len(b):] = V_gamma
        fitted = X @ b[:-1]
        stats = {"nobs": float(len(s)), "nobs_selected": float(n_sel), "k": float(len(values)), "rho": rho,
                 "sigma": float(np.sqrt(sigma2)), "lambda": float(b_lam)}
        notes = [f"Heckman two-step: probit of {sel_eq.lhs} on all {len(s)} observations, then least squares with the inverse "
                 f"Mills ratio on the {n_sel} selected; rho {rho:.4f}, sigma {np.sqrt(sigma2):.4f} (Heckman's corrected covariance)."]
        extra = {"notes": notes, "converged": True}
        loglike = None
    else:
        sel_obs = s == 1
        y_all = np.zeros(len(s))
        X_all = np.zeros((len(s), X.shape[1]))
        y_all[zrows], X_all[zrows] = y, X
        k, q = X.shape[1], Zall.shape[1]

        def ll(t: np.ndarray) -> np.ndarray:
            beta, g, r, sg = t[:k], t[k:k + q], np.tanh(t[k + q]), np.exp(t[k + q + 1])
            zgam = Zall @ g
            u = (y_all - X_all @ beta) / sg
            on = log_ndtr((zgam + r * u) / np.sqrt(1 - r**2)) + sps.norm.logpdf(u) - np.log(sg)
            return np.where(sel_obs, on, log_ndtr(-zgam))

        start = np.r_[b[:-1], gamma, np.arctanh(np.clip(rho, -0.95, 0.95)), 0.5 * np.log(sigma2)]
        w = np.ones(len(s))
        theta, loglike, iterations = maximise(ll, start, w, m.max_iter, m.tol)
        if m.cov not in ("classic", "white", "opg"):
            raise SpecificationError("Heckman's maximum likelihood takes cov='classic', 'white' or 'opg'")
        cov_internal = covariance(m.cov, ll, theta, w, [])

        def report(t: np.ndarray) -> np.ndarray:
            return np.r_[t[:k + q], np.tanh(t[k + q]), np.exp(t[k + q + 1])]

        values = report(theta)
        Jr = jacobian(report, theta)
        cov = Jr @ cov_internal @ Jr.T
        r_hat, s_hat = values[k + q], values[k + q + 1]
        lam_coef = r_hat * s_hat
        names = x_names + [f"select: {n}" for n in z_names] + ["rho", "sigma"]
        fitted = X @ values[:k]
        p = len(values)
        stats = {"nobs": float(len(s)), "nobs_selected": float(n_sel), "k": float(p), "loglike": float(loglike), "rho": float(r_hat),
                 "sigma": float(s_hat), "lambda": float(lam_coef), "aic": criteria.aic(loglike, p),
                 "bic": criteria.bic(loglike, p, len(s)), "hq": criteria.hq(loglike, p, len(s)), "iterations": float(iterations)}
        notes = [f"Heckman by maximum likelihood: {n_sel} of {len(s)} observations selected; lambda = rho sigma = {lam_coef:.4f}."]
        extra = {"notes": notes, "converged": True}
    return FittedEquation(
        equation=eq, params=point(names, values, cov), method=m,
        resid=pd.Series(y - fitted, index=common, name="resid"), fitted=pd.Series(fitted, index=common, name="fitted"),
        stats=stats, provenance=provenance(eq, m, data, common, int(len(ds.index) - len(common))),
        design=pd.DataFrame(X, index=common, columns=x_names), extra=extra)


from ..plugins import register  # noqa: E402 - after the class it registers

register("methods", Heckman)
