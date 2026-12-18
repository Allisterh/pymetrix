"""Bayesian regressions with ARMA(p, q) errors, and AR and ARMA models, by MCMC:
``Equation("y ~ x", errors=ARMA(1, 1)).fit(data, method=Bayes(...))``.

    Equation("dy ~ 1", errors=ARMA(2, 1)).fit(data, method=Bayes(draws=2000, chains=4))   # an ARMA(2, 1) with a mean
    Equation("c ~ y", errors="arma(1,1)").fit(data, method=Bayes(prior={"y": Normal(0.6, 0.1), "ar[1]": Uniform(0, 1)}))
    fit.forecast(data, ("2025Q1", "2026Q4"), dynamic=True)   # posterior predictive: mean, sd, quantiles
    fit.fan_chart(data, ("2025Q1", "2026Q4")); fit.predictive_checks()

y_t = x_t' beta + u_t, phi(L) u_t = theta(L) e_t, e_t ~ N(0, sigma^2). **Likelihood**: exact Gaussian, the errors started
at their stationary distribution, by the Kalman filter (``innovations``: the exact filter until its gain has
converged, then the steady-state recursion, which is the filter from there on to machine precision);
``Bayes(likelihood="conditional")`` with AR errors alone conditions on the first p observations instead.

**Parameters and priors.** The AR and MA polynomials are sampled through their partial autocorrelations r_j in (-1, 1)
(Jones 1980; Monahan 1984): any r in (-1, 1)^p gives a stationary AR polynomial by the Durbin-Levinson recursion, and
the MA's give an invertible one, so every draw is stationary and invertible. The priors on ``ar[j]`` and ``ma[j]`` are
on these partial autocorrelations (for an AR(1) or MA(1) the coefficient itself): flat on (-1, 1) by default, or
``Uniform(low, high)`` inside it, ``Normal`` (truncated to it) or ``Beta`` (on (1 + r) / 2). The regression
coefficients' priors are ``Normal`` or flat, the error variance's inverse gamma (``InvGamma1`` on sigma, ``InvGamma`` on
sigma2) or 1/sigma^2.

**Sampler.** Metropolis within Gibbs. The partial autocorrelations, as z = atanh(r), by adaptive random-walk Metropolis
(Haario, Saksman and Tamminen 2001): the proposal's covariance is the draws' own during the burn-in, its scale tuned
towards an acceptance rate of 0.234 (0.44 for one parameter), then frozen. Given them, the filter makes the model a
regression with known error covariance: the coefficients are drawn from their normal conditional posterior (GLS on the
filtered data) and the variance from its inverse gamma, both exactly. Each chain starts near the posterior mode
(concentrated on the ARMA parameters) and has its own random stream; R-hat, ESS and MCSE as for every Bayesian equation.

With ``likelihood="conditional"`` (AR errors), every step is exact: the AR coefficients given the regression's errors
are normal (their priors on the coefficients themselves, ``Normal`` or flat; nonstationary draws are refused and drawn
again), the regression coefficients given the AR are normal on the quasi-differenced data, the variance inverse gamma.
For an AR(p) without regressors and flat priors, this is the textbook normal-inverse-gamma posterior.

**Posterior predictive.** ``posterior_predictive(data, span)`` draws future paths, each from a posterior draw: the
error process's state at the start of the span from the Kalman filter given that draw's parameters and the data before
it, then new shocks; the regressors over the span come from the data. ``forecast(..., dynamic=True)`` summarises them
(mean, sd, quantiles: density forecasts), ``fan_chart`` draws them, and ``predictive_checks`` compares statistics of
the data (mean, sd, autocorrelations, extremes) with those of replicated samples (posterior predictive p-values).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy.linalg import solve_discrete_lyapunov

from pymetrix._lazy import signal

from .._lineage import records_forecast
from .._api import complement, renamed_arguments
from .._random import generator as make_rng, seed_sequence
from ..errors import SpecificationError
from ..output import Table
from .bayes_equation import FittedBayesEquation, _chain_diagnostics, _ig_shape_scale
from .params import point

if TYPE_CHECKING:
    from ..data import Dataset

__all__ = ["FittedBayesARMA", "estimate", "innovations", "pacf_to_ar", "parse_errors"]

_LOG2PI = float(np.log(2 * np.pi))


def parse_errors(text: str) -> Any:
    """``"arma(1,1)"``, ``"ar(2)"`` or ``"ma(1)"`` as an ``ARMA``."""
    import re

    from .timeseries import ARMA

    m = re.fullmatch(r"\s*(arma|ar|ma)\s*\(\s*(\d+)\s*(?:,\s*(\d+)\s*)?\)\s*", str(text).lower())
    if not m or (m.group(1) == "arma") != (m.group(3) is not None):
        raise SpecificationError(f"errors are 'arma(p, q)', 'ar(p)' or 'ma(q)' (or ARMA(...)), not {text!r}")
    kind, a, b = m.group(1), int(m.group(2)), int(m.group(3) or 0)
    return ARMA(a, b) if kind == "arma" else ARMA(ar=a) if kind == "ar" else ARMA(ma=a)


def pacf_to_ar(r: np.ndarray) -> np.ndarray:
    """The AR coefficients phi (y_t = sum phi_j y_(t-j) + e_t) whose partial autocorrelations are ``r`` (each in
    (-1, 1)), by the Durbin-Levinson recursion: a stationary polynomial for every such r."""
    phi = np.zeros(0)
    for k, rk in enumerate(np.asarray(r, float)):
        phi = np.r_[phi - rk * phi[::-1], rk] if k else np.array([rk])
    return phi


def ar_to_pacf(phi: np.ndarray) -> np.ndarray:
    """The inverse of ``pacf_to_ar`` (stationary phi)."""
    phi = np.asarray(phi, float).copy()
    p = len(phi)
    r = np.zeros(p)
    for k in range(p - 1, -1, -1):
        rk = phi[k]
        r[k] = rk
        if k:
            phi = (phi[:k] + rk * phi[:k][::-1]) / (1 - rk * rk)
    return r


def _polynomials(r: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    """(phi, theta) from the partial autocorrelations: theta_j are the MA coefficients of 1 + sum theta_j L^j, invertible
    (theta = -pacf_to_ar(-r_ma), so an MA(1)'s theta is its r)."""
    return pacf_to_ar(r[:p]), -pacf_to_ar(-r[p:])


def _system(phi: np.ndarray, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The ARMA's state space (Harvey's form): transition T, shock loading R and the state's stationary covariance
    (in units of sigma^2)."""
    p, q = len(phi), len(theta)
    r = max(p, q + 1)
    T = np.zeros((r, r))
    T[:p, 0] = phi
    T[:-1, 1:] += np.eye(r - 1)
    R = np.zeros(r)
    R[0] = 1.0
    R[1:q + 1] = theta
    return T, R, solve_discrete_lyapunov(T, np.outer(R, R))


def innovations(W: np.ndarray, phi: np.ndarray, theta: np.ndarray, tol: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    """The Kalman filter's one-step prediction errors of each column of ``W`` (n, m) as ARMA(phi, theta) errors, and
    their variances F (n,) in units of sigma^2 (the same for every column: they do not depend on the data). The exact
    filter runs until F is within ``tol`` of 1; from there the state is known and the filter is the recursion
    v_t = w_t - sum phi_j w_(t-j) - sum theta_j v_(t-j)."""
    W = np.asarray(W, float)
    vector = W.ndim == 1
    W = W[:, None] if vector else W
    n, m = W.shape
    p, q = len(phi), len(theta)
    T, R, P = _system(phi, theta)
    r = len(R)
    Q = np.outer(R, R)
    a = np.zeros((r, m))
    V = np.empty((n, m))
    F = np.ones(n)
    t = 0
    while t < n:
        f = P[0, 0]
        F[t] = f
        v = W[t] - a[0]
        V[t] = v
        K = (T @ P[:, 0]) / f
        a = T @ a + np.outer(K, v)
        P = T @ P @ T.T + Q - np.outer(K, K) * f
        t += 1
        if t >= r and abs(P[0, 0] - 1) < tol:
            break
    if t < n:
        b, den = np.r_[1.0, -phi], np.r_[1.0, theta]
        zi = np.column_stack([signal.lfiltic(b, den, V[t - 1::-1, j][:q], W[t - 1::-1, j][:p]) for j in range(m)])
        V[t:] = signal.lfilter(b, den, W[t:], axis=0, zi=zi)[0]
    return (V[:, 0], F) if vector else (V, F)


def _loglike(v: np.ndarray, F: np.ndarray, s2: float) -> float:
    return float(-0.5 * (len(v) * (_LOG2PI + np.log(s2)) + np.sum(np.log(F)) + np.sum(v * v / F) / s2))


# --- priors -------------------------------------------------------------------------------------------------------------


def _pacf_logprior(prior: Any, r: float) -> float:
    from .priors import Beta

    if prior is None:
        return 0.0
    x = (1 + r) / 2 if isinstance(prior, Beta) else r
    lo, hi = prior.support
    if not lo < x < hi:
        return -np.inf
    return float(prior.logpdf(x))


def _check_pacf_prior(name: str, prior: Any) -> None:
    from .priors import Beta, Normal, Uniform

    if prior is None:
        return
    if isinstance(prior, Uniform):
        if not -1 <= prior.low < prior.high <= 1:
            raise SpecificationError(f"the prior on {name} is on its partial autocorrelation: Uniform(low, high) within (-1, 1)")
        return
    if not isinstance(prior, (Normal, Beta)):
        raise SpecificationError(f"the prior on {name} (a partial autocorrelation in (-1, 1)) is Uniform, Normal (truncated) "
                                 f"or Beta (on (1 + r) / 2), not {type(prior).__name__}")


# --- the samplers -------------------------------------------------------------------------------------------------------


@dataclass
class _Problem:
    y: np.ndarray
    X: np.ndarray
    p: int
    q: int
    prec0: np.ndarray  # the coefficients' prior precisions (0: flat)
    mean0: np.ndarray
    shape: float  # the variance's inverse gamma
    scale: float
    pacf_priors: list[Any]

    @property
    def k(self) -> int:
        return self.X.shape[1]

    def filtered(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(y, X) filtered and scaled to unit-variance innovations, and F; for z = atanh(r)."""
        phi, theta = _polynomials(np.tanh(z), self.p)
        V, F = innovations(np.column_stack([self.y, self.X]), phi, theta)
        sf = np.sqrt(F)
        return V[:, 0] / sf, V[:, 1:] / sf[:, None], F, np.r_[phi, theta]

    def log_target(self, z: np.ndarray, beta: np.ndarray, s2: float, cache: Any = None) -> tuple[float, Any]:
        """The log density of z given beta and sigma^2: likelihood, the priors on r and the Jacobian of r = tanh z."""
        r = np.tanh(z)
        lp = sum(_pacf_logprior(pr, float(x)) for pr, x in zip(self.pacf_priors, r))
        if not np.isfinite(lp):
            return -np.inf, None
        f = cache if cache is not None else self.filtered(z)
        ys, Xs, F, _ = f
        e = ys - Xs @ beta
        ll = -0.5 * (len(e) * (_LOG2PI + np.log(s2)) + np.sum(np.log(F)) + float(e @ e) / s2)
        return float(ll + lp + np.sum(np.log1p(-r * r))), f

    def draw_beta(self, ys: np.ndarray, Xs: np.ndarray, s2: float, rng: np.random.Generator) -> np.ndarray:
        if not self.k:
            return np.zeros(0)
        Pm = Xs.T @ Xs / s2 + np.diag(self.prec0)
        c = np.linalg.cholesky(Pm)
        mean = np.linalg.solve(Pm, Xs.T @ ys / s2 + self.prec0 * self.mean0)
        return mean + np.linalg.solve(c.T, rng.standard_normal(self.k))

    def draw_s2(self, e: np.ndarray, rng: np.random.Generator) -> float:
        return float((self.scale + 0.5 * float(e @ e)) / rng.gamma(self.shape + len(e) / 2))

    def inside(self) -> np.ndarray:
        """z at the middle of each partial autocorrelation's prior (0 where it is flat)."""
        from .priors import Beta, Normal, Uniform

        r = []
        for pr in self.pacf_priors:
            if isinstance(pr, Uniform):
                r.append((pr.low + pr.high) / 2)
            elif isinstance(pr, Beta):
                r.append(2 * pr.mean - 1)
            elif isinstance(pr, Normal):
                r.append(float(np.clip(pr.mean, -0.95, 0.95)))
            else:
                r.append(0.0)
        return np.arctanh(np.clip(r, -0.99, 0.99))

    def mode(self) -> np.ndarray:
        """z at the mode of the likelihood concentrated on the ARMA parameters (beta by GLS, sigma^2 its mean)."""
        from scipy.optimize import minimize

        def prior(z: np.ndarray) -> float:
            return sum(_pacf_logprior(pr, float(x)) for pr, x in zip(self.pacf_priors, np.tanh(z)))

        def negative(z: np.ndarray) -> float:
            if np.any(np.abs(z) > 8) or not np.isfinite(prior(z)):
                return 1e10
            ys, Xs, F, _ = self.filtered(z)
            b = np.linalg.lstsq(Xs, ys, rcond=None)[0] if self.k else np.zeros(0)
            e = ys - Xs @ b
            s2 = float(e @ e) / len(e)
            return 0.5 * (len(e) * (_LOG2PI + np.log(s2) + 1) + np.sum(np.log(F))) - prior(z)

        d = self.p + self.q
        best = None
        for start in (self.inside(), np.full(d, 0.3), np.full(d, -0.3)):
            if not np.isfinite(prior(start)):
                continue
            found = minimize(negative, start, method="Nelder-Mead", options={"maxiter": 200 * d + 200, "xatol": 1e-5, "fatol": 1e-8})
            if np.isfinite(found.fun) and (best is None or found.fun < best.fun):
                best = found
        return best.x if best is not None else np.zeros(d)


def _chain_exact(prob: _Problem, z0: np.ndarray, cov0: np.ndarray, draws: int, burn: int, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """Metropolis within Gibbs: (draws, k + p + q + 1) of beta, the ARMA coefficients and sigma^2, and the acceptance
    rate after the burn-in."""
    d, k = len(z0), prob.k
    z = z0.copy()
    if not np.isfinite(prob.log_target(z, np.zeros(k), 1.0)[0]):  # outside a prior's support: start at its middle
        z = prob.inside()
    f = prob.filtered(z)
    ys, Xs = f[0], f[1]
    beta = np.linalg.lstsq(Xs, ys, rcond=None)[0] if k else np.zeros(0)
    e = ys - Xs @ beta
    s2 = float(e @ e) / len(e)
    lp, f = prob.log_target(z, beta, s2, f)
    target = 0.44 if d == 1 else 0.234
    scale = 2.38 / np.sqrt(d)
    C = cov0.copy()
    L = np.linalg.cholesky(C + 1e-10 * np.eye(d))
    history = np.empty((burn, d))
    out = np.empty((draws, k + d + 1))
    accepted = 0
    for i in range(burn + draws):
        prop = z + scale * (L @ rng.standard_normal(d))
        lq, fq = prob.log_target(prop, beta, s2)
        ok = np.log(rng.uniform()) < lq - lp
        if ok:
            z, lp, f = prop, lq, fq
        ys, Xs, _, coefs = f
        beta = prob.draw_beta(ys, Xs, s2, rng)
        s2 = prob.draw_s2(ys - Xs @ beta, rng)
        lp, _ = prob.log_target(z, beta, s2, f)
        if i < burn:
            history[i] = z
            scale *= np.exp((float(ok) - target) / np.sqrt(i + 1) ** 0.6)  # Robbins-Monro, diminishing
            if i >= 100 and i % 50 == 0:  # the draws' own covariance (Haario et al.)
                C = np.atleast_2d(np.cov(history[i // 2:i + 1], rowvar=False)) + 1e-8 * np.eye(d)
                try:
                    L = np.linalg.cholesky(C)
                except np.linalg.LinAlgError:
                    pass
        else:
            accepted += ok
            out[i - burn] = np.r_[beta, coefs, s2]
    return out, accepted / max(draws, 1)


def _chain_conditional(y: np.ndarray, X: np.ndarray, p: int, ar_priors: list[Any], prob: _Problem, draws: int, burn: int,
                       rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """Gibbs for AR(p) errors on the likelihood conditional on the first p observations: each step exact."""
    n, k = X.shape
    prec_a = np.array([0.0 if pr is None else 1 / pr.sd**2 for pr in ar_priors])
    mean_a = np.array([0.0 if pr is None else pr.mean for pr in ar_priors])
    beta = np.linalg.lstsq(X, y, rcond=None)[0] if k else np.zeros(0)
    phi = np.zeros(p)
    s2 = float(np.var(y - X @ beta)) or 1.0
    out = np.empty((draws, k + p + 1))
    refused = 0

    def lagged(a: np.ndarray) -> np.ndarray:
        return np.column_stack([a[p - j:len(a) - j] for j in range(1, p + 1)])

    for i in range(burn + draws):
        u = y - X @ beta
        U, u0 = lagged(u), u[p:]
        Pm = U.T @ U / s2 + np.diag(prec_a)
        c = np.linalg.cholesky(Pm)
        mean = np.linalg.solve(Pm, U.T @ u0 / s2 + prec_a * mean_a)
        for _ in range(100):
            cand = mean + np.linalg.solve(c.T, rng.standard_normal(p))
            if np.all(np.abs(np.roots(np.r_[1.0, -cand])) < 1):
                phi = cand
                break
        else:
            refused += 1
        ys = y[p:] - lagged(y) @ phi
        Xs = (X[p:] - sum(phi[j - 1] * X[p - j:n - j] for j in range(1, p + 1))) if k else np.zeros((n - p, 0))
        beta = prob.draw_beta(ys, Xs, s2, rng)
        s2 = prob.draw_s2(ys - Xs @ beta, rng)
        if i >= burn:
            out[i - burn] = np.r_[beta, phi, s2]
    return out, 1.0 - refused / (burn + draws)


# --- the estimator ------------------------------------------------------------------------------------------------------


def estimate(method: Any, eq: Any, data: Dataset, span: Any, where: Any, weights: Any, missing: str) -> FittedBayesARMA:
    from ..progress import report
    from .design import linear_design, provenance
    from .priors import Normal
    from .timeseries import ARMA

    spec: ARMA = eq.errors
    if eq.variance is not None:
        raise SpecificationError("Bayesian estimation with a GARCH variance is not built: ARMA errors alone")
    if weights:
        raise SpecificationError("weights with ARMA errors are not supported")
    if data.kind != "time_series":
        raise SpecificationError("ARMA errors need a single time series")
    ar_lags, ma_lags = spec.ar_lags, spec.ma_lags
    p, q = max(ar_lags, default=0), max(ma_lags, default=0)
    if ar_lags != tuple(range(1, p + 1)) or ma_lags != tuple(range(1, q + 1)):
        raise SpecificationError("Bayesian ARMA errors take consecutive lags (ar=2, not ar=[1, 4])")
    if not p + q:
        raise SpecificationError("ARMA errors need at least one AR or MA lag")
    likelihood = getattr(method, "likelihood", "exact")
    if likelihood not in ("exact", "conditional"):
        raise SpecificationError(f"likelihood is 'exact' or 'conditional', not {likelihood!r}")
    if likelihood == "conditional" and q:
        raise SpecificationError("the conditional likelihood is for AR errors: use likelihood='exact' with MA terms")
    if method.sampler not in ("auto", "rwmh"):
        raise SpecificationError("with ARMA errors the sampler is Metropolis within Gibbs: sampler='auto' (or 'rwmh')")
    d = linear_design(eq, data, span, where, None, missing, allow_empty=True)
    periods = d.index
    if len(pd.period_range(periods.min(), periods.max(), freq=periods.freq)) != len(periods):
        raise SpecificationError("ARMA errors need consecutive periods; the sample has gaps (missing values inside the span)")
    y, X, names = d.y, d.X, list(d.names)
    n, k = X.shape
    arma_names = [f"ar[{j}]" for j in range(1, p + 1)] + [f"ma[{j}]" for j in range(1, q + 1)]
    prior = dict(method.prior or {})
    if not isinstance(prior, Mapping):
        raise SpecificationError("for an equation, prior is a mapping of coefficient names (and sigma or sigma2) to priors")
    unknown = sorted(set(prior) - set(names) - set(arma_names) - {"sigma", "sigma2"})
    if unknown:
        raise SpecificationError(f"priors for {unknown}, which are not parameters of the equation ({', '.join(names + arma_names)}, sigma)")
    if "sigma" in prior and "sigma2" in prior:
        raise SpecificationError("give a prior on sigma or on sigma2, not both")
    coef_priors = [prior.get(nm) for nm in names]
    bad = [nm for nm, pr in zip(names, coef_priors) if pr is not None and not isinstance(pr, Normal)]
    if bad:
        raise SpecificationError(f"with ARMA errors the coefficients' priors are Normal (or flat): {', '.join(bad)}")
    error_key = "sigma" if "sigma" in prior else "sigma2"
    ig = _ig_shape_scale(prior.get(error_key), error_key)
    if ig is None:
        raise SpecificationError("with ARMA errors the error's prior is InvGamma1 on sigma or InvGamma on sigma2 (or none: 1/sigma^2)")
    arma_priors = [prior.get(nm) for nm in arma_names]
    if likelihood == "conditional":
        bad = [nm for nm, pr in zip(arma_names, arma_priors) if pr is not None and not isinstance(pr, Normal)]
        if bad:
            raise SpecificationError(f"with the conditional likelihood the AR coefficients' priors are Normal (or flat): {', '.join(bad)}")
    else:
        for nm, pr in zip(arma_names, arma_priors):
            _check_pacf_prior(nm, pr)
    chains, draws, burn = int(method.chains), int(method.draws), int(method.burn)
    if chains < 1 or draws < 10 or burn < 0:
        raise SpecificationError("chains must be at least 1, draws at least 10 and burn zero or more")
    if n <= k + p + q + 2:
        raise SpecificationError(f"{n} observations: too few for {k} coefficients and ARMA({p}, {q}) errors")
    prob = _Problem(y, X, p, q, np.array([0.0 if pr is None else 1 / pr.sd**2 for pr in coef_priors]),
                    np.array([0.0 if pr is None else pr.mean for pr in coef_priors]), ig[0], ig[1], arma_priors)
    seeds = seed_sequence(method.seed).spawn(chains + 1)
    streams = [make_rng(s) for s in seeds[:chains]]
    out, rates = [], []
    if likelihood == "exact":
        z_mode = prob.mode()
        from .numdiff import hessian

        def concentrated(z: np.ndarray) -> float:
            ys, Xs, F, _ = prob.filtered(z)
            b = np.linalg.lstsq(Xs, ys, rcond=None)[0] if k else np.zeros(0)
            e = ys - Xs @ b
            return -0.5 * (len(e) * np.log(float(e @ e) / len(e)) + np.sum(np.log(F)))

        try:
            cov = np.linalg.inv(-hessian(concentrated, z_mode))
            np.linalg.cholesky(cov)
        except np.linalg.LinAlgError:
            cov = np.eye(p + q) * 0.01
        jitter = make_rng(seeds[chains])
        for j, rng in enumerate(streams):
            report(j / chains, f"Metropolis within Gibbs: chain {j + 1} of {chains}")
            z0 = np.clip(z_mode + 0.5 * np.sqrt(np.diag(cov)) * jitter.standard_normal(p + q), -6, 6)
            o, a = _chain_exact(prob, z0, cov, draws, burn, rng)
            out.append(o)
            rates.append(a)
        sampler = "Metropolis within Gibbs (adaptive random-walk on the partial autocorrelations; Gibbs for the coefficients and variance)"
    else:
        for j, rng in enumerate(streams):
            report(j / chains, f"Gibbs: chain {j + 1} of {chains}")
            o, a = _chain_conditional(y, X, p, arma_priors, prob, draws, burn, rng)
            out.append(o)
            rates.append(a)
        sampler = "Gibbs (conditional likelihood)"
    columns = names + arma_names + ["sigma2"]
    D = pd.DataFrame(np.vstack(out), columns=columns)
    D.insert(0, "chain", np.repeat(np.arange(1, chains + 1), draws))
    D.index.name = "draw"
    theta = D[columns].to_numpy()
    mean = theta.mean(axis=0)
    beta, ar, ma = mean[:k], mean[k:k + p], mean[k + p:k + p + q]
    u = y - X @ beta
    if likelihood == "exact" and _invertible(ar, ma):
        v, F = innovations(u, ar, ma)
    else:  # conditional: the AR's one-step errors, the first p periods from the lags there are
        v, F = u.copy(), np.ones(n)
        for j in range(1, p + 1):
            v[j:] -= ar[j - 1] * u[:n - j]
    acceptance = float(np.mean(rates))
    stats: dict[str, float] = {"nobs": float(n), "k": float(len(columns)), "draws": float(draws * chains), "acceptance": acceptance,
                               "sigma": float(np.sqrt(D["sigma2"]).mean())}
    for nm, (_, _, e, se) in _chain_diagnostics(D).items():
        stats[f"ess_{nm}"] = float(e)
        stats[f"mcse_{nm}"] = float(se)
    stated = ", ".join(f"{nm} {type(pr).__name__}({', '.join(f'{v:g}' for v in vars(pr).values())})"
                       for nm, pr in prior.items() if pr is not None) or "none"
    on = "the coefficients" if likelihood == "conditional" else "their partial autocorrelations, flat on (-1, 1) where none is given"
    notes = [f"Method: Bayes ({sampler}); {chains} chains of {draws} draws after {burn} discarded"
             + (f"; acceptance rate {acceptance:.2f}" if likelihood == "exact" else ""),
             f"Errors: ARMA({p}, {q}), {'exact Gaussian likelihood (Kalman filter)' if likelihood == 'exact' else 'likelihood conditional on the first ' + str(p) + ' observations'}; "
             f"every draw stationary and invertible",
             f"Priors: {stated}; coefficients without one are flat; AR and MA priors are on {on}; the variance's 1/sigma^2 unless given"]
    return FittedBayesARMA(
        equation=eq, params=point(columns, mean, np.atleast_2d(np.cov(theta, rowvar=False))), method=method,
        resid=pd.Series(v, index=d.index, name="resid"), fitted=pd.Series(y - v, index=d.index, name="fitted"),
        stats=stats, provenance=provenance(eq, method, data, d.index, d.dropped),
        design=pd.DataFrame(X, index=d.index, columns=names), weights=None,
        extra={"notes": notes, "sampler": sampler, "model_df": p + q, "likelihood": likelihood,
               "std_resid": pd.Series(v / np.sqrt(mean[-1] * F), index=d.index, name="std_resid"),
               "structural_resid": pd.Series(u, index=d.index, name="u")},
        draws=D)


def _invertible(ar: np.ndarray, ma: np.ndarray) -> bool:
    from .timeseries import _stationary

    return _stationary(ar) and _stationary(-ma)


@dataclass(frozen=True, eq=False)
class FittedBayesARMA(FittedBayesEquation):
    """A regression with ARMA errors (or an ARMA model) estimated by MCMC: posterior means as the coefficients, the
    draws in ``draws``, posterior predictive forecasts (``posterior_predictive``, ``forecast(dynamic=True)``,
    ``fan_chart``) and checks (``predictive_checks``)."""

    def _orders(self) -> tuple[int, int, list[str]]:
        spec = self.equation.errors
        return max(spec.ar_lags, default=0), max(spec.ma_lags, default=0), list(self.design.columns)

    def _thinned(self, draws: int | None, seed: int) -> np.ndarray:
        D = self.draws.drop(columns="chain").to_numpy(float)
        n = len(D) if draws is None else int(draws)
        if n >= len(D):
            return D
        return D[np.sort(make_rng([seed, 11]).choice(len(D), n, replace=False))]

    def _inputs(self, data: Dataset, span: Any) -> tuple[pd.PeriodIndex, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(the span's periods, the left-hand side and regressors from the first estimation period to the span's end,
        and which rows are before the span)."""
        from ..data import Dataset as _Dataset
        from ..data.sample import as_span
        from ..expr import evaluate
        from .timeseries import _lhs_lags

        eq = self.equation
        if data.kind != "time_series":
            raise SpecificationError("forecasting needs a single time series")
        dependent = eq.dependent
        if dependent is not None and _lhs_lags(eq, dependent):
            raise SpecificationError("posterior predictive paths take regressors that are not lags of the left-hand side; "
                                     "model the dynamics with the AR terms of the errors (an ARMA model is Equation('y ~ 1', errors=ARMA(p, q)))")
        freq = data.frame.index.freq
        lo_span = as_span(span)
        from .._calendar import span_end
        start, end = pd.Period(str(lo_span[0]), freq=freq), span_end(lo_span[1], freq)
        first = pd.Period(self.provenance.sample[0], freq=freq)  # type: ignore[union-attr]
        if start <= first:
            raise SpecificationError(f"the forecast span must start after the first estimation period, {first}")
        lo = min(data.frame.index[0], first)
        ds = _Dataset(data.frame.reindex(pd.period_range(lo, end, freq=freq, name=data.time_axis.name)), data.axes, data.variables)
        periods = pd.period_range(first, end, freq=freq, name=data.time_axis.name)
        rows = len(periods)

        def path(expr: Any) -> np.ndarray:
            return np.broadcast_to(np.asarray(evaluate(expr, ds.lagged), dtype=float), (len(ds.frame),))[-rows:].copy()

        cols = []
        for name in self.design.columns:
            if name == "const":
                cols.append(np.ones(rows))
            else:
                term = next(t for t in eq.terms if t.label == name)
                cols.append(path(term.expr))
        Xp = np.column_stack(cols) if cols else np.zeros((rows, 0))
        y = path(eq.lhs)
        before = np.asarray(periods < start)
        if not np.all(np.isfinite(Xp[~before])):
            raise SpecificationError("regressors are missing for some forecast periods")
        if not np.all(np.isfinite(y[before])) or not np.all(np.isfinite(Xp[before])):
            raise SpecificationError(f"the data from {first} to {start - 1} are needed to start the forecast")
        return periods[~before], y, Xp, before, np.asarray(periods)

    def posterior_predictive(self, data: Dataset, span: Any, draws: int | None = 1000, seed: int = 0) -> tuple[pd.PeriodIndex, np.ndarray]:
        """Draws (draws, periods) of the left-hand side over ``span`` from the posterior predictive distribution, given
        the data before it: each from a posterior draw (``draws`` of them, at random; None for all), the error
        process's state at the span's start from the Kalman filter given that draw and the data, then new shocks."""
        p, q, _ = self._orders()
        k = len(self.design.columns)
        periods, y, Xp, before, _ = self._inputs(data, span)
        theta = self._thinned(draws, seed)
        rng = make_rng([seed, 5])
        H = len(periods)
        out = np.empty((len(theta), H))
        n0 = int(before.sum())
        for i, th in enumerate(theta):
            beta, phi, ma, s2 = th[:k], th[k:k + p], th[k + p:k + p + q], th[-1]
            u = y[:n0] - Xp[:n0] @ beta
            a, P, T, R = _state_end(u, phi, ma)
            w, V = np.linalg.eigh((P + P.T) / 2)
            state = a + np.sqrt(s2) * (V * np.sqrt(np.maximum(w, 0))) @ rng.standard_normal(len(a))
            e = np.sqrt(s2) * rng.standard_normal(H)
            path = np.empty(H)
            for h in range(H):
                path[h] = state[0]
                state = T @ state + R * (e[h + 1] if h + 1 < H else 0.0)
            out[i] = Xp[n0:] @ beta + path
        return periods, out

    @renamed_arguments(alpha=("coverage", complement))
    @records_forecast
    def forecast(self, data: Dataset, span: tuple[Any, Any], dynamic: bool = False, coverage: float = 0.95, uncertainty: str = "auto",
                 draws: int | None = None, seed: int | None = 0, errors: str = "normal", coefficients: bool = True,
                 unseen: str = "nan") -> Dataset:
        """Dynamic forecasts (``dynamic=True``) from the posterior predictive distribution (``posterior_predictive``,
        ``draws`` of them, 1,000 unless given): the mean, sd, median and the ``coverage`` interval of the draws, so the
        intervals include parameter uncertainty; ``uncertainty="analytic"``, and static forecasts, are those of the
        equation at the posterior mean (shock uncertainty only)."""
        alpha = complement(coverage)
        from ..data import Dataset as _Dataset
        from ..errors import SpecificationError
        from ..metadata import DatasetMeta

        if errors != "normal":  # an option that cannot be applied is refused, not ignored
            raise SpecificationError(f"errors={errors!r}: the posterior predictive draws the model's normal shocks; leave errors out")
        if unseen != "nan":
            raise SpecificationError(f"unseen={unseen!r} is for categorical terms, which an equation with Bayesian ARMA errors "
                                     "does not have; leave it out")
        if not dynamic or uncertainty == "analytic":
            if uncertainty == "simulation" or draws is not None or (seed is not None and seed != 0):
                given = [n for n, on in (("uncertainty='simulation'", uncertainty == "simulation"), ("draws", draws is not None),
                                          ("seed", seed is not None and seed != 0)) if on]
                raise SpecificationError(f"{', '.join(given)}: {'static' if not dynamic else 'analytic'} forecasts are those of the "
                                         "equation at the posterior mean, not simulated; use dynamic=True for the posterior "
                                         "predictive draws")
            return super().forecast(data, span, dynamic=dynamic, coverage=coverage)
        periods, paths = self.posterior_predictive(data, span, 1000 if draws is None else draws, 0 if seed is None else seed)
        lo, med, hi = np.quantile(paths, [alpha / 2, 0.5, 1 - alpha / 2], axis=0)
        frame = pd.DataFrame({"forecast": paths.mean(axis=0), "se": paths.std(axis=0, ddof=1), "median": med, "lower": lo, "upper": hi},
                             index=periods)
        from ..expr import evaluate

        actual = pd.Series(np.asarray(evaluate(self.equation.lhs, data.lagged), float), index=data.frame.index)
        frame["actual"] = actual.reindex(periods).to_numpy()
        return _Dataset(frame, data.axes, meta=DatasetMeta(
            title=f"Posterior predictive forecast: {self.equation.text}",
            description=f"Predictive mean, median and {1 - alpha:.0%} interval from {len(paths)} posterior draws, including parameter uncertainty."))

    def fan_chart(self, data: Dataset, span: Any, draws: int | None = 1000, seed: int = 0,
                  coverages: Sequence[float] = (0.3, 0.6, 0.9), history: int = 16) -> Any:
        """The posterior predictive distribution over ``span`` as a fan chart, after the last ``history`` periods."""
        from ..forecasting import fan_figure

        periods, paths = self.posterior_predictive(data, span, draws, seed)
        name = self.equation.dependent or "forecast"
        frame = pd.DataFrame({name: np.median(paths, axis=0)}, index=periods)
        for c in coverages:
            lo, hi = np.quantile(paths, [(1 - c) / 2, (1 + c) / 2], axis=0)
            frame[f"{name}_lo{round(100 * c)}"] = lo
            frame[f"{name}_hi{round(100 * c)}"] = hi
        return fan_figure(frame, data if name in data.names else None, [name], coverages, history,
                          title=f"Posterior predictive: {self.equation.text}")

    def replicates(self, draws: int = 200, seed: int = 0) -> np.ndarray:
        """Replicated samples (draws, n) of the left-hand side over the estimation sample, each from a posterior draw:
        the regressors as observed, the errors a new ARMA path from its stationary distribution."""
        p, q, _ = self._orders()
        k = len(self.design.columns)
        X = self.design.to_numpy(float)
        n = len(X)
        theta = self._thinned(draws, seed)
        rng = make_rng([seed, 3])
        out = np.empty((len(theta), n))
        for i, th in enumerate(theta):
            beta, phi, ma, s2 = th[:k], th[k:k + p], th[k + p:k + p + q], th[-1]
            T, R, P = _system(phi, ma)
            w, V = np.linalg.eigh((P + P.T) / 2)
            state = np.sqrt(s2) * (V * np.sqrt(np.maximum(w, 0))) @ rng.standard_normal(len(R))
            e = np.sqrt(s2) * rng.standard_normal(n)
            u = np.empty(n)
            for t in range(n):
                u[t] = state[0]
                state = T @ state + R * (e[t + 1] if t + 1 < n else 0.0)
            out[i] = X @ beta + u
        return out

    def predictive_checks(self, draws: int = 200, seed: int = 0) -> Table:
        """Posterior predictive checks: statistics of the data against their distribution over replicated samples
        (``replicates``), with the posterior predictive p-value, the share of replicates at least as large. Values near
        0 or 1 point to a feature the model misses."""
        y = self.resid.to_numpy() + self.fitted.to_numpy()
        reps = self.replicates(draws, seed)

        def statistics(x: np.ndarray) -> dict[str, float]:
            z = x - x.mean()
            ac = [float(z[j:] @ z[:-j] / (z @ z)) for j in (1, 2, 4)]
            return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "autocorrelation 1": ac[0], "autocorrelation 2": ac[1],
                    "autocorrelation 4": ac[2], "minimum": float(x.min()), "maximum": float(x.max()),
                    "largest change": float(np.max(np.abs(np.diff(x))))}

        observed = statistics(y)
        sims = pd.DataFrame([statistics(r) for r in reps])
        rows = [[observed[s], float(sims[s].mean()), float(sims[s].quantile(0.05)), float(sims[s].quantile(0.95)),
                 float((sims[s] >= observed[s]).mean())] for s in observed]
        return Table(["observed", "replicated mean", "5%", "95%", "p-value"], rows, index=list(observed), index_name="statistic",
                     title=f"Posterior predictive checks: {self.equation.text}",
                     notes=[f"{len(reps)} replicated samples of the left-hand side over the estimation sample, each from a posterior draw, "
                            "the regressors as observed; p-value: the share of replicates at least as large as the data's"])


def _state_end(u: np.ndarray, phi: np.ndarray, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The error process's predicted state for the period after ``u`` and its covariance (units of sigma^2), by the exact
    Kalman filter, with the system's T and R."""
    T, R, P = _system(phi, theta)
    Q = np.outer(R, R)
    a = np.zeros(len(R))
    for ut in u:
        f = P[0, 0]
        K = (T @ P[:, 0]) / f
        a = T @ a + K * (ut - a[0])
        P = T @ P @ T.T + Q - np.outer(K, K) * f
    return a, P, T, R
