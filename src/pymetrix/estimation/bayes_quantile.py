"""Bayesian quantile regression: the asymmetric Laplace likelihood, sampled by Kozumi and Kobayashi's (2011) Gibbs sampler.

    fit = Equation("future ~ nfci").fit(data, method=BayesQuantile(q=0.05))
    fit.summary(); fit.posterior(0.9); fit.draws                 # posterior means, HPD intervals, R-hat, ESS; every draw

The q-th quantile regression's check loss is, up to a scale, the log of the asymmetric Laplace density, so a Bayesian
quantile regression takes y_i = x_i'b + e_i with e_i asymmetric Laplace of scale sigma and q-th quantile 0 (Yu and
Moyeed 2001). Kozumi and Kobayashi write e_i as a normal mixture, theta v_i + tau sqrt(sigma v_i) u_i with
theta = (1 - 2q) / (q (1 - q)), tau^2 = 2 / (q (1 - q)), v_i exponential with mean sigma and u_i standard normal,
which makes every step of the Gibbs sampler exact:

- b given v and sigma: normal, the generalised least squares of y - theta v on x with weights 1 / (tau^2 sigma v_i),
  with the prior b ~ N(b0, B0);
- 1 / v_i given b and sigma: inverse Gaussian with mean sqrt(theta^2 + 2 tau^2) / |y_i - x_i'b| and shape
  (theta^2 + 2 tau^2) / (tau^2 sigma);
- sigma given b and v: inverse gamma with shape a0 + 3n/2 and scale s0 + sum (y_i - x_i'b - theta v_i)^2 /
  (2 tau^2 v_i) + sum v_i.

The default prior is bayesQR's (Benoit and Van den Poel 2017): b ~ N(0, 100 I), sigma ~ IG(0.01, 0.01). The
posterior of b is a working posterior, since the asymmetric Laplace is not the errors' distribution: its means are
consistent for the quantile regression's coefficients, but its spread is not a valid frequentist standard error
(Sriram, Ramamoorthi and Ghosh 2013), so the bands it gives are Bayesian under that working likelihood.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar

import numpy as np
import pandas as pd

from .._positional import positional
from ..errors import SpecificationError
from ..forms import Widget

if TYPE_CHECKING:
    from ..data import Dataset
    from .bayes_equation import FittedBayesEquation
    from .equation import Equation

__all__ = ["BayesQuantile", "ald_gibbs"]


def ald_gibbs(y: np.ndarray, X: np.ndarray, q: float, draws: int, burn: int, rng: np.random.Generator,
              b0: np.ndarray | None = None, B0: np.ndarray | None = None, shape0: float = 0.01, scale0: float = 0.01,
              start: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """``(beta, sigma)``: ``draws`` kept draws (after ``burn``) of Kozumi and Kobayashi's Gibbs sampler for the q-th
    quantile regression of ``y`` on ``X``, beta (draws x k) and sigma (draws)."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    n, k = X.shape
    b0 = np.zeros(k) if b0 is None else np.asarray(b0, float)
    B0 = 100 * np.eye(k) if B0 is None else np.asarray(B0, float)
    P0 = np.linalg.inv(B0)
    P0b0 = P0 @ b0
    theta = (1 - 2 * q) / (q * (1 - q))
    tau2 = 2 / (q * (1 - q))
    c = theta**2 + 2 * tau2
    beta = np.linalg.lstsq(X, y, rcond=None)[0] if start is None else np.asarray(start, float)
    sigma = 1.0
    v = np.ones(n)
    keep_b, keep_s = np.empty((draws, k)), np.empty(draws)
    for it in range(burn + draws):
        # v | beta, sigma: 1 / v is inverse Gaussian
        r = np.abs(y - X @ beta)
        r = np.maximum(r, 1e-10)
        v = 1.0 / rng.wald(np.sqrt(c) / r, c / (tau2 * sigma))
        # beta | v, sigma
        w = 1.0 / (tau2 * sigma * v)
        P = P0 + (X * w[:, None]).T @ X
        cov = np.linalg.inv(P)
        cov = (cov + cov.T) / 2
        mean = cov @ (P0b0 + X.T @ (w * (y - theta * v)))
        beta = mean + np.linalg.cholesky(cov) @ rng.standard_normal(k)
        # sigma | beta, v: inverse gamma
        e = y - X @ beta - theta * v
        rate = scale0 + np.sum(e**2 / (2 * tau2 * v)) + np.sum(v)
        sigma = rate / rng.gamma(shape0 + 1.5 * n)
        if it >= burn:
            keep_b[it - burn], keep_s[it - burn] = beta, sigma
    return keep_b, keep_s


@positional()
@dataclass(frozen=True)
class BayesQuantile:
    """Bayesian quantile regression at quantile ``q``, sampled by Kozumi and Kobayashi's Gibbs sampler.

    The asymmetric Laplace likelihood with a normal prior on the coefficients; every step of the sampler is exact. The
    posterior means are the coefficients; the draws give posterior intervals of the coefficients and of anything
    computed from them (an at-risk model's predicted quantiles: ``at_risk(..., bayes=True)``). The asymmetric Laplace
    is a working likelihood: the intervals are Bayesian under it, not frequentist standard errors."""

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        from pymetrix import BayesQuantile, Dataset, Equation

        card = Dataset.example("card")
        fit = Equation("lwage ~ educ + exper").fit(card, method=BayesQuantile(q=0.9, draws=1000, burn=500))
        print(fit.summary())                                     # posterior means near Quantile(q=0.9)'s estimates, with HPD intervals
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("mean, s.d., median", ("posterior summaries of each coefficient and of sigma, the asymmetric Laplace's scale; "
                                "the means are fit.params and are close to the quantile regression's estimates")),
        ("90% HPD low, 90% HPD high", "the shortest interval holding 90% of the posterior draws (under the working likelihood)"),
        ("R-hat, ESS, MCSE", "whether the chains agree, the effective number of draws and the Monte Carlo error of the mean"),
        ("fit.draws", "every kept draw, one row per draw with its chain"),
    )
    label: ClassVar[str] = "Bayesian quantile regression"
    kind: ClassVar[str] = "bayes"
    topics: ClassVar[tuple[str, ...]] = ("quantile-regression", "bayesian-equations")
    references: ClassVar[tuple[str, ...]] = (
        "Kozumi, H. and Kobayashi, G. (2011). Gibbs sampling methods for Bayesian quantile regression. Journal of Statistical Computation and Simulation 81(11), 1565-1578. doi:10.1080/00949655.2010.496117",
        "Yu, K. and Moyeed, R. A. (2001). Bayesian quantile regression. Statistics and Probability Letters 54(4), 437-447. doi:10.1016/s0167-7152(01)00124-9",
        "Benoit, D. F. and Van den Poel, D. (2017). bayesQR: a Bayesian approach to quantile regression. Journal of Statistical Software 76(7). doi:10.18637/jss.v076.i07",
    )

    q: Annotated[float, Widget("number", min=0.01, max=0.99, step=0.05, help="the quantile, e.g. 0.05 for the lower tail")] = 0.5
    draws: Annotated[int, Widget("number", min=100, max=1_000_000, step=500, help="posterior draws kept per chain after the burn-in")] = 2000
    burn: Annotated[int, Widget("number", min=0, max=1_000_000, step=500, advanced=True, help="draws discarded at the start of each chain")] = 1000
    chains: Annotated[int, Widget("number", min=1, max=16, advanced=True, help="independent chains, for R-hat")] = 2
    prior_sd: Annotated[float, Widget("number", min=0.001, max=1e6, advanced=True, help="the prior standard deviation of each coefficient (mean 0); bayesQR's default is 10")] = 10.0
    seed: Annotated[int | None, Widget("number", min=0, max=2**31 - 1, advanced=True, help="random seed; empty = a fresh one")] = 0

    def __post_init__(self) -> None:
        if not 0 < self.q < 1:
            raise SpecificationError("q must be between 0 and 1")
        if int(self.draws) < 10 or int(self.burn) < 0 or int(self.chains) < 1:
            raise SpecificationError("draws is at least 10, burn at least 0 and chains at least 1")
        if not self.prior_sd > 0:
            raise SpecificationError("prior_sd is above 0")

    def estimate(self, eq: Equation, data: Dataset, *, span: Any = None, where: str | None = None, weights: str | None = None,
                 missing: str = "drop") -> FittedBayesEquation:
        from .._random import generator, seed_sequence
        from ..progress import report
        from .bayes_equation import FittedBayesEquation, _chain_diagnostics
        from .design import linear_design, provenance
        from .params import point

        if weights:
            raise SpecificationError("Bayesian quantile regression does not take weights")
        if eq.form != "linear" or eq.fixed_effects:
            raise SpecificationError("Bayesian quantile regression needs a linear-form equation without fe()")
        d = linear_design(eq, data, span, where, None, missing)
        y, X = d.y, d.X
        n, k = X.shape
        names = list(d.names)
        out = []
        streams = [generator(s) for s in seed_sequence(self.seed).spawn(int(self.chains))]
        for j, rng in enumerate(streams):
            report(j / len(streams), f"Gibbs sampling: chain {j + 1} of {len(streams)}")
            b, s = ald_gibbs(y, X, self.q, int(self.draws), int(self.burn), rng, B0=self.prior_sd**2 * np.eye(k))
            out.append(np.column_stack([b, s]))
        D = pd.DataFrame(np.vstack(out), columns=[*names, "sigma"])
        D.insert(0, "chain", np.repeat(np.arange(1, len(streams) + 1), int(self.draws)))
        B = D[names].to_numpy()
        beta = B.mean(axis=0)
        u = y - X @ beta
        stats: dict[str, float] = {"q": self.q, "nobs": float(n), "k": float(k), "draws": float(len(B)),
                                   "sigma": float(D["sigma"].mean()), "objective": float(np.sum(np.where(u >= 0, self.q, self.q - 1) * u))}
        for name, (_, _, e, se) in _chain_diagnostics(D).items():
            stats[f"ess_{name}"] = float(e)
            stats[f"mcse_{name}"] = float(se)
        notes = [f"Method: Bayesian quantile regression at {self.q:g} (asymmetric Laplace likelihood, Kozumi-Kobayashi Gibbs "
                 f"sampler); {self.chains} chains of {self.draws} draws after {self.burn} discarded",
                 f"Priors: each coefficient N(0, {self.prior_sd:g}^2); sigma IG(0.01, 0.01) (bayesQR's defaults)",
                 "The asymmetric Laplace is a working likelihood: the intervals are Bayesian under it, not frequentist standard errors"]
        return FittedBayesEquation(
            equation=eq, params=point(names, beta, np.atleast_2d(np.cov(B, rowvar=False))), method=self,
            resid=pd.Series(u, index=d.index, name="resid"), fitted=pd.Series(y - u, index=d.index, name="fitted"),
            stats=stats, provenance=provenance(eq, self, data, d.index, d.dropped),
            design=pd.DataFrame(X, index=d.index, columns=names), extra={"notes": notes, "sampler": "Gibbs"}, draws=D)


def _register() -> None:
    from ..plugins import register

    register("methods", BayesQuantile, name="bayes_quantile")


_register()
