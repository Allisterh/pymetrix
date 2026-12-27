"""Distributions of the dependent variable (part of an equation's specification).

Each family maps the linear index ``eta = X @ beta`` to the mean of the
dependent variable (``mean``). ``ML`` estimates them all: Logit, Probit and Poisson here (``estimation.ml``),
and the limited dependent variable models, whose likelihoods have more than the index (``estimation.limited``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, ndtr
from typing import ClassVar
from .._positional import positional


@dataclass(frozen=True)
class Gaussian:
    def mean(self, eta: np.ndarray) -> np.ndarray:
        return eta


@positional()
@dataclass(frozen=True)
class Logit:
    maturity: ClassVar[str] = "stable"
    def mean(self, eta: np.ndarray) -> np.ndarray:
        return expit(eta)


@positional()
@dataclass(frozen=True)
class Probit:
    maturity: ClassVar[str] = "stable"
    def mean(self, eta: np.ndarray) -> np.ndarray:
        return ndtr(eta)


@positional()
@dataclass(frozen=True)
class Poisson:
    maturity: ClassVar[str] = "stable"
    def mean(self, eta: np.ndarray) -> np.ndarray:
        return np.exp(eta)


@positional()
@dataclass(frozen=True)
class NegativeBinomial:
    """Counts with more variance than the Poisson allows: NB2, Var(y) = mu + alpha mu^2."""
    maturity: ClassVar[str] = "stable"

    def mean(self, eta: np.ndarray) -> np.ndarray:
        return np.exp(eta)


@positional()
@dataclass(frozen=True)
class ZeroInflatedPoisson:
    """Counts with extra zeros: a structural zero with probability logistic(inflate terms), else a Poisson count.
    ``inflate`` lists the regressors of that probability ("" = a constant only)."""
    maturity: ClassVar[str] = "stable"

    inflate: str = ""


@positional()
@dataclass(frozen=True)
class OrderedLogit:
    """Ordered outcomes (ratings, grades): P(y <= j) = logistic(cut_j - x b), with cut points in place of a constant."""
    maturity: ClassVar[str] = "stable"


@positional()
@dataclass(frozen=True)
class OrderedProbit:
    """Ordered outcomes: P(y <= j) = Phi(cut_j - x b)."""
    maturity: ClassVar[str] = "stable"


@positional()
@dataclass(frozen=True)
class Tobit:
    """A regression censored at ``left`` and/or ``right`` (None: no limit): values at a limit stand for any beyond it."""
    maturity: ClassVar[str] = "stable"

    left: float | None = 0.0
    right: float | None = None


@positional()
@dataclass(frozen=True)
class Multinomial:
    """Unordered outcomes (multinomial logit): coefficients for each outcome against the ``base`` (default: the first)."""
    maturity: ClassVar[str] = "stable"

    base: float | None = None


Family = Gaussian | Logit | Probit | Poisson | NegativeBinomial | ZeroInflatedPoisson | OrderedLogit | OrderedProbit | Tobit | Multinomial


@positional()
@dataclass(frozen=True)
class CLogLog:
    """0/1 outcomes with the complementary log-log link: P(y = 1) = 1 - exp(-exp(x b)), asymmetric where the logit and
    probit are symmetric (the probability approaches 1 faster than it leaves 0). EViews' extreme-value binary model
    (``binary(d=x)``), Stata's ``cloglog`` and R's ``binomial(link = "cloglog")``."""
    maturity: ClassVar[str] = "beta"

    def mean(self, eta: np.ndarray) -> np.ndarray:
        return -np.expm1(-np.exp(eta))


@positional()
@dataclass(frozen=True)
class OrderedCLogLog:
    """Ordered outcomes with extreme-value errors: P(y <= j) = 1 - exp(-exp(cut_j - x b)), the complementary log-log
    link (EViews' ``ordered(d=x)``; statsmodels' ``OrderedModel`` with ``distr=scipy.stats.gumbel_l``)."""
    maturity: ClassVar[str] = "beta"
