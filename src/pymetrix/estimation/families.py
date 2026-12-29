"""Distributions of the dependent variable (part of an equation's specification).

Each family maps the linear index ``eta = X @ beta`` to the mean of the
dependent variable (``mean``). ``ML`` estimates them all: Logit, Probit and Poisson here (``estimation.ml``),
and the limited dependent variable models, whose likelihoods have more than the index (``estimation.limited``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, ndtr
from typing import ClassVar, Literal
from .._positional import positional
from ..errors import SpecificationError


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
    """Counts with more variance than the Poisson allows. ``form`` sets how the variance grows with the mean:
    "nb2" (the default), Var(y) = mu + alpha mu^2; "nb1", Var(y) = mu (1 + alpha); "nbp", Var(y) = mu + alpha mu^P with
    P estimated (Greene 2008's NEGBIN P, which nests the other two: P = 2 is NB2 and P = 1 is NB1)."""
    maturity: ClassVar[str] = "stable"

    form: Literal["nb2", "nb1", "nbp"] = "nb2"

    def __post_init__(self) -> None:
        if self.form not in ("nb2", "nb1", "nbp"):
            raise SpecificationError(f"form is 'nb2', 'nb1' or 'nbp', not {self.form!r}")

    def mean(self, eta: np.ndarray) -> np.ndarray:
        return np.exp(eta)


@positional()
@dataclass(frozen=True)
class PanelPoisson:
    """Counts on a panel with a person (entity) effect that multiplies the mean, E[y_it | u_i] = u_i exp(x_it b).
    ``effects="fixed"`` (the default) leaves u_i free and conditions it out (Hausman, Hall and Griliches 1984): each
    entity's counts given their total are multinomial, so b is estimated without the u_i, and stays consistent when
    they are correlated with the regressors. A constant and regressors that do not vary within an entity drop out, and
    entities whose counts are all zero add nothing. ``effects="random"`` takes u_i from a gamma distribution with mean
    1 and variance alpha, independent of the regressors, which gives each entity's counts a closed-form likelihood;
    alpha = 0 is the pooled Poisson. ``exposure`` names a variable (or expression) the mean is proportional to,
    such as the months a ship was in service: its log enters the index with coefficient 1 (Stata's exposure()), and
    rows where it is not positive are left out. The fit needs a panel dataset."""
    maturity: ClassVar[str] = "beta"

    effects: Literal["fixed", "random"] = "fixed"
    exposure: str = ""

    def __post_init__(self) -> None:
        if self.effects not in ("fixed", "random"):
            raise SpecificationError(f"effects is 'fixed' or 'random', not {self.effects!r}")

    def mean(self, eta: np.ndarray) -> np.ndarray:
        return np.exp(eta)


@positional()
@dataclass(frozen=True)
class PanelNegativeBinomial:
    """Hausman, Hall and Griliches's (1984) negative binomial models for counts on a panel (Stata's xtnbreg). Given
    an entity's dispersion delta_i, y_it is negative binomial with shape l_it = exp(x_it b) and scale delta_i, so its
    mean is l_it delta_i and its variance l_it delta_i (1 + delta_i): the entity's effect is on the dispersion, not on
    the mean as in ``PanelPoisson``. ``effects="fixed"`` leaves delta_i free and conditions it out (an entity's counts
    given their total), ``effects="random"`` takes 1 / (1 + delta_i) from a Beta(r, s) distribution. Either way the
    constant and regressors that do not vary within an entity can be estimated, so the fixed-effects model is not a
    fixed-effects model in the usual sense: it does not remove an effect on the mean correlated with the regressors
    (Allison and Waterman 2002). ``exposure`` is as for ``PanelPoisson``. The fit needs a panel dataset."""
    maturity: ClassVar[str] = "beta"

    effects: Literal["fixed", "random"] = "random"
    exposure: str = ""

    def __post_init__(self) -> None:
        if self.effects not in ("fixed", "random"):
            raise SpecificationError(f"effects is 'fixed' or 'random', not {self.effects!r}")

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


Family = Gaussian | Logit | Probit | Poisson | NegativeBinomial | PanelPoisson | PanelNegativeBinomial | ZeroInflatedPoisson | OrderedLogit | OrderedProbit | Tobit | Multinomial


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
