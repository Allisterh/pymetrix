"""Finite Markov chains: discretised AR(1) and VAR(1) processes, a chain's long-run behaviour, and transition matrices
estimated from data.

    mc = rouwenhorst(7, rho=0.95, sigma=0.1)      # an AR(1) on 7 states (Tauchen, Tauchen-Hussey and VAR(1) too)
    mc.stationary()                               # the long-run share of time in each state
    mc.moments()                                  # its mean, standard deviation and autocorrelation
    mc.simulate(200, seed=1)                      # a path of states (and the values they stand for)
    mc.is_ergodic, mc.communication_classes(), mc.spectral_gap, mc.mixing_time()

    tm = transition_matrix(ratings, "rating")     # credit-rating migrations from a panel of firms (or one sequence)
    tm.summary()                                  # the estimated probabilities with standard errors
    transition_matrix(ratings, "rating", homogeneity="period").homogeneity   # is the matrix the same every year?

A Markov chain on states 1..n moves from state i to state j with probability P_ij; each row of P sums to one.

**Discretising an AR(1)**, y' = (1 - rho) mean + rho y + e with e ~ N(0, sigma^2) (sigma the innovation's standard
deviation; the unconditional one is sigma_y = sigma / sqrt(1 - rho^2)):

- Tauchen (1986): n evenly spaced points over mean +- width sigma_y; P_ij is the normal probability that y' falls in the
  interval around point j (the end points take the tails). Accurate for moderate persistence; with rho near one it
  needs many points.
- Rouwenhorst (1995): n evenly spaced points over mean +- sqrt(n - 1) sigma_y and a matrix built up from the two-state
  chain with p = q = (1 + rho) / 2. It matches the mean, the variance and the first-order autocorrelation exactly for
  any rho, so it is the method of choice for highly persistent processes (Kopecky and Suen 2010).
- Tauchen and Hussey (1991): the points are Gauss-Hermite nodes and P_ij the quadrature weight of node j times the
  ratio of the conditional to the base density there, rows renormalised. The base standard deviation is sigma; with
  ``floden=True`` it is Flodén's (2008) mix w sigma + (1 - w) sigma_y, w = 1/2 + rho/4, which does better when rho is
  high.

**Discretising a VAR(1)** (Tauchen 1986), y' = mean + A (y - mean) + e, e ~ N(0, cov): each variable gets an evenly
spaced grid over +- width of its unconditional standard deviation, the states are every combination, and the
probability of moving is the product over variables of the one-dimensional interval probabilities. That product needs
innovations that are independent of one another, so with correlated innovations the process is first rotated by the
Cholesky factor L of cov (x = L^-1 (y - mean), whose innovations are independent) and discretised in x; each state's
values are mean + L x. The rotation depends on the order of the variables.

**Long-run behaviour.** States communicate when each can be reached from the other; the communication classes
partition the states, and a class that cannot be left is recurrent (the others are transient). The chain is
irreducible when there is one class. A class's period is the greatest common divisor of the lengths of its cycles; it
is aperiodic when that is one. Each recurrent class has exactly one stationary distribution (solved by the
Grassmann-Taksar-Heyman elimination, which keeps full accuracy for small probabilities); the chain has a unique one
when it has one recurrent class. An irreducible aperiodic chain is ergodic: from any state, the distribution after t
periods converges to the stationary one. The spectral gap is 1 - |lambda_2|, with lambda_2 the second-largest
eigenvalue in modulus; the distance to the stationary distribution falls roughly like |lambda_2|^t. The mixing time is
the first t at which the total variation distance from the stationary distribution is at most ``tolerance`` from every
starting state (computed exactly from the powers of P).

**Estimating a transition matrix** from sequences of observed states (one sequence, or one per entity of a panel):
with n_ij the number of moves from i to j between consecutive periods and n_i = sum_j n_ij, the maximum-likelihood
estimate is P_ij = n_ij / n_i, with standard error sqrt(P_ij (1 - P_ij) / n_i) (Anderson and Goodman 1957). A
transition is counted only between consecutive periods: a gap in an entity's periods, or a missing state, breaks its
sequence. The test of time-homogeneity (Anderson and Goodman 1957) compares the matrix estimated separately in each
group of transitions (each period, consecutive blocks of periods, or groups named by a series) with the pooled one:
the likelihood ratio 2 sum_g sum_ij n_gij log(P_gij / P_ij) is chi-squared under the null, with sum_i (G_i - 1)(k_i - 1)
degrees of freedom (G_i the groups in which state i is left at all, k_i the states it moves to).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from ._api import api
from ._maturity import maturity
from ._positional import positional
from .errors import SpecificationError
from .output import Table

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["FittedTransitionMatrix", "MarkovChain", "rouwenhorst", "tauchen", "tauchen_hussey", "tauchen_var",
           "transition_matrix"]

_TOL = 1e-10  # how far a row's sum may be from one


# -- the chain --------------------------------------------------------------------------------------------------------


def _checked_matrix(P: Any) -> np.ndarray:
    try:
        M = np.array(P, dtype=float)
    except (TypeError, ValueError):
        raise SpecificationError("a transition matrix is a square table of numbers") from None
    if M.ndim != 2 or M.shape[0] != M.shape[1] or M.shape[0] < 1:
        raise SpecificationError(f"a transition matrix is square, not of shape {M.shape}")
    if not np.all(np.isfinite(M)):
        raise SpecificationError("the transition matrix has missing or infinite values")
    if np.any(M < -_TOL):
        raise SpecificationError("the transition matrix has negative probabilities")
    sums = M.sum(axis=1)
    bad = np.flatnonzero(np.abs(sums - 1) > 1e-8)
    if bad.size:
        raise SpecificationError(f"each row of a transition matrix sums to one; row {bad[0] + 1} sums to {sums[bad[0]]:.10g}")
    M = np.clip(M, 0.0, None)
    return M / M.sum(axis=1, keepdims=True)


def _gth(P: np.ndarray) -> np.ndarray:
    """The stationary distribution of an irreducible chain by Grassmann-Taksar-Heyman elimination (no subtractions)."""
    A = P.astype(float).copy()
    n = A.shape[0]
    for k in range(n - 1, 0, -1):
        s = A[k, :k].sum()
        if s <= 0:  # cannot happen for an irreducible chain
            raise SpecificationError("the stationary distribution needs an irreducible class")
        A[:k, k] /= s
        A[:k, :k] += np.outer(A[:k, k], A[k, :k])
    x = np.zeros(n)
    x[0] = 1.0
    for k in range(1, n):
        x[k] = x[:k] @ A[:k, k]
    return x / x.sum()


def _period(P: np.ndarray, members: np.ndarray) -> int:
    """The period of a communicating class: the gcd of level[u] + 1 - level[v] over its edges u -> v (breadth-first
    levels from one member)."""
    sub = P[np.ix_(members, members)] > 0
    level = np.full(len(members), -1)
    level[0] = 0
    queue = [0]
    while queue:
        u = queue.pop(0)
        for v in np.flatnonzero(sub[u]):
            if level[v] < 0:
                level[v] = level[u] + 1
                queue.append(int(v))
    g = 0
    for u, v in zip(*np.nonzero(sub)):
        g = math.gcd(g, int(abs(level[u] + 1 - level[v])))
    return g if g > 0 else 1  # a class of one state without a loop (transient) has no cycle: call it aperiodic


@positional(1)
class MarkovChain:
    """A finite Markov chain: its transition matrix ``P`` (rows sum to one), the states' labels and, for a discretised
    process, the values each state stands for. Its long-run behaviour: stationary distributions, communication
    classes, period, ergodicity, spectral gap and mixing time; ``simulate`` draws paths."""

    maturity: ClassVar[str] = "experimental"
    P: np.ndarray  # the transition matrix, from row to column
    states: tuple[str, ...]
    values: np.ndarray | None  # a row per state, a column per variable
    variables: tuple[str, ...]
    method: str
    provenance: Any

    def __init__(self, P: Any, states: Sequence[Any] | None = None, values: Any = None,
                 variables: Sequence[str] | None = None, method: str = "", provenance: Any = None) -> None:
        if isinstance(P, pd.DataFrame) and states is None:
            if list(P.index) != list(P.columns):
                raise SpecificationError("a transition matrix's rows and columns name the same states, in the same order")
            states = list(P.index)
        M = _checked_matrix(P)
        n = M.shape[0]
        labels = tuple(str(s) for s in (states if states is not None else range(1, n + 1)))
        if len(labels) != n:
            raise SpecificationError(f"{len(labels)} state labels for {n} states")
        if len(set(labels)) != n:
            raise SpecificationError("the states' labels must differ")
        vals = None
        names: tuple[str, ...] = ()
        if values is not None:
            vals = np.array(values, dtype=float)
            if vals.ndim == 1:
                vals = vals[:, None]
            if vals.ndim != 2 or vals.shape[0] != n:
                raise SpecificationError(f"values has one row per state ({n})")
            names = tuple(variables) if variables is not None else (("y",) if vals.shape[1] == 1 else
                                                                     tuple(f"y{k + 1}" for k in range(vals.shape[1])))
            if len(names) != vals.shape[1]:
                raise SpecificationError(f"{len(names)} variable names for {vals.shape[1]} columns of values")
        self.P = M
        self.states = labels
        self.values = vals
        self.variables = names
        self.method = method
        if provenance is None:
            from .metadata import Provenance

            provenance = Provenance.from_inputs({"states": n}, {"type": "Markov chain", "method": method or "given"},
                                                wraps="pymetrix.MarkovChain")
        self.provenance = provenance

    # -- structure ----------------------------------------------------------------------------------------------------

    @property
    def n(self) -> int:
        """The number of states."""
        return self.P.shape[0]

    def _classes(self) -> list[np.ndarray]:
        from scipy.sparse.csgraph import connected_components

        count, which = connected_components(self.P > 0, directed=True, connection="strong")
        classes = [np.flatnonzero(which == c) for c in range(count)]
        return sorted(classes, key=lambda c: int(c[0]))

    def _recurrent(self) -> list[np.ndarray]:
        out = []
        for c in self._classes():
            outside = np.setdiff1d(np.arange(self.n), c)
            if not np.any(self.P[np.ix_(c, outside)] > 0):
                out.append(c)
        return out

    def communication_classes(self) -> list[tuple[str, ...]]:
        """The communication classes, each a tuple of state labels, in the order of their first state."""
        return [tuple(self.states[i] for i in c) for c in self._classes()]

    def recurrent_classes(self) -> list[tuple[str, ...]]:
        """The closed (recurrent) classes: once in one, the chain stays there."""
        return [tuple(self.states[i] for i in c) for c in self._recurrent()]

    @property
    def is_irreducible(self) -> bool:
        """Every state can be reached from every other."""
        return len(self._classes()) == 1

    @property
    def period(self) -> int:
        """The period of an irreducible chain (1: aperiodic). A reducible chain has one per class: see
        ``periods()``."""
        if not self.is_irreducible:
            raise SpecificationError("a reducible chain has a period for each class: use periods()")
        return _period(self.P, np.arange(self.n))

    def periods(self) -> dict[tuple[str, ...], int]:
        """Each communication class's period."""
        return {tuple(self.states[i] for i in c): _period(self.P, c) for c in self._classes()}

    @property
    def is_aperiodic(self) -> bool:
        """Every recurrent class has period one."""
        return all(_period(self.P, c) == 1 for c in self._recurrent())

    @property
    def is_ergodic(self) -> bool:
        """Irreducible and aperiodic: the distribution converges to the unique stationary one from any start."""
        return self.is_irreducible and self.is_aperiodic

    # -- long run -----------------------------------------------------------------------------------------------------

    def stationary_distributions(self) -> pd.DataFrame:
        """Every stationary distribution that is not a mixture of others: one column per recurrent class (zero outside
        it). Any mixture of the columns is stationary too."""
        cols = {}
        for k, c in enumerate(self._recurrent()):
            pi = np.zeros(self.n)
            pi[c] = _gth(self.P[np.ix_(c, c)])
            cols[f"class {k + 1}" if len(self._recurrent()) > 1 else "stationary"] = pi
        return pd.DataFrame(cols, index=pd.Index(self.states, name="state"))

    def stationary(self) -> pd.Series:
        """The stationary distribution, when it is unique (one recurrent class); otherwise a SpecificationError."""
        frame = self.stationary_distributions()
        if frame.shape[1] != 1:
            raise SpecificationError(f"the chain has {frame.shape[1]} recurrent classes and so as many stationary "
                                     "distributions: see stationary_distributions()")
        return frame.iloc[:, 0].rename("probability")

    def _eigenvalues(self) -> np.ndarray:
        lam = np.linalg.eigvals(self.P)
        return lam[np.argsort(-np.abs(lam), kind="stable")]

    @property
    def spectral_gap(self) -> float:
        """1 - |lambda_2|, with lambda_2 the second-largest eigenvalue in modulus: 0 for a reducible or periodic chain.
        The larger it is, the faster the chain forgets where it started."""
        if self.n == 1:
            return 1.0
        return float(max(0.0, 1.0 - abs(self._eigenvalues()[1])))

    def mixing_time(self, tolerance: float = 0.25, max_periods: int = 100_000) -> int:
        """The first t at which the total variation distance between P^t(i, .) and the stationary distribution is at
        most ``tolerance`` from every starting state i (an ergodic chain only)."""
        if not 0 < tolerance < 1:
            raise SpecificationError(f"tolerance is between 0 and 1, not {tolerance!r}")
        if not self.is_ergodic:
            raise SpecificationError("the mixing time is defined for an ergodic (irreducible, aperiodic) chain")
        pi = self.stationary().to_numpy()
        Pt = np.eye(self.n)
        for t in range(1, int(max_periods) + 1):
            Pt = Pt @ self.P
            if 0.5 * np.abs(Pt - pi).sum(axis=1).max() <= tolerance:
                return t
        raise SpecificationError(f"the chain has not mixed to within {tolerance} after {max_periods} periods")

    def power(self, periods: int) -> pd.DataFrame:
        """P^periods: the probabilities of being in each state ``periods`` periods on, from each state."""
        if int(periods) != periods or periods < 0:
            raise SpecificationError(f"periods is a whole number, 0 or more, not {periods!r}")
        return pd.DataFrame(np.linalg.matrix_power(self.P, int(periods)), index=pd.Index(self.states, name="from"),
                            columns=pd.Index(self.states, name="to"))

    def moments(self) -> pd.DataFrame:
        """For a chain with values: each variable's mean, standard deviation and first-order autocorrelation under the
        stationary distribution."""
        if self.values is None:
            raise SpecificationError("the chain's states have no values: give values= to have moments")
        pi = self.stationary().to_numpy()
        rows = {}
        for k, name in enumerate(self.variables):
            v = self.values[:, k]
            m = float(pi @ v)
            dev = v - m
            var = float(pi @ dev**2)
            cov1 = float((pi * dev) @ (self.P @ dev))
            rows[name] = {"mean": m, "sd": math.sqrt(var), "autocorrelation": cov1 / var if var > 0 else np.nan}
        return pd.DataFrame(rows).T.rename_axis("variable")

    # -- paths ---------------------------------------------------------------------------------------------------------

    def simulate(self, periods: int, initial: Any = None, seed: int = 0) -> pd.DataFrame:
        """A path of ``periods`` states (the column ``state``; and a column per variable when the states have values),
        starting from ``initial`` (a state's label; None: drawn from the stationary distribution, when it is unique),
        with draws from ``seed``."""
        from ._random import generator

        if int(periods) != periods or periods < 1:
            raise SpecificationError(f"periods is a whole number, 1 or more, not {periods!r}")
        periods = int(periods)
        rng = generator(seed)
        if initial is None:
            start = int(rng.choice(self.n, p=self.stationary().to_numpy()))
        else:
            if str(initial) not in self.states:
                raise SpecificationError(f"no state {initial!r}; the states are {', '.join(self.states)}")
            start = self.states.index(str(initial))
        cum = np.cumsum(self.P, axis=1)
        cum[:, -1] = 1.0
        u = rng.random(periods - 1)
        path = np.empty(periods, dtype=int)
        path[0] = start
        for t in range(1, periods):
            path[t] = min(int(np.searchsorted(cum[path[t - 1]], u[t - 1], side="right")), self.n - 1)
        out = pd.DataFrame({"state": [self.states[i] for i in path]}, index=pd.RangeIndex(periods, name="period"))
        if self.values is not None:
            for k, name in enumerate(self.variables):
                out[name] = self.values[path, k]
        return out

    # -- output -------------------------------------------------------------------------------------------------------

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        """The transition matrix, rows the state moved from and columns the state moved to."""
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        return pd.DataFrame(self.P, index=pd.Index(self.states, name="from"), columns=pd.Index(self.states, name="to"))

    def properties(self) -> Table:
        """Irreducibility, aperiodicity, ergodicity, the classes, the spectral gap and the mixing time."""
        rows: list[list[Any]] = [["states", self.n], ["communication classes", len(self._classes())],
                                 ["recurrent classes", len(self._recurrent())], ["irreducible", self.is_irreducible],
                                 ["aperiodic", self.is_aperiodic], ["ergodic", self.is_ergodic],
                                 ["spectral gap", round(self.spectral_gap, 10)]]
        if self.is_irreducible:
            rows.append(["period", self.period])
        if self.is_ergodic:
            try:
                rows.append(["mixing time (tolerance 0.25)", self.mixing_time()])
            except SpecificationError:
                rows.append(["mixing time (tolerance 0.25)", "over 100,000 periods"])
        notes = [f"Communication classes: {'; '.join('{' + ', '.join(c) + '}' for c in self.communication_classes())}."]
        transient = [s for c in self.communication_classes() if c not in self.recurrent_classes() for s in c]
        if transient:
            notes.append(f"Transient states: {', '.join(transient)}.")
        return Table(["value"], [[v] for _, v in rows], index=[k for k, _ in rows], index_name="property",
                     title="Markov chain: properties", notes=tuple(notes))

    def summary(self) -> Table:
        """Each state: its values (if any) and its stationary probability (one column per recurrent class)."""
        pis = self.stationary_distributions()
        cols = [*self.variables, *pis.columns]
        rows = []
        for i, s in enumerate(self.states):
            rows.append([*(float(self.values[i, k]) for k in range(len(self.variables))), *(float(x) for x in pis.loc[s])])
        notes = [f"{self.n} states; " + ("ergodic (irreducible and aperiodic)" if self.is_ergodic else
                                         ("irreducible, period " + str(self.period)) if self.is_irreducible else
                                         f"{len(self._classes())} communication classes, {len(self._recurrent())} recurrent") +
                 f"; spectral gap {self.spectral_gap:.4g}."]
        if self.method:
            notes.insert(0, f"Method: {self.method}.")
        if self.values is not None:
            m = self.moments()
            notes.append("Under the stationary distribution: " + "; ".join(
                f"{v} mean {m.at[v, 'mean']:.4g}, s.d. {m.at[v, 'sd']:.4g}, autocorrelation {m.at[v, 'autocorrelation']:.4g}"
                for v in m.index) + ".")
        return Table(cols, rows, index=list(self.states), index_name="state", title="Markov chain", notes=tuple(notes))

    def plot(self) -> Any:
        from .figures import Figure, Heatmap, Panel

        return Figure((Panel((Heatmap(self.to_frame(), annotate=self.n <= 12, fmt=".2f"),), title="Transition probabilities",
                             xlabel="to", ylabel="from", legend=False),), title="Markov chain")

    def __repr__(self) -> str:
        what = "ergodic" if self.is_ergodic else ("irreducible" if self.is_irreducible else "reducible")
        how = f" ({self.method})" if self.method else ""
        return f"<MarkovChain{how}: {self.n} states, {what}>"


# -- discretising AR(1) and VAR(1) processes ---------------------------------------------------------------------------


def _ar1_inputs(n: Any, rho: Any, sigma: Any, least: int = 2) -> tuple[int, float, float]:
    if int(n) != n or n < least:
        raise SpecificationError(f"n, the number of states, is a whole number, {least} or more, not {n!r}")
    rho, sigma = float(rho), float(sigma)
    if not -1 < rho < 1:
        raise SpecificationError(f"rho is between -1 and 1 (a stationary AR(1)), not {rho!r}")
    if not sigma > 0:
        raise SpecificationError(f"sigma, the innovation's standard deviation, is positive, not {sigma!r}")
    return int(n), rho, sigma


def _ar1_chain(P: np.ndarray, grid: np.ndarray, mean: float, method: str, spec: dict[str, Any]) -> MarkovChain:
    from .metadata import Provenance

    prov = Provenance.from_inputs(spec, {"type": "discretised AR(1)", "method": method}, wraps=f"pymetrix.{spec['call']}")
    return MarkovChain(P, values=grid + mean, variables=("y",), method=method, provenance=prov)


def _interval_probabilities(grid: np.ndarray, centres: np.ndarray, sd: float) -> np.ndarray:
    """Row i: the probability that N(centres[i], sd^2) falls in each interval around the points of ``grid`` (evenly
    spaced; the end intervals take the tails)."""
    from scipy.stats import norm

    half = (grid[1] - grid[0]) / 2
    upper = norm.cdf((grid[None, :] + half - centres[:, None]) / sd)
    lower = norm.cdf((grid[None, :] - half - centres[:, None]) / sd)
    upper[:, -1] = 1.0
    lower[:, 0] = 0.0
    return np.clip(upper - lower, 0.0, None)


@maturity("experimental")
@api("pymetrix:tauchen")
def tauchen(n: int, rho: float, sigma: float, mean: float = 0.0, width: float = 3.0) -> MarkovChain:
    """Tauchen's (1986) discretisation of the AR(1) y' = (1 - rho) mean + rho y + e, e ~ N(0, sigma^2): ``n`` evenly
    spaced states over mean +- ``width`` unconditional standard deviations, each row the normal probabilities of the
    intervals around them."""
    n, rho, sigma = _ar1_inputs(n, rho, sigma)
    if not width > 0:
        raise SpecificationError(f"width is positive, not {width!r}")
    sd_y = sigma / math.sqrt(1 - rho**2)
    grid = np.linspace(-width * sd_y, width * sd_y, n)
    P = _interval_probabilities(grid, rho * grid, sigma)
    return _ar1_chain(P / P.sum(axis=1, keepdims=True), grid, float(mean), "Tauchen",
                      {"call": "tauchen", "n": n, "rho": rho, "sigma": sigma, "mean": float(mean), "width": float(width)})


def _rouwenhorst_matrix(n: int, p: float, q: float) -> np.ndarray:
    P = np.array([[p, 1 - p], [1 - q, q]])
    for m in range(3, n + 1):
        Z = np.zeros((m, m))
        Z[:-1, :-1] += p * P
        Z[:-1, 1:] += (1 - p) * P
        Z[1:, :-1] += (1 - q) * P
        Z[1:, 1:] += q * P
        Z[1:-1] /= 2
        P = Z
    return P


@maturity("experimental")
@api("pymetrix:rouwenhorst")
def rouwenhorst(n: int, rho: float, sigma: float, mean: float = 0.0) -> MarkovChain:
    """Rouwenhorst's (1995) discretisation of the AR(1) y' = (1 - rho) mean + rho y + e, e ~ N(0, sigma^2): ``n``
    evenly spaced states over mean +- sqrt(n - 1) unconditional standard deviations. The chain's mean, variance and
    first-order autocorrelation equal the process's exactly, whatever rho."""
    n, rho, sigma = _ar1_inputs(n, rho, sigma)
    p = (1 + rho) / 2
    sd_y = sigma / math.sqrt(1 - rho**2)
    psi = math.sqrt(n - 1) * sd_y
    grid = np.linspace(-psi, psi, n)
    return _ar1_chain(_rouwenhorst_matrix(n, p, p), grid, float(mean), "Rouwenhorst",
                      {"call": "rouwenhorst", "n": n, "rho": rho, "sigma": sigma, "mean": float(mean)})


@maturity("experimental")
@api("pymetrix:tauchen_hussey")
def tauchen_hussey(n: int, rho: float, sigma: float, mean: float = 0.0, floden: bool = False) -> MarkovChain:
    """Tauchen and Hussey's (1991) quadrature discretisation of the AR(1) y' = (1 - rho) mean + rho y + e,
    e ~ N(0, sigma^2): the states are Gauss-Hermite nodes for a normal with the base standard deviation (sigma; with
    ``floden``, Flodén's (2008) w sigma + (1 - w) sigma_y, w = 1/2 + rho/4), and each row the nodes' weights times
    the ratio of the conditional density to the base one, renormalised."""
    from scipy.stats import norm

    n, rho, sigma = _ar1_inputs(n, rho, sigma)
    sd_y = sigma / math.sqrt(1 - rho**2)
    w = 0.5 + rho / 4
    base = w * sigma + (1 - w) * sd_y if floden else sigma
    x, weights = np.polynomial.hermite.hermgauss(n)
    grid = math.sqrt(2) * base * x
    omega = weights / math.sqrt(math.pi)
    ratio = norm.pdf(grid[None, :], loc=rho * grid[:, None], scale=sigma) / norm.pdf(grid[None, :], scale=base)
    P = omega[None, :] * ratio
    sums = P.sum(axis=1, keepdims=True)
    if not np.all(sums > 0):
        raise SpecificationError("the quadrature weights vanish for some state: use fewer states or Rouwenhorst's method")
    method = "Tauchen-Hussey" + (" (Flodén's base)" if floden else "")
    return _ar1_chain(P / sums, grid, float(mean), method,
                      {"call": "tauchen_hussey", "n": n, "rho": rho, "sigma": sigma, "mean": float(mean), "floden": bool(floden)})


@maturity("experimental")
@api("pymetrix:tauchen_var")
def tauchen_var(n: int | Sequence[int], A: Any, cov: Any, mean: Any = None, width: float = 3.0,
                variables: Sequence[str] | None = None) -> MarkovChain:
    """Tauchen's (1986) discretisation of the VAR(1) y' = mean + A (y - mean) + e, e ~ N(0, cov): ``n`` points per
    variable (one number, or one per variable) over +- ``width`` unconditional standard deviations, every combination
    a state. Correlated innovations are first made independent by the Cholesky factor of ``cov`` (the order of the
    variables matters then). The states' ``values`` hold each variable's level."""
    from scipy.linalg import solve_discrete_lyapunov

    try:
        A = np.atleast_2d(np.array(A, dtype=float))
        S = np.atleast_2d(np.array(cov, dtype=float))
    except (TypeError, ValueError):
        raise SpecificationError("A and cov are square matrices of numbers") from None
    k = A.shape[0]
    if A.shape != (k, k) or S.shape != (k, k):
        raise SpecificationError(f"A and cov are both k by k matrices; got {A.shape} and {S.shape}")
    if np.max(np.abs(np.linalg.eigvals(A))) >= 1:
        raise SpecificationError("the VAR is not stationary: A has an eigenvalue of modulus 1 or more")
    if not np.allclose(S, S.T):
        raise SpecificationError("cov is not symmetric")
    try:
        L = np.linalg.cholesky(S)
    except np.linalg.LinAlgError:
        raise SpecificationError("cov is not positive definite") from None
    counts = [int(n)] * k if np.ndim(n) == 0 else [int(m) for m in n]  # type: ignore[union-attr]
    if len(counts) != k or any(m < 2 for m in counts) or (np.ndim(n) == 0 and int(n) != n):
        raise SpecificationError(f"n is a whole number of points, 2 or more, for each of the {k} variables")
    if not width > 0:
        raise SpecificationError(f"width is positive, not {width!r}")
    mu = np.zeros(k) if mean is None else np.array(mean, dtype=float).ravel()
    if mu.shape != (k,):
        raise SpecificationError(f"mean has one value per variable ({k})")
    names = tuple(variables) if variables is not None else tuple(f"y{i + 1}" for i in range(k))
    if len(names) != k:
        raise SpecificationError(f"{len(names)} variable names for {k} variables")
    diagonal = np.allclose(S, np.diag(np.diag(S)))
    B = np.linalg.solve(L, A @ L)  # x = L^-1 (y - mean): x' = B x + u, u ~ N(0, I)
    V = solve_discrete_lyapunov(B, np.eye(k))
    grids = [np.linspace(-width * math.sqrt(V[i, i]), width * math.sqrt(V[i, i]), counts[i]) for i in range(k)]
    combos = np.array(list(itertools.product(*grids)))
    index = list(itertools.product(*(range(c) for c in counts)))
    centres = combos @ B.T
    P = np.ones((len(combos), len(combos)))
    for i in range(k):
        probs = _interval_probabilities(grids[i], centres[:, i], 1.0)  # states x points of variable i
        P *= probs[:, [ix[i] for ix in index]]
    P /= P.sum(axis=1, keepdims=True)
    values = mu + combos @ L.T
    labels = ["(" + ", ".join(str(j + 1) for j in ix) + ")" for ix in index]
    from .metadata import Provenance

    spec = {"call": "tauchen_var", "n": counts, "A": A.tolist(), "cov": S.tolist(), "mean": mu.tolist(), "width": float(width),
            "variables": list(names)}
    method = "Tauchen (VAR)" + ("" if diagonal else ", innovations made independent by the Cholesky factor")
    prov = Provenance.from_inputs(spec, {"type": "discretised VAR(1)", "method": method}, wraps="pymetrix.tauchen_var")
    return MarkovChain(P, states=labels, values=values, variables=names, method=method, provenance=prov)


# -- estimating a transition matrix ------------------------------------------------------------------------------------


def _transitions(data: Any, state: str | None) -> tuple[pd.DataFrame, str, Any, list[str]]:
    """The observed moves: a frame of from, to, period (of the from state, or its position), entity and the row of the
    from state; the state's name; the dataset (or None); and the series used."""
    from .data import Dataset

    if isinstance(data, Dataset):
        frame = data.frame
        if state is None:
            if frame.shape[1] != 1:
                raise SpecificationError("name the series of states: state=...")
            state = str(frame.columns[0])
        if state not in frame.columns:
            raise SpecificationError(f"no series {state!r} in the dataset")
        col = frame[state]
        time = data.time_axis.name if data.time_axis is not None else None
        entities = [e.name for e in data.entity_axes]
        dataset = data
    else:
        if isinstance(data, (str, bytes)) or not isinstance(data, (Sequence, np.ndarray)):
            raise SpecificationError("data is a dataset, or a sequence of states")
        col = pd.Series(list(data), name=state or "state")
        state = str(col.name)
        time, entities, dataset = None, [], None
    if entities:
        keys = col.index.droplevel(time) if time in col.index.names else col.index
        groups = pd.Series(range(len(col)), index=col.index).groupby(list(keys) if len(entities) > 1 else keys, sort=False)
        positions = [g.to_numpy() for _, g in groups]
    else:
        positions = [np.arange(len(col))]
    periods = col.index.get_level_values(time) if time is not None else pd.Index(range(len(col)))
    values = col.to_numpy()
    rows = []
    for pos in positions:
        if time is not None:
            pos = pos[np.argsort(periods[pos].to_numpy(), kind="stable")]
        for a, b in zip(pos[:-1], pos[1:]):
            if pd.isna(values[a]) or pd.isna(values[b]):
                continue
            if time is not None:
                pa, pb = periods[a], periods[b]
                try:
                    consecutive = pb == pa + 1
                except TypeError:  # not periods: consecutive rows
                    consecutive = True
                if not consecutive:
                    continue
            rows.append((values[a], values[b], periods[a], a, b))
    moves = pd.DataFrame(rows, columns=["from", "to", "period", "row", "next"])
    return moves, state, dataset, [state]


def _state_order(moves: pd.DataFrame, states: Sequence[Any] | None) -> list[Any]:
    seen = pd.unique(pd.concat([moves["from"], moves["to"]]))
    if states is None:
        try:
            return sorted(seen)
        except TypeError:
            return list(seen)
    order = list(states)
    if len(set(map(str, order))) != len(order):
        raise SpecificationError("states names each state once")
    unknown = [s for s in seen if str(s) not in set(map(str, order))]
    if unknown:
        raise SpecificationError(f"states leaves out {', '.join(map(str, unknown[:5]))}, observed in the data")
    lookup = {str(s): s for s in seen}
    return [lookup.get(str(s), s) for s in order]


def _counts(moves: pd.DataFrame, order: list[Any]) -> np.ndarray:
    where = {str(s): i for i, s in enumerate(order)}
    C = np.zeros((len(order), len(order)))
    if len(moves):
        np.add.at(C, ([where[str(s)] for s in moves["from"]], [where[str(s)] for s in moves["to"]]), 1)
    return C


@dataclass(frozen=True, eq=False)
class HomogeneityTest:
    """The likelihood-ratio test that the transition matrix is the same in every group of transitions."""

    statistic: float
    df: int
    pvalue: float
    groups: int
    by: str

    def __repr__(self) -> str:
        return f"<HomogeneityTest by {self.by}: LR {self.statistic:.4g}, df {self.df}, p {self.pvalue:.4g}>"


def _homogeneity(moves: pd.DataFrame, order: list[Any], P: np.ndarray, by: Any, data: Any) -> HomogeneityTest:
    from scipy.stats import chi2

    if isinstance(by, (int, np.integer)) and not isinstance(by, bool):
        if by < 2:
            raise SpecificationError("homogeneity as a number is the blocks of periods to compare, 2 or more")
        ranks = moves["period"].rank(method="dense").to_numpy()
        top = ranks.max() if len(ranks) else 1
        key = np.minimum((ranks - 1) * int(by) // top, int(by) - 1).astype(int)
        label = f"{int(by)} blocks of periods"
    elif by == "period":
        key = moves["period"].to_numpy()
        label = "period"
    elif isinstance(by, str):
        if data is None or by not in data.frame.columns:
            raise SpecificationError(f"homogeneity is 'period', a number of blocks or a series of the dataset, not {by!r}")
        groups = data.frame[by].to_numpy()[moves["row"].to_numpy()]
        if pd.isna(groups).any():
            raise SpecificationError(f"{by!r} is missing for some transitions")
        key = groups
        label = by
    else:
        raise SpecificationError(f"homogeneity is 'period', a number of blocks or a series of the dataset, not {by!r}")
    G2, df_total, used = 0.0, 0, 0
    leaves: dict[int, int] = {}
    for g in pd.unique(key):
        Cg = _counts(moves[key == g], order)
        used += 1
        rows = Cg.sum(axis=1)
        for i in np.flatnonzero(rows > 0):
            leaves[i] = leaves.get(i, 0) + 1
            pg = Cg[i] / rows[i]
            nz = Cg[i] > 0
            G2 += 2 * float(np.sum(Cg[i, nz] * np.log(pg[nz] / P[i, nz])))
    for i, groups_in in leaves.items():
        df_total += (groups_in - 1) * (int(np.sum(P[i] > 0)) - 1)
    if used < 2:
        raise SpecificationError("the homogeneity test needs transitions in at least two groups")
    p = float(chi2.sf(G2, df_total)) if df_total > 0 else float("nan")
    return HomogeneityTest(float(G2), int(df_total), p, int(used), label)


@dataclass(frozen=True, eq=False)
class FittedTransitionMatrix:
    """A transition matrix estimated by maximum likelihood from observed moves between states: the probabilities, their
    standard errors and the counts, and optionally a test that the matrix is the same over time."""

    probabilities: pd.DataFrame  # from x to: n_ij / n_i (missing for a state never left)
    se: pd.DataFrame  # sqrt(P (1 - P) / n_i)
    counts: pd.DataFrame  # n_ij
    state: str
    transitions: int
    sequences: int
    homogeneity: HomogeneityTest | None = None
    provenance: Any = field(default=None, repr=False)

    @property
    def states(self) -> tuple[str, ...]:
        return tuple(str(s) for s in self.probabilities.index)

    @property
    def chain(self) -> MarkovChain:
        """The estimated matrix as a ``MarkovChain`` (every state must have been left at least once)."""
        never = [str(s) for s in self.probabilities.index[self.counts.sum(axis=1) == 0]]
        if never:
            raise SpecificationError(f"no move from {', '.join(never)} was observed, so its row is unknown")
        return MarkovChain(self.probabilities.to_numpy(), states=self.states, method="estimated", provenance=self.provenance)

    def summary(self) -> Table:
        """Each move from one state to another: its estimated probability, standard error and count."""
        rows, index = [], []
        for a in self.probabilities.index:
            for b in self.probabilities.columns:
                if self.counts.at[a, b] > 0 or self.probabilities.at[a, b] > 0:
                    rows.append([float(self.probabilities.at[a, b]), float(self.se.at[a, b]), int(self.counts.at[a, b]),
                                 int(self.counts.loc[a].sum())])
                    index.append(f"{a} -> {b}")
        notes = [f"Maximum likelihood: {self.transitions} transitions between consecutive periods, in {self.sequences} "
                 f"sequence{'s' if self.sequences != 1 else ''} of {self.state!r}; moves never observed have probability 0.",
                 "std err: sqrt(p (1 - p) / n), n the moves from the state (Anderson and Goodman 1957)."]
        never = [str(s) for s in self.probabilities.index[self.counts.sum(axis=1) == 0]]
        if never:
            notes.append(f"Never left, so their rows are unknown: {', '.join(never)}.")
        h = self.homogeneity
        if h is not None:
            notes.append(f"Time-homogeneity, by {h.by} ({h.groups} groups): likelihood ratio {h.statistic:.4g}, {h.df} "
                         f"degrees of freedom, p-value {h.pvalue:.4g}.")
        return Table(["probability", "std err", "count", "from total"], rows, index=index, index_name="move",
                     title=f"Transition matrix of {self.state}", notes=tuple(notes))

    def matrix_table(self) -> Table:
        """The estimated matrix, from (rows) to (columns)."""
        frame = self.probabilities
        return Table([str(c) for c in frame.columns], frame.to_numpy().tolist(), index=[str(i) for i in frame.index],
                     index_name="from \\ to", title=f"Transition probabilities of {self.state}")

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        """The estimated matrix, from (rows) to (columns)."""
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        return self.probabilities.copy()

    def plot(self) -> Any:
        from .figures import Figure, Heatmap, Panel

        return Figure((Panel((Heatmap(self.probabilities.fillna(0.0), annotate=len(self.states) <= 12, fmt=".2f"),),
                             title="Estimated transition probabilities", xlabel="to", ylabel="from", legend=False),),
                      title=f"Transition matrix of {self.state}")

    def __repr__(self) -> str:
        return f"<FittedTransitionMatrix {self.state}: {len(self.states)} states, {self.transitions} transitions>"


@positional(2)
@maturity("experimental")
@api("pymetrix:transition_matrix")
def transition_matrix(data: Dataset | Sequence[Any], state: str | None = None, states: Sequence[Any] | None = None,
                      homogeneity: str | int | None = None) -> FittedTransitionMatrix:
    """The transition matrix of a Markov chain estimated by maximum likelihood from ``data``: a dataset with the series
    ``state`` (a panel's entities each a sequence, ordered by period), or a sequence of states. Moves are counted
    between consecutive periods only. ``states`` orders the states (and can add ones never observed); the default
    is sorted. ``homogeneity`` tests that the matrix is the same throughout: "period" (each period's moves), a number
    of blocks of consecutive periods, or a series grouping the moves (by the period moved from)."""
    from ._capture import capture

    with capture() as caught:
        moves, state_name, dataset, used = _transitions(data, state)
        if moves.empty:
            raise SpecificationError("no transitions between consecutive periods were observed")
        order = _state_order(moves, states)
        C = _counts(moves, order)
        n_i = C.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            P = np.where(n_i > 0, C / np.where(n_i > 0, n_i, 1), np.nan)
            se = np.where(n_i > 0, np.sqrt(P * (1 - P) / np.where(n_i > 0, n_i, 1)), np.nan)
        test = None
        if homogeneity is not None:
            test = _homogeneity(moves, order, np.nan_to_num(P), homogeneity, dataset)
    labels = pd.Index([str(s) for s in order], name="from")
    to = pd.Index([str(s) for s in order], name="to")
    entities = 1 if dataset is None or not dataset.entity_axes else int(
        pd.Series(dataset.frame.index.droplevel(dataset.time_axis.name) if dataset.time_axis is not None
                  else dataset.frame.index).iloc[moves["row"].to_numpy()].nunique())
    spec = {"state": state_name, "states": [str(s) for s in order], "homogeneity": homogeneity}
    method = {"type": "transition matrix", "estimation": "maximum likelihood (counts)", "transitions": int(len(moves))}
    if dataset is not None:
        from ._capture import provenance_for

        rows = np.unique(np.concatenate([moves["row"].to_numpy(), moves["next"].to_numpy()]))
        index = dataset.frame.index[rows]
        codes = pd.DataFrame({state_name: pd.factorize(dataset.frame[state_name].astype(str))[0][rows]}, index=index)
        prov = provenance_for(spec, dataset, used, index, codes, list(caught), method)
    else:
        from .metadata import Provenance

        prov = Provenance.from_inputs(spec, method, wraps="pymetrix.transition_matrix")
        if caught:
            from dataclasses import replace

            prov = replace(prov, warnings=(*prov.warnings, *caught))
    return FittedTransitionMatrix(pd.DataFrame(P, index=labels, columns=to), pd.DataFrame(se, index=labels, columns=to),
                                  pd.DataFrame(C.astype(int), index=labels, columns=to), state_name, int(len(moves)),
                                  entities, test, prov)
