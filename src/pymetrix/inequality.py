"""Inequality and mobility for survey data: weighted Gini, Lorenz curve, Theil, Atkinson, top shares and percentile
ratios with bootstrap standard errors; mobility from a transition matrix and between two outcomes (parents' and
children's incomes, a person's earnings in two years), with the rank-rank slope.

    ineq = inequality(survey, "income", weights="weight")       # every measure, with bootstrap standard errors
    ineq.summary()                                               # Gini, Theil T and L, Atkinson, top shares, ratios
    ineq.lorenz()                                                # the Lorenz curve
    inequality(survey, "income", weights="weight", cluster="psu", strata="region")   # the survey's design resampled

    mob = mobility(families, "parent_income", "child_income", weights="weight")
    mob.summary()                                                # rank-rank slope, mobility indices of the quintile matrix
    mobility_indices(tm)                                         # the indices of any transition matrix

With weights w_i normalised to sum to one, mean mu = sum_i w_i x_i:

- Gini: one less twice the area under the Lorenz curve, the curve joining the points (F_k, L_k) of the cumulative
  population share and the cumulative share of the total, units in increasing order. For a discrete distribution this is
  exactly the weighted mean absolute difference sum_ij w_i w_j |x_i - x_j| / (2 mu), with no small-sample correction.
- Theil T (GE(1)) = sum_i w_i (x_i / mu) log(x_i / mu); Theil L (GE(0), the mean log deviation) = sum_i w_i log(mu / x_i).
- Atkinson(epsilon) = 1 - (sum_i w_i (x_i / mu)^(1 - epsilon))^(1 / (1 - epsilon)), and for epsilon = 1, one less the
  geometric mean over mu: the share of the total that could be given up for equal shares without losing welfare,
  epsilon the aversion to inequality.
- Top share p: the share of the total held by the richest fraction p of the population, 1 - L(1 - p), the Lorenz curve
  interpolated (a unit at the cut is split between the groups on either side).
- Percentile ratios such as P90/P10: the weighted quantiles' ratio; the quantile q is the smallest value whose
  cumulative weight share reaches q (the inverse of the weighted distribution function, so a unit of weight 3 counts as
  three of weight 1).

The Gini coefficient, the Lorenz curve and top shares take negative values too (net worth), as long as the total is
positive: the curve then dips below zero and the Gini coefficient can exceed one. Theil T and Atkinson need values of
zero or more (0 log 0 = 0); Theil L and Atkinson with epsilon >= 1 need them positive. A measure whose condition
fails is missing, with a note.

Standard errors are bootstrap ones: ``draws`` resamples of the units with replacement, each carrying its weight; with
``cluster`` the clusters (a survey's primary sampling units) are drawn instead, and with ``strata`` too, each stratum's
n_h clusters are resampled as n_h - 1 of them, weights scaled by n_h / (n_h - 1) times the times drawn (Rao and Wu 1988),
so that the variance is unbiased for linear statistics. The interval is the percentile one.

**Mobility.** For a transition matrix P on n ordered states (income quintiles, say): the trace index (Shorrocks 1978)
(n - trace P) / (n - 1), zero when no one moves and one when the next state is independent of this one (each row the
stationary distribution) for a matrix with equal rows; the determinant index 1 - |det P|^(1 / (n - 1)); the eigenvalue
index 1 - |lambda_2|, the chain's spectral gap; and Bartholomew's mean number of classes crossed,
sum_i pi_i sum_j p_ij |i - j| under the stationary distribution pi. ``mobility`` measures it between an origin and a
destination outcome: each unit's percentile ranks (weighted, ties at their mid-rank), the rank-rank slope (the
destination's rank regressed on the origin's, weighted least squares, Chetty, Hendren, Kline and Saez 2014), the
expected rank at the origin's 25th percentile, and the matrix of moves between quantile groups of the two, with the
indices above; all with bootstrap standard errors.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ._api import api
from ._maturity import maturity
from ._positional import positional
from .errors import SpecificationError
from .output import Table

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["FittedInequality", "FittedMobility", "atkinson_index", "gini_index", "inequality", "lorenz_points",
           "mobility", "mobility_indices", "percentile_ratio", "theil_index", "top_share"]


# -- the measures, on arrays -----------------------------------------------------------------------------------------


def _arrays(values: Any, weights: Any) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(values, dtype=float).ravel()
    w = np.ones_like(x) if weights is None else np.asarray(weights, dtype=float).ravel()
    if w.shape != x.shape:
        raise SpecificationError(f"{w.size} weights for {x.size} values")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(w))):
        raise SpecificationError("the values and weights must have no missing or infinite entries")
    if np.any(w < -1e-14):
        raise SpecificationError("weights must not be negative")
    w = np.clip(w, 0.0, None)
    if w.sum() <= 0:
        raise SpecificationError("the weights sum to zero")
    return x, w / w.sum()


def _non_negative(x: np.ndarray, what: str) -> None:
    if np.any(x < 0):
        raise SpecificationError(f"{what} needs values of zero or more")


def _lorenz(x: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(x, kind="stable")
    F = np.concatenate([[0.0], np.cumsum(w[order])])
    L = np.concatenate([[0.0], np.cumsum(w[order] * x[order])])
    F[-1] = 1.0
    if L[-1] <= 0:
        raise SpecificationError("the total is not positive: no Lorenz curve")
    return F, L / L[-1]


@positional(1)
@maturity("experimental")
def lorenz_points(values: Any, weights: Any = None) -> tuple[np.ndarray, np.ndarray]:
    """The Lorenz curve's points: the cumulative population share F (from 0 to 1) and the cumulative share of the total L
    held by them, units in increasing order of ``values`` (ties in their order), each with its weight. Negative values
    are allowed when the total is positive."""
    x, w = _arrays(values, weights)
    return _lorenz(x, w)


def _gini(x: np.ndarray, w: np.ndarray) -> float:
    F, L = _lorenz(x, w)
    return float(1.0 - np.sum(np.diff(F) * (L[1:] + L[:-1])))


@positional(1)
@maturity("experimental")
def gini_index(values: Any, weights: Any = None) -> float:
    """The Gini coefficient of ``values`` with ``weights``: one less twice the area under the Lorenz curve, which for a
    discrete distribution is exactly the weighted mean absolute difference over twice the mean. Negative values are
    allowed when the total is positive (the coefficient can then exceed one)."""
    x, w = _arrays(values, weights)
    return _gini(x, w)


def _theil(x: np.ndarray, w: np.ndarray, kind: str) -> float:
    mu = float(w @ x)
    if mu <= 0:  # not defined; a bootstrap draw of only zeros (theil_index refuses it before calling)
        return float("nan")
    r = x / mu
    if kind == "T":
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(r > 0, r * np.log(np.where(r > 0, r, 1.0)), 0.0)
        return float(w @ terms)
    return float(-(w @ np.log(r)))


@positional(1)
@maturity("experimental")
def theil_index(values: Any, weights: Any = None, kind: str = "T") -> float:
    """Theil's index: ``kind`` "T" (GE(1), sum w (x/mu) log(x/mu); values zero or more) or "L" (GE(0), the mean log
    deviation, sum w log(mu/x); values positive)."""
    if kind not in ("T", "L"):
        raise SpecificationError(f"kind is 'T' or 'L', not {kind!r}")
    x, w = _arrays(values, weights)
    if kind == "T":
        _non_negative(x, "Theil's T")
    elif np.any(x[w > 0] <= 0):
        raise SpecificationError("Theil's L needs positive values")
    if w @ x <= 0:
        raise SpecificationError("the mean is zero")
    return _theil(x[w > 0], w[w > 0] / w[w > 0].sum(), kind)


def _atkinson(x: np.ndarray, w: np.ndarray, epsilon: float) -> float:
    mu = float(w @ x)
    if mu <= 0:  # not defined; a bootstrap draw of only zeros (atkinson_index refuses it before calling)
        return float("nan")
    if epsilon == 1:
        return float(1.0 - np.exp(w @ np.log(x)) / mu)
    return float(1.0 - (w @ (x / mu) ** (1 - epsilon)) ** (1 / (1 - epsilon)))


@positional(1)
@maturity("experimental")
def atkinson_index(values: Any, weights: Any = None, epsilon: float = 1.0) -> float:
    """Atkinson's index with inequality aversion ``epsilon`` (0 or more): one less the equally distributed equivalent
    over the mean. Values zero or more; positive when epsilon is 1 or more."""
    epsilon = float(epsilon)
    if not epsilon >= 0:
        raise SpecificationError(f"epsilon is 0 or more, not {epsilon!r}")
    x, w = _arrays(values, weights)
    keep = w > 0
    x, w = x[keep], w[keep] / w[keep].sum()
    _non_negative(x, "Atkinson's index")
    if epsilon >= 1 and np.any(x <= 0):
        raise SpecificationError("Atkinson's index with epsilon of 1 or more needs positive values")
    if w @ x <= 0:
        raise SpecificationError("the mean is zero")
    return _atkinson(x, w, epsilon)


def _top_share(x: np.ndarray, w: np.ndarray, p: float) -> float:
    F, L = _lorenz(x, w)
    return float(1.0 - np.interp(1.0 - p, F, L))


@positional(1)
@maturity("experimental")
def top_share(values: Any, weights: Any = None, top: float = 0.1) -> float:
    """The share of the total held by the richest fraction ``top`` of the population (0.1: the top 10%)."""
    if not 0 < top < 1:
        raise SpecificationError(f"top is a fraction of the population between 0 and 1, not {top!r}")
    x, w = _arrays(values, weights)
    return _top_share(x, w, float(top))


def _quantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    order = np.argsort(x, kind="stable")
    cum = np.cumsum(w[order])
    k = int(np.searchsorted(cum, q * cum[-1] - 1e-12 * cum[-1], side="left"))
    return float(x[order][min(k, len(x) - 1)])


@positional(1)
@maturity("experimental")
def percentile_ratio(values: Any, weights: Any = None, upper: float = 90, lower: float = 10) -> float:
    """The ratio of the ``upper`` to the ``lower`` weighted percentile (P90/P10 by default): each the smallest value
    whose cumulative weight share reaches it."""
    if not 0 < lower < upper < 100:
        raise SpecificationError(f"the percentiles are between 0 and 100, lower below upper; got {lower!r} and {upper!r}")
    x, w = _arrays(values, weights)
    low = _quantile(x, w, lower / 100)
    if low <= 0:
        raise SpecificationError(f"the {lower:g}th percentile is {low:g}: a ratio needs it positive")
    return _quantile(x, w, upper / 100) / low


# -- the bootstrap -----------------------------------------------------------------------------------------------------


def _resampler(n: int, cluster: np.ndarray | None, strata: np.ndarray | None, rng: np.random.Generator):
    """A function giving one draw's multiplier of each unit's weight: the times its cluster (or the unit) was drawn, and
    with strata the Rao-Wu rescaling."""
    units = np.arange(n) if cluster is None else pd.factorize(cluster)[0]
    if strata is None:
        groups = [np.arange(units.max() + 1)]
        scale = [1.0]
        draw_size = [units.max() + 1]
    else:
        codes = pd.factorize(strata)[0]
        stratum_of = pd.Series(codes).groupby(units).agg(lambda s: s.iloc[0])
        if (pd.Series(codes).groupby(units).nunique() > 1).any():
            raise SpecificationError("a cluster lies in more than one stratum")
        groups = [stratum_of.index[stratum_of == h].to_numpy() for h in range(codes.max() + 1)]
        if any(len(g) < 2 for g in groups):
            raise SpecificationError("each stratum needs at least two clusters to resample")
        draw_size = [len(g) - 1 for g in groups]
        scale = [len(g) / (len(g) - 1) for g in groups]

    def draw() -> np.ndarray:
        times = np.zeros(units.max() + 1)
        for g, m, s in zip(groups, draw_size, scale):
            picked = rng.choice(g, size=m, replace=True)
            np.add.at(times, picked, s)
        return times[units]

    return draw


def _bootstrap(stat, x: np.ndarray, w: np.ndarray, draws: int, seed: int, cluster: Any, strata: Any) -> np.ndarray:
    from ._random import generator

    rng = generator(seed)
    draw = _resampler(len(x), cluster, strata, rng)
    out = []
    for _ in range(draws):
        m = draw()
        ww = w * m
        keep = ww > 0
        try:
            out.append(stat(x[keep], ww[keep] / ww[keep].sum(), keep))
        except SpecificationError:  # a resample the measure does not apply to (no positive total): left out
            out.append(np.nan)
    return np.array(out, dtype=float)


def _design(data: Any, names: Sequence[str | None], what: str) -> tuple[pd.DataFrame, Any]:
    from . import _micro

    wanted = [n for n in names if n]
    return _micro.columns(data, wanted, what), None


def _weights_of(frame: pd.DataFrame, weights: str | None) -> np.ndarray:
    if not weights:
        return np.ones(len(frame))
    w = pd.to_numeric(frame[weights], errors="coerce").to_numpy(dtype=float)
    if np.any(~np.isfinite(w)) or np.any(w < 0):
        raise SpecificationError(f"weights {weights!r} must be numbers, zero or more")
    if w.sum() <= 0:
        raise SpecificationError(f"weights {weights!r} sum to zero")
    return w


def _interval(draws: np.ndarray, alpha: float) -> tuple[float, float, float]:
    ok = draws[np.isfinite(draws)]
    if len(ok) < 2:
        return float("nan"), float("nan"), float("nan")
    return float(np.std(ok, ddof=1)), float(np.quantile(ok, alpha / 2)), float(np.quantile(ok, 1 - alpha / 2))


# -- inequality --------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class FittedInequality:
    """Inequality of a series in (survey) data: each measure with its bootstrap standard error and percentile interval,
    and the Lorenz curve."""

    series: str
    weights: str | None
    table: pd.DataFrame  # by measure: estimate, std err, lower, upper
    curve: pd.DataFrame  # the Lorenz curve: population share, share of the total
    nobs: int
    mean: float
    draws: int
    seed: int
    alpha: float
    design: str
    notes: tuple[str, ...] = ()
    provenance: Any = field(default=None, repr=False)

    @property
    def gini(self) -> float:
        return float(self.table.at["Gini", "estimate"])

    def summary(self) -> Table:
        cols = ["estimate", "std err", f"[{self.alpha / 2:g}", f"{1 - self.alpha / 2:g}]"]
        rows = [[float(v) for v in self.table.loc[m, ["estimate", "std err", "lower", "upper"]]] for m in self.table.index]
        notes = [f"{self.series}{' weighted by ' + self.weights if self.weights else ''}: {self.nobs} observations, mean {self.mean:.6g}.",
                 (f"Standard errors and percentile intervals from {self.draws} bootstrap draws ({self.design}; seed {self.seed})."
                  if self.draws else "No bootstrap (draws=0): no standard errors."), *self.notes]
        return Table(cols, rows, index=list(self.table.index), index_name="measure", title=f"Inequality of {self.series}",
                     notes=tuple(notes))

    def lorenz(self, points: int | None = None) -> pd.DataFrame:
        """The Lorenz curve: every unit's point, or ``points`` evenly spaced population shares (interpolated)."""
        if points is None:
            return self.curve.copy()
        if int(points) != points or points < 2:
            raise SpecificationError(f"points is a whole number, 2 or more, not {points!r}")
        F = np.linspace(0, 1, int(points))
        return pd.DataFrame({"population share": F, "share of total": np.interp(F, self.curve["population share"],
                                                                                 self.curve["share of total"])}).rename_axis("point")

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        """The measures: estimate, standard error and interval."""
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        return self.table.copy()

    def plot(self) -> Any:
        from .figures import Figure, Line, Panel

        curve = self.lorenz(101)
        L = pd.Series(curve["share of total"].to_numpy(), index=curve["population share"].to_numpy())
        eq = pd.Series(curve["population share"].to_numpy(), index=curve["population share"].to_numpy())
        return Figure((Panel((Line(L, "Lorenz curve"), Line(eq, "equality", style="--")), title=f"Gini {self.gini:.3f}",
                             xlabel="population share", ylabel=f"share of {self.series}"),),
                      title=f"Lorenz curve of {self.series}")

    def __repr__(self) -> str:
        return f"<FittedInequality {self.series}: Gini {self.gini:.4g}, {self.nobs} observations>"


def _measures(epsilon: Sequence[float], top: Sequence[float], ratios: Sequence[tuple[float, float]]):
    """(name, function of (x, w), condition on x) for each measure."""
    out = [("Gini", _gini, lambda x: True, ""),
           ("Theil T", lambda x, w: _theil(x, w, "T"), lambda x: np.all(x >= 0), "values of zero or more"),
           ("Theil L (mean log deviation)", lambda x, w: _theil(x, w, "L"), lambda x: np.all(x > 0), "positive values")]
    for e in epsilon:
        e = float(e)
        need = (lambda x: np.all(x > 0)) if e >= 1 else (lambda x: np.all(x >= 0))
        out.append((f"Atkinson ({e:g})", lambda x, w, e=e: _atkinson(x, w, e), need, "positive values" if e >= 1 else "values of zero or more"))
    for p in top:
        out.append((f"top {100 * float(p):g}% share", lambda x, w, p=float(p): _top_share(x, w, p), lambda x: True, ""))
    for hi, lo in ratios:
        def ratio(x, w, hi=float(hi), lo=float(lo)):
            low = _quantile(x, w, lo / 100)
            return _quantile(x, w, hi / 100) / low if low > 0 else np.nan
        out.append((f"P{float(hi):g}/P{float(lo):g}", ratio, lambda x: True, ""))
    return out


@positional(2)
@maturity("experimental")
@api("pymetrix:inequality")
def inequality(data: Dataset, series: str, weights: str | None = None, epsilon: Sequence[float] = (0.5, 1.0, 2.0),
               top: Sequence[float] = (0.1, 0.01), ratios: Sequence[Sequence[float]] = ((90, 10), (90, 50), (50, 10)),
               draws: int = 500, seed: int = 0, alpha: float = 0.05, cluster: str | None = None,
               strata: str | None = None) -> FittedInequality:
    """Weighted inequality of ``series``: the Gini coefficient, Theil's T and L, Atkinson's index for each ``epsilon``,
    the shares of the ``top`` fractions of the population and the percentile ``ratios`` (upper, lower), with bootstrap
    standard errors and percentile intervals from ``draws`` resamples (``seed``): of the units, of the ``cluster``s,
    or of the clusters within ``strata`` (Rao and Wu's rescaling). ``weights`` names a series of survey weights."""
    from ._capture import capture
    from . import _micro

    if int(draws) != draws or draws < 0:
        raise SpecificationError(f"draws is a whole number, 0 or more, not {draws!r}")
    if not 0 < alpha < 1:
        raise SpecificationError(f"alpha is between 0 and 1, not {alpha!r}")
    if strata and not cluster:
        raise SpecificationError("strata need cluster, the primary sampling units within them")
    for e in epsilon:
        if not float(e) >= 0:
            raise SpecificationError(f"epsilon is 0 or more, not {e!r}")
    for p in top:
        if not 0 < float(p) < 1:
            raise SpecificationError(f"top shares are fractions of the population between 0 and 1, not {p!r}")
    pairs = [tuple(r) for r in ratios]
    if any(len(r) != 2 or not 0 < float(r[1]) < float(r[0]) < 100 for r in pairs):
        raise SpecificationError("ratios are pairs (upper, lower) of percentiles between 0 and 100, e.g. (90, 10)")
    frame = _micro.columns(data, [series, *(n for n in (weights, cluster, strata) if n)], "inequality")
    x = _micro.numeric(frame, [series], "inequality")[:, 0]
    w = _weights_of(frame, weights)
    keep = w > 0
    if keep.sum() < 2:
        raise SpecificationError("inequality needs at least two observations with positive weight")
    x, w = x[keep], w[keep] / w[keep].sum()
    cl = frame[cluster].to_numpy()[keep] if cluster else None
    st = frame[strata].to_numpy()[keep] if strata else None
    if float(w @ x) <= 0:
        raise SpecificationError(f"the mean of {series!r} is not positive")
    measures = _measures(epsilon, top, pairs)
    notes = []
    with capture() as caught:
        rows = {}
        for name, fn, ok, need in measures:
            if not ok(x):
                rows[name] = [np.nan] * 4
                notes.append(f"{name}: missing, it needs {need}.")
                continue
            est = float(fn(x, w))
            if not np.isfinite(est):
                rows[name] = [np.nan] * 4
                notes.append(f"{name}: missing, its lower percentile is not positive.")
                continue
            if draws:
                boot = _bootstrap(lambda xx, ww, _k, fn=fn: fn(xx, ww), x, w, int(draws), int(seed), cl, st)
                se, lo, hi = _interval(boot, alpha)
                if (dropped := int(np.sum(~np.isfinite(boot)))):
                    notes.append(f"{name}: {dropped} of {int(draws)} bootstrap draws left out, the measure not defined on them.")
            else:
                se = lo = hi = np.nan
            rows[name] = [est, se, lo, hi]
        F, L = _lorenz(x, w)
    table = pd.DataFrame(rows, index=["estimate", "std err", "lower", "upper"]).T.rename_axis("measure")
    curve = pd.DataFrame({"population share": F, "share of total": L}).rename_axis("point")
    design = ("units resampled" if not cluster else f"clusters ({cluster}) resampled" +
              (f" within strata ({strata}), Rao-Wu rescaled" if strata else ""))
    spec = {"series": series, "weights": weights, "epsilon": [float(e) for e in epsilon], "top": [float(p) for p in top],
            "ratios": [[float(a), float(b)] for a, b in pairs], "draws": int(draws), "alpha": alpha, "cluster": cluster, "strata": strata}
    used = frame[keep]
    prov = _micro.provenance(spec, data, used, [series, *(n for n in (weights, cluster, strata) if n)], caught,
                             {"type": "inequality measures", "standard errors": f"bootstrap, {design}" if draws else "none",
                              "draws": int(draws)}, seed=int(seed) if draws else None)
    return FittedInequality(series, weights, table, curve, int(keep.sum()), float(w @ x), int(draws), int(seed), float(alpha),
                            design, tuple(notes), prov)


# -- mobility ----------------------------------------------------------------------------------------------------------


def _matrix_of(P: Any) -> Any:
    from .markov_chains import FittedTransitionMatrix, MarkovChain

    if isinstance(P, FittedTransitionMatrix):
        return P.chain
    if isinstance(P, MarkovChain):
        return P
    return MarkovChain(P)


@positional(1)
@maturity("experimental")
def mobility_indices(P: Any) -> pd.Series:
    """Summaries of mobility in a transition matrix on ordered states (a matrix, a ``MarkovChain`` or an estimated
    ``FittedTransitionMatrix``): the trace index (Shorrocks), the determinant index, the eigenvalue index (the spectral
    gap) and Bartholomew's mean number of classes crossed (under the stationary distribution, when unique)."""
    chain = _matrix_of(P)
    n = chain.n
    if n < 2:
        raise SpecificationError("mobility needs at least two states")
    M = chain.P
    out = {"trace (Shorrocks)": (n - np.trace(M)) / (n - 1),
           "determinant": 1 - abs(np.linalg.det(M)) ** (1 / (n - 1)),
           "eigenvalue (spectral gap)": chain.spectral_gap}
    try:
        pi = chain.stationary().to_numpy()
        k = np.arange(n)
        out["Bartholomew"] = float(pi @ (M * np.abs(k[:, None] - k[None, :])).sum(axis=1))
    except SpecificationError:
        out["Bartholomew"] = np.nan
    return pd.Series({k: float(v) for k, v in out.items()}, name="index")


def _ranks(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted percentile ranks in (0, 1): the weight below a unit plus half the weight tied with it."""
    order = np.argsort(x, kind="stable")
    xs, ws = x[order], w[order]
    uniq, start = np.unique(xs, return_index=True)
    tot = np.add.reduceat(ws, start)
    below = np.concatenate([[0.0], np.cumsum(tot)[:-1]])
    mid = (below + tot / 2) / ws.sum()
    out = np.empty_like(x)
    out[order] = mid[np.searchsorted(uniq, xs)]
    return out


def _groups(r: np.ndarray, k: int) -> np.ndarray:
    return np.minimum((r * k).astype(int), k - 1)


def _mobility_stats(x0: np.ndarray, x1: np.ndarray, w: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    r0, r1 = _ranks(x0, w), _ranks(x1, w)
    w = w / w.sum()
    m0, m1 = w @ r0, w @ r1
    slope = float((w @ ((r0 - m0) * (r1 - m1))) / (w @ (r0 - m0) ** 2))
    intercept = float(m1 - slope * m0)
    g0, g1 = _groups(r0, k), _groups(r1, k)
    C = np.zeros((k, k))
    np.add.at(C, (g0, g1), w)
    rows = C.sum(axis=1, keepdims=True)
    P = np.where(rows > 0, C / np.where(rows > 0, rows, 1), np.nan)
    if np.isnan(P).any():
        idx = np.full(4, np.nan)
    else:
        idx = mobility_indices(P).to_numpy()
    return np.array([slope, intercept + 0.25 * slope, *idx]), P


@dataclass(frozen=True, eq=False)
class FittedMobility:
    """Mobility between an origin and a destination outcome: the rank-rank slope, the expected rank at the origin's 25th
    percentile, the matrix of moves between quantile groups and its mobility indices, with bootstrap standard errors."""

    origin: str
    destination: str
    weights: str | None
    table: pd.DataFrame  # by statistic: estimate, std err, lower, upper
    matrix: pd.DataFrame  # the quantile-group transition matrix
    groups: int
    nobs: int
    draws: int
    seed: int
    alpha: float
    provenance: Any = field(default=None, repr=False)

    @property
    def slope(self) -> float:
        return float(self.table.at["rank-rank slope", "estimate"])

    @property
    def chain(self) -> Any:
        """The quantile-group matrix as a ``MarkovChain``."""
        from .markov_chains import MarkovChain

        return MarkovChain(self.matrix.to_numpy(), states=list(self.matrix.index), method="quantile groups")

    def summary(self) -> Table:
        cols = ["estimate", "std err", f"[{self.alpha / 2:g}", f"{1 - self.alpha / 2:g}]"]
        rows = [[float(v) for v in self.table.loc[m, ["estimate", "std err", "lower", "upper"]]] for m in self.table.index]
        notes = [f"From {self.origin} to {self.destination}{', weighted by ' + self.weights if self.weights else ''}: {self.nobs} units.",
                 "Rank-rank slope: the destination's percentile rank regressed on the origin's (weighted, ties at mid-rank); "
                 "1 - slope is a measure of relative mobility. Rank at the 25th percentile: the expected destination rank of "
                 "a unit at the origin's 25th percentile (absolute upward mobility).",
                 f"Indices of the {self.groups} x {self.groups} matrix of moves between quantile groups: trace (Shorrocks) and "
                 "determinant, 0 for no movement; the eigenvalue index (spectral gap); Bartholomew's mean groups crossed.",
                 (f"Standard errors and percentile intervals from {self.draws} bootstrap draws of the units (seed {self.seed})."
                  if self.draws else "No bootstrap (draws=0): no standard errors.")]
        return Table(cols, rows, index=list(self.table.index), index_name="statistic",
                     title=f"Mobility from {self.origin} to {self.destination}", notes=tuple(notes))

    def matrix_table(self) -> Table:
        M = self.matrix
        return Table([str(c) for c in M.columns], M.to_numpy().tolist(), index=[str(i) for i in M.index], index_name="from \\ to",
                     title=f"Moves between {self.groups} quantile groups")

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        return self.table.copy()

    def plot(self) -> Any:
        from .figures import Figure, Heatmap, Panel

        return Figure((Panel((Heatmap(self.matrix, annotate=self.groups <= 12, fmt=".2f"),), title="Moves between quantile groups",
                             xlabel=self.destination, ylabel=self.origin, legend=False),),
                      title=f"Mobility from {self.origin} to {self.destination}")

    def __repr__(self) -> str:
        return f"<FittedMobility {self.origin} -> {self.destination}: rank-rank slope {self.slope:.4g}>"


@positional(3)
@maturity("experimental")
@api("pymetrix:mobility")
def mobility(data: Dataset, origin: str, destination: str, weights: str | None = None, groups: int = 5, draws: int = 500,
             seed: int = 0, alpha: float = 0.05) -> FittedMobility:
    """Mobility from ``origin`` to ``destination`` (parents' and children's incomes, earnings in two years), unit by unit:
    the rank-rank slope, the expected destination rank at the origin's 25th percentile, and the matrix of moves between
    ``groups`` quantile groups (quintiles by default) with its mobility indices; standard errors and percentile intervals
    from ``draws`` bootstrap resamples of the units (``seed``)."""
    from ._capture import capture
    from . import _micro

    if int(groups) != groups or groups < 2:
        raise SpecificationError(f"groups is a whole number, 2 or more, not {groups!r}")
    if int(draws) != draws or draws < 0:
        raise SpecificationError(f"draws is a whole number, 0 or more, not {draws!r}")
    if not 0 < alpha < 1:
        raise SpecificationError(f"alpha is between 0 and 1, not {alpha!r}")
    names = [origin, destination, *([weights] if weights else [])]
    frame = _micro.columns(data, names, "mobility")
    x0 = _micro.numeric(frame, [origin], "mobility")[:, 0]
    x1 = _micro.numeric(frame, [destination], "mobility")[:, 0]
    w = _weights_of(frame, weights)
    keep = w > 0
    x0, x1, w = x0[keep], x1[keep], w[keep]
    if len(x0) < 2 * groups:
        raise SpecificationError(f"{len(x0)} units: too few for {groups} groups")
    k = int(groups)
    with capture() as caught:
        est, P = _mobility_stats(x0, x1, w, k)
        if draws:
            from ._random import generator

            rng = generator(seed)
            boot = []
            for _ in range(int(draws)):
                i = rng.integers(0, len(x0), len(x0))
                boot.append(_mobility_stats(x0[i], x1[i], w[i], k)[0])
            B = np.array(boot)
            spread = [_interval(B[:, j], alpha) for j in range(B.shape[1])]
        else:
            spread = [(np.nan, np.nan, np.nan)] * len(est)
    labels = ["rank-rank slope", "rank at the 25th percentile", "trace (Shorrocks)", "determinant", "eigenvalue (spectral gap)",
              "Bartholomew"]
    table = pd.DataFrame([[e, *s] for e, s in zip(est, spread)], index=pd.Index(labels, name="statistic"),
                         columns=["estimate", "std err", "lower", "upper"])
    names_g = {5: "quintile", 4: "quartile", 10: "decile"}.get(k, "group")
    lab = [f"{names_g} {i + 1}" for i in range(k)]
    matrix = pd.DataFrame(P, index=pd.Index(lab, name="from"), columns=pd.Index(lab, name="to"))
    spec = {"origin": origin, "destination": destination, "weights": weights, "groups": k, "draws": int(draws), "alpha": alpha}
    prov = _micro.provenance(spec, data, frame[keep], names, caught,
                             {"type": "mobility", "ranks": "weighted percentile ranks, ties at mid-rank",
                              "standard errors": "bootstrap of the units" if draws else "none", "draws": int(draws)},
                             seed=int(seed) if draws else None)
    return FittedMobility(origin, destination, weights, table, matrix, k, int(keep.sum()), int(draws), int(seed), float(alpha), prov)
