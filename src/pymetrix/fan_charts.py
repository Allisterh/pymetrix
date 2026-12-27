"""Fan charts with a judgemental balance of risks: the two-piece normal distribution, as the Bank of England (and the
Riksbank and Norges Bank) publish their forecasts.

    fan = fan_chart(rnd, "cpi", backtest=bt, skew=[0, 0.1, 0.2, 0.3], thresholds=[1.0, 3.0])
    fan.plot()                     # the fan: the darkest band holds 10%, each lighter pair 10% more, 90% in all
    fan.quantiles()                # by period: the 5%, 15%, ..., 95% quantiles
    fan.probabilities()            # by period: the probability of being below 1% and above 3%
    rnd.fan("cpi", uncertainty=0.8, skew=0.2)                 # the same from the round itself

**The two-piece normal** (John 1982; Wallis 2004) joins the left half of a normal with standard deviation sigma1 to
the right half of one with sigma2, at their common mode mu, scaled to integrate to one:

    f(x) = A exp(-(x - mu)^2 / (2 sigma1^2)) for x <= mu,  A exp(-(x - mu)^2 / (2 sigma2^2)) for x >= mu,
    A = sqrt(2 / pi) / (sigma1 + sigma2).

Its distribution function below the mode is 2 sigma1 / (sigma1 + sigma2) Phi((x - mu) / sigma1), so the probability
below the mode is sigma1 / (sigma1 + sigma2); its mean is mu + sqrt(2 / pi) (sigma2 - sigma1) and its variance
(1 - 2 / pi) (sigma2 - sigma1)^2 + sigma1 sigma2. Every function here is in closed form and broadcasts over arrays.

**The Bank's parametrisation** (Britton, Fisher and Whitley 1998, as Wallis 1999 and 2004 set it out): the mode, an
uncertainty sigma and a skew parameter gamma in (-1, 1), with sigma1 = sigma / sqrt(1 + gamma) and sigma2 = sigma /
sqrt(1 - gamma): gamma > 0 puts more probability above the mode (upside risks), and sigma is the standard deviation
there would be without skew. The Bank reports the skew as the mean less the mode (the balance of risks, in the units of
the variable); ``skew_measure="mean-mode"`` (the default) takes the skew that way and ``"gamma"`` as gamma. R's
fanplot (``dsplitnorm``, ``skew=``) computes with the same gamma (its help page writes the two sigmas the other way
round, but its functions agree with these to machine precision).

**The bands.** The Bank's fan shows nine bands of 10% each, the darkest holding the mode: each band is the narrowest
interval with its probability, whose ends have the same density (``bands="highest-density"``, the default:
[mu - k sigma1, mu + k sigma2] with k = Phi^-1((1 + c) / 2), which holds c of the probability). Under skew its tails
are unequal. ``bands="equal-tailed"`` gives central bands instead, from the (1 - c) / 2 and (1 + c) / 2 quantiles,
as fan charts made from percentiles are.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

from ._api import api
from .errors import NotFoundError, SpecificationError
from .output import Table
from ._maturity import maturity
from ._positional import positional

if TYPE_CHECKING:
    from .data import Dataset
    from .figures import Figure

__all__ = ["FanChart", "TwoPieceNormal", "fan_chart", "two_piece_cdf", "two_piece_crps", "two_piece_log_score", "two_piece_pdf",
           "two_piece_quantile", "two_piece_scales"]

_SQRT_2_PI = np.sqrt(2 / np.pi)
_HALF_NORMAL_GAP = 2 * (2 - np.sqrt(2)) / np.sqrt(np.pi)  # E|H - H'| for independent half-normals H, H'
QUANTILES = (0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95)
COVERAGES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
BANDS = ("highest-density", "equal-tailed")
SKEW_MEASURES = ("mean-mode", "gamma")


def _scales(sigma1: Any, sigma2: Any) -> tuple[np.ndarray, np.ndarray]:
    s1, s2 = np.asarray(sigma1, float), np.asarray(sigma2, float)
    if np.any(~(s1 > 0)) or np.any(~(s2 > 0)):
        raise SpecificationError("the two-piece normal's sigma1 and sigma2 must be positive")
    return s1, s2


def two_piece_pdf(x: Any, mode: Any, sigma1: Any, sigma2: Any) -> np.ndarray:
    """The two-piece normal's density at ``x``: sqrt(2 / pi) / (sigma1 + sigma2) exp(-(x - mode)^2 / (2 sigma^2)), with
    sigma1 below the mode and sigma2 above it."""
    s1, s2 = _scales(sigma1, sigma2)
    d = np.asarray(x, float) - np.asarray(mode, float)
    s = np.where(d <= 0, s1, s2)
    return _SQRT_2_PI / (s1 + s2) * np.exp(-0.5 * (d / s) ** 2)


def two_piece_cdf(x: Any, mode: Any, sigma1: Any, sigma2: Any) -> np.ndarray:
    """P(X <= x): 2 sigma1 / (sigma1 + sigma2) Phi((x - mode) / sigma1) below the mode and 1 - 2 sigma2 / (sigma1 +
    sigma2) (1 - Phi((x - mode) / sigma2)) above it."""
    s1, s2 = _scales(sigma1, sigma2)
    d = np.asarray(x, float) - np.asarray(mode, float)
    below = 2 * s1 / (s1 + s2) * ndtr(d / s1)
    above = 1 - 2 * s2 / (s1 + s2) * ndtr(-d / s2)
    return np.where(d <= 0, below, above)


def two_piece_quantile(p: Any, mode: Any, sigma1: Any, sigma2: Any) -> np.ndarray:
    """The ``p`` quantile: mode + sigma1 Phi^-1(p (sigma1 + sigma2) / (2 sigma1)) for p up to sigma1 / (sigma1 +
    sigma2), the probability below the mode, and mode + sigma2 Phi^-1(1 - (1 - p) (sigma1 + sigma2) / (2 sigma2))
    above it."""
    s1, s2 = _scales(sigma1, sigma2)
    p = np.asarray(p, float)
    if np.any((p < 0) | (p > 1)):
        raise SpecificationError("probabilities are between 0 and 1")
    total = s1 + s2
    with np.errstate(divide="ignore", invalid="ignore"):
        below = s1 * ndtri(np.minimum(p * total / (2 * s1), 0.5))
        above = s2 * ndtri(np.maximum(1 - (1 - p) * total / (2 * s2), 0.5))
    return np.asarray(mode, float) + np.where(p <= s1 / total, below, above)


def two_piece_scales(uncertainty: Any, skew: Any = 0.0, skew_measure: str = "mean-mode") -> tuple[np.ndarray, np.ndarray]:
    """(sigma1, sigma2) from the Bank's uncertainty sigma and skew: sigma1 = sigma / sqrt(1 + gamma), sigma2 = sigma /
    sqrt(1 - gamma). ``skew_measure="gamma"`` takes ``skew`` as gamma, in (-1, 1); ``"mean-mode"`` as the mean less the
    mode, sqrt(2 / pi) (sigma2 - sigma1), which is solved for gamma (it rises with gamma from minus to plus infinity,
    so every skew has one gamma; bisection to machine precision)."""
    if skew_measure not in SKEW_MEASURES:
        raise SpecificationError(f"skew_measure is 'mean-mode' or 'gamma', not {skew_measure!r}")
    sigma = np.asarray(uncertainty, float)
    if np.any(~(sigma > 0)):
        raise SpecificationError("the uncertainty (sigma) must be positive")
    skew = np.asarray(skew, float)
    if skew_measure == "gamma":
        gamma = np.broadcast_to(skew, np.broadcast(sigma, skew).shape).astype(float)
        if np.any(~((gamma > -1) & (gamma < 1))):
            raise SpecificationError("gamma is between -1 and 1 (not inclusive)")
    else:
        if not np.all(np.isfinite(skew)):
            raise SpecificationError("the skew (mean less mode) must be a finite number")
        target = np.broadcast_to(skew / sigma / _SQRT_2_PI, np.broadcast(sigma, skew).shape)
        lo, hi = np.full(target.shape, -1.0), np.full(target.shape, 1.0)
        for _ in range(200):  # g(gamma) = 1 / sqrt(1 - gamma) - 1 / sqrt(1 + gamma), increasing; halve until the bracket stops moving
            mid = (lo + hi) / 2
            up = 1 / np.sqrt(1 - mid) - 1 / np.sqrt(1 + mid) < target
            lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
            if np.all((hi - lo) <= 4 * np.finfo(float).eps):
                break
        gamma = (lo + hi) / 2
        if np.any(np.abs(gamma) >= 1):
            raise SpecificationError("the skew is too large for the uncertainty: no two-piece normal has it")
    return sigma / np.sqrt(1 + gamma), sigma / np.sqrt(1 - gamma)


def two_piece_log_score(y: Any, mode: Any, sigma1: Any, sigma2: Any) -> np.ndarray:
    """The log score: log f(y)."""
    s1, s2 = _scales(sigma1, sigma2)
    d = np.asarray(y, float) - np.asarray(mode, float)
    s = np.where(d <= 0, s1, s2)
    return np.log(_SQRT_2_PI / (s1 + s2)) - 0.5 * (d / s) ** 2


def _half_normal_gap(c: np.ndarray) -> np.ndarray:
    """E|H - c| for a standard half-normal H: sqrt(2 / pi) - c + 4 [c+ (Phi(c+) - 1/2) + phi(c+) - phi(0)]."""
    cp = np.maximum(c, 0.0)
    phi = np.exp(-0.5 * cp**2) / np.sqrt(2 * np.pi)
    return _SQRT_2_PI - c + 4 * (cp * (ndtr(cp) - 0.5) + phi - 1 / np.sqrt(2 * np.pi))


def two_piece_crps(y: Any, mode: Any, sigma1: Any, sigma2: Any) -> np.ndarray:
    """The CRPS, E|X - y| - E|X - X'| / 2, in closed form: X is mode - sigma1 H with probability p1 = sigma1 / (sigma1 +
    sigma2) and mode + sigma2 H otherwise (H half-normal), so both expectations are sums of half-normal ones."""
    s1, s2 = _scales(sigma1, sigma2)
    d = np.asarray(y, float) - np.asarray(mode, float)
    p1, p2 = s1 / (s1 + s2), s2 / (s1 + s2)
    to_y = p1 * s1 * _half_normal_gap(-d / s1) + p2 * s2 * _half_normal_gap(d / s2)
    spread = (p1**2 * s1 + p2**2 * s2) * _HALF_NORMAL_GAP + 2 * p1 * p2 * (s1 + s2) * _SQRT_2_PI
    return to_y - 0.5 * spread


@positional()
@dataclass(frozen=True)
class TwoPieceNormal:
    """The two-piece (split) normal distribution with mode ``mode`` and standard deviations ``sigma1`` below it and
    ``sigma2`` above it; the fields may be arrays (one distribution per element). ``TwoPieceNormal.bank(mode,
    uncertainty, skew)`` builds it from the Bank of England's parameters."""
    maturity: ClassVar[str] = "beta"

    mode: Any
    sigma1: Any
    sigma2: Any

    def __post_init__(self) -> None:
        _scales(self.sigma1, self.sigma2)

    @classmethod
    def bank(cls, mode: Any, uncertainty: Any, skew: Any = 0.0, skew_measure: str = "mean-mode") -> TwoPieceNormal:
        """From the mode, the uncertainty sigma and the skew (the mean less the mode, or gamma): see ``two_piece_scales``."""
        s1, s2 = two_piece_scales(uncertainty, skew, skew_measure)
        return cls(mode, s1, s2)

    def pdf(self, x: Any) -> np.ndarray:
        return two_piece_pdf(x, self.mode, self.sigma1, self.sigma2)

    def cdf(self, x: Any) -> np.ndarray:
        return two_piece_cdf(x, self.mode, self.sigma1, self.sigma2)

    def quantile(self, p: Any) -> np.ndarray:
        return two_piece_quantile(p, self.mode, self.sigma1, self.sigma2)

    ppf = quantile

    @property
    def mean(self) -> np.ndarray:
        """mode + sqrt(2 / pi) (sigma2 - sigma1)."""
        return np.asarray(self.mode, float) + _SQRT_2_PI * (np.asarray(self.sigma2, float) - np.asarray(self.sigma1, float))

    @property
    def median(self) -> np.ndarray:
        return self.quantile(0.5)

    @property
    def variance(self) -> np.ndarray:
        """(1 - 2 / pi) (sigma2 - sigma1)^2 + sigma1 sigma2."""
        s1, s2 = np.asarray(self.sigma1, float), np.asarray(self.sigma2, float)
        return (1 - 2 / np.pi) * (s2 - s1) ** 2 + s1 * s2

    @property
    def sd(self) -> np.ndarray:
        return np.sqrt(self.variance)

    @property
    def third_moment(self) -> np.ndarray:
        """The third central moment, sqrt(2 / pi) (sigma2 - sigma1) [(4 / pi - 1) (sigma2 - sigma1)^2 + sigma1 sigma2]."""
        s1, s2 = np.asarray(self.sigma1, float), np.asarray(self.sigma2, float)
        return _SQRT_2_PI * (s2 - s1) * ((4 / np.pi - 1) * (s2 - s1) ** 2 + s1 * s2)

    @property
    def uncertainty(self) -> np.ndarray:
        """The Bank's sigma: sqrt(2 / (1 / sigma1^2 + 1 / sigma2^2))."""
        s1, s2 = np.asarray(self.sigma1, float), np.asarray(self.sigma2, float)
        return np.sqrt(2 / (1 / s1**2 + 1 / s2**2))

    @property
    def gamma(self) -> np.ndarray:
        """The Bank's gamma: (sigma2^2 - sigma1^2) / (sigma1^2 + sigma2^2)."""
        s1, s2 = np.asarray(self.sigma1, float), np.asarray(self.sigma2, float)
        return (s2**2 - s1**2) / (s1**2 + s2**2)

    @property
    def skew(self) -> np.ndarray:
        """The mean less the mode, the Bank's measure of the balance of risks."""
        return self.mean - np.asarray(self.mode, float)

    def band(self, coverage: Any, bands: str = "highest-density") -> tuple[np.ndarray, np.ndarray]:
        """The interval holding ``coverage`` of the probability: the narrowest, around the mode (``"highest-density"``),
        or between the (1 - coverage) / 2 and (1 + coverage) / 2 quantiles (``"equal-tailed"``)."""
        from ._api import check_coverages

        check_coverages(np.atleast_1d(np.asarray(coverage, float)).ravel())
        c = np.asarray(coverage, float)
        if bands == "highest-density":
            k = ndtri((1 + c) / 2)
            mode = np.asarray(self.mode, float)
            return mode - k * np.asarray(self.sigma1, float), mode + k * np.asarray(self.sigma2, float)
        if bands == "equal-tailed":
            return self.quantile((1 - c) / 2), self.quantile((1 + c) / 2)
        raise SpecificationError(f"bands is 'highest-density' or 'equal-tailed', not {bands!r}")

    def log_score(self, y: Any) -> np.ndarray:
        return two_piece_log_score(y, self.mode, self.sigma1, self.sigma2)

    def crps(self, y: Any) -> np.ndarray:
        return two_piece_crps(y, self.mode, self.sigma1, self.sigma2)

    def pit(self, y: Any) -> np.ndarray:
        return self.cdf(y)


# ---------------------------------------------------------------------------------------------
# fan charts


def _pct(p: float) -> str:
    return f"{100 * p:g}%"


@dataclass(frozen=True, eq=False)
class FanChart:
    """A forecast's fan chart: by period, a two-piece normal whose mode is the forecast path, with the uncertainty
    and skew (the balance of risks) of each horizon; its quantiles, bands and the probabilities of being above or
    below thresholds. See ``fan_chart``."""

    variable: str
    parameters: pd.DataFrame  # by period: horizon, mode, uncertainty, skew (mean less mode), gamma, sigma1, sigma2, mean, median, sd
    levels: tuple[float, ...] = QUANTILES
    coverages: tuple[float, ...] = COVERAGES
    thresholds: tuple[float, ...] = ()
    bands: str = "highest-density"
    history: pd.Series | None = field(default=None, repr=False)  # recent actual values, for the chart
    label: str = ""
    provenance: Any = field(default=None, repr=False)  # the forecast's, with the fan's method and where its uncertainty came from
    description: str = ""  # what the variable is, in words (the data's label for it, or the forecast model's)
    note: str = ""  # how the fan was made, in words, under the chart (fan_chart's note)

    stage = "forecast"
    plot_kinds: ClassVar[Mapping[str, str]] = {"fan": "plot"}  # the charts plot_data gives the numbers of

    @property
    def distribution(self) -> TwoPieceNormal:
        """Every period's two-piece normal, as one (array-valued) distribution."""
        p = self.parameters
        return TwoPieceNormal(p["mode"].to_numpy(float), p["sigma1"].to_numpy(float), p["sigma2"].to_numpy(float))

    def quantiles(self, levels: Sequence[float] | None = None) -> pd.DataFrame:
        """The quantiles by period (columns: the levels, 0.05 ... 0.95 by default)."""
        levels = tuple(levels) if levels is not None else self.levels
        d = self.distribution
        return pd.DataFrame({q: d.quantile(q) for q in levels}, index=self.parameters.index)

    def band_edges(self, coverages: Sequence[float] | None = None) -> pd.DataFrame:
        """Each band's lower and upper edge by period (``lo90``, ``hi90``, ...), as the chart draws them."""
        from ._api import check_coverages

        check_coverages(coverages)
        d = self.distribution
        out = {}
        for c in sorted(coverages or self.coverages, reverse=True):
            lo, hi = d.band(c, self.bands)
            out[f"lo{int(round(100 * c))}"], out[f"hi{int(round(100 * c))}"] = lo, hi
        return pd.DataFrame(out, index=self.parameters.index)

    def probabilities(self, thresholds: Sequence[float] | None = None) -> pd.DataFrame:
        """By period, the probability of being below and above each threshold."""
        thresholds = tuple(thresholds) if thresholds is not None else self.thresholds
        if not thresholds:
            raise SpecificationError("give thresholds, e.g. probabilities([1, 3]): the probabilities of being below and above each")
        d = self.distribution
        out = {}
        for t in thresholds:
            below = d.cdf(float(t))
            out[f"P(below {t:g})"], out[f"P(above {t:g})"] = below, 1 - below
        return pd.DataFrame(out, index=self.parameters.index)

    def density(self, period: Any = None, grid: Any = None) -> pd.Series:
        """One period's density (default: the last), on ``grid`` or a grid over its 0.1% to 99.9% quantiles."""
        idx = self.parameters.index
        k = len(idx) - 1 if period is None else idx.get_loc(pd.Period(str(period), freq=idx.freq))
        row = self.parameters.iloc[k]
        d = TwoPieceNormal(row["mode"], row["sigma1"], row["sigma2"])
        x = np.linspace(float(d.quantile(0.001)), float(d.quantile(0.999)), 401) if grid is None else np.asarray(grid, float)
        return pd.Series(d.pdf(x), index=pd.Index(x, name=self.variable), name=str(idx[k]))

    def scores(self, actual: Any) -> pd.DataFrame:
        """Each period's density scored against what happened (a Series by period, or a Dataset holding the variable):
        the outturn, the PIT, the log score and the CRPS; periods without an outturn are left out."""
        if hasattr(actual, "frame") and hasattr(actual, "names"):
            if self.variable not in actual.names:
                raise NotFoundError(f"the data have no {self.variable!r}")
            actual = actual[self.variable]
        y = pd.Series(actual)
        y.index = pd.PeriodIndex(y.index.astype(str), freq=self.parameters.index.freq) if not isinstance(y.index, pd.PeriodIndex) else y.index
        y = y.reindex(self.parameters.index)
        keep = y.notna().to_numpy()
        p = self.parameters[keep]
        v = y[keep].to_numpy(float)
        m, s1, s2 = p["mode"].to_numpy(float), p["sigma1"].to_numpy(float), p["sigma2"].to_numpy(float)
        return pd.DataFrame({"horizon": p["horizon"], "actual": v, "pit": two_piece_cdf(v, m, s1, s2),
                             "log score": two_piece_log_score(v, m, s1, s2), "crps": two_piece_crps(v, m, s1, s2)}, index=p.index)

    def table(self) -> Table:
        """The parameters by period: horizon, mode, uncertainty, skew, the two standard deviations, mean, median."""
        cols = ["horizon", "mode", "uncertainty", "skew", "gamma", "sigma1", "sigma2", "mean", "median", "sd"]
        frame = self.parameters[cols].copy()
        frame.index = frame.index.astype(str)
        return Table.from_frame(frame, title=f"Fan chart of {self.variable}{': ' + self.label if self.label else ''}",
                                notes=self._notes())

    def summary(self) -> Table:
        """The parameters and, with thresholds, the probabilities, by period."""
        cols = ["horizon", "mode", "uncertainty", "skew", "mean", "median"]
        frame = self.parameters[cols].copy()
        if self.thresholds:
            frame = frame.join(self.probabilities())
        frame.index = frame.index.astype(str)
        return Table.from_frame(frame, title=f"Fan chart of {self.variable}{': ' + self.label if self.label else ''}",
                                notes=self._notes())

    def quantile_table(self) -> Table:
        frame = self.quantiles()
        frame.columns = [_pct(q) for q in frame.columns]
        frame.index = frame.index.astype(str)
        return Table.from_frame(frame, title=f"Quantiles of {self.variable}", notes=(
            "Quantiles of each period's two-piece normal; each period's mode is the forecast path.",))

    def probability_table(self) -> Table:
        frame = self.probabilities()
        frame.index = frame.index.astype(str)
        return Table.from_frame(frame, title=f"Probability that {self.variable} is below or above each threshold in each period "
                                             "(each period's own probability, not that of a path over several periods)")

    def _notes(self) -> tuple[str, ...]:
        src = (self.provenance.method.get("uncertainty", "") if self.provenance is not None and hasattr(self.provenance, "method") else "")
        kind = ("the narrowest bands, around the mode (the Bank of England's)" if self.bands == "highest-density"
                else "central bands between equal-tailed quantiles")
        return tuple(x for x in (
            "Two-piece normal: the mode is the forecast path; skew is the mean less the mode (positive: upside risks).",
            f"Uncertainty: {src}." if src else "",
            f"Bands of {', '.join(_pct(c) for c in sorted(self.coverages))}: {kind}.") if x)

    def plot(self, history: int = 16) -> Figure:
        """The fan: the forecast's bands (the darkest the narrowest, around the mode), after the recent history, with
        each threshold as a dashed line. The footnote says how much probability lies outside the widest band, and, when
        the figure is drawn over fewer dates (``span``) or a narrower value range (``ylim``) than the fan, what is cut
        off."""
        from .figures import PALETTE, Fan, Figure, Line, Panel, Rule

        center = self.parameters["mode"]
        edges = self.band_edges()
        cov = tuple(sorted(self.coverages, reverse=True))
        lower = [edges[f"lo{int(round(100 * c))}"] for c in cov]
        upper = [edges[f"hi{int(round(100 * c))}"] for c in cov]
        layers: list[Any] = []
        past = self.history.dropna().iloc[-history:] if self.history is not None and history else None
        if past is not None and len(past):
            last = past.index[-1]
            if last < center.index[0]:  # the fan opens from the last actual value
                start = pd.Series([float(past.iloc[-1])], index=pd.PeriodIndex([last], freq=center.index.freq))
                center = pd.concat([start, center])
                lower = [pd.concat([start, s]) for s in lower]
                upper = [pd.concat([start, s]) for s in upper]
        layers.append(Fan(center, tuple(lower), tuple(upper), cov, label="mode", color=PALETTE[0], start=False))
        if past is not None and len(past):
            layers.append(Line(past, "actual", color="#444444"))
        layers += [Rule(float(t), style="--", color="#888888") for t in self.thresholds]
        described = getattr(self, "description", "")  # (a fan chart saved before descriptions has none)
        title = f"{described + ' (' + self.variable + ')' if described else self.variable}{': ' + self.label if self.label else ''}"
        widest = max(self.coverages)
        footnote = (f"Bands of {_pct(min(self.coverages))} to {_pct(widest)}: the outer {_pct(round(1 - widest, 12))} of "
                    "the probability is not drawn.")
        if getattr(self, "note", ""):  # (a fan chart saved before notes has none)
            footnote = f"{self.note}\n{footnote}"
        return Figure((Panel(tuple(layers), title=title, legend_loc="above"),), footnote=footnote)

    def plot_data(self, kind: str | None = None, **options: Any) -> Any:
        """The fan's numbers as drawn, unrounded (``pymetrix.plot_data``; ``history=``): the actual values, the mode
        and each band's edges (``coverage``), the first forecast period (``forecast_start``). The fan opens from the
        last actual value, so the mode and the bands start there."""
        from .chart_data import plot_data

        return plot_data(self, kind, **options)

    def _plot_meta(self, kind: str, **_: Any) -> dict[str, Any]:
        from .chart_data import units_of

        quantiles = {}
        if self.bands != "highest-density":  # central bands: their edges are quantiles; the narrowest are not
            for c in self.coverages:
                pct = f"{int(round(100 * c))}%"
                quantiles[f"{pct} lower"], quantiles[f"{pct} upper"] = (1 - c) / 2, (1 + c) / 2
        return {"roles": {"actual": "history", "mode": "central"}, "quantiles": quantiles,
                "units": units_of(self.provenance, self.variable), "forecast_start": str(self.parameters.index[0]),
                "transformations": {"mode": "two-piece normal mode (the forecast path)",
                                    "*": f"two-piece normal, {'highest-density' if self.bands == 'highest-density' else 'central'} bands"}}

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        frame = self.parameters.join(self.quantiles().rename(columns=lambda q: f"q{100 * q:g}"))
        return frame.join(self.probabilities()) if self.thresholds else frame

    def __repr__(self) -> str:
        idx = self.parameters.index
        span = f"{idx[0]} to {idx[-1]}" if len(idx) else "empty"
        return f"<FanChart of {self.variable}{' (' + self.label + ')' if self.label else ''}: {span}>"


# ---------------------------------------------------------------------------------------------
# building one


def _source(forecast: Any, variable: str | None) -> tuple[str, pd.Series, pd.Series | None, pd.Series | None, str | None, str, Any]:
    """(variable, path, its standard errors, recent history, last data period, label, provenance) of a forecast: a
    ForecastRound, a forecast Dataset (Estimate > Forecast), a model Solution (its standard errors, when it has no
    ``_se`` column, the standard deviation of its stochastic simulation's draws by period), a DataFrame or a Series."""
    from .forecasting import ForecastRound, _periods, _variables

    if isinstance(forecast, ForecastRound):
        names = forecast.variables
        variable = variable or (names[0] if len(names) == 1 else None)
        if variable is None:
            raise SpecificationError(f"name the variable: the round has {', '.join(names)}")
        if variable not in names:
            raise NotFoundError(f"no {variable!r} in the round; it has {', '.join(names)}")
        se = forecast.paths.get(f"{variable}_se")
        hist = forecast.history[variable] if forecast.history is not None and variable in forecast.history else None
        return variable, forecast.path(variable), se, hist, forecast.data_end, forecast.name, forecast.provenance
    if isinstance(forecast, pd.Series):
        path = forecast.copy()
        path.index = _periods(path.index)
        name = variable or (str(forecast.name) if forecast.name is not None else "forecast")
        return name, path.rename(name), None, None, None, "", None
    frame = forecast.frame if hasattr(forecast, "frame") else forecast
    if not isinstance(frame, pd.DataFrame):
        raise SpecificationError("the forecast is a forecast round, a forecast (a dataset of paths), a DataFrame or a Series")
    frame = frame.copy()
    frame.index = _periods(frame.index)
    prov = getattr(forecast, "provenance", None)
    label = getattr(getattr(forecast, "meta", None), "title", "") or ""
    if "forecast" in frame.columns:  # a single equation's forecast: forecast and se columns
        name = variable or getattr(getattr(forecast, "meta", None), "extra", {}).get("target") or "forecast"
        return name, frame["forecast"].rename(name), frame.get("se"), None, None, label, prov
    names = _variables(frame)
    variable = variable or (names[0] if len(names) == 1 else None)
    if variable is None:
        raise SpecificationError(f"name the variable: the forecast has {', '.join(names)}")
    if variable not in frame.columns:
        raise NotFoundError(f"the forecast has no {variable!r}; it has {', '.join(names)}")
    path, se = frame[variable].rename(variable), frame.get(f"{variable}_se")
    sims = getattr(forecast, "simulation", None)  # a model solution's stochastic simulation: its draws' spread by period
    if se is None and sims is not None and variable in getattr(sims, "names", ()):
        draws = sims.values[:, :, list(sims.names).index(variable)]
        solved = _periods(pd.Index(sims.periods))
        se = pd.Series(np.nanstd(draws, axis=0, ddof=1), index=solved, name=f"{variable}_se")
        path = path.reindex(solved)  # the solved periods: the history before them is the data's
    return variable, path, se, None, None, label, prov


def _by_period(value: Any, index: pd.PeriodIndex, horizons: np.ndarray, what: str) -> np.ndarray:
    """A number, one value per period (a sequence), a mapping of period or horizon to value, or a Series, as an array
    over ``index``."""
    if value is None:
        raise SpecificationError(f"give the {what}")
    if np.isscalar(value):
        return np.full(len(index), float(value))
    if isinstance(value, pd.Series) or isinstance(value, Mapping):
        items = dict(value.items()) if isinstance(value, pd.Series) else dict(value)
        out = np.full(len(index), np.nan)
        for k, v in items.items():
            if isinstance(k, (int, np.integer)) and not isinstance(k, bool):
                hit = np.flatnonzero(horizons == int(k))
                if not len(hit):
                    raise NotFoundError(f"the {what} names horizon {k}; the fan's horizons are {horizons[0]} to {horizons[-1]}")
                out[hit] = float(v)
            else:
                period = pd.Period(str(k), freq=index.freq)
                if period not in index:
                    raise NotFoundError(f"the {what} names {period}, not a period of the forecast ({index[0]} to {index[-1]})")
                out[index.get_loc(period)] = float(v)
        if np.isnan(out).any():  # a mapping leaves the skew of the periods it does not name at zero
            if what == "skew":
                out = np.nan_to_num(out, nan=0.0)
            else:
                missing = [str(index[i]) for i in np.flatnonzero(np.isnan(out))]
                raise SpecificationError(f"the {what} has no value for {', '.join(missing)}")
        return out
    values = np.asarray(list(value), float)
    if len(values) != len(index):
        raise SpecificationError(f"give one {what} per forecast period ({len(index)}), or one number for all; got {len(values)}")
    return values


def _backtest_rmse(backtest: Any, variable: str, horizons: np.ndarray) -> tuple[np.ndarray, dict[int, int]]:
    """The backtest's RMSE of ``variable`` at each horizon, and how many errors each rests on."""
    scores = backtest.scores([variable])
    if scores.empty:
        raise NotFoundError(f"the backtest has no forecast errors of {variable!r}")
    by_h = scores.xs(variable, level=0)
    missing = sorted({int(h) for h in horizons} - {int(h) for h in by_h.index})
    if missing:
        raise SpecificationError(f"the backtest has no errors of {variable} at horizon {', '.join(map(str, missing))} "
                                 f"(it goes to {int(by_h.index.max())}): run it with a longer horizon, or give the uncertainty")
    rmse = np.array([float(by_h.loc[int(h), "RMSE"]) for h in horizons])
    return rmse, {int(h): int(by_h.loc[int(h), "n"]) for h in horizons}


@maturity("beta")
@positional(2)
@api("pymetrix:fan_chart")
def fan_chart(forecast: Any, variable: str | None = None, uncertainty: Any = None, skew: Any = 0.0,
              backtest: Any = None, skew_measure: str = "mean-mode", thresholds: Sequence[float] | float | None = None,
              bands: str = "highest-density", coverages: Sequence[float] = COVERAGES,
              quantiles: Sequence[float] = QUANTILES, data: Dataset | None = None, label: str = "", note: str = "") -> FanChart:
    """A fan chart of a forecast with a judgemental balance of risks: each period's two-piece normal has the forecast
    path as its mode, an uncertainty and a skew (Britton, Fisher and Whitley 1998; see the module notes).

    ``forecast`` is a forecast round (``ForecastRound``), a forecast (the dataset Estimate > Forecast makes), a
    DataFrame of paths or a Series; ``variable`` picks one of its variables. The uncertainty sigma of each period comes
    from, in turn: ``uncertainty`` (one number, one per period, or a mapping of period or horizon to value); the root
    mean squared error at each horizon of a ``backtest`` of the variable, as the Bank of England sets its uncertainty
    from its past forecast errors; or the forecast's own standard errors. ``skew`` (one number, one per period, or a
    mapping; zero elsewhere) is the judgement: the mean less the mode (``skew_measure="mean-mode"``, the Bank's
    measure), or the Bank's gamma (``"gamma"``).

    The horizon of each period counts from the last period of data: the round's, else the last value of the
    variable in ``data``, else the period before the forecast starts. ``thresholds`` adds the probabilities of being
    below and above each; ``quantiles`` sets the quantile table, ``coverages`` the bands of the chart (10% to 90% in
    steps of 10%, as the Bank's) and ``bands`` their kind: ``"highest-density"`` (the Bank's: the narrowest band with
    each probability, around the mode) or ``"equal-tailed"`` (between quantiles). ``data`` also gives the history the
    chart starts from. ``note`` says how the fan was made, under the chart (model-based uncertainty with a judgemental
    skew, say)."""
    from ._capture import input_provenance

    if bands not in BANDS:
        raise SpecificationError(f"bands is 'highest-density' or 'equal-tailed', not {bands!r}")
    if skew_measure not in SKEW_MEASURES:
        raise SpecificationError(f"skew_measure is 'mean-mode' or 'gamma', not {skew_measure!r}")
    coverages = tuple(sorted(float(c) for c in coverages))
    levels = tuple(sorted(float(q) for q in quantiles))
    if any(not 0 < c < 1 for c in coverages) or not coverages:
        raise SpecificationError("coverages are between 0 and 1, e.g. 0.9 for a 90% band")
    if any(not 0 < q < 1 for q in levels) or not levels:
        raise SpecificationError("quantiles are between 0 and 1")
    thresholds = () if thresholds is None else ((float(thresholds),) if np.isscalar(thresholds) else tuple(float(t) for t in thresholds))
    variable, path, se, history, data_end, source_label, base = _source(forecast, variable)
    path = path.dropna()
    if path.empty:
        raise SpecificationError(f"the forecast of {variable} has no values")
    index = pd.PeriodIndex(path.index)
    if data is not None and data.time_axis is not None and variable in data.names:
        past = data[variable].dropna()
        past = past[past.index < index[0]]
        if len(past):
            history = past.iloc[-16:]
            data_end = data_end or str(past.index[-1])
    origin = pd.Period(data_end, freq=index.freq) if data_end else index[0] - 1
    horizons = np.array([(p - origin).n for p in index])
    if np.any(horizons < 1):
        raise SpecificationError(f"the forecast starts at or before the last period of data ({origin})")
    resolved: dict[str, Any] = {}
    if uncertainty is not None:
        sigma = _by_period(uncertainty, index, horizons, "uncertainty")
        source = "given"
    elif backtest is not None:
        sigma, counts = _backtest_rmse(backtest, variable, horizons)
        source = f"the RMSE by horizon of the backtest {backtest.label}".rstrip() if getattr(backtest, "label", "") else "the RMSE by horizon of the backtest"
        resolved["errors by horizon"] = counts
    elif se is not None and pd.Series(se).reindex(index).notna().all():
        sigma = pd.Series(se).reindex(index).to_numpy(float)
        source = "the forecast's standard errors"
    else:
        raise SpecificationError("give the uncertainty (a number, or one per period), or a backtest whose errors set it: "
                                 f"the forecast of {variable} has no standard errors")
    if source != "given":
        resolved["uncertainty"] = {str(p): float(s) for p, s in zip(index, sigma, strict=True)}
    if np.any(~(sigma > 0)):
        raise SpecificationError("the uncertainty must be positive in every period")
    skews = _by_period(skew, index, horizons, "skew")
    s1, s2 = two_piece_scales(sigma, skews, skew_measure)
    d = TwoPieceNormal(path.to_numpy(float), s1, s2)
    params = pd.DataFrame({"horizon": horizons, "mode": d.mode, "uncertainty": sigma, "skew": d.skew, "gamma": d.gamma,
                           "sigma1": s1, "sigma2": s2, "mean": d.mean, "median": d.median, "sd": d.sd}, index=index)
    params.index.name = path.index.name or "time"
    method = {"fan": "two-piece normal around the forecast path (Britton, Fisher and Whitley 1998)",
              "uncertainty": source, "skew": f"judgement, as {'the mean less the mode' if skew_measure == 'mean-mode' else 'gamma'}",
              "bands": f"{'highest-density (narrowest, around the mode)' if bands == 'highest-density' else 'equal-tailed'}, "
                       f"{', '.join(_pct(c) for c in coverages)}"}
    spec = {"type": "fan chart", "variable": variable, "periods": [str(index[0]), str(index[-1])], "skew_measure": skew_measure,
            "thresholds": list(thresholds), "bands": bands}
    if backtest is not None and source.startswith("the RMSE") and getattr(backtest, "provenance", None) is not None:
        method["backtest"] = dict(getattr(backtest.provenance, "spec", {}) or {})
    prov = input_provenance(spec, method, wraps="pymetrix.fan_chart", base=base if hasattr(base, "method") else None)
    if prov is not None and resolved:
        prov = replace(prov, resolved={**dict(getattr(prov, "resolved", None) or {}), **resolved})
    return FanChart(variable, params, levels, coverages, thresholds, bands,
                    history.rename(variable) if history is not None else None, label or source_label, prov,
                    _description(forecast, variable, data), note)


def _description(forecast: Any, variable: str, data: Any) -> str:
    """The variable in words: the data's label for it, else the forecast model's (a model solution's), else ""."""
    found = getattr((getattr(data, "variables", None) or {}).get(variable), "label", "") if data is not None else ""
    if not found:
        found = (getattr(getattr(forecast, "model", None), "labels", None) or {}).get(variable, "")
        found = found.get("label", "") if isinstance(found, Mapping) else found
    return str(found or "")
