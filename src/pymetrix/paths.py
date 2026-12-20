"""Simulated paths: draws of one or more series that each meet their constraints, from a disaggregation or a
reconciliation.

    paths = fit.draws(draws=1000, parameters=True, seed=1)     # FittedDisaggregation
    paths = rec.draws(draws=500, seed=1)                       # Reconciliation with a covariance
    paths.quantiles([0.05, 0.5, 0.95]); paths.check(); paths.to_dataset(quarterly, draw=17)

``values`` has one row per draw and one column per (series, period). Each draw meets the hard constraints it was
drawn under (``check()`` gives the largest gap over all draws, zero to rounding). The seed, the random generator and
whether parameters were drawn are in the provenance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from .errors import NotFoundError, SpecificationError
from .output import Table

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["Paths"]


@dataclass(frozen=True, eq=False)
class Paths:
    """``values``: draws by (series, period), the series stacked one after another over ``index``. ``point``: the
    point estimate the draws are spread around. ``G``, ``g``: the hard constraints each draw meets (``check``).
    ``parameters``: what was drawn besides the errors (empty: the parameters were held at their estimates).
    ``indicators``: the series the model that drew them conditioned on (a disaggregation's indicators)."""

    values: np.ndarray
    names: tuple[str, ...]
    index: pd.PeriodIndex
    point: np.ndarray
    seed: int | None = None
    parameters: tuple[str, ...] = ()
    source: str = ""
    G: np.ndarray | None = field(default=None, repr=False)
    g: np.ndarray | None = field(default=None, repr=False)
    notes: tuple[str, ...] = ()
    provenance: Any = None
    indicators: tuple[str, ...] = ()  # the imputation model's indicator series (for Rubin's rules in ``propagate``)

    def __post_init__(self) -> None:
        values = np.atleast_2d(np.asarray(self.values, dtype=float))
        n = len(self.names) * len(self.index)
        if values.shape[1] != n:
            raise SpecificationError(f"values have a column per series and period ({n}), not {values.shape[1]}")
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "names", tuple(self.names))
        object.__setattr__(self, "index", pd.PeriodIndex(self.index))
        object.__setattr__(self, "point", np.asarray(self.point, dtype=float).ravel())
        object.__setattr__(self, "indicators", tuple(self.indicators))

    @classmethod
    def from_draws(cls, draws: Any, index: Any = None, *, point: Any = None, seed: int | None = None, source: str = "") -> Paths:
        """Paths from simulated draws made elsewhere (a forecast's simulated paths, scenarios): ``draws`` is
        ``{series: draws by periods}`` (arrays or DataFrames whose columns are the periods), ``index`` the periods
        (taken from the DataFrames' columns when not given). ``point``: ``{series: values by period}`` (default: the
        draws' mean). No constraints are attached; ``reconcile_paths`` adds them."""
        if not isinstance(draws, dict) or not draws:
            raise SpecificationError("draws is {series: draws by periods}")
        names = list(draws)
        blocks = [np.atleast_2d(np.asarray(draws[n], dtype=float)) for n in names]
        if index is None:
            first = draws[names[0]]
            if not isinstance(first, pd.DataFrame):
                raise SpecificationError("give index (the periods) when the draws are arrays")
            index = first.columns
        index = pd.PeriodIndex(index)
        shapes = {b.shape for b in blocks}
        if len(shapes) != 1 or next(iter(shapes))[1] != len(index):
            raise SpecificationError(f"each series' draws are draws by {len(index)} periods, the same number of draws each")
        values = np.hstack(blocks)
        if point is None:
            centre = values.mean(axis=0)
        else:
            centre = np.concatenate([np.asarray(point[n], dtype=float).ravel() for n in names])
            if centre.size != values.shape[1]:
                raise SpecificationError("point has a value per series and period")
        return cls(values, tuple(names), index, centre, seed, (), source or "draws")

    @property
    def draws(self) -> int:
        return self.values.shape[0]

    def _block(self, name: str | None) -> np.ndarray:
        if name is None:
            if len(self.names) != 1:
                raise SpecificationError(f"these paths hold {', '.join(self.names)}: name one")
            name = self.names[0]
        if name not in self.names:
            raise NotFoundError(f"no series {name!r} in these paths; they hold {', '.join(self.names)}")
        n = len(self.index)
        j = self.names.index(name)
        return self.values[:, j * n : (j + 1) * n]

    def frame(self, name: str | None = None) -> pd.DataFrame:
        """One series' draws: a column per draw, a row per period (the only series when there is one)."""
        return pd.DataFrame(self._block(name).T, index=self.index, columns=[f"draw {i + 1}" for i in range(self.draws)])

    def mean(self) -> pd.DataFrame:
        """The draws' mean, by period and series."""
        n = len(self.index)
        m = self.values.mean(axis=0)
        return pd.DataFrame({c: m[j * n : (j + 1) * n] for j, c in enumerate(self.names)}, index=self.index)

    def quantiles(self, q: Any = (0.05, 0.5, 0.95), name: str | None = None) -> pd.DataFrame:
        """The draws' quantiles by period: a column per quantile (one series), or per (series, quantile)."""
        qs = np.atleast_1d(np.asarray(q, dtype=float))
        if np.any((qs < 0) | (qs > 1)):
            raise SpecificationError("quantiles are between 0 and 1")
        names = [name] if name is not None else list(self.names)
        parts = {(c, float(p)): np.quantile(self._block(c), p, axis=0) for c in names for p in qs}
        if len(names) == 1:
            return pd.DataFrame({p: v for (_, p), v in parts.items()}, index=self.index)
        return pd.DataFrame(parts, index=self.index)

    def check(self) -> float:
        """The largest gap, over all draws, from the hard constraints they were drawn under (zero to rounding)."""
        if self.G is None or not len(self.g):
            return 0.0
        return float(np.max(np.abs(self.values @ self.G.T - self.g)))

    def to_dataset(self, high: Dataset, draw: int, name: str | None = None) -> Dataset:
        """``high`` with one draw (counting from 1) written over the series' periods (as ``name`` when there is one
        series), those periods flagged ``estimated``: one possible history, to run an analysis on."""
        from .data import Dataset
        from .metadata import Status

        if not 1 <= int(draw) <= self.draws:
            raise SpecificationError(f"draw is from 1 to {self.draws}, not {draw}")
        if name is not None and len(self.names) != 1:
            raise SpecificationError("name renames a single series; these paths hold several")
        n = len(self.index)
        span = (self.index[0], self.index[-1])
        series = {(name or c): pd.Series(self.values[int(draw) - 1, j * n : (j + 1) * n], index=self.index)
                  for j, c in enumerate(self.names)}
        out = high.with_series(within=span, **series)
        flags = out.flags.copy() if out.flags is not None else pd.DataFrame(index=out.frame.index)
        where = out.frame.index.get_indexer(self.index)
        rows = out.frame.index[where[where >= 0]]
        for target in series:
            if target not in flags.columns:
                flags[target] = pd.Series(None, index=out.frame.index, dtype=object)
            flags.loc[rows, target] = Status.ESTIMATED.value
        return Dataset(out.frame, out.axes, out.variables, flags, out.meta)

    def propagate(self, estimator: Any, data: Dataset, *, draws: int | None = None, statistic: Any = None,
                  variables: Any = None) -> Any:
        """Run ``estimator`` on each draw's history (``to_dataset(data, draw)``) and on the point path: a
        ``PathSensitivity`` with the estimates' spread between draws next to their standard errors within them.

        ``estimator``: an ``Equation`` or a formula (estimated with its default method), or a callable taking a dataset
        and returning a fit with ``params``. ``draws``: how many (the first ``draws``; all by default). ``statistic``:
        a callable taking the fit and returning named numbers (a forecast, an impulse response at some horizons) in
        place of the coefficients; then there are no within-draw standard errors. ``variables``: the analysis
        variables, for a callable estimator (read from the formula otherwise).

        **Sensitivity analysis or multiple imputation.** Rubin's rules (``combined()``) are applied only when the draws
        include the imputation model's parameters (``draws(parameters=True)``), every analysis variable other than the
        drawn series was one of its indicators, and the estimator reports standard errors. Otherwise the regression of
        a drawn series on a variable the imputation did not condition on is attenuated, and the between-draw spread
        is not a valid imputation variance: the result is labelled a sensitivity analysis, says why, and gives the
        spread without a combined standard error."""
        from .disaggregation_study import propagate

        return propagate(self, estimator, data, draws=draws, statistic=statistic, variables=variables)

    def summary(self) -> Table:
        """By series: the draws' mean, median and 90% band at the first, middle and last period, and the notes."""
        rows, index = [], []
        n = len(self.index)
        for c in self.names:
            block = self._block(c)
            for i in sorted({0, n // 2, n - 1}):
                lo, med, hi = np.quantile(block[:, i], [0.05, 0.5, 0.95])
                rows.append([float(self.point[self.names.index(c) * n + i]), float(block[:, i].mean()), float(med), float(lo), float(hi)])
                index.append(f"{c} {self.index[i]}")
        notes = [f"{self.draws} draws from {self.source}" + (f", seed {self.seed}" if self.seed is not None else ""),
                 ("Parameters drawn: " + ", ".join(self.parameters)) if self.parameters else "Parameters held at their estimates",
                 f"Every draw meets the hard constraints to within {self.check():.2e}", *self.notes]
        return Table(["point estimate", "mean", "median", "5%", "95%"], rows, index=index, title="Simulated paths", notes=notes)

    def plot(self) -> Any:
        """Each series' point estimate with its 50% and 90% bands."""
        from .figures import Band, Figure, Line, Panel

        panels = []
        n = len(self.index)
        for j, c in enumerate(self.names):
            q = self.quantiles((0.05, 0.25, 0.5, 0.75, 0.95), name=c)
            point = pd.Series(self.point[j * n : (j + 1) * n], index=self.index)
            layers = (Band(q[0.05], q[0.95], "90%"), Band(q[0.25], q[0.75], "50%"), Line(point, c))
            panels.append(Panel(layers, title=c))
        return Figure(tuple(panels))

    def __repr__(self) -> str:
        return (f"<Paths: {self.draws} draws of {', '.join(self.names)}, {self.index[0]} to {self.index[-1]}"
                + (f", seed {self.seed}" if self.seed is not None else "") + ">")

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()
