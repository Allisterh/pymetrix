"""Simulated paths: draws of one or more series that each meet their constraints, from a disaggregation or a
reconciliation.

    paths = fit.draws(draws=1000, parameters=True, seed=1)     # FittedDisaggregation
    paths = rec.draws(draws=500, seed=1)                       # Reconciliation with a covariance
    paths.quantiles([0.05, 0.5, 0.95]); paths.check(); paths.to_dataset(quarterly, draw=17)
    paths.plot_data()                                          # the fan's numbers: point, 50% and 90% bands
    save_result(paths, "p.pymxr"); Paths.from_saved(load_result("p.pymxr"))   # the same draws, labels and point

``values`` has one row per draw and one column per (series, period). Each draw meets the hard constraints it was
drawn under (``check()`` gives the largest gap over all draws, zero to rounding). The seed, the random generator and
whether parameters were drawn are in the provenance.

A saved copy (``save_result``) keeps every draw unrounded in its "Draws" view (a row per draw, by its label; a column
per series and period) and the draw labels, periods, point, source, seed and constraints in its record, so
``Paths.from_saved`` gives back the same draws, still paired across series, and ``aggregate_paths`` works on them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from ._maturity import maturity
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
    draw_labels: tuple[Any, ...] = ()  # each draw's label, as given (``from_draws`` with DataFrames); empty: numbered

    plot_kinds: ClassVar[Mapping[str, str]] = {"fan": "plot"}  # the charts plot_data gives the numbers of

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
        object.__setattr__(self, "draw_labels", tuple(self.draw_labels))
        if self.draw_labels and len(self.draw_labels) != values.shape[0]:
            raise SpecificationError(f"give one label per draw ({values.shape[0]}), not {len(self.draw_labels)}")

    @classmethod
    def from_draws(cls, draws: Any, index: Any = None, *, point: Any = None, seed: int | None = None, source: str = "") -> Paths:
        """Paths from simulated draws made elsewhere (a forecast's simulated paths, scenarios): ``draws`` is
        ``{series: draws by periods}``, ``index`` the periods (taken from the first DataFrame's columns when not
        given). ``point``: ``{series: values by period}`` (default: the draws' mean). No constraints are attached;
        ``reconcile_paths`` adds them.

        Give the draws either all as arrays or all as DataFrames, not a mix. Arrays are taken as they come: row i of
        every series is draw i, column j is period j of ``index``. DataFrames are matched by their labels: each
        one's columns (periods) and rows (draw labels) are put in the order of ``index`` and of the first
        DataFrame's rows, so a frame whose rows or columns come in another order is lined up rather than paired
        by position. Every frame must have the same periods and the same draw labels, each once; otherwise the
        series and the axis that differ are named. The draw labels are kept (``draw_labels``, the columns of
        ``frame``), through ``reconcile_paths`` and ``aggregate``. A labelled ``point`` (a Series by period) is lined
        up the same way. The inputs are not changed."""
        if not isinstance(draws, dict) or not draws:
            raise SpecificationError("draws is {series: draws by periods}")
        names = list(draws)
        frames = [isinstance(draws[n], pd.DataFrame) for n in names]
        if any(frames) and not all(frames):
            mixed = ", ".join(n for n, f in zip(names, frames) if not f)
            raise SpecificationError(
                f"give the draws all as DataFrames (matched by their labels) or all as arrays (taken by position), "
                f"not both: {mixed} {'is an array' if mixed.count(',') == 0 else 'are arrays'}")
        labels: tuple[Any, ...] = ()
        if all(frames):
            first = draws[names[0]]
            labels = tuple(first.index)
            index = _periods(first.columns, names[0]) if index is None else pd.PeriodIndex(index)
            rows = first.index
            blocks = [_aligned(draws[n], n, index, rows) for n in names]
        else:
            if index is None:
                raise SpecificationError("give index (the periods) when the draws are arrays")
            index = pd.PeriodIndex(index)
            blocks = [np.atleast_2d(np.asarray(draws[n], dtype=float)) for n in names]
        shapes = {b.shape for b in blocks}
        if len(shapes) != 1 or next(iter(shapes))[1] != len(index):
            raise SpecificationError(f"each series' draws are draws by {len(index)} periods, the same number of draws each")
        values = np.hstack(blocks)
        if point is None:
            centre = values.mean(axis=0)
        else:
            missing = [n for n in names if n not in point]
            if missing:
                raise SpecificationError(f"point has no values for {', '.join(missing)}")
            centre = np.concatenate([_point(point[n], n, index) for n in names])
            if centre.size != values.shape[1]:
                raise SpecificationError("point has a value per series and period")
        return cls(values, tuple(names), index, centre, seed, (), source or "draws", draw_labels=labels)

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

    @property
    def labels(self) -> list[Any]:
        """Each draw's label: those given (``draw_labels``), or "draw 1", "draw 2", ..."""
        return list(self.draw_labels) if self.draw_labels else [f"draw {i + 1}" for i in range(self.draws)]

    def frame(self, name: str | None = None) -> pd.DataFrame:
        """One series' draws: a column per draw (by its label), a row per period (the only series when there is one)."""
        return pd.DataFrame(self._block(name).T, index=self.index, columns=self.labels)

    def aggregate(self, freq: str, rules: Any, *, partial: str = "raise", actual: Any = None,
                  ratios: Any = None) -> Any:
        """Each draw aggregated to ``freq`` (a fiscal year "Y-JUN", calendar years "Y", quarters "Q"), by the
        caller's ``rules``, with a coverage table: see ``pymetrix.path_aggregation.aggregate_paths``."""
        from .path_aggregation import aggregate_paths

        return aggregate_paths(self, freq, rules, partial=partial, actual=actual, ratios=ratios)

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
            layers = (Band(q[0.05], q[0.95], "90%", coverage=0.9), Band(q[0.25], q[0.75], "50%", coverage=0.5),
                      Line(point, c))
            panels.append(Panel(layers, title=c))
        return Figure(tuple(panels))

    def plot_data(self, kind: str | None = None, **options: Any) -> Any:
        """The fan's numbers as drawn, unrounded (``pymetrix.plot_data``): by series, the point estimate (role
        "central") and the draws' 90% and 50% bands (roles "lower" and "upper", with their coverage and quantiles)."""
        from .chart_data import plot_data

        return plot_data(self, kind, **options)

    def _plot_meta(self, kind: str, **_: Any) -> dict[str, Any]:
        quantiles = {"90% lower": 0.05, "90% upper": 0.95, "50% lower": 0.25, "50% upper": 0.75}
        return {"roles": dict.fromkeys(self.names, "central"), "quantiles": quantiles,
                "transformations": {**dict.fromkeys(self.names, ""), "*": "quantiles of the simulated draws"}}

    def draws_table(self) -> Table:
        """Every draw, unrounded: a row per draw (by its label), a column per series and period ("x 2026Q1"),
        the series one after another as in ``values``. A saved copy keeps the draws this way (``from_saved``)."""
        columns = [f"{c} {p}" for c in self.names for p in self.index]
        return Table(columns, self.values.tolist(), index=[str(v) for v in self.labels], title="Draws",
                     notes=(f"{self.draws} draws of {', '.join(self.names)}, unrounded",), index_name="draw")

    def to_record(self) -> dict[str, Any]:
        """What a saved copy needs besides its "Draws" view to give back these paths (``from_saved``): the series,
        periods, draw labels, point, source, seed and constraints; JSON-ready."""
        return {"kind": type(self).__name__, "record_version": 1, "paths": _record(self)}

    @classmethod
    @maturity("experimental")
    def from_saved(cls, saved: Any) -> Paths:
        """The paths a saved result holds (``load_result``, or the file's path): a saved ``Paths``, or a saved
        ``PathAggregation``'s aggregated paths. The draws (unrounded, each draw's series and periods still together),
        draw labels, periods, series, point, source, seed and constraints are as saved; the provenance is the saved
        result's (``saved.provenance``), not given back here."""
        from .saved import SavedResult, load_result

        if not isinstance(saved, SavedResult):
            saved = load_result(saved)
        meta = (saved.record or {}).get("paths")
        if not isinstance(meta, Mapping):
            raise NotFoundError(f"the saved {saved.kind or 'result'} holds no paths (saved before pymetrix kept the draws, "
                                "or not a Paths or PathAggregation)")
        table = next((v for title, v in saved.views if title == "Draws"), None)
        if table is None:
            raise NotFoundError(f"the saved {saved.kind} has no Draws view")
        names = tuple(str(n) for n in meta["names"])
        index = pd.PeriodIndex(list(meta["periods"]), freq=meta["freq"])
        columns = [f"{c} {p}" for c in names for p in index]
        if list(table.columns) != columns:
            raise SpecificationError(f"the saved {saved.kind}'s Draws view does not match its series and periods")
        values = np.array([[np.nan if v is None else v for v in row] for row in table.rows], dtype=float)
        values = values.reshape(len(table.rows), len(columns))
        point = np.array([np.nan if v is None else v for v in meta["point"]], dtype=float)
        G = None if meta.get("G") is None else np.array(meta["G"], dtype=float).reshape(-1, len(columns))
        g = None if meta.get("g") is None else np.array(meta["g"], dtype=float)
        return cls(values, names, index, point, meta.get("seed"), tuple(meta.get("parameters", ())), str(meta.get("source", "")),
                   G, g, tuple(meta.get("notes", ())), None, tuple(meta.get("indicators", ())), tuple(meta.get("draw_labels", ())))

    def __repr__(self) -> str:
        return (f"<Paths: {self.draws} draws of {', '.join(self.names)}, {self.index[0]} to {self.index[-1]}"
                + (f", seed {self.seed}" if self.seed is not None else "") + ">")

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


def _label_json(v: Any) -> Any:
    """A draw label as JSON keeps it: text and numbers as they are, anything else as text."""
    if isinstance(v, np.generic):
        v = v.item()
    return v if isinstance(v, (str, bool, int, float)) else str(v)


def _record(paths: Paths) -> dict[str, Any]:
    """``paths`` without their draws, JSON-ready (a saved copy's record; the draws are its "Draws" view)."""
    def numbers(a: np.ndarray) -> list[Any]:
        return [None if np.isnan(v) else float(v) for v in np.asarray(a, dtype=float).ravel()]

    out = {"names": list(paths.names), "periods": [str(p) for p in paths.index], "freq": paths.index.freqstr,
           "draw_labels": [_label_json(v) for v in paths.draw_labels], "point": numbers(paths.point),
           "source": paths.source, "seed": None if paths.seed is None else int(paths.seed),
           "parameters": list(paths.parameters), "notes": [str(n) for n in paths.notes],
           "indicators": list(paths.indicators), "draws": paths.draws}
    if paths.G is not None and paths.g is not None:
        out["G"], out["g"] = numbers(paths.G), numbers(paths.g)
    return out


def _periods(labels: Any, name: str, freq: str | None = None) -> pd.PeriodIndex:
    """A frame's column labels as periods (strings or dates read at ``freq`` when given), or a SpecificationError
    naming the series."""
    if isinstance(labels, pd.PeriodIndex):
        return labels
    try:
        if freq is not None:
            return pd.PeriodIndex([pd.Period(v, freq=freq) for v in labels])
        return pd.PeriodIndex([v if isinstance(v, pd.Period) else pd.Period(v) for v in labels])
    except (TypeError, ValueError) as e:
        raise SpecificationError(f"{name}: the columns are the periods, and these are not ({e})") from None


def _aligned(frame: pd.DataFrame, name: str, index: pd.PeriodIndex, rows: pd.Index) -> np.ndarray:
    """``frame``'s values with its columns in the order of ``index`` and its rows in the order of ``rows``, matched
    by label; a SpecificationError naming the series and the axis when the labels are not the same set, each once."""
    cols = frame.columns if isinstance(frame.columns, pd.PeriodIndex) else _periods(frame.columns, name, index.freqstr)
    if cols.freqstr != index.freqstr:
        raise SpecificationError(f"{name}: the periods are {cols.freqstr}, not {index.freqstr} as the others")
    for axis, have, want in (("periods (columns)", cols, index), ("draws (rows)", frame.index, rows)):
        if have.has_duplicates:
            dup = sorted({str(v) for v in have[have.duplicated()]})[:3]
            raise SpecificationError(f"{name}: the {axis} repeat {', '.join(dup)}")
        if len(have) != len(want) or not have.isin(want).all() or not want.isin(have).all():
            extra = [str(v) for v in have.difference(want)][:3]
            lacking = [str(v) for v in want.difference(have)][:3]
            detail = "; ".join(x for x in (f"extra {', '.join(extra)}" if extra else "",
                                           f"missing {', '.join(lacking)}" if lacking else "") if x)
            raise SpecificationError(f"{name}: the {axis} are not the same as the others' ({detail or 'they differ'})")
    out = frame.copy()
    out.columns = cols
    return np.asarray(out.loc[rows, index], dtype=float)


def _point(values: Any, name: str, index: pd.PeriodIndex) -> np.ndarray:
    """A series' point values by period: a Series with period labels is lined up with ``index``; arrays by position."""
    if isinstance(values, pd.Series) and not isinstance(values.index, pd.RangeIndex):
        have = _periods(values.index, name, index.freqstr)
        s = pd.Series(np.asarray(values, dtype=float), index=have)
        if have.has_duplicates or len(have) != len(index) or not have.isin(index).all():
            raise SpecificationError(f"{name}: point's periods are not the draws' periods")
        return s.loc[index].to_numpy()
    return np.asarray(values, dtype=float).ravel()
