"""Simulated paths: draws of one or more series that each meet their constraints, from a disaggregation or a
reconciliation.

    paths = fit.draws(draws=1000, parameters=True, seed=1)     # FittedDisaggregation
    paths = rec.draws(draws=500, seed=1)                       # Reconciliation with a covariance
    paths.quantiles([0.05, 0.5, 0.95]); paths.check(); paths.to_dataset(quarterly, draw=17)
    paths.plot_data()                                          # the fan's numbers: point, 50% and 90% bands
    save_result(paths, "p.pymxr"); Paths.from_saved(load_result("p.pymxr"))   # the same draws, IDs and point

``values`` has one row per draw and one column per (series, period). Each draw meets the hard constraints it was
drawn under (``check()`` gives the largest gap over all draws, zero to rounding). The seed, the random generator and
whether parameters were drawn are in the provenance.

**Draw IDs, status and kind** (issue #24). Every draw has an ID (``draw_ids``: the row labels of ``from_draws``'s
frames, the IDs a stochastic simulation gave them, or ``"draw 1"``, ``"draw 2"``, ...) and a status (``"ok"``, or
``"failed"``: a draw a model could not solve, kept in its place with missing values so it cannot shift the pairing of
the draws after it). ``select``, ``reconcile_paths``, ``to_frame``/``from_frame`` and ``difference`` keep both, and
``difference`` pairs two sets of paths by ID. ``kind`` says what the values are: ``"values"``, the series' values
(imposed, if anything, through a scenario), or ``"innovations"``, additive shocks (an equation's add factor or a
model's shock) that ``Model.solve(..., innovations=paths)`` adds and replays; ``units`` gives each series' units.

    sol = model.solve(data, span, draws=500, seed=1)
    shocks = sol.simulation.to_paths()                          # the realised innovations, with their draw IDs
    other = model_b.solve(data, span, scenario=plan, innovations=shocks)
    effect = other.simulation.to_paths("variables").difference(sol.simulation.to_paths("variables"))

A saved copy (``save_result``) keeps every draw unrounded in its "Draws" view (``to_frame``'s long form: a row per
draw, series and period, with the draw's ID, status and weight) and the periods, point, kind, units, source, seed and
constraints in its record, so ``Paths.from_saved`` gives back the same draws by ID, still paired across series, and
``aggregate_paths`` works on them.
"""

from __future__ import annotations

from collections.abc import Mapping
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

__all__ = ["Paths", "KINDS", "STATUSES"]

KINDS = ("values", "innovations")  # the series' values, or additive shocks
STATUSES = ("ok", "failed")


@dataclass(frozen=True, eq=False)
class Paths:
    """``values``: draws by (series, period), the series stacked one after another over ``index``. ``point``: the
    point estimate the draws are spread around. ``G``, ``g``: the hard constraints each draw meets (``check``).
    ``parameters``: what was drawn besides the errors (empty: the parameters were held at their estimates).
    ``indicators``: the series the model that drew them conditioned on (a disaggregation's indicators).
    ``draw_ids``: each draw's ID, as text (default ``"draw 1"``, ``"draw 2"``, ...); ``draw_labels`` is the same,
    kept for code written before IDs (given, it sets the IDs). ``status``: each draw's, ``"ok"`` or ``"failed"`` (a
    numerical or solve failure only; default all ok). ``kind``: ``"values"`` or ``"innovations"`` (additive shocks).
    ``units``: ``{series: units}``. ``weights``: each draw's weight, non-negative and summing to one (None: equal),
    used by ``mean``, ``quantiles``, ``aggregate`` and ``difference``."""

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
    draw_labels: tuple[Any, ...] = ()  # the draws' IDs again (read alias of draw_ids); given, they set the IDs
    draw_ids: tuple[str, ...] = field(default=(), kw_only=True)  # each draw's ID: selection, reconciliation, export, replay
    status: tuple[str, ...] = field(default=(), kw_only=True)  # each draw's: "ok", or "failed" (kept in place, values missing)
    kind: str = field(default="values", kw_only=True)  # "values" (the series' values) or "innovations" (additive shocks)
    units: Any = field(default=None, kw_only=True)  # {series: units}
    weights: Any = field(default=None, kw_only=True, repr=False)  # each draw's weight, summing to one (None: equal)

    plot_kinds: ClassVar[Mapping[str, str]] = {"fan": "plot"}  # the charts plot_data gives the numbers of

    def __post_init__(self) -> None:
        from ._weighted import checked_weights

        values = np.atleast_2d(np.asarray(self.values, dtype=float))
        n = len(self.names) * len(self.index)
        if values.shape[1] != n:
            raise SpecificationError(f"values have a column per series and period ({n}), not {values.shape[1]}")
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "names", tuple(self.names))
        object.__setattr__(self, "index", pd.PeriodIndex(self.index))
        object.__setattr__(self, "point", np.asarray(self.point, dtype=float).ravel())
        object.__setattr__(self, "indicators", tuple(self.indicators))
        d = values.shape[0]
        given = tuple(str(i) for i in self.draw_ids)
        labels = tuple(str(i) for i in self.draw_labels)
        if labels and len(labels) != d:
            raise SpecificationError(f"give one label per draw ({d}), not {len(labels)}")
        if given and labels and given != labels:
            raise SpecificationError("draw_labels and draw_ids are the same IDs: give one of them")
        ids = given or labels or tuple(f"draw {i + 1}" for i in range(d))
        if len(ids) != d:
            raise SpecificationError(f"draw_ids has an ID per draw ({d}), not {len(ids)}")
        if len(set(ids)) != d:
            twice = sorted({i for i in ids if ids.count(i) > 1})[:3]
            raise SpecificationError(f"each draw has its own ID; {', '.join(twice)} repeat")
        status = tuple(str(v) for v in self.status) if len(self.status) else ("ok",) * d
        if len(status) != d or any(v not in STATUSES for v in status):
            raise SpecificationError(f"status is 'ok' or 'failed' for each of the {d} draws")
        if self.kind not in KINDS:
            raise SpecificationError(f"kind is 'values' (the series' values) or 'innovations' (additive shocks), not {self.kind!r}")
        units = {str(k): str(v) for k, v in dict(self.units or {}).items() if v}
        unknown = [k for k in units if k not in self.names]
        if unknown:
            raise SpecificationError(f"units names {', '.join(unknown)}, which are not series of these paths")
        object.__setattr__(self, "draw_ids", ids)
        object.__setattr__(self, "draw_labels", ids)
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "weights", checked_weights(self.weights, d))

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Paths pickled before draws had IDs or weights get the defaults (labels, if any, become the IDs)."""
        self.__dict__.update(state)
        if "draw_ids" not in state or "weights" not in state:
            self.__dict__.update({"draw_labels": (), "draw_ids": (), "status": (), "kind": "values", "units": None,
                                  "weights": None, **state})
            self.__post_init__()

    @classmethod
    def from_draws(cls, draws: Any, index: Any = None, *, point: Any = None, seed: int | None = None, source: str = "",
                   kind: str = "values", units: Any = None, draw_ids: Any = None, status: Any = None,
                   weights: Any = None) -> Paths:
        """Paths from simulated draws made elsewhere (a forecast's simulated paths, scenarios): ``draws`` is
        ``{series: draws by periods}``, ``index`` the periods (taken from the first DataFrame's columns when not
        given). ``point``: ``{series: values by period}`` (default: the draws' mean). No constraints are attached;
        ``reconcile_paths`` adds them.

        Give the draws either all as arrays or all as DataFrames, not a mix. Arrays are taken as they come: row i of
        every series is draw i, column j is period j of ``index``. DataFrames are matched by their labels: each
        one's columns (periods) and rows (draw labels) are put in the order of ``index`` and of the first
        DataFrame's rows, so a frame whose rows or columns come in another order is lined up rather than paired
        by position. Every frame must have the same periods and the same draw labels, each once; otherwise the
        series and the axis that differ are named. A labelled ``point`` (a Series by period) is lined up the same
        way. The inputs are not changed.

        The draws' IDs are the first DataFrame's row labels (as text), or ``draw_ids`` for arrays (default ``"draw 1"``,
        ...). ``kind="innovations"`` marks the draws as additive shocks, for ``Model.solve(..., innovations=...)``;
        ``units`` is ``{series: units}``; ``status`` each draw's (``"ok"`` or ``"failed"``); ``weights`` each draw's
        weight, in the draws' order (summing to one; default equal). The IDs are kept as ``draw_labels`` too, and
        through ``reconcile_paths`` and ``aggregate``."""
        if not isinstance(draws, dict) or not draws:
            raise SpecificationError("draws is {series: draws by periods}")
        names = list(draws)
        frames = [isinstance(draws[n], pd.DataFrame) for n in names]
        if any(frames) and not all(frames):
            mixed = ", ".join(n for n, f in zip(names, frames) if not f)
            raise SpecificationError(
                f"give the draws all as DataFrames (matched by their labels) or all as arrays (taken by position), "
                f"not both: {mixed} {'is an array' if mixed.count(',') == 0 else 'are arrays'}")
        if all(frames):
            first = draws[names[0]]
            index = _periods(first.columns, names[0]) if index is None else pd.PeriodIndex(index)
            rows = first.index
            blocks = [_aligned(draws[n], n, index, rows) for n in names]
            if draw_ids is not None:
                raise SpecificationError("the draws' IDs are the frames' row labels: leave out draw_ids, or give arrays")
            draw_ids = [str(r) for r in rows]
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
        return cls(values, tuple(names), index, centre, seed, (), source or "draws", draw_ids=tuple(draw_ids or ()),
                   status=tuple(status or ()), kind=kind, units=units, weights=weights)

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
        """Each draw's label: its ID (``draw_ids``)."""
        return list(self.draw_ids)

    def frame(self, name: str | None = None) -> pd.DataFrame:
        """One series' draws: a column per draw (by its ID), a row per period (the only series when there is one)."""
        return pd.DataFrame(self._block(name).T, index=self.index, columns=self.labels)

    def aggregate(self, freq: str, rules: Any, *, partial: str = "raise", actual: Any = None,
                  ratios: Any = None) -> Any:
        """Each draw aggregated to ``freq`` (a fiscal year "Y-JUN", calendar years "Y", quarters "Q"), by the
        caller's ``rules``, with a coverage table: see ``pymetrix.path_aggregation.aggregate_paths``."""
        from .path_aggregation import aggregate_paths

        return aggregate_paths(self, freq, rules, partial=partial, actual=actual, ratios=ratios)

    @property
    def valid_weight(self) -> float:
        """The total weight of the draws that did not fail (1.0 when none failed; with equal weights, their share)."""
        ok = self._ok()
        if self.weights is None:
            return float(ok.mean()) if self.draws else 0.0
        return float(self.weights[ok].sum())

    def _ok_weights(self) -> np.ndarray | None:
        """The weights of the draws that did not fail, as given (None: equal)."""
        return None if self.weights is None else self.weights[self._ok()]

    def mean(self) -> pd.DataFrame:
        """The draws' mean, by period and series, weighted by ``weights``, failed draws left out."""
        from ._weighted import weighted_mean

        n = len(self.index)
        m = weighted_mean(self._solved(), self._ok_weights())
        return pd.DataFrame({c: m[j * n : (j + 1) * n] for j, c in enumerate(self.names)}, index=self.index)

    def quantiles(self, q: Any = (0.05, 0.5, 0.95), name: str | None = None) -> pd.DataFrame:
        """The draws' quantiles by period, weighted, failed draws left out: a column per quantile (one series), or per (series, quantile)."""
        from ._weighted import weighted_quantile

        qs = np.atleast_1d(np.asarray(q, dtype=float))
        if np.any((qs < 0) | (qs > 1)):
            raise SpecificationError("quantiles are between 0 and 1")
        names = [name] if name is not None else list(self.names)
        ok = self._ok()
        w = self._ok_weights()
        parts = {(c, float(p)): weighted_quantile(self._block(c)[ok], p, w) for c in names for p in qs}
        if len(names) == 1:
            return pd.DataFrame({p: v for (_, p), v in parts.items()}, index=self.index)
        return pd.DataFrame(parts, index=self.index)

    def check(self) -> float:
        """The largest gap, over all draws, from the hard constraints they were drawn under (zero to rounding)."""
        if self.G is None or not len(self.g) or not self._ok().any():
            return 0.0
        return float(np.max(np.abs(self._solved() @ self.G.T - self.g)))

    def to_dataset(self, high: Dataset, draw: int, name: str | None = None) -> Dataset:
        """``high`` with one draw (counting from 1) written over the series' periods (as ``name`` when there is one
        series), those periods flagged ``estimated``: one possible history, to run an analysis on. ``draw`` may also be a
        draw's ID (text)."""
        from .data import Dataset
        from .metadata import Status

        if isinstance(draw, str):
            draw = self._positions([draw])[0] + 1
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

    def _ok(self) -> np.ndarray:
        return np.array([v == "ok" for v in self.status], dtype=bool)

    def _solved(self) -> np.ndarray:
        return self.values[self._ok()]

    def _positions(self, ids: Any) -> list[int]:
        """The rows of the draws with these IDs, in the order given; a NotFoundError naming those not here."""
        where = {d: i for i, d in enumerate(self.draw_ids)}
        wanted = [str(i) for i in ids]
        lacking = [i for i in wanted if i not in where]
        if lacking:
            raise NotFoundError(f"no draw {', '.join(map(repr, lacking[:3]))} in these paths"
                                + (f"; their IDs run {self.draw_ids[0]} to {self.draw_ids[-1]}" if self.draws else ""))
        return [where[i] for i in wanted]

    @property
    def failed(self) -> tuple[str, ...]:
        """The IDs of the draws that failed."""
        return tuple(d for d, v in zip(self.draw_ids, self.status) if v == "failed")

    def select(self, draws: Any = None, *, names: Any = None, span: Any = None, status: str | None = None) -> Paths:
        """Some of the draws, series or periods, each draw keeping its ID and status.

        ``draws``: IDs, in the order wanted. ``names``: series. ``span``: ``(first, last)`` periods. ``status``:
        ``"ok"`` for the draws that did not fail, ``"failed"`` for those that did. The hard constraints are kept when
        every series and period is; otherwise they are dropped, as they no longer apply, and a note says so. With
        ``weights``, the kept draws' weights are scaled to sum to one again, and a note gives the total they had."""
        rows = list(range(self.draws)) if draws is None else self._positions([draws] if isinstance(draws, str) else draws)
        if status is not None:
            if status not in STATUSES:
                raise SpecificationError(f"status is 'ok' or 'failed', not {status!r}")
            rows = [r for r in rows if self.status[r] == status]
        keep = list(self.names) if names is None else [names] if isinstance(names, str) else list(names)
        for c in keep:
            if c not in self.names:
                raise NotFoundError(f"no series {c!r} in these paths; they hold {', '.join(self.names)}")
        index = self.index
        if span is not None:
            first, last = (pd.Period(str(p), freq=self.index.freq) for p in span)
            index = self.index[(self.index >= first) & (self.index <= last)]
            if not len(index):
                raise SpecificationError(f"no period of these paths ({self.index[0]} to {self.index[-1]}) is in {first} to {last}")
        n = len(self.index)
        at = [self.index.get_loc(p) for p in index]
        cols = np.array([self.names.index(c) * n + i for c in keep for i in at], dtype=int)
        whole = keep == list(self.names) and len(index) == n
        G, g, notes = self.G, self.g, self.notes
        if not whole and G is not None:
            G, g, notes = None, None, (*notes, "Constraints dropped: they were on series or periods left out")
        units = {k: v for k, v in self.units.items() if k in keep}
        weights = None
        if self.weights is not None:
            kept = self.weights[rows]
            total = float(kept.sum())
            if total <= 0:
                raise SpecificationError("the draws kept have no weight between them")
            weights = kept / total
            if abs(total - 1.0) > 1e-12:
                notes = (*notes, f"Weights scaled to sum to one over the {len(rows)} draws kept (their total was {total:.6g})")
        return Paths(self.values[rows][:, cols], tuple(keep), index, self.point[cols], self.seed, self.parameters,
                     self.source, G if G is None else G[:, cols], g, notes, self.provenance, self.indicators,
                     draw_ids=tuple(self.draw_ids[r] for r in rows), status=tuple(self.status[r] for r in rows),
                     kind=self.kind, units=units, weights=weights)

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        """The draws in long form, one row per draw, series and period.

        The columns are ``draw``, ``status``, ``series``, ``period`` and ``value`` (and ``weight``, with weights), as
        a CSV or a database takes them; ``from_frame`` reads them back. ``attrs`` hold the kind, units, seed, source
        and frequency. ``view``: one of the result's tabs instead, as the app shows them ("Summary", "Mean")."""
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        n, d = len(self.index), self.draws
        out = pd.DataFrame({
            "draw": np.repeat(np.array(self.draw_ids, dtype=object), len(self.names) * n),
            "status": np.repeat(np.array(self.status, dtype=object), len(self.names) * n),
            "series": np.tile(np.repeat(np.array(self.names, dtype=object), n), d),
            "period": np.tile(np.tile(self.index.astype(str).to_numpy(dtype=object), len(self.names)), d),
            "value": self.values.ravel(),
        })
        if self.weights is not None:
            out["weight"] = np.repeat(self.weights, len(self.names) * n)
        out.attrs.update({"kind": self.kind, "units": dict(self.units), "seed": self.seed, "source": self.source,
                          "freq": self.index.freqstr})
        return out

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, *, kind: str | None = None, units: Any = None, freq: str | None = None,
                   source: str = "") -> Paths:
        """Paths from draws in long form, as ``to_frame`` writes them, each draw keeping its ID.

        The columns are ``draw``, ``series``, ``period``, ``value``, and ``status`` and ``weight`` if any; ``kind``,
        ``units`` and ``freq`` default to the frame's ``attrs`` (``"values"``, none, and the periods' own). Every draw
        needs every series and period, once."""
        need = [c for c in ("draw", "series", "period", "value") if c not in frame.columns]
        if need:
            raise SpecificationError(f"the frame needs the columns draw, series, period and value; {', '.join(need)} missing")
        attrs = dict(frame.attrs or {})
        f = frame.copy()
        f["draw"] = f["draw"].astype(str)
        freq = freq or attrs.get("freq")
        f["period"] = list(_periods(pd.Index(f["period"]), "the frame", freq))
        if f.duplicated(["draw", "series", "period"]).any():
            raise SpecificationError("the frame gives a draw's series in a period more than once")
        ids = list(dict.fromkeys(f["draw"]))
        names = list(dict.fromkeys(f["series"].astype(str)))
        index = pd.PeriodIndex(sorted(set(f["period"])))
        wide = f.pivot_table(index="draw", columns=["series", "period"], values="value", aggfunc="first", dropna=False)
        cols = pd.MultiIndex.from_product([names, index])
        if len(f) != len(ids) * len(cols):
            raise SpecificationError("every draw needs a value for every series and period")
        values = wide.reindex(index=ids, columns=cols).to_numpy(dtype=float)
        status = None
        if "status" in f.columns:
            per = f.groupby("draw", sort=False)["status"].agg(lambda s: "failed" if (s == "failed").any() else "ok")
            status = tuple(per.loc[ids])
        weights = None
        if "weight" in f.columns:
            per_draw = f.groupby("draw", sort=False)["weight"]
            if (per_draw.nunique(dropna=False) > 1).any():
                raise SpecificationError("each draw has one weight: the frame gives a draw several")
            weights = per_draw.first().loc[ids].to_numpy(dtype=float)
        ok = np.array([v == "ok" for v in status], dtype=bool) if status else np.ones(len(ids), dtype=bool)
        from ._weighted import weighted_mean

        point = (weighted_mean(values[ok], None if weights is None else weights[ok]) if ok.any()
                 else np.full(values.shape[1], np.nan))
        return cls(values, tuple(names), index, point, attrs.get("seed"), (), source or attrs.get("source") or "frame",
                   draw_ids=tuple(ids), status=status or (), kind=kind or attrs.get("kind", "values"),
                   units=units if units is not None else attrs.get("units"), weights=weights)

    def difference(self, other: Paths) -> Paths:
        """These draws minus ``other``'s, paired by draw ID rather than by position.

        This is the paired effect of one scenario against another solved with the same innovations. Both must hold
        the same draw IDs and series (each in any order); their periods may differ, as with ``paired``, and the
        difference covers the periods they share (in this paths' order, noted when either side has more). A draw
        that failed in either is failed in the difference, its values missing. The point is this point minus the other's. Weights carry over (from either
        side; when both have them they must agree draw by draw), so the effect's ``mean`` and ``quantiles`` are
        weighted as the draws were."""
        if not isinstance(other, Paths):
            raise SpecificationError(f"other is a Paths, not {type(other).__name__}")
        if set(other.draw_ids) != set(self.draw_ids):
            extra = [d for d in self.draw_ids if d not in set(other.draw_ids)][:3]
            lacking = [d for d in other.draw_ids if d not in set(self.draw_ids)][:3]
            raise SpecificationError("the paths are paired by draw ID, and these differ: "
                                     + "; ".join(x for x in (f"only here {', '.join(extra)}" if extra else "",
                                                             f"only in other {', '.join(lacking)}" if lacking else "") if x))
        if set(other.names) != set(self.names):
            extra = [n for n in self.names if n not in other.names][:3]
            lacking = [n for n in other.names if n not in self.names][:3]
            raise SpecificationError("the paths to compare hold the same series: "
                                     + "; ".join(x for x in (f"only here {', '.join(extra)}" if extra else "",
                                                             f"only in other {', '.join(lacking)}" if lacking else "") if x))
        if self.index.freqstr != other.index.freqstr:
            raise SpecificationError(f"the paths are {self.index.freqstr} and {other.index.freqstr}: compare paths of one frequency")
        shared = self.index[self.index.isin(other.index)]
        if len(shared) == 0:
            raise SpecificationError(f"the paths share no period: these run {self.index[0]} to {self.index[-1]}, the "
                                     f"other {other.index[0]} to {other.index[-1]}")
        notes = ("Paired by draw ID",)
        if len(shared) < max(len(self.index), len(other.index)):
            notes += (f"Over the {len(shared)} periods both cover, {shared[0]} to {shared[-1]}",)
        mine_at, theirs_at = self.index.get_indexer(shared), other.index.get_indexer(shared)
        cols_mine = np.concatenate([j * len(self.index) + mine_at for j in range(len(self.names))])
        cols_theirs = np.concatenate([other.names.index(n) * len(other.index) + theirs_at for n in self.names])
        rows = other._positions(self.draw_ids)
        theirs = other.values[np.ix_(rows, cols_theirs)]
        status = tuple("failed" if "failed" in (a, other.status[r]) else "ok" for a, r in zip(self.status, rows))
        values = self.values[:, cols_mine] - theirs
        values[np.array([s == "failed" for s in status], dtype=bool)] = np.nan
        mine, other_w = self.weights, None if other.weights is None else other.weights[rows]
        if mine is not None and other_w is not None and not np.allclose(mine, other_w, rtol=0, atol=1e-12):
            raise SpecificationError("the paths weight their draws differently: pair draws with the same weights")
        weights = mine if mine is not None else other_w
        return Paths(values, self.names, shared, self.point[cols_mine] - other.point[cols_theirs], self.seed,
                     self.parameters, f"{self.source} minus {other.source}", None, None, (*self.notes, *notes),
                     self.provenance, self.indicators, draw_ids=self.draw_ids, status=status, kind="values",
                     units=self.units, weights=weights)

    def paired(self, other: Paths, period: Any, *, names: Any = None, other_names: Any = None) -> pd.DataFrame:
        """These draws and ``other``'s side by side at one period, paired by draw ID rather than by position.

        This lines up two models solved with the same innovations (or two scenarios) for cross-model statistics: a
        row per draw, in this paths' order and indexed by its ID, then a column per series, ``weight`` and ``status``.
        Both must hold the same draw IDs (in any order); their series and periods may differ, but both must have
        ``period``. ``names`` and ``other_names`` pick the series from each: a list, or ``{column: series}`` to name
        the columns (needed when both sides have a series of the same name); None takes every series. ``status`` is
        ``"failed"`` when the draw failed on either side (its values are then missing), and ``weight`` the draws'
        weights (from either side, which must agree when both have them; equal when neither has), so
        ``table[table.status == "ok"]`` gives the draws to use and their weights."""
        if not isinstance(other, Paths):
            raise SpecificationError(f"other is a Paths, not {type(other).__name__}")
        if set(other.draw_ids) != set(self.draw_ids):
            extra = [d for d in self.draw_ids if d not in set(other.draw_ids)][:3]
            lacking = [d for d in other.draw_ids if d not in set(self.draw_ids)][:3]
            raise SpecificationError("the paths are paired by draw ID, and these differ: "
                                     + "; ".join(x for x in (f"only here {', '.join(extra)}" if extra else "",
                                                             f"only in other {', '.join(lacking)}" if lacking else "") if x))
        mine, theirs = _columns(self, names, "names"), _columns(other, other_names, "other_names")
        both = sorted(set(mine) & set(theirs))
        if both:
            raise SpecificationError(f"both paths give a column {', '.join(both)}: name them apart with "
                                     "names={column: series} or other_names={column: series}")
        rows = other._positions(self.draw_ids)
        status = ["failed" if "failed" in (a, other.status[r]) else "ok" for a, r in zip(self.status, rows)]
        failed = np.array([v == "failed" for v in status], dtype=bool)
        out: dict[str, Any] = {}
        for paths, columns, order in ((self, mine, np.arange(self.draws)), (other, theirs, rows)):
            at = paths._period(period)
            for column, series in columns.items():
                values = paths._block(series)[order, at].astype(float)
                values[failed] = np.nan
                out[column] = values
        w_mine, w_other = self.weights, None if other.weights is None else other.weights[rows]
        if w_mine is not None and w_other is not None and not np.allclose(w_mine, w_other, rtol=0, atol=1e-12):
            raise SpecificationError("the paths weight their draws differently: pair draws with the same weights")
        weights = w_mine if w_mine is not None else w_other
        out["weight"] = weights if weights is not None else np.full(self.draws, 1.0 / self.draws)
        out["status"] = status
        return pd.DataFrame(out, index=pd.Index(list(self.draw_ids), name="draw"))

    def _period(self, period: Any) -> int:
        """The position of ``period`` in these paths' periods, refused when it is not there."""
        try:
            p = pd.Period(period, freq=self.index.freqstr)
        except (ValueError, TypeError) as exc:
            raise SpecificationError(f"period {period!r} is not a {self.index.freqstr} period") from exc
        if p not in self.index:
            raise SpecificationError(f"the paths run {self.index[0]} to {self.index[-1]}: {p} is not among them")
        return int(self.index.get_loc(p))

    def summary(self) -> Table:
        """By series: the draws' mean, median and 90% band at the first, middle and last period, and the notes."""
        from ._weighted import weighted_mean, weighted_quantile

        rows, index = [], []
        n = len(self.index)
        w = self._ok_weights()
        for c in self.names:
            block = self._block(c)[self._ok()]
            for i in sorted({0, n // 2, n - 1}):
                col = block[:, i : i + 1]
                lo, med, hi = (float(weighted_quantile(col, p, w)[0]) for p in (0.05, 0.5, 0.95))
                rows.append([float(self.point[self.names.index(c) * n + i]), float(weighted_mean(col, w)[0]), med, lo, hi])
                index.append(f"{c} {self.index[i]}")
        failed = self.status.count("failed")
        notes = [f"{self.draws} draws from {self.source}" + (f", seed {self.seed}" if self.seed is not None else "")
                 + (f"; {failed} failed (kept in place, their values missing; the rest weigh {self.valid_weight:.4g})"
                    if failed else ""),
                 *(["Draws weighted (weights summing to one)"] if self.weights is not None else []),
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
        """Every draw, unrounded, as ``to_frame`` gives it: a row per draw, series and period, with the draw's ID and
        status (and weight, with weights). A saved copy keeps the draws this way (``from_saved``)."""
        frame = self.to_frame()
        return Table([str(c) for c in frame.columns], frame.to_numpy(dtype=object).tolist(), title="Draws",
                     notes=(f"{self.draws} draws of {', '.join(self.names)}, unrounded, by draw ID",))

    def to_record(self) -> dict[str, Any]:
        """What a saved copy needs besides its "Draws" view to give back these paths (``from_saved``): the series,
        periods, point, kind, units, source, seed and constraints; JSON-ready."""
        return {"kind": type(self).__name__, "record_version": 2, "paths": _record(self)}

    @classmethod
    @maturity("experimental")
    def from_saved(cls, saved: Any) -> Paths:
        """The paths a saved result holds (``load_result``, or the file's path): a saved ``Paths``, or a saved
        ``PathAggregation``'s aggregated paths. The draws (unrounded, each draw's series and periods still together),
        draw IDs, status, weights, periods, series, point, kind, units, source, seed and constraints are as saved;
        the provenance is the saved result's (``saved.provenance``), not given back here."""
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
        frame = pd.DataFrame([[np.nan if v is None else v for v in row] for row in table.rows], columns=list(table.columns))
        read = cls.from_frame(frame, kind=meta.get("kind", "values"), units=meta.get("units") or {}, freq=meta["freq"])
        names = tuple(str(n) for n in meta["names"])
        index = pd.PeriodIndex(list(meta["periods"]), freq=meta["freq"])
        if read.names != names or list(read.index) != list(index):
            raise SpecificationError(f"the saved {saved.kind}'s Draws view does not match its series and periods")
        point = np.array([np.nan if v is None else v for v in meta["point"]], dtype=float)
        n = read.values.shape[1]
        G = None if meta.get("G") is None else np.array(meta["G"], dtype=float).reshape(-1, n)
        g = None if meta.get("g") is None else np.array(meta["g"], dtype=float)
        return cls(read.values, names, index, point, meta.get("seed"), tuple(meta.get("parameters", ())),
                   str(meta.get("source", "")), G, g, tuple(meta.get("notes", ())), None, tuple(meta.get("indicators", ())),
                   draw_ids=read.draw_ids, status=read.status, kind=read.kind, units=read.units, weights=read.weights)

    def __repr__(self) -> str:
        failed = self.status.count("failed")
        return (f"<Paths: {self.draws} {'innovation ' if self.kind == 'innovations' else ''}draws of {', '.join(self.names)}, "
                f"{self.index[0]} to {self.index[-1]}" + (f", seed {self.seed}" if self.seed is not None else "")
                + (f", {failed} failed" if failed else "") + ">")

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


def _record(paths: Paths) -> dict[str, Any]:
    """``paths`` without their draws, JSON-ready (a saved copy's record; the draws are its "Draws" view)."""
    def numbers(a: np.ndarray) -> list[Any]:
        return [None if np.isnan(v) else float(v) for v in np.asarray(a, dtype=float).ravel()]

    out = {"names": list(paths.names), "periods": [str(p) for p in paths.index], "freq": paths.index.freqstr,
           "point": numbers(paths.point), "kind": paths.kind, "units": dict(paths.units),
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


def _columns(paths: Paths, names: Any, what: str) -> dict[str, str]:
    """``{column: series}`` for ``Paths.paired``: from None (every series), a list or a dict."""
    if names is None:
        chosen = {n: n for n in paths.names}
    elif isinstance(names, str):
        chosen = {names: names}
    elif isinstance(names, Mapping):
        chosen = {str(k): v for k, v in names.items()}
    else:
        chosen = {n: n for n in names}
    unknown = [v for v in chosen.values() if v not in paths.names]
    if unknown:
        raise SpecificationError(f"{what} gives {', '.join(map(str, unknown[:4]))}, which the paths do not hold "
                                 f"({', '.join(paths.names[:8])})")
    return chosen
