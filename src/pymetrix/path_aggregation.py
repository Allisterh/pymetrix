"""Simulated paths aggregated to a lower frequency, draw by draw, with a coverage table: which periods made each value,
how many were actual and how many forecast, and whether the period is complete.

    agg = aggregate_paths(paths, "Y-JUN", {"deficit": "sum", "debt": "last"}, actual="2020Q4",
                          ratios={"debt ratio": ("debt", "deficit")})
    agg.coverage                        # by series and fiscal year: periods, actual, forecast, status
    agg.quantiles([0.05, 0.5, 0.95])    # quantiles of the aggregated draws (each draw summed first)
    agg.paths                           # the aggregated draws, a Paths at the fiscal-year frequency
    agg.residuals(annual)               # each draw's gaps from identities on the aggregated values, by name and year
    paths.aggregate("Y-JUN", {...})     # the same, as a method

**The rules are the caller's.** ``rules`` says how each series' low-frequency value is made of its high-frequency
ones: ``"sum"`` (a flow), ``"average"`` (a rate, an index), ``"last"`` (a closing stock) or ``"first"`` (an opening
stock); one rule for every series, or ``{series: rule}`` naming each. Nothing is read from the series' names or
guessed: a stock is not summed unless the caller says so.

**Complete and partial periods.** A sum or average needs every high-frequency period of the low-frequency one; a
closing (opening) stock needs only the last (first). A period the paths do not wholly cover is *partial*: by
default it is refused, naming the series and the period (``partial="raise"``); ``partial="drop"`` leaves it out,
``partial="keep"`` keeps it as missing (never as a partial sum). A value missing inside the paths (a closing debt not
yet known) makes that draw's low-frequency value missing too, and the coverage table counts the draws missing it:
nothing is filled in.

**Boundaries.** Every high-frequency period must fall in one low-frequency period: quarters aggregate to years
ending in March, June, September or December, not to a year ending in February, which would split a quarter. A
boundary inside a period is refused, naming the period it splits.

**Reconciliation residuals.** The aggregated ``Paths`` keeps no constraint matrix, so its ``check()`` says nothing
about identities among the aggregated values. ``residuals(constraints)`` gives each draw's gap from them: ``g - G
y``, a row per constraint row (named by its identity and period, as ``Constraints.from_identities`` labels them) and
a column per draw label. For draws reconciled at the high frequency and aggregated by sums, they are zero to
rounding, and a draw that misses an identity shows a nonzero residual in that year.

**Actual and forecast.** ``actual`` is the last actual period (``"2020Q4"``), one for every series or
``{series: period}``: periods up to it are actual, later ones forecast. The coverage table counts each, and a
period's status is ``actual``, ``forecast`` or ``mixed``.

**Each draw is aggregated first.** Quantiles are of the aggregated draws, not sums of quantiles; ``ratios``
(``{name: (numerator, denominator)}``) divide two aggregated series draw by draw. Draw labels are kept, also in a saved copy
(``save_result``; ``Paths.from_saved`` gives the aggregated draws back). The aggregated draws meet any linear constraint the high-frequency draws met, aggregated by the same rules; the result
does not carry the high-frequency constraint matrix, so check the annual ones on the result (``Constraints`` on the
aggregated values, or the identity by hand).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from ._api import api
from ._maturity import maturity
from .errors import NotFoundError, SpecificationError
from .output import Table

__all__ = ["PARTIAL", "RULES", "PathAggregation", "aggregate_paths"]

RULES = ("sum", "average", "first", "last")
PARTIAL = ("raise", "drop", "keep")

COVERAGE_COLUMNS = ("series", "period", "rule", "first period", "last period", "periods", "needed", "actual",
                    "forecast", "draws missing", "status", "included", "draws failed", "draws used", "weight used")


def _low_freq(freq: Any) -> str:
    try:
        return pd.Period("2000-01-01", freq=str(freq)).freqstr
    except (TypeError, ValueError):
        raise SpecificationError(f"freq is a pandas period frequency ('Y-JUN' for a July-June fiscal year, 'Y', 'Q'), "
                                 f"not {freq!r}") from None


def _rules(rules: Any, names: Sequence[str]) -> dict[str, str]:
    if rules is None:
        raise SpecificationError("give rules: how each series aggregates ('sum', 'average', 'first' or 'last'), one for "
                                 "all or {series: rule}; they are not guessed")
    if isinstance(rules, str):
        rules = dict.fromkeys(names, rules)
    if not isinstance(rules, Mapping):
        raise SpecificationError("rules is one of 'sum', 'average', 'first', 'last', or {series: rule}")
    unknown = [k for k in rules if k not in names]
    if unknown:
        raise NotFoundError(f"rules name {unknown[0]!r}, which the paths do not hold; they hold {', '.join(names)}")
    missing = [n for n in names if n not in rules]
    if missing:
        raise SpecificationError(f"give a rule for every series: {', '.join(missing)} {'has' if len(missing) == 1 else 'have'} none")
    out = {}
    for n in names:
        r = str(rules[n])
        if r not in RULES:
            raise SpecificationError(f"{n}'s rule is one of {', '.join(RULES)}, not {r!r}")
        out[n] = r
    return out


def _actual(actual: Any, names: Sequence[str], freq: str) -> dict[str, pd.Period | None]:
    def period(v: Any, who: str) -> pd.Period:
        try:
            return v.asfreq(freq) if isinstance(v, pd.Period) else pd.Period(str(v), freq=freq)
        except (TypeError, ValueError):
            raise SpecificationError(f"actual{who} is the last actual period, such as '2020Q4'; not {v!r}") from None

    if actual is None:
        return dict.fromkeys(names)
    if isinstance(actual, Mapping):
        unknown = [k for k in actual if k not in names]
        if unknown:
            raise NotFoundError(f"actual names {unknown[0]!r}, which the paths do not hold")
        return {n: (period(actual[n], f" for {n}") if actual.get(n) is not None else None) for n in names}
    p = period(actual, "")
    return dict.fromkeys(names, p)


def _ratios(ratios: Any, names: Sequence[str]) -> dict[str, tuple[str, str]]:
    if not ratios:
        return {}
    if not isinstance(ratios, Mapping):
        raise SpecificationError("ratios is {name: (numerator, denominator)}")
    out = {}
    for name, pair in ratios.items():
        if not isinstance(pair, Sequence) or isinstance(pair, str) or len(pair) != 2:
            raise SpecificationError(f"ratio {name!r} is (numerator, denominator), two series the paths hold")
        num, den = (str(x) for x in pair)
        for x in (num, den):
            if x not in names:
                raise NotFoundError(f"ratio {name!r} uses {x!r}, which the paths do not hold")
        if name in names:
            raise SpecificationError(f"ratio {name!r} has the name of a series; give it another")
        out[str(name)] = (num, den)
    return out


@dataclass(frozen=True, eq=False)
class PathAggregation:
    """Simulated paths aggregated draw by draw to a lower frequency: ``paths`` (a ``Paths`` at ``freq``, the series
    and any ratios, draw labels kept), ``coverage`` (a row per series and low-frequency period: the rule, the
    contributing periods, how many there were and how many were needed, how many were actual and forecast, how many
    draws were missing a value, the status and whether the period is in ``paths``) and the choices made. See
    ``pymetrix.path_aggregation``."""

    maturity: ClassVar[str] = "experimental"

    paths: Any
    coverage: pd.DataFrame
    freq: str
    rules: Mapping[str, str]
    partial: str
    actual: Mapping[str, Any] = field(default_factory=dict)
    ratios: Mapping[str, tuple[str, str]] = field(default_factory=dict)
    provenance: Any = field(default=None, repr=False)

    plot_kinds: ClassVar[Mapping[str, str]] = {"fan": "plot"}  # the charts plot_data gives the numbers of

    @property
    def draws(self) -> int:
        return self.paths.draws

    @property
    def labels(self) -> list[Any]:
        return self.paths.labels

    def frame(self, name: str | None = None) -> pd.DataFrame:
        """One aggregated series' draws: a row per period, a column per draw (by its label)."""
        return self.paths.frame(name)

    def mean(self) -> pd.DataFrame:
        return self.paths.mean()

    def quantiles(self, q: Any = (0.05, 0.5, 0.95), name: str | None = None) -> pd.DataFrame:
        """Quantiles of the aggregated draws, by period (each draw aggregated before the quantiles are taken),
        weighted by the paths' weights, failed draws left out (``coverage``'s "draws failed", over "draws used"). A
        period where some draws that did not fail are missing a value gives missing quantiles: see ``coverage``'s
        "draws missing"."""
        from ._weighted import weighted_quantile

        qs = np.atleast_1d(np.asarray(q, dtype=float))
        if np.any((qs < 0) | (qs > 1)):
            raise SpecificationError("quantiles are between 0 and 1")
        names = [name] if name is not None else list(self.paths.names)
        ok = self.paths._ok()
        w = self.paths._ok_weights()
        parts = {}
        for c in names:
            block = self.paths._block(c)[ok]
            for p in qs:
                with np.errstate(invalid="ignore"):
                    parts[(c, float(p))] = (weighted_quantile(block, p, w) if len(block)
                                            else np.full(len(self.paths.index), np.nan))
        if len(names) == 1:
            return pd.DataFrame({p: v for (_, p), v in parts.items()}, index=self.paths.index)
        return pd.DataFrame(parts, index=self.paths.index)

    def residuals(self, constraints: Any) -> pd.DataFrame:
        """How far each aggregated draw is from ``constraints`` (a ``Constraints`` on the aggregated series and
        periods, as ``Constraints.from_identities`` makes from an annual dataset): ``g - G y`` with ``y`` the draw's
        stacked values, as ``Constraints.gaps`` gives for one set of values. A row per constraint row, named by its
        label (the identity and the period); a column per draw, by its label. Zero to rounding when the draws were
        reconciled to the same identities at the high frequency and the rules carry them over (sums of flows); a
        row a draw misses is not zero. ``paths`` itself keeps no constraint matrix after aggregation, so
        ``paths.check()`` says nothing about the low-frequency identities: this is the check. Failed draws are NaN."""
        from .constraints import Constraints
        from .errors import DataError

        if not isinstance(constraints, Constraints):
            raise SpecificationError(f"constraints is a Constraints (Constraints.from_identities), not {type(constraints).__name__}")
        if constraints.index is None:
            raise SpecificationError("these constraints are on a plain vector; give them periods (from_identities on a dataset "
                                     "at the aggregated frequency)")
        index = self.paths.index
        if constraints.index.freqstr != index.freqstr:
            raise SpecificationError(f"the constraints are on {constraints.index.freqstr} periods and the aggregated paths on "
                                     f"{index.freqstr}")
        absent = [str(p) for p in constraints.index if p not in index]
        if absent:
            raise DataError(f"the aggregated paths have no {', '.join(absent)}: aggregate over the constraints' periods "
                            "(partial periods dropped or kept as missing are not there)")
        where = index.get_indexer(constraints.index)
        y = np.hstack([self.paths._block(name)[:, where] for name in constraints.names])  # draws by stacked values
        gap = constraints.g[None, :] - y @ constraints.G.T
        gap[~self.paths._ok()] = np.nan
        labels = list(constraints.labels) or [f"row {i + 1}" for i in range(len(constraints.g))]
        return pd.DataFrame(gap.T, index=pd.Index(labels, name="constraint"), columns=self.labels)

    def to_frame(self, view: str = "coverage") -> pd.DataFrame:
        """``"coverage"``: the coverage table; ``"quantiles"``: the 5%, 50% and 95% quantiles by series and period;
        ``"mean"``: the draws' mean; ``"draws"``: every draw, a row per (series, period), a column per draw. Any
        other name is one of the result's tabs, as the app shows them ("Summary"; "Draws": a row per draw, series and period)."""
        if view == "coverage":
            return self.coverage.copy()
        if view == "quantiles":
            return self.quantiles()
        if view == "mean":
            return self.mean()
        if view == "draws":
            return pd.concat({c: self.frame(c) for c in self.paths.names}, names=["series", "period"])
        from .views import _views_to_frame

        return _views_to_frame(self, view)  # a NotFoundError naming the tabs, for any other name

    def summary(self) -> Table:
        """By series and period: the rule, the periods counted (actual and forecast), the status and the median."""
        from .aggregation import _period_label

        rows, index = [], []
        med = self.quantiles([0.5])
        median = {(c, _period_label(p)): float(med[(c, 0.5)].loc[p] if isinstance(med.columns, pd.MultiIndex) else med[0.5].loc[p])
                  for c in self.paths.names for p in self.paths.index}
        for _, r in self.coverage.iterrows():
            value = median.get((r["series"], r["period"]), np.nan)
            rows.append([r["rule"], f"{r['periods']} of {r['needed']}", int(r["actual"]), int(r["forecast"]),
                         int(r["draws missing"]), r["status"], value])
            index.append(f"{r['series']} {r['period']}")
        failed = self.paths.status.count("failed")
        notes = [f"{self.draws} draws aggregated to {self.freq}, each draw before its quantiles",
                 f"Partial periods: {self.partial}"]
        if failed:
            notes.append(f"{failed} draws failed and are left out of the quantiles and means; the "
                         f"{self.draws - failed} used weigh {self.paths.valid_weight:.4g}")
        if self.paths.weights is not None:
            notes.append("Quantiles and means weighted by the draws' weights")
        notes += [f"{k} = {a} / {b}, draw by draw" for k, (a, b) in self.ratios.items()]
        return Table(["rule", "periods", "actual", "forecast", "draws missing", "status", "median"], rows, index=index,
                     title="Aggregated paths", notes=notes)

    def plot(self) -> Any:
        """Each aggregated series' point estimate with the 50% and 90% bands of its aggregated draws."""
        return self.paths.plot()

    def plot_data(self, kind: str | None = None, **options: Any) -> Any:
        """The fan's numbers as drawn, unrounded (``pymetrix.plot_data``): as ``Paths.plot_data``, for the
        aggregated draws."""
        from .chart_data import plot_data

        return plot_data(self, kind, **options)

    def _plot_meta(self, kind: str, **options: Any) -> dict[str, Any]:
        return self.paths._plot_meta(kind, **options)

    def to_record(self) -> dict[str, Any]:
        """What a saved copy needs besides its "Draws" view to give back the aggregated paths
        (``Paths.from_saved``), and the choices made; JSON-ready."""
        from .paths import _record

        return {"kind": type(self).__name__, "record_version": 2, "paths": _record(self.paths),
                "aggregation": {"freq": self.freq, "rules": dict(self.rules), "partial": self.partial,
                                "actual": dict(self.actual), "ratios": {k: list(v) for k, v in self.ratios.items()}}}

    def __repr__(self) -> str:
        p = self.paths
        span = f"{p.index[0]} to {p.index[-1]}" if len(p.index) else "no periods"
        return f"<PathAggregation: {p.draws} draws of {', '.join(p.names)}, {span} ({self.freq})>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


@maturity("experimental")
@api("pymetrix:aggregate_paths")
def aggregate_paths(paths: Any, freq: str, rules: Any, *, partial: str = "raise", actual: Any = None,
                    ratios: Any = None) -> PathAggregation:
    """Each draw of ``paths`` aggregated to ``freq`` by the caller's ``rules`` (``"sum"``, ``"average"``, ``"first"``,
    ``"last"``; one for all or ``{series: rule}``), with a coverage table. ``partial``: ``"raise"`` (default) refuses a
    low-frequency period the paths do not wholly cover, ``"drop"`` leaves it out, ``"keep"`` keeps it as missing.
    ``actual``: the last actual period (one for all, or ``{series: period}``), for the actual and forecast counts.
    ``ratios``: ``{name: (numerator, denominator)}`` of aggregated series, draw by draw. Draw IDs, status, weights
    and kind are kept; failed draws are counted apart from missing values in the coverage table ("draws failed",
    "draws used", "weight used") and left out of the quantiles and means. See ``pymetrix.path_aggregation``."""
    from .aggregation import _period_label
    from .paths import Paths

    if not isinstance(paths, Paths):
        raise SpecificationError(f"paths is a Paths (fit.draws, Paths.from_draws), not {type(paths).__name__}")
    if partial not in PARTIAL:
        raise SpecificationError(f"partial is one of {', '.join(PARTIAL)}, not {partial!r}")
    low = _low_freq(freq)
    high = paths.index
    names = list(paths.names)
    rule = _rules(rules, names)
    last_actual = _actual(actual, names, high.freqstr)
    ratio = _ratios(ratios, names)
    # every high-frequency period falls in one low-frequency period
    starts = pd.PeriodIndex([p.start_time.to_period(low) for p in high])
    ends = pd.PeriodIndex([p.end_time.to_period(low) for p in high])
    if len(high) and starts[0].end_time - starts[0].start_time < high[0].end_time - high[0].start_time:
        raise SpecificationError(f"{low} is not a lower frequency than the paths' {high.freqstr}")
    split = np.flatnonzero(starts != ends)
    if split.size:
        p = high[split[0]]
        raise SpecificationError(f"a {low} period ends inside {p} ({p.start_time:%d %b %Y} to {p.end_time:%d %b %Y}): "
                                 f"{high.freqstr} periods cannot be aggregated to {low} without splitting one")
    lows = pd.PeriodIndex(sorted(set(starts)), freq=low)
    m = len(high)
    position = {p: i for i, p in enumerate(high)}
    coverage, partial_rows = [], []
    blocks: dict[str, np.ndarray] = {}
    points: dict[str, np.ndarray] = {}
    included = np.ones(len(lows), dtype=bool)
    ok = paths._ok()
    n_ok, n_failed = int(ok.sum()), int((~ok).sum())
    failed_cols = {"draws failed": n_failed, "draws used": n_ok, "weight used": paths.valid_weight}
    for name in names:
        j = names.index(name)
        block = paths.values[:, j * m : (j + 1) * m]
        pblock = paths.point[j * m : (j + 1) * m]
        r = rule[name]
        out = np.full((paths.draws, len(lows)), np.nan)
        pout = np.full(len(lows), np.nan)
        for k, lp in enumerate(lows):
            members = pd.period_range(lp.start_time, lp.end_time, freq=high.freq)
            needed_periods = {"sum": members, "average": members, "first": members[:1], "last": members[-1:]}[r]
            have = [position[p] for p in members if p in position]
            need = [position.get(p) for p in needed_periods]
            complete = all(i is not None for i in need)
            used = have if r in ("sum", "average") else [i for i in need if i is not None]
            n_actual = 0
            if last_actual[name] is not None:
                n_actual = sum(1 for i in used if high[i] <= last_actual[name])
            n_forecast = len(used) - n_actual if last_actual[name] is not None else 0
            missing_draws = 0
            if complete:
                cols = np.asarray(need, dtype=int)
                x, px = block[:, cols], pblock[cols]
                if r == "sum":
                    out[:, k], pout[k] = x.sum(axis=1), px.sum()
                elif r == "average":
                    out[:, k], pout[k] = x.mean(axis=1), px.mean()
                else:
                    out[:, k], pout[k] = x[:, 0], px[0]
                missing_draws = int(np.isnan(out[ok, k]).sum())  # among the draws that did not fail
            if not complete:
                status = "partial"
                partial_rows.append((name, lp, len(have), len(needed_periods)))
            elif missing_draws == n_ok:
                status = "unavailable"
            elif missing_draws:
                status = "partly unavailable"
            elif last_actual[name] is None:
                status = "complete"
            else:
                status = "actual" if n_forecast == 0 else ("forecast" if n_actual == 0 else "mixed")
            if not complete and partial == "drop":
                included[k] = False
            shown = [high[i] for i in used]
            coverage.append({"series": name, "period": _period_label(lp), "rule": r,
                             "first period": str(shown[0]) if shown else "", "last period": str(shown[-1]) if shown else "",
                             "periods": len(used) if complete or r in ("sum", "average") else len(have),
                             "needed": len(needed_periods), "actual": n_actual, "forecast": n_forecast,
                             "draws missing": missing_draws if complete else n_ok, "status": status,
                             "included": True, **failed_cols})
        blocks[name], points[name] = out, pout
    if partial_rows and partial == "raise":
        shown = "; ".join(f"{n} {_period_label(lp)} ({have} of {need} {high.freqstr} periods)" for n, lp, have, need in partial_rows[:4])
        more = f"; and {len(partial_rows) - 4} more" if len(partial_rows) > 4 else ""
        raise SpecificationError(f"the paths do not wholly cover {shown}{more}: give partial='drop' to leave such periods out "
                                 "or partial='keep' to keep them as missing")
    for name, (num, den) in ratio.items():
        with np.errstate(divide="ignore", invalid="ignore"):
            blocks[name] = blocks[num] / blocks[den]
            points[name] = points[num] / points[den]
        for k, lp in enumerate(lows):
            a = next(c for c in coverage if c["series"] == num and c["period"] == _period_label(lp))
            b = next(c for c in coverage if c["series"] == den and c["period"] == _period_label(lp))
            missing = int(np.isnan(blocks[name][ok, k]).sum())
            worse = "partial" if "partial" in (a["status"], b["status"]) else (
                "unavailable" if missing == n_ok else ("partly unavailable" if missing else None))
            status = worse or (a["status"] if a["status"] == b["status"] else "mixed")
            coverage.append({"series": name, "period": _period_label(lp), "rule": f"{num} / {den}",
                             "first period": min(a["first period"], b["first period"]) if a["first period"] and b["first period"] else "",
                             "last period": max(a["last period"], b["last period"]),
                             "periods": a["periods"] + b["periods"], "needed": a["needed"] + b["needed"],
                             "actual": a["actual"] + b["actual"], "forecast": a["forecast"] + b["forecast"],
                             "draws missing": missing if worse != "partial" else n_ok, "status": status,
                             "included": True, **failed_cols})
    table = pd.DataFrame(coverage, columns=list(COVERAGE_COLUMNS))
    keep = lows[included]
    table["included"] = table["period"].isin([_period_label(p) for p in keep])
    all_names = [*names, *ratio]
    values = np.hstack([blocks[n][:, included] for n in all_names]) if len(keep) else np.zeros((paths.draws, 0))
    point = np.concatenate([points[n][included] for n in all_names]) if len(keep) else np.zeros(0)
    notes = (*paths.notes, f"Aggregated to {low} draw by draw: " + ", ".join(f"{n} by {r}" for n, r in rule.items()))
    if not len(keep):
        raise SpecificationError(f"no {low} period is wholly covered by the paths ({high[0]} to {high[-1]})")
    agg = Paths(values, tuple(all_names), keep, point, paths.seed, paths.parameters,
                f"{paths.source} aggregated to {low}" if paths.source else f"aggregated to {low}", None, None, notes,
                paths.provenance, (), draw_ids=paths.draw_ids, status=paths.status, kind=paths.kind,
                weights=paths.weights)
    return PathAggregation(agg, table, low, rule, partial, {k: (str(v) if v is not None else None) for k, v in last_actual.items()},
                           ratio, _provenance(paths, low, rule, partial, last_actual, ratio, keep))


def _provenance(paths: Any, low: str, rules: Mapping[str, str], partial: str, actual: Mapping[str, Any],
                ratios: Mapping[str, tuple[str, str]], keep: pd.PeriodIndex) -> Any:
    import hashlib

    from ._version import __version__
    from .metadata import Provenance

    digest = hashlib.sha256(np.ascontiguousarray(paths.values).tobytes()).hexdigest()[:16]
    spec = {"freq": low, "rules": dict(rules), "partial": partial,
            "actual": {k: (str(v) if v is not None else None) for k, v in actual.items()},
            "ratios": {k: list(v) for k, v in ratios.items()}, "source": paths.source, "draws": paths.draws,
            "draws failed": paths.status.count("failed"), "weighted": paths.weights is not None}
    return Provenance({}, spec, {"type": "path aggregation", "method": "draw by draw"},
                      (str(keep[0]), str(keep[-1])), len(keep), 0, seed=paths.seed, package_version=__version__,
                      data_fingerprint=f"paths:{digest}")
