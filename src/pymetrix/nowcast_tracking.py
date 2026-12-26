"""Tracking a nowcast through a quarter: its path day by day, and the news that moved it.

    dfm = DynamicFactor(monthly=["gr", "gip", "gemp", "pmi"], quarterly=["gy"])
    track = nowcast_tracking(dfm, quarterly, monthly, "gy", "2024Q4", step=7,
                             groups={"surveys": ["pmi"], "real": ["gr", "gip", "gemp"]})
    track.path               # the nowcast on each day, its change, and the parts of the change
    track.contributions()    # the change on each day by group of series, revisions and re-estimation
    track.news               # every new figure: its group, expected value, news, weight and impact
    track.plot()             # the nowcast as steps over stacked bars of the news (the tracking chart)
    track.plot_news_flow(by="indicator")   # the news flow: the largest parts apart, the rest as "other"
    track.plot_waterfall()   # from the first nowcast to the last, each part's total a floating bar
    track.contributions_table()            # the news flow's numbers by day, with the part that moved it most

On each day the data are as known then (``as_of``). The nowcast's change from one day to the next is split into the
news of the figures published in between (a dynamic factor model's ``news``, figure by figure, chained), the effect of
revised figures, and, on days the model is re-estimated, the effect of the new parameters (the nowcast with the new
parameters less that with the old ones, both on the new data). The parts add up to the change exactly. Bridge
equations and MIDAS have news figure by figure too, with their parameters held fixed (``FittedBridge.news``: the
figures added one at a time, in the order they were published); a plain function of the data has no parameters to
hold, so its change is "new data". Their news can be order-free too (``shapley=True``): each day's change split into
each release's and each series' revisions' Shapley value, its impact averaged over every order the releases could
have come in (``FittedBridge.news(..., shapley=True)``); ``track.shapley`` holds them, and the contributions, news flow
and waterfall use them. A factor model's news needs no order (every figure at once, from its Kalman filter).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ._api import api
from .errors import SpecificationError
from .nowcast_backtest import NowcastBacktestError, _estimation_days, _information, _model, _offsets, _quarter_end, _stage
from .output import Table
from ._maturity import maturity

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["NowcastTracking", "nowcast_tracking"]

REVISIONS, REESTIMATION, NEW_DATA = "revisions", "re-estimation", "new data"
BY = ("group", "indicator", "component", "kind")  # how the news flow splits each day's change
OTHER = "other"  # the parts beyond the largest ``top``, and anything the parts leave unexplained
# the parts' colours, dark and light in turn, so neighbouring bars differ in lightness as well as hue (Okabe-Ito)
FLOW_COLOURS = ("#0072B2", "#E69F00", "#009E73", "#F0E442", "#D55E00", "#56B4E9", "#CC79A7", "#000000")
OTHER_COLOUR, NOWCAST_COLOUR, OUTTURN_COLOUR = "#BBBBBB", "#222222", "#888888"
_NOT_NEWS = (NEW_DATA, REVISIONS, REESTIMATION, "shares", "other components", "published figures")


def _group_of(groups: Mapping[str, Sequence[str]] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for group, names in (groups or {}).items():
        for name in [names] if isinstance(names, str) else names:
            if name in out:
                raise SpecificationError(f"{name} is in two groups: {out[name]} and {group}")
            out[str(name)] = str(group)
    return out


@dataclass(frozen=True, eq=False)
class NowcastTracking:
    """A target quarter's nowcast day by day, and what moved it.

    ``path``: by day, the ``nowcast``, its ``change`` from the day before, the ``news`` of the figures published in
    between, the effect of ``revisions`` to earlier figures and of ``re-estimation``, and the ``stage`` (forecast,
    nowcast, backcast). ``news``: one row per new figure (day, period, series, group, observed, expected, news, weight,
    impact). ``actual``: the outturn in the data given (NaN if not yet known)."""

    variable: str
    quarter: str
    path: pd.DataFrame
    news: pd.DataFrame
    actual: float = float("nan")
    groups: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    label: str = ""
    provenance: Any = None
    components: tuple[str, ...] = ()  # a component bridge's components: the parts of each day's change (news rows by component)
    shapley: pd.DataFrame | None = None  # order-free news (asked for): by day, each release's and revised series' Shapley value
    shapley_method: str = ""  # how the Shapley values were found (exact, or sampled with a seed)
    axis: str = ""  # the target as the charts' axes name it: its label and units when the data give them, else its name

    def _axis(self) -> str:
        return self.axis or self.variable

    def _title(self, default: str) -> str:
        """A chart's title: the label given (a question the chart answers, say), else the chart's own."""
        return self.label or default

    @property
    def order_free(self) -> bool:
        """Whether the news is split order-free (Shapley values) rather than figure by figure in the order published."""
        return self.shapley is not None

    def _impacts(self) -> pd.DataFrame:
        """The news's parts, one row each: date, group, series, release and impact. Each new figure (in the order
        published), or, order-free, each release's (or figure's) Shapley value; revisions are in ``path``."""
        if self.shapley is None:
            return self.news[["date", "group", "series", "release", "impact"]] if "release" in self.news.columns else \
                self.news.assign(release=self.news["series"])[["date", "group", "series", "release", "impact"]]
        rows = self.shapley[self.shapley["kind"] != "revision"]
        return pd.DataFrame({"date": rows["date"].to_numpy(), "group": rows["group"].to_numpy(), "series": rows["series"].to_numpy(),
                             "release": rows["player"].to_numpy(), "impact": rows["shapley"].to_numpy(float)})

    @property
    def parts(self) -> list[str]:
        """The columns of ``contributions``: groups (in the order given, then series in no group), new data for a model
        without news, then revisions and re-estimation when they moved the nowcast."""
        names = list(self.groups)
        impacts = self._impacts()
        seen = [g for g in dict.fromkeys(impacts["group"]) if g not in names] if len(impacts) else []
        out = names + sorted(seen)
        if NEW_DATA in self.path.columns:
            out.append(NEW_DATA)
        out += [c for c in (REVISIONS, REESTIMATION) if c in self.path.columns and self.path[c].abs().max() > 0]
        return out

    def contributions(self, cumulative: bool = False, by: str = "group") -> pd.DataFrame:
        """The change in the nowcast on each day (after the first), by group of series (each series alone when no
        group names it) plus revisions and re-estimation; ``cumulative``: added up from the first day, so each row sums
        to the nowcast less the first day's. ``by``: "group" (the default: the groups given, a calendar's releases, or
        a component bridge's components), "indicator" (each series), "component" (a component bridge's components)
        or "kind" (news, revisions, re-estimation, new data). Each row adds up to the day's change."""
        frame = self._by_group() if _by(by, self.components) in ("group", "component") else self._split(by)
        return frame.cumsum() if cumulative else frame

    def _by_group(self) -> pd.DataFrame:
        days = self.path.index[1:]
        frame = pd.DataFrame(0.0, index=days, columns=self.parts)
        impacts = self._impacts()
        if len(impacts):
            by = impacts.groupby(["date", "group"])["impact"].sum().unstack(fill_value=0.0)
            by.index = pd.PeriodIndex(by.index, freq="D")
            frame.loc[:, list(by.columns)] = by.reindex(days, fill_value=0.0).to_numpy(float)
        for c in (NEW_DATA, REVISIONS, REESTIMATION):
            if c in frame.columns:
                frame[c] = self.path[c].reindex(days).to_numpy(float)
        return frame

    def _split(self, by: str) -> pd.DataFrame:
        """Each day's change by indicator or by kind: the news rows added up by series (or all as news), and the
        parts that are not any one figure's (revisions, re-estimation, new data; a component bridge's shares) apart.
        The largest parts first, those that are not news last; parts that never moved the nowcast are left out."""
        days = self.path.index[1:]
        frame = pd.DataFrame(index=days)
        impacts = self._impacts()
        if len(impacts):
            if by == "indicator":  # order-free, a release with several series' figures stays one part ("gr, pmi")
                key = impacts["series"].astype(str)
            elif self.components:  # a component bridge's news rows carry their part in "release"
                key = impacts["release"].astype(str).map(_kind_of)
            else:
                key = pd.Series("news", index=impacts.index)
            long = pd.DataFrame({"date": impacts["date"].to_numpy(), "part": key.to_numpy(), "impact": impacts["impact"].to_numpy(float)})
            frame = long.groupby(["date", "part"], sort=False)["impact"].sum().unstack(fill_value=0.0)
            frame.index = pd.PeriodIndex(frame.index, freq="D")
            frame = frame.reindex(days, fill_value=0.0)
        if not self.components:
            for c in (NEW_DATA, REVISIONS, REESTIMATION):
                if c in self.path.columns:
                    frame[c] = self.path[c].reindex(days).to_numpy(float)
        frame = _largest_first(frame.loc[:, frame.abs().sum() > 0]).astype(float)
        frame.columns.name = None
        return frame

    def _flow(self, by: str = "group", top: int | None = 8) -> tuple[pd.DataFrame, int]:
        """The parts the news flow draws: ``contributions(by=by)`` with the parts beyond the ``top`` largest (by their
        total size) added up as "other", which also takes anything the parts leave unexplained, so each row adds up to
        the day's change exactly; and how many parts "other" adds up."""
        frame = self.contributions(by=by)
        if by == "group" and not self.groups:  # no groups given: the largest first, as by indicator
            frame = _largest_first(frame)
        if top is not None and int(top) < 1:
            raise SpecificationError(f"top is how many parts to show apart, at least 1 (or None for all); not {top}")
        keep = list(frame.columns)
        if top is not None and len(keep) > int(top):
            size = frame.abs().sum()
            largest = set(size.sort_values(ascending=False, kind="stable").index[:int(top)])
            keep = [c for c in keep if c in largest]
        shown = frame[keep].copy()
        change = self.path["change"].iloc[1:].to_numpy(float)
        other = change - shown.sum(axis=1).to_numpy(float)
        scale = max(1.0, float(np.nanmax(np.abs(change)))) if len(change) else 1.0
        if len(other) and float(np.nanmax(np.abs(other))) > 1e-12 * scale:
            shown[OTHER] = other + (shown.pop(OTHER).to_numpy(float) if OTHER in shown.columns else 0.0)
        return shown, len(frame.columns) - len(keep)

    @staticmethod
    def _colours(columns: Sequence[str]) -> dict[str, str]:
        """Each part's colour: the palette in turn, "other" grey (the news flow and the waterfall alike)."""
        out, k = {}, 0
        for c in columns:
            if c == OTHER:
                out[c] = OTHER_COLOUR
            else:
                out[c], k = FLOW_COLOURS[k % len(FLOW_COLOURS)], k + 1
        return out

    def _what(self, by: str) -> str:
        """What the parts are, in words."""
        if by != "group":
            return by
        if self.components or self.groups:
            return "component" if self.components else "group"
        impacts = self._impacts()
        released = len(impacts) and (impacts["group"].astype(str) != impacts["series"].astype(str)).any()
        return "release" if released else "indicator"  # a calendar's releases, or each series alone

    @property
    def discrepancy(self) -> float:
        """The largest gap between a day's change in the nowcast and the sum of its parts (zero but for rounding)."""
        if len(self.path) < 2:
            return 0.0
        parts = self.contributions().sum(axis=1)
        return float(np.max(np.abs(self.path["change"].iloc[1:].to_numpy(float) - parts.to_numpy(float))))

    def by_group(self) -> pd.Series:
        """Each part's total contribution over all the days."""
        return self.contributions().sum()

    def summary(self) -> Table:
        p = self.path
        rows = [[str(d), r["stage"], r["nowcast"], r["change"], *[r[c] for c in self._path_parts()]] for d, r in p.iterrows()]
        first, last = p["nowcast"].iloc[0], p["nowcast"].iloc[-1]
        notes = [f"{self.variable} for {self.quarter}: {first:.4g} on {p.index[0]}, {last:.4g} on {p.index[-1]} "
                 f"(change {last - first:+.4g})"]
        if np.isfinite(self.actual):
            notes.append(f"Outturn: {self.actual:.4g} (error of the last nowcast {self.actual - last:+.4g})")
        totals = self.by_group()
        if len(totals):
            notes.append("Contributions: " + "; ".join(f"{k} {v:+.4g}" for k, v in totals.items()))
        if self.provenance is not None:
            notes.append(f"Parameters: {self.provenance.spec.get('reestimate', '')}")
        notes.append(self._order_note())
        return Table(["stage", "nowcast", "change", *self._path_parts()], [r[1:] for r in rows], index=[r[0] for r in rows],
                     index_name="day", title=f"Nowcast tracking: {self.variable} {self.quarter}" + (f" ({self.label})" if self.label else ""),
                     notes=notes)

    def _path_parts(self) -> list[str]:
        if self.components:
            return [c for c in self.components if c in self.path.columns]
        return [c for c in ("news", NEW_DATA, REVISIONS, REESTIMATION) if c in self.path.columns]

    def within(self, component: str, cumulative: bool = False) -> pd.DataFrame:
        """A component bridge's tracking: one component's contribution to each day's change, by release (each
        series' figures, or the release a calendar puts it in, for a dynamic factor model's news) and by part (new
        data for a model without news, revisions, re-estimation, its own published figure, and changes in the shares
        or in the other components that move its contribution). Each row adds up to the component's column of
        ``contributions``."""
        if not self.components:
            raise NowcastBacktestError("this tracking is not of a component bridge: contributions() splits its change")
        if component not in self.components:
            raise NowcastBacktestError(f"no component {component!r}; the components are {', '.join(self.components)}")
        days = self.path.index[1:]
        rows = self.news[self.news["group"] == component]
        frame = rows.groupby(["date", "release"])["impact"].sum().unstack(fill_value=0.0) if len(rows) else pd.DataFrame(index=days)
        frame.index = pd.PeriodIndex(frame.index, freq="D") if len(frame) else days
        frame = frame.reindex(days, fill_value=0.0)
        return frame.cumsum() if cumulative else frame

    def _order_note(self) -> str:
        """How the news was split: in the order published, or order-free (and how the Shapley values were found)."""
        if self.shapley is not None:
            return f"News: order-free (Shapley values; {self.shapley_method})" if self.shapley_method else "News: order-free (Shapley values)"
        method = (self.provenance.method or {}).get("type", "") if self.provenance is not None else ""
        if "figure by figure" in str(method):
            return "News: figure by figure, in the order the figures were published"
        return "News: all the figures at once (a factor model's Kalman filter: no order)" if "chained" in str(method) else \
            "No news by figure: changes split into new data and re-estimation"

    def news_table(self) -> Table:
        """Every new figure, with its group."""
        frame = self.news.copy()
        frame["date"] = frame["date"].astype(str)
        notes = ["impact = weight x news (observed less expected); impacts, revisions and re-estimation add up to the change in the nowcast"]
        if self.shapley is not None:
            notes = ["impact: each figure's, added in the order published; the contributions use the order-free values "
                     "(shapley_table)", self._order_note()]
        return Table.from_frame(frame.set_index("date"), title=f"News: {self.variable} {self.quarter}", notes=notes)

    def shapley_table(self) -> Table:
        """The order-free split of each day's news: each release's (or figure's) and each revised series' Shapley value,
        beside its impact in the order published."""
        if self.shapley is None:
            raise SpecificationError("no order-free split: ask for it with nowcast_tracking(..., shapley=True) (bridge equations and MIDAS)")
        frame = self.shapley.copy()
        frame["date"] = frame["date"].astype(str)
        return Table.from_frame(frame.set_index("date"), title=f"Order-free news: {self.variable} {self.quarter}",
                                notes=[self._order_note(), "shapley: the impact averaged over every order the releases and revisions "
                                       "could have come in; ordered: the impact in the order published. Each day's add up to the same "
                                       "change"])

    def plot(self, cumulative: bool = False) -> Any:
        """The tracking chart: the nowcast as steps over stacked bars of each day's contributions by group (with
        ``cumulative``, the contributions added up since the first day, against the nowcast's change since then), and
        the outturn when known."""
        from .figures import Figure, Line, Panel, contribution_layers

        days = pd.PeriodIndex(self.path.index, freq="D")
        nowcast = pd.Series(self.path["nowcast"].to_numpy(float), index=days)
        layers: list[Any] = []
        parts = self.contributions(cumulative)
        if len(parts) and len(parts.columns):
            parts.index = days[1:]
            bars = contribution_layers(parts)
            layers += [layer for layer in bars if type(layer).__name__ == "Bars"]
        line = _held(nowcast - nowcast.iloc[0] if cumulative else nowcast)
        layers.append(Line(line, "change in the nowcast" if cumulative else "nowcast", color="#222222", step=True))
        if np.isfinite(self.actual) and not cumulative:
            layers.append(Line(pd.Series(self.actual, index=line.index), "outturn", color="#888888", style="--"))
        what = "cumulative contributions" if cumulative else "contributions on each day"
        return Figure((Panel(tuple(layers), ylabel=self._axis(), legend_loc="above"),),
                      title=self._title(f"{self.variable} {self.quarter}: nowcast and {what}"))

    def plot_news_flow(self, by: str = "group", top: int | None = 8) -> Any:
        """The news flow: the nowcast as a step line, one step on each day the data changed, over stacked bars of each
        day's change split into its parts (positive above zero, negative below), so the bars on a day add up to that
        day's step; the outturn as a dashed line when known. ``by``: the parts, as in ``contributions`` ("group",
        "indicator", "component" or "kind"); ``top``: how many parts are drawn apart, the largest over the quarter, the
        rest added up as "other" (None: all). "other" also takes anything the parts leave unexplained, so the bars
        always add up to the change."""
        from .figures import Bars, Figure, Line, Panel, Rule

        days = pd.PeriodIndex(self.path.index, freq="D")
        # the line held one step past the last day, so the last nowcast shows as a step too
        gap = int(np.median(np.diff(days.asi8))) if len(days) > 1 else 7
        held = days.append(pd.PeriodIndex([days[-1] + gap], freq="D"))
        values = self.path["nowcast"].to_numpy(float)
        nowcast = _held(pd.Series(np.append(values, values[-1]), index=held, name="nowcast"))
        frame, folded = self._flow(by, top)
        colours = self._colours(list(frame.columns))
        layers: list[Any] = [Bars(pd.Series(np.append(np.nan, frame[c].to_numpy(float)), index=days, name=str(c)), str(c), color=colours[c],
                                  stacked=True) for c in frame.columns]
        layers += [Rule(0.0), Line(nowcast, "nowcast", color=NOWCAST_COLOUR, step=True)]
        known = np.isfinite(self.actual)
        if known:
            layers.append(Line(pd.Series(self.actual, index=nowcast.index, name="outturn"), "outturn", color=OUTTURN_COLOUR, style="--"))
        first, last = values[0], values[-1]
        subtitle = f"{first:.2f} on {_day(days[0])} to {last:.2f} on {_day(days[-1])}" + (f"; outturn {self.actual:.2f}" if known else "")
        note = f"Bars: each day's change in the nowcast by {self._what(by)}, adding up to the step in the line."
        if OTHER in frame.columns:
            note += f" other: the {folded} smaller parts." if folded else " other: what the parts leave unexplained."
        return Figure((Panel(tuple(layers), ylabel=self._axis(), legend_loc="above"),),
                      title=self._title(f"{self.variable} {self.quarter}: the news flow"),
                      subtitle=subtitle, footnote=note)

    def plot_waterfall(self, by: str = "group", top: int | None = 8) -> Any:
        """From the quarter's first nowcast to its last: each part's contribution over all the days, as floating bars
        that step from the first nowcast to the last (a waterfall chart), and the outturn when known. ``by`` and
        ``top`` as in ``plot_news_flow``, whose colours the parts keep."""
        from .figures import Bars, Figure, Panel, Rule

        days = pd.PeriodIndex(self.path.index, freq="D")
        frame, folded = self._flow(by, top)
        colours = self._colours(list(frame.columns))
        totals = frame.sum()
        first, last = float(self.path["nowcast"].iloc[0]), float(self.path["nowcast"].iloc[-1])
        known = np.isfinite(self.actual)
        start, end = f"first nowcast, {_day(days[0])}: {first:.2f}", f"last nowcast, {_day(days[-1])}: {last:.2f}"
        labels = {c: f"{c} {totals[c]:+.2f}" for c in frame.columns}
        index = pd.Index([start, *labels.values(), end, *([f"outturn: {self.actual:.2f}"] if known else [])])

        def bar(name: str, value: float, base: float, colour: str) -> Any:
            y = pd.Series(0.0, index=index, name=name)
            y[name] = value
            return Bars(y, name, color=colour, horizontal=True, base=pd.Series(base, index=index))

        layers: list[Any] = [bar(start, first, 0.0, NOWCAST_COLOUR)]
        level = first
        for c in frame.columns:
            layers.append(bar(labels[c], float(totals[c]), level, colours[c]))
            level += float(totals[c])
        layers.append(bar(end, last, 0.0, NOWCAST_COLOUR))
        if known:
            layers.append(bar(index[-1], float(self.actual), 0.0, OUTTURN_COLOUR))
        layers.append(Rule(0.0, vertical=True))
        subtitle = f"{first:.2f} to {last:.2f} ({last - first:+.2f}), by {self._what(by)}" + (f"; outturn {self.actual:.2f}" if known else "")
        note = "Each bar starts where the one above it ends."
        if OTHER in frame.columns:
            note += f" other: the {folded} smaller parts." if folded else " other: what the parts leave unexplained."
        return Figure((Panel(tuple(layers), xlabel=self._axis(), legend=False),),
                      title=self._title(f"{self.variable} {self.quarter}: from the first nowcast to the last"), subtitle=subtitle,
                      footnote=note)

    def contributions_table(self, by: str = "group", top: int | None = 8) -> Table:
        """The news flow's numbers: on each day, the nowcast, its change and the parts of the change (as
        ``plot_news_flow`` draws them), the part that moved it most and the series released; the last row the totals
        from the first day's nowcast to the last."""
        frame, folded = self._flow(by, top)
        path = self.path
        released: dict[Any, str] = {}
        if len(self.news):
            for day, rows in self.news.groupby("date", sort=False):
                names = [str(n) for n in dict.fromkeys(rows["series"]) if str(n) not in _NOT_NEWS]
                released[pd.Period(day, freq="D")] = ", ".join(names)

        def largest(values: pd.Series) -> str:
            if not len(values) or float(values.abs().max()) <= 1e-12:
                return ""
            return str(values.abs().idxmax())

        nan = float("nan")
        rows = [[float(path["nowcast"].iloc[0]), nan, *[nan] * len(frame.columns), "", ""]]
        for day in frame.index:
            parts = frame.loc[day]
            rows.append([float(path.loc[day, "nowcast"]), float(path.loc[day, "change"]), *parts.to_numpy(float), largest(parts),
                         released.get(day, "")])
        first, last = float(path["nowcast"].iloc[0]), float(path["nowcast"].iloc[-1])
        totals = frame.sum()
        rows.append([last, last - first, *totals.to_numpy(float), largest(totals), ""])
        notes = [(f"Each day's change by {self._what(by)}: the parts add up to the change. The total row: from the first day's "
                  f"nowcast ({first:.4g}) to the last ({last:.4g}).")]
        if OTHER in frame.columns:
            notes.append(f"other: the {folded} smaller parts" if folded else "other: what the parts leave unexplained")
        return Table(["nowcast", "change", *[str(c) for c in frame.columns], "moved most", "released"], rows,
                     index=[str(d) for d in path.index] + ["total"], index_name="day",
                     title=f"Contributions to the nowcast: {self.variable} {self.quarter}", notes=notes)

    def __repr__(self) -> str:
        return f"<NowcastTracking {self.variable} {self.quarter}: {len(self.path)} days, {len(self.news)} new figures>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


def _held(line: pd.Series) -> pd.Series:
    """A step line on days: on every day from its first to its last, each value held until the next, so it is drawn
    across the days without news rather than broken there."""
    if len(line) < 2:
        return line
    index = pd.PeriodIndex(line.index, freq="D")
    every = pd.period_range(index[0], index[-1], freq="D")
    return pd.Series(line.to_numpy(float), index=index).reindex(every).ffill().rename(line.name)


def _by(by: str, components: Sequence[str]) -> str:
    if by not in BY:
        raise SpecificationError(f"by is one of {', '.join(BY)}; not {by!r}")
    if by == "component" and not components:
        raise NowcastBacktestError("only a component bridge's tracking has components: by is group, indicator or kind")
    return by


def _largest_first(frame: pd.DataFrame) -> pd.DataFrame:
    """The parts that are news by their total size, largest first; then those that are not (revisions...), in order."""
    size = frame.abs().sum()
    news = sorted([c for c in frame.columns if c not in _NOT_NEWS], key=lambda c: (-size[c], str(c)))
    return frame[news + [c for c in _NOT_NEWS if c in frame.columns]]


def _kind_of(release: str) -> str:
    """A component bridge's part of a change by kind: news (an indicator's figures), or a part that is not news
    (revisions, re-estimation, new data, shares, other components, a component's own published figure)."""
    if release in _NOT_NEWS:
        return release
    return "published figures" if release.endswith(" (its figure)") else "news"


def _day(day: Any) -> str:
    """A day as the charts write it: 17 Feb 2025."""
    return pd.Period(day, freq="D").strftime("%d %b %Y").lstrip("0")


def _value(series: pd.Series, q: pd.Period) -> float:
    from .nowcast_backtest import _as_quarterly

    s = _as_quarterly(series) if len(series) else series
    if q not in s.index:
        raise NowcastBacktestError(f"the model gives no nowcast of {q}")
    return float(s[q])


def _by_figure(spec: Any) -> bool:
    """Whether the model's change is split figure by figure: a dynamic factor model (its Kalman filter's news), a bridge
    equation or a MIDAS model (``news``: the figures added one at a time, parameters held fixed)."""
    from .midas import MIDAS
    from .nowcast import Bridge

    return spec.is_factor or (spec.refits and isinstance(spec.spec, (Bridge, MIDAS)))


def _fit(spec: Any, low: Dataset, high: Dataset) -> Any:
    """Estimate; a dynamic factor model's estimates are then applied to the same data (``update``), as every later day's
    are, so that each day's nowcast is the one the news starts from (an estimate that stopped before converging keeps
    the states of its next-to-last step)."""
    fitted = spec.fit(low, high)
    return fitted.update(low, high) if spec.is_factor else fitted


@maturity("beta")
@api("pymetrix:nowcast_tracking")
def nowcast_tracking(model: Any, low: Dataset, high: Dataset, variable: str, quarter: Any, days: tuple[int, int] = (-180, 30),
                     step: int = 7, groups: Mapping[str, Sequence[str]] | None = None, reestimate: Any = "once",
                     lags: Mapping[str, int] | None = None, label: str = "", calendar: Any = None,
                     weekly: Dataset | None = None, shapley: bool | str = False, draws: int | None = None,
                     seed: int | None = 0, vintages: Any = None) -> NowcastTracking:
    """Follow the nowcast of ``variable`` for ``quarter`` from ``days[0]`` to ``days[1]`` days around the quarter's end,
    every ``step`` days (stopping when the quarter's figure comes out), from the data as known on each day.

    ``model``: a ``DynamicFactor``, ``Bridge`` or ``MIDAS`` specification or fitted model (news figure by figure: a
    factor model's from its Kalman filter, a bridge equation's or MIDAS model's by adding the figures one at a time
    in the order they were published, by ``calendar`` when given), any other specification with ``fit(low, high)``
    or a function (low, high) -> nowcasts (the change split into new data and re-estimation), as for
    ``nowcast_backtest``. ``groups``: names for sets of series, e.g. {"surveys": ["pmi"], "real": ["gr", "gip"]}, whose
    news is added up; series in no group stand alone. ``reestimate``: "once" (on the first day; the default, so every
    change is news), on the first day of each "quarter" or "year", "each" day, or a number of days. ``lags``:
    publication lags, as for ``as_of``. ``calendar``: a ``ReleaseCalendar``, the actual release dates (as for
    ``as_of``); series in no group then have their news added up by the release they come out in (the Employment
    Situation's payrolls, unemployment and hours together), and with ``step=0`` the days are the calendar's release
    days in the window instead of a fixed grid. ``weekly``: weekly or daily series for the model, made monthly on each
    day from what was known then (``weekly_to_monthly``: complete months' means, and the month so far as ``name_mtd``)
    and put beside ``high``, as in ``nowcast_backtest``.

    ``shapley``: False (the default) splits a bridge equation's or MIDAS model's news figure by figure in the order
    published; True (or "release") order-free, each day's change into each release's and each series' revisions'
    Shapley value ("figure": each figure's), exact while the orders are few enough, else over ``draws`` orders drawn
    with ``seed`` (``FittedBridge.news``). The values are in ``shapley`` and the contributions, news flow and waterfall
    use them; ``news`` keeps each figure's impact in the order published. A factor model's news has no order to free
    it of (every figure at once), so ``shapley`` changes nothing there, and says so.

    ``vintages``: a ``VintageTable`` (``read_vintages``), a list of them or a dict of them by series, as for
    ``nowcast_backtest``: each day uses the vintage of each of those series published by then, so a figure is as it
    was first published and a later revision of it is news (a revision) on the day it comes out; series derived from
    them are recomputed. Without them the data given are cut to what was published each day, keeping later revisions.
    ``label``: a name for the tracking, and the charts' title when given (e.g. the question they answer); the charts'
    axis names the target by its label and units when the data give them (``Dataset.with_info``).

    The parts of each day's change (news by figure, revisions, re-estimation) add up to the change exactly."""
    from .metadata import Provenance
    from .nowcast_backtest import _REESTIMATE, _calendar_text, _Known, _reestimate_text
    from .vintages import as_tables

    if variable not in low.names:
        raise SpecificationError(f"no series {variable!r} in the quarterly data")
    if isinstance(reestimate, str) and reestimate.strip().isdigit():
        reestimate = int(reestimate)
    if not isinstance(reestimate, (int, np.integer)) and reestimate not in _REESTIMATE:
        raise SpecificationError(f"reestimate is one of {', '.join(_REESTIMATE)} or a number of days; not {reestimate!r}")
    if shapley not in (False, None, True, "release", "figure"):
        raise SpecificationError(f"shapley is False (news in the order published), True or 'release' (order-free, by release) or "
                                 f"'figure' (order-free, by figure); not {shapley!r}")
    q = pd.Period(str(quarter), freq="Q")
    spec = _model(model, variable)
    from .nowcast_components import ComponentBridge

    if isinstance(spec.spec, ComponentBridge):  # each day's change by component, and within each by release
        from .nowcast_components import track_components

        if shapley:
            raise SpecificationError("order-free news (shapley=) is for a bridge equation's or MIDAS model's own tracking; a "
                                     "component bridge's is split by component, each in the order published")
        if vintages is not None:
            raise SpecificationError("vintages= is for a bridge equation's, MIDAS model's or factor model's tracking; a component "
                                     "bridge's follows the data given")

        return track_components(spec.spec, low, high, variable, q, days, step, groups, reestimate, lags, label, calendar, weekly)
    group_of = _group_of(groups)
    figures = _by_figure(spec)  # news figure by figure: a factor model's, or a bridge equation's or MIDAS model's
    if shapley and not figures:
        raise SpecificationError("order-free news (shapley=) needs news figure by figure: a bridge equation or MIDAS model "
                                 "(a function of the data has no news, only new data)")
    order_free = bool(shapley) and not spec.is_factor  # a factor model's news is all at once: nothing to average over
    lags = dict(lags or {}) or None  # series made from others are dated by the figures they use (release_days)
    if calendar is not None:
        resolved = calendar.for_data(high).for_data(low)
        group_of = {**{s: resolved.release_of(s) for s in [*high.names, *low.names] if s in set(resolved.series)}, **group_of}
    if int(step) == 0:
        if calendar is None:
            raise SpecificationError("step=0 means the release days of a calendar: give calendar=")
        first_day, last_day = _quarter_end(q) + pd.Timedelta(days=int(days[0])), _quarter_end(q) + pd.Timedelta(days=int(days[1]))
        dates = [first_day, *[d for d in calendar.release_days(first_day, last_day) if d > first_day]]
    else:
        dates = [_quarter_end(q) + pd.Timedelta(days=d) for d in _offsets(days, int(step))]
    tables = as_tables(vintages) if vintages is not None else {}
    unknown = [n for n in tables if n not in low.names and n not in high.names]
    if unknown:
        raise SpecificationError(f"vintages are given for {', '.join(unknown)}, which are in neither dataset")
    at, plain = _Known(lags, calendar, tables or None, weekly), _Known(lags, calendar, tables or None)
    known = []
    for day in dates:  # only the days before the quarter's figure is out
        lo = plain(low, low, day)[0]
        last = lo.frame[variable].last_valid_index()
        if last is not None and pd.Period(str(last), freq="Q") >= q:
            break
        known.append(day)
    if not known:
        raise NowcastBacktestError(f"{variable} for {q} is already published on the first day ({dates[0].date() if dates else ''})")
    flags = _estimation_days(known, reestimate if spec.refits else "each")
    rows, news_rows, shapley_rows, shapley_methods = [], [], [], []
    fitted, previous_key, value, previous_data = None, None, np.nan, None
    for k, (day, new) in enumerate(zip(known, flags)):
        lo, hi, _ = at(low, high, day)
        key = _information(lo, hi)
        row = {"date": day, "stage": _stage(day, q)}
        parts = {"news": 0.0, REVISIONS: 0.0, REESTIMATION: 0.0} if figures else {NEW_DATA: 0.0, REESTIMATION: 0.0}
        if k == 0:
            fitted = _fit(spec, lo, hi)
            value = _value(spec.predict(fitted, lo, hi, q, fresh=True), q)
        else:
            before = value
            if spec.is_factor:
                if key != previous_key:
                    updated = fitted.update(lo, hi)
                    news = updated.news(fitted, variable, str(q))
                    impact = float(news.details["impact"].sum()) if news.available else np.nan  # missing: no breakdown
                    parts["news"], parts[REVISIONS] = impact, float(news.revisions)
                    for d in news.details.itertuples(index=False):
                        news_rows.append({"date": day, "period": d.period, "series": d.series, "group": group_of.get(d.series, d.series),
                                          "observed": d.observed, "expected": d.expected, "news": d.news, "weight": d.weight, "impact": d.impact})
                    fitted, value = updated, float(news.after)
            elif figures:
                if key != previous_key:  # the figures added one at a time to the last day's data, parameters held fixed
                    news = fitted.news(lo, hi, *previous_data, period=str(q), calendar=calendar, lags=lags,
                                       **({"shapley": shapley, "draws": draws, "seed": seed} if order_free else {}))
                    impact = float(news.details["impact"].sum()) if news.available else np.nan
                    parts["news"], parts[REVISIONS] = impact, float(news.revisions) if news.available else np.nan
                    if order_free and news.shapley is not None:  # the day's parts order-free: they add up to the same change
                        free = news.shapley
                        revision = free["kind"] == "revision"
                        if news.available:
                            parts["news"] = float(free.loc[~revision, "shapley"].sum())
                            parts[REVISIONS] = float(free.loc[revision, "shapley"].sum())
                        shapley_methods.append(news.shapley_method)
                        for r in free.itertuples(index=False):
                            names = [x.strip() for x in str(r.series).split(",") if x.strip()]
                            group = ", ".join(dict.fromkeys(group_of.get(x, x) for x in names)) if r.kind != "revision" else REVISIONS
                            shapley_rows.append({"date": day, "player": r.player, "kind": r.kind, "released": r.released,
                                                 "figures": r.figures, "series": r.series, "group": group, "shapley": r.shapley,
                                                 "ordered": r.ordered, "se": r.se})
                    for d in news.details.itertuples(index=False):
                        news_rows.append({"date": day, "period": d.period, "series": d.series, "group": group_of.get(d.series, d.series),
                                          "observed": d.observed, "expected": d.expected, "news": d.news, "weight": d.weight, "impact": d.impact})
                    value = float(news.after)
            elif spec.refits:
                if key != previous_key:
                    value = _value(spec.predict(fitted, lo, hi, q, fresh=False), q)
                    parts[NEW_DATA] = value - before
            else:
                value = _value(spec.predict(None, lo, hi, q, fresh=True), q)
                parts[NEW_DATA] = value - before
            if new and spec.refits:
                with_old = value
                fitted = _fit(spec, lo, hi)
                value = _value(spec.predict(fitted, lo, hi, q, fresh=True), q)
                parts[REESTIMATION] = value - with_old
            row["change"] = value - before
        previous_key, previous_data = key, (lo, hi)
        rows.append({**row, "nowcast": value, "change": row.get("change", np.nan), **parts})
    path = pd.DataFrame(rows).set_index("date")
    path.index = pd.PeriodIndex(pd.DatetimeIndex(path.index), freq="D", name="date")
    if len(path):
        for c in path.columns.difference(["stage", "nowcast", "change"]):
            path.loc[path.index[0], c] = np.nan
    news_frame = pd.DataFrame(news_rows, columns=["date", "period", "series", "group", "observed", "expected", "news", "weight", "impact"])
    if len(news_frame):
        news_frame["date"] = pd.PeriodIndex(pd.DatetimeIndex(news_frame["date"]), freq="D")
    shapley_frame, shapley_method = None, ""
    if order_free:
        shapley_frame = pd.DataFrame(shapley_rows, columns=SHAPLEY_COLUMNS)
        if len(shapley_frame):
            shapley_frame["date"] = pd.PeriodIndex(pd.DatetimeIndex(shapley_frame["date"]), freq="D")
        shapley_method = _methods_text(shapley_methods)
    actual = float(low.frame[variable].astype(float).get(q, np.nan))
    from ._capture import data_fingerprint
    from ._version import __version__

    what = type(spec.spec).__name__ if spec.refits else getattr(spec.function, "__name__", type(spec.function).__name__)
    prov = Provenance(
        data_vintages={n: d.variables[n].vintage for d in (low, high) for n in d.names if n in d.variables},
        spec={"what": what, "target": variable, "quarter": str(q), "days": [int(days[0]), int(days[1])], "step": int(step),
              "reestimate": _reestimate_text(spec, reestimate), "groups": {g: list(v) for g, v in (groups or {}).items()},
              "publication lags": dict(lags) if lags else "each series' release_lag",
              **({"release calendar": _calendar_text(calendar)} if calendar is not None else {}),
              **({"vintages": sorted(tables)} if tables else {}),
              **({"weekly": f"{', '.join(weekly.names)} by {weekly.frame.index.freqstr}, made monthly on each day (month to date)"}
                 if weekly is not None else {}),
              **({"news order": _order_text(shapley, spec.is_factor, draws, seed)} if shapley else {})},
        method={"type": "nowcast tracking: news chained between days (data as known on each day, not revised)" if spec.is_factor
                else ("nowcast tracking: news order-free (each release's and revised series' Shapley value over the orders they "
                      "could have come in, parameters held fixed), chained between days" if order_free else
                      "nowcast tracking: news figure by figure (added one at a time in the order published, parameters held fixed), "
                      "chained between days" if figures else "nowcast tracking: changes split into new data and re-estimation"),
                "estimations": int(sum(flags)) if spec.refits else 0,
                **({"order-free": f"Shapley values, {shapley_method}"} if shapley_method else {})},
        sample=(str(known[0].date()), str(known[-1].date())), nobs=len(path), dropped=len(dates) - len(known), package_version=__version__,
        data_fingerprint=data_fingerprint(high) or "")
    grouped = {str(g): tuple([v] if isinstance(v, str) else v) for g, v in (groups or {}).items()}
    info = low.variables.get(variable)
    axis = ", ".join(x for x in (getattr(info, "label", "") or variable, getattr(info, "units", "")) if x)
    return NowcastTracking(variable, str(q), path, news_frame, actual, grouped, label, prov, shapley=shapley_frame, axis=axis,
                           shapley_method=shapley_method)


SHAPLEY_COLUMNS = ["date", "player", "kind", "released", "figures", "series", "group", "shapley", "ordered", "se"]


def _order_text(shapley: Any, factor: bool, draws: int | None, seed: int | None) -> str:
    """The news order asked for, in words, for the provenance."""
    if factor:
        return "order-free asked for: a factor model's news is all the figures at once, so the same"
    by = "each figure" if shapley == "figure" else "each release"
    return f"order-free (Shapley values of {by} and each series' revisions; draws {draws or 'automatic'}, seed {seed})"


def _methods_text(methods: Sequence[str]) -> str:
    """How each day's Shapley values were found, in one line: exact on every day, or sampled on some."""
    methods = [m for m in methods if not m.startswith("none")]
    if not methods:
        return "no new figures"
    sampled = [m for m in methods if m.startswith("sampled")]
    if not sampled:
        return f"exact on each of the {len(methods)} days with new figures"
    return f"sampled on {len(sampled)} of the {len(methods)} days with new figures ({sampled[0]}), exact on the rest"
