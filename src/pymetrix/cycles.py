"""Business-cycle dating: the peaks and troughs of a series, the phases between them and their statistics.

    date_cycles(data, "gdp")                      # quarterly: Harding and Pagan's BBQ; monthly: Bry and Boschan
    date_cycles(data, "ly", detrend=HP())         # a growth cycle: turning points of the deviation from trend
    dating.phases                                 # 1 in recession (after a peak, through the trough), 0 otherwise
    dating.summary()                              # durations, amplitudes, cumulative movements and excess by phase
    concordance(dating, other)                    # Harding and Pagan's concordance index, with their HAC t-test

Classical cycles are dated on the level of a series (usually its log); growth cycles on its deviation from a trend,
given as a filtered gap or with ``detrend=`` (any trend-cycle filter: ``HP()``, ``Hamilton()``, ``BaxterKing()``,
``ChristianoFitzgerald()``, or their names). A recession runs from the period after a peak through the trough, as
:mod:`pymetrix.recessions` dates the NBER's.

The turning points are found in two steps. Candidates are the local extremes: a peak is higher than the ``k`` values
on either side of it, a trough lower. They are then censored, repeating until nothing changes:

- alternation: of two peaks with no trough between them the higher is kept, of two troughs the lower;
- a peak must be higher than the troughs next to it (a recession falls, an expansion rises);
- no turning point within ``ends`` periods of either end of the series; and the first turning point is dropped if it
  is a peak and an earlier value is higher, or a trough and an earlier value is lower, and likewise the last turning
  point against the values after it (Bry and Boschan's rule for the ends);
- a cycle (peak to peak, trough to trough) lasts at least ``min_cycle`` periods: of a shorter one, the lower peak (the
  higher trough) is dropped, the shortest cycle first;
- a phase (peak to trough, trough to peak) lasts at least ``min_phase`` periods: of a shorter one, the turning point
  that ends it is dropped, the shortest first, and alternation then keeps the more extreme of the two around it.

Harding and Pagan's (2002) BBQ, for quarterly data, applies these rules to the series itself, with k = 2, phases of at
least 2 quarters and cycles of at least 5. Bry and Boschan's (1971) procedure, for monthly data, finds the turning
points in smoothed versions of the series first and then traces them back: extreme values (more than 3.5 standard
deviations from a Spencer curve) are replaced by the curve; turning points are found in a centred 12-month moving
average (higher or lower than the 5 months on either side) and alternated; each is moved to the highest (lowest)
value of the Spencer curve within 5 months, and cycles shorter than 15 months are removed; each is moved to the
extreme of a short moving average (3 to 6 months, by the months for cyclical dominance) within 5 months, and then to
the extreme of the series itself within 4 months (or the short average's span, if longer); finally turns within 6
months of the ends, cycles shorter than 15 months and phases shorter than 5 months are removed. The Spencer curve and
the 12-month average are extended past the ends of the series by the average of its four end values (pymetrix's
choice: the procedure needs values there, and the published description does not say how they were made).

The statistics are Harding and Pagan's (2002), for each complete phase (bounded by two turning points): its duration
D in periods; its amplitude A, the change from its first to its last turning point (in the series' units: 100 times
the log of a series gives per cent); the cumulative movement C, the area between the path and the level at the
phase's start, by the trapezoidal rule; the triangle approximation A D / 2, and the excess (C - A D / 2) / D, which is
positive when the movement was faster early in the phase than late; and the steepness A / D.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from ._api import api
from .errors import SpecificationError
from ._maturity import maturity
from ._positional import positional

if TYPE_CHECKING:
    from .figures import Figure
    from .output import Table
    from .stats.base import TestResult

__all__ = ["CycleDating", "SPENCER", "concordance", "date_cycles"]

#: the 15-term Spencer curve's weights (they sum to one)
SPENCER = np.array([-3, -6, -5, 3, 21, 46, 67, 74, 67, 46, 21, 3, -5, -6, -3], dtype=float) / 320.0

METHODS = ("auto", "bbq", "bry_boschan")
# published defaults by periods per year: (k, min_phase, min_cycle, ends)
_BBQ_DEFAULTS = {4: (2, 2, 5, 2), 12: (5, 5, 15, 6), 1: (1, 1, 2, 1)}
_BB_DEFAULTS = (5, 5, 15, 6)  # Bry and Boschan, monthly
_FILTERS = {"hp": "HP", "hamilton": "Hamilton", "baxter_king": "BaxterKing", "christiano_fitzgerald": "ChristianoFitzgerald",
            "moving_average": "MovingAverage"}

Turn = tuple[int, int]  # (position, +1 peak / -1 trough)


# -- the rules ---------------------------------------------------------------------------------------------------------


def _extrema(y: np.ndarray, k: int) -> list[Turn]:
    """Local peaks (higher than the k values on either side) and troughs (lower); windows with missing values are skipped."""
    out: list[Turn] = []
    for t in range(k, len(y) - k):
        w = y[t - k:t + k + 1]
        if not np.all(np.isfinite(w)):
            continue
        others = np.delete(w, k)
        if np.all(y[t] > others):
            out.append((t, 1))
        elif np.all(y[t] < others):
            out.append((t, -1))
    return out


def _alternate(turns: Sequence[Turn], y: np.ndarray) -> list[Turn]:
    """Peaks and troughs alternating: of two peaks in a row the higher is kept, of two troughs the lower (the earlier on a tie)."""
    out: list[Turn] = []
    for t, s in sorted(set(turns)):
        if out and out[-1][0] == t:
            continue
        if out and out[-1][1] == s:
            if s * (y[t] - y[out[-1][0]]) > 0:
                out[-1] = (t, s)
        else:
            out.append((t, s))
    return out


def _drop_phase(turns: list[Turn], i: int, y: np.ndarray) -> list[Turn]:
    """Remove the turning point that ends the phase from turns[i] to turns[i + 1]; alternation keeps the more extreme
    of the two turning points of its kind around it."""
    return _alternate(turns[:i + 1] + turns[i + 2:], y)


def _censor(y: np.ndarray, turns: Sequence[Turn], min_phase: int, min_cycle: int, ends: int, end_values: bool = True) -> list[Turn]:
    """Apply the censoring rules until nothing changes (the module docstring lists them)."""
    n = len(y)
    out = _alternate(turns, y)
    for _ in range(10 * n + 10):
        before = list(out)
        while True:  # a peak above the troughs next to it
            wrong = [i for i in range(len(out) - 1) if out[i][1] * (y[out[i][0]] - y[out[i + 1][0]]) <= 0]
            if not wrong:
                break
            out = _drop_phase(out, wrong[0], y)
        out = _alternate([(t, s) for t, s in out if ends <= t <= n - 1 - ends], y)
        if end_values:
            while out and np.any(out[0][1] * (y[:out[0][0]] - y[out[0][0]]) > 0):
                out = out[1:]
            while out and np.any(out[-1][1] * (y[out[-1][0] + 1:] - y[out[-1][0]]) > 0):
                out = out[:-1]
        while True:  # cycles
            short = [(out[i + 2][0] - out[i][0], i) for i in range(len(out) - 2) if out[i + 2][0] - out[i][0] < min_cycle]
            if not short:
                break
            _, i = min(short)
            (a, s), (b, _) = out[i], out[i + 2]
            drop = a if s * (y[a] - y[b]) < 0 else b  # the lower peak, the higher trough (the later on a tie)
            out = _alternate([x for x in out if x[0] != drop], y)
        while True:  # phases
            short = [(out[i + 1][0] - out[i][0], i) for i in range(len(out) - 1) if out[i + 1][0] - out[i][0] < min_phase]
            if not short:
                break
            _, i = min(short)
            out = _drop_phase(out, i, y)
        if out == before:
            return out
    return out  # pragma: no cover - every pass removes a turning point or stops


def _bbq(y: np.ndarray, k: int, min_phase: int, min_cycle: int, ends: int) -> tuple[list[Turn], dict[str, Any]]:
    return _censor(y, _extrema(y, k), min_phase, min_cycle, ends), {}


def _extend(y: np.ndarray, m: int) -> np.ndarray:
    """The series with m values added at each end, each the average of the four values at that end."""
    return np.r_[np.repeat(y[:4].mean(), m), y, np.repeat(y[-4:].mean(), m)]


def _spencer(y: np.ndarray) -> np.ndarray:
    return np.convolve(_extend(y, 7), SPENCER[::-1], mode="valid")


def _ma12(y: np.ndarray) -> np.ndarray:
    """The centred 12-month moving average (2 x 12: half weights on the two ends of a 13-month span)."""
    w = np.r_[0.5, np.ones(11), 0.5] / 12.0
    return np.convolve(_extend(y, 6), w, mode="valid")


def _centred_ma(y: np.ndarray, span: int) -> np.ndarray:
    return pd.Series(y).rolling(span, center=True, min_periods=1).mean().to_numpy()


def _mcd(irregular: np.ndarray, trend_cycle: np.ndarray, most: int = 6) -> int:
    """Months for cyclical dominance: the shortest span over which the average absolute change in the trend-cycle
    exceeds that in the irregular (at most ``most``)."""
    for j in range(1, most + 1):
        i_change = np.mean(np.abs(irregular[j:] - irregular[:-j]))
        c_change = np.mean(np.abs(trend_cycle[j:] - trend_cycle[:-j]))
        if c_change > 0 and i_change / c_change < 1:
            return j
    return most


def _move(turns: Sequence[Turn], z: np.ndarray, width: int) -> list[Turn]:
    """Each turning point moved to the highest (peak) or lowest (trough) value of ``z`` within ``width`` periods of it."""
    n = len(z)
    out = []
    for t, s in turns:
        lo, hi = max(0, t - width), min(n, t + width + 1)
        out.append((lo + int(np.argmax(s * z[lo:hi])), s))
    return _alternate(out, z)


def _bry_boschan(y: np.ndarray, k: int, min_phase: int, min_cycle: int, ends: int, outliers: float | None,
                 short_window: int | None) -> tuple[list[Turn], dict[str, Any]]:
    if len(y) < 2 * max(k, 7) + 1:
        raise SpecificationError(f"the Bry-Boschan procedure needs more than {2 * max(k, 7)} observations")
    spencer = _spencer(y)
    adjusted = y.copy()
    replaced = 0
    if outliers:
        irregular = y - spencer
        sd = irregular.std(ddof=1)
        extreme = np.abs(irregular) > outliers * sd if sd > 0 else np.zeros(len(y), bool)
        adjusted = np.where(extreme, spencer, y)
        replaced = int(extreme.sum())
        spencer = _spencer(adjusted)
    mcd = _mcd(adjusted - spencer, spencer)
    span = int(short_window) if short_window else min(max(mcd, 3), 6)
    ma = _ma12(adjusted)
    turns = _alternate(_extrema(ma, k), ma)
    turns = _move(turns, spencer, k)
    turns = _censor(spencer, turns, 1, min_cycle, 0, end_values=False)
    short = _centred_ma(adjusted, span)
    turns = _move(turns, short, k)
    turns = _move(turns, y, max(4, span))
    return _censor(y, turns, min_phase, min_cycle, ends), {"outliers replaced": replaced, "months for cyclical dominance": mcd,
                                                            "short moving average": span}


# -- inputs ------------------------------------------------------------------------------------------------------------


def _per_year(index: pd.PeriodIndex) -> int:
    from .recessions import _code

    code = _code(index.freq)
    return {"M": 12, "Q": 4, "Y": 1}.get(code, 0)


def _filter(detrend: Any) -> Any:
    if detrend is None or detrend is False or (isinstance(detrend, str) and detrend.strip().lower() in ("", "none")):
        return None
    if isinstance(detrend, str):
        from . import filters

        key = detrend.strip().lower().replace("-", "_").replace(" ", "_")
        if key not in _FILTERS:
            raise SpecificationError(f"detrend is a trend-cycle filter (HP(), Hamilton()...) or one of {', '.join(_FILTERS)}; not {detrend!r}")
        return getattr(filters, _FILTERS[key])()
    if not (hasattr(detrend, "trend") or hasattr(detrend, "cycle")) or not hasattr(detrend, "describe"):
        raise SpecificationError("detrend is a trend-cycle filter such as HP() or Hamilton(), or its name")
    return detrend


def _series_of(data: Any, series: str | None) -> tuple[pd.Series, str]:
    from .data import Dataset

    if isinstance(data, pd.Series):
        return data.astype(float), str(series or data.name or "series")
    if not isinstance(data, Dataset):
        raise SpecificationError(f"data must be a dataset or a pandas Series, not {type(data).__name__}")
    if data.time_axis is None:
        raise SpecificationError("business-cycle dating needs dated (time-series or panel) data")
    if series is None:
        numeric = [n for n in data.names if pd.api.types.is_numeric_dtype(data.frame[n])]
        if len(numeric) != 1:
            raise SpecificationError("name the series to date: series='...'")
        series = numeric[0]
    if series not in data.names:
        raise SpecificationError(f"no series {series!r} in the data")
    return data.in_sample()[series].astype(float), series


def _groups(s: pd.Series) -> list[tuple[Any, pd.Series]]:
    """(entity, series indexed by period) for each entity of a panel, or (None, the series)."""
    if isinstance(s.index, pd.MultiIndex):
        levels = list(range(s.index.nlevels - 1))
        out = []
        for key, g in s.groupby(level=levels if len(levels) > 1 else 0, sort=False):
            inner = g.droplevel(levels).sort_index()
            out.append((key, inner))
        return out
    return [(None, s.sort_index())]


def _stretch(values: np.ndarray, name: str) -> tuple[int, int]:
    ok = np.flatnonzero(np.isfinite(values))
    if not len(ok):
        raise SpecificationError(f"{name} has no values")
    first, last = int(ok[0]), int(ok[-1])
    if len(ok) != last - first + 1:
        raise SpecificationError(f"{name} has missing values inside its sample; dating needs an unbroken series")
    return first, last + 1


# -- the result --------------------------------------------------------------------------------------------------------

_PHASE = {1: "recession", -1: "expansion"}  # the phase that starts at a peak (+1) or a trough (-1)


def _phase_rows(y: pd.Series, turns: Sequence[Turn]) -> list[dict[str, Any]]:
    v = y.to_numpy(float)
    rows = []
    for (a, s), (b, _) in zip(turns[:-1], turns[1:]):
        d = b - a
        amp = v[b] - v[a]
        cum = float(np.sum(v[a + 1:b + 1] - v[a]) - amp / 2)
        triangle = amp * d / 2
        rows.append({"phase": _PHASE[s], "start": y.index[a], "end": y.index[b], "duration": d, "amplitude": amp,
                     "cumulative": cum, "triangle": triangle, "excess": (cum - triangle) / d, "steepness": amp / d})
    return rows


def _recession_flags(n: int, turns: Sequence[Turn]) -> np.ndarray:
    flags = np.zeros(n)
    if not turns:
        return flags
    state = 0.0 if turns[0][1] == 1 else 1.0  # before the first turning point: the phase leading into it
    t0 = 0
    for t, s in turns:
        flags[t0:t + 1] = state
        state = 1.0 if s == 1 else 0.0
        t0 = t + 1
    flags[t0:] = state
    return flags


@dataclass(frozen=True, eq=False)
class CycleDating:
    """Business-cycle turning points: ``turns`` (one row per peak or trough: its period, type and value, and the entity
    in a panel), the ``values`` dated (the series, or its deviation from trend for a growth cycle), ``phases`` (1 in
    recession, from the period after a peak through the trough), the ``method`` and its ``settings``, and Harding and
    Pagan's statistics of each complete phase (``phase_frame``) and on average (``statistics``)."""

    values: pd.Series
    turns: pd.DataFrame
    phases: pd.Series
    method: str
    settings: Mapping[str, Any]
    label: str = ""
    detrend: str = ""
    panel: bool = False
    phase_frame: pd.DataFrame = field(default_factory=pd.DataFrame)
    provenance: Any = None

    # -- the dates
    @property
    def peaks(self) -> pd.Index:
        """The peaks' periods (in a panel, (entity, period) pairs)."""
        return self._of("peak")

    @property
    def troughs(self) -> pd.Index:
        """The troughs' periods (in a panel, (entity, period) pairs)."""
        return self._of("trough")

    def _of(self, kind: str) -> pd.Index:
        rows = self.turns[self.turns["type"] == kind]
        if self.panel:
            return pd.MultiIndex.from_frame(rows[["entity", "period"]])
        return pd.PeriodIndex(rows["period"].tolist(), freq=self.values.index.freq) if len(rows) else pd.PeriodIndex([], freq=self.values.index.freq)

    @property
    def entities(self) -> list[Any]:
        return list(dict.fromkeys(self.values.index.get_level_values(0))) if self.panel else []

    def _entity(self, entity: Any = None) -> tuple[pd.Series, pd.DataFrame, pd.Series]:
        """The values, turning points and phases of one entity (the first, by default), or of the series."""
        if not self.panel:
            return self.values, self.turns, self.phases
        names = self.entities
        key = names[0] if entity is None else entity
        if key not in names:
            raise SpecificationError(f"no entity {entity!r}; entities: {', '.join(map(str, names))}")
        return (self.values.xs(key, level=0), self.turns[self.turns["entity"] == key].drop(columns="entity"),
                self.phases.xs(key, level=0))

    def spans(self, entity: Any = None) -> tuple[tuple[str, str, str], ...]:
        """The recessions as (first period, last period, label), the form figures shade: from the period after each
        peak through the trough (or the end of the data)."""
        flags = self._entity(entity)[2].dropna()
        out, start, prev = [], None, None  # prev: the period before this one (set before any span can close)
        for p, f in flags.items():
            if f == 1 and start is None:
                start = p
            if f != 1 and start is not None:
                out.append((str(start), str(prev), "recessions (dated)"))
                start = None
            prev = p
        if start is not None:
            out.append((str(start), str(prev), "recessions (dated)"))
        return tuple(out)

    # -- statistics
    def statistics(self) -> pd.DataFrame:
        """Harding and Pagan's averages over the complete phases: the number of phases, their mean duration, amplitude,
        cumulative movement, excess and steepness, for expansions and recessions."""
        cols = ["duration", "amplitude", "cumulative", "excess", "steepness"]
        out = {}
        for phase in ("expansion", "recession"):
            rows = self.phase_frame[self.phase_frame["phase"] == phase] if len(self.phase_frame) else pd.DataFrame(columns=cols)
            out[phase] = {"phases": len(rows), **{c: float(rows[c].mean()) if len(rows) else np.nan for c in cols}}
        return pd.DataFrame(out).T.rename_axis("phase")

    def table(self) -> Table:
        """The turning points, with the periods since the one before."""
        from .output import Table

        frame = self.turns.copy()
        frame["period"] = frame["period"].astype(str)
        ordinal = pd.Series([p.ordinal for p in self.turns["period"]], index=self.turns.index, dtype=float)
        since = ordinal.groupby(self.turns["entity"]).diff() if self.panel else ordinal.diff()
        frame["periods since the last"] = since.astype("Int64")
        title = "Turning points" + (f": {self.label}" if self.label else "")
        return Table.from_frame(frame.reset_index(drop=True), title=title, notes=(self._note(),))

    def phase_table(self) -> Table:
        from .output import Table

        frame = self.phase_frame.copy()
        for c in ("start", "end"):
            frame[c] = frame[c].astype(str)
        return Table.from_frame(frame.reset_index(drop=True), title="Phases",
                                notes=("Each complete phase, from one turning point to the next. Amplitude: the change over "
                                       "the phase; cumulative: the area between the path and the starting level (trapezoidal "
                                       "rule); triangle: amplitude x duration / 2; excess: (cumulative - triangle) / duration; "
                                       "steepness: amplitude / duration.",))

    def summary(self) -> Table:
        from .output import Table

        stats = self.statistics()
        rows = [[phase, int(r["phases"]), r["duration"], r["amplitude"], r["cumulative"], r["excess"], r["steepness"]]
                for phase, r in stats.iterrows()]
        flags = self.phases.dropna()
        notes = [self._note(), f"Peaks: {int((self.turns['type'] == 'peak').sum())}; troughs: {int((self.turns['type'] == 'trough').sum())}; "
                 f"share of periods in recession: {float(flags.mean()) if len(flags) else float('nan'):.3f}.",
                 "Averages over complete phases (Harding and Pagan 2002), in the units of the series dated."]
        return Table(["phase", "phases", "duration", "amplitude", "cumulative", "excess", "steepness"], rows,
                     title="Cycle statistics" + (f": {self.label}" if self.label else ""), notes=tuple(notes))

    def _note(self) -> str:
        how = {"bbq": "Harding and Pagan's BBQ", "bry_boschan": "Bry and Boschan's procedure"}[self.method]
        s = self.settings
        text = (f"{how}: k = {s['k']}, phases of at least {s['min_phase']} and cycles of at least {s['min_cycle']} periods, "
                f"none within {s['ends']} of the ends")
        if self.detrend:
            text += f"; dated on the deviation from trend ({self.detrend})"
        return text + "."

    def concordance(self, other: Any = None, lags: int | None = None) -> Any:
        """Harding and Pagan's concordance with another dating (or 0/1 phase series), with their test; in a panel without
        ``other``, the concordance index of each pair of entities."""
        if other is not None:
            return concordance(self, other, lags=lags)
        if not self.panel:
            raise SpecificationError("give the other dating (or 0/1 series) to compare with")
        names = self.entities
        wide = pd.DataFrame({e: self.phases.xs(e, level=0) for e in names})
        out = pd.DataFrame(np.nan, index=pd.Index(names, name="entity"), columns=names)
        for a in names:
            for b in names:
                both = wide[[a, b]].dropna()
                x, z = both[a].to_numpy(), both[b].to_numpy()
                out.loc[a, b] = float(np.mean(x * z + (1 - x) * (1 - z))) if len(both) else np.nan
        return out

    # -- output
    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        return self.turns.copy()

    def plot(self, entity: Any = None) -> Figure:
        """The series dated, its recessions shaded and its peaks and troughs marked (in a panel, one entity's: the first
        by default)."""
        from .figures import Figure, Line, Panel, Scatter

        values, turns, _ = self._entity(entity)
        layers: list[Any] = [Line(values, self.label or "series", "#333333")]
        for kind in ("peak", "trough"):
            rows = turns[turns["type"] == kind]
            if len(rows):
                periods = pd.Series(pd.PeriodIndex(rows["period"].tolist(), freq=values.index.freq))
                layers.append(Scatter(periods, pd.Series(rows["value"].to_numpy(float), name=self.label or "value"), f"{kind}s"))
        title = "Business-cycle turning points" + (f": {self.label}" if self.label else "") + (f" ({entity if entity is not None else self.entities[0]})" if self.panel else "")
        return Figure((Panel(tuple(layers), ylabel=self.label + (" (deviation from trend)" if self.detrend else "")),), title=title,
                      shade=self.spans(entity), footnote=self._note())

    def __repr__(self) -> str:
        n_p, n_t = int((self.turns["type"] == "peak").sum()), int((self.turns["type"] == "trough").sum())
        return f"<CycleDating{f' {self.label}' if self.label else ''} ({self.method}): {n_p} peaks, {n_t} troughs>"

    def _repr_html_(self) -> str:
        return self.table()._repr_html_()


# -- the calls ---------------------------------------------------------------------------------------------------------


def _settings(method: str, f: int, k: int | None, min_phase: int | None, min_cycle: int | None, ends: int | None) -> dict[str, int]:
    if method == "bry_boschan":
        if f != 12:
            raise SpecificationError("the Bry-Boschan procedure is for monthly data; use method='bbq' for other frequencies")
        base = _BB_DEFAULTS
    else:
        if f not in _BBQ_DEFAULTS and None in (k, min_phase, min_cycle, ends):
            raise SpecificationError("no default dating rules for this frequency: give k, min_phase, min_cycle and ends")
        base = _BBQ_DEFAULTS.get(f, (0, 0, 0, 0))
    chosen = dict(zip(("k", "min_phase", "min_cycle", "ends"), base))
    for name, value in (("k", k), ("min_phase", min_phase), ("min_cycle", min_cycle), ("ends", ends)):
        if value is not None:
            if int(value) < (1 if name in ("k", "min_phase") else 0) or int(value) != value:
                raise SpecificationError(f"{name} is a whole number of periods, {'1' if name in ('k', 'min_phase') else '0'} or more")
            chosen[name] = int(value)
    return chosen


@maturity("beta")
@positional(2)
@api("pymetrix:date_cycles")
def date_cycles(data: Any, series: str | None = None, method: Literal["auto", "bbq", "bry_boschan"] = "auto", detrend: Any = None,
                k: int | None = None, min_phase: int | None = None, min_cycle: int | None = None, ends: int | None = None,
                outliers: float | None = 3.5, short_window: int | None = None) -> CycleDating:
    """Date the business cycle of ``series``: its peaks and troughs, the phases between them and their statistics.

    ``method``: ``"bbq"``, Harding and Pagan's (2002) quarterly Bry-Boschan (local extremes of the series within ``k``
    periods, then censoring); ``"bry_boschan"``, Bry and Boschan's (1971) monthly procedure (extreme values replaced,
    turning points found in a 12-month moving average and traced back through a Spencer curve and a short moving
    average to the series); ``"auto"``, Bry-Boschan for monthly data and BBQ otherwise. The rules default to the
    published ones: quarterly BBQ k = 2, phases of at least 2 and cycles of at least 5 quarters, no turning point within
    2 quarters of the ends; monthly (either method) k = 5, phases of at least 5 and cycles of at least 15 months, none
    within 6 months of the ends; annual BBQ k = 1, phases of at least 1 and cycles of at least 2 years, none within a
    year of the ends. ``outliers``: Bry-Boschan's replacement of values more than this many standard deviations from the
    Spencer curve (None: none replaced); ``short_window``: the span of its short moving average (None: the months for
    cyclical dominance, 3 to 6).

    ``detrend``: date a growth cycle, the deviation from a trend, with a trend-cycle filter (``HP()``,
    ``Hamilton()``...; or ``"hp"``, ``"hamilton"``, ``"baxter_king"``, ``"christiano_fitzgerald"``); or give the
    filtered gap itself as ``series``. ``data`` is a dataset (a panel is dated entity by entity) or a dated Series."""
    if method not in METHODS:
        raise SpecificationError(f"method is one of {', '.join(METHODS)}")
    if outliers is not None and outliers <= 0:
        raise SpecificationError("outliers is a number of standard deviations above 0, or None for none")
    s, name = _series_of(data, series)
    times = s.index.get_level_values(-1) if isinstance(s.index, pd.MultiIndex) else s.index
    if not isinstance(times, pd.PeriodIndex):
        raise SpecificationError("business-cycle dating needs dated data: a PeriodIndex (or a panel with a period level)")
    f = _per_year(times)
    chosen = ("bry_boschan" if f == 12 else "bbq") if method == "auto" else method
    rules = _settings(chosen, f, k, min_phase, min_cycle, ends)
    flt = _filter(detrend)
    panel = isinstance(s.index, pd.MultiIndex)
    values, flags, turn_rows, phase_rows, info = [], [], [], [], {}
    for key, g in _groups(s):
        where = name if key is None else f"{name} ({key})"
        if not isinstance(g.index, pd.PeriodIndex) or (len(g) > 1 and not (g.index[1:] == g.index[:-1] + 1).all()):
            g = g.reindex(pd.period_range(g.index.min(), g.index.max(), freq=g.index.freq))
        v = g.to_numpy(float)
        first, last = _stretch(v, where)
        if flt is not None:
            from .filters import _trend_cycle, periods_per_year

            cyc = np.full(len(v), np.nan)
            cyc[first:last] = _trend_cycle(flt, v[first:last], periods_per_year(g.index.freqstr))[1]
            v = cyc
            first, last = _stretch(v, where)
        y = v[first:last]
        if len(y) < 2 * rules["k"] + 1:
            raise SpecificationError(f"{where} is too short to date: {len(y)} observations")
        if chosen == "bry_boschan":
            turns, extra = _bry_boschan(y, rules["k"], rules["min_phase"], rules["min_cycle"], rules["ends"], outliers, short_window)
        else:
            turns, extra = _bbq(y, rules["k"], rules["min_phase"], rules["min_cycle"], rules["ends"])
        if extra:
            info[str(key) if key is not None else name] = extra
        dated = pd.Series(v, index=g.index, name=name)
        sub = dated.iloc[first:last]
        flag = np.full(len(v), np.nan)
        flag[first:last] = _recession_flags(len(y), turns)
        flag_s = pd.Series(flag, index=g.index, name=f"{name}_recession")
        rows = [{"entity": key, "period": sub.index[t], "type": "peak" if sg == 1 else "trough", "value": float(y[t])}
                for t, sg in turns]
        phases = _phase_rows(sub, turns)
        if panel:
            for r in phases:
                r["entity"] = key
            dated.index = pd.MultiIndex.from_arrays([[key] * len(dated), dated.index], names=[s.index.names[0], s.index.names[-1]])
            flag_s.index = dated.index
        values.append(dated)
        flags.append(flag_s)
        turn_rows += rows
        phase_rows += phases
    turns_frame = pd.DataFrame(turn_rows, columns=["entity", "period", "type", "value"])
    if not panel:
        turns_frame = turns_frame.drop(columns="entity")
    phase_cols = (["entity"] if panel else []) + ["phase", "start", "end", "duration", "amplitude", "cumulative", "triangle", "excess", "steepness"]
    phase_frame = pd.DataFrame(phase_rows, columns=phase_cols)
    all_values = pd.concat(values) if panel else values[0]
    all_flags = pd.concat(flags) if panel else flags[0]
    resolved = {"method": chosen, **rules}
    if chosen == "bry_boschan":
        resolved.update(outliers=outliers, short_window=short_window, by_series=info)
    if flt is not None:
        resolved["detrend"] = flt.describe(_per_year(times) or 4)
    prov = _provenance(data, name, all_values.dropna(), {"method": method, "detrend": repr(flt) if flt is not None else None,
                                                        "k": k, "min_phase": min_phase, "min_cycle": min_cycle, "ends": ends,
                                                        "outliers": outliers, "short_window": short_window}, resolved)
    return CycleDating(all_values, turns_frame, all_flags, chosen, rules, label=name,
                       detrend=resolved.get("detrend", ""), panel=panel, phase_frame=phase_frame, provenance=prov)


def _provenance(data: Any, name: str, used: pd.Series, method: Mapping[str, Any], resolved: Mapping[str, Any]) -> Any:
    from ._capture import fingerprint
    from ._version import __version__
    from .metadata import Provenance

    variables = getattr(data, "variables", {}) if not isinstance(data, pd.Series) else {}
    times = used.index.get_level_values(-1) if isinstance(used.index, pd.MultiIndex) else used.index
    return Provenance(data_vintages={name: variables[name].vintage} if name in variables else {},
                      spec={"type": "business-cycle dating", "series": [name]}, method=dict(method),
                      sample=(str(times.min()), str(times.max())) if len(times) else None, nobs=len(used), dropped=0,
                      package_version=__version__, data_fingerprint=fingerprint(used.to_frame()), resolved=dict(resolved),
                      sample_source="active sample of the dataset" if hasattr(data, "in_sample") else "all observations")


def _phase_series(x: Any, what: str) -> pd.Series:
    if isinstance(x, CycleDating):
        if x.panel:
            raise SpecificationError(f"{what} is a panel's dating: pick one entity's phases (dating.phases.xs(entity, level=0))")
        return x.phases
    if isinstance(x, pd.Series):
        values = x.dropna()
        if not set(np.unique(values.to_numpy(float))) <= {0.0, 1.0}:
            raise SpecificationError(f"{what} must be a dating or a 0/1 series of phases")
        return x.astype(float)
    raise SpecificationError(f"{what} must be a business-cycle dating (date_cycles) or a 0/1 series of phases")


@maturity("beta")
@api("pymetrix:concordance")
def concordance(first: Any, second: Any, lags: int | None = None) -> TestResult:
    """Harding and Pagan's (2002) concordance index of two cycles, the share of periods both are in the same phase,
    with Harding and Pagan's (2006) test that they are unrelated.

    ``first`` and ``second`` are datings (``date_cycles``) or 0/1 phase series, compared on the periods both have. The
    index I = (1/T) sum [S1 S2 + (1 - S1)(1 - S2)] is 1 when the phases always coincide, and about 0.5 for unrelated
    cycles only if both spend half the time in each phase, so it is judged by the test: the t-statistic of the slope
    in the least-squares regression of S2 on a constant and S1 (equivalently of their correlation rho_S), with Newey-West
    (HAC) standard errors, since phases are persistent; ``lags`` for the HAC (None: floor(4 (T / 100)^(2/9))). The
    statistic is compared with the standard normal."""
    from pymetrix._lazy import stats as sps

    a, b = _phase_series(first, "first"), _phase_series(second, "second")
    both = pd.concat([a.rename("a"), b.rename("b")], axis=1, join="inner").dropna()
    n = len(both)
    if n < 3:
        raise SpecificationError("the two cycles share fewer than 3 periods")
    x, z = both["a"].to_numpy(float), both["b"].to_numpy(float)
    if x.std() == 0 or z.std() == 0:
        raise SpecificationError("a cycle stays in one phase throughout: its concordance with another cannot be tested")
    index = float(np.mean(x * z + (1 - x) * (1 - z)))
    rho = float(np.corrcoef(x, z)[0, 1])
    L = int(np.floor(4 * (n / 100) ** (2 / 9))) if lags is None else int(lags)
    if L < 0:
        raise SpecificationError("lags is 0 or more")
    import statsmodels.api as sm

    fit = sm.OLS(z, sm.add_constant(x)).fit(cov_type="HAC", cov_kwds={"maxlags": L})
    t = float(fit.tvalues[1])
    p = float(2 * sps.norm.sf(abs(t)))
    names = [str(getattr(v, "label", "") or getattr(getattr(v, "phases", None), "name", "") or getattr(v, "name", "") or w)
             for v, w in ((first, "first"), (second, "second"))]
    details = {"concordance index": index, "correlation of the phases (rho_S)": rho, "slope (S2 on S1)": float(fit.params[1]),
               "HAC standard error": float(fit.bse[1]), "HAC lags": L, "periods": n, "share in recession, first": float(x.mean()),
               "share in recession, second": float(z.mean())}
    from .metadata import Provenance
    from ._version import __version__

    prov = Provenance(data_vintages={}, spec={"type": "concordance", "series": names}, method={"lags": lags},
                      sample=(str(both.index.min()), str(both.index.max())) if not isinstance(both.index, pd.MultiIndex) else None,
                      nobs=n, dropped=0, package_version=__version__, resolved={"lags": L, "cov_type": "HAC (statsmodels OLS)"},
                      sample_source="the periods both cycles cover")
    from .stats.base import TestResult

    return TestResult(f"Concordance of {names[0]} and {names[1]} (Harding-Pagan)", "the two cycles are unrelated (rho_S = 0)",
                      t, None, p, "N(0, 1)", details=details, provenance=prov)
