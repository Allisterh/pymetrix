"""Surveillance heatmaps: indicators down the side, dates across, each cell coloured by how unusual the reading is.

    from pymetrix import Dataset, surveillance_heatmap
    from pymetrix.heatmap import normalise

    hm = surveillance_heatmap(data, ["gy", "infl", "unemp", "spread"], normalise="pctrank", window=40,
                              higher_is_worse={"gy": False}, groups={"activity": ["gy", "unemp"], "prices": ["infl"],
                                                                     "financial": ["spread"]}, last=24)
    hm.plot()                  # the heatmap: rows the indicators and group averages, columns the dates
    hm.latest_table()          # each indicator's latest reading, where it stands, and its change over 3, 6 and 12 periods
    hm.spec.draw(newer_data)   # the same heatmap on refreshed data: the settings are a frozen SurveillanceSpec
    normalise(data, ["gy"], "zscore", reference=("2010", "2019"))   # z-scores against a fixed reference span

How unusual a reading is (``normalise``):

- ``"zscore"``: (x - mean) / standard deviation (n - 1);
- ``"robust_zscore"``: (x - median) / (1.4826 x the median absolute deviation), which one outlier hardly moves;
- ``"pctrank"``: the percentile rank, 0 to 100. Over a window or an expanding one it is ``movpctrank``'s: the value
  itself counted, ties sharing their average rank, 100 (below + (equal + 1) / 2) / n. Against a ``reference`` span,
  which need not include the value, it is the mean of the strict and weak percentiles, 100 (below + equal / 2) / n
  (scipy's ``percentileofscore(kind="mean")``);
- ``"level"``: the values themselves;
- ``"gap"``: the deviation from a trend: the HP filter's (two-sided, lambda by frequency), Hamilton's regression
  filter's, or a trailing mean over ``window`` periods (``gap_filter``).

The statistics are over a trailing ``window`` of periods (missing until the window is full, or when a value in it is
missing, as ``movzscore``, ``movrzscore`` and ``movpctrank`` in formulas, which give the same numbers), over every
period up to t (``window=None``: ``expzscore``, ``exprzscore``, ``exppctrank``), or over a fixed ``reference`` span
(first, last), which then applies to every date. Each series is normalised at its own frequency, over its whole
history, before the dates shown are cut (``span``, ``last``).

``higher_is_worse`` makes colour mean the same thing on every row: ``True`` (the default) takes every series as it
is; a mapping (``{"gy": False}``) or a list of the series for which higher is worse flips the others, so a z-score or
a gap changes sign and a percentile rank p becomes 100 - p. ``groups`` (an ordered mapping, group to series) adds a
row for each group's average and a composite row: the average of the groups (``composite="equal"``, the default with
groups) or of the series weighted by their loadings on the first principal component of the normalised values
(``"pca"``: ``PCA(...).fit(...)``'s pc1 loadings, scaled to add up to one; a period's composite uses the weights of
the series observed then, scaled again to add up to one). ``order`` puts the rows as given, by group, or by
hierarchical clustering of their correlations (average linkage on 1 - correlation, scipy's leaves order; within each
group when there are groups).

Mixed frequencies: give several datasets (``[monthly, quarterly]``) and the ``frequency`` of the calendar (default the
highest). A series of a lower frequency is shown in each period of its own (``fill="repeat"``), only in its last
(``"once"``), or from the day it is published, by its ``release_lag``, until the next (``"latest"``: the latest value
known at each date, as ``as_of`` would cut it; with ``calendar=``, a ``ReleaseCalendar``, from the day the calendar
says it was published, the lag still dating the periods it does not list, as ``as_of(..., calendar=)`` does);
``window`` then counts periods of the calendar, converted to each series' own frequency. A series of a higher frequency is converted down by ``Dataset.to_freq`` (its measure says how).
With ``max_age``, a reading carried forward more than that many periods (or a series that has stopped) is left out
of the group averages and the composite, though still coloured in its own row.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np
import pandas as pd

from ._api import api
from ._calendar import calendar_in
from .errors import NotFoundError, SpecificationError
from .output import Table
from ._maturity import maturity
from ._positional import positional

if TYPE_CHECKING:
    from .figures import Figure

__all__ = ["NORMALISATIONS", "SurveillanceHeatmap", "SurveillanceSpec", "normalise", "surveillance_heatmap"]

NORMALISATIONS = ("zscore", "robust_zscore", "pctrank", "level", "gap")
_LABELS = {"zscore": "z-score", "robust_zscore": "robust z-score", "pctrank": "percentile rank", "level": "level", "gap": "gap from trend"}
_FILLS = ("repeat", "once", "latest")


# -- normalising one series --------------------------------------------------------------------------------------------


def _lags(values: np.ndarray, n: int) -> np.ndarray:
    """An (n, T) matrix: row j is the series lagged j periods (missing before the start)."""
    out = np.full((n, len(values)), np.nan)
    for j in range(n):
        out[j, j:] = values[: len(values) - j]
    return out


def _period(text: Any, freq: Any, how: str) -> pd.Period:
    """A date as written ("2014", "2014Q3", "2014-12") as a period of ``freq``: its first (how="start") or last."""
    if isinstance(text, pd.Period):
        return text.asfreq(freq, how=how)
    try:
        own = pd.Period(str(text))
    except ValueError:
        own = pd.Period(str(text), freq=freq)
    return own.asfreq(freq, how=how)


def _reference_mask(index: pd.PeriodIndex, reference: tuple[Any, Any]) -> np.ndarray:
    """The periods of ``index`` within (first, last), either end open when None."""
    lo, hi = reference
    keep = np.ones(len(index), bool)
    if lo is not None:
        keep &= index >= _period(lo, index.freq, "start")
    if hi is not None:
        keep &= index <= _period(hi, index.freq, "end")
    return keep


def _gap(s: pd.Series, gap_filter: str, window: int | None) -> np.ndarray:
    from .filters import HP, Hamilton, _one_series, periods_per_year

    values = s.to_numpy(float)
    if gap_filter == "mean":
        if window is None:
            raise SpecificationError("a gap from a trailing mean needs the window: the periods it averages")
        trend = np.nanmean(_lags(values, window), axis=0)
        trend[np.isnan(_lags(values, window)).any(axis=0)] = np.nan
        return values - trend
    if gap_filter not in ("hp", "hamilton"):
        raise SpecificationError(f"gap_filter is 'hp', 'hamilton' or 'mean', not {gap_filter!r}")
    f = periods_per_year(s.index.freqstr)
    trend, _ = _one_series(HP() if gap_filter == "hp" else Hamilton(), s, f, str(s.name))
    return values - trend


def normalise_series(s: pd.Series, method: str = "zscore", window: int | None = None, reference: tuple[Any, Any] | None = None,
                     gap_filter: str = "hp") -> pd.Series:
    """One series (a period index) normalised: see the module's description."""
    from .expr.functions import _expanding_standing, _standing, robust_scale

    if method not in NORMALISATIONS:
        raise SpecificationError(f"normalise is one of {', '.join(NORMALISATIONS)}, not {method!r}")
    s = s.astype(float)
    values = s.to_numpy(float)
    if method == "level":
        return s.copy()
    if method == "gap":
        return pd.Series(_gap(s, gap_filter, window), index=s.index, name=s.name)
    fn = {"zscore": "movzscore", "robust_zscore": "movrzscore", "pctrank": "movpctrank"}[method]
    with np.errstate(all="ignore"):
        if reference is not None:
            ref = values[_reference_mask(pd.PeriodIndex(s.index), reference)]
            ref = ref[np.isfinite(ref)]
            if len(ref) < 2:
                raise SpecificationError(f"{s.name}: {len(ref)} observation{'s' * (len(ref) != 1)} in the reference span "
                                         f"{reference[0]} to {reference[1]}: too few to normalise against")
            if method == "pctrank":
                below = (ref[:, None] < values[None, :]).sum(axis=0)
                equal = (ref[:, None] == values[None, :]).sum(axis=0)
                out = np.where(np.isnan(values), np.nan, 100.0 * (below + 0.5 * equal) / len(ref))
            else:
                centre, scale = (ref.mean(), ref.std(ddof=1)) if method == "zscore" else robust_scale(ref)
                out = (values - centre) / scale if scale > 0 else np.full(len(values), np.nan)
        elif window is None:
            out = _expanding_standing(fn, pd.Series(values)).to_numpy(float)
        else:
            if window < 2:
                raise SpecificationError("the window is at least 2 periods")
            out = np.asarray(_standing(fn, _lags(values, int(window)), np.empty((0, len(values)))), float)
    return pd.Series(out, index=s.index, name=s.name)


def _frame_of(data: Any, series: Sequence[str] | None) -> pd.DataFrame:
    from .data import Dataset

    if isinstance(data, Dataset):
        if data.entity_axes:
            raise SpecificationError("a surveillance heatmap takes time series, not a panel: take one entity first (data.entity(...))")
        frame = data.frame
    elif isinstance(data, pd.DataFrame):
        frame = data
    else:
        raise SpecificationError(f"give a Dataset or a DataFrame, not {type(data).__name__}")
    if not isinstance(frame.index, pd.PeriodIndex):
        raise SpecificationError("normalising needs dates: a dataset with a period index")
    names = list(series) if series is not None else [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])]
    missing = [n for n in names if n not in frame.columns]
    if missing:
        raise NotFoundError(f"no series {', '.join(missing)} in the data")
    return frame[names].astype(float)


@api("pymetrix:normalise")
def normalise(data: Any, series: Sequence[str] | None = None, method: Literal["zscore", "robust_zscore", "pctrank", "level", "gap"] = "zscore",
              window: int | None = None, reference: tuple[Any, Any] | None = None,
              gap_filter: Literal["hp", "hamilton", "mean"] = "hp") -> pd.DataFrame:
    """Each series of ``data`` (a Dataset or a DataFrame with a period index; ``series``: all by default) normalised by
    ``method`` over a trailing ``window``, every period up to t (``window=None``) or a fixed ``reference`` span
    (first, last), as the module's description says. A DataFrame, dates down the side, one column per series."""
    frame = _frame_of(data, series)
    return pd.DataFrame({c: normalise_series(frame[c], method, window, reference, gap_filter) for c in frame.columns}, index=frame.index)


# -- the calendar of several datasets ----------------------------------------------------------------------------------


def _per_year(freq: Any) -> int:
    from .filters import periods_per_year

    return periods_per_year(pd.PeriodIndex([], freq=freq).freqstr)


def _sources(data: Any, series: Sequence[str]) -> dict[str, Any]:
    """Each series' dataset: ``data`` is one Dataset or several (mixed frequencies)."""
    from .data import Dataset

    sets = [data] if isinstance(data, Dataset) else list(data) if isinstance(data, (list, tuple)) else None
    if not sets or not all(isinstance(d, Dataset) for d in sets):
        raise SpecificationError("give a Dataset, or a list of datasets of different frequencies")
    for d in sets:
        if d.entity_axes or not isinstance(d.frame.index, pd.PeriodIndex):
            raise SpecificationError("a surveillance heatmap takes time series with dates, not a panel or a cross-section")
    out = {}
    for name in series:
        found = [d for d in sets if name in d.names]
        if not found:
            raise NotFoundError(f"no series {name!r} in the data")
        out[name] = found[0]
    return out


def _onto(s: pd.Series, calendar: pd.PeriodIndex, fill: str, lag: int, published: pd.DatetimeIndex | None = None) -> pd.Series:
    """A lower-frequency series on the calendar: repeated through its period, once in its last, or from the day it
    is published until the next value (``published``: each period's release day, from a release calendar; else the
    period's end plus ``lag`` days)."""
    own = pd.PeriodIndex(s.index)
    if fill == "repeat":
        keys = calendar.asfreq(own.freq)
        return pd.Series(s.reindex(keys).to_numpy(float), index=calendar, name=s.name)
    out = pd.Series(np.nan, index=calendar, name=s.name)
    if fill == "once":
        at = own.asfreq(calendar.freq, how="end")
    elif published is not None:
        at = pd.PeriodIndex(published, freq=calendar.freq)
    else:
        from .nowcast import _published

        at = pd.PeriodIndex(_published(own, lag), freq=calendar.freq)
    for p, v in zip(at, s.to_numpy(float)):
        if p in out.index and np.isfinite(v):
            out.loc[p] = v
    return out.ffill() if fill == "latest" else out


def _evidence(s: pd.Series, method: str, width: int | None, reference: tuple[Any, Any] | None,
              gap_filter: str) -> tuple[np.ndarray, np.ndarray, str]:
    """For each reading of ``s`` (its own frequency): how many readings its normalised value rests on (the effective
    sample; NaN where it has no value or none is needed), whether that value uses only readings up to its own period
    (one-sided), and the reference window in words."""
    values = s.to_numpy(float)
    finite = np.isfinite(values).astype(float)
    index = pd.PeriodIndex(s.index)
    n = len(values)
    one_sided = np.ones(n, bool)
    if method == "level":
        counts, text = np.full(n, np.nan), "none: the reading itself"
    elif method == "gap" and gap_filter != "mean":
        counts = np.full(n, finite.sum())
        one_sided[:] = False
        text = f"the whole sample ({'HP filter' if gap_filter == 'hp' else 'Hamilton regression'}, two-sided)"
    elif reference is not None:
        keep = _reference_mask(index, reference)
        counts = np.full(n, finite[keep].sum())
        hi = reference[1]
        one_sided = index >= _period(hi, index.freq, "end") if hi is not None else np.zeros(n, bool)
        text = f"{reference[0] if reference[0] is not None else 'the start'} to {hi if hi is not None else 'the end'} (fixed)"
    elif width is None:
        counts, text = np.cumsum(finite), "every period up to the date"
    else:
        counts = pd.Series(finite).rolling(int(width), min_periods=1).sum().to_numpy(float)
        text = f"the trailing {int(width)} periods"
    counts = np.where(finite > 0, counts, np.nan)
    return counts, np.asarray(one_sided, bool), text


def _aligned(data: Any, series: Sequence[str], frequency: str | None, fill: str, window: int | None, method: str,
             reference: tuple[Any, Any] | None, gap_filter: str, releases: Any = None,
             evidence: dict[str, Any] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The raw values and their normalised values, every series on one calendar (``releases``: a ReleaseCalendar
    dating the lower-frequency readings under ``fill="latest"``). ``evidence``, a dict, is given each cell's
    observation period, effective sample, whether it is one-sided and how it was filled (``SurveillanceHeatmap.diagnostics``)."""
    if fill not in _FILLS:
        raise SpecificationError(f"fill is one of {', '.join(_FILLS)}, not {fill!r}")
    sources = _sources(data, series)
    by_data: dict[int, Any] = {}  # each dataset's calendar, with rows for its series made from others
    freqs = {name: d.frame.index.freq for name, d in sources.items()}
    target = pd.PeriodIndex([], freq=frequency).freq if frequency else max(freqs.values(), key=_per_year)
    raw, normalised = {}, {}
    cells: dict[str, dict[str, pd.Series]] = {"observed": {}, "sample": {}, "one-sided": {}, "fill": {}}
    windows: dict[str, str] = {}
    for name, d in sources.items():
        own = freqs[name]
        s = d.frame[name].astype(float)
        converted = False
        if _per_year(own) > _per_year(target):  # higher than the calendar: converted down
            measured = name in d.variables and getattr(d.variables[name], "measure", None)
            s = d.keep(name).to_freq(pd.PeriodIndex([], freq=target).freqstr, how=None if measured else "mean").frame[name].astype(float)
            own, converted = target, True
        ratio = _per_year(target) / _per_year(own)
        width = None if window is None else max(2, int(round(window / ratio)))
        z = normalise_series(s.rename(name), method, width, reference, gap_filter)
        counts, sided, windows[name] = _evidence(s, method, width, reference, gap_filter)
        ordinals = pd.Series(np.where(np.isfinite(s.to_numpy(float)), pd.PeriodIndex(s.index).asi8, np.nan), index=s.index, name=name)
        extra = {"sample": pd.Series(counts, index=s.index, name=name), "one-sided": pd.Series(sided.astype(float), index=s.index, name=name)}
        if own == target:
            raw[name], normalised[name] = s, z
            cells["observed"][name] = pd.Series([pd.Period(ordinal=int(o), freq=own) if np.isfinite(o) else None for o in ordinals],
                                                index=s.index, dtype=object)
            cells["fill"][name] = pd.Series(np.where(np.isfinite(s.to_numpy(float)), "aggregated" if converted else "observed", ""), index=s.index)
            for key, v in extra.items():
                cells[key][name] = v
        else:
            lag = d.variables[name].release_lag if name in d.variables and d.variables[name].release_lag is not None else 0
            published = None
            if releases is not None and fill == "latest":
                cal = by_data.setdefault(id(d), releases.for_data(d))
                if name in set(cal.series):
                    published = cal.published(name, pd.PeriodIndex(s.index), fallback=int(lag))
            grid = calendar_in(s.index, target)
            raw[name], normalised[name] = (_onto(x.rename(name), grid, fill, int(lag), published) for x in (s, z))
            carried = _onto(ordinals, grid, fill, int(lag), published).to_numpy(float)
            obs = [pd.Period(ordinal=int(o), freq=own) if np.isfinite(o) else None for o in carried]
            cells["observed"][name] = pd.Series(obs, index=grid, dtype=object)
            if fill == "repeat":
                how = ["repeated" if p is not None else "" for p in obs]
                before_end = np.array([p is not None and g < p.asfreq(grid.freq, "end") for g, p in zip(grid, obs)])
            else:
                how = [("" if p is None else "published" if k == 0 or obs[k - 1] != p else "carried forward") for k, p in enumerate(obs)]
                before_end = np.zeros(len(grid), bool)
            cells["fill"][name] = pd.Series(how, index=grid)
            for key, v in extra.items():
                cells[key][name] = _onto(v, grid, fill, int(lag), published)
            cells["one-sided"][name] = cells["one-sided"][name].where(~before_end, 0.0)  # a reading shown before its period ends
    start = min(v.index[0] for v in raw.values() if len(v))
    end = max(v.index[-1] for v in raw.values() if len(v))
    index = pd.period_range(start, end, freq=target)
    if evidence is not None:
        for key, by_name in cells.items():
            evidence[key] = pd.DataFrame({k: v.reindex(index) for k, v in by_name.items()}, index=index)
        evidence["window"], evidence["frequency"] = windows, {k: str(pd.PeriodIndex([], freq=v).freqstr) for k, v in freqs.items()}
    return (pd.DataFrame({k: v.reindex(index) for k, v in raw.items()}, index=index),
            pd.DataFrame({k: v.reindex(index) for k, v in normalised.items()}, index=index))


# -- the settings and the result ---------------------------------------------------------------------------------------


def _worse(higher_is_worse: Any, names: Sequence[str]) -> dict[str, bool]:
    """For each series, whether higher is worse (False: flipped)."""
    if isinstance(higher_is_worse, bool):
        return dict.fromkeys(names, higher_is_worse)
    if isinstance(higher_is_worse, Mapping):
        unknown = [k for k in higher_is_worse if k not in names]
        if unknown:
            raise NotFoundError(f"higher_is_worse names {', '.join(map(str, unknown))}, not among the series")
        return {n: bool(higher_is_worse.get(n, True)) for n in names}
    listed = [str(x) for x in higher_is_worse]
    unknown = [k for k in listed if k not in names]
    if unknown:
        raise NotFoundError(f"higher_is_worse names {', '.join(unknown)}, not among the series")
    return {n: n in listed for n in names}


def _flip(z: pd.Series, method: str) -> pd.Series:
    return 100.0 - z if method == "pctrank" else -z


@positional()
@dataclass(frozen=True)
class SurveillanceSpec:
    """The settings of a surveillance heatmap, kept so the same heatmap is drawn again on newer data
    (``spec.draw(data)``; a recorded step does so when its data are refreshed). The fields are
    ``surveillance_heatmap``'s arguments; see ``pymetrix.heatmap``."""
    maturity: ClassVar[str] = "beta"

    series: Sequence[str]
    normalise: Literal["zscore", "robust_zscore", "pctrank", "level", "gap"] = "zscore"
    window: int | None = None  # periods; None: every period up to t
    reference: tuple[Any, Any] | None = None  # (first, last): normalise against this span instead
    gap_filter: Literal["hp", "hamilton", "mean"] = "hp"
    higher_is_worse: bool | Sequence[str] | Mapping[str, bool] = True
    thresholds: Sequence[float] = ()
    groups: Mapping[str, Sequence[str]] | None = None
    composite: Literal["equal", "pca", "none"] | None = None  # None: "equal" with groups, else none
    order: Literal["given", "group", "cluster"] = "given"
    frequency: str | None = None
    fill: Literal["repeat", "once", "latest"] = "repeat"
    last: int | None = None  # the last n periods shown
    changes: Sequence[int] = (3, 6, 12)
    dendrogram: bool = False
    cmap: str = ""
    annotate: bool = False
    hatch: str = "///"
    date_format: str = ""
    title: str = ""
    labels: Mapping[str, str] | None = None  # the series' names as the heatmap shows them (its rows), e.g. {"gip": "Industry"}
    legend: str = ""  # what the colours show, in words ("rules that flag a surge (0 to 4)"); empty: the normalisation's name
    note: str = ""  # a note shown with the heatmap: under its graph and its tables (how to read it, where to go next)
    about: str = ""  # how the heatmap is made, for its About view: paragraphs separated by blank lines
    max_age: int | None = None  # readings older than this many periods are left out of the group averages and the composite

    def __post_init__(self) -> None:
        object.__setattr__(self, "series", tuple(self.series))
        if self.labels is not None:
            object.__setattr__(self, "labels", {str(k): str(v) for k, v in self.labels.items()})
            unknown = [k for k in self.labels if k not in self.series]
            if unknown:
                raise NotFoundError(f"the labels name {', '.join(unknown)}, not among the series")
        object.__setattr__(self, "thresholds", tuple(float(t) for t in self.thresholds))
        object.__setattr__(self, "changes", tuple(int(c) for c in self.changes))
        if isinstance(self.higher_is_worse, (list, tuple)):
            object.__setattr__(self, "higher_is_worse", tuple(self.higher_is_worse))
        elif isinstance(self.higher_is_worse, Mapping):
            object.__setattr__(self, "higher_is_worse", dict(self.higher_is_worse))
        if self.groups is not None:
            object.__setattr__(self, "groups", {str(g): tuple(v) for g, v in self.groups.items()})
        if self.reference is not None:
            object.__setattr__(self, "reference", tuple(self.reference))
        if not self.series:
            raise SpecificationError("name the series to show")
        if len(set(self.series)) != len(self.series):
            raise SpecificationError("each series once")
        if self.normalise not in NORMALISATIONS:
            raise SpecificationError(f"normalise is one of {', '.join(NORMALISATIONS)}, not {self.normalise!r}")
        if self.order not in ("given", "group", "cluster"):
            raise SpecificationError(f"order is 'given', 'group' or 'cluster', not {self.order!r}")
        if self.composite not in (None, "equal", "pca", "none"):
            raise SpecificationError(f"composite is 'equal', 'pca' or 'none', not {self.composite!r}")
        if self.fill not in _FILLS:
            raise SpecificationError(f"fill is one of {', '.join(_FILLS)}, not {self.fill!r}")
        if self.window is not None and int(self.window) < 2:
            raise SpecificationError("the window is at least 2 periods (None: every period up to each date)")
        if self.max_age is not None:
            if isinstance(self.max_age, bool) or int(self.max_age) != self.max_age or int(self.max_age) < 0:
                raise SpecificationError(f"max_age is a number of periods, 0 or more (None: no limit), not {self.max_age!r}")
            object.__setattr__(self, "max_age", int(self.max_age))
        if self.last is not None and int(self.last) < 1:
            raise SpecificationError("last is a number of periods, at least 1")
        if list(self.thresholds) != sorted(self.thresholds):
            raise SpecificationError("the thresholds go from the lowest to the highest")
        if any(c < 1 for c in self.changes):
            raise SpecificationError("changes are numbers of periods, at least 1")
        if self.groups is not None:
            grouped = [s for v in self.groups.values() for s in v]
            unknown = [s for s in grouped if s not in self.series]
            if unknown:
                raise NotFoundError(f"the groups name {', '.join(unknown)}, not among the series")
            if len(set(grouped)) != len(grouped):
                raise SpecificationError("a series belongs to one group")
        if self.order == "group" and not self.groups:
            raise SpecificationError("order='group' needs the groups")

    @property
    def composite_rule(self) -> str:
        """The composite row's weights: "equal", "pca", or "none" (no composite row)."""
        if self.composite is None:
            return "equal" if self.groups else "none"
        return self.composite

    @api("pymetrix:surveillance_spec.draw")
    def draw(self, data: Any, span: tuple[Any, Any] | None = None, regimes: Any = None, calendar: Any = None) -> SurveillanceHeatmap:
        """The heatmap of ``data`` (a Dataset, or several of different frequencies), showing the periods of ``span``
        (first, last) and then the ``last`` of them; ``regimes`` are drawn as bands of colour above the dates: a
        k-means result (``kmeans(...)``, its clusters by date), a series (a recession dummy, an MS-VAR's most likely
        regime), the name of a series in the data, or a mapping of band names to any of those (or a list of them).
        ``calendar``, a ``ReleaseCalendar``, dates the lower-frequency readings by their actual release days under
        ``fill="latest"`` (instead of each series' fixed publication lag)."""
        return _draw(self, data, span, regimes, calendar)


@dataclass(frozen=True, eq=False)
class SurveillanceHeatmap:
    """A surveillance heatmap: ``values`` (rows: the indicators, their groups' averages and the composite; columns:
    the dates shown), ``raw`` (the readings themselves, on the same calendar), ``latest`` (each row's latest reading,
    its normalised value and its changes), ``history`` (every date's normalised values, dates down the side),
    ``weights`` (the composite's), ``groups`` (each row's group), ``linkage`` (the clustering, when ordered by it) and
    ``bands`` (the regimes drawn above the dates). ``spec`` holds the settings: ``redraw(newer)`` draws it again."""

    spec: SurveillanceSpec
    values: pd.DataFrame
    raw: pd.DataFrame
    latest: pd.DataFrame
    history: pd.DataFrame
    weights: pd.Series
    groups: dict[str, str] = field(default_factory=dict)
    kinds: dict[str, str] = field(default_factory=dict)  # each row: "series", "group" or "composite"
    linkage: np.ndarray | None = None
    leaves: tuple[str, ...] = ()
    bands: pd.DataFrame | None = None
    provenance: Any = None
    evidence: dict[str, Any] | None = field(default=None, repr=False)  # each cell's observation, sample and fill (diagnostics)

    # the charts plot_data gives the numbers of: kind -> method
    plot_kinds: ClassVar[Mapping[str, str]] = {"heatmap": "plot", "latest": "latest_plot", "dendrogram": "dendrogram"}

    # tables

    @property
    def label(self) -> str:
        """What the colours show: "percentile rank (40-period window)", "z-score (against 2010Q1 to 2019Q4)"."""
        s = self.spec
        if s.legend:
            return s.legend
        what = _LABELS[s.normalise]
        if s.normalise == "gap":
            return f"gap from trend ({ {'hp': 'HP filter', 'hamilton': 'Hamilton filter', 'mean': f'{s.window}-period mean'}[s.gap_filter]})"
        if s.normalise == "level":
            return what
        if s.reference is not None:
            return f"{what} (against {s.reference[0]} to {s.reference[1]})"
        return f"{what} ({f'{s.window}-period window' if s.window else 'all periods up to each date'})"

    def _colours(self) -> str:
        """The colour map the heatmap is drawn with: the one given, else blue to red for a scale that runs either side
        of a centre and white to blue for one that does not (as ``figures.Heatmap`` chooses)."""
        if self.spec.cmap:
            return self.spec.cmap
        centre, _, _ = self._scale()
        v = self.values.to_numpy(float)
        finite = v[np.isfinite(v)]
        return "RdBu_r" if centre is not None or (finite.size and finite.min() < 0 < finite.max()) else "Blues"

    def _notes(self) -> list[str]:
        s = self.spec
        diverging = self._colours() in ("RdBu_r", "coolwarm", "bwr", "seismic")
        notes = [f"Colours: {self.label}; " + ("red is worse, blue is better." if diverging else "the darker, the higher.")]
        if s.hatch and self.values.isna().to_numpy().any() and "hatched" not in s.note.lower():  # unless the note says why
            notes.append("Hatched: no value in that period.")
        group_rows = [n for n, k in self.kinds.items() if k == "group"]
        if group_rows:
            notes.append("Group rows (average): the mean over the group's rows with a value in each period.")
        flipped = [n for n, k in self.kinds.items() if k == "series" and n in self._flipped]
        if flipped:
            notes.append(f"Flipped (higher is better): {', '.join(flipped)}.")
        if s.max_age is not None and (group_rows or s.composite_rule != "none"):
            notes.append(f"Averages leave out readings older than {s.max_age} period{'s' * (s.max_age != 1)} (stale).")
        if s.composite_rule != "none":
            notes.append("Composite: " + ("the average of the groups" if s.composite_rule == "equal" and s.groups else
                                          "the average of the series" if s.composite_rule == "equal" else
                                          "weighted by the first principal component's loadings ("
                                          + ", ".join(f"{k} {v:.3f}" for k, v in self.weights.items()) + ")") + ".")
        if s.note:
            notes.append(s.note)
        return notes

    def _late(self) -> str | None:
        """How many rows' latest readings are from before the latest date of any, in words; None when all are as late."""
        rows = [n for n, k in self.kinds.items() if k == "series" and n in self.latest.index]
        dates = self.latest.loc[rows, "date"].dropna()
        if dates.empty:
            return None
        position = {str(d): k for k, d in enumerate(self.history.index)}
        last = max(dates, key=lambda d: position.get(str(d), -1))
        late = sum(1 for d in dates if d != last)
        if not late:
            return None
        return f"{late} of {len(rows)} rows' latest readings are from before {last}" + (
            f"; {len(rows) - len(dates)} have none." if len(dates) < len(rows) else ".")

    @property
    def _flipped(self) -> list[str]:
        worse = _worse(self.spec.higher_is_worse, self.spec.series)
        return [n for n, w in worse.items() if not w]

    def _shown(self, rows: Any) -> list[str]:
        """The rows' names as shown: each series' label where the spec gives one."""
        labels = self.spec.labels or {}
        return [labels.get(str(r), str(r)) for r in rows]

    def _fills(self, frame: pd.DataFrame) -> list[list[str | None]]:
        """Each cell's colour, as the heatmap draws it (hex), for reports."""
        return cell_colours(frame, self._layer(frame))

    def table(self) -> Table:
        """The normalised values: rows the indicators (and groups and composite), columns the dates shown."""
        frame = self.values.copy()
        frame.columns = [str(c) for c in frame.columns]
        frame.index = self._shown(frame.index)
        t = Table.from_frame(frame, title=f"{self.spec.title or 'Surveillance heatmap'}: {self.label}", notes=self._notes())
        return Table(t.columns, t.rows, t.index, t.title, t.notes, "indicator", fills=self._fills(self.values),
                     separators=tuple(self._separators()))

    def raw_table(self) -> Table:
        """The readings themselves on the heatmap's calendar (before normalising or flipping)."""
        frame = self.raw.copy()
        frame.columns = [str(c) for c in frame.columns]
        frame.index = self._shown(frame.index)
        t = Table.from_frame(frame, title="Readings")
        return Table(t.columns, t.rows, t.index, t.title, (), "indicator")

    def latest_table(self) -> Table:
        """Each row's latest reading: its date, value, normalised value, and the change in the normalised value over
        each of ``changes`` periods."""
        frame = self.latest.copy()
        fills = [[None] * frame.shape[1] for _ in range(len(frame))]
        col = list(frame.columns).index("normalised")
        shades = self._fills(frame[["normalised"]])
        for i in range(len(frame)):
            fills[i][col] = shades[i][0]
        late = self._late()
        notes = [*self._notes()[:1], *([late] if late else []), *self._notes()[1:]]
        return Table([str(c) for c in frame.columns], frame.to_numpy(object).tolist(), self._shown(frame.index),
                     title=f"Latest readings: {self.label}", notes=notes, index_name="indicator", fills=fills,
                     separators=tuple(self._separators()) if list(frame.index) == list(self.values.index) else ())

    def about_table(self) -> Table | None:
        """How the heatmap is made (the spec's ``about``), a paragraph a row; None without one."""
        paragraphs = [" ".join(p.split()) for p in self.spec.about.split("\n\n") if p.strip()]
        if not paragraphs:
            return None
        return Table(["text"], [[p] for p in paragraphs], [str(k + 1) for k in range(len(paragraphs))],
                     title=f"About: {self.spec.title or 'Surveillance heatmap'}", index_name="")

    def summary(self) -> Table:
        return self.latest_table()

    def weights_table(self) -> Table:
        return Table(["weight"], [[float(v)] for v in self.weights.to_numpy()], [str(i) for i in self.weights.index],
                     title="Composite weights", index_name="series",
                     notes=["equal weights" if self.spec.composite_rule != "pca" else
                            "the first principal component's loadings on the normalised values, scaled to add up to one"])

    def diagnostics(self, max_age: int | None = None) -> pd.DataFrame:
        """The evidence behind each cell of the indicators' rows, one row per date shown and series: the ``value``
        and its ``normalised`` value (as coloured, flipped where higher is better), the period of the reading shown
        (``observed``) and its ``age`` in the heatmap's periods (0 while the cell is within that period), how the cell
        was filled (``fill``: "observed"; "aggregated" from a higher frequency; for a lower frequency "repeated" through
        its period, "published" where it first appears or "carried forward" after it; "none"), the ``effective sample``
        (how many readings its normalised value rests on), the ``reference window`` in words, whether it is
        ``one-sided`` (uses no reading after its own period; a two-sided filter, a reference span ending later, PCA
        weights or a reading repeated before its period ends are not), and its ``status``: "unavailable" (no value),
        "stale" (older than ``max_age`` periods) or "available". Telling insufficient evidence from a low reading is the
        point: a low colour with a small effective sample or a stale reading is not a low-risk reading. ``max_age``
        defaults to the spec's, whose stale cells the group averages and the composite leave out."""
        ev = self._need_evidence()
        max_age = self.spec.max_age if max_age is None else max_age
        if max_age is not None and int(max_age) < 0:
            raise SpecificationError("max_age is a number of periods, 0 or more")
        shown = list(self.values.columns)
        out = []
        for name in [n for n, k in self.kinds.items() if k == "series"]:
            for p in shown:
                obs = ev["observed"].at[p, name]
                value = float(self.raw.at[name, p]) if name in self.raw.index else np.nan
                age = max(0, (p - obs.asfreq(p.freq, "end")).n) if obs is not None else np.nan
                status = ("unavailable" if obs is None or not np.isfinite(value) else
                          "stale" if max_age is not None and age > int(max_age) else "available")
                sided = ev["one-sided"].at[p, name]
                out.append({"period": str(p), "series": name, "value": value, "normalised": float(self.values.at[name, p]),
                            "observed": str(obs) if obs is not None else None, "age": age, "fill": ev["fill"].at[p, name] or "none",
                            "effective sample": float(ev["sample"].at[p, name]), "reference window": ev["window"][name],
                            "one-sided": bool(sided == 1.0) if np.isfinite(sided) else None, "status": status})
        return pd.DataFrame(out)

    def coverage(self, max_age: int | None = None) -> pd.DataFrame:
        """For each date shown, how much of the heatmap stands on evidence: the ``series``, how many have a value
        (``with a value``) and how many are available (a value no older than ``max_age`` periods), that share
        (``share available``), the share of the composite's weight they carry (``weight available``; NaN without a
        composite), and the ``composite`` as drawn (over the rows with a value, less the stale ones when the spec has a
        ``max_age``; ``max_age`` here defaults to the spec's)."""
        cells = self.diagnostics(max_age)
        total = float(self.weights.sum()) if len(self.weights) else np.nan
        out = []
        for p, g in cells.groupby("period", sort=False):
            ok = g["status"] == "available"
            weight = (float(self.weights.reindex(g.loc[ok, "series"]).fillna(0.0).sum()) / total) if len(self.weights) else np.nan
            out.append({"period": p, "series": len(g), "with a value": int((g["status"] != "unavailable").sum()), "available": int(ok.sum()),
                        "share available": float(ok.mean()), "weight available": weight,
                        "composite": float(self.values.loc["Composite"].iloc[len(out)]) if "Composite" in self.values.index else np.nan})
        return pd.DataFrame(out).set_index("period")

    def _need_evidence(self) -> dict[str, Any]:
        if self.evidence is None:
            raise SpecificationError("this heatmap was drawn before pymetrix kept each cell's evidence: draw it again (redraw)")
        return self.evidence

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        """The normalised values, rows the indicators, columns the dates shown."""
        if view is not None:  # a view by its title, as the window shows it
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        return self.values.copy()

    # figures

    def _layer(self, frame: pd.DataFrame, columns: bool = True) -> Any:
        from .figures import Heatmap

        s = self.spec
        centre, lo, hi = self._scale()
        separators = tuple(self._separators()) if columns and frame.shape[0] == self.values.shape[0] else ()
        bands = None
        if columns and self.bands is not None and frame.shape[1] == self.values.shape[1]:
            bands = self.bands
        return Heatmap(frame.astype(float), label=self.label, cmap=s.cmap, center=centre, vmin=lo, vmax=hi,
                       annotate=s.annotate if columns else True, fmt="{:.0f}" if s.normalise == "pctrank" else "{:.1f}",
                       hatch=s.hatch, thresholds=tuple(s.thresholds), separators=separators,
                       date_format=(s.date_format or _date_format(frame.columns)) if columns else "", bands=bands)

    def _scale(self) -> tuple[float | None, float | None, float | None]:
        method = self.spec.normalise
        if method == "pctrank":
            return 50.0, 0.0, 100.0
        if method in ("zscore", "robust_zscore"):
            return 0.0, -3.0, 3.0
        if method == "gap":
            return 0.0, None, None
        return None, None, None

    def _separators(self) -> list[int]:
        """The rows a line is drawn above: where the group changes, and above the composite (with groups or not)."""
        rows = list(self.values.index)

        def key(row: str) -> Any:
            return ("composite",) if self.kinds.get(row) == "composite" else self.groups.get(row)

        return [k for k in range(1, len(rows)) if key(rows[k - 1]) != key(rows[k])]

    def plot(self, group: str | None = None) -> Figure:
        """The heatmap: indicators down the side, dates across, the regimes (if any) as bands above; ``group``, the
        rows of one group only (its average and its members)."""
        from .figures import Figure, Panel

        title = self.spec.title or "Surveillance heatmap"
        shown = self.values.copy()
        if group is not None:
            if group not in set(self.groups.values()):
                raise NotFoundError(f"no group {group!r}; groups: {', '.join(dict.fromkeys(self.groups.values()))}")
            shown = shown.loc[[r for r in shown.index if self.groups.get(r) == group]]
            title = f"{group}: {self.label}"
        n, m = shown.shape
        height = max(2.6, min(10.0, 0.3 * n + 1.6 + (0.25 * len(self.bands) if self.bands is not None else 0)))
        width = max(5.0, min(11.0, 0.18 * m + 3.0))
        shown.index = self._shown(shown.index)
        layer = self._layer(shown)
        if group is not None:  # one group: no separators between groups
            from dataclasses import replace

            layer = replace(layer, separators=())
        from .figures import _notes

        return Figure((Panel((layer,), legend=False),), title=title, height=height, width=width,
                      footnote=_notes(*self._notes()[1:]))  # each note on lines that fit across the figure

    def latest_plot(self) -> Figure:
        """Each row's latest normalised reading as a one-column heatmap, with its value written in."""
        from .figures import Figure, Panel

        frame = self.latest[["normalised"]].astype(float)
        frame.columns = ["latest"]
        frame.index = self._shown(frame.index)
        layer = self._layer(frame, columns=False)
        from dataclasses import replace

        layer = replace(layer, separators=tuple(self._separators()))
        return Figure((Panel((layer,), legend=False),), title="Latest readings", width=4.2,
                      height=max(2.6, min(10.0, 0.3 * len(frame) + 1.4)))

    def dendrogram(self) -> Figure:
        """The clustering of the rows by their correlations (when ``order="cluster"``): average linkage on
        1 - correlation, leaves in the heatmap's order."""
        from scipy.cluster.hierarchy import dendrogram

        from .figures import Figure, Line, Panel

        if self.linkage is None:
            raise SpecificationError("the rows were not ordered by clustering: draw the heatmap with order='cluster'")
        tree = dendrogram(self.linkage, no_plot=True, labels=list(self.spec.series))  # leaves: the clustered order
        # each link a line up, across and down; its two uprights a hair apart, so every point has its own x
        lines = tuple(Line(pd.Series(d, index=pd.Index(np.asarray(i, float) + np.array([0.0, 1e-6, -1e-6, 0.0]))), color="#0072B2", width=1.2)
                      for i, d in zip(tree["icoord"], tree["dcoord"]))
        fig = Figure((Panel(lines, ylabel="1 - correlation", legend=False),), title="Clustering of the indicators", width=6.0, height=3.4)
        ticks = [5.0 + 10.0 * k for k in range(len(tree["ivl"]))]
        return fig.call("set_xticks", ticks, labels=list(tree["ivl"]), rotation=45, ha="right")

    def plot_data(self, kind: str | None = None, **options: Any) -> Any:
        """The numbers a chart draws, unrounded (``pymetrix.plot_data``): ``"heatmap"`` (``plot``; ``group=``),
        ``"latest"`` (``latest_plot``) or ``"dendrogram"``. ``rows`` says what each row is: a series, a group's
        average or the composite, its group and whether it was flipped (higher is better)."""
        from .chart_data import plot_data

        return plot_data(self, kind, **options)

    def _plot_meta(self, kind: str, group: str | None = None, **_: Any) -> dict[str, Any]:
        if kind == "dendrogram":
            return {"roles": {"*": "link"}, "transformations": "average linkage on 1 - correlation", "units": "1 - correlation"}
        names = [r for r in self.values.index if group is None or self.groups.get(r) == group]
        flipped = set(self._flipped)
        rows = pd.DataFrame({"name": names, "kind": [self.kinds.get(r, "series") for r in names],
                             "group": [self.groups.get(r, "") for r in names], "flipped": [r in flipped for r in names]},
                            index=pd.Index(self._shown(names), name="row"))
        rows["transformation"] = [self.label + (", flipped (higher is better)" if f else "") for f in rows["flipped"]]
        return {"units": self.label, "transformations": self.label, "rows": rows}

    def redraw(self, data: Any, span: tuple[Any, Any] | None = None, regimes: Any = None) -> SurveillanceHeatmap:
        """The same heatmap (``spec``) on newer data."""
        return self.spec.draw(data, span=span, regimes=regimes)

    def __repr__(self) -> str:
        n = sum(1 for k in self.kinds.values() if k == "series")
        return (f"<SurveillanceHeatmap: {n} indicators, {self.values.shape[1]} periods "
                f"({self.values.columns[0]} to {self.values.columns[-1]}), {self.label}>")

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


def _date_format(columns: pd.Index) -> str:
    """How a heatmap's dates are written when no format is given: as the periods are (2024-03, 2024Q1, 2024)."""
    if not isinstance(columns, pd.PeriodIndex):
        return ""
    code = columns.freqstr.split("-")[0].lstrip("0123456789").upper()
    return {"M": "%Y-%m", "Q": "%YQ%q", "Y": "%Y", "A": "%Y"}.get(code[:1], "%Y-%m-%d")


def cell_colours(frame: pd.DataFrame, layer: Any) -> list[list[str | None]]:
    """Each cell's colour (hex) as a heatmap layer colours it; missing cells None."""
    from matplotlib import colormaps
    from matplotlib.colors import BoundaryNorm, Normalize, to_hex

    from .figures import _heatmap_scale, heatmap_bounds

    cmap_name, lo, hi = _heatmap_scale(layer)
    if layer.thresholds:
        edges = heatmap_bounds(layer)
        cmap, norm = colormaps[cmap_name].resampled(len(edges) - 1), BoundaryNorm(edges, len(edges) - 1)
    else:
        cmap, norm = colormaps[cmap_name], Normalize(lo, hi, clip=True)
    values = frame.to_numpy(float)
    return [[to_hex(cmap(norm(v))) if np.isfinite(v) else None for v in row] for row in values]


# -- drawing -----------------------------------------------------------------------------------------------------------


def _cluster_order(z: pd.DataFrame, names: list[str]) -> tuple[list[str], np.ndarray | None]:
    """The names in scipy's leaves order of an average-linkage clustering on 1 - correlation."""
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform

    if len(names) < 3:
        return names, None
    corr = np.array(z[names].corr().fillna(0.0).to_numpy(float))
    np.fill_diagonal(corr, 1.0)
    tree = linkage(squareform(np.clip(1.0 - corr, 0.0, 2.0), checks=False), method="average")
    return [names[i] for i in leaves_list(tree)], tree


def _regime_series(item: Any, data: Any, calendar: pd.PeriodIndex) -> pd.Series:
    from .data import Dataset

    labels = getattr(item, "labels", None)
    if labels is not None and not isinstance(item, pd.Series):
        if getattr(item, "by", "observations") != "observations":
            raise SpecificationError("k-means by series has no clusters by date: cluster by observations for a band")
        item = labels
    if isinstance(item, str):
        sets = [data] if isinstance(data, Dataset) else list(data)
        found = [d for d in sets if item in d.names]
        if not found:
            raise NotFoundError(f"no series {item!r} in the data for a regime band")
        item = found[0].frame[item]
    if not isinstance(item, pd.Series):
        raise SpecificationError(f"a regime band is a k-means result, a series or a series' name, not {type(item).__name__}")
    s = item.astype(float)
    index = s.index
    if isinstance(index, pd.DatetimeIndex):
        index = index.to_period(calendar.freq)
    if not isinstance(index, pd.PeriodIndex):
        raise SpecificationError("a regime band needs dates")
    s = pd.Series(s.to_numpy(float), index=index)
    s = s[~s.index.duplicated(keep="last")]
    if index.freq == calendar.freq:
        return s.reindex(calendar)
    if _per_year(index.freq) < _per_year(calendar.freq):
        return pd.Series(s.reindex(calendar.asfreq(index.freq)).to_numpy(float), index=calendar)
    grouped = s.groupby(s.index.asfreq(calendar.freq)).agg(lambda v: v.mode().iloc[0] if v.notna().any() else np.nan)
    return grouped.reindex(calendar)


def _regimes(regimes: Any, data: Any, calendar: pd.PeriodIndex) -> pd.DataFrame | None:
    if regimes is None:
        return None
    if isinstance(regimes, Mapping):
        items = [(str(k), v) for k, v in regimes.items()]
    elif isinstance(regimes, (list, tuple)):
        items = [(_band_name(v), v) for v in regimes]
    else:
        items = [(_band_name(regimes), regimes)]
    rows = {name: _regime_series(v, data, calendar).to_numpy(float) for name, v in items}
    return pd.DataFrame(rows, index=calendar).T


def _band_name(item: Any) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, pd.Series) and item.name is not None:
        return str(item.name)
    if getattr(item, "labels", None) is not None:
        return "clusters"
    return "regime"


def _draw(spec: SurveillanceSpec, data: Any, span: tuple[Any, Any] | None, regimes: Any, calendar: Any = None) -> SurveillanceHeatmap:
    names = list(spec.series)
    if calendar is not None:
        from .release_calendar import ReleaseCalendar

        if not isinstance(calendar, ReleaseCalendar):
            raise SpecificationError(f"calendar is a ReleaseCalendar (ReleaseCalendar.from_table(...)), not {type(calendar).__name__}")
        if spec.fill != "latest":
            raise SpecificationError("a release calendar dates each reading from the day it was published: it is for "
                                     "fill='latest' (the latest value known at each date)")
    evidence: dict[str, Any] = {}
    raw, z = _aligned(data, names, spec.frequency, spec.fill, spec.window, spec.normalise, spec.reference, spec.gap_filter, calendar,
                      evidence)
    worse = _worse(spec.higher_is_worse, names)
    for n in names:
        if not worse[n]:
            z[n] = _flip(z[n], spec.normalise)
    pooled = z  # what the group averages and the composite average: without the readings older than max_age
    stale = None
    if spec.max_age is not None:
        stale = _ages(evidence, names) > spec.max_age
        pooled = z.where(~stale)
    # rows: the order, the groups' averages, the composite
    groups = {str(g): list(v) for g, v in (spec.groups or {}).items()}
    ungrouped = [n for n in names if not any(n in v for v in groups.values())]
    if groups and ungrouped:
        groups["other"] = ungrouped
    index = z.index
    shown = _reference_mask(index, tuple(span)) if span is not None else np.ones(len(index), bool)
    if not shown.any():
        raise SpecificationError("no periods in the span")
    end = np.flatnonzero(shown)[-1]
    if spec.last is not None:
        first = max(np.flatnonzero(shown)[0], end - int(spec.last) + 1)
        shown[: first] = False
    window_z = z[shown]
    tree, leaves = None, ()
    if spec.order == "cluster":
        if groups:
            order = []
            for members in groups.values():
                order += _cluster_order(window_z, members)[0]
        else:
            order, tree = _cluster_order(window_z, names)
            leaves = tuple(order) if tree is not None else ()
    elif spec.order == "group" or groups:
        order = [n for members in groups.values() for n in members] if groups else names
    else:
        order = names
    if spec.order == "cluster" and groups:  # one tree over every series, for the dendrogram
        _, tree = _cluster_order(window_z, names)
        leaves = tuple(_cluster_order(window_z, names)[0]) if tree is not None else ()
    rows: dict[str, pd.Series] = {}
    row_group: dict[str, str] = {}
    kinds: dict[str, str] = {}
    averages: dict[str, pd.Series] = {}
    if groups:
        for g, members in groups.items():
            avg = pooled[members].mean(axis=1, skipna=True)
            key = f"{g} (average)"
            averages[g] = avg
            rows[key], row_group[key], kinds[key] = avg, g, "group"
            for n in [m for m in order if m in members]:
                rows[n], row_group[n], kinds[n] = z[n], g, "series"
    else:
        for n in order:
            rows[n], kinds[n] = z[n], "series"
    rule = spec.composite_rule
    weights = pd.Series(dtype=float)
    if rule == "equal":
        if groups:
            composite = pd.DataFrame(averages).mean(axis=1, skipna=True)
            weights = pd.Series({n: 1.0 / len(groups) / len(members) for members in groups.values() for n in members})
        else:
            composite = pooled[names].mean(axis=1, skipna=True)
            weights = pd.Series(1.0 / len(names), index=names)
        rows["Composite"], kinds["Composite"] = composite, "composite"
    elif rule == "pca":
        weights = _pca_weights(z[names])
        present = pooled[names].notna()
        num = (pooled[names].fillna(0.0) * weights).sum(axis=1)
        den = (present * weights).sum(axis=1)
        composite = (num / den.where(den != 0)).where(present.any(axis=1))
        rows["Composite"], kinds["Composite"] = composite, "composite"
    history = pd.DataFrame(rows, index=index)
    values = history[shown].T
    values.columns = index[shown]
    raw_shown = raw[shown][names].T.loc[[n for n in rows if kinds[n] == "series"]]
    latest = _latest(history, raw, kinds, spec.changes, end)
    if groups:  # how many of a group's rows its average is over, at the group's latest date
        counts = []
        position = {str(d): k for k, d in enumerate(history.index)}
        for name in latest.index:
            date = latest.loc[name, "date"]
            members = groups.get(row_group.get(name, ""), []) if kinds.get(name) == "group" else []
            counts.append(float(pooled[members].iloc[position[date]].notna().sum()) if members and date is not None else np.nan)
        latest["rows with a value"] = counts
    bands = _regimes(regimes, data, index[shown])
    from ._capture import provenance_for

    first = next(iter(_sources(data, names).values()))
    cells = values.loc[[n for n in values.index if kinds[n] == "series"]]
    prov = provenance_for(spec, first, [n for n in names if n in first.names], first.frame.index, raw[shown], [],
                          {"type": "surveillance heatmap", "normalise": spec.normalise, "window": spec.window,
                           "reference": None if spec.reference is None else [str(x) for x in spec.reference],
                           "shown": f"{values.columns[0]} to {values.columns[-1]}",
                           "cells without a value": f"{int(cells.isna().to_numpy().sum())} of {cells.size}",
                           **({"max_age": spec.max_age, "stale cells left out of the averages":
                               int((stale[shown] & z[shown].notna()).to_numpy().sum())} if stale is not None else {}),
                           **({"release calendar": getattr(calendar, "source", "") or "given"} if calendar is not None else {})})
    return SurveillanceHeatmap(spec, values, raw_shown, latest, history, weights, row_group, kinds, tree, leaves, bands, prov, evidence)


def _ages(evidence: Mapping[str, Any], names: Sequence[str]) -> pd.DataFrame:
    """Each cell's age in the calendar's periods, as ``diagnostics`` gives it: from the end of the period of the
    reading it shows (0 while within it; NaN with no reading)."""
    observed = evidence["observed"]
    out = pd.DataFrame(np.nan, index=observed.index, columns=list(names))
    for name in names:
        for p, obs in observed[name].items():
            if obs is not None:
                out.at[p, name] = max(0, (p - obs.asfreq(p.freq, "end")).n)
    return out


def _pca_weights(z: pd.DataFrame) -> pd.Series:
    """The first principal component's loadings on the normalised values (complete periods), scaled to add up to one."""
    from .data import Dataset
    from .factors import PCA

    complete = z.dropna()
    if len(complete) <= z.shape[1]:
        raise SpecificationError(f"{len(complete)} periods with every series observed: too few for principal-component weights")
    fitted = PCA(list(z.columns), n=1).fit(Dataset.from_frame(complete))
    loadings = fitted.loadings["pc1"]
    total = float(loadings.sum())
    if abs(total) < 1e-12:
        raise SpecificationError("the first principal component's loadings add up to zero: use equal weights")
    return (loadings / total).rename("weight")


def _latest(history: pd.DataFrame, raw: pd.DataFrame, kinds: dict[str, str], changes: Sequence[int], end: int) -> pd.DataFrame:
    """Each row's latest reading up to position ``end``: its date, the reading, its normalised value and changes."""
    out = []
    for name in history.columns:
        z = history[name].iloc[: end + 1]
        ok = np.flatnonzero(z.notna().to_numpy())
        if not len(ok):
            out.append([None, np.nan, np.nan] + [np.nan] * len(changes))
            continue
        t = ok[-1]
        value = float(raw[name].iloc[t]) if kinds[name] == "series" else np.nan
        row = [str(history.index[t]), value, float(z.iloc[t])]
        for k in changes:
            row.append(float(z.iloc[t] - z.iloc[t - k]) if t - k >= 0 and np.isfinite(z.iloc[t - k]) else np.nan)
        out.append(row)
    frame = pd.DataFrame(out, index=list(history.columns), columns=["date", "value", "normalised", *[f"change over {k}" for k in changes]])
    frame.index.name = "indicator"
    return frame


@maturity("beta")
@api("pymetrix:surveillance_heatmap")
def surveillance_heatmap(data: Any, series: Sequence[str], normalise: Literal["zscore", "robust_zscore", "pctrank", "level", "gap"] = "zscore",
                         window: int | None = None, reference: tuple[Any, Any] | None = None,
                         gap_filter: Literal["hp", "hamilton", "mean"] = "hp",
                         higher_is_worse: bool | Sequence[str] | Mapping[str, bool] = True, thresholds: Sequence[float] = (),
                         groups: Mapping[str, Sequence[str]] | None = None, composite: Literal["equal", "pca", "none"] | None = None,
                         order: Literal["given", "group", "cluster"] = "given", frequency: str | None = None,
                         fill: Literal["repeat", "once", "latest"] = "repeat", last: int | None = None, changes: Sequence[int] = (3, 6, 12),
                         span: tuple[Any, Any] | None = None, regimes: Any = None, dendrogram: bool = False, cmap: str = "",
                         annotate: bool = False, hatch: str = "///", date_format: str = "", title: str = "",
                         calendar: Any = None, labels: Mapping[str, str] | None = None, legend: str = "", note: str = "",
                         about: str = "", max_age: int | None = None) -> SurveillanceHeatmap:
    """A surveillance heatmap of ``series`` in ``data`` (a Dataset, or a list of datasets of different frequencies):
    each reading coloured by how unusual it is (``normalise``: "zscore", "robust_zscore", "pctrank", "level" or "gap")
    over a trailing ``window``, every period up to the date (``window=None``) or a ``reference`` span. See
    ``pymetrix.heatmap`` for every option; ``SurveillanceSpec(series, ...).draw(data)`` is the same, with the
    settings kept to draw again on newer data. ``calendar``, a ``ReleaseCalendar``, dates the lower-frequency readings
    by their release days under ``fill="latest"``, as ``as_of(..., calendar=)`` cuts the data. ``labels`` names the
    series' rows as the heatmap shows them ({"gip": "Industrial production"}); its data keep the series' names.
    ``legend`` says what the colours show (instead of the normalisation's name), ``note`` is shown under the graph and
    the tables, and ``about`` (paragraphs separated by blank lines) is the heatmap's About view. ``max_age``: readings
    older than that many periods (a lower-frequency reading carried forward, a series that stopped) are left out of
    the group averages and the composite, and are "stale" in ``diagnostics``; None (the default) keeps them all."""
    spec = SurveillanceSpec(series, normalise=normalise, window=window, reference=reference, gap_filter=gap_filter, higher_is_worse=higher_is_worse, thresholds=thresholds, groups=groups, composite=composite, order=order,
                            frequency=frequency, fill=fill, last=last, changes=changes, dendrogram=dendrogram, cmap=cmap, annotate=annotate, hatch=hatch, date_format=date_format, title=title, labels=labels,
                            legend=legend, note=note, about=about, max_age=max_age)
    return _draw(spec, data, span, regimes, calendar)
