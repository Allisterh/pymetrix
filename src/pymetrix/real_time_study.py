"""Real-time estimates of the output gap: how much the end-of-sample estimate of a trend-cycle method is revised.

    data = Dataset.example("sample_macro").derive(ly="100*log(y)")
    rt = real_time(HP(), data, ("2010Q1", "2024Q4"), variable="ly")      # quasi-real time: the latest data cut at each end
    rt.statistics()            # final less real time: mean, standard deviation, correlation, noise-to-signal, opposite signs
    rt.plot()                  # the real-time gaps against the final ones
    rt.compare(real_time(Hamilton(), data, ("2010Q1", "2024Q4"), variable="ly"))   # methods side by side
    real_time(HP(), data, ("2010Q1", "2024Q4"), vintages=gdp, variable="ly")       # real time: each end's vintage of y

For each end period the method is run on the data as they were then, and the gap at that end period is kept: the
*real-time* estimate. With ``vintages`` (``VintageTable``s, ``read_vintages``) the data are those published when the
end period's figure first came out (every vintaged series as it stood that day, ``VintageTable.as_of``), cut at the
end period: **real time**. Without them, the latest data are cut at the end period: **quasi-real time**, which leaves
out data revisions and isolates the method's own end-point problem. The *final* estimate is the method run on the full
latest data; the revision is final less real time. Series made from the vintaged ones (``derive``) are recomputed
from each vintage, and every derived series is recomputed from the cut data, so nothing published in the vintaged
series after the end period's day, and no period after the end period, enters the real-time estimate.

**Coverage.** Only the vintaged series (and those derived from them) are as they stood on the day; every other input
of the method is the latest data cut at the end period, and a cut by period cannot leave out a later revision of an
earlier period (a consensus forecast for this year updated after the day, say). So a study records, for the method's
populated inputs (a filter's series; a model's observed series with any values), which are vintaged, derived from
vintages, declared ``fixed`` (known in advance: a target, a dummy) or from the latest data: the ``coverage`` column,
the summary and the provenance. When some come from the latest data the study is **partial real time** and says
which ("obs_l_gdp vintaged; obs_pi, obs_growth_c1 from latest data"), not plain real time. ``strict=True`` refuses
such a study, naming the inputs that need a vintage table or a ``fixed=`` declaration. The default is not strict, so
that a study with only GDP vintaged still runs, labelled for what it is.

``reestimate=False`` (the default) holds the method's parameters: an ``UnobservedComponents`` specification is
estimated once, on the full latest data, and its variances held; a fitted model keeps its estimates; a template is run
at its own values. Only the filter (or the Kalman smoother) is run again at each end. ``reestimate=True`` estimates the
parameters again on each end's data. Filters (``HP``, ``Hamilton``, ``ChristianoFitzgerald``, ``MovingAverage``) have
no parameters to hold: each is run in full on each end's data, Hamilton's regression included.

The revision statistics are those Orphanides and van Norden (2002) report for each method: with ``r = final - real
time`` over the ends with both estimates, the mean, standard deviation, root mean square, smallest and largest of
``r``; the correlation of the real-time and final estimates; the noise-to-signal ratio, the standard deviation of
``r`` over that of the final estimate (and, as a second form, the root mean square of ``r`` over it); and the share of
ends where the two estimates have opposite signs. Standard deviations divide by n - 1.

**Other methods** plug in through the ``real_time`` registry: ``register_real_time(cls, refilter, hold=None)`` (or
``plugins.register("real_time", RealTimeMethod(cls, refilter, hold), name=...)``) says how an object of type ``cls``
gives its gap on other data: ``refilter(method, data, run) -> pd.Series``, the gap by period, where ``run`` is a
``RealTimeRun`` (the series, the gap's name, whether to re-estimate); ``hold(method, data, run)``, when given, returns
the method with its parameters fixed on the full latest data (an estimate), used instead of it at every end when
parameters are held. The core registers its filters and ``UnobservedComponents`` (and fitted state-space models);
the model layer registers its templates, fitted models and state-space systems (``pymetrix.models._real_time``).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ._api import api
from .errors import NotFoundError, NotSupportedError, PyMetrixError, SpecificationError
from .output import Table
from .plugins import CORE, register, registry
from ._maturity import maturity

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["GROUP", "RealTimeError", "RealTimeEstimates", "RealTimeMethod", "RealTimeRun", "real_time", "real_time_method",
           "register_real_time", "revision_statistics"]

GROUP = "real_time"


class RealTimeError(SpecificationError):  # so a PyMetrixError and a ValueError, as before
    """A real-time study that cannot be run as asked (no end periods, a method that gives no gap at the end)."""


# ---------------------------------------------------------------------------------------------------------------------
# the registry: how each kind of method gives its gap on other data


@dataclass(frozen=True)
class RealTimeRun:
    """What a method's ``refilter`` is told: ``variable``, the series filtered (filters; an unobserved-components
    model's own series otherwise); ``gap``, the name of the model variable or state that is the gap (models; empty: the
    method's default); ``reestimate``, whether to estimate the parameters again on these data."""

    variable: str = ""
    gap: str = ""
    reestimate: bool = False


@dataclass(frozen=True)
class RealTimeMethod:
    """How ``real_time`` runs a method of type ``cls`` on other data: ``refilter(method, data, run)`` returns the gap
    by period (a ``pd.Series`` on the data's periods); ``hold(method, data, run)``, if given, returns the method with its
    parameters estimated on ``data`` (the full latest data), which is then run at every end when parameters are held.
    ``describe(method)`` names it in tables (default: its class name); ``held`` says what holding its parameters
    means (recorded in the provenance); ``reestimates=False`` refuses ``reestimate=True``; ``inputs(method, data,
    run)`` names the data series it reads, for the study's vintage coverage (default: ``run.variable``, or every
    numeric series when none is named)."""

    cls: type
    refilter: Callable[[Any, Any, RealTimeRun], pd.Series]
    hold: Callable[[Any, Any, RealTimeRun], Any] | None = None
    describe: Callable[[Any], str] | None = None
    held: str = "held as given"  # what holding the parameters means for it, for the provenance
    reestimates: bool = True  # whether it can estimate its parameters again on other data (reestimate=True)
    inputs: Callable[[Any, Any, RealTimeRun], Sequence[str]] | None = None  # the data series it reads (for coverage)

    @property
    def label(self) -> str:
        return self.cls.__name__

    def name_of(self, method: Any) -> str:
        if self.describe is not None:
            return self.describe(method)
        return type(method).__name__


def register_real_time(cls: type, refilter: Callable[[Any, Any, RealTimeRun], pd.Series],
                       hold: Callable[[Any, Any, RealTimeRun], Any] | None = None, *, describe: Callable[[Any], str] | None = None,
                       held: str = "held as given", reestimates: bool = True, name: str | None = None,
                       plugin: Any = None, inputs: Callable[[Any, Any, RealTimeRun], Sequence[str]] | None = None) -> RealTimeMethod:
    """Register how ``real_time`` runs a method of type ``cls``: see the module's docstring. The latest registration
    for a class wins (a plugin's over the core's); a method's most specific class registered is used."""
    entry = RealTimeMethod(cls, refilter, hold, describe, held, reestimates, inputs)
    register(GROUP, entry, name=name or cls.__name__.lower(), label=cls.__name__, plugin=plugin)
    return entry


def real_time_method(method: Any) -> RealTimeMethod:
    """The registration that runs ``method`` (its most specific registered class; the latest registration of that
    class). Raises ``NotSupportedError`` naming the kinds registered when there is none."""
    entries = [e for e in registry(GROUP).entries() if e.available]
    mro = type(method).__mro__
    best: tuple[int, RealTimeMethod] | None = None
    for entry in entries:
        obj = entry.obj
        if isinstance(obj, RealTimeMethod) and obj.cls in mro:
            rank = mro.index(obj.cls)
            if best is None or rank <= best[0]:  # the most specific class; among equals the later registration
                best = (rank, obj)
    if best is None:
        known = sorted({e.obj.cls.__name__ for e in entries if isinstance(e.obj, RealTimeMethod)})
        raise NotSupportedError(f"real_time does not know how to run a {type(method).__name__}: it takes {', '.join(known)}; "
                                "a plugin adds others with register_real_time")
    return best[1]


# ---------------------------------------------------------------------------------------------------------------------
# the core's methods: the filters and unobserved-components models


def _time_series(data: Dataset, what: str) -> pd.PeriodIndex:
    if data.kind != "time_series" or not isinstance(data.frame.index, pd.PeriodIndex):
        raise SpecificationError(f"{what} needs a single time series with dated periods")
    return pd.PeriodIndex(data.frame.index)


def _variable(data: Dataset, run: RealTimeRun, what: str) -> str:
    name = run.variable
    if not name:
        raise SpecificationError(f"{what}: say which series to filter (variable=)")
    if name not in data.names:
        raise NotFoundError(f"no series {name!r} in the data")
    return name


def _filter_gap(method: Any, data: Dataset, run: RealTimeRun) -> pd.Series:
    """A trend-cycle filter's cycle of ``run.variable``, run on these data (the filter has no parameters to hold)."""
    from .filters import _one_series, periods_per_year

    index = _time_series(data, "a filter")
    name = _variable(data, run, type(method).__name__)
    series = data.frame[name].astype(float)
    _, cycle = _one_series(method, series, periods_per_year(index.freqstr), name)
    return pd.Series(cycle, index=index, name=name)


def _describe_filter(method: Any) -> str:
    fields = getattr(method, "__dataclass_fields__", {})
    given = [f"{k}={getattr(method, k)!r}" for k in fields if getattr(method, k) != fields[k].default]
    return f"{type(method).__name__}({', '.join(given)})" if given else type(method).__name__


def _uc_gap(fitted: Any, run: RealTimeRun) -> pd.Series:
    """The smoothed gap of a fitted state-space model: the state ``run.gap`` (default ``cycle``), or, for a model
    with a trend and no cycle, the observed series less the smoothed trend."""
    smoothed = fitted.smoothed.frame
    index = pd.PeriodIndex(fitted.index)
    gap = run.gap or ("cycle" if "cycle" in smoothed.columns else "")
    if gap:
        if gap not in smoothed.columns:
            raise NotFoundError(f"no state {gap!r} in the model; its states are {', '.join(fitted.model.states)}")
        return pd.Series(smoothed[gap].to_numpy(float), index=index, name=gap)
    if "trend" in smoothed.columns and fitted.y.shape[1] == 1:
        return pd.Series(fitted.y[:, 0] - smoothed["trend"].to_numpy(float), index=index, name="gap")
    raise SpecificationError("say which state is the gap (gap=): the model has no state named cycle or trend")


def _uc_refilter(spec: Any, data: Dataset, run: RealTimeRun) -> pd.Series:
    """An ``UnobservedComponents`` specification estimated on these data (``reestimate``, or the final estimate)."""
    _time_series(data, "an unobserved-components model")
    return _uc_gap(spec.fit(data, cov="none"), run)


def _uc_hold(spec: Any, data: Dataset, run: RealTimeRun) -> Any:
    _time_series(data, "an unobserved-components model")
    return spec.fit(data, cov="none")


def _fitted_ss_refilter(fitted: Any, data: Dataset, run: RealTimeRun) -> pd.Series:
    """A fitted state-space model run on these data: at its own values, or estimated again (``reestimate``)."""
    _time_series(data, "a state-space model")
    if run.reestimate:
        return _uc_gap(fitted.model.fit(data, cov="none"), run)
    return _uc_gap(fitted.model.filter(data, fitted.values), run)


def _uc_inputs(method: Any, data: Dataset, run: RealTimeRun) -> list[str]:
    return [method.series]


def _fitted_ss_inputs(fitted: Any, data: Dataset, run: RealTimeRun) -> list[str]:
    return list(fitted.model.observables)


def _describe_uc(method: Any) -> str:
    return f"UnobservedComponents({method.series!r}, trend={method.trend!r}, cycle={method.cycle}, irregular={method.irregular})"


def _describe_fitted_ss(fitted: Any) -> str:
    return f"state-space model of {', '.join(fitted.model.states)}, fitted"


def _register_core() -> None:
    from .filters import HP, BaxterKing, ChristianoFitzgerald, Hamilton, MovingAverage
    from .statespace import FittedStateSpace, UnobservedComponents

    for cls in (HP, Hamilton, ChristianoFitzgerald, BaxterKing, MovingAverage):
        register_real_time(cls, _filter_gap, describe=_describe_filter, held="none to hold: the filter runs in full at each end",
                           plugin=CORE)
    register_real_time(UnobservedComponents, _uc_refilter, _uc_hold, describe=_describe_uc,
                       held="estimated once on the full latest data, then held", plugin=CORE, inputs=_uc_inputs)
    register_real_time(FittedStateSpace, _fitted_ss_refilter, describe=_describe_fitted_ss, held="held at the fit's values",
                       plugin=CORE, inputs=_fitted_ss_inputs)


_register_core()


# ---------------------------------------------------------------------------------------------------------------------
# the data as of each end


def _cut(data: Dataset, end: pd.Period) -> Dataset:
    """The data up to ``end``, every derived series recomputed from what is left (so no later period enters it)."""
    from .data import Dataset

    keep = pd.PeriodIndex(data.frame.index) <= end
    flags = data.flags[keep] if data.flags is not None else None
    cut = Dataset(data.frame[keep], data.axes, data.variables, flags, data.meta)
    return cut._recompute(None) if cut.derived else cut


def _release_day(firsts: Mapping[str, pd.Series], end: pd.Period) -> pd.Timestamp | None:
    """The day ``end``'s figures were all first out: the latest of each vintaged series' first release of ``end``
    (``firsts``: each series' ``first_release_dates``)."""
    days = []
    for first in firsts.values():
        when = first.get(end) if end in first.index else None
        if when is None or pd.isna(when):
            return None
        days.append(pd.Timestamp(when))
    return max(days) if days else None


def _as_of(data: Dataset, tables: Mapping[str, Any], end: pd.Period,
           firsts: Mapping[str, pd.Series] | None = None) -> tuple[Dataset | None, str, str]:
    """The data as of ``end``: (dataset, the day used, the vintages used); no dataset when ``end`` was never published."""
    if not tables:
        return _cut(data, end), "", ""
    day = _release_day(firsts if firsts is not None else {n: t.first_release_dates() for n, t in tables.items()}, end)
    if day is None:
        return None, "", "not published"
    used: list[str] = []
    vintaged = _vintaged(data, tables, day, used)
    return _cut(vintaged, end), str(day.date()), "; ".join(used)


def _vintaged(data: Dataset, tables: Mapping[str, Any], day: pd.Timestamp, used: list[str]) -> Dataset:
    """The data with each vintaged series as published on ``day``, for ``_cut``: its derived series are left as they
    were, since ``_cut`` recomputes every one of them from the cut data (a recipe reads only its inputs, never itself),
    rather than also recomputed here over the whole sample first. A recipe that carries its last run's notes (X-13)
    takes the full path, so that its notes are those of the same runs as before."""
    from dataclasses import replace

    from .data import Dataset
    from .nowcast_backtest import _Known

    known = _Known(vintages=dict(tables))
    recipes = data.derived
    if not recipes or any(hasattr(r, "compute_noted") for r in recipes.values()):
        return known._vintage(data, day, used)
    plain = {n: replace(v, recipe=None) if n in recipes else v for n, v in data.variables.items()}
    out = known._vintage(Dataset(data.frame, data.axes, plain, data.flags, data.meta), day, used)
    variables = dict(out.variables)
    for name, recipe in recipes.items():
        if name not in tables:  # a vintaged series replaced by its published values is a plain one, as before
            variables[name] = replace(variables[name], recipe=recipe)
    return Dataset(out.frame, out.axes, variables, out.flags, out.meta)


@dataclass(frozen=True)
class _Coverage:
    """The method's populated inputs by where their values come from at each end."""

    vintaged: tuple[str, ...] = ()
    derived: tuple[str, ...] = ()  # derived (``derive``) only from vintaged or fixed series: recomputed from the vintages
    fixed: tuple[str, ...] = ()  # declared known in advance (``fixed=``)
    latest: tuple[str, ...] = ()  # the latest data cut at the end: a later revision of an earlier period can enter

    @property
    def partial(self) -> bool:
        return bool(self.latest)

    def text(self) -> str:
        """In words: "obs_l_gdp vintaged; obs_pi, obs_growth_c1 from latest data"."""
        parts = [f"{', '.join(names)} {what}" for names, what in (
            (self.vintaged, "vintaged"), (self.derived, "derived from vintages"), (self.fixed, "fixed (known in advance)"),
            (self.latest, "from latest data")) if names]
        return "; ".join(parts) or "no populated inputs"

    def record(self) -> dict[str, list[str]]:
        return {k: list(v) for k, v in (("vintaged", self.vintaged), ("derived from vintages", self.derived),
                                         ("fixed", self.fixed), ("latest", self.latest)) if v}


def _inputs(handler: RealTimeMethod, method: Any, data: Dataset, run: RealTimeRun) -> list[str]:
    """The data series the method reads (its registration's ``inputs``; else the series filtered, or every numeric one)."""
    if handler.inputs is not None:
        names = list(handler.inputs(method, data, run))
    elif run.variable:
        names = [run.variable]
    else:
        names = [n for n in data.names if pd.api.types.is_numeric_dtype(data.frame[n])]
    return list(dict.fromkeys(n for n in names if n in data.names))


def _coverage(names: Sequence[str], data: Dataset, tables: Mapping[str, Any], fixed: Sequence[str]) -> _Coverage:
    """Where each populated input (one with any values in the latest data) comes from at each end."""
    recipes = data.derived
    seen: dict[str, bool] = {}

    def covered(name: str, depth: int = 0) -> bool:
        if name in tables or name in fixed:
            return True
        if name not in recipes or depth > 50:
            return False
        if name not in seen:
            seen[name] = all(covered(n, depth + 1) for n in recipes[name].inputs(data) if n != name)
        return seen[name]

    populated = [n for n in names if data.frame[n].notna().any()]
    out: dict[str, list[str]] = {"vintaged": [], "derived": [], "fixed": [], "latest": []}
    for name in populated:
        key = ("vintaged" if name in tables else "fixed" if name in fixed else "derived" if covered(name) else "latest")
        out[key].append(name)
    return _Coverage(*(tuple(out[k]) for k in ("vintaged", "derived", "fixed", "latest")))


def _estimate_ends(handler: RealTimeMethod, method: Any, data: Dataset, tables: Mapping[str, Any], run: RealTimeRun,
                   ends: Sequence[str], firsts: Mapping[str, pd.Series] | None = None) -> list[tuple[str, float, str, str, int]]:
    """For each end (as text): (end, the real-time gap, the day used, the vintages used, observations used)."""
    from .progress import check

    out = []
    if firsts is None:
        firsts = {n: t.first_release_dates() for n, t in tables.items()}
    for text in ends:
        check()
        end = pd.Period(text)
        known, day, used = _as_of(data, tables, end, firsts)
        if known is None:
            out.append((text, math.nan, day, used, 0))
            continue
        try:
            path = handler.refilter(method, known, run)
        except PyMetrixError as exc:
            raise RealTimeError(f"at the end {text}: {exc}") from exc
        value = float(path.get(end, math.nan)) if len(path) else math.nan
        nobs = int(known.frame[run.variable].notna().sum()) if run.variable in known.names else len(known.frame)
        out.append((text, value, day, used, nobs))
    return out


def _chunks(items: list[str], parts: int) -> list[list[str]]:
    size = max(1, math.ceil(len(items) / parts))
    return [items[i:i + size] for i in range(0, len(items), size)]


def _run_ends(handler: RealTimeMethod, method: Any, data: Dataset, tables: Mapping[str, Any], run: RealTimeRun,
              ends: list[str], workers: int) -> tuple[list[tuple[str, float, str, str, int]], str]:
    """Every end's estimate, here or in ``workers`` processes (``pymetrix._processes``): what each gave, and how."""
    from .progress import report

    firsts = {n: t.first_release_dates() for n, t in tables.items()}
    if workers > 1 and len(ends) > 1:
        from ._processes import run_in_pool

        parts = _chunks(ends, workers * 2)  # a few chunks a process, so a slow end does not leave the others idle
        done = [0]

        def progress(k: int, part: Any) -> None:
            done[0] += len(part)
            report(done[0] / len(ends), f"real-time estimates: {done[0]} of {len(ends)} ends done")

        results = run_in_pool([(_estimate_ends, (chunk,)) for chunk in parts], min(workers, len(parts)), progress,
                              "real-time estimate", shared=(handler, method, data, dict(tables), run))
        if results is not None:
            return [row for part in results for row in part], f"{min(workers, len(parts))} worker processes"
        how = "run serially: the method cannot be sent to other processes"
    else:
        how = "run serially: one end, so nothing to share among workers" if workers > 1 else ""
    rows = []
    for k, text in enumerate(ends):
        report(k / len(ends), f"real-time estimates: {text} (end {k + 1} of {len(ends)})")
        rows += _estimate_ends(handler, method, data, tables, run, [text], firsts)
    return rows, how


def _ends(ends: Any, index: pd.PeriodIndex) -> list[pd.Period]:
    """The end periods: a pair (first, last) is every period between them; a list names each."""
    freq = index.freqstr
    if isinstance(ends, str):
        ends = tuple(p.strip() for p in ends.split(":")) if ":" in ends else [ends]
    if isinstance(ends, tuple) and len(ends) == 2:
        first, last = pd.Period(str(ends[0]), freq=freq), pd.Period(str(ends[1]), freq=freq)
        if first > last:
            raise SpecificationError(f"ends run from the earlier to the later: {first}, {last}")
        periods = list(pd.period_range(first, last, freq=freq))
    else:
        periods = sorted({pd.Period(str(e), freq=freq) for e in ends})
    if not periods:
        raise RealTimeError("no end periods: give a pair (first, last) or a list of periods")
    outside = [str(p) for p in periods if p < index[0] or p > index[-1]]
    if outside:
        raise RealTimeError(f"end periods outside the data ({index[0]} to {index[-1]}): {', '.join(outside[:5])}")
    return periods


# ---------------------------------------------------------------------------------------------------------------------
# the result


_STATISTICS = {
    "ends": "end periods with both a real-time and a final estimate",
    "mean revision": "mean of final less real time",
    "standard deviation of revisions": "standard deviation of final less real time (n - 1)",
    "RMS revision": "root mean square of final less real time",
    "smallest revision": "smallest final less real time",
    "largest revision": "largest final less real time",
    "correlation": "correlation of the real-time and final estimates",
    "noise to signal": "standard deviation of revisions over that of the final estimates",
    "noise to signal (RMS)": "root mean square revision over the standard deviation of the final estimates",
    "opposite signs": "share of ends where the real-time and final estimates have opposite signs",
    "standard deviation of final": "standard deviation of the final estimates at the ends (n - 1)",
}


def revision_statistics(real: Any, final: Any) -> pd.Series:
    """Orphanides and van Norden's (2002) statistics of the revisions ``final - real``, over the periods with both."""
    real = pd.Series(real, dtype=float)
    final = pd.Series(final, dtype=float).reindex(real.index)
    ok = real.notna() & final.notna()
    r, f = real[ok].to_numpy(float), final[ok].to_numpy(float)
    rev = f - r
    n = len(rev)
    sd = float(np.std(rev, ddof=1)) if n > 1 else math.nan
    sd_final = float(np.std(f, ddof=1)) if n > 1 else math.nan
    rms = float(np.sqrt(np.mean(rev ** 2))) if n else math.nan
    corr = float(np.corrcoef(r, f)[0, 1]) if n > 1 and np.std(r) > 0 and np.std(f) > 0 else math.nan
    values = [float(n), float(np.mean(rev)) if n else math.nan, sd, rms, float(rev.min()) if n else math.nan,
              float(rev.max()) if n else math.nan, corr, sd / sd_final if sd_final else math.nan,
              rms / sd_final if sd_final else math.nan, float(np.mean(r * f < 0)) if n else math.nan, sd_final]
    return pd.Series(values, index=list(_STATISTICS), name="statistic")


@dataclass(frozen=True, eq=False)
class RealTimeEstimates:
    """Real-time and final estimates of a gap at each end period, and their revisions (see the module's docstring).

    ``estimates`` has a row per end period: the ``real time`` estimate (from the data as of then), the ``final`` one
    (from the full latest data), the ``revision`` (final less real time), the observations used, and in real time the
    day whose vintages were used (``as of``), the vintages (``vintages``) and which inputs were vintaged and which
    came from the latest data (``coverage``; "partial" when any did). ``final_path`` is the final estimate over
    the whole sample. ``method`` names the method, ``variable`` what the gap is of."""

    estimates: pd.DataFrame
    final_path: pd.Series
    method: str
    variable: str
    label: str = ""
    provenance: Any = None

    @property
    def name(self) -> str:
        return self.label or self.method

    @property
    def real(self) -> pd.Series:
        """The real-time estimates by end period."""
        return self.estimates["real time"]

    @property
    def final(self) -> pd.Series:
        """The final estimates at the end periods."""
        return self.estimates["final"]

    @property
    def revisions(self) -> pd.Series:
        """Final less real time, by end period."""
        return self.estimates["revision"]

    def statistics(self) -> pd.Series:
        """The revision statistics of Orphanides and van Norden (2002): see ``revision_statistics``."""
        return revision_statistics(self.real, self.final).rename(self.name)

    def table(self) -> pd.DataFrame:
        """The estimates by end period (as ``estimates``, periods as text)."""
        frame = self.estimates.copy()
        frame.index = frame.index.astype(str)
        return frame

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        """The estimates by end period, or the table of the window's ``view``."""
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        return self.table()

    def summary(self) -> Table:
        stats = self.statistics()
        rows = [[k, float(v) if k != "ends" else int(v), _STATISTICS[k]] for k, v in stats.items()]
        ends = self.estimates.index
        notes = [f"Method: {self.method}", f"Gap: {self.variable}",
                 f"Ends: {ends[0]} to {ends[-1]}, {len(ends)} periods" if len(ends) else "Ends: none"]
        if self.provenance is not None:
            notes.append(f"Data: {self.provenance.method.get('type', '')}")
            if (self.provenance.method or {}).get("coverage"):
                notes.append(f"Coverage: {self.provenance.method['coverage']}")
            notes.append(f"Parameters: {self.provenance.spec.get('parameters', '')}")
            if (self.provenance.method or {}).get("workers"):
                notes.append(f"Workers: {self.provenance.method['workers']}")
        missing = int(self.real.isna().sum())
        if missing:
            notes.append(f"No real-time estimate at {missing} ends (not yet published, or the method gives none at the end)")
        return Table(["statistic", "value", "definition"], rows, title=f"Real-time estimates: {self.name}", notes=notes)

    def compare(self, *others: RealTimeEstimates) -> Table:
        """The revision statistics of this and other studies side by side, a column per method."""
        bad = [type(o).__name__ for o in others if not isinstance(o, RealTimeEstimates)]
        if bad:
            raise SpecificationError(f"compare takes other real-time studies (RealTimeEstimates), not {', '.join(bad)}")
        studies = [self, *others]
        names, seen = [], {}
        for s in studies:  # two of the same method: numbered
            seen[s.name] = seen.get(s.name, 0) + 1
            names.append(s.name if seen[s.name] == 1 else f"{s.name} ({seen[s.name]})")
        frame = pd.concat([s.statistics().rename(n) for s, n in zip(studies, names)], axis=1)
        notes = [f"{n}: {s.variable}, ends {s.estimates.index[0]} to {s.estimates.index[-1]}" for s, n in zip(studies, names)
                 if len(s.estimates)]
        return Table.from_frame(frame, title="Real-time estimates compared", notes=notes)

    def plot(self) -> Any:
        """The real-time estimates against the final ones, by end period."""
        from .figures import Figure, Line, Panel, Rule

        real = self.real.astype(float)
        final = self.final.astype(float)
        return Figure((Panel((Line(final, "final"), Line(real, "real time", style="--"), Rule(0.0, style=":")),
                             ylabel=self.variable, xlabel="end period"),), title=f"{self.name}: real-time and final estimates")

    def plot_revisions(self) -> Any:
        """The revisions (final less real time) by end period."""
        from .figures import Bars, Figure, Panel, Rule

        return Figure((Panel((Bars(self.revisions.astype(float), "final less real time"), Rule(0.0)), ylabel="revision",
                             xlabel="end period"),), title=f"{self.name}: revisions")

    def __repr__(self) -> str:
        ends = self.estimates.index
        span = f"{ends[0]} to {ends[-1]}" if len(ends) else "no ends"
        return f"<RealTimeEstimates {self.name}: {len(ends)} ends, {span}>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


# ---------------------------------------------------------------------------------------------------------------------
# the verb


def _default_variable(method: Any, data: Dataset, variable: str | None) -> str:
    if variable:
        return str(variable)
    own = getattr(method, "series", None)  # an unobserved-components model names its series
    if isinstance(own, str) and own:
        return own
    numeric = [n for n in data.names if pd.api.types.is_numeric_dtype(data.frame[n])]
    return numeric[0] if len(numeric) == 1 else ""


def _data_type(vintaged: bool, coverage: _Coverage) -> str:
    """How the ends' data were made, in words, for the provenance (and so the report's appendix)."""
    if not vintaged:
        return "quasi-real time: the latest data cut at each end (data revisions left out)"
    if coverage.partial:
        return (f"partial real time: {coverage.text()}; the vintaged series from the data vintages published when each "
                "end's figures first came out, the others the latest data cut at the end (a later revision of theirs can enter)")
    return "real time: each end from the data vintages published when its figures first came out, cut at the end"


@maturity("beta")
@api("pymetrix:real_time")
def real_time(method: Any, data: Dataset, ends: Any, vintages: Any = None, reestimate: bool = False, workers: int = 1,
              variable: str | None = None, gap: str | None = None, label: str = "", fixed: Any = None,
              strict: bool = False) -> RealTimeEstimates:
    """Real-time and final estimates of the gap of ``method`` at each end period, with their revision statistics.

    ``method``: a trend-cycle filter (``HP``, ``Hamilton``, ``ChristianoFitzgerald``, ``MovingAverage``), an
    ``UnobservedComponents`` model or a fitted state-space model, or a model layer's template, fitted model or
    state-space system (``templates.mvf()``), or anything a plugin registered (``register_real_time``). ``data``: the
    latest data. ``ends``: the end periods, a pair ``(first, last)`` for every period between them, or a list.

    ``vintages``: a ``VintageTable`` (``read_vintages``), a list of them or a dict by series, for **real time**: at each
    end the vintaged series are as they stood the day that end's figures first came out (series derived from them are
    recomputed); without them, **quasi-real time**: the latest data cut at each end. ``reestimate``: estimate the
    parameters again at each end (default: held, as estimated on the full latest data or as given). ``workers``:
    processes to run the ends in. ``variable``: the series a filter or unobserved-components model decomposes (the
    data's only series, or the model's own, by default). ``gap``: the model variable or state that is the gap (default:
    ``y_gap`` for a model, ``cycle`` for a state-space model). ``label`` names the method in tables.

    ``fixed``: series (a name or a list) known in advance and never revised (a target, a dummy), which count as
    covered without a vintage table. Any other populated input of the method without vintages is the latest data cut
    at each end: the study is then labelled **partial real time**, with its coverage ("obs_l_gdp vintaged; obs_pi
    from latest data") in each row, the summary and the provenance. ``strict=True`` refuses such a study instead,
    naming the inputs that need vintages or ``fixed=``.

    Returns a ``RealTimeEstimates``: ``estimates`` by end period, ``statistics()`` (Orphanides and van Norden 2002),
    ``plot()``, ``plot_revisions()`` and ``compare(...)`` with other methods."""
    from ._capture import data_fingerprint
    from ._version import __version__
    from .metadata import Provenance
    from .vintages import as_tables

    index = _time_series(data, "a real-time study")
    tables = as_tables(vintages)
    unknown = [n for n in tables if n not in data.names]
    if unknown:
        raise SpecificationError(f"vintages are given for {', '.join(unknown)}, which are not in the data")
    for name, table in tables.items():
        if table.periods.freqstr != index.freqstr:
            raise RealTimeError(f"the vintages of {name} are by {table.periods.freqstr}, the data by {index.freqstr}")
    if int(workers) < 1:
        raise SpecificationError("workers: 1 or more")
    fixed_names = [fixed] if isinstance(fixed, str) else [str(n) for n in (fixed or ())]
    absent = [n for n in fixed_names if n not in data.names]
    if absent:
        raise SpecificationError(f"fixed names {', '.join(absent)}, which are not in the data")
    periods = _ends(ends, index)
    handler = real_time_method(method)
    if reestimate and not handler.reestimates:
        raise NotSupportedError(f"a {type(method).__name__} cannot be estimated again at each end ({handler.held}): "
                                "give the specification or template it came from, or reestimate=False")
    run = RealTimeRun(_default_variable(method, data, variable), str(gap or ""), bool(reestimate))
    coverage = _coverage(_inputs(handler, method, data, run), data, tables, fixed_names)
    if strict and coverage.partial:
        raise RealTimeError(f"strict: {', '.join(coverage.latest)} would come from the latest data, which a cut by period "
                            "cannot date (a later revision of an earlier period would enter); give a vintage table for "
                            "each (vintages=) or declare it known in advance (fixed=), or run with strict=False for a "
                            "study labelled partial real time")
    used_method, used_handler = method, handler
    if not reestimate and handler.hold is not None:  # parameters estimated once, on the full latest data, then held
        used_method = handler.hold(method, data, run)
        used_handler = real_time_method(used_method)
    final_path = used_handler.refilter(used_method, data, run)
    final_path = pd.Series(final_path.to_numpy(float), index=pd.PeriodIndex(final_path.index, freq=index.freqstr),
                           name=final_path.name or "final")
    texts = [str(p) for p in periods]
    rows, how = _run_ends(used_handler, used_method, data, tables, run, texts, int(workers))
    by_end = {r[0]: r for r in rows}
    frame = pd.DataFrame({"real time": [by_end[t][1] for t in texts],
                          "final": [float(final_path.get(p, math.nan)) for p in periods]},
                         index=pd.PeriodIndex(periods, name="end"))
    frame["revision"] = frame["final"] - frame["real time"]
    frame["observations"] = [by_end[t][4] for t in texts]
    if tables:
        frame["as of"] = [by_end[t][2] for t in texts]
        frame["vintages"] = [by_end[t][3] for t in texts]
        frame["coverage"] = ("partial: " if coverage.partial else "full: ") + coverage.text()
    if frame["real time"].isna().all():
        raise RealTimeError(f"{handler.name_of(method)} gives no estimate at the end of any sample (a two-sided band-pass "
                            "such as Baxter-King, or a centred moving average, loses its last periods; with vintages, "
                            "check that the end periods were published)")
    name = handler.name_of(method)
    what = run.gap or (str(final_path.name) if final_path.name and str(final_path.name) != run.variable else "")
    shown = what or (f"{run.variable} cycle" if run.variable else "gap")
    parameters = "estimated again at each end" if reestimate else handler.held
    prov = Provenance(
        data_vintages={n: data.variables[n].vintage for n in data.names if n in data.variables},
        spec={"method": name, "ends": [texts[0], texts[-1]], "end periods": len(texts), "gap": shown,
              **({"variable": run.variable} if run.variable else {}), "parameters": parameters, "reestimate": bool(reestimate),
              **({"inputs": coverage.record()} if tables or fixed_names else {}), **({"strict": True} if strict else {}),
              **({"vintages": {n: [str(t.vintage_dates[0].date()), str(t.vintage_dates[-1].date()), len(t.vintage_dates)]
                               for n, t in tables.items() if t.vintage_dates}} if tables else {})},
        method={"type": _data_type(bool(tables), coverage),
                **({"coverage": coverage.text()} if tables else {}),
                "final": "the method on the full latest data", "statistics": "Orphanides and van Norden (2002)",
                **({"workers": how} if how else {})},
        sample=(texts[0], texts[-1]), nobs=int(frame["revision"].notna().sum()), dropped=int(frame["revision"].isna().sum()),
        package_version=__version__, data_fingerprint=data_fingerprint(data, [run.variable] if run.variable in data.names else None) or "")
    return RealTimeEstimates(frame, final_path, name, shown, str(label or ""), prov)
