"""Nowcasting tools: what was known when (the ragged edge), and the standard ways of handling it.

    monthly = Dataset.example("sample_monthly")      # each series knows its publication lag (Variable.release_lag)
    monthly.ragged_edge()                            # last observation of each series, and when it was published
    known = monthly.as_of("2025-02-15")              # what was known on that day: later values removed
    fill_edge(known, lags=2)                         # missing months at the end forecast by an AR model (bridge style)
    realign(known)                                   # each series shifted so its last value is in the same period

Data published with different delays end in different periods: a survey for last month is out, industrial
production only for the month before. ``as_of`` rebuilds that ragged edge for any day from the publication lags, so
a nowcast can be made (and checked) with only what was known then. Three ways of dealing with it: leave the gaps for
a model that handles missing values (a factor model, by the Kalman filter); fill them with forecasts from a small
autoregression of each series (what bridge equations do); or realign each series so its latest value is treated
as current (vertical realignment, Altissimo et al. 2010). Values are not revised here: ``as_of`` removes what was
not yet published, it does not restore earlier vintages (``Variable.vintage`` and ALFRED data do that).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, ClassVar

import numpy as np
import pandas as pd

from ._api import api, renamed_arguments, renamed_call
from ._maturity import maturity
from ._calendar import put_on_calendar
from .results import BackendResult, deprecated_alias
from .adapters import statsmodels as statsmodels_adapter
from .adapters.base import AdapterSpec, BackendOptions, check_backend_options, with_backend
from .data.sample import active_frame, history_frame  # noqa: F401  (the mixed-frequency estimators import them from here)
from .errors import NotFoundError, SpecificationError
from .forms import Widget
from .output import Table
from ._positional import positional

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["UPDATE_POLICIES", "Bridge", "DynamicFactor", "FillModel", "FittedBridge", "FittedDynamicFactor", "News", "NowcastDensity", "as_of", "combine",
           "cross_edge_fills", "fill_edge", "fill_edge_cross", "parameter_fingerprint", "ragged_edge", "realign", "transformation_fingerprint",
           "transformations_of"]


MASK_COLUMN = "masked_period"  # the indicator a bridge equation's mask adds to its quarterly data (where: masked_period == 0)

# How a fitted nowcasting model meets newer data (``update``, ``nowcast_refresh(update_policy=)``): re-estimated on
# them, or its estimated parameters held as they are. Each fitted model lists those it supports (``update_policies``).
UPDATE_POLICIES = {"refit": "re-estimated on the data as known on the day",
                   "frozen": "the estimated parameters held fixed; only the data (and the state) change"}


def parameter_fingerprint(params: Any) -> str:
    """A short hash of a fit's estimated parameters, by name and value: equal when the parameters are (``fingerprint``)."""
    from ._capture import fingerprint

    if hasattr(params, "as_dict"):
        params = params.as_dict()
    series = pd.Series(params, dtype=float) if not isinstance(params, pd.Series) else params.astype(float)
    return fingerprint(series.rename("parameter"))


def _how_made(variable: Any) -> str:
    """How a series was made from what was read: its recipe (``derive``), its transformation code (``apply_tcodes``),
    or "as read"."""
    recipe = getattr(variable, "recipe", None)
    if recipe is not None:
        return str(recipe.describe()) if hasattr(recipe, "describe") else repr(recipe)
    extra = dict(getattr(variable, "extra", None) or {})
    if "tcode" in extra:
        return f"tcode {extra['tcode']}" + (f", scale {float(extra['scale']):g}" if "scale" in extra else "")
    return "as read"


@maturity("beta")
def transformations_of(names: Sequence[str], *datasets: Any) -> dict[str, str]:
    """How each of ``names`` was made, from the first of ``datasets`` that has it: ``{series: recipe}``, sorted by name."""
    out = {}
    for name in names:
        variable = next((d.variables.get(name) for d in datasets if d is not None and name in d.names), None)
        out[str(name)] = _how_made(variable)
    return dict(sorted(out.items()))


@maturity("beta")
def transformation_fingerprint(transformations: Mapping[str, Any]) -> str:
    """A short hash of how each series was transformed (``{series: how}``, as ``transformations_of`` records it): equal
    when the records are, whatever their order."""
    import hashlib
    import json

    text = json.dumps({str(k): v for k, v in transformations.items()}, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _named(formula: str, names: Sequence[str]) -> list[str]:
    """The series of ``names`` that ``formula`` names."""
    import re

    return [n for n in names if re.search(rf"(?<![\w.]){re.escape(n)}(?![\w(])", formula)]


def updated_data(low: Dataset | None, high: Dataset, day: Any) -> tuple[Dataset | None, Dataset]:
    """``low`` and ``high`` as known on ``day`` (``Dataset.as_of``, each series' release lag); as given when ``day`` is None."""
    if day is None:
        return low, high
    return (low.as_of(day) if low is not None else None), high.as_of(day)


def _day(when: Any) -> pd.Timestamp:
    return pd.Timestamp(when if not isinstance(when, date) else when.isoformat()).normalize()


def _published(index: pd.PeriodIndex, lag: int) -> pd.DatetimeIndex:
    """The day each period's value is published: the period's last day plus the lag."""
    return index.to_timestamp(how="end").normalize() + pd.Timedelta(days=int(lag))


def _lags(data: Dataset, lags: Mapping[str, int] | None) -> dict[str, int]:
    out = {}
    for name in data.names:
        given = (lags or {}).get(name)
        known = data.variables[name].release_lag if name in data.variables else None
        out[name] = int(given if given is not None else (known if known is not None else 0))
    return out


def _time_index(data: Dataset) -> pd.PeriodIndex:
    index = data.frame.index
    if not isinstance(index, pd.PeriodIndex):
        raise SpecificationError("ragged-edge tools need a time series with a period index (one series per column)")
    return index


def as_of(data: Dataset, when: Any, lags: Mapping[str, int] | None = None, calendar: Any = None) -> Dataset:
    """The data as known on ``when``: values published later (period end plus ``release_lag`` days) removed.
    ``lags`` overrides series' publication lags; series without one count as published when the period ends.

    ``calendar``, a ``ReleaseCalendar``, gives the actual release dates instead: a value is known from the day the
    calendar says it was published. Series and periods the calendar does not list keep the lag rule.

    A series made from others (``with_series`` or ``derive``) is out, in each period, on the latest release day of
    the figures it is made from, each term with the period it names (``x[+1]`` in November waits for December's x,
    ``x[-1]`` in February only for January's; their days resolved first, calendar dates and lag fallbacks alike),
    unless it has its
    own: a later own lag or calendar date then counts. An earlier one counts only for a series with fixed values
    (``with_series``): it is taken as released separately, as an aggregate published before its components, and
    shown from its own day. A ``derive`` series is recomputed from what was known, so it can never be known before
    its inputs; to model a separately released figure, keep it as data (or ``freeze`` it) and give it its own lag
    or calendar dates. A fixed series whose recipe is not a formula (a frozen filter or adjustment, user code) cannot
    say which periods it read: without its own lag or calendar dates it is withheld until every figure of the series
    it names is out, with the reason in its variable's ``extra["as_of"]``.
    ``pymetrix.release_calendar.release_days`` gives every series' days.

    Series kept up to date (``derive``, a seasonal adjustment or filter with Keep updated) are recomputed from the
    masked inputs in dependency order, each masked by its own release day before the series made from it are
    computed (``b = a + 1`` never shows a value of ``a`` not yet out), so an adjusted or filtered value uses only
    what was known on ``when``: adjusting the full series
    and then masking would let later data revise earlier adjusted values. One that cannot be computed from what
    was known (too short a sample) is left empty, with the reason in its variable's ``extra["as_of"]``. A frozen
    adjusted series (no recipe) cannot be recomputed: apply the as-of date to the raw data before adjusting, or
    use the historical vintage that was published."""
    return _as_of(data, when, lags, calendar, None)


def _release_days(data: Dataset, lags: Mapping[str, int] | None, calendar: Any) -> tuple[dict[str, Any], dict[str, str]]:
    """``release_days`` of ``data`` and the reasons it gives for series it cannot date (see ``as_of``): what ``as_of``
    needs from the data whatever the day, so that a run over many days (a backtest) can work it out once."""
    from .release_calendar import release_days

    undated: dict[str, str] = {}
    return release_days(data, lags, calendar, undated), undated


def _as_of(data: Dataset, when: Any, lags: Mapping[str, int] | None, calendar: Any,
           days: tuple[dict[str, Any], dict[str, str]] | None) -> Dataset:
    """``as_of``, with ``days`` the data's ``_release_days`` when they are known already (None: worked out here)."""
    _time_index(data)
    day = _day(when)
    frame = data.frame.copy()
    lag_of = _lags(data, lags)
    hidden: dict[str, np.ndarray] = {}
    dated: dict[str, tuple[pd.DatetimeIndex, np.ndarray, int]] = {}  # each series' release days, which the calendar gave, its lag
    released, undated = days if days is not None else _release_days(data, lags, calendar)  # undated: fixed series that
    variables = dict(data.variables)  # do not say which periods they read: withheld, and why
    for name, (published, from_calendar, _) in released.items():
        dated[name] = (published, from_calendar, lag_of[name])
        hidden[name] = np.asarray(published > day)
        if name in undated and (hidden[name] & frame[name].notna().to_numpy()).any():
            variables[name] = replace(variables[name], extra={**variables[name].extra, "as_of": undated[name]})
    masked = [name for name, h in hidden.items() if h.any()]
    if masked:  # every series' values published after the day, removed at once
        frame[masked] = frame[masked].mask(np.column_stack([hidden[name] for name in masked]))
    from .data import Dataset

    out = Dataset(frame, data.axes, variables, data.flags, data.meta)
    if data.derived:
        out = _recompute_known(out, hidden, day)
    return _with_cutoff(out, data, day, dated, calendar, lags)


MASKED = "masked"  # a dataset's vintage request (meta.vintage) policy when ``as_of`` cut it to a day by masking


def _with_cutoff(out: Dataset, data: Dataset, day: pd.Timestamp, dated: Mapping[str, tuple[pd.DatetimeIndex, np.ndarray, int]],
                 calendar: Any, lags: Mapping[str, int] | None) -> Dataset:
    """``out`` with its cut-off recorded. ``meta.vintage`` says it is ``data`` as known on ``day``, values published
    later masked (not a historical vintage: later revisions of what was published stay), and where the release
    dates came from; ``meta.extra["as_of"]`` keeps the day each series' last value came out, for ``ragged_edge``."""
    from .data import Dataset

    index = _time_index(out)
    request: dict[str, Any] = {"policy": MASKED, "date": str(day.date()),
                               "release_dates": "release calendar" if calendar is not None else "publication lags"}
    if calendar is not None:
        request["calendar"] = calendar.source or "table"
    if lags:
        request["lags"] = {str(k): int(v) for k, v in lags.items() if v is not None}
    if data.meta.vintage:
        request["from"] = dict(data.meta.vintage)
    last: dict[str, list[str]] = {}
    for name, (published, from_calendar, lag) in dated.items():
        valid = out.frame[name].notna().to_numpy()
        if valid.any():
            i = int(np.flatnonzero(valid)[-1])
            last[name] = [str(index[i]), str(published[i].date()), "calendar" if from_calendar[i] else "lag"]
    extra = {**dict(out.meta.extra or {}), "as_of": {"date": str(day.date()), "last_published": last}}
    return Dataset(out.frame, out.axes, out.variables, out.flags, replace(out.meta, vintage=request, extra=extra))


def data_request(*datasets: Any) -> dict[str, Any] | None:
    """Which data a result was made from (for its provenance's ``vintage_request``): the first of ``datasets`` cut to
    a day (masked by ``as_of``, or a historical vintage), else the first one's request."""
    requests = [dict(d.meta.vintage) for d in datasets if d is not None and getattr(getattr(d, "meta", None), "vintage", None)]
    return next((r for r in requests if r.get("policy") in (MASKED, "as_of")), requests[0] if requests else None)


def indicator_sample(high: Dataset, freq: str) -> tuple[Dataset, Any]:
    """The indicators as an equation on their ``freq`` aggregates may read them under the indicators' own active
    sample, and the low-frequency periods it allows (a ``Sample``; None without an active sample).

    Months after the sample's end, or left out between its first and last month, are blanked, so a quarter that
    needs one has no aggregate and no figure after the cut-off can enter; months before the sample's start are kept,
    as lag history, the same as the quarterly sample keeps earlier quarters for lags. The periods allowed are those
    whose months all lie from the sample's first month to its last, so a quarter wholly or partly before the start is
    not estimated on."""
    from .data import Dataset, Sample

    if high.meta.sample is None:
        return high, None
    mask = np.asarray(high.sample_mask(), dtype=bool)
    if not mask.any():
        raise SpecificationError(f"the indicators' active sample {high.sample} selects no rows")
    first, last = np.flatnonzero(mask)[[0, -1]]
    blank = ~mask
    blank[:first] = False  # lag history before the start
    frame = high.frame.copy()
    frame.loc[blank] = np.nan
    index = pd.PeriodIndex(high.frame.index)
    start, end = index[first], index[last]
    q0, q1 = start.asfreq(freq), end.asfreq(freq)
    if q0.start_time < start.start_time:
        q0 += 1
    if q1.end_time > end.end_time:
        q1 -= 1
    if q1 < q0:
        raise SpecificationError(f"the indicators' active sample {high.sample} covers no whole {freq} period")
    out = Dataset(frame, high.axes, high.variables, high.flags, replace(high.meta, sample=None))
    return out, Sample(start=str(q0), end=str(q1))


def cutoff_text(request: Any, day: bool = True) -> str | None:
    """The cut-off of a vintage request in words, None when the data were not cut to a day: "Data as known on
    2025-02-15: unpublished observations masked (release dates from the release calendar, else publication lags);
    later revisions kept, not a historical vintage", or "Data as published on 2025-02-15: historical vintage".
    ``day=False``: the part after the colon only."""
    if not isinstance(request, Mapping):
        return None
    policy = request.get("policy")
    if policy == "as_of":
        how = "historical vintage" + (f" from {Path(str(request['file'])).name}" if request.get("file") else "")
        return f"Data as published on {request.get('date', '?')}: {how}" if day else how
    if policy != MASKED:
        return None
    if request.get("release_dates") == "release calendar":
        source = request.get("calendar")
        by = "the release calendar" + (f" ({source})" if source and source != "table" else "") + ", else publication lags"
    else:
        by = "publication lags: each period's end plus the series' lag, an estimate"
    base = request.get("from") if isinstance(request.get("from"), Mapping) else {}
    of = f" in the vintage published on {base.get('date', '?')}" if base.get("policy") == "as_of" else ""
    how = f"unpublished observations masked{of} (release dates from {by}); later revisions kept, not a historical vintage"
    return f"Data as known on {request.get('date', '?')}: {how}" if day else how


def _recompute_known(data: Dataset, hidden: Mapping[str, np.ndarray], day: pd.Timestamp) -> Dataset:
    """Recompute the kept-up-to-date series of a snapshot from its masked inputs, in dependency order, hiding what each
    would itself not yet have published before the series made from it are computed (so ``b = a + 1`` never shows a
    value of ``a`` that was not out). One that cannot be computed from what was known is left empty, with the reason."""
    from .data import Dataset
    from .data.dataset import _latest_vintage
    from .data.derived import order
    from .errors import PyMetrixError

    recipes = data.derived
    current = data
    for name in order(recipes, data):
        frame, variables = current.frame.copy(), dict(current.variables)
        recipe, extra = recipes[name], dict(variables[name].extra)
        extra.pop("as_of", None)
        try:
            if hasattr(recipe, "compute_noted"):
                values, extra = recipe.compute_noted(current, extra)
            else:
                values = recipe.compute(current)
            frame[name] = values.reindex(frame.index).to_numpy()
        except (PyMetrixError, ValueError) as exc:  # one series cannot be computed from the snapshot: the others still can
            frame[name] = np.nan
            extra["as_of"] = f"not computed from the data known on {day.date()}: {exc}"
        if name in hidden:
            frame.loc[hidden[name], name] = np.nan
        variables[name] = replace(variables[name], vintage=_latest_vintage(variables, recipe.inputs(current)), extra=extra)
        current = Dataset(frame, current.axes, variables, current.flags, current.meta)
    return current


def ragged_edge(data: Dataset, when: Any = None, lags: Mapping[str, int] | None = None, calendar: Any = None) -> Table:
    """Each series' last observation, its publication lag and the day that value was published; with ``when``,
    also how many periods it is behind the latest period known on that day.

    The day comes from ``calendar`` (a ``ReleaseCalendar``) where it lists the figure, else from the calendar that
    ``as_of`` masked the data with (kept in ``meta.extra["as_of"]``); otherwise it is estimated as the period's end
    plus the publication lag. The column "release date from" says which."""
    index = _time_index(data)
    lag_of = _lags(data, lags)
    if calendar is not None:
        calendar = calendar.for_data(data, lags)
    kept = ((data.meta.extra or {}).get("as_of") or {}).get("last_published") or {}
    rows, last = [], {}
    estimated, by_lags = False, None
    for name in data.names:
        values = data.frame[name]
        valid = values.notna().to_numpy()
        if not valid.any():
            rows.append([name, "", lag_of[name], "", "", ""])
            continue
        period = index[np.flatnonzero(valid)[-1]]
        last[name] = period
        day = calendar.release_date(name, period) if calendar is not None else pd.NaT
        source = "release calendar"
        if pd.isna(day) and calendar is None and name in kept and kept[name][0] == str(period) and kept[name][2] == "calendar":
            day = pd.Timestamp(kept[name][1])
        if pd.isna(day):
            source, estimated = f"estimated: period end + {lag_of[name]} days", True
            var = data.variables.get(name)
            if (lags or {}).get(name) is None and var is not None and var.release_lag is None and var.derived_from:
                if by_lags is None:  # a series made from others is out when the last of them is (ReleaseCalendar.for_data)
                    from .release_calendar import ReleaseCalendar

                    by_lags = ReleaseCalendar.from_lags(data, lags=lags).for_data(data, lags)
                day = by_lags.release_date(name, period)
                if not pd.isna(day):
                    source = "estimated: with the series it is made from"
            if pd.isna(day):
                day = _published(pd.PeriodIndex([period]), lag_of[name])[0]
        rows.append([name, str(period), lag_of[name], str(pd.Timestamp(day).date()), "", source])
    if last:
        latest = max(last.values())
        for row in rows:
            if row[1]:
                row[4] = (latest - pd.Period(row[1], freq=index.freq)).n
    title = "Ragged edge" + (f" on {_day(when).date()}" if when is not None else "")
    notes = ["periods behind: how far each series ends before the latest one"]
    if estimated:
        notes.append("published: an estimate (the period's end plus the release lag) where no release calendar gives the day")
    cut = cutoff_text(data.meta.vintage)
    if cut:
        notes.append(cut)
    return Table(["last observation", "release lag (days)", "published", "periods behind", "release date from"], [r[1:] for r in rows],
                 index=[r[0] for r in rows], index_name="series", title=title, notes=notes)


def _ar_coefficients(y: np.ndarray, lags: int, name: str) -> tuple[np.ndarray, np.ndarray]:
    """An AR(``lags``) with a constant by least squares on ``y``: its coefficients (constant first) and residuals."""
    if len(y) <= lags + 2:
        raise SpecificationError(f"{name}: too few observations for an AR({lags})")
    X = np.column_stack([np.ones(len(y) - lags)] + [y[lags - k - 1:len(y) - k - 1] for k in range(lags)])
    beta, *_ = np.linalg.lstsq(X, y[lags:], rcond=None)
    return beta, y[lags:] - X @ beta


def fill_edge(data: Dataset, lags: int = 2, through: Any = None, names: Any = None, fixed: FillModel | None = None) -> Dataset:
    """Missing values at the end of each series forecast by an autoregression with ``lags`` lags (and a constant),
    estimated on the series' own history, up to ``through`` (default: the last period of any series). The way
    bridge equations complete the current quarter's months. ``fixed``, a ``FillModel``: its coefficients for the
    series it has (held, not re-estimated); the others are estimated as usual."""
    index = _time_index(data)
    end = pd.Period(str(through), freq=index.freq) if through is not None else index[-1]
    frame = data.frame.reindex(pd.period_range(index[0], max(end, index[-1]), freq=index.freq, name=index.name))
    for name in list(names) if names is not None else data.names:
        series = frame[name]
        known = series.dropna()
        if known.empty or known.index[-1] >= end:
            continue
        y = known.to_numpy(float)
        if fixed is not None and name in fixed.ar:
            beta = fixed.ar[name][0]
            if len(y) < lags:
                raise SpecificationError(f"{name}: fewer than {lags} observations to start the AR({lags}) from")
        else:
            beta = _ar_coefficients(y, lags, name)[0]
        history = list(y[-lags:])
        for period in pd.period_range(known.index[-1] + 1, end, freq=index.freq):
            value = beta[0] + sum(beta[k + 1] * history[-k - 1] for k in range(lags))
            frame.loc[period, name] = value
            history.append(value)
    from .data import Dataset

    return Dataset(frame, data.axes, data.variables, None, data.meta)


def _fill_errors(data: Dataset, lags: int, through: pd.Period, names: Sequence[str],
                 fixed: FillModel | None = None) -> tuple[list[tuple[str, pd.Period]], np.ndarray]:
    """The values ``fill_edge`` forecasts for ``names`` (series, period) and the covariance of their forecast errors.

    Each series' AR(``lags``) as ``fill_edge`` estimates it; an h-step error is the sum of the shocks since the series'
    last observation through the AR's moving-average weights. Shocks of different series in the same period are
    correlated as their residuals are over the months both have (uncorrelated if fewer than ten). The AR coefficients
    are taken as known. ``fixed``: a ``FillModel``'s coefficients, residual variances and correlations instead, for
    the series it has."""
    frame = data.frame
    info = {}
    for name in names:
        known = frame[name].dropna()
        if known.empty or known.index[-1] >= through:
            continue
        y = known.to_numpy(float)
        if fixed is not None and name in fixed.ar:
            beta, s2 = fixed.ar[name]
            resid_series = None
        else:
            beta, resid = _ar_coefficients(y, lags, name)
            s2 = float(resid @ resid / max(len(resid) - lags - 1, 1))
            resid_series = pd.Series(resid, index=known.index[lags:])
        steps = (through - known.index[-1]).n
        psi = np.zeros(steps)
        psi[0] = 1.0
        for j in range(1, steps):
            psi[j] = sum(beta[k + 1] * psi[j - k - 1] for k in range(min(j, lags)))
        info[name] = (known.index[-1], steps, psi, resid_series, float(s2))
    shock = {}
    for a in info:
        for b in info:
            if a == b:
                shock[a, b] = info[a][4]
                continue
            if info[a][3] is None or info[b][3] is None:  # a held fill model: its correlations as estimated
                corr = float(fixed.corr.get((a, b), fixed.corr.get((b, a), 0.0))) if fixed is not None else 0.0
                shock[a, b] = corr * np.sqrt(info[a][4] * info[b][4])
                continue
            corr = _residual_corr(info[a][3], info[b][3])
            shock[a, b] = corr * np.sqrt(info[a][4] * info[b][4])
    cells = [(name, last + i) for name, (last, steps, *_) in info.items() for i in range(1, steps + 1)]
    cov = np.zeros((len(cells), len(cells)))
    for i, (a, t) in enumerate(cells):
        for j, (b, u) in enumerate(cells):
            if j < i:
                continue
            first = max(info[a][0], info[b][0])  # shocks after both series' last observations
            total = sum(info[a][2][(t - d).n] * info[b][2][(u - d).n] for d in pd.period_range(first + 1, min(t, u), freq=t.freq))
            cov[i, j] = cov[j, i] = shock[a, b] * total
    return cells, cov


def _var_estimate(frame: pd.DataFrame, names: Sequence[str], lags: int, edge: pd.Period) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The VAR(``lags``) with a constant by least squares on the latest unbroken stretch of months up to ``edge`` where
    every series has a value: its coefficients (constant first; k x 1 + k lags), the residuals' covariance, and that
    stretch (months by series)."""
    block = frame.loc[:edge, list(names)]
    full = block.notna().all(axis=1).to_numpy()
    start = len(full) - int(np.argmin(full[::-1])) if not full.all() else 0  # the latest unbroken stretch ending at the edge
    y = block.iloc[start:].to_numpy(float)
    k, n = len(names), len(y)
    if n - lags <= k * lags + 1 + 2:
        raise SpecificationError(f"too few months in which {', '.join(names)} all have values for a VAR({lags}) ({n})")
    X = np.column_stack([np.ones(n - lags)] + [y[lags - j - 1:n - j - 1] for j in range(lags)])
    beta, *_ = np.linalg.lstsq(X, y[lags:], rcond=None)
    resid = y[lags:] - X @ beta
    sigma = resid.T @ resid / max(n - lags - X.shape[1], 1)
    return beta, sigma, y


def _var_edge(data: Dataset, lags: int, through: pd.Period, names: Sequence[str],
              fixed: FillModel | None = None) -> tuple[pd.DataFrame, list[tuple[str, pd.Period]], np.ndarray]:
    """The missing values at the end of ``names`` through ``through`` from a VAR(``lags``) of the series together, and
    the covariance of their errors (as ``_fill_errors``): the expected value of each missing month given the history
    to the last month every series has (the balanced edge) and every figure published after it, the VAR's
    parameters taken as known.

    The VAR, with a constant, is estimated by least squares on the months up to the balanced edge where every series
    has a value (the latest unbroken stretch). Its forecasts of every month after the edge through ``through``, and
    their error covariance (the moving-average weights and the residuals' covariance), make a joint normal; the
    figures already published after the edge (the ragged edge) are conditioned on, so a series' newer figures move
    the forecasts of the others' missing months, for the same month and earlier ones. Returns the frame with those
    months filled, the missing cells (series, period) and their conditional covariance. ``fixed``: a ``FillModel``'s VAR
    coefficients and residual covariance, held (the history still starts from the data's balanced edge)."""
    frame = data.frame
    names = list(names)
    ends = {n: frame[n].last_valid_index() for n in names}
    if any(e is None for e in ends.values()):
        raise SpecificationError(f"no values for {', '.join(n for n, e in ends.items() if e is None)}")
    edge = min(ends.values())
    out = frame.reindex(pd.period_range(frame.index[0], max(through, frame.index[-1]), freq=frame.index.freq, name=frame.index.name))
    if edge >= through:
        return out, [], np.zeros((0, 0))
    k = len(names)
    if fixed is not None and fixed.var_beta is not None:
        if list(fixed.names) != names:
            raise SpecificationError(f"the held VAR is of {', '.join(fixed.names)}, not {', '.join(names)}")
        beta, sigma = fixed.var_beta, fixed.var_sigma
        y = frame.loc[:edge, names].iloc[-lags:].to_numpy(float)
        if len(y) < lags or not np.isfinite(y).all():
            raise SpecificationError(f"the {lags} months up to {edge} need values of {', '.join(names)} to start the VAR from")
    else:
        beta, sigma, y = _var_estimate(frame, names, lags, edge)
    coefs = [beta[1 + j * k:1 + (j + 1) * k].T for j in range(lags)]  # A_j: y_t = c + sum A_j y_{t-j}
    steps = (through - edge).n
    history = [row for row in y[-lags:]]
    means = []
    for _ in range(steps):
        value = beta[0] + sum(coefs[j] @ history[-j - 1] for j in range(lags))
        means.append(value)
        history.append(value)
    psi = [np.eye(k)]
    for h in range(1, steps):
        psi.append(sum(coefs[j] @ psi[h - j - 1] for j in range(min(h, lags))))
    periods = list(pd.period_range(edge + 1, through, freq=frame.index.freq))
    cells = [(name, period) for period in periods for name in names]
    mean = np.array([means[h][i] for h in range(steps) for i in range(k)])
    cov = np.zeros((steps * k, steps * k))
    for h in range(steps):
        for g in range(h, steps):
            block_hg = sum(psi[h - d] @ sigma @ psi[g - d].T for d in range(h + 1))
            cov[h * k:(h + 1) * k, g * k:(g + 1) * k] = block_hg
            cov[g * k:(g + 1) * k, h * k:(h + 1) * k] = block_hg.T
    known = np.array([period in out.index and pd.notna(out.at[period, name]) for name, period in cells])
    miss = ~known
    filled_mean, filled_cov = mean[miss], cov[np.ix_(miss, miss)]
    if known.any():
        observed = np.array([out.at[period, name] for (name, period), o in zip(cells, known) if o], dtype=float)
        gain = cov[np.ix_(miss, known)] @ np.linalg.pinv(cov[np.ix_(known, known)])
        filled_mean = filled_mean + gain @ (observed - mean[known])
        filled_cov = filled_cov - gain @ cov[np.ix_(known, miss)]
    missing = [c for c, m in zip(cells, miss) if m]
    for (name, period), value in zip(missing, filled_mean):
        out.loc[period, name] = value
    return out, missing, (filled_cov + filled_cov.T) / 2


FILLS = ("ar", "var")  # how a bridge equation forecasts the missing months


def fill_edge_var(data: Dataset, lags: int = 2, through: Any = None, names: Any = None, fixed: FillModel | None = None) -> Dataset:
    """Missing values at the end of ``names`` (default: every series) forecast by a VAR(``lags``) of those series
    together, given every figure already published (see ``_var_edge``): unlike ``fill_edge``'s autoregressions, one
    series' newer figures move the others' forecasts. Series not in ``names`` are completed by ``fill_edge``.
    ``fixed``: a ``FillModel``'s VAR, held instead of estimated."""
    index = _time_index(data)
    end = pd.Period(str(through), freq=index.freq) if through is not None else index[-1]
    names = list(names) if names is not None else list(data.names)
    frame, _, _ = _var_edge(data, lags, end, names, fixed)
    from .data import Dataset

    filled = Dataset(frame, data.axes, data.variables, None, data.meta)
    others = [n for n in data.names if n not in names]
    return fill_edge(filled, lags, through=end, names=others) if others else filled


def _residual_corr(a: pd.Series, b: pd.Series) -> float:
    """The correlation of two series' AR residuals over the months both have (0 with fewer than ten)."""
    both = pd.concat([a, b], axis=1, join="inner")
    return float(np.corrcoef(both.to_numpy().T)[0, 1]) if len(both) >= 10 else 0.0


@dataclass(frozen=True, eq=False)
class FillModel:
    """The models that forecast a bridge equation's missing months, as estimated with its fit, so a frozen update
    (``FittedBridge.update``) holds them: each indicator's AR coefficients (constant first) and residual variance, and
    the residuals' correlations (``kind="ar"``), or the VAR's coefficients and residual covariance (``"var"``).
    ``sample`` is each series' (or the VAR's) estimation span."""

    kind: str
    lags: int
    names: tuple[str, ...]
    ar: dict[str, tuple[np.ndarray, float]] = field(default_factory=dict)
    corr: dict[tuple[str, str], float] = field(default_factory=dict)
    var_beta: np.ndarray | None = None
    var_sigma: np.ndarray | None = None
    sample: dict[str, tuple[str, str]] = field(default_factory=dict)

    @classmethod
    def estimate(cls, high: Dataset, kind: str, lags: int, names: Sequence[str]) -> FillModel:
        """The fill models of ``names`` estimated on ``high`` as the nowcasts estimate them (every figure each series has)."""
        frame = high.frame
        names = tuple(names)
        if kind == "var":
            ends = {n: frame[n].last_valid_index() for n in names}
            if any(e is None for e in ends.values()):
                raise SpecificationError(f"no values for {', '.join(n for n, e in ends.items() if e is None)}")
            edge = min(ends.values())
            beta, sigma, y = _var_estimate(frame, names, lags, edge)
            first = edge - (len(y) - 1)
            return cls("var", lags, names, var_beta=beta, var_sigma=sigma, sample={"VAR": (str(first), str(edge))})
        ar, resid, sample = {}, {}, {}
        for name in names:
            known = frame[name].dropna()
            beta, r = _ar_coefficients(known.to_numpy(float), lags, name)
            ar[name] = (beta, float(r @ r / max(len(r) - lags - 1, 1)))
            resid[name] = pd.Series(r, index=known.index[lags:])
            sample[name] = (str(known.index[0]), str(known.index[-1]))
        corr = {(a, b): _residual_corr(resid[a], resid[b]) for i, a in enumerate(names) for b in names[i + 1:]}
        return cls("ar", lags, names, ar, corr, sample=sample)

    def params(self) -> pd.Series:
        """Every coefficient by name, for the fingerprint."""
        out: dict[str, float] = {}
        if self.kind == "var":
            for i, n in enumerate(self.names):
                for j, v in enumerate(np.asarray(self.var_beta)[:, i]):
                    out[f"fill VAR {n}[{j}]"] = float(v)
                for m, v in zip(self.names, np.asarray(self.var_sigma)[i]):
                    out[f"fill VAR cov {n},{m}"] = float(v)
        for n, (beta, s2) in self.ar.items():
            out.update({f"fill AR {n}[{j}]": float(v) for j, v in enumerate(beta)})
            out[f"fill AR {n} variance"] = s2
        out.update({f"fill AR corr {a},{b}": v for (a, b), v in self.corr.items()})
        return pd.Series(out, dtype=float)


def cross_edge_fills(data: Dataset, through: Any = None, names: Any = None, regressors: Any = None, clip: bool = True,
                     min_df: int = 5) -> pd.DataFrame:
    """How ``fill_edge_cross`` fills each missing value at the end of ``names`` (default: every series), period by
    period up to ``through`` (default: the last period of any series): one row per cell, with the value, how it was
    made (``"regression"``, ``"regression, clipped"`` or ``"last value"``), the regressors used and the rows of the
    regression.

    In each period after a series' last observation, the series is regressed (least squares, with a constant) on the
    ``regressors`` (default: every other series) that have a published value in that period, over the earlier periods
    where it and all of them have values; the fit at that period's published values is the fill. Only published
    figures are regressors, never another series' fill. With ``clip``, the fill is kept within the range of the
    series in those rows. With no regressor published in the period, or fewer rows than regressors + 1 + ``min_df``,
    the series' last published value is carried forward (not an earlier fill). This is IMFNow's imputation of the nowcast row (Abdel-Latif,
    Centorrino and Dovi 2026), at any frequency."""
    index = _time_index(data)
    end = pd.Period(str(through), freq=index.freq) if through is not None else index[-1]
    frame = data.frame.reindex(pd.period_range(index[0], max(end, index[-1]), freq=index.freq, name=index.name))
    names = list(names) if names is not None else list(data.names)
    pool = list(regressors) if regressors is not None else list(data.names)
    unknown = [n for n in [*names, *pool] if n not in data.names]
    if unknown:
        raise SpecificationError(f"no series {', '.join(map(repr, dict.fromkeys(unknown)))} in the data")
    if isinstance(min_df, bool) or int(min_df) != min_df or int(min_df) < 1:
        raise SpecificationError(f"min_df is a whole number, at least 1; not {min_df!r}")
    published = frame.notna()
    rows = []
    for name in names:
        last = frame[name].last_valid_index()
        if last is None or last >= end:
            continue
        y_all = frame[name]
        for period in pd.period_range(last + 1, end, freq=index.freq):
            used = [p for p in pool if p != name and published.at[period, p]]
            value, how, n = float(y_all.loc[last]), "last value", 0
            if used:
                block = frame.loc[:last, [name, *used]].dropna()
                n = len(block)
                if n >= len(used) + 1 + int(min_df):
                    X = np.column_stack([np.ones(n), block[used].to_numpy(float)])
                    y = block[name].to_numpy(float)
                    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
                    value = float(beta[0] + frame.loc[period, used].to_numpy(float) @ beta[1:])
                    how = "regression"
                    if clip and not y.min() <= value <= y.max():
                        value, how = float(np.clip(value, y.min(), y.max())), "regression, clipped"
                else:
                    n = 0
            rows.append({"series": name, "period": period, "value": value, "how": how,
                         "regressors": ", ".join(used) if how != "last value" else "", "rows": n})
    return pd.DataFrame(rows, columns=["series", "period", "value", "how", "regressors", "rows"])


def fill_edge_cross(data: Dataset, through: Any = None, names: Any = None, regressors: Any = None, clip: bool = True,
                    min_df: int = 5) -> Dataset:
    """Missing values at the end of ``names`` (default: every series) filled from the other series published in the
    same period, up to ``through``: each a least-squares fit on the ``regressors`` published then, clipped to the
    series' range, or the last value where no fit can be made. ``cross_edge_fills`` says how each cell was filled."""
    index = _time_index(data)
    end = pd.Period(str(through), freq=index.freq) if through is not None else index[-1]
    frame = data.frame.reindex(pd.period_range(index[0], max(end, index[-1]), freq=index.freq, name=index.name))
    for row in cross_edge_fills(data, through, names, regressors, clip, min_df).itertuples(index=False):
        frame.loc[row.period, row.series] = row.value
    from .data import Dataset

    return Dataset(frame, data.axes, data.variables, None, data.meta)


def realign(data: Dataset) -> Dataset:
    """Vertical realignment: each series shifted forward so that its last observation falls in the latest period
    any series has (a series one month behind is moved one month on)."""
    _time_index(data)  # a period index, or a clear error
    frame = data.frame.copy()
    ends = {n: frame[n].last_valid_index() for n in data.names}
    latest = max(e for e in ends.values() if e is not None)
    for name, end in ends.items():
        if end is not None and end < latest:
            frame[name] = frame[name].reindex(frame.index - (latest - end).n).to_numpy()  # moved on by calendar periods
    from .data import Dataset

    return Dataset(frame, data.axes, data.variables, None, data.meta)


# ---------------------------------------------------------------------------------------------
# nowcast densities


def sample_end(low: Dataset | None, end: Any = None) -> pd.Period | None:
    """The last quarter of a historical estimation sample: ``end`` (a fit's explicit span) or the quarterly data's
    active sample's last period; None without one."""
    if end is not None:
        return pd.Period(str(end), freq=pd.PeriodIndex(low.frame.index).freq) if low is not None else None
    if low is None or low.meta.sample is None or low.time_axis is None:
        return None
    mask = np.asarray(low.sample_mask(), dtype=bool)
    return pd.PeriodIndex(low.frame.index)[np.flatnonzero(mask)[-1]] if mask.any() else None


def historical(low: Dataset | None, high: Dataset, names: Sequence[str], through: Any = None,
               end: Any = None) -> tuple[Dataset | None, Dataset, str | None]:
    """The data a historical nowcast reads, as if trimmed: when the estimation sample (``end``, or the quarterly data's
    active sample) ends before the quarterly series ``names`` do, the quarterly data end at the sample's end and the
    monthly data at the end of the quarter after it (or of ``through``, which wins), so the nowcast is of the quarter
    right after the sample, from the months known by its end and nothing later (the ragged edge as at that quarter's
    end, not as at a day: for a strict real-time exercise use data as of a day, ``as_of``, or vintages). Returns the
    data and a note ("after the estimation sample's end, 2022Q4"), or the data unchanged and None."""
    last = sample_end(low, end)
    if last is None or low is None:
        return low, high, None
    names = [n for n in names if n in low.names]
    observed = [low.frame[n].last_valid_index() for n in names if low.frame[n].notna().any()]
    if not observed or max(pd.Period(str(p), freq=last.freq) for p in observed) <= last:
        return low, high, None  # the sample reaches the last figure: nowcast after it, as without a sample
    target = pd.Period(str(through), freq=last.freq) if through is not None else last + 1
    month_freq = pd.PeriodIndex(high.frame.index).freq
    cut_low = low.select(span=(None, str(last)))
    cut_high = high.select(span=(None, str(target.asfreq(month_freq, "e"))))
    shown = f"{last + 1}" + (f" to {target}" if target > last + 1 else "")
    return cut_low, cut_high, f"{shown}, after the estimation sample's end, {last}"


def density_provenance(model: Any, source: str, coverage: float, **more: Any) -> Any:
    """A nowcast density's provenance: its model's, with the density (how its spread was made, the coverage)."""
    from ._capture import derived_provenance

    density = {k: v for k, v in {"source": source, "coverage": coverage, **more}.items() if v is not None}
    return derived_provenance(getattr(model, "provenance", None), density=density)


@dataclass(frozen=True, eq=False)
class NowcastDensity:
    """A nowcast with its standard error: a normal density for each period, its interval, and scores against outturns.

        density = dfm.nowcast_density("gy")         # or bridge.nowcast_density(q, m), midas.nowcast_density(q, m)
        density.to_frame()                          # forecast, se, lower, upper (the ``coverage`` interval)
        density.crps(outturn), density.log_score(outturn)   # once the figure is out (a Series, or one number)
        wide = density.with_past_errors(backtest, days=-30)  # bands from past nowcast errors instead (no normality)

    ``forecast`` equals the model's ``nowcast``. How ``se`` is made depends on the model and is in ``source``.

    **Bands from past errors** (``with_past_errors``; ``bands`` "past errors"): nowcast errors are often fat-tailed
    (a recession quarter's error is many standard errors), so a normal band can be too narrow where it matters. Given
    the errors of earlier nowcasts made as far from their quarter's end (a ``nowcast_backtest``'s, or any errors,
    actual less nowcast), the band runs from the nowcast plus the k_lo-th smallest error to the nowcast plus the
    k_hi-th smallest, k_hi = ceil((n + 1)(1 + coverage) / 2) and k_lo = n + 1 - k_hi: the split-conformal ranks
    (``conformal``) for each tail. If the errors and the next one are exchangeable, each tail then holds at most
    (1 - coverage) / 2, so the band covers at least ``coverage``, whatever the errors' distribution; it needs n of
    at least 2 / (1 - coverage) - 1 errors (19 for 90%). It is asymmetric when the errors are (and so carries their
    mean, a bias), and no wider than the largest error seen. Errors over time are not truly exchangeable (a break, a
    calmer or wilder period), so the guarantee is a guide. ``se`` stays the model's; the scores then use the errors'
    empirical distribution (CRPS and PIT exactly, the log score from a kernel density).
    """

    variable: str
    forecast: pd.Series
    se: pd.Series
    coverage: float = 0.9
    source: str = ""  # how the standard error was computed
    provenance: Any = field(default=None, repr=False)  # the model's, with how the density was made
    bands: str = "normal"  # how the band is made: "normal" (forecast +- z se) or "past errors" (with_past_errors)
    past_errors: Mapping[str, tuple[float, ...]] = field(default_factory=dict, repr=False)  # by period: errors (actual less nowcast)
    errors_source: str = ""  # where the past errors come from, in words

    level = deprecated_alias("coverage", "level", since="0.1.0a23", why="level is its old name")

    def __setstate__(self, state: dict[str, Any]) -> None:  # pickled (in a project's cache) before the rename
        for old, new in {"level": "coverage"}.items():
            if old in state:
                state[new] = state.pop(old)
        self.__dict__.update(state)

    def __post_init__(self) -> None:
        from ._api import check_coverage

        check_coverage(self.coverage)
        if self.bands not in BANDS:
            raise SpecificationError(f"bands is {' or '.join(map(repr, BANDS))}, not {self.bands!r}")
        if self.bands == PAST_ERRORS:
            missing = [str(p) for p in self.forecast.index if str(p) not in self.past_errors]
            if missing:
                raise SpecificationError(f"bands from past errors need errors for every period; none for {', '.join(missing)}")
            for period in self.forecast.index:  # enough errors for the density's own coverage
                error_band(self.past_errors[str(period)], self.coverage)

    @renamed_arguments(level="coverage")
    def interval(self, coverage: float | None = None) -> pd.DataFrame:
        """The central interval with probability ``coverage`` (default the density's own): columns lower and upper.
        Normal (forecast plus and minus the normal quantile times ``se``), or from past errors (``with_past_errors``)."""
        from ._api import check_coverage

        if coverage is not None:
            check_coverage(coverage)
        c = self.coverage if coverage is None else float(coverage)
        if self.bands == PAST_ERRORS:
            bounds = [error_band(self.past_errors[str(p)], c) for p in self.forecast.index]
            return pd.DataFrame({"lower": self.forecast + np.array([b[0] for b in bounds]),
                                 "upper": self.forecast + np.array([b[1] for b in bounds])}, index=self.forecast.index)
        from scipy import stats

        z = float(stats.norm.ppf(0.5 + c / 2))
        return pd.DataFrame({"lower": self.forecast - z * self.se, "upper": self.forecast + z * self.se})

    @api("pymetrix:nowcast_density.with_past_errors")
    def with_past_errors(self, errors: Any, days: Any = None) -> NowcastDensity:
        """The same nowcast with bands from past nowcast errors instead of a normal density (see the class's
        documentation): ``errors`` a ``NowcastBacktest`` (its errors at ``days`` from the quarter's end, the nearest
        horizon it has: an int, or {period: days} for each period nowcast), errors as a sequence or Series (actual less
        nowcast; used for every period), or {period: errors}. Says in its summary, provenance and window how the band
        was made."""
        from ._capture import derived_provenance

        periods = [str(p) for p in self.forecast.index]
        found: dict[str, tuple[float, ...]] = {}
        words: list[str] = []
        if hasattr(errors, "errors") and hasattr(errors, "nowcasts"):  # a NowcastBacktest
            if days is None:
                horizons = sorted({int(d) for d in errors._scored()["days"]})
                if len(horizons) != 1:
                    raise SpecificationError("say which horizon's errors to use: days= (days from the quarter's end, negative "
                                             f"before it ends; this backtest has {', '.join(map(str, horizons))})")
                days = horizons[0]
            by_period = {p: days.get(p, days.get(pd.Period(p))) for p in periods} if isinstance(days, Mapping) else dict.fromkeys(periods, days)
            for p, d in by_period.items():
                if d is None:
                    raise SpecificationError(f"days gives no horizon for {p}")
                e = errors.errors(int(d))
                found[p] = tuple(float(x) for x in e)
                label = getattr(errors, "label", "") or getattr(errors, "variable", "")
                words.append(f"{p}: {len(e)} errors of the backtest{' (' + label + ')' if label else ''} at {int(e.attrs['days']):+d} days "
                             f"from the quarter's end ({' to '.join(e.index.astype(str)[[0, -1]])})"
                             + (f", the nearest to {int(d):+d}" if int(e.attrs["days"]) != int(d) else ""))
        elif isinstance(errors, Mapping) and not isinstance(errors, pd.Series):
            keyed = {str(k): v for k, v in errors.items()}
            for p in periods:
                if p not in keyed:
                    raise SpecificationError(f"no errors given for {p}")
                found[p] = tuple(float(x) for x in np.asarray(keyed[p], float) if np.isfinite(x))
                words.append(f"{p}: {len(found[p])} errors given")
        else:
            values = tuple(float(x) for x in np.asarray(errors, float).ravel() if np.isfinite(x))
            found = dict.fromkeys(periods, values)
            words.append(f"{len(values)} errors given, for every period")
        source = "; ".join(words)
        prov = derived_provenance(self.provenance, bands={"method": "past errors: split-conformal ranks of each tail",
                                                          "errors": source}) if self.provenance is not None else None
        return replace(self, bands=PAST_ERRORS, past_errors=found, errors_source=source, provenance=prov)

    def bands_text(self) -> str:
        """How the band was made, in words (the summary's and the window's note)."""
        pct = f"{100 * self.coverage:g}%"
        if self.bands != PAST_ERRORS:
            return f"Normal density; {pct} interval: the nowcast plus and minus {_z_text(self.coverage)} standard errors"
        ranks = []
        for p in self.forecast.index:
            e = self.past_errors[str(p)]
            k = error_ranks(len(e), self.coverage)
            ranks.append(f"{p}: the {_ordinal(k[0])} and {_ordinal(k[1])} smallest of {len(e)} errors")
        return (f"{pct} band from past nowcast errors (no normal assumption): the nowcast plus {'; '.join(ranks)}, at least "
                f"{pct} coverage if the errors are exchangeable. Errors: {self.errors_source}")

    @property
    def lower(self) -> pd.Series:
        return self.interval()["lower"]

    @property
    def upper(self) -> pd.Series:
        return self.interval()["upper"]

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        """forecast, se, lower and upper, by period (or the table of the window's ``view``)."""
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        frame = pd.concat([self.forecast.rename("forecast"), self.se.rename("se"), self.interval()], axis=1)
        frame.index.name = self.forecast.index.name or "time"
        return frame

    def _outturn(self, outturn: Any) -> tuple[pd.Series, pd.Series, pd.Series]:
        if isinstance(outturn, Mapping) and not isinstance(outturn, pd.Series):
            outturn = pd.Series(dict(outturn))
        if not isinstance(outturn, pd.Series):
            if len(self.forecast) != 1:
                raise SpecificationError("give the outturns as a Series by period: this nowcast has several periods")
            outturn = pd.Series([float(outturn)], index=self.forecast.index)
        index = self.forecast.index
        if isinstance(index, pd.PeriodIndex) and not isinstance(outturn.index, pd.PeriodIndex):
            outturn = outturn.set_axis(pd.PeriodIndex([pd.Period(str(i), freq=index.freq) for i in outturn.index]))
        y = outturn.astype(float).reindex(index)
        ok = y.notna() & self.se.gt(0)
        if not ok.any():
            raise SpecificationError(f"no outturn for any period nowcast ({', '.join(map(str, index))})")
        return y[ok], self.forecast[ok], self.se[ok]

    def _by_errors(self, outturn: Any, score: Any, name: str) -> pd.Series:
        """A score of the past errors' empirical distribution (nowcast plus each error) at each outturn."""
        y, m, _ = self._outturn(outturn)
        return pd.Series([score(float(y[p]), float(m[p]) + np.asarray(self.past_errors[str(p)], float)) for p in y.index],
                         index=y.index, name=name)

    def log_score(self, outturn: Any) -> pd.Series:
        """The log of the predictive density at each outturn (higher is better); periods without one left out. With
        bands from past errors, of a Gaussian kernel density of the nowcast plus each error."""
        from .stats.density import log_score_normal, log_score_sample

        if self.bands == PAST_ERRORS:
            return self._by_errors(outturn, log_score_sample, "log score")
        y, m, s = self._outturn(outturn)
        return pd.Series(log_score_normal(y, m, s), index=y.index, name="log score")

    def crps(self, outturn: Any) -> pd.Series:
        """The continuous ranked probability score at each outturn, in the units of the variable (lower is better).
        With bands from past errors, of their empirical distribution."""
        from .stats.density import crps_normal, crps_sample

        if self.bands == PAST_ERRORS:
            return self._by_errors(outturn, crps_sample, "CRPS")
        y, m, s = self._outturn(outturn)
        return pd.Series(crps_normal(y, m, s), index=y.index, name="CRPS")

    def pit(self, outturn: Any) -> pd.Series:
        """The predictive probability of a value at or below each outturn (with bands from past errors, the share of
        the nowcast plus each error below it, ties half)."""
        from .stats.density import pit_normal, pit_sample

        if self.bands == PAST_ERRORS:
            return self._by_errors(outturn, pit_sample, "PIT")
        y, m, s = self._outturn(outturn)
        return pd.Series(pit_normal(y, m, s), index=y.index, name="PIT")

    def scores(self, outturn: Any) -> pd.DataFrame:
        """outturn, error, log score, CRPS and PIT for each period with an outturn."""
        y, m, _ = self._outturn(outturn)
        return pd.concat([y.rename("outturn"), (y - m).rename("error"), self.log_score(outturn), self.crps(outturn),
                          self.pit(outturn)], axis=1)

    def summary(self) -> Table:
        pct = f"{100 * self.coverage:g}%"
        frame = self.to_frame().rename(columns={"lower": f"lower {pct}", "upper": f"upper {pct}"})
        frame.index = frame.index.astype(str)
        notes = [self.bands_text()] + ([f"Standard error: {self.source}"] if self.source else [])
        cut = cutoff_text(getattr(self.provenance, "vintage_request", None))
        if cut:
            target = ", ".join(map(str, self.forecast.index))
            notes.append(f"{self.variable} for {target}. {cut}" if target else cut)
        return Table.from_frame(frame, title=f"Nowcast of {self.variable}", notes=notes)

    def plot(self) -> Any:
        from .figures import Fan, Figure, Panel

        coverages = tuple(sorted({0.3, 0.6, round(self.coverage, 4)}))
        if self.bands == PAST_ERRORS:  # the bands the errors can give (each no wider than the density's own)
            cov = tuple(sorted((c for c in coverages if c <= self.coverage), reverse=True))
            bands = [self.interval(c) for c in cov]
            fan = Fan(self.forecast, tuple(b["lower"] for b in bands), tuple(b["upper"] for b in bands), cov, label=self.variable)
            return Figure((Panel((fan,), title=f"Nowcast of {self.variable}: bands from past errors"),))
        return Figure((Panel((Fan.normal(self.forecast, self.se, coverages, label=self.variable),), title=f"Nowcast of {self.variable}"),))

    def __repr__(self) -> str:
        how = ", from past errors" if self.bands == PAST_ERRORS else ""
        return f"<NowcastDensity {self.variable}: {len(self.forecast)} period(s), {100 * self.coverage:g}% interval{how}>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


NowcastDensity.__init__ = renamed_arguments(level="coverage")(NowcastDensity.__init__)  # type: ignore[method-assign]

NORMAL, PAST_ERRORS = "normal", "past errors"
BANDS = (NORMAL, PAST_ERRORS)  # how a nowcast's band is made


def error_ranks(n: int, coverage: float) -> tuple[int, int]:
    """The ranks (1 = smallest) of the past errors that bound a ``coverage`` band: k_hi = ceil((n + 1)(1 + coverage)
    / 2), the split-conformal rank for the upper tail's (1 - coverage) / 2, and k_lo = n + 1 - k_hi for the lower."""
    import math

    k_hi = math.ceil((n + 1) * (1 + coverage) / 2 - 1e-12)  # the tolerance keeps an exact product (19.000000000000004) at 19
    return n + 1 - k_hi, k_hi


def error_band(errors: Sequence[float], coverage: float) -> tuple[float, float]:
    """The lower and upper ends of a ``coverage`` band from past errors (actual less nowcast), to add to the nowcast:
    the k_lo-th and k_hi-th smallest errors (``error_ranks``). Refused when there are too few errors for the tails."""
    import math

    e = np.sort(np.asarray(errors, float))
    n = len(e)
    lo, hi = error_ranks(n, coverage)
    if lo < 1:
        need = math.ceil(2 / (1 - coverage) - 1 - 1e-9)
        raise SpecificationError(f"a {100 * coverage:g}% band from past errors needs at least {need} errors (each tail's "
                                 f"{100 * (1 - coverage) / 2:g}% beyond the errors seen); there are {n}")
    return float(e[lo - 1]), float(e[hi - 1])


def _ordinal(k: int) -> str:
    return f"{k}{'th' if 10 <= k % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(k % 10, 'th')}"


def _z_text(coverage: float) -> str:
    from scipy import stats

    return f"{float(stats.norm.ppf(0.5 + coverage / 2)):.3g}"


# ---------------------------------------------------------------------------------------------
# bridge equations


@positional()
@dataclass(frozen=True)
class Bridge:
    """A bridge equation: a quarterly series on monthly indicators averaged to quarters (Baffigi, Golinelli and
    Parigi 2004). The current quarter's missing months are forecast by an AR model of each indicator first.

        bridge = Bridge("400*dlog(y) ~ 400*dlog(retail) + pmi").fit(quarterly, monthly)
        bridge.nowcast(quarterly, monthly.as_of("2025-02-15"))   # the quarter(s) after the last GDP figure
        bridge.nowcast_density(quarterly, monthly.as_of("2025-02-15"))   # with its standard error and interval

    The formula uses the quarterly series' names and the indicators' names (averaged within each quarter, or as
    ``how`` says: "mean", "sum", "last"). ``fill_lags`` is the order of the autoregressions that complete the
    quarter. Any estimation method for equations can be given (``method``); OLS by default.

    ``fill`` says how the missing months are forecast: "ar" (the default), each indicator by an autoregression of its
    own history (``fill_edge``), or "var", the indicators in the formula together by a VAR(``fill_lags``) given every
    figure already published (``fill_edge_var``), so that one indicator's newer figures move the forecasts of the
    others' missing months (a June payroll figure, the forecast of June's consumption). With "var" the news of one
    release depends on which others are out, so the order-free (Shapley) split of the news differs from the split in
    the order published.
    """
    maturity: ClassVar[str] = "beta"

    formula: str
    how: str = "mean"
    fill_lags: int = 2
    method: Any = None
    mask: Any = None  # quarters left out of the estimation sample, e.g. {"2020Q1": "2021Q2"} (pymetrix.nowcast_masks)
    fill: str = "ar"  # how the missing months are forecast: "ar" (each indicator alone) or "var" (together)

    def __post_init__(self) -> None:
        from .nowcast_masks import normalise_mask

        object.__setattr__(self, "mask", normalise_mask(self.mask))
        if self.fill not in FILLS:
            raise SpecificationError(f"fill is {' or '.join(map(repr, FILLS))}, not {self.fill!r}")

    def _indicators(self, high: Dataset) -> list[str]:
        """The monthly series the formula names."""
        return _named(self.formula, high.names)

    def _fill(self, high: Dataset, through: Any) -> Dataset:
        """The monthly data with the missing months through ``through`` forecast, as ``fill`` says."""
        if self.fill == "var":
            return fill_edge_var(high, self.fill_lags, through=through, names=self._indicators(high))
        return fill_edge(high, self.fill_lags, through=through)

    def _fill_text(self) -> str:
        return f"VAR({self.fill_lags}) of the indicators, given the figures out" if self.fill == "var" else f"AR({self.fill_lags})"

    def _quarterly(self, low: Dataset, high: Dataset, through: Any = None) -> Dataset:
        filled = self._fill(high, through) if through is not None else high
        return self._combine(low, filled)

    def _combine(self, low: Dataset, filled: Dataset) -> Dataset:
        """The quarterly data and the (completed) monthly indicators aggregated to quarters, side by side."""
        from .data import Dataset

        freq = low.frame.index.freqstr
        aggregated = filled.to_freq(freq, how=self.how)
        clash = sorted(set(aggregated.names) & set(low.names))
        if clash:
            raise SpecificationError(f"{', '.join(clash)} are in both datasets; rename the indicators")
        frame = pd.concat([low.frame, aggregated.frame], axis=1)
        frame.index.name = low.frame.index.name
        from .metadata import DatasetMeta

        # which data: the indicators' cut-off (as_of), so the fit's provenance records it
        return Dataset.from_frame(frame, variables={**low.variables, **aggregated.variables},
                                  meta=DatasetMeta(vintage=data_request(filled, low)))

    @api("pymetrix:bridge.fit")
    def fit(self, low: Dataset, high: Dataset, span: Any = None) -> FittedBridge:
        """Estimate on the quarters of ``span`` (first, last), or else of the quarterly data's active sample, the same
        as trimming them (all quarters without one); the provenance records the quarters used and how they were chosen.
        The indicators' own active sample applies as well, to either: no month after its end (or left out of it) is
        read, and only quarters whose months lie in it are estimated on; earlier months remain as lag history."""
        from .data import Sample
        from .data.sample import as_span
        from .estimation import OLS, Equation

        high, allowed = indicator_sample(high, low.frame.index.freqstr)
        data = self._quarterly(low, high)
        if allowed is not None:  # the indicators' sample narrows the quarterly one, or the explicit span
            if span is not None:
                span = as_span(span)
                span = (span if isinstance(span, Sample) else Sample(span)) & allowed
            else:
                data = data.with_sample(low.sample & allowed if low.meta.sample is not None else allowed)
                if self.mask is not None:
                    span = data.sample
        elif low.meta.sample is not None:  # the combined data are built afresh: they keep the quarterly data's active sample,
            data = data.with_sample(low.sample)  # so the fit uses its rows unless ``span`` says otherwise, as trimming would
            if span is None and self.mask is not None:  # the mask is a row condition, which would replace the active sample
                span = low.sample
        last = None
        if span is not None or low.meta.sample is not None:  # a historical fit: its nowcasts start after this quarter
            rows = np.asarray(data.sample_mask(span), dtype=bool)
            last = str(pd.PeriodIndex(data.frame.index)[np.flatnonzero(rows)[-1]]) if rows.any() else None
        fill = self._fill_model(high)
        # how the series the formula names were made, checked by a frozen refresh
        record = {"transformations": transformations_of([*_named(self.formula, low.names), *self._indicators(high)], low, high),
                  "fill_model": fill}
        if self.mask is None:
            return FittedBridge(self, Equation(self.formula).fit(data, method=self.method or OLS(), span=span), sample_end=last, **record)
        from .data import Dataset
        from .nowcast_masks import mask_ranges, masked_rows

        hit = masked_rows(data.frame.index, mask_ranges(self.mask))
        frame = data.frame.copy()
        frame[MASK_COLUMN] = hit.astype(float)
        data = Dataset.from_frame(frame, variables=data.variables)
        fit = Equation(self.formula).fit(data, method=self.method or OLS(), span=span, where=f"{MASK_COLUMN} == 0")
        return FittedBridge(self, fit, tuple(str(p) for p in data.frame.index[hit]), sample_end=last, **record)

    def _fill_model(self, high: Dataset) -> FillModel | None:
        """The fill models estimated on the monthly data fitted on, kept for a frozen update; None when they cannot be
        estimated (too few months: the nowcasts say so when they need them)."""
        try:
            return FillModel.estimate(high, self.fill, self.fill_lags, self._indicators(high))
        except SpecificationError:
            return None


@dataclass(frozen=True, eq=False)
class FittedBridge:
    """A bridge equation estimated: the quarterly equation (``equation``) and how to nowcast with it."""

    spec: Bridge
    equation: Any  # FittedEquation on the quarterly averages
    masked: tuple[str, ...] = ()  # the quarters the mask left out of the estimation sample
    sample_end: str | None = None  # the last quarter of an active sample or span the fit was made on (None: all quarters)
    fill_model: FillModel | None = None  # the fill models as estimated with the fit (on the monthly data it was given)
    frozen: bool = False  # True after a frozen update: the fill models are held too, not re-estimated on each nowcast's data
    transformations: Mapping[str, str] | None = None  # how each series the formula names was made (None: not recorded)

    update_policies: ClassVar[tuple[str, ...]] = ("refit", "frozen")  # see UPDATE_POLICIES

    @property
    def provenance(self) -> Any:
        """The bridge equation's provenance (on the quarterly averages of the monthly indicators)."""
        return getattr(self.equation, "provenance", None)

    @property
    def parameter_fingerprint(self) -> str:
        """A short hash of the equation's estimated coefficients and of the fill models kept with the fit: the same
        while they are held (``update``)."""
        params = pd.Series(self.equation.params.as_dict() if hasattr(self.equation.params, "as_dict") else self.equation.params,
                           dtype=float)
        if self.fill_model is not None:
            params = pd.concat([params, self.fill_model.params()])
        return parameter_fingerprint(params)

    def update(self, low: Dataset, high: Dataset, *, as_of: Any = None, refit: bool = False) -> FittedBridge:
        """This bridge equation for newer data (as known on ``as_of``, a day, when given). With ``refit=False`` (frozen
        parameters): the same fit with its fill models held too, so its nowcasts, bands and news on any data use the
        equation's coefficients and the autoregressions (or VAR) of the missing months as estimated with the fit,
        rather than re-estimating the fill on each nowcast's data as a fit does by default (``frozen`` is then True).
        ``refit=True``: a new fit of the same specification on the data (``spec.fit``). This fit is unchanged either way."""
        if refit:
            low, high = updated_data(low, high, as_of)
            return self.spec.fit(low, high)
        if self.fill_model is None:
            raise SpecificationError("this bridge equation keeps no fill models to hold (fitted before pymetrix kept them, or on too "
                                     "few months to estimate them): fit it again, or update with refit=True")
        return self if self.frozen else replace(self, frozen=True)

    def _held(self) -> FillModel | None:
        return self.fill_model if self.frozen else None

    def _fill(self, high: Dataset, through: Any) -> Dataset:
        """The monthly data with the missing months through ``through`` forecast, by the fill models held after a
        frozen update, else estimated on these data (``Bridge._fill``)."""
        held = self._held()
        if held is None:
            return self.spec._fill(high, through)
        if self.spec.fill == "var":
            return fill_edge_var(high, self.spec.fill_lags, through=through, names=self.spec._indicators(high), fixed=held)
        return fill_edge(high, self.spec.fill_lags, through=through, fixed=held)

    def _fill_text(self) -> str:
        return self.spec._fill_text() + (", its coefficients held as estimated with the fit" if self.frozen else "")

    def fill_cells(self, low: Dataset, high: Dataset, through: Any = None) -> pd.DataFrame:
        """Which indicator months the nowcast of the quarters through ``through`` (as ``nowcast``) fills in, because
        they were not yet published in ``high``: one row per cell, with the series, the month, the value filled in
        and how it was made (the fill's AR or VAR model, estimated on these data or, frozen, held). These values are forecasts,
        never figures: the news counts only months published (``news``)."""
        low, high, _ = self._historical(low, high, through)
        _, _, month = self._edge(low, high, through)
        filled = self._fill(high, month).frame
        how = f"{self.spec._fill_text()} forecast" + (", coefficients held as estimated with the fit" if self.frozen else "")
        rows = []
        for name in self.spec._indicators(high):
            known = high.frame[name].reindex(filled.index)
            last = high.frame[name].last_valid_index()
            for period in filled.index[(filled.index <= month) & known.isna().to_numpy() & filled[name].notna().to_numpy()]:
                if last is not None and period > last:
                    rows.append({"series": name, "period": str(period), "value": float(filled.at[period, name]), "how": how})
        return pd.DataFrame(rows, columns=["series", "period", "value", "how"])

    @property
    def params(self) -> Any:
        return self.equation.params

    def _edge(self, low: Dataset, high: Dataset, through: Any) -> tuple[pd.Period, pd.Period, pd.Period]:
        """The first and last quarter to nowcast, and the last month to complete by AR forecasts."""
        freq = low.frame.index.freqstr
        target = self.equation.equation.require_dependent() if hasattr(self.equation.equation, "require_dependent") else None
        last_month = max(high.frame[c].last_valid_index() for c in high.names if high.frame[c].notna().any())
        end = pd.Period(str(through), freq=freq) if through is not None else last_month.asfreq(freq)
        known = low.frame[target].last_valid_index() if target in low.names else low.frame.index[-1]
        start = known + 1
        if start > end:
            raise SpecificationError(f"nothing to nowcast: {target} is known through {known}")
        return start, end, end.asfreq(high.frame.index.freqstr, "e")

    def _label(self) -> str:
        return self.equation.equation.text.split("~")[0].strip()

    def _historical(self, low: Dataset, high: Dataset, through: Any) -> tuple[Dataset, Dataset, str | None]:
        """The data as a historical nowcast reads them (see ``historical``): after the fit's sample when it ends before
        the target's figures do."""
        return historical(low, high, [self._label()], through, self.sample_end)

    @api("pymetrix:fitted_bridge.nowcast")
    def nowcast(self, low: Dataset, high: Dataset, through: Any = None) -> pd.Series:
        """The left-hand side for each quarter after the last observation of the target, through the quarter of
        the indicators' latest month (or ``through``): missing months forecast, months averaged, the equation applied.

        A fit on an active sample or span that ends before the target's figures do nowcasts the quarter after the
        sample's end (or through ``through``) from the months known by that quarter's end, as on data trimmed there;
        the series' ``attrs["nowcast"]`` says so. For a strict real-time exercise give data as of a day (``as_of``)."""
        low, high, note = self._historical(low, high, through)
        start, end, month = self._edge(low, high, through)
        data = self.spec._combine(low, self._fill(high, month))
        forecast = self.equation.forecast(data, (str(start), str(end)))
        out = forecast["forecast"].rename(self._label())
        if note:
            out.attrs["nowcast"] = note
        return out

    @renamed_arguments(level="coverage")
    @api("pymetrix:fitted_bridge.nowcast_density", version=2)
    def nowcast_density(self, low: Dataset, high: Dataset, through: Any = None, coverage: float = 0.9) -> NowcastDensity:
        """The nowcast (as ``nowcast``) with its standard error and a ``coverage`` interval.

        The variance adds two parts: the equation's forecast variance at the quarterly aggregates (residual and
        coefficient uncertainty, as ``FittedEquation.forecast``), and the uncertainty of the months filled by each
        indicator's AR model, carried through the aggregation and the equation by the delta method (exact when the
        equation is linear in the indicators). The AR forecast errors are correlated across horizons through the AR's
        moving-average weights and across indicators as their residuals are; the AR coefficients are taken as known."""
        from ._api import check_coverage

        check_coverage(coverage)
        import re

        from .data import Dataset

        low, high, note = self._historical(low, high, through)
        start, end, month = self._edge(low, high, through)
        span = (str(start), str(end))
        filled = self._fill(high, month)
        forecast = self.equation.forecast(self.spec._combine(low, filled), span)
        point, variance = forecast["forecast"], forecast["se"].astype(float) ** 2
        used = [n for n in high.names if re.search(rf"(?<![\w.]){re.escape(n)}(?![\w(])", self.spec.formula)]
        if self.spec.fill == "var":
            _, cells, cov = _var_edge(high, self.spec.fill_lags, month, used, self._held())
        else:
            cells, cov = _fill_errors(high, self.spec.fill_lags, month, used, self._held())
        if cells:
            grads = np.zeros((len(point), len(cells)))
            for j, (name, period) in enumerate(cells):
                step = 1e-3 * float(np.sqrt(cov[j, j])) or 1e-6
                moved = []
                for sign in (1.0, -1.0):
                    frame = filled.frame.copy()
                    frame.loc[period, name] += sign * step
                    moved.append(self.equation.forecast(self.spec._combine(low, Dataset(frame, filled.axes, filled.variables, None, filled.meta)),
                                                        span)["forecast"].to_numpy(float))
                grads[:, j] = (moved[0] - moved[1]) / (2 * step)
            variance = variance + np.einsum("ij,jk,ik->i", grads, cov, grads)
        source = (f"the equation's forecast error, and {len(cells)} missing indicator month(s) filled by {self._fill_text()} "
                  "forecasts (delta method)") if cells else "the equation's forecast error (no months filled)"
        prov = density_provenance(self, source, coverage, nowcast=note)
        if prov is not None:  # the data nowcast from (cut to its day), which may be later than the data fitted on
            prov = replace(prov, vintage_request=data_request(high, low) or prov.vintage_request)
        return NowcastDensity(self._label(), point.rename(self._label()), np.sqrt(variance).rename("se"), coverage, source, prov)

    def _used(self, low: Dataset, high: Dataset) -> tuple[list[str], list[str]]:
        """The quarterly and the monthly series the equation reads (named in its formula)."""
        import re

        def named(n: str) -> bool:
            return re.search(rf"(?<![\w.]){re.escape(n)}(?![\w(])", self.spec.formula) is not None

        return [n for n in low.names if named(n)], [n for n in high.names if named(n)]

    def _point(self, low: Dataset, high: Dataset, period: pd.Period) -> tuple[float, Dataset]:
        """The nowcast of ``period`` (as ``nowcast(low, high, through=period)``), and the monthly data as completed."""
        low, high, _ = self._historical(low, high, period)
        start, end, month = self._edge(low, high, period)
        filled = self._fill(high, month)
        forecast = self.equation.forecast(self.spec._combine(low, filled), (str(start), str(end)))["forecast"]
        index = pd.PeriodIndex([pd.Period(str(p), freq=period.freq) for p in forecast.index])
        return float(pd.Series(forecast.to_numpy(float), index=index)[period]), filled

    def news(self, low: Dataset, high: Dataset, previous_low: Dataset, previous_high: Dataset, period: Any = None,
             calendar: Any = None, lags: Mapping[str, int] | None = None, shapley: bool | str = False,
             draws: int | None = None, seed: int | None = None) -> News:
        """How the figures new in ``low`` and ``high`` since ``previous_low`` and ``previous_high`` (the data as known
        earlier, e.g. two ``as_of`` days), and the revisions between them, moved the nowcast of ``period`` (default: the
        quarter of the latest month), with this fit's parameters held fixed.

        The figures are added one at a time to the earlier data (``pymetrix.nowcast_news``): the revisions first, each
        series' together, then each new figure in the order it was published, by ``calendar`` (a ``ReleaseCalendar``)
        when given, else by each series' publication lag (``lags``, else ``Variable.release_lag``). Each impact is the
        change in the nowcast when that figure is added; ``expected`` is the value its indicator's autoregression had
        filled in, so ``news`` is the surprise and ``weight`` the impact per unit. The impacts and revisions add up to
        the change in the nowcast exactly; with the months still missing forecast from those known, a figure's impact
        depends on what was added before it (the order is in ``order`` and the provenance).

        ``shapley=True`` adds the order-free split (``News.shapley``, ``shapley_table()``): each release's and each
        series' revisions' impact averaged over every order they could have come in, exact for up to
        ``nowcast_news.SHAPLEY_EXACT`` of them, else over ``draws`` orders drawn at random with ``seed``;
        ``shapley="figure"`` takes each figure on its own."""
        from .nowcast_news import figure_news, news_result

        freq = low.frame.index.freqstr
        target = pd.Period(str(period), freq=freq) if period is not None else self._edge(*self._historical(low, high, None)[:2], None)[1]
        found = figure_news(lambda lo, hi: self._point(lo, hi, target), (previous_low, previous_high), (low, high),
                            self._used(low, high), calendar, lags, shapley, draws, seed)
        return news_result(self._label(), str(target), found, self.provenance, "bridge equation", (previous_low, previous_high), (low, high))

    def summary(self) -> Table:
        table = self.equation.summary()
        notes = [*table.notes, f"Bridge equation: indicators averaged within quarters ({self.spec.how}); missing months "
                 f"forecast by {self._fill_text()}"]
        if self.frozen and self.fill_model is not None:
            notes.append("Frozen: the fill models are held as estimated on " + "; ".join(
                f"{k} {a} to {b}" for k, (a, b) in self.fill_model.sample.items()))
        cut = cutoff_text(getattr(self.provenance, "vintage_request", None))
        if cut and cut not in notes:
            notes.append(cut)
        if self.sample_end is not None:
            notes.append(f"Estimated through {self.sample_end}: nowcasts on data that run past it start in the quarter after "
                         "it, from the months known by that quarter's end (as_of data for a strict real-time exercise)")
        if self.spec.mask is not None:
            from .nowcast_masks import describe_mask

            notes.append(f"Masked (left out of the sample): {describe_mask(self.spec.mask)}; {len(self.masked)} quarter(s)"
                         + (f", {self.masked[0]} to {self.masked[-1]}" if self.masked else ""))
        return Table(table.columns, table.rows, index=table.index, title=table.title, notes=notes, index_name=table.index_name)

    def __repr__(self) -> str:
        return f"<FittedBridge {self.spec.formula!r}>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


# ---------------------------------------------------------------------------------------------
# dynamic factor model, mixed frequency


@positional()
@dataclass(frozen=True)
class DynamicFactor:
    """A dynamic factor model of monthly and quarterly series (Banbura and Modugno 2014; quarterly series as in
    Mariano and Murasawa 2003), estimated by EM and filtered by the Kalman filter, so any pattern of missing values
    (the ragged edge) is handled as it is. The engine is statsmodels' ``DynamicFactorMQ``.

        dfm = DynamicFactor(monthly=["gr", "gip", "gemp", "pmi"], quarterly=["gy"]).fit(quarterly, monthly)
        dfm.nowcast("gy")                          # each quarter after the last GDP figure, from the indicators
        dfm.nowcast_density("gy")                  # the same with its standard error and a 90% interval
        later = dfm.update(quarterly, monthly2)    # the same model on newer data (not re-estimated)
        later.news(dfm, "gy")                      # how each new figure moved the nowcast

    Series must be stationary (growth rates, surveys): transform them first with ``with_series``.

    ``factors`` is the number of common factors, each loading on every series, or a block structure: a dict from
    each series to the factors (blocks) it loads on, as statsmodels takes it. Every series needs at least one block.
    A factor that loads on every series is global, one that loads on some is a block factor (Banbura, Giannone,
    Modugno and Reichlin 2013; the New York Fed's global, soft, real and labour blocks):

        blocks = {"gr": ["Global", "Real"], "gip": ["Global", "Real"], "gemp": ["Global", "Real"],
                  "pmi": ["Global", "Soft"], "gy": ["Global", "Real"]}
        DynamicFactor(monthly=["gr", "gip", "gemp", "pmi"], quarterly=["gy"], factors=blocks)

    Each block's factors follow a VAR(``factor_order``), independent of the other blocks.

    By default the sample starts in the first month every monthly series has data, which keeps the EM steps well
    conditioned when one series starts a little earlier. ``full_sample=True`` keeps each series' whole history, from
    the first month any of them has data, and EM treats the months before a series starts as missing: what a panel
    of series with very different start dates needs.

    Each EM step starts the Kalman filter from the model's stationary initial state (statsmodels'
    ``em_initialization=False``). statsmodels' default re-estimates the initial state too, from the previous step's
    smoothed first month, whose variance is singular when the series are observed without measurement error
    (``idiosyncratic_ar1``): the first month's forecast variance is then zero up to rounding, and on some processors
    the estimates went astray or EM stopped with a singular matrix. ``backend_options={"fit.em_initialization": True}``
    restores it.

    EM gives the starting values; the likelihood is then maximised from them by a quasi-Newton method (L-BFGS, the
    model's own ``fit(method="lbfgs")``), ``refine=True``, the default. EM alone cannot move the loadings here: the
    series are observed without measurement error (the idiosyncratic parts are states), so every smoothed state
    satisfies y_t = loadings x factors_t + idiosyncratic_t exactly, and the M-step's regression of y_t less the
    idiosyncratic part on the factors returns the loadings it was given. They would stay at their principal-components
    start while the other parameters move; ``refine=False`` keeps EM's estimates (as pymetrix did before).

    With an active sample on the monthly data, its first month starts the likelihood and the months before it are lag
    history, as for ``Bridge``: the Kalman filter runs through them, so they condition the state at the sample's start,
    but the likelihood is that of the sample's months given the earlier ones (statsmodels' ``loglikelihood_burn``) and
    the data are standardised on the sample's months. EM, for the starting values, uses the sample's months only. A
    quarterly figure for a quarter that starts before the sample does is not used. Months after the sample ends are
    left out, and months left out between its first and last month are missing.

    ``mask`` sets chosen periods to missing for estimation, so EM and the Kalman filter treat them as not observed:
    ``{"2020-03": "2021-06"}`` (a range, for every series), a list of periods, or a dict from series to either
    (``{"gip": {"2020-03": "2020-12"}}``); a quarter is masked when any of its months is. ``outliers``: values more
    than that many interquartile ranges (``outlier_method="iqr"``) or scaled median absolute deviations ("mad") from
    the series' median, after the mask, are set to missing too. What was removed is in ``masked``, the summary and
    the provenance. The same masks and rule apply to the data given to ``update``.
    """
    maturity: ClassVar[str] = "beta"

    monthly: tuple[str, ...]
    quarterly: tuple[str, ...] = ()
    factors: int | Mapping[str, Sequence[str]] = 1
    factor_order: int = 2
    idiosyncratic_ar1: bool = True
    max_iter: int = 500
    backend_options: Annotated[BackendOptions, Widget("", advanced=True, help="other statsmodels arguments; model.x for the constructor")] = field(default_factory=dict)
    full_sample: bool = False
    mask: Any = None
    outliers: float | None = None
    outlier_method: str = "iqr"
    refine: bool = True

    adapter_spec: ClassVar[AdapterSpec] = statsmodels_adapter.DYNAMIC_FACTOR_MQ

    def __post_init__(self) -> None:
        from .nowcast_masks import check_outliers, normalise_mask

        check_backend_options(self)
        object.__setattr__(self, "monthly", tuple(self.monthly))
        object.__setattr__(self, "quarterly", tuple(self.quarterly))
        if not self.monthly:
            raise SpecificationError("give the monthly series")
        object.__setattr__(self, "mask", normalise_mask(self.mask, [*self.monthly, *self.quarterly]))
        check_outliers(self.outliers, self.outlier_method)
        if isinstance(self.factors, Mapping):
            blocks = {str(k): [str(b) for b in ([v] if isinstance(v, str) else v)] for k, v in self.factors.items()}
            series = [*self.monthly, *self.quarterly]
            unknown = [k for k in blocks if k not in series]
            if unknown:
                raise SpecificationError(f"factor blocks name {', '.join(unknown)}, not among the model's series ({', '.join(series)})")
            missing = [n for n in series if not blocks.get(n)]
            if missing:
                raise SpecificationError(f"give each series at least one factor block: {', '.join(missing)} have none")
            object.__setattr__(self, "factors", {n: blocks[n] for n in series})
        elif isinstance(self.factors, bool) or not isinstance(self.factors, (int, np.integer)) or self.factors < 1:
            raise SpecificationError(f"factors is a number of factors (1 or more) or a dict of each series' factor blocks, not {self.factors!r}")

    @property
    def blocks(self) -> dict[str, list[str]]:
        """Each factor (block) and the series that load on it; with a number of factors, each loads on every series."""
        series = [*self.monthly, *self.quarterly]
        if not isinstance(self.factors, Mapping):
            return {f"factor {i + 1}": list(series) for i in range(int(self.factors))}
        out: dict[str, list[str]] = {}
        for name in series:
            for block in self.factors[name]:
                out.setdefault(block, []).append(name)
        return out

    def _describe_factors(self) -> str:
        if not isinstance(self.factors, Mapping):
            return f"{self.factors} factor(s)"
        every = len(self.monthly) + len(self.quarterly)
        return "factor blocks " + "; ".join(f"{b} ({'all series' if len(names) == every else ', '.join(names)})"
                                            for b, names in self.blocks.items())

    def _frames(self, low: Dataset | None, high: Dataset) -> tuple[pd.DataFrame, pd.DataFrame | None]:
        month, quarter, _, _ = self._inputs(low, high)
        return month, quarter

    def _inputs(self, low: Dataset | None, high: Dataset) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None, int]:
        """The monthly and quarterly frames the model is given, with masked periods and outliers set to missing, the
        values so removed (None without a mask or an outlier rule), and how many of the first months are lag history
        before the monthly sample's start (they condition the state; the likelihood starts after them)."""
        month, quarter, burn = self._sample(low, high)
        if self.mask is None and self.outliers is None:
            return month, quarter, None, burn
        from .nowcast_masks import apply_masks, mask_ranges, masked_frame

        ranges = mask_ranges(self.mask, [*self.monthly, *self.quarterly])
        rows: list[dict[str, Any]] = []
        month = apply_masks(month, ranges, self.outliers, self.outlier_method, rows)
        if quarter is not None:
            quarter = apply_masks(quarter, ranges, self.outliers, self.outlier_method, rows)
        return month, quarter, masked_frame(rows), burn

    def _sample(self, low: Dataset | None, high: Dataset) -> tuple[pd.DataFrame, pd.DataFrame | None, int]:
        missing = [n for n in self.monthly if n not in high.names] + [n for n in self.quarterly if low is None or n not in low.names]
        if missing:
            raise NotFoundError(f"no series {', '.join(missing)} in the data")
        low, high, _ = historical(low, high, self.quarterly)  # a historical sample: the months through the quarter after it
        month, begins = history_frame(high, self.monthly)  # through the sample's end; earlier months kept as lag history
        month = put_on_calendar(month.astype(float))  # a month omitted from the data is a blank month, not a skipped one:
        # statsmodels' mixed-frequency state space counts rows as periods
        starts = [month[c].first_valid_index() for c in month.columns]
        if any(s is None for s in starts):
            raise SpecificationError(f"no data for {', '.join(c for c, s in zip(month.columns, starts) if s is None)}")
        # from the first month every monthly series has data: a start where only some are observed (e.g. a survey a
        # month before the growth rates) makes the EM steps ill-conditioned; missing values later are no problem.
        # full_sample: from the first month any series has data, EM treating the months before the others start as missing
        month = month.loc[min(starts) if self.full_sample else max(starts):]
        burn = 0 if begins is None else int((pd.PeriodIndex(month.index) < begins).sum())
        quarter = None
        if self.quarterly:
            quarter = put_on_calendar(active_frame(low, self.quarterly).astype(float))
            quarter = quarter.loc[quarter.index >= month.index[0].asfreq("Q")]
            if burn and begins.asfreq("Q").asfreq("M", "s") < begins:  # a quarter that starts before the sample: not used
                quarter = quarter.copy()
                quarter.loc[quarter.index == begins.asfreq("Q")] = np.nan
        return month, quarter, burn

    @api("pymetrix:dynamic_factor.fit")
    def fit(self, low: Dataset | None, high: Dataset) -> FittedDynamicFactor:
        """Estimate on monthly ``high`` and quarterly ``low`` data (``low`` may be None), each over its active sample (all
        periods without one); the months before the monthly sample's start are lag history (see the class notes)."""
        from statsmodels.tsa.statespace.dynamic_factor_mq import DynamicFactorMQ

        from ._capture import capture

        month, quarter, masked, burn = self._inputs(low, high)
        shape = {"factors": self.factors, "factor_orders": self.factor_order, "idiosyncratic_ar1": self.idiosyncratic_ar1}
        refined: dict[str, Any] = {}
        with capture() as caught, statsmodels_adapter.ADAPTER.run(self.adapter_spec, self) as run:
            # EM on the sample's months (the lag history cannot enter EM's M-step without being estimated on)
            inside = month.iloc[burn:]
            q_inside = None if quarter is None else quarter.loc[quarter.index >= inside.index[0].asfreq("Q")]
            model = run.call("model", DynamicFactorMQ, inside, endog_quarterly=q_inside, **shape)
            result = run.call("fit", model.fit, maxiter=self.max_iter)
            em_iterations = int(result.mle_retvals.get("iter", 0)) if isinstance(result.mle_retvals, dict) else 0
            if burn:  # the whole frame, the likelihood from the sample's start, standardised as on the sample
                model = run.call("model", DynamicFactorMQ, month, endog_quarterly=quarter, **shape,
                                 standardize=(model._endog_mean, model._endog_std), loglikelihood_burn=burn)
            if self.refine:
                em = result
                # EM's likelihood on this model before refining: ``loglike`` rebinds the model's state-space matrices,
                # which the refined results share (the news reads them), so it must not run after the refined fit
                em_loglike = float(model.loglike(em.params))
                result = run.call("refine", model.fit, start_params=em.params)
                retvals = result.mle_retvals if isinstance(result.mle_retvals, dict) else {}
                refined = {"iterations": int(retvals.get("iterations", 0) or 0), "converged": bool(retvals.get("converged", False)),
                           "em_loglike": em_loglike}
            elif burn:
                result = model.smooth(result.params)
        prov = with_backend(_provenance(self, high, month, quarter, caught, em_iterations, masked, low, burn, refined), run.record)
        return FittedDynamicFactor(self, result, _with_nowcast_note(prov, low, high, self.quarterly), masked,
                                   transformations_of([*self.monthly, *self.quarterly], high, low))



def _with_nowcast_note(prov: Any, low: Dataset | None, high: Dataset, quarterly: Sequence[str]) -> Any:
    """The provenance with which quarter a historical sample's nowcast is of, and why (see ``historical``)."""
    note = historical(low, high, quarterly)[2]
    return replace(prov, spec={**prov.spec, "nowcast": note}) if note and prov is not None else prov


def _masked_record(masked: pd.DataFrame | None) -> dict[str, Any]:
    """The values set to missing, for provenance: {series: [[first, last, reason], ...]}, consecutive periods as one run."""
    if masked is None:
        return {}
    out: dict[str, list[list[str]]] = {}
    for row in masked.itertuples(index=False):
        runs = out.setdefault(row.series, [])
        p = pd.Period(row.period)
        if runs and runs[-1][2] == row.reason and pd.Period(runs[-1][1]) + 1 == p:
            runs[-1][1] = row.period
        else:
            runs.append([row.period, row.period, row.reason])
    return {"masked": out}


def _provenance(spec: DynamicFactor, high: Dataset, month: pd.DataFrame, quarter: pd.DataFrame | None, caught: list[str],
                iterations: int, masked: pd.DataFrame | None = None, low: Dataset | None = None, burn: int = 0,
                refined: Mapping[str, Any] | None = None) -> Any:
    from ._capture import fingerprint
    from ._version import __version__
    from .metadata import Provenance

    used = pd.concat([month.reset_index(drop=True), quarter.reset_index(drop=True)], axis=1) if quarter is not None else month
    return Provenance(
        data_vintages={n: high.variables[n].vintage for n in spec.monthly if n in high.variables},
        spec={"type": "DynamicFactor", "monthly": list(spec.monthly), "quarterly": list(spec.quarterly), "factors": spec.factors,
              "factor_order": spec.factor_order, **({"full_sample": True} if spec.full_sample else {}),
              **({"mask": spec.mask} if spec.mask is not None else {}),
              **({"outliers": float(spec.outliers), "outlier_method": spec.outlier_method} if spec.outliers is not None else {}),
              **({} if spec.refine else {"refine": False}), **_masked_record(masked)},
        method={"type": "dynamic factor (EM, then quasi-Newton maximum likelihood; Kalman filter)" if spec.refine
                else "dynamic factor (EM, Kalman filter)", "iterations": iterations,
                **({"refine": dict(refined)} if refined else {}),
                **({"lag_history": f"{burn} months before the sample's start condition the state, from {month.index[0]}"} if burn else {})},
        sample=(str(month.index[burn]), str(month.index[-1])), nobs=len(month) - burn, dropped=0, package_version=__version__,
        data_fingerprint=fingerprint(used), warnings=tuple(caught),
        converged=bool(refined["converged"]) if refined else iterations < spec.max_iter,
        vintage_request=data_request(high, low) or {"policy": "unknown"},
    )


@dataclass(frozen=True, eq=False)
class FittedDynamicFactor(BackendResult):
    """A dynamic factor model estimated: factors, nowcasts, and the same model on newer data."""

    spec: DynamicFactor
    result: Any  # statsmodels DynamicFactorMQResults
    provenance: Any = None
    masked: pd.DataFrame | None = None  # the values set to missing (series, period, value, reason); None: no mask or outlier rule
    transformations: Mapping[str, str] | None = None  # how each series was made when the parameters were estimated (None: not recorded)

    needs_backend: ClassVar[bool] = True  # nowcasts and news call statsmodels' DynamicFactorMQResults: kept when pickled; projects recompute it
    update_policies: ClassVar[tuple[str, ...]] = ("refit", "frozen")  # see UPDATE_POLICIES

    @property
    def parameter_fingerprint(self) -> str:
        """A short hash of the estimated parameters (loadings, factor VAR, idiosyncratic terms): the same after
        ``update`` with frozen parameters, different after a refit."""
        return parameter_fingerprint(pd.Series(np.asarray(self.result.params, float), index=[str(n) for n in self.result.model.param_names]))

    @property
    def backend_result(self) -> Any:
        """The library's own result object (``result``)."""
        return self.result

    @property
    def factors(self) -> pd.DataFrame:
        """The smoothed factors, month by month."""
        from .adapters.base import to_axes

        raw = self.result.factors.smoothed
        frame = to_axes(raw, pd.PeriodIndex(raw.index, freq="M") if not isinstance(raw.index, pd.PeriodIndex) else raw.index)
        frame.columns = self._factor_labels(frame.shape[1])
        frame.index.name = "time"
        return frame

    def _factor_labels(self, k: int) -> list[str]:
        """"factor 1", "factor 2"... for a number of factors; the blocks' own names for a block structure."""
        if isinstance(self.spec.factors, Mapping):
            return [str(f) for f in self.result.model.factor_names]
        return [f"factor {i + 1}" for i in range(k)]

    @property
    def loadings(self) -> pd.DataFrame:
        """How much each series moves with each factor."""
        params = self.result.params
        factor_names = list(self.result.model.factor_names)
        names = [*self.spec.monthly, *self.spec.quarterly]
        rows = {n: [float(params.get(f"loading.{f}->{n}", np.nan)) for f in factor_names] for n in names}
        return pd.DataFrame.from_dict(rows, orient="index", columns=self._factor_labels(len(factor_names)))

    @property
    def stats(self) -> dict[str, float]:
        return {"loglike": float(self.result.llf), "nobs": float(self.result.nobs),
                "iterations": float(self.provenance.method.get("iterations", 0) if self.provenance else 0)}

    @property
    def _refined(self) -> dict[str, Any]:
        return dict((getattr(self.provenance, "method", None) or {}).get("refine") or {})

    def _end_month(self, through: Any) -> pd.Period:
        if through is None:
            last = statsmodels_adapter.dynamic_factor_index(self.result)[-1]
            return pd.Period(str(last), freq="M").asfreq("Q").asfreq("M", "e")
        return pd.Period(str(through)).asfreq("M", "e")

    def _after(self, variable: str, frame: pd.DataFrame | pd.Series) -> Any:
        """The rows of a monthly prediction after ``variable``'s last observation: by quarter for a quarterly series."""
        frame = frame.copy()
        frame.index = pd.PeriodIndex(frame.index, freq="M")
        observed = pd.DataFrame(statsmodels_adapter.original_endog(self.result.model))[variable].dropna()
        last = pd.Period(str(observed.index[-1]), freq="M") if len(observed) else None
        if variable in self.spec.quarterly:
            quarters = frame[np.asarray(frame.index.month) % 3 == 0]
            quarters.index = quarters.index.asfreq("Q")
            return quarters[quarters.index > last.asfreq("Q")] if last is not None else quarters
        return frame[frame.index > last] if last is not None else frame

    @api("pymetrix:fitted_dynamic_factor.nowcast")
    def nowcast(self, variable: str, through: Any = None) -> pd.Series:
        """``variable`` for each period after its last observation, through the quarter of the latest month (or
        ``through``): quarterly series by quarter, monthly series by month. Uses all the data (smoothed estimates),
        so it equals the ``after`` value of ``news``. A model fitted (or updated) on quarterly data whose active sample
        ends before their figures do was given the months through the quarter after the sample's end only, so that
        quarter is the one nowcast (the provenance's ``spec["nowcast"]`` says so); for a strict real-time exercise use
        data as of a day (``as_of``)."""
        end = self._end_month(through)
        return self._after(variable, self.result.get_prediction(end=end, information_set="smoothed").predicted_mean[variable])

    @renamed_arguments(level="coverage")
    @api("pymetrix:fitted_dynamic_factor.nowcast_density", version=2)
    def nowcast_density(self, variable: str, through: Any = None, coverage: float = 0.9) -> NowcastDensity:
        """The nowcast (as ``nowcast``) with its standard error and a ``coverage`` interval: statsmodels' own variance of
        the smoothed prediction (``get_prediction(...).var_pred_mean``), the uncertainty of the factors and the
        idiosyncratic terms given all the data. The parameters are taken as known (their estimation error is not in
        it), so the bands are narrower than the nowcast's error out of sample: check them with a backtest."""
        from ._api import check_coverage

        check_coverage(coverage)
        end = self._end_month(through)
        pred = self.result.get_prediction(end=end, information_set="smoothed")
        mean = pred.predicted_mean
        j = list(mean.columns).index(variable)
        var = np.asarray(pred.var_pred_mean, dtype=float)
        var = var[:, j, j] if var.ndim == 3 else (var[:, j] if var.ndim == 2 else var)
        frame = pd.DataFrame({"forecast": mean[variable].to_numpy(), "se": np.sqrt(np.clip(var, 0.0, None))}, index=mean.index)
        frame = self._after(variable, frame)
        source = "the Kalman smoother's prediction variance (statsmodels), parameters taken as known"
        return NowcastDensity(variable, frame["forecast"].rename(variable), frame["se"], coverage, source,
                              density_provenance(self, source, coverage))

    def update(self, low: Dataset | None, high: Dataset, *, as_of: Any = None, refit: bool = False) -> FittedDynamicFactor:
        """The same model (parameters unchanged) on newer data: for nowcasts as new figures arrive, and for news. The
        Kalman filter and smoother run on the new data, so the state (the factors) and the nowcasts move while the
        parameters, and ``parameter_fingerprint``, stay as estimated; the provenance records the new data's sample,
        fingerprint and cut-off. ``as_of``: the data as known on that day (``Dataset.as_of``). ``refit=True``: a new fit
        of the same specification on the data instead (``spec.fit``); this one is unchanged either way."""
        from ._capture import capture

        low, high = updated_data(low, high, as_of)
        if refit:
            return self.spec.fit(low, high)
        month, quarter, masked, burn = self.spec._inputs(low, high)
        with capture() as caught, statsmodels_adapter.ADAPTER.run(self.spec.adapter_spec) as run:
            result = run.call("apply", self.result.apply, month, endog_quarterly=quarter)
        # the new data's sample and fingerprint; the parameters, and whether their estimation converged, are the fit's
        old = self.provenance
        iterations = int((old.method or {}).get("iterations", 0))
        prov = with_backend(_provenance(self.spec, high, month, quarter, caught, iterations, masked, low, burn), run.record)
        prov = replace(prov, method={**prov.method, "parameters": f"estimated on {old.sample[0]} to {old.sample[1]}, not re-estimated"},
                       converged=old.converged)
        return FittedDynamicFactor(self.spec, result, _with_nowcast_note(prov, low, high, self.spec.quarterly), masked, self.transformations)

    def news(self, previous: FittedDynamicFactor, variable: str, period: Any = None) -> News:
        """How the new figures in this model's data, compared with ``previous`` (an earlier ``update``), moved the
        nowcast of ``variable`` for ``period`` (default: the quarter of the latest month)."""
        end = self._end_month(period)
        raw = self.result.news(previous.result, impact_date=end, impacted_variable=variable, comparison_type="previous",
                               revisions_details_start=True)  # each revised figure's impact, not only their sum
        details = raw.details_by_impact.reset_index()
        details = details[["update date", "updated variable", "observed", "forecast (prev)", "news", "weight", "impact"]].copy()
        details.columns = ["period", "series", "observed", "expected", "news", "weight", "impact"]
        details["period"] = details["period"].astype(str)
        before = float(np.asarray(raw.prev_impacted_forecasts.loc[end, variable]).ravel()[0])
        after = float(np.asarray(raw.post_impacted_forecasts.loc[end, variable]).ravel()[0])
        revisions = raw.revision_impacts
        revised = float(np.nan_to_num(np.asarray(revisions.loc[end, variable], dtype=float).ravel()[0])) if revisions is not None and len(revisions) else 0.0
        revision_details = _revision_details(raw, revised)
        label = str(end.asfreq("Q")) if variable in self.spec.quarterly else str(end)
        details, revised, note = _reconciled(details, revised, before, after, f"{variable} {label}")
        if note:
            revision_details = revision_details.assign(impact=np.nan)
        from ._capture import derived_provenance

        old = getattr(previous, "provenance", None)
        prov = derived_provenance(self.provenance, news={"type": "news decomposition (Banbura and Modugno 2014; statsmodels)",
                                  "variable": variable, "period": label,
                                  "previous data": {"sample": list(old.sample) if old is not None and old.sample else None,
                                                    "fingerprint": old.data_fingerprint if old is not None else None,
                                                    "asked for": getattr(old, "vintage_request", None)}})
        return News(variable, label, before, after, details.reset_index(drop=True), revised, prov, note, revision_details,
                    "all figures at once (the Kalman filter's weights, parameters held fixed); revisions before the new figures")

    def summary(self) -> Table:
        notes = [f"Dynamic factor model: {self.spec._describe_factors()}, VAR({self.spec.factor_order}); monthly "
                 f"{', '.join(self.spec.monthly)}" + (f"; quarterly {', '.join(self.spec.quarterly)}" if self.spec.quarterly else ""),
                 f"Log likelihood: {self.result.llf:.3f}",
                 f"EM iterations: {int(self.stats['iterations'])}"
                 + (f", then quasi-Newton maximum likelihood ({int(self._refined.get('iterations', 0))} iterations)" if self._refined else "")
                 + ("" if not self.provenance or self.provenance.converged else " (did not converge)")]
        history = (getattr(self.provenance, "method", None) or {}).get("lag_history")
        if history:
            notes.append(f"Lag history: {history}")
        cut = cutoff_text(getattr(self.provenance, "vintage_request", None))
        if cut:
            notes.append(cut)
        historical_note = (getattr(self.provenance, "spec", None) or {}).get("nowcast")
        if historical_note:
            notes.append(f"Nowcast: {historical_note}; the months after that quarter are left out (as_of data for a strict "
                         "real-time exercise)")
        if self.spec.full_sample:
            notes.append("Full sample: each series from its first month, EM treating the months before a series starts as missing")
        if self.spec.mask is not None or self.spec.outliers is not None:
            from .nowcast_masks import describe

            notes.append(describe(self.masked, self.spec.mask))
            if self.spec.outliers is not None:
                notes.append(f"Outliers: values more than {float(self.spec.outliers):g} {self.spec.outlier_method.upper()}s from the "
                             "median set to missing")
        return Table.from_frame(self.loadings, title="Factor loadings", notes=notes)

    def plot(self) -> Any:
        from .figures import Figure, Line, Panel

        frame = self.factors
        frame.index = pd.PeriodIndex(frame.index, freq="M") if not isinstance(frame.index, pd.PeriodIndex) else frame.index
        return Figure(tuple(Panel((Line(frame[c], c),), title=c) for c in frame.columns), title="Factors (smoothed)")

    def __repr__(self) -> str:
        return (f"<FittedDynamicFactor: {self.spec._describe_factors()}, {len(self.spec.monthly)} monthly and "
                f"{len(self.spec.quarterly)} quarterly series>")

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


REVISION_COLUMNS = ["period", "series", "previous", "revised", "revision", "weight", "impact"]


def _revision_details(raw: Any, total: float) -> pd.DataFrame:
    """Each revised figure's impact (statsmodels' ``revision_details_by_impact``): period, series, previous and revised
    value, the revision, its weight and impact. Impacts statsmodels leaves grouped, or that the rows do not account for,
    are a row "other revisions", so the rows add up to the revisions' total."""
    try:
        frame = raw.revision_details_by_impact.reset_index()
    except (AttributeError, KeyError, ValueError):
        frame = pd.DataFrame()
    if len(frame):
        frame = frame[["revision date", "revised variable", "observed (prev)", "revised", "revision", "weight", "impact"]].copy()
        frame.columns = ["period", "series", "previous", "revised", "revision", "weight", "impact"]
        frame["period"] = frame["period"].astype(str)
        frame["series"] = frame["series"].astype(str)
    else:
        frame = pd.DataFrame(columns=REVISION_COLUMNS)
    rest = total - float(frame["impact"].astype(float).sum()) if len(frame) else total
    if abs(rest) > 1e-12 * (1.0 + abs(total)):
        frame = pd.concat([frame, pd.DataFrame([{"period": "", "series": "other revisions", "impact": rest}])], ignore_index=True)
    return frame.reset_index(drop=True)


def _reconciled(details: pd.DataFrame, revisions: float, before: float, after: float, what: str
                ) -> tuple[pd.DataFrame, float, str]:
    """The impacts and revisions when they add up to ``after - before`` (to a relative 1e-6); otherwise missing, with a
    note saying by how much they failed: a breakdown that does not add up is not reported."""
    impacts = float(details["impact"].sum())
    total, parts = after - before, impacts + revisions
    if np.isfinite(parts) and abs(parts - total) <= 1e-6 * (1.0 + abs(before) + abs(after)):
        return details, revisions, ""
    details = details.copy()
    details["impact"] = np.nan
    from .metadata import NEWS_UNAVAILABLE

    note = (f"{NEWS_UNAVAILABLE} for {what}: the new figures' impacts ({impacts:+.6g}) "
            f"and revisions ({revisions:+.6g}) add up to {parts:+.6g}, not the change in the nowcast ({total:+.6g}); "
            "the nowcasts before and after are reported, the impacts are not")
    return details, float("nan"), note


@dataclass(frozen=True, eq=False)
class News:
    """How new figures moved a nowcast: ``after - before`` is the sum of the ``details`` impacts plus ``revisions``.
    When the backend's breakdown does not add up, the impacts and ``revisions`` are missing and ``note`` says why."""

    variable: str
    period: str
    before: float
    after: float
    details: pd.DataFrame  # one row per new figure: period, series, observed, expected, news, weight, impact
    revisions: float = 0.0  # the impact of revised earlier figures
    provenance: Any = field(default=None, repr=False)  # the updated model's, with the comparison under its method (pymetrix.metadata.Provenance)
    note: str = ""  # set when the breakdown is unavailable (it did not add up to the change)
    revision_details: Any = field(default=None, repr=False)  # one row per revised figure (period, series, previous, revised, revision, weight, impact)
    order: str = ""  # how the figures were taken: all at once (a factor model) or one at a time, in a stated order (bridge, MIDAS)
    shapley: Any = field(default=None, repr=False)  # order-free split (bridge, MIDAS, asked for): player, kind, released, figures, series, shapley, ordered, se
    shapley_method: str = ""  # how the Shapley values were found: exact (every subset) or sampled (draws, seed)

    @property
    def available(self) -> bool:
        """Whether the breakdown (impacts and revisions) adds up to the change and is reported."""
        return not self.note

    def _result_cautions(self) -> tuple[str, ...]:
        """``note``, when the breakdown is unavailable: said above every tab of the window (By series too, whose
        impacts are then blank) and at the top of a report that shows any of them (``metadata.result_cautions``)."""
        return (self.note,) if self.note else ()

    @property
    def by_series(self) -> pd.Series:
        """The impact of each series' new figures, added up (missing when the breakdown is unavailable)."""
        return self.details.groupby("series")["impact"].sum(min_count=1 if self.note else 0)

    @property
    def revisions_by_series(self) -> pd.Series:
        """The impact of each series' revised figures, added up; they add up to ``revisions`` (missing when the breakdown
        is unavailable). Empty when nothing was revised (or for news made before revisions were split by series)."""
        frame = self.revision_details
        if frame is None or not len(frame):
            return pd.Series(dtype=float, name="impact")
        return frame.groupby("series", sort=False)["impact"].sum(min_count=1 if self.note else 0)

    def revisions_table(self) -> Table:
        """Each revised figure: its previous and revised value, the revision, its weight and its impact on the nowcast."""
        frame = self.revision_details if self.revision_details is not None else pd.DataFrame(columns=REVISION_COLUMNS)
        notes = [f"Revisions in all: {self.revisions:+.4g}" if self.available else "Breakdown unavailable"]
        return Table.from_frame(frame.set_index("series") if len(frame) else frame, title=f"Revisions: {self.variable} {self.period}",
                                notes=notes)

    def shapley_table(self) -> Table:
        """The order-free split beside the ordered one: each release's (or figure's) and each series' revisions' Shapley
        value (its impact averaged over every order they could have been added in), its impact in publication order, and
        the sampling standard error when the orders were sampled. Both columns add up to the change in the nowcast."""
        if self.shapley is None:
            raise SpecificationError("no order-free split: ask for it with news(..., shapley=True) (bridge equations and MIDAS)")
        frame = self.shapley
        notes = [f"Shapley values: {self.shapley_method}" if self.shapley_method else "Shapley values"]
        if self.available and len(frame):
            notes.append(f"Shapley values add up to {frame['shapley'].sum():+.4g}; impacts in publication order to "
                         f"{frame['ordered'].sum():+.4g}")
        else:
            notes.append("Breakdown unavailable")
        return Table.from_frame(frame.set_index("player") if len(frame) else frame, title=f"Order-free news: {self.variable} {self.period}",
                                notes=notes)

    def _requests(self) -> tuple[Any, Any]:
        """Which data the nowcast before and after were made from (their vintage requests; None: not recorded)."""
        prov = self.provenance
        if prov is None:
            return None, None
        news = (prov.method or {}).get("news") if isinstance(prov.method, Mapping) else None
        before = ((news or {}).get("previous data") or {}).get("asked for")
        return before, getattr(prov, "vintage_request", None)

    def summary(self) -> Table:
        notes = [f"{self.variable} for {self.period}: {self.before:.4g} before, {self.after:.4g} after "
                 f"(revision {self.after - self.before:+.4g}; " +
                 (f"from revised data {self.revisions:+.4g})" if self.available else "breakdown unavailable)")]
        if self.note:
            notes.append(self.note)
        if self.order:
            notes.append(f"Figures taken {self.order}")
        by = self.revisions_by_series
        if len(by) and self.available:
            notes.append("Revisions by series: " + "; ".join(f"{k} {v:+.4g}" for k, v in by.items()))
        if self.shapley is not None and len(self.shapley) and self.available:
            notes.append("Order-free (Shapley) impacts: " + "; ".join(f"{r.player} {r.shapley:+.4g}" for r in self.shapley.itertuples())
                         + f" ({self.shapley_method.split(':')[0]})")
        before, after = self._requests()
        days = [r.get("date") if cutoff_text(r) else None for r in (before, after)]
        if any(days):
            notes.append(f"Target {self.period}; before: data as known on {days[0] or 'the day not recorded'}, after: data as known on "
                         f"{days[1] or 'the day not recorded'}")
            hows = list(dict.fromkeys(t for t in (cutoff_text(before, day=False), cutoff_text(after, day=False)) if t))
            notes.append(f"The data: {hows[0]}" if len(hows) == 1 else
                         f"The data before: {cutoff_text(before, day=False)}; after: {cutoff_text(after, day=False)}")
        return Table.from_frame(self.details.set_index("series"), title=f"News: {self.variable} {self.period}", notes=notes)

    def __repr__(self) -> str:
        return f"<News {self.variable} {self.period}: {self.before:.4g} -> {self.after:.4g}>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


@api("pymetrix:nowcast.combine")
def combine(nowcasts: Mapping[str, pd.Series], weights: Mapping[str, float] | None = None) -> pd.Series:
    """A weighted average of nowcasts from several models (equal weights unless given; weights are normalised).
    Inverse mean squared errors from a backtest are a common choice of weights."""
    if not nowcasts:
        raise SpecificationError("give the nowcasts to combine")
    names = list(nowcasts)
    w = np.array([float((weights or {}).get(n, 1.0)) for n in names])
    if np.any(w < 0) or w.sum() == 0:
        raise SpecificationError("weights must be non-negative and not all zero")
    frame = pd.concat([nowcasts[n].rename(n) for n in names], axis=1)
    return (frame * (w / w.sum())).sum(axis=1, min_count=len(names)).rename("combined")


renamed_call("pymetrix:fitted_bridge.nowcast_density", 1, level="coverage")
renamed_call("pymetrix:fitted_dynamic_factor.nowcast_density", 1, level="coverage")
