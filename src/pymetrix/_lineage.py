"""Forecast lineage: a forecast keeps the provenance of the fit that made it, with what the forecast itself used.

Three things are told apart, as a forecast's record and a stored round's show them:

- the fit's sample: ``provenance.sample`` (and ``rows``), the rows the model was estimated on;
- the forecast periods: ``provenance.method["forecast"]["periods"]``;
- the input data cutoff: ``provenance.method["forecast"]["data_end"]``, the last period of the data given to the
  forecast in which any of the model's variables is observed before the first forecast period. It can be later than
  the fit's sample (a model estimated to 2019Q4 and forecast from data to 2024Q4).

Apart from the data up to that cutoff (``record["data"]``), ``record["inputs"]`` keeps the other series the model read
for the forecast periods, such as an assumed path of an exogenous variable: for each, the largest lag it is read at, the
periods with values in the window read (from as far before the forecast as that lag reaches, and as far after it as a
lead reaches: ``lead``) and a fingerprint of its values there, so two rounds that differ only in an assumption can say
so. An equation with ARMA errors (or a GARCH variance) forecasts from its errors' recursion, which runs from the first
estimation period, so its past residuals, and through them every input's values since then, move the forecast: the
window read then starts at the fit's first estimation period (less the lag), recorded as ``error_history_from``.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .data import Dataset
from .metadata import Provenance

# False inside a loop that keeps only the numbers of the filters and solutions it runs (the draws of a posterior
# forecast): their records of the data read are left out, and the loop's own result keeps the record
_RECORDING: ContextVar[bool] = ContextVar("pymetrix_lineage_recording", default=True)


def recording() -> bool:
    """Whether filters and solutions record the data they read (see ``unrecorded``)."""
    return _RECORDING.get()


@contextmanager
def unrecorded() -> Iterator[None]:
    """Within the block, filters and solutions skip their records of the data they read: for internal loops that
    keep only the numbers of each run and record the data once in their own result."""
    token = _RECORDING.set(False)
    try:
        yield
    finally:
        _RECORDING.reset(token)


# arguments of a forecast method recorded as they were given (numbers, text and flags; spans as text); the coverage
# also when left at its default, so the intervals' meaning is never lost
_RECORDED = ("coverage", "dynamic", "draws", "seed", "horizon", "uncertainty", "scenario")


# what a forecast's intervals reflect, in its metadata (``meta.extra["uncertainty"]``) and above its table and graph
SHOCKS_ONLY = "shock uncertainty only"
SHOCKS_AND_PARAMETERS = "shock and parameter uncertainty"


def intervals(alpha: float, uncertainty: str) -> dict[str, Any]:
    """A forecast's metadata on its intervals: their coverage and what they reflect."""
    return {"coverage": 1 - alpha, "uncertainty": uncertainty}


def intervals_text(obj: Any) -> str | None:
    """What a forecast's intervals are, for above its table and graph: "80% prediction intervals · shock uncertainty
    only". None for data that are not a forecast with intervals, or a forecast that does not say."""
    frame = getattr(obj, "frame", None)
    if frame is None or not any(str(c).endswith("_lower") or c == "lower" for c in frame.columns):
        return None
    extra = dict(getattr(getattr(obj, "meta", None), "extra", None) or {})
    record = obj.record if isinstance(obj, Forecast) else {}
    coverage = record.get("coverage", extra.get("coverage"))
    uncertainty = extra.get("uncertainty")
    if not isinstance(coverage, (int, float)) or isinstance(coverage, bool) or not 0 < coverage < 1:
        return None
    level = f"{100 * coverage:.1f}".rstrip("0").rstrip(".")
    return f"{level}% prediction intervals" + (f" · {uncertainty}" if isinstance(uncertainty, str) and uncertainty else "")


@dataclass(frozen=True, eq=False, repr=False)
class Forecast(Dataset):
    """A forecast's paths (a ``Dataset``) with the provenance of the fit that made them: the fit's own, with a
    ``forecast`` entry under its method (the method that forecast, the periods, the input data's cutoff and the
    settings). ``ForecastRound.from_forecast`` and ``ForecastStore`` keep it."""

    provenance: Provenance | None = None

    @property
    def fit_sample(self) -> tuple[str, str] | None:
        """The rows the model was estimated on (first and last period)."""
        return self.provenance.sample if self.provenance is not None else None

    @property
    def record(self) -> dict[str, Any]:
        """What the forecast used: the method, its periods, the input data's cutoff and the settings."""
        method = self.provenance.method if self.provenance is not None else {}
        return dict(method.get("forecast") or {})

    def __repr__(self) -> str:
        rec = self.record
        periods = " to ".join(rec.get("periods") or ()) or "?"
        fit = " to ".join(self.fit_sample) if self.fit_sample else "?"
        return f"<Forecast {periods} by {rec.get('by', '?')}, fitted on {fit}, data to {rec.get('data_end') or '?'}>"


def _variables(frame: pd.DataFrame) -> list[str]:
    suffixes = ("_se", "_lower", "_upper", "_sd", "_median")
    return [c for c in frame.columns if not str(c).endswith(suffixes)]


def _data_end(data: Any, names: list[str], first: Any) -> str | None:
    if not isinstance(data, Dataset) or data.time_axis is None or first is None:
        return None
    present = [n for n in names if n in data.names]
    if not present:
        return None
    observed = data.frame[present].dropna(how="all")
    try:
        before = observed.index[observed.index < first]
    except TypeError:  # an index of another kind than the forecast's
        return None
    return str(before[-1]) if len(before) else None


def _own_end(own: Any, first: Any) -> str | None:
    """The last observed period before ``first`` of the series or frame a fit keeps (not a dataset)."""
    if not isinstance(own, (pd.Series, pd.DataFrame)) or first is None or not isinstance(own.index, pd.PeriodIndex):
        return None
    observed = own.dropna() if isinstance(own, pd.Series) else own.dropna(how="all")
    try:
        before = observed.index[observed.index < first]
    except (TypeError, ValueError):
        return None
    return str(before[-1]) if len(before) else None


def _input_record(data: Any, names: list[str], data_end: str | None) -> dict[str, Any] | None:
    """The data the forecast was given, as far as it used it: its vintage request and a fingerprint of the model's
    variables up to the cutoff (the same data gives the same fingerprint)."""
    if not isinstance(data, Dataset) or data.time_axis is None:
        return None
    from ._capture import data_fingerprint

    present = [n for n in names if n in data.names]
    rows = data.frame.index if data_end is None else data.frame.index[data.frame.index <= pd.Period(data_end, freq=data.frame.index.freq)] \
        if isinstance(data.frame.index, pd.PeriodIndex) else data.frame.index
    return {"vintage_request": dict(data.meta.vintage) if data.meta.vintage else None,
            "fingerprint": data_fingerprint(data, present or None, rows)}


def _model_series(fit: Any) -> dict[str, int]:
    """The data series a fit reads, each with the largest lag it reads it at (0: only in the same period): those its
    provenance records vintages for, an equation's series and the series of exogenous expressions (a VAR's or VECM's
    ``exog``). Every lag, a difference's or a moving window's included, sits on a series name in the expression."""
    return {n: lag for n, (lag, _) in _model_reach(fit).items()}


def _model_reach(fit: Any) -> dict[str, tuple[int, int]]:
    """``_model_series`` with, for each series, the largest lead it is read at too (0: none): ``cost[+1]`` reads the
    period after the forecast's last for that period's forecast."""
    from .expr import Expr, parse_expression

    lags: dict[str, int] = {n: 0 for n in dict(getattr(getattr(fit, "provenance", None), "data_vintages", None) or {})
                            if isinstance(n, str)}
    leads: dict[str, int] = {}

    def read(expr: Any, keep: Any = None) -> None:
        if isinstance(expr, Expr):
            for ref in expr.refs():
                if keep is None or ref.id in keep:
                    lags[ref.id] = max(lags.get(ref.id, 0), -ref.lag)
                    leads[ref.id] = max(leads.get(ref.id, 0), ref.lag)

    equation = getattr(fit, "equation", None)
    listed = getattr(equation, "variables", None)
    if callable(listed):  # an Equation: its series (not the grouping names of fe() and C()) and the lags it reads
        series = {n for n in listed() if isinstance(n, str)}
        lags.update({n: lags.get(n, 0) for n in series})
        read(getattr(equation, "lhs", None), series)
        if getattr(equation, "form", None) == "linear":
            for term in getattr(equation, "terms", None) or ():
                read(getattr(term, "expr", None), series)
        else:
            read(getattr(equation, "rhs", None), series)
    for owner in (fit, getattr(fit, "spec", None)):
        for field in ("exog", "exog_coint"):
            exprs = getattr(owner, field, None)
            if isinstance(exprs, str):
                exprs = [exprs]
            if isinstance(exprs, (list, tuple)):  # expressions the fit already read, so they parse
                for e in exprs:
                    if isinstance(e, str):
                        parsed = parse_expression(e)
                        lags.update({n: lags.get(n, 0) for n in parsed.variables()})
                        read(parsed)
    return {n: (lag, leads.get(n, 0)) for n, lag in lags.items()}


def _error_history_from(fit: Any) -> str | None:
    """Where the residual history an error model's forecast reads starts: the fit's first estimation period, for an
    equation with ARMA errors or a GARCH variance (``timeseries.forecast`` runs the errors' recursion from there, so the
    MA terms' innovations, the AR terms' residuals and the variance all depend on the data since then); None otherwise."""
    if not getattr(getattr(fit, "equation", None), "has_error_model", False):
        return None
    sample = getattr(getattr(fit, "provenance", None), "sample", None)
    return str(sample[0]) if sample else None


def _span_inputs(fit: Any, data: Any, targets: set[str], periods: pd.Index) -> dict[str, Any] | None:
    """The input series the forecast read for its periods (the exogenous assumptions, not the forecast variables):
    for each, the largest lag it is read at, the periods with values in the window read (the forecast periods and,
    for a lag, the periods before them that it reaches back to: ``cost[-1]`` reads 2025Q4 for 2026Q1; for a lead,
    ``lead`` and the periods after them it reaches: ``cost[+1]`` reads 2027Q1 for 2026Q4) and a fingerprint of its
    values there. With an error model the window starts at the fit's first estimation period, less the lag
    (``error_history_from``): its residuals there feed the forecast. ``{}``: the model reads no other series; None: it
    does but the forecast was given no dataset to read them from."""
    inputs = {n: reach for n, reach in sorted(_model_reach(fit).items()) if n not in targets}
    if not isinstance(data, Dataset) or data.time_axis is None:
        return {} if not inputs else None
    from ._capture import data_fingerprint

    index = data.frame.index
    if not len(periods):
        return {}
    try:
        span = (index >= periods[0]) & (index <= periods[-1])
    except (TypeError, ValueError):  # an index of another kind than the forecast's
        return None
    history = _error_history_from(fit)
    start = periods[0]
    if history is not None and isinstance(index, pd.PeriodIndex) and isinstance(start, pd.Period):
        try:
            start = min(start, pd.Period(history, freq=start.freq))
        except (TypeError, ValueError):  # a sample not read as the forecast's periods: the forecast span alone
            history = None
    else:
        history = None
    out: dict[str, Any] = {}
    for name, (lag, lead) in inputs.items():
        if name not in data.names:
            continue
        if (lag or lead or history) and isinstance(index, pd.PeriodIndex) and isinstance(start, pd.Period):  # by the calendar
            rows = index[(index >= start - lag) & (index <= periods[-1] + lead)]
        elif (lag or lead) and span.any():  # another index: by rows
            first, last = int(np.flatnonzero(span)[0]), int(np.flatnonzero(span)[-1])
            rows = index[max(0, first - lag):last + 1 + lead]
        else:
            rows = index[span]
        observed = data.frame.loc[rows, name].dropna()
        out[name] = {"lag": lag, "periods": [str(observed.index[0]), str(observed.index[-1])] if len(observed) else None,
                     "fingerprint": data_fingerprint(data, [name], rows) if len(rows) else None}
        if history is not None:
            out[name]["error_history_from"] = history
        if lead:  # recorded only when read (a record without one reads as before)
            out[name]["lead"] = lead
    return out


def forecast_provenance(fit: Any, out: Any, by: str, data: Any = None, settings: dict[str, Any] | None = None) -> Provenance | None:
    """The fit's provenance with a ``forecast`` record for the paths in ``out``: None when the fit has none."""
    from ._capture import derived_provenance
    from ._serial import to_jsonable

    base = getattr(fit, "provenance", None)
    if not isinstance(base, Provenance):
        return None
    frame = out.frame
    first = frame.index[0] if len(frame.index) else None
    target = ((out.meta.extra or {}).get("target") or getattr(getattr(fit, "equation", None), "dependent", None)  # an equation's
              or getattr(fit, "dependent", None))  # a univariate model's (ARIMA, exponential smoothing, ...)
    fitted = [v for v in (getattr(fit, "variables", None) or ()) if isinstance(v, str)]
    names = [target] if isinstance(target, str) and target else fitted or _variables(frame)
    data_end = _data_end(data, names, first)
    if data_end is None:  # forecast from the fit's own series (no data given): where that ends
        data_end = _own_end(getattr(fit, "data", None), first)
    record: dict[str, Any] = {"by": by, "periods": [str(frame.index[0]), str(frame.index[-1])] if len(frame.index) else None,
                              "data_end": data_end}
    record.update({k: to_jsonable(v) for k, v in (settings or {}).items() if v is not None})
    given = _input_record(data, names, data_end)
    if given is not None:
        record["data"] = given
    targets = {n for n in (*names, *_variables(frame)) if isinstance(n, str)}
    span = _span_inputs(fit, data, targets, frame.index)
    if span is not None:  # apart from the data up to the cutoff: the assumptions read over the forecast periods
        record["inputs"] = span
    return derived_provenance(base, forecast=record)


# public as pymetrix.extension.records_forecast (provisional: may change in a minor version)
def records_forecast(method: Callable[..., Any]) -> Callable[..., Any]:
    """Decorate a fit's forecast method: a ``Dataset`` it returns becomes a ``Forecast`` carrying the fit's provenance
    and the forecast's record. Results with provenance of their own, and anything not a dataset, are returned as
    they are."""
    signature = inspect.signature(method)
    by = method.__qualname__

    @functools.wraps(method)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        out = method(self, *args, **kwargs)
        if type(out) is not Dataset:  # a Solution, a Forecast already, a table, or nothing
            return out
        try:
            bound = signature.bind(self, *args, **kwargs)
        except TypeError:
            return out
        given = bound.arguments
        settings = {k: given[k] for k in _RECORDED if k in given and isinstance(given[k], (int, float, str, bool))}
        default = signature.parameters["coverage"].default if "coverage" in signature.parameters else None
        if "coverage" not in settings and isinstance(default, (int, float)) and not isinstance(default, bool):
            settings["coverage"] = default  # the intervals' coverage, also when left at its default
        if "conditions" in given and given["conditions"]:
            settings["conditioned_on"] = sorted(str(k) for k in dict(given["conditions"]))
        prov = forecast_provenance(self, out, by, data=given.get("data"), settings=settings)
        if prov is None:
            return out
        return Forecast(out.frame, out.axes, out.variables, out.flags, out.meta, provenance=prov)

    return wrapper


# -- the lineage of a filter's estimates: the data they were made from and the tunes' sources ----------------------------
#
# A Kalman filter's or smoother's estimates (``StateSpaceSystem.filter``) are a new dataset: its series are the model's
# variables, not the data's, so neither the data's release dates (``Variable.vintage``) nor the request it answered
# (``meta.vintage``) would otherwise reach a forecast made from them. The estimates keep the data's request as their own
# ``meta.vintage`` and, under ``meta.extra["lineage"]``, a record of what made them (``filter_lineage``): the data's
# request, a fingerprint of the series read, their last observed period and each one's release date, and every tune with
# its value, standard deviation and, where given, its source (``tune_source``): the session object the value was taken
# from (a multivariate filter's potential growth), with its fingerprint, its own cutoff and its series' release dates.
# A model solution started from the estimates records all of it in its provenance (``solution_record``), which a forecast
# round, its comparison and a report's appendix read.

LINEAGE = "lineage"  # the key of a filter's record in its estimates' meta.extra


def _iso(value: Any) -> str | None:
    """A release date as text (YYYY-MM-DD), from a date, a timestamp or text."""
    if value is None:
        return None
    try:
        return str(pd.Timestamp(value).date())
    except (TypeError, ValueError):
        return str(value)


def release_dates(data: Any, names: Any = None) -> dict[str, str]:
    """The release date of each series of ``data`` read (``names``; all without), from its ``Variable.vintage``, else
    from the per-series dates of the request (``meta.vintage["vintages"]``), else from an upstream filter's record
    (``meta.extra["lineage"]``) for the estimates of a filter. Series with none, or without a value, are left out."""
    if not isinstance(data, Dataset):
        return {}
    request = dict(getattr(data.meta, "vintage", None) or {})
    by_request = request.get("vintages") if isinstance(request.get("vintages"), Mapping) else {}
    out: dict[str, str] = {}
    for name in (data.names if names is None else [n for n in names if n in data.names]):
        if not data.frame[name].notna().any():  # nothing released: no release date to report
            continue
        vintage = getattr(data.variables.get(name), "vintage", None)
        released = _iso(getattr(vintage, "released", None)) or _iso(by_request.get(name))
        if released:
            out[str(name)] = released
    upstream = (data.meta.extra or {}).get(LINEAGE) if isinstance(data.meta.extra, Mapping) else None
    if not out and isinstance(upstream, Mapping):
        out = {str(k): str(v) for k, v in dict(upstream.get("released") or {}).items()}
    return out


def _source_record(variable: str, given: Any) -> dict[str, Any] | None:
    """What a tune's value was taken from: ``given`` is the source object, or ``(name, object)``, or the name alone.
    The record names it, fingerprints the series it holds for the variable (``g_bar`` and ``g_bar_se``, else all of its
    series) and keeps its own cutoff (its ``meta.vintage``) and its series' release dates."""
    from ._capture import data_fingerprint

    name: Any = None
    obj = given
    if isinstance(given, (tuple, list)) and len(given) == 2 and isinstance(given[0], str):
        name, obj = given
    elif isinstance(given, str):
        name, obj = given, None
    if obj is None and name is None:
        return None
    record: dict[str, Any] = {"object": name or (getattr(getattr(obj, "meta", None), "title", "") or None)}
    data = obj if isinstance(obj, Dataset) else None
    if data is None and isinstance(getattr(obj, "frame", None), pd.DataFrame):  # a result holding a frame
        data = Dataset.from_frame(obj.frame) if isinstance(obj.frame.index, pd.PeriodIndex) else None
    if data is not None:
        series = [n for n in (variable, f"{variable}_se") if n in data.names] or list(data.names)
        record["series"] = series
        record["fingerprint"] = data_fingerprint(data, series)
        own = getattr(obj, "meta", None)
        request = getattr(own, "vintage", None)
        record["vintage_request"] = dict(request) if request else None
        released = release_dates(obj) if isinstance(obj, Dataset) else {}
        upstream = (own.extra or {}).get(LINEAGE) if own is not None and isinstance(own.extra, Mapping) else None
        if isinstance(upstream, Mapping):  # a filter's estimates: the release dates of the data it read
            released = {**released, **{str(k): str(v) for k, v in dict(upstream.get("released") or {}).items()}}
        record["released"] = released
    elif obj is not None:
        record["fingerprint"] = None
    return record


def tune_records(tunes: Mapping[str, Any] | None, tune_sd: Mapping[str, Any] | None = None,
                 tune_source: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Each tune as recorded: ``{"variable", "period", "value", "sd"[, "source"]}``, ``sd`` None for an exact tune and
    ``source`` what ``tune_source`` gives for the variable (``_source_record``). Read as ``StateSpaceSystem._tuned``
    reads them: a value or a ``(value, sd)`` pair by period, ``tune_sd`` one number or by period."""
    from .errors import SpecificationError

    stray = [v for v in (tune_source or {}) if v not in (tunes or {})]
    if stray:
        raise SpecificationError(f"tune_source: {', '.join(map(str, stray))} have no tunes")
    sources = {v: _source_record(str(v), s) for v, s in (tune_source or {}).items()}
    out: list[dict[str, Any]] = []
    for v, values in (tunes or {}).items():
        pairs = list(values.items()) if isinstance(values, (pd.Series, Mapping)) else list(dict(values).items())
        given = (tune_sd or {}).get(v)
        by_period = {str(k): s for k, s in dict(given).items()} if isinstance(given, (Mapping, pd.Series)) else None
        for period, x in pairs:
            value, sd = (x[0], x[1]) if isinstance(x, (tuple, list)) else (x, None)
            if given is not None:
                sd = by_period.get(str(period), sd) if by_period is not None else given
            sd = None if sd is None or float(sd) == 0 else float(sd)
            row: dict[str, Any] = {"variable": str(v), "period": str(period), "value": float(value), "sd": sd}
            if sources.get(v) is not None:
                row["source"] = sources[v]
            out.append(row)
    return out


def filter_lineage(data: Any, names: Any, by: str, tunes: Any = None, tune_sd: Any = None, tune_source: Any = None) -> dict[str, Any]:
    """The record a filter's estimates keep of what made them (see above): the data's request, a fingerprint of the
    series read (``names``), their last observed period, their release dates, and the tunes."""
    from ._capture import data_fingerprint

    read = [n for n in dict.fromkeys(names or ()) if isinstance(data, Dataset) and n in data.names]
    end = None
    if isinstance(data, Dataset) and read:
        observed = data.frame[read].dropna(how="all")
        end = str(observed.index[-1]) if len(observed) else None
    request = getattr(getattr(data, "meta", None), "vintage", None)
    return {"by": by, "vintage_request": dict(request) if request else None,
            "fingerprint": data_fingerprint(data, read) if read else None, "data_end": end,
            "series": read, "released": release_dates(data, read), "tunes": tune_records(tunes, tune_sd, tune_source)}


def with_lineage(out: Dataset, data: Any, record: Mapping[str, Any]) -> Dataset:
    """A filter's estimates ``out`` with the data's request as their own ``meta.vintage`` and the filter's record."""
    from dataclasses import replace

    request = getattr(getattr(data, "meta", None), "vintage", None)
    meta = replace(out.meta, vintage=dict(request) if request else out.meta.vintage,
                   extra={**dict(out.meta.extra or {}), LINEAGE: dict(record)})
    return Dataset(out.frame, out.axes, out.variables, out.flags, meta)


def release_vintages(data: Any, names: Any = None) -> dict[str, Any]:
    """The release dates of the data a result read, as ``Variable.vintage`` values (``Provenance.data_vintages``):
    its own series' and, for a filter's estimates, those of the data the filter read."""
    from datetime import date

    from .metadata import Vintage

    out: dict[str, Any] = {}
    if not isinstance(data, Dataset):
        return out
    for name in (data.names if names is None else [n for n in names if n in data.names]):
        vintage = getattr(data.variables.get(name), "vintage", None)
        if vintage is not None:
            out[name] = vintage
    upstream = (data.meta.extra or {}).get(LINEAGE) if isinstance(data.meta.extra, Mapping) else None
    if isinstance(upstream, Mapping):
        for name, day in dict(upstream.get("released") or {}).items():
            try:
                out.setdefault(str(name), Vintage(released=date.fromisoformat(str(day)[:10])))
            except ValueError:
                continue
    return out


def solution_record(data: Any, observed: Any, shocks: Any, periods: pd.Index, by: str) -> dict[str, Any]:
    """A model solution's ``forecast`` record (see ``forecast_provenance``) when it starts from ``data``: the periods,
    the last period of data before them, the data's request, a fingerprint of the model's variables up to then and
    their release dates, the record of the filter that made the data (its tunes and their sources), and the shock paths
    read from the data over the periods (``inputs``)."""
    from ._capture import data_fingerprint

    first = periods[0] if len(periods) else None
    names = [n for n in observed if isinstance(data, Dataset) and n in data.names]
    data_end = _data_end(data, names, first)
    record: dict[str, Any] = {"by": by, "periods": [str(periods[0]), str(periods[-1])] if len(periods) else None,
                              "data_end": data_end}
    given = _input_record(data, names, data_end)
    if given is not None:
        released = release_dates(data, names) or release_dates(data)
        given["released"] = released
        upstream = (data.meta.extra or {}).get(LINEAGE) if isinstance(data.meta.extra, Mapping) else None
        if isinstance(upstream, Mapping):
            given["lineage"] = dict(upstream)
        record["data"] = given
    inputs: dict[str, Any] = {}
    if isinstance(data, Dataset) and isinstance(data.frame.index, pd.PeriodIndex) and len(periods):
        index = data.frame.index
        rows = index[(index >= periods[0]) & (index <= periods[-1])]
        for s in shocks:
            if s in data.names and len(rows):
                seen = data.frame.loc[rows, s].dropna()
                if len(seen):
                    inputs[str(s)] = {"lag": 0, "periods": [str(seen.index[0]), str(seen.index[-1])],
                                      "fingerprint": data_fingerprint(data, [s], rows)}
    record["inputs"] = inputs
    return record
