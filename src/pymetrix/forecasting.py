"""The forecast workflow: rounds, judgement, fan charts, a store of past rounds, and backtests.

    rnd = ForecastRound.from_forecast("2026Q3 baseline", var.forecast(data, ("2026Q4", "2028Q4")), data=data)
    rnd = rnd.adjust("gdp", {"2026Q4": -0.3}, reason="strike in the ports")   # judgement, logged
    rnd.plot(data)                                                            # fan chart
    store = ForecastStore("forecasts"); store.save(rnd)
    store.compare("2026Q2 baseline", "2026Q3 baseline")                       # revisions (what changed in the notes)
    store.changes("2026Q2 baseline", "2026Q3 baseline")                       # what changed: data, model, judgement...
    store.accuracy("gdp", data)                                               # real-time track record
    store.scores("gdp", vintages, rounds=["2026Q3 baseline"], outcomes="first")  # official rounds, first releases

    bt = backtest(fit, data, ("2015Q1", "2022Q4"), horizon=8)                 # rolling-origin evaluation
    bt.accuracy(); bt.compare(other_bt, "gdp", horizon=4)                     # Diebold-Mariano
    bt.density_accuracy(); bt.evaluation()                                    # log score, CRPS, PIT; efficiency and calibration tests
    combine_forecasts({"var": bt, "ols": other_bt}, method="inverse_mse")    # a combination, evaluated as a backtest

A forecast round is the set of paths published at one time, with when it was made, the last
period of data it used, notes, its source, and every judgemental adjustment (with the path
before them). A store is a folder of rounds, so a forecasting team's history can be
compared, revised and evaluated. Backtests re-estimate a specification at each forecast
origin and forecast from there, optionally from the data as they were then (``vintages``),
so the evaluation is real-time.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from pymetrix._lazy import stats as sps

from .estimation.specification import FitSpecification

from ._api import api, call_migration, renamed_arguments, renamed_call
from ._lineage import Forecast
from .errors import DataError, NotFoundError, SpecificationError
from .output import Table
from typing import ClassVar
from ._maturity import maturity
from ._positional import positional

if TYPE_CHECKING:
    from .data import Dataset
    from .fan_charts import FanChart
    from .figures import Figure
    from .stats import TestResult

__all__ = ["Backtest", "Forecast", "ForecastRound", "ForecastStore", "backtest", "backtest_figure", "diebold_mariano", "fan_figure", "forecast_confidence_set"]

_SUFFIXES = ("_se", "_lower", "_upper", "_median")


def _periods(index: Any) -> pd.PeriodIndex:
    if isinstance(index, pd.MultiIndex):
        raise SpecificationError("forecast rounds hold time series; take one entity first (data.entity(...))")
    return pd.PeriodIndex(index)


def _now() -> str:
    """Now, as a round's creation time."""
    return datetime.now().isoformat(timespec="seconds")


def _made(made: str) -> str:
    """A round's creation time, checked: ISO 8601, kept as given."""
    try:
        datetime.fromisoformat(str(made))
    except ValueError:
        raise SpecificationError(f"made is a date and time in ISO 8601, e.g. 2026-01-10T09:00:00, not {made!r}") from None
    return str(made)


_BAND = re.compile(r"(.+)_(lo|hi)(\d+)")


def _variables(frame: pd.DataFrame) -> list[str]:
    present = {str(c) for c in frame.columns}

    def band(c: str) -> bool:  # rate_lo90 beside rate: a band of rate, not a variable
        m = _BAND.fullmatch(c)
        return m is not None and m.group(1) in present

    return [c for c in frame.columns if not c.endswith(_SUFFIXES) and not c.startswith("__") and not band(str(c))]


def _band_pcts(frame: pd.DataFrame, name: str) -> list[int]:
    """The coverages (percent, widest first) at which ``frame`` holds both ends of a band of ``name``
    (``{name}_lo90`` and ``{name}_hi90``)."""
    cols = {str(c) for c in frame.columns}
    return sorted({int(m.group(3)) for c in cols if (m := _BAND.fullmatch(c)) and m.group(1) == name and m.group(2) == "lo"
                   and f"{name}_hi{m.group(3)}" in cols}, reverse=True)


def _pct(coverage: float) -> str:
    return f"{100 * coverage:.1f}".rstrip("0").rstrip(".") + "%"


def _forecast_intervals(forecast: Any, frame: pd.DataFrame, keep: Sequence[str]) -> tuple[dict[str, Any], dict[str, pd.Series]]:
    """What a forecast's intervals are, for its round, and the columns that keep them.

    A forecast's ``{v}_lower`` and ``{v}_upper`` at its coverage are either normal (the mean plus and minus the normal
    quantile times ``{v}_se``: the standard error then gives them, and a band at any coverage, exactly) or its own
    quantiles (simulated paths, posterior draws, a bootstrap, ranges met by a truncated distribution), which no normal
    band reproduces: those are kept as ``{v}_lo{pct}`` and ``{v}_hi{pct}`` (and ``{v}_median``), so the round's fan
    draws them. Returns ``({"method", "coverage", "coverages", "uncertainty", "detail"}, columns)``; ``({}, {})`` when
    the forecast has no intervals."""
    have = [v for v in keep if f"{v}_lower" in frame.columns and f"{v}_upper" in frame.columns]
    if not have:
        return {}, {}
    meta = getattr(forecast, "meta", None)
    extra = dict(getattr(meta, "extra", None) or {})
    record = getattr(forecast, "record", None)
    record = record if isinstance(record, Mapping) else {}
    coverage = record.get("coverage", extra.get("coverage"))
    info: dict[str, Any] = {}
    if isinstance(extra.get("uncertainty"), str) and extra["uncertainty"]:
        info["uncertainty"] = extra["uncertainty"]
    if isinstance(getattr(meta, "description", None), str) and meta.description:
        info["detail"] = meta.description
    if not isinstance(coverage, (int, float)) or isinstance(coverage, bool) or not 0 < float(coverage) < 1:
        return {"method": "not recorded", **info}, {}  # intervals of unknown coverage: nothing a band can be drawn from
    coverage = float(coverage)
    z = float(sps.norm.ppf(0.5 + coverage / 2))

    def multiplier(v: str) -> float | None:
        """k when the interval is the path plus and minus k standard errors in every period (k = z: normal; a
        larger k: Student t), else None (the forecast's own quantiles)."""
        if f"{v}_se" not in frame.columns:
            return None
        mean, se = frame[v].to_numpy(float), frame[f"{v}_se"].to_numpy(float)
        lo, hi = frame[f"{v}_lower"].to_numpy(float), frame[f"{v}_upper"].to_numpy(float)
        tol = 1e-9 * max(1.0, float(np.nanmax(np.abs(mean))) if np.isfinite(mean).any() else 1.0)
        if not np.allclose(hi - mean, mean - lo, rtol=0, atol=tol, equal_nan=True):
            return None
        use = np.isfinite(se) & (se > 0) & np.isfinite(hi)
        k = float(np.median((hi[use] - mean[use]) / se[use])) if use.any() else z
        ok = np.allclose(hi, mean + k * se, rtol=0, atol=tol, equal_nan=True) and np.allclose(lo, mean - k * se, rtol=0, atol=tol, equal_nan=True)
        return k if ok else None

    ks = {v: multiplier(v) for v in have}
    if all(k is not None and abs(k - z) <= 1e-9 * z for k in ks.values()):
        return {"method": "normal", "coverage": coverage, "coverages": [], **info}, {}
    if all(k is not None for k in ks.values()):  # symmetric, wider than normal (Student t): the standard errors give it
        return {"method": "symmetric", "coverage": coverage, "coverages": [], "multiplier": {v: float(k) for v, k in ks.items()},  # type: ignore[arg-type]
                **info}, {}
    pct = 100 * coverage
    if abs(pct - round(pct)) > 1e-9:  # a band's columns name a whole percent
        return {"method": "quantiles", "coverage": coverage, "coverages": [], **info,
                "kept": f"not kept: a {_pct(coverage)} band has no whole-percent column name"}, {}
    cols: dict[str, pd.Series] = {}
    for v in have:
        cols[f"{v}_lo{round(pct)}"] = frame[f"{v}_lower"]
        cols[f"{v}_hi{round(pct)}"] = frame[f"{v}_upper"]
        if f"{v}_median" in frame.columns:
            cols[f"{v}_median"] = frame[f"{v}_median"]
    simulated = any(f"{v}_median" in frame.columns for v in have)
    return {"method": "quantiles", "coverage": coverage, "coverages": [coverage], "simulated": simulated, **info}, cols


# ---------------------------------------------------------------------------------------------
# rounds


def _forecast_label(forecast: Any) -> str:
    """How a refusal names a forecast: its title, else "the forecast"."""
    title = getattr(getattr(forecast, "meta", None), "title", "") or ""
    return f"the forecast {title!r}" if title else "the forecast"


@dataclass(frozen=True, eq=False)
class ForecastRound:
    """The forecast paths of one round, with their record: when, from which data, notes, source, judgement and the
    conditions it was made under (a conditional forecast's paths and ranges, or a model plan's holds)."""

    name: str
    paths: pd.DataFrame  # PeriodIndex x columns: each variable, and optionally {variable}_se
    made: str = field(default_factory=lambda: _now())
    data_end: str | None = None  # the last period of actual data the forecast used
    notes: str = ""
    adjustments: tuple[dict[str, Any], ...] = ()  # {variable, period, base, value, reason}
    source: Mapping[str, Any] = field(default_factory=dict)
    base: pd.DataFrame | None = field(default=None, repr=False)  # the paths before judgement
    history: pd.DataFrame | None = field(default=None, repr=False)  # recent actual values, for charts (from_forecast's data)
    conditions: tuple[dict[str, Any], ...] = ()  # {variable or shock, period, value or lower/upper[, shocks]}
    provenance: Any = field(default=None, repr=False)  # the forecast's (a model solution's), else its data's, with the round and its judgement (pymetrix.metadata.Provenance)
    labels: Mapping[str, Mapping[str, str]] = field(default_factory=dict)  # {variable: {"label", "units"}}, from the data: for charts
    # what the intervals are: {"method": "normal" | "quantiles", "coverage", "coverages" (those kept as {v}_lo{pct} and
    # {v}_hi{pct} columns of paths), "simulated", "uncertainty", "detail", "judgement"}; {} when not recorded (a round
    # saved before 0.1.0a26, or made from paths alone): its fan is then a normal approximation, and says so
    intervals: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # a round owns its state: frames and records are copied in, so a round made from another (judgement, a
        # reload) never shares a frame or a condition with it, and editing one cannot rewrite the other's record
        from copy import deepcopy

        paths = self.paths.copy()
        paths.index = _periods(paths.index)
        object.__setattr__(self, "paths", paths)
        object.__setattr__(self, "base", paths[self.variables].copy() if self.base is None else self.base.copy())
        if self.history is not None:
            object.__setattr__(self, "history", self.history.copy())
        object.__setattr__(self, "adjustments", tuple(deepcopy(dict(a)) for a in self.adjustments))
        object.__setattr__(self, "conditions", tuple(deepcopy(dict(c)) for c in self.conditions))
        object.__setattr__(self, "source", deepcopy(dict(self.source)))
        object.__setattr__(self, "labels", {k: dict(v) for k, v in dict(self.labels).items()})
        object.__setattr__(self, "intervals", deepcopy(dict(self.intervals or {})))

    @classmethod
    @api()
    def from_forecast(cls, name: str, forecast: Any, variables: Sequence[str] | None = None, data: Dataset | None = None,
                      notes: str = "", source: Mapping[str, Any] | None = None, as_name: str | None = None,
                      conditions: Sequence[Mapping[str, Any]] | None = None, made: str | None = None) -> ForecastRound:
        """A round from a forecast: an equation's (``as_name`` names its variable), a VAR's or Bayesian VAR's, or a
        model ``Solution`` (give ``variables`` and keep only the forecast periods). ``data`` sets ``data_end``.

        The round records the conditions the forecast was made under: a VAR's conditional forecast's (exact values and
        ranges, and the shocks that met them) or a model plan's holds and ranges, read from the forecast; or give
        ``conditions`` as rows such as ``{"variable": "r", "period": "2026Q1", "value": 2.0}`` or ``{"variable": "pi",
        "period": "2026Q1", "lower": 3.0, "upper": 4.0}``.

        ``made`` is when the round was made (ISO 8601, e.g. ``"2026-01-10T09:00:00"``); None: now. Make forecast round
        records it with the step, so a project or script made from the step keeps the round's original time."""
        frame = forecast.frame if hasattr(forecast, "frame") else pd.DataFrame(forecast)
        if "forecast" in frame.columns:  # a single equation's forecast
            target = as_name or (forecast.meta.extra.get("target") if hasattr(forecast, "meta") else None)
            if not target:
                raise SpecificationError("give as_name= for an equation's forecast (the name of the variable it forecasts)")
            own = {target: frame["forecast"], f"{target}_se": frame.get("se"),
                   **{f"{target}_{k}": frame[k] for k in ("median", "lower", "upper") if k in frame.columns}}
            frame = pd.DataFrame(own, index=frame.index)
        keep = list(variables) if variables else _variables(frame)
        missing = [v for v in keep if v not in frame.columns]
        if missing:
            raise NotFoundError(f"the forecast has no {', '.join(missing)}")
        cols = [c for v in keep for c in (v, f"{v}_se") if c in frame.columns]
        intervals, bands = _forecast_intervals(forecast, frame, keep)
        if bands:  # the forecast's own quantiles: kept beside each path, for the fan
            frame = pd.concat([frame[cols], pd.DataFrame(bands, index=frame.index)], axis=1)
            cols = [c for v in keep for c in frame.columns if c == v or c == f"{v}_se" or c == f"{v}_median"
                    or ((m := _BAND.fullmatch(str(c))) is not None and m.group(1) == v)]
        paths = frame[cols].dropna(how="all", subset=keep)
        if paths.empty:  # nothing to put in a round (its periods are those with values)
            span = f" ({frame.index[0]} to {frame.index[-1]})" if len(frame.index) else ""
            raise SpecificationError(f"{_forecast_label(forecast)} has no forecast values{span}: every period is missing. An equation's "
                                     "forecast is missing where its regressors are: check that the exogenous variables reach the "
                                     "forecast periods, or forecast only the periods they cover")
        data_end = None
        if data is not None and data.time_axis is not None:
            observed = data.frame[[v for v in keep if v in data.names]].dropna(how="all")
            before = observed[observed.index < _periods(paths.index)[0]]
            data_end = str(before.index[-1]) if len(before) else None
        info = dict(source or {})
        if hasattr(forecast, "meta") and forecast.meta.title:
            info.setdefault("forecast", forecast.meta.title)
        history = None
        if data is not None and data.time_axis is not None:
            shown = [v for v in keep if v in data.names]
            if shown:
                recent = data.frame[shown]
                recent = recent[recent.index < _periods(paths.index)[0]].dropna(how="all").iloc[-16:]
                history = recent if len(recent) else None
        rows = tuple(dict(r) for r in conditions) if conditions is not None else _recorded_conditions(forecast, paths.index)
        prov = _round_provenance(forecast, data, name, keep, paths, data_end, info)
        from .metadata import series_labels

        labels = series_labels(data, keep) if data is not None else {}  # so its charts name each variable ("Log of GDP (ly)")
        when = {"made": _made(made)} if made else {}  # else now (the field's default)
        return cls(name, paths, data_end=data_end, notes=notes, source=info, history=history, conditions=rows, provenance=prov,
                   labels=labels, intervals=intervals, **when)

    @property
    def variables(self) -> list[str]:
        return _variables(self.paths)

    def path(self, variable: str) -> pd.Series:
        return self.paths[variable].rename(variable)

    @api()
    def adjust(self, variable: str, values: Mapping[Any, float] | float, reason: str, how: str = "add") -> ForecastRound:
        """Judgement: add to (``how="add"``) or replace (``"set"``) the path of ``variable`` in some periods (a
        mapping) or all of them (a number). Each change is logged with ``reason``; the path before judgement is kept.

        Where the round keeps the forecast's own quantiles (``{variable}_lo90``...), they move with the path, by the
        same change in each period (the distribution shifted; its spread stays the model's), and ``intervals`` says
        so. Judgement does not recondition the model: a change to a value the forecast was conditioned on (an exact
        value, or outside a range) overrides the condition in the issued path, keeps the standard error the condition
        gave it (zero for an exact value), and leaves the other paths as conditioned; ``condition_overrides`` lists
        such cells, and the round's tables say so. To condition on the new value, rerun the conditional forecast."""
        if variable not in self.variables:
            raise NotFoundError(f"no {variable!r} in the round; it has {self.variables}")
        if how not in ("add", "set"):
            raise SpecificationError("how must be 'add' or 'set'")
        if not reason.strip():
            raise SpecificationError("give a reason for the adjustment: it is part of the forecast's record")
        freq = self.paths.index.freq
        cells = {p: values for p in self.paths.index} if np.isscalar(values) else {pd.Period(str(k), freq=freq): float(v) for k, v in values.items()}
        paths = self.paths.copy()
        log = list(self.adjustments)
        moved = [c for c in paths.columns if c == f"{variable}_median"
                 or ((m := _BAND.fullmatch(str(c))) is not None and m.group(1) == variable)]  # its quantiles: moved with it
        for period, value in cells.items():
            if period not in paths.index:
                raise NotFoundError(f"{period} is not a forecast period of this round ({paths.index[0]} to {paths.index[-1]})")
            before = float(paths.at[period, variable])
            after = before + float(value) if how == "add" else float(value)
            paths.at[period, variable] = after
            for c in moved:
                paths.at[period, c] = float(paths.at[period, c]) + (after - before)
            log.append({"variable": variable, "period": str(period), "base": before, "value": after, "how": how,
                        "change": float(value), "reason": reason})
        prov = self.provenance
        if prov is not None:  # the judgement, in the method beside the forecast's
            prov = replace(prov, method={**dict(prov.method), "judgement": f"{len(log)} adjustment{'s' if len(log) != 1 else ''} (see Judgement)"})
        intervals = dict(self.intervals)
        if moved:
            intervals["judgement"] = ("the forecast's quantiles moved with the path in each adjusted period, by the same change "
                                      "(a shift; the spread is the model's)")
        return replace(self, paths=paths, adjustments=tuple(log), provenance=prov, intervals=intervals)

    def condition_overrides(self) -> list[dict[str, Any]]:
        """The cells where judgement moved the issued path off a condition the forecast was made under: an exact value
        changed, or a value moved outside its range. Each is ``{variable, period, condition, issued, se}``: the
        condition (as the Conditions table writes it), the issued value and the standard error the issued path keeps,
        which is the conditioned forecast's (zero for an exact value), not a measure of the judgement's uncertainty."""
        adjusted = {(str(a.get("variable")), str(a.get("period"))) for a in self.adjustments}
        out: list[dict[str, Any]] = []
        for c in self.conditions:
            v = c.get("variable")
            if not v or v not in self.paths.columns:
                continue
            periods = [str(c["period"])] if c.get("period") else [str(p) for p in self.paths.index]
            for q in periods:
                if (v, q) not in adjusted:
                    continue
                at = pd.Period(q, freq=self.paths.index.freq)
                if at not in self.paths.index:
                    continue
                issued = float(self.paths.at[at, v])
                if "value" in c:
                    off = not np.isclose(issued, float(c["value"]), rtol=0, atol=1e-9 * max(1.0, abs(float(c["value"]))))
                else:
                    lo, hi = c.get("lower"), c.get("upper")
                    off = (lo is not None and issued < float(lo)) or (hi is not None and issued > float(hi))
                if off:
                    se = self.paths.at[at, f"{v}_se"] if f"{v}_se" in self.paths.columns else np.nan
                    out.append({"variable": v, "period": q, "condition": _condition_text(c), "issued": issued,
                                "se": None if pd.isna(se) else float(se)})
        return out

    def _override_notes(self) -> list[str]:
        notes = []
        for o in self.condition_overrides():
            inherited = ""
            if o["se"] is not None:
                inherited = (f"; its standard error of {o['se']:g} is the conditioned forecast's ("
                             + ("zero because the condition fixed the value" if o["se"] == 0 else "under the condition")
                             + "), not a measure of the judgement")
            notes.append(f"Judgement overrides a condition: {o['variable']} in {o['period']} is issued at {o['issued']:g}, not "
                         f"{o['condition']}{inherited}. The model's other paths were not reconditioned on the new value.")
        return notes

    def judgement(self) -> Table:
        """Every adjustment: period, the path before, after, and why."""
        rows = [[a["variable"], a["period"], a["base"], a["value"], a["value"] - a["base"], a["reason"]] for a in self.adjustments]
        notes = self._override_notes()
        if self.intervals.get("judgement"):
            notes.append(f"Intervals: {self.intervals['judgement']}.")
        return Table(["variable", "period", "before", "after", "change", "reason"], rows, title=f"Judgement in {self.name}",
                     notes=notes)

    def conditions_table(self) -> Table:
        """The conditions the round was made under: what, when, the value or range, and the shocks that met them."""
        rows = []
        overrides = {(o["variable"], o["period"]): o for o in self.condition_overrides()}
        for c in self.conditions:
            what = c.get("variable") or f"shock {c.get('shock')}"
            row = [what, c.get("period", "every period"), _condition_text(c), ", ".join(c.get("shocks") or []) or "all"]
            if self.adjustments:  # what the issued path, after judgement, does with it
                hit = [o for (v, q), o in overrides.items() if v == c.get("variable") and (q == c.get("period") or not c.get("period"))]
                row.append("; ".join(f"overridden: issued {o['issued']:g} in {o['period']}" for o in hit) or "kept")
            rows.append(row)
        columns = ["variable", "period", "condition", "met by shocks", *(["after judgement"] if self.adjustments else [])]
        notes = []
        if self.adjustments:
            notes.append("These are the conditions of the model forecast before judgement; the issued paths include the "
                         "judgement (see Judgement).")
            notes += self._override_notes()
        return Table(columns, rows, title=f"Conditions of {self.name}", notes=notes)

    def summary(self) -> Table:
        """The round's paths as a table, as ``table()`` gives them: what every result answers."""
        return self.table()

    def table(self, variables: Sequence[str] | None = None) -> Table:
        cols = list(variables) if variables else self.variables
        frame = self.paths[cols].copy()
        frame.index = frame.index.astype(str)
        notes = [f"Made {self.made.replace('T', ' ')[:16]}" + (f"; data to {self.data_end}" if self.data_end else ""),
                 *([self.notes] if self.notes else []), *([f"{len(self.adjustments)} judgemental adjustments"] if self.adjustments else []),
                 *([f"Conditional on {len(self.conditions)} conditions (see conditions_table)"
                    + (", on the model forecast before judgement" if self.adjustments else "")] if self.conditions else []),
                 *self._override_notes(), *self._interval_notes()]
        return Table.from_frame(frame, title=self.name, notes=notes)

    @api()
    def compare(self, earlier: ForecastRound, variables: Sequence[str] | None = None) -> Table:
        """This round against an ``earlier`` one, both in the session (a store's ``compare`` reads them from its folder):
        each variable's two paths and the revision (this round less the earlier), period by period, over the periods
        either has; the notes say what changed between them besides the numbers: the data they started from, the model
        and its sample, the forecast's settings and periods, the conditions and the judgement. A revision with none of
        these changed is the model's alone."""
        if not isinstance(earlier, ForecastRound):
            raise SpecificationError(f"compare a round with another round, not {type(earlier).__name__}")
        return _revisions_table(earlier, self, variables)

    @api()
    def score(self, data: Dataset, variables: Sequence[str] | None = None) -> Table:
        """The round's forecasts against the outturns in ``data``: for each variable and forecast period with an outturn,
        the horizon (quarters after the round's last data), the issued forecast, the model's before judgement, the
        outturn and the error (outturn less forecast). The notes give each variable's RMSE, MAE and mean error over those
        periods, for the issued paths and for the model's, so the judgement is scored too. The outturns are ``data`` as
        it is (its vintage: revised figures, not the first releases the round would have been judged on at the time)."""
        frame = _round_scores(self, data, variables)
        rows = [[r.variable, r.period, int(r.horizon), r.forecast, r.model, r.outturn, r.error] for r in frame.itertuples()]
        notes = []
        for v, part in frame.groupby("variable", sort=False):
            e, m = part["error"].to_numpy(float), (part["outturn"] - part["model"]).to_numpy(float)
            notes.append(f"{v}: {len(e)} outturn{'s' if len(e) != 1 else ''} ({part['period'].iloc[0]} to {part['period'].iloc[-1]}); "
                         f"RMSE {np.sqrt(np.mean(e ** 2)):.3g}, MAE {np.mean(np.abs(e)):.3g}, mean error {np.mean(e):.3g}"
                         + (f" (the model's before judgement: RMSE {np.sqrt(np.mean(m ** 2)):.3g}, mean error {np.mean(m):.3g})"
                            if not np.allclose(e, m) else ""))
        unscored = [str(p) for p in self.paths.index if str(p) not in set(frame["period"])]
        if unscored:
            notes.append(f"No outturn yet for {unscored[0]}" + (f" to {unscored[-1]}" if len(unscored) > 1 else "") + ".")
        notes.append(f"Error: outturn less forecast. Outturns: {getattr(getattr(data, 'meta', None), 'title', '') or 'the data'} as given "
                     "(revised data, not the first releases).")
        return Table(["variable", "period", "horizon", "forecast", "model", "outturn", "error"], rows,
                     title=f"{self.name} against the outturns", notes=notes)

    def intervals_text(self) -> str:
        """What the round's intervals are, in a sentence: "90% intervals: the forecast's own quantiles of simulated
        paths, shock uncertainty only; ranges: rate 2.1 to 2.25 in 2025Q1"; or that none were recorded."""
        iv = dict(self.intervals)
        method = iv.get("method")
        if not method:
            return ("No interval method or quantiles recorded (a round saved before pymetrix 0.1.0a26, or made from paths "
                    "alone): fan bands are normal approximations from the standard errors.")
        cov = iv.get("coverage")
        level = f"{_pct(cov)} intervals" if isinstance(cov, (int, float)) else "Intervals"
        if method == "normal":
            text = f"{level}: normal (the path plus and minus the normal quantile times the standard error)"
        elif method == "symmetric":
            ks = sorted({round(float(k), 3) for k in (iv.get("multiplier") or {}).values()})
            text = (f"{level}: the path plus and minus {' or '.join(f'{k:g}' for k in ks)} standard errors (Student t); "
                    "fan bands are normal from the standard errors")
        elif method == "quantiles":
            text = f"{level}: the forecast's own quantiles" + (" of simulated paths" if iv.get("simulated") else "")
        else:
            text = "Intervals of unrecorded coverage: fan bands are normal approximations from the standard errors"
        if iv.get("uncertainty"):
            text += f", {iv['uncertainty']}"
        ranges = self._ranges()
        if ranges:
            text += "; within the ranges conditioned on (" + "; ".join(
                f"{v} {_condition_text(c)} in {q}" for (v, q), c in list(ranges.items())[:6]) + ("; ..." if len(ranges) > 6 else "") + ")"
        if iv.get("kept"):
            text += f" ({iv['kept']})"
        if iv.get("judgement"):
            text += f"; judgement: {iv['judgement']}"
        return text + "."

    def _interval_notes(self) -> list[str]:
        if not self.intervals and not any(f"{v}_se" in self.paths.columns for v in self.variables):
            return []  # no intervals at all: nothing to say
        return [self.intervals_text()]

    def _ranges(self) -> dict[tuple[str, str], dict[str, Any]]:
        """The ranges (bounds) the forecast was conditioned on, by (variable, period)."""
        out: dict[tuple[str, str], dict[str, Any]] = {}
        for c in self.conditions:
            v = c.get("variable")
            if v and "value" not in c and (c.get("lower") is not None or c.get("upper") is not None):
                for q in ([str(c["period"])] if c.get("period") else [str(p) for p in self.paths.index]):
                    out[(v, q)] = c
        return out

    def intervals_table(self) -> Table:
        """The intervals the round keeps, period by period: each variable's bands at each coverage the forecast
        recorded (its own quantiles), with what they are in the notes."""
        rows = []
        for v in self.variables:
            for pct in _band_pcts(self.paths, v):
                for p in self.paths.index:
                    rows.append([v, str(p), f"{pct}%", float(self.paths.at[p, f"{v}_lo{pct}"]), float(self.paths.at[p, v]),
                                 float(self.paths.at[p, f"{v}_hi{pct}"])])
        return Table(["variable", "period", "coverage", "lower", "path", "upper"], rows, title=f"Intervals of {self.name}",
                     notes=[self.intervals_text()])

    def _fan_frame(self, variables: Sequence[str], coverages: Sequence[float] | None) -> tuple[pd.DataFrame, list[float], list[str]]:
        """The paths with a band of each variable at each coverage, and what the chart must say about them: bands the
        forecast recorded are its own quantiles; any other is normal, from the standard error, which is exact for a
        normal forecast and an approximation otherwise (said so), and is cut at a range the forecast was conditioned on
        (said so) in periods judgement left alone."""
        from ._api import check_coverages

        check_coverages(coverages)
        from scipy import stats

        frame = self.paths.copy()
        stored = {v: _band_pcts(frame, v) for v in variables}
        if coverages is None:  # the forecast's own bands, when it kept any; else normal bands at 30%, 60% and 90%
            pcts = sorted({p for v in variables for p in stored[v]}, reverse=True) or [90, 60, 30]
        else:
            pcts = sorted({int(round(100 * float(c))) for c in coverages}, reverse=True)
        exact_normal = self.intervals.get("method") == "normal"
        ranges = self._ranges()
        adjusted = {(str(a.get("variable")), str(a.get("period"))) for a in self.adjustments}
        approximated: dict[str, list[int]] = {}
        cut: list[str] = []
        for v in variables:
            se = frame.get(f"{v}_se")
            if se is None or not se.notna().any():
                continue
            for pct in pcts:
                if pct in stored[v]:
                    continue
                z = float(stats.norm.ppf(0.5 + pct / 200))
                lo, hi = frame[v] - z * se, frame[v] + z * se
                for (rv, q), c in ranges.items():
                    at = pd.Period(q, freq=frame.index.freq)
                    if rv != v or at not in frame.index or (v, q) in adjusted:
                        continue
                    a, b = c.get("lower"), c.get("upper")
                    if (a is not None and lo[at] < float(a)) or (b is not None and hi[at] > float(b)):
                        lo[at] = max(lo[at], float(a)) if a is not None else lo[at]
                        hi[at] = min(hi[at], float(b)) if b is not None else hi[at]
                        cut.append(f"{v} at {_condition_text(c)} in {q}")
                frame[f"{v}_lo{pct}"], frame[f"{v}_hi{pct}"] = lo, hi
                if not exact_normal:
                    approximated.setdefault(v, []).append(pct)
        notes = []
        if approximated:
            shares = sorted({p for ps in approximated.values() for p in ps}, reverse=True)
            names = ", ".join(approximated)
            if any(stored.values()):
                why = "the forecast recorded its own quantiles only at " + ", ".join(
                    f"{p}%" for p in sorted({p for ps in stored.values() for p in ps}, reverse=True))
            elif self.intervals.get("method") == "quantiles":
                why = "the round does not keep the forecast's own quantiles"
            elif self.intervals.get("method") == "symmetric":
                cov = self.intervals.get("coverage")
                why = (f"the forecast's own {_pct(cov) + ' ' if isinstance(cov, (int, float)) else ''}intervals are Student t, "
                       "a little wider")
            else:
                why = "the round records no interval quantiles (saved before pymetrix 0.1.0a26, or made from paths alone)"
            notes.append(f"The {', '.join(f'{p}%' for p in shares)} band{'s' if len(shares) > 1 else ''} of {names} "
                         f"{'are normal approximations' if len(shares) > 1 else 'is a normal approximation'} from the standard "
                         f"errors: {why}.")
        if cut:
            notes.append("Normal bands are cut at the ranges the forecast was conditioned on: " + "; ".join(dict.fromkeys(cut)) + ".")
        moved = [f"{v} in {q}" for v, q in sorted(adjusted) if v in variables and stored.get(v)]
        if moved:
            notes.append(f"Judgement moved the bands with the path ({', '.join(moved[:4])}{', ...' if len(moved) > 4 else ''}).")
        return frame, [p / 100 for p in pcts], notes

    def plot(self, data: Dataset | None = None, variables: Sequence[str] | None = None, history: int = 16,
             coverages: Sequence[float] | None = None) -> Any:
        """A fan chart of each variable, after its recent history: from ``data`` when given, else the history the
        round kept when it was made.

        The bands are the forecast's own where the round keeps them (``{v}_lo90`` and ``{v}_hi90``: the quantiles of
        a simulated, bounded or Bayesian forecast); ``coverages`` None draws those, or 30%, 60% and 90% bands when the
        round keeps none. A band at another coverage is normal, from the standard errors: exact for a normal forecast,
        otherwise an approximation that the chart's footnote names, cut at any range the forecast was conditioned on
        (the footnote says where)."""
        if data is None and self.history is not None:
            from .data import Dataset

            frame = self.history.copy()
            frame.index = _periods(frame.index)
            frame.index.name = "time"
            data = Dataset.from_frame(frame)
        names = list(variables or self.variables)
        paths, pcts, notes = self._fan_frame(names, coverages)
        fig = fan_figure(paths, data, names, pcts, history, title=self.name, labels=self.labels)
        if notes:
            fig = replace(fig, footnote=" ".join([x for x in (fig.footnote, *notes) if x]))
        return fig

    @api()
    def fan(self, variable: str | None = None, uncertainty: Any = None, skew: Any = 0.0, backtest: Any = None,
            skew_measure: str = "mean-mode", thresholds: Sequence[float] | float | None = None, bands: str = "highest-density",
            data: Dataset | None = None) -> FanChart:
        """The round's fan chart of ``variable`` with a balance of risks: a two-piece normal around its path, with the
        uncertainty given, from a backtest's errors by horizon or from the round's standard errors, and the skew of
        judgement (``pymetrix.fan_chart``, which has the details)."""
        from .fan_charts import fan_chart

        return fan_chart(self, variable, uncertainty=uncertainty, skew=skew, backtest=backtest, skew_measure=skew_measure, thresholds=thresholds, bands=bands, data=data)

    def __repr__(self) -> str:
        span = f"{self.paths.index[0]} to {self.paths.index[-1]}" if len(self.paths) else "empty"
        return f"<ForecastRound {self.name!r}: {', '.join(self.variables)}, {span}, {len(self.adjustments)} adjustments>"

    def _repr_html_(self) -> str:
        return self.table()._repr_html_()


def _condition_text(c: Mapping[str, Any]) -> str:
    """A condition as the Conditions table writes it: "= 2.2", "2.1 to 2.25", ">= 2" or "<= 3"."""
    if "value" in c:
        return f"= {c['value']:g}"
    lo, hi = c.get("lower"), c.get("upper")
    return f"{lo:g} to {hi:g}" if lo is not None and hi is not None else (f">= {lo:g}" if lo is not None else f"<= {hi:g}")


def _recorded_conditions(forecast: Any, periods: pd.Index) -> tuple[dict[str, Any], ...]:
    """The conditions a forecast was made under: a conditional forecast's, from its metadata, or a model plan's holds
    and ranges, from its scenario (the forecast periods only)."""
    meta = getattr(forecast, "meta", None)
    extra = getattr(meta, "extra", None) or {}
    if extra.get("conditions"):
        shocks = extra.get("shocks")
        return tuple({**dict(r), **({"shocks": list(shocks)} if shocks else {})} for r in extra["conditions"])
    sc = getattr(forecast, "scenario", None)
    if sc is None or not (getattr(sc, "hold", None) or getattr(sc, "ranges", False)):
        return ()
    span = _periods(periods)

    def cells(path: Any) -> dict[str, float]:
        if path is None:
            return {}
        if isinstance(path, (Mapping, pd.Series)):
            return {str(pd.Period(str(q), freq=span.freq)): float(x) for q, x in dict(path).items() if np.isfinite(float(x))}
        return {str(q): float(path) for q in span}

    rows: list[dict[str, Any]] = []
    free = {"shocks": list(sc.free)} if getattr(sc, "free", ()) else {}
    for v, path in sc.hold.items():
        rows += [{"variable": v, "period": q, "value": x, **free} for q, x in cells(path).items()]
    for v in dict.fromkeys([*sc.hold_lower, *sc.hold_upper]):
        lo, hi = cells(sc.hold_lower.get(v)), cells(sc.hold_upper.get(v))
        rows += [{"variable": v, "period": q, "lower": lo.get(q), "upper": hi.get(q), **free} for q in sorted({*lo, *hi})]
    return tuple(rows)


def fan_figure(paths: pd.DataFrame, data: Dataset | None = None, variables: Sequence[str] | None = None,
               coverages: Sequence[float] = (0.3, 0.6, 0.9), history: int = 16, title: str = "",
               labels: Mapping[str, Any] | None = None) -> Any:
    """Fan charts: central path with bands at each coverage, from ``{variable}_se`` (normal) or, if given,
    ``{variable}_lo{pct}`` and ``{variable}_hi{pct}`` columns; a ``Fan`` layer, after the recent history, and a dashed
    line where the forecast starts (and a footnote that says so). Each panel is named by the variable's label and units
    where ``labels``
    ({variable: {"label", "units"}}) or the data's variables give them ("Log of GDP (ly)"), else by its name."""
    from .figures import PALETTE, Fan, Figure, Line, Panel, _forecast_start, _series_title

    frame = paths.copy()
    frame.index = _periods(frame.index)
    variables = list(variables) if variables else _variables(frame)
    panels = []
    last = None  # the last period of history shown
    for v in variables:
        layers: list[Any] = []
        own = frame
        if data is not None and v in data.names:
            past = data[v]
            past = past[past.index < frame.index[0]].dropna().iloc[-history:]
            if len(past):
                layers.append(Line(past, "actual", color="#444444"))
                own = _joined(frame, v, past)
                last = past.index[-1] if last is None else max(last, past.index[-1])
        try:
            fan = Fan.from_frame(own, v, coverages, label="forecast", color=PALETTE[0], start=False)
            layers.insert(0, fan)  # the bands under the lines
        except SpecificationError:  # no bands: the central path alone
            layers.append(Line(own[v], "forecast", color=PALETTE[0]))
        # one legend, above the first panel clear of the data and the dates: the bands are the same in every panel
        if last is not None and isinstance(frame.index, pd.PeriodIndex):  # a dashed line where the forecast starts
            layers.append(_forecast_start(frame.index[0])[0])
        name = _series_title(v, *(x for x in (labels, data) if x is not None))  # "Log of GDP (ly), ..." where described
        panels.append(Panel(tuple(layers), title=name, legend=not panels, legend_loc="above"))
    if not panels:
        raise SpecificationError("no variables to plot")
    footnote = _forecast_start(frame.index[0], last)[1] if last is not None and isinstance(frame.index, pd.PeriodIndex) else ""
    return Figure(tuple(panels), title=title, columns=2 if len(panels) > 3 else 1, footnote=footnote)


def _joined(frame: pd.DataFrame, name: str, past: pd.Series) -> pd.DataFrame:
    """``name``'s forecast columns with the last actual value put before them, so the forecast line starts where the
    history ends; its bands stay blank there and start at the first forecast period (no interval before the forecast)."""
    columns = [c for c in frame.columns if c == name or (isinstance(c, str) and re.fullmatch(re.escape(name) + r"_(se|lo\d+|hi\d+)", c))]
    own = frame[columns]
    last = past.index[-1]
    if last in own.index:
        return own
    row = {c: (float(past.iloc[-1]) if c == name else np.nan) for c in columns}  # the central path joined; no band yet
    joined = pd.concat([pd.DataFrame([row], index=pd.PeriodIndex([last], freq=own.index.freq) if isinstance(own.index, pd.PeriodIndex)
                                     else [last]), own])
    joined.index.name = own.index.name
    return joined


# ---------------------------------------------------------------------------------------------
# a store of rounds


def _slug(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")
    if not slug:
        raise SpecificationError("a round needs a name with letters or digits")
    return slug


def _round_provenance(forecast: Any, data: Any, name: str, keep: list[str], paths: pd.DataFrame, data_end: str | None,
                      info: Mapping[str, Any]) -> Any:
    """A round's provenance: the forecast's own when it has one (a model ``Solution``), else the data's (the rows up to
    the end of the data it used), else the round's record alone; the round (its periods and data end) under the method."""
    from ._capture import derived_provenance, fit_provenance, input_provenance

    periods = _periods(paths.index)
    record = {"type": "forecast round", "name": name, "variables": keep, "periods": [str(periods[0]), str(periods[-1])] if len(periods) else None,
              "data_end": data_end}
    base = getattr(forecast, "provenance", None)
    if base is not None and hasattr(base, "method"):
        return derived_provenance(base, round=record)
    spec = {"type": "forecast round", "name": name, "variables": keep, "source": {k: str(v) for k, v in info.items()}}
    if data is not None and data.time_axis is not None:
        names = [v for v in keep if v in data.names]
        observed = data.frame[names].dropna(how="all")
        used = observed.index[observed.index < periods[0]] if len(periods) else observed.index
        return fit_provenance(spec, data, names, used, record, wraps="pymetrix.ForecastRound.from_forecast")
    return input_provenance(spec, record, wraps="pymetrix.ForecastRound.from_forecast")


class ForecastStore:
    """A folder of forecast rounds: one Parquet file of paths and one JSON record per round."""
    maturity: ClassVar[str] = "stable"

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.given = os.fspath(folder)  # the folder as given: what a step's code and a saved project record

    @property
    def _given(self) -> str:
        return getattr(self, "given", None) or str(self.folder)  # a store pickled by an earlier release: no "given"

    def _files(self, name: str) -> tuple[Path, Path]:
        slug = _slug(name)
        return self.folder / f"{slug}.parquet", self.folder / f"{slug}.json"

    def _owner(self, record_file: Path) -> str | None:
        """The name of the round whose record ``record_file`` is (None: no such file)."""
        if not record_file.exists():
            return None
        return str(json.loads(record_file.read_text(encoding="utf-8")).get("name"))

    @api()
    def save(self, rnd: ForecastRound, overwrite: bool = False) -> Path:
        """Save a round under its name: its paths (Parquet) and its record (JSON). Both are written in full before
        either replaces a round's earlier files, so a failed save leaves the round as it was. Names whose files would
        be the same ("Forecast March" and "Forecast_March") cannot both be in a store."""
        data_file, record_file = self._files(rnd.name)
        owner = self._owner(record_file)
        if owner is not None and owner != rnd.name:  # another round's files: never taken over, even with overwrite
            raise FileExistsError(f"the round {owner!r} in {self.folder} is saved under the same file name as {rnd.name!r} "
                                  f"({record_file.name}); choose a name that differs in its letters or digits")
        if record_file.exists() and not overwrite:
            if self._same(self.load(rnd.name), rnd):  # saving the same round again (e.g. replaying a project) is harmless
                return record_file
            raise FileExistsError(f"a different round named {rnd.name!r} is already in {self.folder}; use overwrite=True, or a new name")
        self.folder.mkdir(parents=True, exist_ok=True)
        frame = pd.concat([rnd.paths, rnd.base.add_prefix("__base__")], axis=1)  # type: ignore[union-attr]
        frame.index = frame.index.astype(str)
        record = {"name": rnd.name, "made": rnd.made, "data_end": rnd.data_end, "notes": rnd.notes, "freq": rnd.paths.index.freqstr,
                  "adjustments": list(rnd.adjustments), "source": dict(rnd.source), "conditions": list(rnd.conditions),
                  "labels": {k: dict(v) for k, v in rnd.labels.items()},
                  "intervals": dict(rnd.intervals),  # what the bands are; the forecast's own quantiles are columns of the paths
                  "condition_overrides": rnd.condition_overrides(),  # issued cells judgement moved off a condition (for readers)
                  "history": None if rnd.history is None else {str(p): {k: (None if pd.isna(v) else float(v)) for k, v in row.items()}
                                                               for p, row in rnd.history.iterrows()}}
        if rnd.provenance is not None:  # the lineage: the fit's sample and method, the forecast's record, the round's
            from .codec import SerialisationError, encode

            try:
                record["provenance"] = encode(rnd.provenance)
            except SerialisationError:  # something in it that cannot be saved: the round without its lineage, as before
                pass
        from ._atomic import replace

        stem = f".{record_file.stem}.{os.getpid()}"
        data_tmp, record_tmp = self.folder / f"{stem}.parquet.tmp", self.folder / f"{stem}.json.tmp"
        try:  # both written in full first: a failure here leaves the earlier round untouched
            frame.to_parquet(data_tmp)
            record["paths_sha256"] = hashlib.sha256(data_tmp.read_bytes()).hexdigest()  # which paths file the record goes with
            record_tmp.write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")
            replace(data_tmp, data_file)
            replace(record_tmp, record_file)
        finally:
            data_tmp.unlink(missing_ok=True)
            record_tmp.unlink(missing_ok=True)
        return record_file

    @staticmethod
    def _same(a: ForecastRound, b: ForecastRound) -> bool:
        """The same round as saved: its periods, paths before and after judgement, judgement, conditions, notes, source
        and data (the time it was made aside, so a replay is accepted); a round with other periods, or a revised note or
        condition, is a different round, which needs ``overwrite=True``."""
        def saved(x: Any) -> Any:  # as the record stores it: JSON, with dates and numbers as text where it has to
            return json.loads(json.dumps(x, default=str))

        def same_frame(x: pd.DataFrame | None, y: pd.DataFrame | None) -> bool:
            if x is None or y is None:
                return x is None and y is None
            return (x.shape == y.shape and list(x.columns) == list(y.columns) and list(map(str, x.index)) == list(map(str, y.index))
                    and np.allclose(x.to_numpy(float), y.to_numpy(float), equal_nan=True))

        pa, pb = a.paths, b.paths
        if not a.intervals and b.intervals:  # saved before rounds kept their intervals: the same round if all else is
            extra = [c for c in pb.columns if c not in pa.columns]
            if all(_BAND.fullmatch(str(c)) is not None or str(c).endswith("_median") for c in extra):
                pb = pb[[c for c in pb.columns if c in pa.columns]]
        elif saved(dict(a.intervals)) != saved(dict(b.intervals)):
            return False
        return (same_frame(pa, pb) and same_frame(a.base, b.base) and saved(dict(a.source)) == saved(dict(b.source))
                and saved(list(a.adjustments)) == saved(list(b.adjustments)) and a.data_end == b.data_end
                and (a.notes or "") == (b.notes or "") and saved(list(a.conditions)) == saved(list(b.conditions)))

    def names(self) -> list[str]:
        records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(self.folder.glob("*.json"))]
        return [r["name"] for r in sorted(records, key=lambda r: r["made"])]

    def load(self, name: str) -> ForecastRound:
        data_file, record_file = self._files(name)
        if not record_file.exists():
            raise NotFoundError(f"no round {name!r} in {self.folder}; rounds: {self.names()}")
        record = json.loads(record_file.read_text(encoding="utf-8"))
        if record.get("name") != name:  # another round with the same file name
            raise NotFoundError(f"no round {name!r} in {self.folder} (its file holds {record.get('name')!r}); rounds: {self.names()}")
        expected = record.get("paths_sha256")  # rounds saved before 0.1.0a25 have none
        if expected and hashlib.sha256(data_file.read_bytes()).hexdigest() != expected:
            raise DataError(f"the round {name!r} in {self.folder} is incomplete: its paths ({data_file.name}) are not the ones its "
                            f"record ({record_file.name}) was saved with (an interrupted save?); save the round again")
        frame = pd.read_parquet(data_file)
        frame.index = pd.PeriodIndex(frame.index, freq=record["freq"])
        base = frame[[c for c in frame.columns if c.startswith("__base__")]].rename(columns=lambda c: c[len("__base__"):])
        paths = frame[[c for c in frame.columns if not c.startswith("__base__")]]
        history = None
        if record.get("history"):
            history = pd.DataFrame.from_dict(record["history"], orient="index").astype(float)
            history.index = pd.PeriodIndex(history.index, freq=record["freq"])
        prov = self._provenance(record)
        return ForecastRound(record["name"], paths, record["made"], record["data_end"], record["notes"],
                             tuple(record["adjustments"]), record["source"], base, history,
                             tuple(record.get("conditions", ())), prov,  # rounds saved before conditions were recorded have none
                             record.get("labels") or {},  # nor, before labels were, labels
                             record.get("intervals") or {})  # nor, before 0.1.0a26, intervals: a normal fan, said so

    def _provenance(self, record: Mapping[str, Any]) -> Any:
        """A loaded round's provenance: the one it was saved with (the fit's sample and method, the forecast's record and
        the round's), with where it was read from; a round saved without one (before pymetrix 0.1.0a25, or made without
        a fit) has the store's record alone."""
        from ._capture import derived_provenance, input_provenance

        read = {"store": str(self.folder), "round": record["name"], "made": record["made"]}
        if record.get("provenance") is not None:
            from .codec import SerialisationError, decode

            try:
                return derived_provenance(decode(record["provenance"]), read_from=read)
            except (SerialisationError, KeyError, ValueError):
                pass  # saved by another version in a form this one cannot read: the store's record, as before
        return input_provenance({**read, "data_end": record["data_end"], "source": record["source"]},
                                {"type": "forecast round read from a store", "judgement": f"{len(record['adjustments'])} adjustment(s)"},
                                wraps="pymetrix.ForecastStore.load")

    def rounds(self) -> Table:
        rows = []
        for name in self.names():
            r = self.load(name)
            rows.append([r.name, r.made, r.data_end or "", ", ".join(r.variables), len(r.adjustments), r.notes])
        return Table(["round", "made", "data to", "variables", "adjustments", "notes"], rows, title=f"Forecast rounds in {self.folder}")

    def revisions(self, old: str, new: str, variables: Sequence[str] | None = None) -> pd.DataFrame:
        """Two rounds side by side, with the revision (new less old), period by period: columns ``<v> (<round>)`` and
        ``<v> revision``, indexed by period."""
        return _revisions(self.load(old), self.load(new), variables, old, new)

    @api()
    def compare(self, old: str, new: str, variables: Sequence[str] | None = None) -> Table:
        """``revisions`` as a table, with what changed between the rounds in its notes (``changes`` in full): the data
        they started from, the model and its sample, the forecast's settings and periods, the conditions and the
        judgement. A revision with none of these changed is the model's alone."""
        return _revisions_table(self.load(old), self.load(new), variables, old, new)

    @api()
    def changes(self, old: str, new: str) -> Table:
        """What changed from round ``old`` to round ``new``, item by item, beyond the numbers ``compare`` shows: the
        data (the last period of data, the data asked for, a fingerprint of the data used), the forecast inputs (each
        other series the forecast read over its periods, such as an assumed exogenous path: its periods and a
        fingerprint of its values), the model (its kind, specification, method and estimation sample), the forecast
        (its periods and settings), the conditions (added, removed or changed) and the judgement (the adjustments to
        each variable and period in the order made, each added, removed or changed, a reason alone included), and the
        notes. Rounds saved before their lineage was recorded (pymetrix 0.1.0a24 and earlier) say "not recorded" for
        the data and model; a round that does not record its forecast inputs (0.1.0a25 and earlier, or made without a
        fit) gives a "cannot tell" row for them."""
        rows = _round_changes(self.load(old), self.load(new))
        return Table(["what", "item", old, new], [list(r) for r in rows if r[0] != "unchanged"] or [["unchanged", "", "", ""]],
                     title=f"What changed from {old} to {new}",
                     notes=[f"Unchanged: {', '.join(r[1] for r in rows if r[0] == 'unchanged')}."] if any(r[0] == "unchanged" for r in rows) else [])

    def history(self, variable: str) -> pd.DataFrame:
        """The path of ``variable`` in every round, one column per round."""
        return pd.DataFrame({name: self.load(name).paths.get(variable) for name in self.names() if variable in self.load(name).variables})

    def plot_history(self, variable: str, data: Dataset | None = None) -> Any:
        """Every round's path of ``variable`` against what happened (a "hedgehog" chart)."""
        from .figures import PALETTE, Figure, Line, Panel

        paths = self.history(variable)
        layers: list[Any] = []
        if data is not None and variable in data.names:
            layers.append(Line(data[variable].loc[paths.index.min() - 8 : paths.index.max()], "actual", color="#222222", width=2.2))
        for i, col in enumerate(paths.columns):
            layers.append(Line(paths[col].dropna(), col, color=PALETTE[(i % (len(PALETTE) - 1)) + 1], width=1.1))
        return Figure((Panel(tuple(layers), title=f"{variable}: forecasts by round"),))

    def accuracy(self, variable: str, data: Any, horizons: int | None = None, *, rounds: str | Sequence[str] | None = None,
                 outcomes: Any = None, path: str = "issued") -> Table:
        """``scores`` as a table, with which rounds were scored and against which outcomes in its notes."""
        frame = self.scores(variable, data, horizons, rounds=rounds, outcomes=outcomes, path=path)
        rows = [[h, int(r["n"]), r["RMSE"], r["MAE"], r["mean error"]] for h, r in frame.iterrows()]
        prov = frame.attrs.get("provenance")
        spec = dict(getattr(prov, "spec", None) or {})
        notes = [f"Rounds: {', '.join(spec.get('rounds') or []) or 'none'}.", f"Outcomes: {spec.get('outcomes', '')}."]
        if path == "model":
            notes.append("Paths: the model's, before judgement.")
        return Table(["horizon", "n", "RMSE", "MAE", "mean error"], rows, title=f"Real-time accuracy of the rounds: {variable}",
                     notes=tuple(notes))

    def scores(self, variable: str, data: Any, horizons: int | None = None, *, rounds: str | Sequence[str] | None = None,
               outcomes: Any = None, path: str = "issued") -> pd.DataFrame:
        """Real-time accuracy of the rounds by horizon (periods after each round's last data): n, RMSE, MAE, mean error.

        The rows scored are ``errors``' rows with no exclusion reason: ``rounds`` chooses the rounds (default: every
        round in the store), ``outcomes`` the release each forecast is scored against (default: ``data`` as given) and
        ``path`` the issued paths (``"issued"``, the default) or the model's before judgement (``"model"``). Both
        paths are scored on the same targets, so the two can be compared directly. The frame's ``attrs["provenance"]``
        records the choices, the rounds and the outcomes' vintage."""
        if path not in ("issued", "model"):
            raise SpecificationError(f"path is 'issued' (the paths as published) or 'model' (before judgement), not {path!r}")
        frame = self.errors(variable, data, horizons, rounds=rounds, outcomes=outcomes)
        scored = frame[frame["excluded"] == ""]
        column = "error" if path == "issued" else "model error"
        out = {int(h): {"n": len(g), "RMSE": float(np.sqrt(np.mean(np.square(g)))), "MAE": float(np.mean(np.abs(g))),
                        "mean error": float(np.mean(g))}
               for h, g in scored.groupby("horizon")[column]}
        result = pd.DataFrame.from_dict(out, orient="index", columns=["n", "RMSE", "MAE", "mean error"]).rename_axis("horizon")
        prov = frame.attrs.get("provenance")
        result.attrs["provenance"] = None if prov is None else replace(prov, method={**dict(prov.method), "path": path})
        return result

    def errors(self, variable: str, data: Any, horizons: int | None = None, *, rounds: str | Sequence[str] | None = None,
               outcomes: Any = None) -> pd.DataFrame:
        """Every stored forecast of ``variable`` matched with its outcome: one row per round and target period.

        Columns: ``round``, ``made``, ``data_end``, ``target``, ``horizon`` (periods after the round's last data),
        ``forecast`` (the issued path), ``model`` (the path before judgement), ``actual``, ``error`` and ``model
        error`` (actual less each), ``outcome`` (which release ``actual`` is), ``release date`` (the day that release
        was published, where the outcomes are vintages) and ``excluded`` (why a row is not scored; empty when it is).
        A row is scored only when the issued forecast, the model's and the outcome are all known, so the issued and
        model paths are scored on the same targets.

        ``rounds``: the rounds to score, by name (default: every round in the store, as before). Name only the official
        rounds to leave a stress scenario saved beside the baseline out of the record; an unknown or repeated name is
        refused.

        ``outcomes``: what each forecast is scored against. None (the default) scores against ``data`` as given, as
        before. With the series' vintages (``data`` a ``VintageTable``, or a mapping of variable to one), choose the
        release: ``"first"`` (each period's first release), ``"latest"`` (the latest vintage, the default with
        vintages) or a fixed maturity, ``k`` (an integer: each period's k-th release). A period whose chosen release is
        not yet published is excluded and said so, never scored against a later release instead.

        The frame's ``attrs["provenance"]`` records the rounds, the outcome selection, the outcomes' source and vintage,
        a fingerprint of the outcomes and the rows excluded, by reason."""
        return _store_errors(self, variable, data, horizons, rounds, outcomes)

    def __repr__(self) -> str:
        return f"<ForecastStore {self.folder}: {len(self.names()) if self.folder.exists() else 0} rounds>"


_CHANGE_ORDER = ["data", "tunes", "forecast inputs", "model", "forecast", "conditions", "judgement", "notes", "cannot tell", "unchanged"]


def _text(x: Any) -> str:
    if x is None or x == "" or x == {} or x == []:
        return "none"
    if isinstance(x, Mapping):
        return ", ".join(f"{k}={_text(v)}" for k, v in x.items())
    if isinstance(x, (list, tuple)):
        return ", ".join(map(_text, x))
    if isinstance(x, float):
        return f"{x:.6g}"
    return str(x)


def _lineage(rnd: ForecastRound) -> dict[str, Any]:
    """What a round's provenance says about the data, model and forecast it came from (empty when not recorded)."""
    prov = rnd.provenance
    method = dict(getattr(prov, "method", None) or {})
    forecast = dict(method.get("forecast") or {})
    if not forecast:  # no lineage: a round saved before it was recorded, or made without a fit
        return {}
    given = dict(forecast.get("data") or {})
    spec = {k: v for k, v in dict(getattr(prov, "spec", None) or {}).items() if v not in (None, [], {}, "")}
    sample = getattr(prov, "sample", None)
    upstream = dict(given.get("lineage") or {})  # the filter that made the data the forecast started from, if any
    data = {"data asked for": _request_text(given.get("vintage_request")), "data used (fingerprint)": given.get("fingerprint")}
    if upstream:
        data["data filtered (fingerprint)"] = upstream.get("fingerprint")
    data.update({f"{name} released": day for name, day in dict(given.get("released") or {}).items()})
    return {
        "data": data,
        "tunes": _tune_items(upstream.get("tunes") or ()),
        "model": {"model": spec.get("type"), **{f"specification: {k}": v for k, v in spec.items() if k != "type"},
                  "method": method.get("type"), "estimated on": f"{sample[0]} to {sample[1]}" if sample else None,
                  "observations": getattr(prov, "nobs", None)},
        "forecast": {"made by": forecast.get("by"),
                     **{f"setting: {k}": v for k, v in forecast.items() if k not in ("by", "periods", "data_end", "data", "inputs")}},
    }


def _request_text(request: Any) -> Any:
    """A vintage request in words ("as published on 2025-02-12 (historical vintage)"), as the data asked for."""
    from .views import _vintage_text

    return (_vintage_text(request) or request) if isinstance(request, Mapping) else request


def _tune_items(tunes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The tunes of the filter a forecast started from, item by item: each one's value and standard deviation and, where
    recorded, its source (the object, a fingerprint of its series, its data's cutoff and each of its series' release
    date), so a comparison tells a changed tune, and why it changed, from a change in the data."""
    out: dict[str, Any] = {}
    for t in tunes:
        key = f"{t.get('variable')} {t.get('period')}"
        out[f"{key} value"] = t.get("value")
        out[f"{key} sd"] = t.get("sd") if t.get("sd") is not None else "exact"
        source = t.get("source")
        if not isinstance(source, Mapping):
            continue
        out[f"{key} source"] = source.get("object") or "unnamed"
        out[f"{key} source (fingerprint)"] = source.get("fingerprint")
        out[f"{key} source data asked for"] = _request_text(source.get("vintage_request"))
        out.update({f"{key} source: {name} released": day for name, day in dict(source.get("released") or {}).items()})
    return out


def tune_sources_text(prov: Any) -> str:
    """The tunes a forecast's filter took from other results, for a report's appendix: "g_bar 2024Q4 from potential
    (data as published on 2025-02-20; obs_growth_c1: 2025-02-20, obs_l_gdp: 2025-02-12)"; "" when none recorded."""
    method = dict(getattr(prov, "method", None) or {})
    given = dict(dict(method.get("forecast") or {}).get("data") or {})
    parts = []
    for t in dict(given.get("lineage") or {}).get("tunes") or ():
        source = t.get("source")
        if not isinstance(source, Mapping):
            continue
        request = source.get("vintage_request")
        cut = f"data as published on {request.get('date')}" if isinstance(request, Mapping) and request.get("date") else ""
        days = ", ".join(f"{k}: {v}" for k, v in dict(source.get("released") or {}).items())
        detail = "; ".join(x for x in (cut, days) if x)
        parts.append(f"{t.get('variable')} {t.get('period')} from {source.get('object') or 'an unnamed result'}"
                     + (f" ({detail})" if detail else ""))
    return "; ".join(parts)


def _span_inputs(rnd: ForecastRound) -> dict[str, Any] | None:
    """The input series a round's forecast read over its periods ({name: {periods, fingerprint}}), apart from the data
    up to its cutoff; None when not recorded (a round saved by pymetrix 0.1.0a25 or before, or made without a fit)."""
    method = dict(getattr(rnd.provenance, "method", None) or {})
    inputs = dict(method.get("forecast") or {}).get("inputs")
    return dict(inputs) if isinstance(inputs, Mapping) else None


def _span_text(entry: Mapping[str, Any]) -> str:
    """The periods of an input read ("2025Q4 to 2026Q4, reaching back 1 period before the forecast for its lag"; with
    an error model, "2000Q1 to 2026Q4, reaching back to 2000Q1, the fit's first period, for the error model's residual
    history")."""
    periods = entry.get("periods")
    lag = entry.get("lag") or 0  # rounds recorded before lags were: the forecast periods alone
    lead = entry.get("lead") or 0  # recorded only for a series read at a lead
    back = f", reaching back {lag} period{'s' if lag != 1 else ''} before the forecast for its lag" if lag else ""
    history = entry.get("error_history_from")
    if history:  # an equation with ARMA errors or a GARCH variance: its residuals since the fit's first period
        before = f" and {lag} period{'s' if lag != 1 else ''} before it for its lag" if lag else ""
        back = f", reaching back to {history}, the fit's first period, for the error model's residual history{before}"
    ahead = f", reaching {lead} period{'s' if lead != 1 else ''} past the forecast for its lead" if lead else ""
    return (f"{periods[0]} to {periods[1]}" if periods else "no values") + back + ahead


def _input_changes(a: ForecastRound, b: ForecastRound) -> list[tuple[str, str, str, str]]:
    """Each input series read over the forecast periods that differs between the rounds: its periods and the
    fingerprint of its values. A round that does not record them gives one "cannot tell" row, never "unchanged"."""
    ia, ib = _span_inputs(a), _span_inputs(b)
    if ia is None or ib is None:
        def told(x: dict[str, Any] | None) -> str:
            return "not recorded" if x is None else _text([f"{k} {_span_text(v)}" for k, v in x.items()]) if x else "none"

        return [("cannot tell", "forecast inputs", told(ia), told(ib))]
    rows: list[tuple[str, str, str, str]] = []
    for name in dict.fromkeys([*ia, *ib]):
        x, y = ia.get(name), ib.get(name)
        if x is None or y is None:
            entry = y if x is None else x
            shown = f"{_span_text(entry)}, fingerprint {entry.get('fingerprint')}"
            rows.append(("forecast inputs", f"{name} {'added' if x is None else 'removed'}", "none" if x is None else shown,
                         shown if x is None else "none"))
            continue
        tx, ty = (f"{_span_text(e)}, fingerprint {e.get('fingerprint')}" for e in (x, y))
        rows.append(("forecast inputs" if tx != ty else "unchanged", f"forecast-span values of {name}", tx, ty))
    return rows


def _change_note(what: str, item: str, before: str, after: str) -> str:
    """A line of ``compare``'s notes: a forecast input in words ("the forecast-span values of cost changed (2026Q1 to
    2026Q4)"), anything else as item: before → after."""
    prefix = "forecast-span values of "
    if what == "forecast inputs" and item.startswith(prefix):
        x, y = before.split(", fingerprint ")[0], after.split(", fingerprint ")[0]
        return f"{what}: the {item} changed ({y if x == y else f'{x} → {y}'})"
    return f"{what}: {item}: {before} → {after}"


def _keyed(rows: Sequence[Mapping[str, Any]], what: str) -> dict[str, list[dict[str, Any]]]:
    """The entries by variable (or shock) and period, each in the order recorded."""
    out: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        name = r.get("variable") or r.get("shock") or "?"
        out.setdefault(f"{name} {r.get('period', '')}".strip(), []).append(dict(r))
    return out


def _entry_changes(what: str, key: str, xs: list[dict[str, Any]], ys: list[dict[str, Any]], fields: tuple[str, ...],
                   item: Callable[[str, str, Any, Any], None], rows: list[tuple[str, str, str, str]]) -> None:
    """The ordered entries of one variable and period in two rounds, aligned in their recorded order: each added,
    removed, or changed field by field (a reason alone included). With more than one entry on either side each is
    named by its place ("gdp 2026Q1 entry 2")."""
    import difflib

    def shown(e: Mapping[str, Any]) -> str:
        return _text({f: e.get(f) for f in fields if f in e})

    many = len(xs) > 1 or len(ys) > 1

    def name(i: int, j: int | None = None) -> str:
        if not many:
            return key
        return f"{key} entry {i + 1}" if j is None or i == j else f"{key} entry {i + 1} (now {j + 1})"

    matcher = difflib.SequenceMatcher(None, [shown(x) for x in xs], [shown(y) for y in ys], autojunk=False)
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == "equal":
            rows.extend(("unchanged", name(j1 + k), "", "") for k in range(i2 - i1))
            continue
        paired = min(i2 - i1, j2 - j1) if op == "replace" else 0
        for k in range(paired):
            x, y = xs[i1 + k], ys[j1 + k]
            for f in fields:
                if f in x or f in y:
                    item(what, f"{name(i1 + k, j1 + k)} {f}", x.get(f), y.get(f))
        for j in range(j1 + paired, j2):
            rows.append((what, f"{name(j)} added", "none", shown(ys[j])))
        for i in range(i1 + paired, i2):
            rows.append((what, f"{name(i)} removed", shown(xs[i]), "none"))


def _round_changes(a: ForecastRound, b: ForecastRound) -> list[tuple[str, str, str, str]]:
    """(what, item, in a, in b) for everything recorded about two rounds beyond their paths; items that did not change
    are listed under "unchanged" (their item name only)."""
    rows: list[tuple[str, str, str, str]] = []

    def item(what: str, name: str, x: Any, y: Any) -> None:
        tx, ty = _text(x), _text(y)
        rows.append((what, name, tx, ty) if tx != ty else ("unchanged", name, tx, ty))

    item("data", "data to", a.data_end, b.data_end)
    la, lb = _lineage(a), _lineage(b)
    for what in ("data", "tunes", "model", "forecast"):
        if not la and not lb:
            break
        keys = dict.fromkeys([*la.get(what, {}), *lb.get(what, {})])
        for key in keys:
            absent = "none" if what == "tunes" else "not recorded"  # a round with its lineage but without this tune has none
            x = la.get(what, {}).get(key, absent) if la else "not recorded"
            y = lb.get(what, {}).get(key, absent) if lb else "not recorded"
            item(what, key, x, y)
    rows.extend(_input_changes(a, b))
    pa, pb = a.paths.index, b.paths.index
    item("forecast", "periods", f"{pa[0]} to {pa[-1]}" if len(pa) else None, f"{pb[0]} to {pb[-1]}" if len(pb) else None)
    item("forecast", "variables", a.variables, b.variables)
    for what, xs, ys, fields in (("conditions", a.conditions, b.conditions, ("value", "lower", "upper", "shocks")),
                                 ("judgement", a.adjustments, b.adjustments, ("change", "how", "value", "reason"))):
        ka, kb = _keyed(xs, what), _keyed(ys, what)
        for key in dict.fromkeys([*ka, *kb]):
            _entry_changes(what, key, ka.get(key, []), kb.get(key, []), fields, item, rows)
        if not ka and not kb:
            rows.append(("unchanged", what, "none", "none"))
    item("notes", "notes", a.notes, b.notes)
    return rows


def _revisions(a: ForecastRound, b: ForecastRound, variables: Sequence[str] | None = None, old: str | None = None,
               new: str | None = None) -> pd.DataFrame:
    """Rounds ``a`` (earlier) and ``b`` side by side: ``<v> (<old>)``, ``<v> (<new>)`` and ``<v> revision`` (b less a)."""
    old, new = old or a.name, new or b.name
    names = list(variables) if variables else [v for v in b.variables if v in a.variables]
    missing = [v for v in names if v not in a.variables or v not in b.variables]
    if missing:
        raise NotFoundError(f"not in both rounds: {', '.join(missing)}")
    frame = pd.DataFrame(index=a.paths.index.union(b.paths.index))
    for v in names:
        frame[f"{v} ({old})"] = a.paths[v]
        frame[f"{v} ({new})"] = b.paths[v]
        frame[f"{v} revision"] = b.paths[v] - a.paths[v]
    return frame


def _revisions_table(a: ForecastRound, b: ForecastRound, variables: Sequence[str] | None = None, old: str | None = None,
                     new: str | None = None) -> Table:
    """``_revisions`` as a table, with what changed between the rounds in its notes."""
    old, new = old or a.name, new or b.name
    frame = _revisions(a, b, variables, old, new)
    frame.index = frame.index.astype(str)
    rows = _round_changes(a, b)
    changed = sorted({r[0] for r in rows if r[0] not in ("unchanged", "cannot tell")}, key=_CHANGE_ORDER.index)
    unknown = [r[1] for r in rows if r[0] == "cannot tell"]
    if changed:
        notes = [f"What changed: {', '.join(changed)} (see changes())."]
    elif unknown:
        notes = [(f"Nothing else recorded changed between the rounds but the paths; cannot tell whether the {', '.join(unknown)} "
                  "changed, as a round does not record them (saved by pymetrix 0.1.0a25 or before, or made without a fit).")]
    else:
        notes = ["Nothing recorded changed between the rounds but the paths."]
    notes += [_change_note(*r) for r in rows if r[0] not in ("unchanged", "cannot tell")][:12]
    if changed and unknown:
        notes.append(f"Cannot tell whether the {', '.join(unknown)} changed: not recorded in one or both rounds.")
    return Table.from_frame(frame, title=f"Revisions from {old} to {new}", notes=notes)


def _round_scores(rnd: ForecastRound, data: Any, variables: Sequence[str] | None = None) -> pd.DataFrame:
    """A round's forecasts against the outturns in ``data``: one row per variable and period with an outturn (variable,
    period, horizon, forecast, model, outturn, error)."""
    names = list(variables) if variables else [v for v in rnd.variables if v in data.names]
    missing = [v for v in names if v not in rnd.variables or v not in data.names]
    if missing:
        raise NotFoundError(f"not in both the round and the data: {', '.join(missing)}")
    if not names:
        raise SpecificationError(f"the data have none of the round's variables ({', '.join(rnd.variables)})")
    freq = rnd.paths.index.freq
    end = pd.Period(rnd.data_end, freq=freq) if rnd.data_end else None
    rows = []
    for v in names:
        actual = data[v]
        for period, value in rnd.paths[v].items():
            if period in actual.index and np.isfinite(actual[period]) and np.isfinite(value):
                outturn = float(actual[period])
                rows.append({"variable": v, "period": str(period), "horizon": (period - end).n if end is not None else np.nan,
                             "forecast": float(value), "model": float(rnd.base[v][period]), "outturn": outturn,
                             "error": outturn - float(value)})
    if not rows:
        raise DataError(f"no outturns yet for {rnd.name}'s forecasts ({rnd.paths.index[0]} to {rnd.paths.index[-1]})")
    return pd.DataFrame(rows)


_ERROR_COLUMNS = ["round", "made", "data_end", "target", "horizon", "forecast", "model", "actual", "error", "model error", "outcome",
                  "release date", "excluded"]


def _chosen_rounds(store: ForecastStore, rounds: str | Sequence[str] | None) -> list[str]:
    """The rounds asked for, by name, checked: every round in the store (in the order made) when None."""
    names = store.names() if store.folder.exists() else []
    if rounds is None:
        return names
    asked = [rounds] if isinstance(rounds, str) else [str(r) for r in rounds]
    repeated = sorted({r for r in asked if asked.count(r) > 1})
    if repeated:
        raise SpecificationError(f"rounds named more than once: {', '.join(repeated)}")
    unknown = [r for r in asked if r not in names]
    if unknown:
        raise NotFoundError(f"no round {', '.join(map(repr, unknown))} in {store.folder}; rounds: {names}")
    return asked


def _release_dates(table: Any, k: int | None) -> pd.Series:
    """The day each period's chosen release was published: its k-th vintage with a value (k None: its last)."""
    values = table.values
    dates = list(values.columns)
    out = []
    for _, row in values.iterrows():
        seen = [d for d, v in zip(dates, row.to_numpy(float)) if np.isfinite(v)]
        if k is None:
            out.append(seen[-1] if seen else pd.NaT)
        else:
            out.append(seen[k - 1] if len(seen) >= k else pd.NaT)
    return pd.Series(pd.DatetimeIndex(out), index=values.index)


def _quantile_of(column: str) -> float:
    """The level of a backtest's quantile column (``q0.05`` -> 0.05), or nan."""
    try:
        return float(column[1:])
    except ValueError:
        return float("nan")


def _release_number(choice: Any) -> int | None:
    """Which release ``outcomes=`` asks for: 1 for ``"first"``, None for ``"latest"``, k for a release number k."""
    if isinstance(choice, str) and choice.lower() in ("first", "first release"):
        return 1
    if isinstance(choice, str) and choice.lower() in ("latest", "last"):
        return None
    if isinstance(choice, (int, np.integer)) and not isinstance(choice, bool) and int(choice) >= 1:
        return int(choice)
    raise SpecificationError(f"outcomes is 'first', 'latest' or a release number (1, 2, ...), not {choice!r}")


def _outcome_choice(variable: str, data: Any, outcomes: Any) -> dict[str, Any]:
    """What forecasts of ``variable`` are scored against: the values, the day each was published (where known), the
    selection in words, why a period has none, and the record for the provenance."""
    from .vintages import VintageTable

    table = data.get(variable) if isinstance(data, Mapping) else data
    if isinstance(data, Mapping) and table is None:
        raise NotFoundError(f"no vintages of {variable} given; given: {', '.join(map(str, data))}")
    if isinstance(table, VintageTable):
        k = _release_number("latest" if outcomes is None else outcomes)
        values = table.latest() if k is None else table.release(k)
        text = "latest" if k is None else ("first release" if k == 1 else f"release {k}")
        missing = "no outturn yet" if k in (None, 1) else f"release {k} not yet published"
        record = {"selection": text, "source": table.source or "vintages", "vintages": len(table.vintage_dates),
                  "last vintage": str(table.vintage_dates[-1].date()) if table.vintage_dates else None}
        return {"values": values.astype(float), "dates": _release_dates(table, k), "text": text, "missing": missing,
                "record": record, "frame": table.values}
    if outcomes is not None:
        raise SpecificationError("choose a release (outcomes=) only with the series' vintages: give data as a VintageTable "
                                 "(pymetrix.read_vintages, VintageTable.from_datasets), or a mapping of variable to one")
    from .data import Dataset

    if not isinstance(table, Dataset):
        raise SpecificationError("give the outcomes as a dataset, a VintageTable or a mapping of variable to a VintageTable")
    if variable not in table.names:
        raise NotFoundError(f"the data have no series {variable!r}")
    request = dict(table.meta.vintage or {"policy": "unknown"})
    return {"values": table.frame[variable].astype(float), "dates": None, "text": "data as given", "missing": "no outturn yet",
            "record": {"selection": "data as given", "vintage": request}, "frame": table.frame[[variable]]}


def _store_errors(store: ForecastStore, variable: str, data: Any, horizons: int | None, rounds: str | Sequence[str] | None,
                  outcomes: Any) -> pd.DataFrame:
    """``ForecastStore.errors``: the rows, with their provenance."""
    from ._capture import fingerprint
    from ._version import __version__
    from .metadata import Provenance

    names = _chosen_rounds(store, rounds)
    chosen = _outcome_choice(variable, data, outcomes)
    actual, dates = chosen["values"], chosen["dates"]
    rows: list[dict[str, Any]] = []
    skipped: dict[str, str] = {}
    for name in names:
        r = store.load(name)
        if variable not in r.variables:
            skipped[name] = f"no {variable}"
            continue
        if r.data_end is None:
            skipped[name] = "no last period of data recorded"
            continue
        end = pd.Period(r.data_end, freq=r.paths.index.freq)
        for period, value in r.paths[variable].items():
            h = (period - end).n
            if horizons is not None and h > horizons:
                continue
            model = float(r.base[variable].get(period, np.nan)) if variable in r.base.columns else np.nan
            known = period in actual.index and np.isfinite(actual[period])
            a = float(actual[period]) if known else np.nan
            if not np.isfinite(value):
                why = "no forecast"
            elif not np.isfinite(model):
                why = "no model forecast"
            elif not known:
                why = chosen["missing"]
            else:
                why = ""
            when = dates.get(period, pd.NaT) if dates is not None else pd.NaT
            rows.append({"round": r.name, "made": r.made, "data_end": r.data_end, "target": str(period), "horizon": int(h),
                         "forecast": float(value), "model": model, "actual": a, "error": a - float(value), "model error": a - model,
                         "outcome": chosen["text"], "release date": pd.NaT if pd.isna(when) else pd.Timestamp(when),
                         "excluded": why})
    frame = pd.DataFrame(rows, columns=_ERROR_COLUMNS)
    frame["release date"] = pd.to_datetime(frame["release date"])
    left = frame[frame["excluded"] != ""]
    by_reason = {str(k): int(v) for k, v in left["excluded"].value_counts().items()}
    dropped = ({"by_reason": by_reason, "rows": [[f"{x.round} at {x.target}", x.excluded] for x in left.head(50).itertuples()],
                **({"more": len(left) - 50} if len(left) > 50 else {})} if len(left) else None)
    spec = {"variable": variable, "rounds": names, "rounds asked for": "all" if rounds is None else "named",
            "outcomes": chosen["text"], "horizons": horizons, "store": str(store.folder)}
    if skipped:
        spec["rounds not scored"] = skipped
    frame.attrs["provenance"] = Provenance(
        data_vintages={}, spec=spec, method={"type": "real-time accuracy of stored forecast rounds", "outcomes": chosen["record"]},
        sample=(str(frame["target"].min()), str(frame["target"].max())) if len(frame) else None,
        nobs=int(len(frame) - len(left)), dropped=int(len(left)), package_version=__version__,
        data_fingerprint=fingerprint(chosen["frame"]), dropped_rows=dropped,
        vintage_request={"outcomes": chosen["record"]})
    return frame


def _store_codec() -> None:
    from .codec import register_codec

    # a store is its folder: saved as text, written in code as ForecastStore('rounds'), as it was given (not as this
    # system writes the path: a project saved on Linux and opened on Windows keeps '/a/rounds', not '\\a\\rounds')
    register_codec(ForecastStore, "pymetrix:ForecastStore", lambda store: store._given, ForecastStore,
                   code=lambda store: f"ForecastStore({store._given!r})")


_store_codec()


# ---------------------------------------------------------------------------------------------
# backtests


def _refit(fitted: Any, window: int | None = None) -> tuple[Callable[[Any, Any], Any], FitSpecification | None]:
    """How to re-estimate a fitted object's specification on data up to an origin, and the fit specification carried
    from origin to origin (None for a function, which chooses its own sample): the fit's effective specification
    (``FitSpecification``: its model, method with its covariance settings, weights and sample rule), of which only the
    time window changes, from the fit's requested start (an expanding window) or over the last ``window`` periods (a
    rolling window)."""
    if hasattr(fitted, "equation") and hasattr(fitted, "method") or hasattr(getattr(fitted, "spec", None), "fit"):
        spec = FitSpecification.from_fit(fitted)
        if spec.kind:
            spec.movable()
            prov = getattr(fitted, "provenance", None)
            if spec.kind == "spec" and spec.start is None and prov is not None and prov.sample:
                spec = replace(spec, start=str(prov.sample[0]))  # no start requested: the first period it used, as before

            def again(d: Any, origin: Any) -> Any:
                spec.check(d, origin)
                return spec.refit(d, span=(spec.first(origin, window), str(origin)))
            return again, spec
    if hasattr(fitted, "fit"):  # a specification given unfitted
        spec = FitSpecification(model=fitted, kind="spec")
        return (lambda d, origin: spec.refit(d, span=(spec.first(origin, window), str(origin)))), spec
    if callable(fitted):
        if window:
            raise SpecificationError("a rolling window needs a fitted equation or VAR, or a specification: a function chooses its own sample")
        return fitted, None
    raise TypeError("backtest needs a fitted equation or VAR, a specification with fit(data, span=...), or a function (data, origin) -> fit")


def _effective_samples(fits: Mapping[str, Any]) -> dict[str, Any]:
    """Each origin's effective estimation sample (first and last period used, and the number of rows), for a
    backtest's provenance and ``Backtest.samples``."""
    out: dict[str, Any] = {}
    for origin, fit in fits.items():
        prov = getattr(fit, "provenance", None)
        if prov is not None and prov.sample:
            out[origin] = {"first": str(prov.sample[0]), "last": str(prov.sample[1]), "nobs": prov.nobs}
    return out


def _probability_fit(fit: Any) -> bool:
    """A logit or probit equation's fit: its forecasts are probabilities of a 0/1 outcome."""
    from .estimation import FittedEquation
    from .estimation.families import CLogLog, Logit, Probit

    return isinstance(fit, FittedEquation) and isinstance(fit.equation.family, (Logit, Probit, CLogLog)) and "limited" not in fit.extra


def _probability_row(actual: float, p: float) -> dict[str, Any]:
    """A probability forecast's scores against the 0/1 outcome: the log score (the log of the probability given to what
    happened) and the Brier score, the squared error, which is the CRPS of the Bernoulli distribution."""
    out: dict[str, Any] = {"density": "probability", "log score": np.nan, "crps": np.nan, "pit": np.nan}
    if np.isfinite(actual) and np.isfinite(p):
        with np.errstate(divide="ignore"):
            out["log score"] = float(np.log(p if actual == 1 else 1 - p))
    return out


def _forecast_parts(fit: Any, data: Dataset, span: tuple[str, str], variable: str | None,
                    about: dict[str, Any] | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame] | None]:
    """A fit's forecasts over ``span``: the point forecasts (a column per variable), their predictive standard
    deviations (missing where the forecast gives none), and, for fits that simulate (``predictive_draws``),
    each variable's draws (periods x draws). ``about``, when given, receives what the forecast's ``meta.extra`` says
    of its coefficients (``"coefficients"``: e.g. that parameter uncertainty is left out of a shrinkage fit's)."""
    if _probability_fit(fit):  # a logit or probit: the probability of the event, from the regressors in each period
        name = variable or fit.dependent or "forecast"
        p = fit.predict(data, span)
        return pd.DataFrame({name: p}), pd.DataFrame({name: np.nan}, index=p.index), None
    if hasattr(fit, "predictive_draws"):
        periods, paths = fit.predictive_draws(data, span)
        names = list(getattr(fit, "variables", None) or [variable or fit.dependent])  # a single equation's (a BART learner's)
        means = pd.DataFrame(paths.mean(axis=0), index=periods, columns=names)
        sds = pd.DataFrame(paths.std(axis=0, ddof=1), index=periods, columns=names)
        return means, sds, {v: pd.DataFrame(paths[:, :, j].T, index=periods) for j, v in enumerate(names)}
    try:
        fc = fit.forecast(data, span, dynamic=True)
    except TypeError:
        fc = fit.forecast(data, span)
    frame = fc.frame
    note = (getattr(getattr(fc, "meta", None), "extra", None) or {}).get("coefficients")
    if about is not None and isinstance(note, str) and note:
        about["coefficients"] = note
    if "forecast" in frame.columns:
        # target: what a plugin's fitted model named it before pymetrix's own became dependent
        name = variable or getattr(fit, "dependent", None) or getattr(fit, "target", None) or "forecast"
        means = frame[["forecast"]].rename(columns={"forecast": name})
        se = frame["se"] if "se" in frame.columns else pd.Series(np.nan, index=frame.index)
        if se.isna().all():  # a dynamic forecast without standard errors (a plugin's fit, say)
            try:
                static = fit.forecast(data, span, dynamic=False).frame
            except (TypeError, ValueError):
                static = None
            if (static is not None and "se" in static.columns and static.index.equals(frame.index)  # empty past the data's end
                    and np.allclose(static["forecast"], frame["forecast"], rtol=0, atol=1e-10)):
                se = static["se"]  # no lag of the target: the static forecast is the dynamic one, with its standard errors
        return means, pd.DataFrame({name: se}, index=frame.index), None
    names = _variables(frame)
    sds = pd.DataFrame({v: frame[f"{v}_se"] if f"{v}_se" in frame.columns else np.nan for v in names}, index=frame.index)
    return frame[names], sds, None


def _outcomes(data: Dataset, name: str, cache: dict[str, pd.Series]) -> pd.Series:
    """What happened to ``name`` in the latest data: a series, or an expression of series such as dlog(gdp)
    (the target of a model averaging or a transformed equation). Missing when neither."""
    if name not in cache:
        if name in data.names:
            cache[name] = data.frame[name]
        else:
            try:
                cache[name] = data.eval(name)
            except Exception:  # noqa: BLE001 - not an expression of the data's series: no outcomes to compare with
                cache[name] = pd.Series(dtype=float)
    return cache[name]


def _density_row(actual: float, mean: float, sd: float, draws: np.ndarray | None, predictive: Any = None) -> dict[str, Any]:
    """How a forecast's density scored against the outcome: from its ``predictive`` distribution (a
    ``pymetrix.stats.predictive.Predictive``: a skewed t, skew normal, normal or interpolated fit), from its draws, or as a
    normal with its standard deviation."""
    from .stats.density import (
        crps_normal,
        crps_sample,
        log_score_normal,
        log_score_sample,
        pit_normal,
        pit_sample,
    )

    out: dict[str, Any] = {"density": "", "log score": np.nan, "crps": np.nan, "pit": np.nan, **dict.fromkeys(_WEIGHTED_COLUMNS, np.nan)}
    if predictive is not None:
        out["density"] = predictive.kind
        if np.isfinite(actual):
            out.update({"log score": predictive.log_score(actual), "crps": predictive.crps(actual), "pit": predictive.pit(actual),
                        **_predictive_weighted(actual, predictive)})
    elif draws is not None and np.sum(np.isfinite(draws)) >= 2:
        out["density"] = "draws"
        if np.isfinite(actual):
            out.update({"log score": log_score_sample(actual, draws), "crps": crps_sample(actual, draws), "pit": pit_sample(actual, draws),
                        **{f"crps {w}": crps_sample(actual, draws, weight=w) for w in _WEIGHTS}})
    elif np.isfinite(sd) and sd > 0:
        out["density"] = "normal"
        if np.isfinite(actual):
            out.update({"log score": float(log_score_normal(actual, mean, sd)), "crps": float(crps_normal(actual, mean, sd)),
                        "pit": float(pit_normal(actual, mean, sd)),
                        **{f"crps {w}": float(crps_normal(actual, mean, sd, weight=w)) for w in _WEIGHTS}})
    return out


def _quantile_losses(e: pd.DataFrame, tau: float, label: str) -> pd.Series:
    """The tick loss (tau - 1(y < q)) (y - q) of each row's ``tau`` quantile forecast q."""
    if not 0 < tau < 1:
        raise SpecificationError(f"the quantile score's level tau is between 0 and 1; got {tau}")
    column = f"q{tau:g}"
    if column in e.columns:
        q = e[column].astype(float)
    elif "predictive" in e.columns:
        q = pd.Series([float(d.quantile(tau)) if d is not None and not isinstance(d, float) else np.nan for d in e["predictive"]],
                      index=e.index)
    else:
        raise SpecificationError(f"{label or 'these forecasts'} have no {tau:g} quantile to score: no quantiles or predictive distributions")
    u = e["actual"].astype(float) - q
    return (tau - (u < 0)) * u


# the quantile weights of the weighted CRPS each density row keeps (Gneiting and Ranjan 2011; pymetrix.stats.calibration)
_WEIGHTS = ("left", "right", "centre", "tails")
_WEIGHTED_COLUMNS = tuple(f"crps {w}" for w in _WEIGHTS)


_LOSSES = ("squared", "absolute", "lin-lin", "linex", "quantile", "crps", "log score", *_WEIGHTED_COLUMNS)
_DENSITY_BASIS = {"normal": "normal densities, from the forecasts' standard errors",
                  "draws": "the simulated draws (a kernel density for the log score)",
                  "pool": "the linear pool (weighted mixture) of the members' normal densities",
                  "skewt": "Azzalini and Capitanio's skewed t fitted to each forecast's quantiles",
                  "skewnormal": "the skew normal fitted to each forecast's quantiles",
                  "interpolated": "each forecast's quantiles joined by a monotone cubic, with normal tails"}


def _predictive_weighted(actual: float, predictive: Any, threshold: float | None = None, tail: str = "lower") -> dict[str, float]:
    """A ``Predictive``'s quantile-weighted CRPS (the columns ``crps left`` and so on), or with ``threshold`` its
    threshold-weighted CRPS under ``"crps"``: the normal's closed forms, else the quantile weights over the same 2,000
    levels its CRPS uses (Gneiting and Ranjan 2011)."""
    from .stats.calibration import crps_quantiles
    from .stats.density import crps_normal
    from .stats.predictive import _TAUS

    if predictive.kind == "normal":
        if threshold is not None:
            return {"crps": float(crps_normal(actual, *predictive.params, threshold=threshold, tail=tail))}
        return {f"crps {w}": float(crps_normal(actual, *predictive.params, weight=w)) for w in _WEIGHTS}
    q = np.asarray(predictive.quantile(_TAUS), float)
    if threshold is not None:
        return {"crps": crps_quantiles(actual, q, _TAUS, threshold=threshold, tail=tail)}
    return {f"crps {w}": crps_quantiles(actual, q, _TAUS, weight=w) for w in _WEIGHTS}


def _outturn_series(outturn: Any, variable: str) -> pd.Series:
    """The outturns of ``variable`` from what the caller gave in ``outturn=``: a dataset (its series, or an expression
    of its series), a mapping of variable to series, or one series (for a backtest of one variable), by period."""
    from .data import Dataset

    if isinstance(outturn, Dataset):
        if variable in outturn.names:
            values = outturn.frame[variable]
        else:
            try:
                values = outturn.eval(variable)
            except Exception as exc:  # not a series or expression of the dataset's
                raise SpecificationError(f"the outturn dataset has no series {variable!r}") from exc
    elif isinstance(outturn, Mapping) and not isinstance(outturn, pd.Series):
        if variable not in outturn:
            raise SpecificationError(f"the outturns given have no series for {variable!r}; they have {', '.join(map(str, outturn))}")
        values = outturn[variable]
    elif isinstance(outturn, pd.Series):
        values = outturn
    else:
        raise SpecificationError("give the common outturn as a dataset, a series by period, or a mapping of variable to series")
    values = pd.Series(values).astype(float)
    if not isinstance(values.index, pd.PeriodIndex):
        try:
            values = values.set_axis(pd.PeriodIndex([pd.Period(str(i)) for i in values.index]))
        except (ValueError, TypeError) as exc:
            raise SpecificationError("the outturns must be indexed by period (2020Q1, 2020-03, ...)") from exc
    return values[~values.index.duplicated(keep="last")]


def _outturn_text(outturn: Any) -> str:
    """How the common outturn was chosen, for the result's record."""
    from .data import Dataset

    if isinstance(outturn, Dataset):
        vintage = dict(outturn.meta.vintage or {})
        policy = vintage.get("policy") or vintage.get("as_of") or vintage.get("as of")
        return "given (outturn=): a dataset" + (f", {policy}" if policy else "")
    if isinstance(outturn, pd.Series) and outturn.name is not None:
        return f"given (outturn=): the series {outturn.name}"
    return "given (outturn=)"


def _outturn_convention(bt: Backtest) -> str | None:
    """The outturn convention a backtest records (a nowcast backtest's first release, a common outturn given), if any."""
    spec = getattr(bt.provenance, "spec", None) or {}
    value = spec.get("outturn") if isinstance(spec, Mapping) else None
    return None if value is None else str(value)


def _check_common_outturns(members: Mapping[str, Backtest], variable: str | None = None, horizon: int | None = None) -> None:
    """Refuse backtests that score the same target against different outturns (one against the first release, another
    against the latest data, say): a comparison or a combination would mix them. Names the first conflicting
    period and both values, and asks for a common outturn (``outturn=``)."""
    names = list(members)
    first = names[0]

    def actuals(bt: Backtest) -> pd.Series:
        e = bt.errors
        if variable is not None:
            e = e[e["variable"] == variable]
        if horizon is not None:
            e = e[e["horizon"] == int(horizon)]
        e = e.dropna(subset=["actual"])
        s = pd.Series(e["actual"].to_numpy(float), index=pd.MultiIndex.from_arrays([e["variable"], e["target"]]))
        return s[~s.index.duplicated(keep="first")]

    base = actuals(members[first])
    for name in names[1:]:
        other = actuals(members[name])
        both = pd.concat([base.rename("a"), other.rename("b")], axis=1, join="inner")
        if len(both):
            try:
                both = both.sort_index()  # the first conflict in calendar order
            except TypeError:
                pass
            differ = ~np.isclose(both["a"].to_numpy(), both["b"].to_numpy(), rtol=1e-10, atol=1e-12)
            if differ.any():
                (var, period), row = both.index[differ][0], both[differ].iloc[0]
                raise SpecificationError(
                    f"{first} and {name} score {var} against different outturns: at {period} the actual is {row['a']:g} in "
                    f"{first} and {row['b']:g} in {name} ({int(differ.sum())} of {len(both)} common targets differ). "
                    "Comparing or pooling them would mix two releases: give the outturn to score both against (outturn=, "
                    "a dataset or series), and each backtest's losses are recomputed on it")
        a, b = _outturn_convention(members[first]), _outturn_convention(members[name])
        if a is not None and b is not None and a != b:
            raise SpecificationError(f"{first} is scored against {a} and {name} against {b}: give the outturn to score both "
                                     "against (outturn=, a dataset or series)")


def _outturn_note(bt: Backtest) -> str:
    """What a backtest's errors were measured against, for its accuracy table: the release convention it records (the
    first release, a common outturn given), else the data it was scored on, as asked for."""
    convention = _outturn_convention(bt)
    if convention is not None:
        return f"Outturn: {convention}."
    request = getattr(bt.provenance, "vintage_request", None)
    outcomes = request.get("outcomes") if isinstance(request, Mapping) else None
    if isinstance(outcomes, Mapping) and outcomes.get("policy", "unknown") != "unknown":
        from .views import _vintage_text

        return f"Outturn: the data the backtest was scored on ({_vintage_text(outcomes)}); no first- or latest-release convention recorded."
    return "Outturn: the data the backtest was scored on; no first- or latest-release convention recorded."


def _refit_rule_notes(prov: Any) -> list[str]:
    """A backtest's sample rule in words, for its estimation samples: the window, the start and row condition carried
    to every origin and where they came from (the dataset's active sample, or the fit's own span overriding it)."""
    spec = getattr(prov, "spec", None)
    spec = spec if isinstance(spec, Mapping) else {}
    rule = spec.get("fit specification")
    window = str(spec.get("window") or "")
    out = []
    if window.startswith("rolling"):
        periods = window.partition(",")[2].strip()
        out.append(f"Window: rolling, the last {periods} to each origin; it overrides the fit's start, so the first period moves.")
    elif window:
        start = rule.get("start") if isinstance(rule, Mapping) else None
        out.append("Window: expanding: every refit " + (f"starts at {start}" if start else "keeps the fit's start") + " and ends at its origin.")
    if not isinstance(rule, Mapping):
        if spec.get("estimation samples"):
            out.append("Sample rule: each origin's fit chose its own sample (a function was given to the backtest).")
        return out
    source = str(spec.get("sample source") or "")
    if source == "active sample of the dataset":
        origin = "inherited from the dataset's active sample"
    elif source == "explicit":
        origin = "given with the fit, overriding any active sample of the dataset"
    else:
        origin = "carried from the fit"
    if rule.get("sample") is not None:
        out.append(f"Sample rule: the fit's combined sample {rule['sample']}, {origin}, at every origin.")
    elif rule.get("where"):
        out.append(f"Row condition: {rule['where']}, {origin}, kept at every origin.")
    else:
        out.append("Row condition: none" + (" (the fit's own span overrides any active sample of the dataset)." if source == "explicit" else "."))
    if rule.get("weights"):
        out.append(f"Weights: {rule['weights']}, kept at every origin.")
    return out


def _pair(first: Backtest, second: Backtest) -> dict[str, Backtest]:
    """Two backtests by name (their labels, told apart when they are the same), for ``_with_common_outturn``."""
    a, b = first.label or "the first backtest", second.label or "the second backtest"
    return {a: first, b: second} if a != b else {f"{a} (first)": first, f"{b} (second)": second}


def _with_common_outturn(members: Mapping[str, Backtest], outturn: Any, variable: str | None = None,
                         horizon: int | None = None) -> dict[str, Backtest]:
    """The backtests rescored on ``outturn`` when given, else as they are once their outturns are checked to agree."""
    if outturn is None:
        _check_common_outturns(members, variable, horizon)
        return dict(members)
    return {name: bt.with_outturn(outturn) for name, bt in members.items()}


@dataclass(frozen=True, eq=False)
class Backtest:
    """Forecasts from each origin, with what happened: one row per origin, horizon and variable.

    ``errors`` has the origin, target, horizon, variable, forecast, actual and error of each forecast, and, where
    the forecast has a density, its standard deviation (``sd``), how the density was formed (``density``) and its
    scores (``log score``, ``crps``, ``pit``). A combination (``combine_forecasts``) also has its ``weights``."""

    errors: pd.DataFrame
    label: str = ""
    provenance: Any = None  # data vintages, origins, method, fingerprint of the data errors are measured against
    weights: Any = None  # a combination's weights: origin, variable, horizon, member, weight, history

    @property
    def samples(self) -> pd.DataFrame:
        """The effective estimation sample of each origin's refit: first and last period used and the number of
        rows (empty for a combination or a function that made fits without a provenance)."""
        spec = getattr(self.provenance, "spec", None) or {}
        rows = spec.get("estimation samples") or {}
        frame = pd.DataFrame.from_dict(dict(rows), orient="index", columns=["first", "last", "nobs"])
        frame.index.name = "origin"
        return frame

    @property
    def exclusions(self) -> pd.DataFrame:
        """The origins and horizons that made no forecast, one row each: the origin, horizon, reason (such as "too
        little history" or "regressors missing"), the known targets available and those required (empty when the
        backtest records none, or none were left out)."""
        spec = getattr(self.provenance, "spec", None) or {}
        return pd.DataFrame(list(spec.get("exclusions") or []), columns=["origin", "horizon", "reason", "available", "required"])

    def _rows(self, variable: str, horizon: int) -> pd.DataFrame:
        e = self.errors[(self.errors["variable"] == variable) & (self.errors["horizon"] == int(horizon))]
        if e.empty:
            raise NotFoundError(f"no forecasts of {variable} at horizon {horizon} in {self.label or 'this backtest'}")
        return e.set_index("target")

    def _steps(self, other: Backtest, variable: str, horizon: int) -> int:
        """The steps ahead the tests of ``compare`` allow for (h - 1 lags): the horizon, or, where the errors carry
        ``steps`` (a nowcast backtest's, whose horizon counts days from the quarter's end: ``as_backtest``), the most
        steps ahead at that horizon in either."""
        steps = [bt._rows(variable, horizon)["steps"] for bt in (self, other) if "steps" in bt.errors.columns]
        if not steps:
            return horizon
        return int(max(int(s.max()) for s in steps))

    def _has_density(self) -> bool:
        return "crps" in self.errors.columns and bool(self.errors["crps"].notna().any())

    def scores(self, variables: Sequence[str] | None = None) -> pd.DataFrame:
        """n, RMSE, MAE and mean error by variable and horizon (a two-level index)."""
        e = self.errors.dropna(subset=["error"])
        if variables:
            e = e[e["variable"].isin(variables)]
        g = e.groupby(["variable", "horizon"])["error"]
        return pd.DataFrame({"n": g.size(), "RMSE": g.apply(lambda x: float(np.sqrt(np.mean(x**2)))),
                             "MAE": g.apply(lambda x: float(np.mean(np.abs(x)))), "mean error": g.mean()})

    def accuracy(self, variables: Sequence[str] | None = None) -> Table:
        """``scores`` as a table. Its notes say which outturns the errors were measured against (the release convention
        the backtest records, such as the first release or a common outturn given) and that the counts are this
        backtest's own forecasts scored (``n``), not a sample shared with other backtests."""
        frame = self.scores(variables)
        rows = [[int(r["n"]), r["RMSE"], r["MAE"], r["mean error"]] for _, r in frame.iterrows()]
        index = [f"{v}, h={h}" for v, h in frame.index]
        notes = [_outturn_note(self),
                 "n: the forecasts scored, this backtest's own with an outcome, by variable and horizon (per model). Other "
                 "backtests have their own counts; comparing them uses only the targets all of them forecast."]
        if len(self.samples):
            notes.append("The rows each origin's refit was estimated on are under Estimation samples.")
        return Table(["n", "RMSE", "MAE", "mean error"], rows, index=index,
                     title=f"Backtest accuracy{': ' + self.label if self.label else ''}", notes=tuple(self._status_notes(notes)))

    def estimation_samples(self) -> Table:
        """``samples`` as a table: for each origin's refit, the first and last period it was estimated on and the
        number of rows it used (not the forecasts scored, which ``accuracy`` counts). Its notes give the sample rule
        carried to every origin (the row condition inherited from the dataset's active sample, or the fit's own span
        overriding it) and the window (expanding, or rolling over a number of periods)."""
        frame = self.samples
        rows = [[str(r["first"]), str(r["last"]), None if pd.isna(r["nobs"]) else int(r["nobs"])] for _, r in frame.iterrows()]
        notes = ["Rows used in the fit: the observations each origin's refit was estimated on, after its sample rule and "
                 "missing values; not the number of forecasts scored, which Accuracy gives.", *_refit_rule_notes(self.provenance)]
        return Table(["first period", "last period", "rows used in the fit"], rows, index=[str(o) for o in frame.index],
                     title=f"Estimation samples{': ' + self.label if self.label else ''}", notes=tuple(notes), index_name="origin")

    def losses(self, variable: str, horizon: int, loss: str = "squared", tau: float = 0.5, a: float = 1.0) -> pd.Series:
        """The loss of each forecast of ``variable`` at ``horizon``, by target period: the ``"squared"`` or
        ``"absolute"`` error, the asymmetric ``"lin-lin"`` (with ``tau``) or ``"linex"`` (with ``a``) loss of the error,
        the ``"quantile"`` score (the tick loss of the forecast's ``tau`` quantile: its ``q{tau}`` column, or its
        predictive distribution's quantile; the test of an at-risk forecast's tail), the ``"crps"``, a weighted CRPS
        (``"crps left"``, ``"crps right"``, ``"crps centre"``, ``"crps tails"``: Gneiting and Ranjan's quantile weights,
        for comparing forecasts in a tail), or the negative ``"log score"`` (so that lower is better for all of them)."""
        if loss not in _LOSSES:
            raise SpecificationError(f"loss must be one of {', '.join(repr(x) for x in _LOSSES)}")
        e = self._rows(variable, horizon)
        if loss == "squared":
            out = e["error"] ** 2
        elif loss == "absolute":
            out = e["error"].abs()
        elif loss in ("lin-lin", "linex"):
            from .stats.evaluation import linex_loss, linlin_loss

            out = pd.Series(linlin_loss(e["error"], tau) if loss == "lin-lin" else linex_loss(e["error"], a), index=e.index)
        elif loss == "quantile":
            out = _quantile_losses(e, float(tau), self.label)
        else:
            if not self._has_density():
                raise SpecificationError(f"{self.label or 'these forecasts'} have no densities to score ({loss}): no standard errors or draws")
            if loss in _WEIGHTED_COLUMNS and loss not in e.columns:
                raise SpecificationError(f"{self.label or 'this backtest'} keeps no weighted CRPS (made before 0.1.0a31): run it again")
            out = -e["log score"] if loss == "log score" else e[loss]
        return out.dropna().rename(self.label or "loss")

    def with_outturn(self, outturn: Any) -> Backtest:
        """These forecasts scored against ``outturn`` (a dataset, a series by period, or a mapping of variable to series):
        each row's actual and error are recomputed, and its density scores where they can be (normal densities and
        probabilities and predictive distributions fitted to quantiles; those from draws or a pool are left blank). The provenance records the outturn as given.
        Use it, or ``outturn=`` in ``compare`` and ``combine_forecasts``, to evaluate backtests scored against different
        releases on one common outturn."""
        e = self.errors.copy()
        actual = np.full(len(e), np.nan)
        for v in dict.fromkeys(e["variable"]):
            rows = (e["variable"] == v).to_numpy()
            values = _outturn_series(outturn, str(v))
            targets = pd.PeriodIndex(e.loc[rows, "target"])
            if values.index.freqstr != targets.freqstr:
                raise SpecificationError(f"the outturns of {v} are by {values.index.freqstr}, the forecast targets by {targets.freqstr}")
            actual[rows] = values.reindex(targets).to_numpy(float)
        e["actual"] = actual
        e["error"] = actual - e["forecast"].to_numpy(float)
        if "density" in e.columns:
            for i, r in enumerate(e.itertuples(index=False)):
                kind = getattr(r, "density", "")
                predictive = getattr(r, "predictive", None)
                if kind == "probability":
                    update = _probability_row(actual[i], float(r.forecast))
                elif predictive is not None and not (isinstance(predictive, float) and np.isnan(predictive)):
                    update = _density_row(actual[i], float(r.forecast), np.nan, None, predictive)
                elif kind == "normal":
                    update = _density_row(actual[i], float(r.forecast), float(r.sd), None)
                elif kind:  # draws or a pool: not kept to rescore
                    update = {"log score": np.nan, "crps": np.nan, "pit": np.nan, **dict.fromkeys(_WEIGHTED_COLUMNS, np.nan)}
                else:
                    continue
                for k in ("log score", "crps", "pit", *_WEIGHTED_COLUMNS):
                    if k in e.columns and k in update:
                        e.iloc[i, e.columns.get_loc(k)] = update[k]
        prov = self.provenance
        text = _outturn_text(outturn)
        if prov is not None and hasattr(prov, "spec"):
            prov = replace(prov, spec={**dict(prov.spec or {}), "outturn": text})
        else:
            from .metadata import Provenance

            prov = Provenance(data_vintages={}, spec={"outturn": text}, method={"type": "backtest rescored on a common outturn"},
                              sample=None, nobs=int(np.isfinite(e["error"].to_numpy(float)).sum()), dropped=0)
        return Backtest(e, self.label, prov, self.weights)

    @api()
    def compare(self, other: Backtest, variable: str, horizon: int, loss: str = "squared", test: str = "diebold-mariano",
                tau: float = 0.5, a: float = 1.0, outturn: Any = None) -> TestResult:
        """Test whether these forecasts and ``other``'s are equally accurate at one horizon, on the targets both forecast.

        ``test``: ``"diebold-mariano"`` (with the Harvey-Leybourne-Newbold correction; a negative statistic favours
        these forecasts), ``"giacomini-white"`` (conditional predictive ability), or ``"clark-west"`` when these
        forecasts come from a model that ``other``'s model nests (does the larger model forecast better?).
        ``loss`` (not for Clark-West, which uses squared errors): ``"squared"``, ``"absolute"``, ``"lin-lin"`` (``tau``),
        ``"linex"`` (``a``), ``"quantile"`` (the ``tau`` quantile's tick loss: tail forecasts), ``"crps"`` or ``"log score"``;
        the last two compare density forecasts. See ``losses``.

        Lags count calendar periods: with a gap in the common targets, forecasts either side of it are not taken as
        adjacent (the effective sample is the targets both forecast). The two backtests must score each target
        against the same outturn: if one used the first release and the other the latest data, the comparison is
        refused, naming the first period that differs, unless ``outturn`` (a dataset, or a series by period) gives
        the common outturn, on which both backtests' losses are recomputed (``with_outturn``); ``details`` record it."""
        pair = _with_common_outturn(_pair(self, other), outturn, variable, horizon)
        first, second = pair.values()
        record = {"outturn": _outturn_text(outturn)} if outturn is not None else {}
        result = first._compare(second, variable, horizon, loss, test, tau, a)
        return replace(result, details={**dict(result.details), **record}) if record else result

    def _compare(self, other: Backtest, variable: str, horizon: int, loss: str, test: str, tau: float, a: float) -> TestResult:
        steps = self._steps(other, variable, horizon)  # the steps ahead: h - 1 lags
        if test == "clark-west":
            from .stats.evaluation import clark_west

            a, b = self._rows(variable, horizon), other._rows(variable, horizon)
            both = pd.concat([a["actual"].rename("y"), a["forecast"].rename("small"), b["forecast"].rename("large")], axis=1, join="inner").dropna()
            if len(both) < 5:
                raise SpecificationError("fewer than five common forecast targets to compare")
            return clark_west(both["y"], both["small"], both["large"], steps)
        both = pd.concat([self.losses(variable, horizon, loss, tau, a).rename("a"), other.losses(variable, horizon, loss, tau, a).rename("b")],
                         axis=1).dropna()
        if len(both) < 3:
            raise SpecificationError("fewer than three common forecast targets to compare")
        if test == "giacomini-white":
            from .stats.evaluation import giacomini_white

            return giacomini_white(both["a"], both["b"], steps)
        if test != "diebold-mariano":
            raise SpecificationError("test must be 'diebold-mariano', 'giacomini-white' or 'clark-west'")
        from ._calendar import calendar_positions

        both = both.sort_index()
        return _dm_result((both["a"] - both["b"]).to_numpy(), steps, loss, positions=calendar_positions(both.index))

    @api()
    def encompasses(self, other: Backtest, variable: str, horizon: int = 1, outturn: Any = None) -> TestResult:
        """Do these forecasts encompass ``other``'s (Harvey, Leybourne and Newbold), on the targets both forecast?
        Both must score the targets against the same outturn, or ``outturn`` gives the common one (as ``compare``)."""
        from .stats.evaluation import encompassing

        pair = _with_common_outturn(_pair(self, other), outturn, variable, horizon)
        first, second = pair.values()
        a, b = first._rows(variable, horizon), second._rows(variable, horizon)
        both = pd.concat([a["actual"].rename("y"), a["forecast"].rename("f1"), b["forecast"].rename("f2")], axis=1, join="inner").dropna()
        result = encompassing(both["y"], both["f1"], both["f2"], horizon)
        return replace(result, details={**dict(result.details), "outturn": _outturn_text(outturn)}) if outturn is not None else result

    @renamed_arguments(reps="draws")
    @api(version=2)
    def spa(self, models: Mapping[str, Backtest], variable: str, horizon: int = 1, loss: str = "squared", tau: float = 0.5,
            a: float = 1.0, draws: int = 1000, block: int | None = None, seed: int = 0, outturn: Any = None) -> TestResult:
        """Hansen's (2005) test for superior predictive ability, these forecasts the benchmark: does any of ``models``
        (backtests, by name) forecast ``variable`` at ``horizon`` with lower expected loss? Each backtest's ``losses``
        (``loss``, ``tau``, ``a`` as there) go to ``pymetrix.spa``, with its stationary bootstrap (``draws``, mean
        ``block`` length, ``seed``). Needs the arch package. All must score the targets against the same outturn, or
        ``outturn`` gives the common one (as ``compare``); ``details`` record it."""
        from .stats.evaluation import spa

        if not models:
            raise SpecificationError("give at least one backtest to compare with the benchmark")
        named = {str(k): m for k, m in dict(models).items()}
        bench = self.label or "the benchmark"
        scored = _with_common_outturn({bench if bench not in named else "the benchmark": self, **named}, outturn, variable, horizon)
        base = scored.pop(next(iter(scored)))
        result = spa(base.losses(variable, horizon, loss, tau, a),
                     {k: m.losses(variable, horizon, loss, tau, a) for k, m in scored.items()}, horizon=horizon, draws=draws, block=block, seed=seed)
        if outturn is None:
            return result
        text = _outturn_text(outturn)
        prov = result.provenance
        if prov is not None:
            prov = replace(prov, spec={**dict(prov.spec or {}), "outturn": text})
        return replace(result, details={**dict(result.details), "outturn": text}, provenance=prov)

    def efficiency(self, variable: str, horizon: int = 1) -> TestResult:
        """Mincer-Zarnowitz test that the forecasts are efficient: outcome = a + b forecast, with a = 0 and b = 1."""
        from .stats.evaluation import mincer_zarnowitz

        e = self._rows(variable, horizon).dropna(subset=["actual"])
        return mincer_zarnowitz(e["actual"], e["forecast"], horizon)

    def density_scores(self, variables: Sequence[str] | None = None) -> pd.DataFrame:
        """By variable and horizon: n, the average log score (higher is better), the average CRPS (lower is better,
        in the variable's units), and the shares of outcomes inside the central 50% and 90% predictive intervals
        (0.5 and 0.9 when the densities are well calibrated). Empty when the forecasts have no densities."""
        columns = ["n", "log score", "CRPS", "in 50%", "in 90%"]
        if not self._has_density():
            return pd.DataFrame(columns=columns)
        e = self.errors.dropna(subset=["crps"])
        if variables:
            e = e[e["variable"].isin(variables)]
        g = e.groupby(["variable", "horizon"])

        def inside(c: float) -> Callable[[pd.Series], float]:
            return lambda p: float(np.mean((p > (1 - c) / 2) & (p < 1 - (1 - c) / 2)))

        return pd.DataFrame({"n": g.size(), "log score": g["log score"].mean(), "CRPS": g["crps"].mean(),
                             "in 50%": g["pit"].apply(inside(0.5)), "in 90%": g["pit"].apply(inside(0.9))})[columns]

    def density_accuracy(self, variables: Sequence[str] | None = None) -> Table:
        """``density_scores`` as a table, saying how the densities were formed."""
        frame = self.density_scores(variables)
        rows = [[int(r["n"]), r["log score"], r["CRPS"], r["in 50%"], r["in 90%"]] for _, r in frame.iterrows()]
        kinds = sorted(set(self.errors["density"].dropna()) - {""}) if "density" in self.errors.columns else []
        notes = ["Log score: higher is better. CRPS: lower is better, in the variable's units. In 50% and 90%: the shares of "
                 "outcomes inside the central predictive intervals."]
        if kinds:
            notes.append("Densities: " + "; ".join(_DENSITY_BASIS.get(k, k) for k in kinds) + ".")
            notes += self._parameter_notes()
        return Table(["n", "log score", "CRPS", "in 50%", "in 90%"], rows, index=[f"{v}, h={h}" for v, h in frame.index],
                     title=f"Density forecast scores{': ' + self.label if self.label else ''}", notes=notes)

    def _is_probability(self) -> bool:
        return "density" in self.errors.columns and len(self.errors) > 0 and bool(self.errors["density"].eq("probability").all())

    def _probabilities(self, variables: Sequence[str] | None = None) -> pd.DataFrame:
        if not self._is_probability():
            raise SpecificationError(f"{self.label or 'these forecasts'} are not probability forecasts (a logit or probit "
                                     "equation's backtest)")
        e = self.errors.dropna(subset=["actual", "forecast"])
        return e[e["variable"].isin(variables)] if variables else e

    def probability_scores(self, variables: Sequence[str] | None = None) -> pd.DataFrame:
        """A logit or probit backtest's scores by variable and horizon: n, the share of events, the Brier score (lower
        is better) and the base rate's (the share of events in the outcomes, forecast every time), the Brier skill
        score (1 - Brier / base rate's; above 0 beats it), the average log score (higher is better) and the ROC area."""
        from .stats.evaluation import roc_auc

        e = self._probabilities(variables)
        rows = {}
        for (v, h), g in e.groupby(["variable", "horizon"]):
            p, y = g["forecast"].to_numpy(float), g["actual"].to_numpy(float)
            brier = float(np.mean((p - y) ** 2))
            base = float(np.mean((y.mean() - y) ** 2))
            both = bool(np.any(y == 1) and np.any(y == 0))
            rows[(v, h)] = {"n": len(y), "share of events": float(y.mean()), "Brier": brier, "Brier (base rate)": base,
                            "Brier skill": 1 - brier / base if base > 0 else np.nan, "log score": float(g["log score"].mean()),
                            "ROC area": roc_auc(p, y) if both else np.nan}
        out = pd.DataFrame.from_dict(rows, orient="index")
        out.index = pd.MultiIndex.from_tuples(list(rows), names=["variable", "horizon"]) if rows else out.index
        return out

    def probability_accuracy(self, variables: Sequence[str] | None = None) -> Table:
        """``probability_scores`` as a table."""
        frame = self.probability_scores(variables)
        columns = list(frame.columns)
        rows = [[int(r["n"]), *[r[c] for c in columns[1:]]] for _, r in frame.iterrows()]
        return Table(columns, rows, index=[f"{v}, h={h}" for v, h in frame.index],
                     title=f"Probability forecast scores{': ' + self.label if self.label else ''}",
                     notes=["Brier: the mean squared difference between probability and outcome, lower is better; the base rate "
                            "forecasts the share of events every time (known only afterwards). Brier skill above 0 beats it. "
                            "Log score: the average log probability given to what happened, higher is better. ROC area: 0.5 is "
                            "no skill."])

    def calibration(self, variable: str | None = None, horizon: int = 1, bins: int = 10) -> pd.DataFrame:
        """The reliability of the probability forecasts at ``horizon``: the forecasts put in ``bins`` equal-width bins
        of probability, with each bin's count, average forecast and share of events (they match for well-calibrated
        forecasts)."""
        e = self._probabilities([variable] if variable else None)
        e = e[e["horizon"] == int(horizon)]
        if e.empty:
            raise NotFoundError(f"no probability forecasts at horizon {horizon} in {self.label or 'this backtest'}")
        from .stats.evaluation import _probability_bins

        edges = np.arange(int(bins) + 1) / int(bins)
        which = _probability_bins(e["forecast"].to_numpy(float), int(bins))
        g = e.groupby(which)
        out = pd.DataFrame({"from": edges[:-1], "to": edges[1:]})
        out["n"] = g.size().reindex(range(int(bins)), fill_value=0).to_numpy()
        out["mean forecast"] = g["forecast"].mean().reindex(range(int(bins))).to_numpy()
        out["share of events"] = g["actual"].mean().reindex(range(int(bins))).to_numpy()
        return out

    def calibration_table(self, variable: str | None = None, horizon: int = 1, bins: int = 10) -> Table:
        """``calibration`` as a table, the empty bins left out."""
        frame = self.calibration(variable, horizon, bins)
        frame = frame[frame["n"] > 0]
        rows = [[int(r["n"]), r["mean forecast"], r["share of events"]] for _, r in frame.iterrows()]
        return Table(["n", "mean forecast", "share of events"], rows, index=[f"{a:.1f}-{b:.1f}" for a, b in zip(frame["from"], frame["to"])],
                     title=f"Calibration of the probability forecasts, h={horizon}",
                     notes=["Well-calibrated forecasts: the share of events in each bin is close to its mean forecast."])

    def plot_calibration(self, variable: str | None = None, horizon: int = 1, bins: int = 10) -> Any:
        """The reliability diagram: each bin's share of events against its mean forecast, with the diagonal of
        perfect calibration."""
        from .figures import Figure, Line, Panel, Scatter

        frame = self.calibration(variable, horizon, bins)
        frame = frame[frame["n"] > 0]
        x = pd.Series(frame["mean forecast"].to_numpy(float), name="mean forecast")
        y = pd.Series(frame["share of events"].to_numpy(float), name="share of events")
        diagonal = pd.Series([0.0, 1.0], index=[0.0, 1.0])
        return Figure((Panel((Line(diagonal, "perfect calibration", style="--"), Scatter(x, y, "share of events")),
                             title=f"Reliability diagram, h={horizon} ({int(frame['n'].sum())} forecasts)",
                             xlabel="forecast probability", ylabel="share of events"),),
                      width=5.0, height=4.5)

    def _binary_rows(self, variable: str | None, horizon: int) -> tuple[str, pd.DataFrame]:
        """The probability forecasts of ``variable`` (default: the first) at ``horizon`` that have an outcome, by target."""
        e = self._probabilities([variable] if variable else None)
        variable = variable or (str(e["variable"].iloc[0]) if len(e) else "")
        rows = e[(e["variable"] == variable) & (e["horizon"] == int(horizon))]
        if rows.empty:
            raise NotFoundError(f"no probability forecasts of {variable or 'the event'} at horizon {horizon} with an outcome "
                                f"in {self.label or 'this backtest'}")
        return variable, rows.set_index("target").sort_index()

    def brier_decomposition(self, variables: Sequence[str] | None = None, bins: int = 10) -> Table:
        """Murphy's decomposition of each variable and horizon's Brier score (``pymetrix.stats.murphy_decomposition``),
        the forecasts in ``bins`` equal-width bins of probability: reliability (lower is better), resolution (higher
        is better) and uncertainty (the outcomes' own variance, which no forecast changes). Brier = reliability -
        resolution + uncertainty + within-bin, the last the part due to the forecasts' spread inside the bins."""
        from .stats.evaluation import murphy_decomposition

        e = self._probabilities(variables)
        rows, index = [], []
        for (v, h), g in e.groupby(["variable", "horizon"]):
            d = murphy_decomposition(g["forecast"].to_numpy(float), g["actual"].to_numpy(float), bins=bins)
            rows.append([len(g), d["Brier"], d["reliability"], d["resolution"], d["uncertainty"], d["within"]])
            index.append(f"{v}, h={h}")
        return Table(["n", "Brier", "reliability", "resolution", "uncertainty", "within-bin"], rows, index=index,
                     title=f"Brier score decomposition{': ' + self.label if self.label else ''}",
                     notes=[f"Murphy's decomposition, the forecasts in {int(bins)} equal-width bins of probability: Brier = "
                            "reliability - resolution + uncertainty + within-bin. Reliability: how far each bin's forecasts are from "
                            "its share of events (lower is better). Resolution: how far the bins' shares of events are from the "
                            "overall share (higher is better). Uncertainty: the share of events times one less it, the same for "
                            "any forecast.", _outturn_note(self)])

    def direction_test(self, variable: str | None = None, horizon: int = 1, threshold: float = 0.5) -> TestResult:
        """Pesaran and Timmermann's test that forecasting the event when the probability is at least ``threshold`` does
        better than chance: are the event forecasts independent of the outcomes? One-sided, standard normal."""
        from .stats.evaluation import pesaran_timmermann

        variable, rows = self._binary_rows(variable, horizon)
        events = (rows["forecast"].to_numpy(float) >= float(threshold)).astype(float)
        result = pesaran_timmermann(rows["actual"].to_numpy(float), events)
        return replace(result, details={**dict(result.details), "variable": variable, "horizon": int(horizon),
                                        "threshold": float(threshold)})

    def event_forecasts(self, variables: Sequence[str] | None = None, threshold: float = 0.5) -> Table:
        """The event forecast when the probability is at least ``threshold``, against what happened, by variable and
        horizon: hits, misses, false alarms and correct quiet periods; the hit rate (events forecast), the false-alarm
        rate (non-events forecast as events), the Kuipers score (the first less the second: 0 is no skill, 1 perfect)
        and Pesaran and Timmermann's test that the event forecasts are independent of the outcomes."""
        e = self._probabilities(variables)
        rows, index = [], []
        nan = float("nan")
        for (v, h), g in e.groupby(["variable", "horizon"]):
            f = (g["forecast"].to_numpy(float) >= float(threshold)).astype(float)
            y = g["actual"].to_numpy(float)
            hits, misses = int(np.sum((f == 1) & (y == 1))), int(np.sum((f == 0) & (y == 1)))
            alarms, quiet = int(np.sum((f == 1) & (y == 0))), int(np.sum((f == 0) & (y == 0)))
            hit = hits / (hits + misses) if hits + misses else nan
            false = alarms / (alarms + quiet) if alarms + quiet else nan
            try:
                pt = self.direction_test(str(v), int(h), threshold)
                stat, pval = float(pt.statistic), float(pt.p_value)
            except SpecificationError:  # fewer than ten forecasts, or all of one kind
                stat = pval = nan
            rows.append([len(y), hits, misses, alarms, quiet, hit, false, hit - false, stat, pval])
            index.append(f"{v}, h={h}")
        return Table(["n", "hits", "misses", "false alarms", "correct quiet", "hit rate", "false-alarm rate", "Kuipers",
                      "PT statistic", "PT p-value"], rows, index=index,
                     title=f"Event forecasts at a probability of {float(threshold):g}{': ' + self.label if self.label else ''}",
                     notes=[f"The event is forecast when its probability is at least {float(threshold):g}. Hit rate: the share of "
                            "events forecast; false-alarm rate: the share of other periods forecast as events; Kuipers score: "
                            "their difference (0 is no skill, 1 perfect).",
                            "PT: Pesaran and Timmermann's (1992) test that the event forecasts are independent of the outcomes, "
                            "one-sided (a small p-value: better than chance). Forecasts more than one period ahead overlap, and "
                            "events come in runs, so its p-values overstate the evidence there. Blank: fewer than ten forecasts, "
                            "or all of one kind.", _outturn_note(self)])

    def roc(self, variable: str | None = None, horizon: int = 1) -> pd.DataFrame:
        """The ROC curve of the probability forecasts at ``horizon``: for each threshold, the false-alarm rate (false
        positive rate) and the hit rate (true positive rate) of forecasting the event at or above it."""
        from .stats.evaluation import roc_curve

        _, rows = self._binary_rows(variable, horizon)
        return roc_curve(rows["forecast"], rows["actual"])

    def plot_roc(self, variable: str | None = None, horizon: int = 1) -> Any:
        """The ROC curve at ``horizon``, with the diagonal of no skill and the area under the curve in the title."""
        from .figures import Figure, Line, Panel
        from .stats.evaluation import roc_auc

        variable, rows = self._binary_rows(variable, horizon)
        curve = self.roc(variable, horizon)
        auc = roc_auc(rows["forecast"], rows["actual"])
        line = pd.Series(curve["true positive rate"].to_numpy(float), index=curve["false positive rate"].to_numpy(float))
        diagonal = pd.Series([0.0, 1.0], index=[0.0, 1.0])
        return Figure((Panel((Line(diagonal, "no skill", style="--", color="#888888"), Line(line, "ROC curve")),
                             title=f"ROC curve of {variable}, h={horizon}: area {auc:.3f} ({len(rows)} forecasts)",
                             xlabel="false-alarm rate", ylabel="hit rate"),),
                      width=5.0, height=4.5)

    @api("pymetrix:backtest.probability_evaluation")
    def probability_evaluation(self, variable: str | None = None, horizon: int = 1, threshold: float = 0.5, bins: int = 10) -> Table:
        """A logit or probit backtest's probability forecasts of ``variable`` at ``horizon``, scored in one table: the
        Brier score, the base rate's and the skill score, Murphy's decomposition (``bins`` equal-width bins), the log
        score, the ROC area, and for the event forecast when the probability is at least ``threshold`` the hit and
        false-alarm rates, the Kuipers score and Pesaran and Timmermann's test (Forecast > Evaluate probability
        forecasts)."""
        from .stats.evaluation import murphy_decomposition, roc_auc

        variable, rows = self._binary_rows(variable, horizon)
        p, y = rows["forecast"].to_numpy(float), rows["actual"].to_numpy(float)
        nan = float("nan")
        d = murphy_decomposition(p, y, bins=bins)
        base = float(np.mean((y.mean() - y) ** 2))
        events = (p >= float(threshold)).astype(float)
        both = bool(np.any(y == 1) and np.any(y == 0))
        hit = float(np.mean(events[y == 1])) if np.any(y == 1) else nan
        false = float(np.mean(events[y == 0])) if np.any(y == 0) else nan
        try:
            pt = self.direction_test(variable, horizon, threshold)
            stat, pval = float(pt.statistic), float(pt.p_value)
        except SpecificationError:
            stat = pval = nan
        values = [("forecasts", len(y)), ("share of events", float(y.mean())), ("Brier score", d["Brier"]),
                  ("Brier score of the base rate", base), ("Brier skill score", 1 - d["Brier"] / base if base > 0 else nan),
                  ("reliability", d["reliability"]), ("resolution", d["resolution"]), ("uncertainty", d["uncertainty"]),
                  ("log score", float(rows["log score"].mean())), ("ROC area", roc_auc(p, y) if both else nan),
                  ("hit rate", hit), ("false-alarm rate", false), ("Kuipers score", hit - false),
                  ("Pesaran-Timmermann statistic", stat), ("Pesaran-Timmermann p-value", pval)]
        first, last = str(rows.index[0]), str(rows.index[-1])
        spec = getattr(self.provenance, "spec", None) or {}
        window = f", {spec['window']} window" if spec.get("window") else ""
        return Table(["", "value"], [list(v) for v in values],
                     title=f"Probability forecasts of {variable}, h={int(horizon)}{': ' + self.label if self.label else ''}",
                     notes=(f"{len(y)} forecasts of {first} to {last}, each {int(horizon)} period{'s' if int(horizon) > 1 else ''} ahead, "
                            f"from the model re-estimated at each origin{window}.",
                            "Brier score: the mean squared difference between probability and outcome, lower is better; the base "
                            "rate forecasts the share of events every time (known only afterwards), and a skill score above 0 "
                            f"beats it. Reliability, resolution and uncertainty: Murphy's decomposition in {int(bins)} bins (Brier = "
                            "reliability - resolution + uncertainty, up to the spread within the bins). Log score: higher is "
                            "better. ROC area: 0.5 is no skill.",
                            f"Hit and false-alarm rates, Kuipers score and Pesaran-Timmermann (one-sided): of forecasting the "
                            f"event when its probability is at least {float(threshold):g}. Overlapping forecasts (more than one "
                            "period ahead) and runs of events make the test's p-value overstate the evidence.",
                            _outturn_note(self)))

    def pit(self, variable: str, horizon: int = 1) -> pd.Series:
        """The probability integral transforms of the forecasts of ``variable`` at ``horizon``, by target period."""
        if not self._has_density():
            raise SpecificationError(f"{self.label or 'these forecasts'} have no densities: no standard errors or draws")
        return self._rows(variable, horizon)["pit"].dropna().rename("PIT")

    def pit_test(self, variable: str, horizon: int = 1) -> TestResult:
        """Berkowitz test that the PITs are independent and uniform (for one-step forecasts: h-step PITs are correlated)."""
        from .stats.density import berkowitz

        result = berkowitz(self.pit(variable, horizon))
        return replace(result, details={**dict(result.details), "variable": variable, "horizon": int(horizon)})

    def interval_test(self, variable: str, horizon: int = 1, coverage: float = 0.9) -> TestResult:
        """Christoffersen test of the central ``coverage`` predictive intervals: the right share of outcomes falls
        outside them, and the misses do not cluster."""
        from ._api import check_coverage

        check_coverage(coverage)
        from .stats.evaluation import christoffersen

        u = self.pit(variable, horizon)
        hits = ((u < (1 - coverage) / 2) | (u > 1 - (1 - coverage) / 2)).astype(int)
        result = christoffersen(hits, coverage)
        return replace(result, details={**dict(result.details), "variable": variable, "horizon": int(horizon)})

    def _pit_steps(self, variable: str, horizon: int) -> int:
        """How many steps ahead the PITs of ``variable`` at ``horizon`` are, for the correlation the calibration tests
        allow for: the horizon, or, where the errors carry ``steps`` (a nowcast backtest's), the most steps there."""
        if "steps" in self.errors.columns:
            return int(max(int(self._rows(variable, horizon)["steps"].max()), 1))
        return int(horizon)

    def _nonrandomised_pit(self, variable: str, horizon: int, bins: int) -> pd.DataFrame:
        """A probability backtest's PIT histogram: Czado, Gneiting and Held's (2009) non-randomised PIT of each 0/1
        outcome, uniform on (0, 1 - p) for a 0 and on (1 - p, 1) for a 1, averaged into the bins."""
        rows = self._rows(variable, horizon).dropna(subset=["actual", "forecast"])
        p, y = rows["forecast"].to_numpy(float), rows["actual"].to_numpy(float)
        lo, hi = np.where(y == 1, 1 - p, 0.0), np.where(y == 1, 1.0, 1 - p)
        edges = np.linspace(0, 1, bins + 1)
        # a point mass (p of 0 or 1 exactly) is a step at lo: e = 1 counts a 1 forecast with probability 0
        cdf = np.array([np.mean(np.where(hi > lo, np.clip((e - lo) / np.where(hi > lo, hi - lo, 1.0), 0, 1), (e >= lo).astype(float)))
                        for e in edges])
        share = np.diff(cdf)
        n = len(rows)
        frame = pd.DataFrame({"from": edges[:-1], "to": edges[1:], "count": share * n, "share": share, "height": share * bins,
                              "band low": np.nan, "band high": np.nan},
                             index=pd.Index(np.round((edges[:-1] + edges[1:]) / 2, 6), name="bin"))
        frame.attrs.update({"n": n, "coverage": np.nan, "band": "none (non-randomised PIT of 0/1 outcomes)", "horizon": int(horizon)})
        return frame

    def pit_histogram(self, variable: str, horizon: int = 1, bins: int = 10, coverage: float = 0.9) -> pd.DataFrame:
        """The PITs of the forecasts of ``variable`` at ``horizon`` in ``bins`` equal bins, with each bin's count, share,
        height (1 throughout when calibrated) and the band a calibrated forecast's height falls in with probability
        ``coverage`` (``pymetrix.stats.pit_histogram``: binomial one step ahead, from the bins' long-run variances
        beyond). A logit or probit backtest's is of Czado, Gneiting and Held's non-randomised PIT, without a band."""
        from .stats.calibration import pit_histogram

        if self._is_probability():
            if int(bins) < 2:
                raise SpecificationError("give at least two bins")
            return self._nonrandomised_pit(variable, horizon, int(bins))
        return pit_histogram(self.pit(variable, horizon), bins, coverage, self._pit_steps(variable, horizon))

    def pit_uniformity(self, variable: str, horizon: int = 1, bins: int = 10) -> Table:
        """Chi-squared, Kolmogorov-Smirnov and Cramér-von Mises tests that the PITs of ``variable`` at ``horizon`` are
        uniform (``pymetrix.stats.pit_uniformity``), for one-step forecasts: they take the PITs as independent."""
        from .stats.calibration import pit_uniformity

        table = pit_uniformity(self.pit(variable, horizon), bins)
        notes = list(table.notes)
        if self._pit_steps(variable, horizon) > 1:
            notes.insert(0, f"These forecasts are {self._pit_steps(variable, horizon)} steps ahead: their PITs are correlated, so "
                            "these tests overstate the evidence. Knüppel's and Rossi and Sekhposyan's tests allow for it.")
        return replace(table, title=f"Uniformity of the PITs of {variable}, h={horizon} ({table.title.split('(')[-1]}", notes=tuple(notes))

    def knuppel(self, variable: str, horizon: int = 1, moments: Sequence[int] = (1, 2, 3, 4), transform: str = "uniform",
                lags: int | None = None) -> TestResult:
        """Knüppel's (2015) raw-moments test that the densities of ``variable`` at ``horizon`` are calibrated
        (``pymetrix.stats.knuppel``), allowing for the correlation of h-step PITs."""
        from .stats.calibration import knuppel

        result = knuppel(self.pit(variable, horizon), moments, transform, self._pit_steps(variable, horizon), lags)
        return replace(result, details={**dict(result.details), "variable": variable})

    def rossi_sekhposyan(self, variable: str, horizon: int = 1, statistic: str = "ks", interval: tuple[float, float] = (0.0, 1.0),
                         critical_values: str = "auto", draws: int = 999, block: int | None = None, seed: int = 0) -> TestResult:
        """Rossi and Sekhposyan's (2019) Kolmogorov-Smirnov (``"ks"``) or Cramér-von Mises (``"cvm"``) test of correct
        calibration of the densities of ``variable`` at ``horizon``, over the unit interval or a part of it such as the
        lower tail (``interval=(0, 0.25)``); ``pymetrix.stats.rossi_sekhposyan`` says how the critical values are made."""
        from .stats.calibration import rossi_sekhposyan

        result = rossi_sekhposyan(self.pit(variable, horizon), self._pit_steps(variable, horizon), statistic, interval, critical_values,
                                  draws, block, seed)
        return replace(result, details={**dict(result.details), "variable": variable})

    @api("pymetrix:backtest.density_calibration")
    def density_calibration(self, variables: Sequence[str] | None = None, bins: int = 10, interval: tuple[float, float] = (0.0, 1.0),
                            draws: int = 999, seed: int = 0) -> Table:
        """The calibration tests of the densities of each variable and horizon at a glance (p-values): chi-squared on
        ``bins`` bins of the PITs, Rossi and Sekhposyan's Kolmogorov-Smirnov and Cramér-von Mises tests over
        ``interval`` (bootstrapped with ``draws`` and ``seed`` beyond one step or for a part of the unit interval),
        Knüppel's test of the first four raw moments, and Berkowitz's test (Forecast > Evaluate > Density calibration
        tests)."""
        if not self._has_density():
            raise SpecificationError(f"{self.label or 'these forecasts'} have no densities: no standard errors or draws")
        e = self.errors.dropna(subset=["pit"])
        names = list(variables) if variables else list(dict.fromkeys(e["variable"]))
        a, b = (float(x) for x in interval)
        whole = a == 0 and b == 1

        def p(make: Callable[[], Any]) -> float:
            try:
                return float(make().p_value)
            except (SpecificationError, NotFoundError, np.linalg.LinAlgError):
                return float("nan")  # too few forecasts for the test

        def chi(v: str, h: int) -> float:
            try:
                return float(self.pit_uniformity(v, h, bins).rows[0][3])
            except (SpecificationError, NotFoundError):
                return float("nan")

        rows, index, steps = [], [], []
        for v in names:
            for h in sorted(e.loc[e["variable"] == v, "horizon"].unique()):
                h = int(h)
                k = self._pit_steps(v, h)
                steps.append(k)
                rows.append([int(((e["variable"] == v) & (e["horizon"] == h)).sum()), k,
                             chi(v, h) if whole else float("nan"),
                             p(lambda: self.rossi_sekhposyan(v, h, "ks", (a, b), draws=draws, seed=seed)),  # noqa: B023 (called in this iteration)
                             p(lambda: self.rossi_sekhposyan(v, h, "cvm", (a, b), draws=draws, seed=seed)),  # noqa: B023
                             p(lambda: self.knuppel(v, h)),  # noqa: B023
                             p(lambda: self.pit_test(v, h))])  # noqa: B023
                index.append(f"{v}, h={h}")
        part = "" if whole else f" over [{a:g}, {b:g}]"
        columns = ["n", "steps", f"uniform, {int(bins)} bins (chi-squared)", f"Rossi-Sekhposyan KS{part}", f"Rossi-Sekhposyan CvM{part}",
                   "Knüppel (4 moments)", "Berkowitz"]
        notes = ["p-values: small values reject calibrated densities (uniform PITs). Blank: too few forecasts"
                 + ("" if whole else ", or a test of the whole interval") + ".",
                 "Rossi-Sekhposyan: asymptotic critical values one step ahead over (0, 1); otherwise a block multiplier bootstrap "
                 f"({int(draws)} draws, seed {int(seed)}), which allows for the correlation of h-step PITs. Knüppel: the first four raw "
                 "moments of the standardised PITs, with a Newey-West covariance (lags at least h - 1).",
                 "Chi-squared and Berkowitz take the PITs as independent: read them with care beyond one step ahead."]
        if any(k > 1 for k in steps) and "steps" in self.errors.columns:
            notes.append("Steps: the most quarters ahead at that horizon, which the tests allow for (the horizon counts days).")
        return Table(columns, rows, index=index, title=f"Density calibration tests{': ' + self.label if self.label else ''}",
                     notes=self._status_notes(notes, densities=True))

    def _quantile_columns(self) -> dict[float, str]:
        """The quantiles each forecast keeps (columns ``q0.05``... of an at-risk backtest): level -> column, in order."""
        found = {_quantile_of(c): c for c in self.errors.columns if isinstance(c, str) and c.startswith("q")}
        return {q: found[q] for q in sorted(q for q in found if 0 < q < 1)}

    @api("pymetrix:backtest.quantile_hits")
    def quantile_hits(self, variables: Sequence[str] | None = None, quantiles: Sequence[float] | None = None, lags: int = 4, *,
                      min_forecasts: int = 20) -> Table:
        """The hit tests of the quantile forecasts, by variable, horizon and quantile (an at-risk backtest's, which keep
        their quantiles): the hits, Kupiec's (1995) proportion-of-failures test and Engle and Manganelli's (2004)
        dynamic quantile test with ``lags`` lagged hits (``pymetrix.stats.kupiec``, ``dynamic_quantile``). A hit is an
        outturn below a quantile at or below the median (growth below growth at risk), or above one above the median,
        whose tail then has probability 1 - q. ``quantiles``: the levels to test (default: every one kept)
        (Forecast > Evaluate > Quantile hit tests). Each row's ``evidence`` is "insufficient" when it has fewer than
        ``min_forecasts`` scored forecasts (20 by default, as ``tail_calibration``): its tests are still given, but too
        few forecasts cannot judge calibration, and a large p-value there is not a pass."""
        import warnings

        from .quantile_risk import _check_min_forecasts, _evidence
        from .stats.evaluation import dynamic_quantile, kupiec

        least = _check_min_forecasts(min_forecasts)

        columns = self._quantile_columns()
        kept = list(columns)
        if not kept:
            raise SpecificationError(f"{self.label or 'these forecasts'} keep no quantiles: an at-risk backtest "
                                     "(Estimate → VARs and local projections → At-risk backtest…) has them")
        asked = [float(q) for q in quantiles] if quantiles else kept
        missing = [q for q in asked if not any(np.isclose(q, k) for k in kept)]
        if missing:
            raise NotFoundError(f"no {', '.join(f'{q:g}' for q in missing)} quantile kept; kept: {', '.join(f'{q:g}' for q in kept)}")
        e = self.errors.dropna(subset=["actual"])
        names = list(variables) if variables else list(dict.fromkeys(e["variable"]))
        unknown = [v for v in names if v not in set(e["variable"])]
        if unknown:
            raise NotFoundError(f"no scored forecasts of {', '.join(unknown)}")

        def test(make: Callable[[], Any]) -> tuple[float, float, dict[str, Any]]:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    r = make()
            except (SpecificationError, np.linalg.LinAlgError):
                return float("nan"), float("nan"), {}  # too few forecasts for the test
            return float(r.statistic), float(r.p_value), dict(r.details or {})

        rows, index, gaps = [], [], []
        for v in names:
            for h in sorted(e.loc[e["variable"] == v, "horizon"].unique()):
                g = e[(e["variable"] == v) & (e["horizon"] == h)].sort_values("target")
                targets = pd.PeriodIndex(g["target"]) if isinstance(g["target"].iloc[0], pd.Period) else pd.Index(g["target"].astype(str))
                for q in asked:
                    level = next(k for k in kept if np.isclose(q, k))
                    quantile = g[columns[level]].to_numpy(float)
                    actual = g["actual"].to_numpy(float)
                    upper = level > 0.5
                    hits = (actual > quantile) if upper else (actual < quantile)
                    tail = 1 - level if upper else level
                    hit = pd.Series(hits.astype(float), index=targets)
                    lr, p_lr, _ = test(lambda: kupiec(hit, tail))  # noqa: B023 (called in this iteration)
                    dq, p_dq, about = test(lambda: dynamic_quantile(hit, pd.Series(quantile, index=targets), tail, lags))  # noqa: B023
                    if about.get("calendar gaps"):
                        gaps.append(f"{v}, h={int(h)}")
                    rows.append([len(g), int(hits.sum()), float(hits.mean()) if len(g) else float("nan"), tail, lr, p_lr, dq, p_dq,
                                 _evidence(len(g), least)])
                    index.append(f"{v}, h={int(h)}, q={level:g}" + (" (above)" if upper else ""))
        notes = ["Hits: outturns below the quantile (above it for a quantile above the median, marked: its tail has probability "
                 "1 - q). Expected: the share of hits when the quantile is right.",
                 "Kupiec: likelihood ratio of the share of hits against the expected share, chi-squared(1). Dynamic quantile "
                 f"(Engle and Manganelli): the demeaned hits on a constant, {int(lags)} lag{'' if int(lags) == 1 else 's'} of themselves and the quantile, "
                 "chi-squared with as many degrees of freedom as regressors. Small p-values reject the quantile. Blank: too few forecasts.",
                 "Beyond one step ahead the hits overlap and are correlated even when the quantile is right: the dynamic quantile "
                 "test then rejects too often."]
        short = [i for i, r in zip(index, rows) if r[-1] == "insufficient"]
        if short:
            notes.insert(0, f"Too few forecasts to judge calibration, not a pass: {', '.join(short)} (fewer than {least}, "
                            "min_forecasts; evidence: insufficient).")
        if gaps:
            notes.append(f"Periods missing between the forecasts of {', '.join(dict.fromkeys(gaps))}: the lags join the forecasts "
                         "either side of a gap.")
        return Table(["n", "hits", "hit rate", "expected", "Kupiec LR", "Kupiec p-value", "DQ", "DQ p-value", "evidence"], rows, index=index,
                     title=f"Quantile hit tests{': ' + self.label if self.label else ''}", notes=tuple(notes))

    def weighted_scores(self, variables: Sequence[str] | None = None, threshold: float | None = None, tail: str = "lower") -> pd.DataFrame:
        """By variable and horizon: n, the average CRPS and the averages of Gneiting and Ranjan's (2011) quantile-weighted
        CRPS: ``left`` ((1 - tau)^2, the lower tail), ``right`` (tau^2), ``centre`` (tau (1 - tau)) and ``tails``
        ((2 tau - 1)^2). With ``threshold``, also the threshold-weighted CRPS over the ``tail`` below (or above) it,
        for normal densities and those fitted to quantiles (every ``Predictive`` kind; those from draws or a pool are not kept to score again: blank). Lower is
        better."""
        from .stats.calibration import check_weighting
        from .stats.density import crps_normal

        check_weighting(None, threshold, tail)
        columns = ["n", "CRPS", *_WEIGHTS] + (["threshold"] if threshold is not None else [])
        if not self._has_density():
            return pd.DataFrame(columns=columns)
        e = self.errors.dropna(subset=["crps"])
        if variables:
            e = e[e["variable"].isin(variables)]
        e = e.copy()
        for w in _WEIGHTS:
            if f"crps {w}" not in e.columns:
                e[f"crps {w}"] = np.nan
        if threshold is not None:
            normal = (e["density"] == "normal").to_numpy() if "density" in e.columns else np.zeros(len(e), bool)
            tw = np.full(len(e), np.nan)
            if normal.any():
                tw[normal] = crps_normal(e["actual"].to_numpy(float)[normal], e["forecast"].to_numpy(float)[normal],
                                         e["sd"].to_numpy(float)[normal], threshold=float(threshold), tail=tail)
            if "predictive" in e.columns:  # distributions fitted to quantiles (at_risk, quantile nowcasts): every kind
                for j, dist in enumerate(e["predictive"]):
                    if hasattr(dist, "quantile") and np.isfinite(float(e["actual"].iloc[j])):
                        tw[j] = _predictive_weighted(float(e["actual"].iloc[j]), dist, float(threshold), tail)["crps"]
            e["threshold"] = tw
        g = e.groupby(["variable", "horizon"])
        out = pd.DataFrame({"n": g.size(), "CRPS": g["crps"].mean(), **{w: g[f"crps {w}"].mean() for w in _WEIGHTS}})
        if threshold is not None:
            out["threshold"] = g["threshold"].mean()
        return out[columns]

    @api("pymetrix:backtest.weighted_accuracy")
    def weighted_accuracy(self, variables: Sequence[str] | None = None, threshold: float | None = None, tail: str = "lower") -> Table:
        """``weighted_scores`` as a table (Forecast > Evaluate > Density calibration tests, Weighted CRPS)."""
        frame = self.weighted_scores(variables, threshold, tail)
        cols = list(frame.columns)
        names = {"left": "left tail", "right": "right tail", "centre": "centre", "tails": "both tails"}
        if threshold is not None:
            names["threshold"] = f"{'below' if tail == 'lower' else 'above'} {float(threshold):g}"
        rows = [[int(r["n"]), *[r[c] for c in cols[1:]]] for _, r in frame.iterrows()]
        notes = ["Lower is better, in the variable's units. CRPS: Gneiting and Ranjan's (2011) quantile-weighted CRPS, "
                 "2 int QS_tau w(tau) dtau, with w = 1; left tail (1 - tau)^2; right tail tau^2; centre tau (1 - tau); both "
                 "tails (2 tau - 1)^2. Compare models on one weight with Compare backtests (loss: a weighted CRPS)."]
        if threshold is not None:
            notes.append(f"{names['threshold'].capitalize()}: the threshold-weighted CRPS, int (F(z) - 1{{y <= z}})^2 dz over z "
                         f"{names['threshold']}; for normal densities and fitted predictive distributions (skewed t, skew normal, interpolated) only (draws and pools are not kept to score again).")
        return Table([cols[0], *[names.get(c, c) for c in cols[1:]]], rows, index=[f"{v}, h={h}" for v, h in frame.index],
                     title=f"Weighted CRPS{': ' + self.label if self.label else ''}", notes=self._status_notes(notes, densities=True))

    def summary(self) -> Table:
        """The backtest's evaluation table, as ``evaluation()`` gives it: what every result answers."""
        return self.evaluation()

    def evaluation(self, variables: Sequence[str] | None = None, coverage: float = 0.9) -> Table:
        """The tests of each variable and horizon at a glance (p-values): Mincer-Zarnowitz efficiency, and for
        density forecasts the Berkowitz test of the PITs and the Christoffersen test of the ``coverage`` intervals."""
        from ._api import check_coverage

        check_coverage(coverage)
        e = self.errors.dropna(subset=["error"])
        names = list(variables) if variables else list(dict.fromkeys(e["variable"]))
        dens = self._has_density()
        prob = self._is_probability()

        def p(make: Callable[[], Any]) -> float:
            try:
                return float(make().p_value)
            except (SpecificationError, NotFoundError, np.linalg.LinAlgError):
                return float("nan")  # too few forecasts for the test

        rows, index = [], []
        for v in names:
            for h in sorted(e.loc[e["variable"] == v, "horizon"].unique()):
                row = [int(((e["variable"] == v) & (e["horizon"] == h)).sum()), p(lambda: self.efficiency(v, h))]  # noqa: B023 (called in this iteration)
                if dens:
                    row += [p(lambda: self.pit_test(v, h)), p(lambda: self.interval_test(v, h, coverage))]  # noqa: B023 (called in this iteration)
                if prob:
                    row.append(p(lambda: self.direction_test(v, h)))  # noqa: B023 (called in this iteration)
                rows.append(row)
                index.append(f"{v}, h={h}")
        columns = (["n", "efficiency (MZ)"] + (["PIT (Berkowitz)", f"{coverage:.0%} intervals (Christoffersen)"] if dens else [])
                   + (["events at 0.5 (Pesaran-Timmermann)"] if prob else []))
        notes = ["p-values: small values reject efficiency, calibrated densities, or correct interval coverage. Blank: too few forecasts."]
        if prob:
            notes.append("Pesaran-Timmermann: one-sided p-value of the test that forecasting the event at a probability of 0.5 or "
                         "more is no better than chance (Event forecasts gives the hit and false-alarm rates).")
        if dens:
            notes.append("The Berkowitz and Christoffersen tests assume independent PITs and misses: read them with care beyond one step ahead.")
        return Table(columns, rows, index=index, title=f"Forecast evaluation tests{': ' + self.label if self.label else ''}",
                     notes=self._status_notes(notes, densities=dens))

    def _status_notes(self, notes: Sequence[str], densities: bool = False) -> list[str]:
        """A table's ``notes`` with how the refits ended (a caution first when an origin's did not converge) and, for
        density scores, what the densities are (normal from standard errors, or simulated draws) and whether parameter
        uncertainty is left out of them (``provenance.spec["parameter uncertainty"]``)."""
        from .metadata import NOT_CONVERGED

        prov = getattr(self, "provenance", None)
        out = list(notes)
        if prov is not None and prov.converged is False:
            which = [w for w in (prov.warnings or ()) if "converge" in w.lower()]
            out[:0] = [NOT_CONVERGED, "At least one origin's refit did not converge" + (f": {'; '.join(which[:3])}" if which else "")]
        if densities and "density" in self.errors.columns:
            kinds = [k for k in dict.fromkeys(self.errors["density"].dropna()) if k]
            if kinds:
                out.append("Densities: " + "; ".join(_DENSITY_BASIS.get(k, k) for k in kinds) + ".")
            out += self._parameter_notes()
        return out

    def _parameter_notes(self) -> list[str]:
        """Whether the densities leave parameter uncertainty out (a shrinkage fit's: it has no coefficient covariance
        to draw from), as the backtest's provenance records it: a note for a table, or none."""
        spec = getattr(getattr(self, "provenance", None), "spec", None)
        left_out = spec.get("parameter uncertainty") if isinstance(spec, Mapping) else None
        return [f"Coefficients {left_out}."] if left_out else []

    def weights_table(self) -> Table:
        """A combination's average weight on each member, by variable and horizon."""
        if self.weights is None or len(self.weights) == 0:
            raise SpecificationError("this backtest is not a combination: it has no weights")
        members = list(dict.fromkeys(self.weights["member"]))
        frame = self.weights.groupby(["variable", "horizon", "member"], sort=False)["weight"].mean().unstack("member")[members]
        rows = [[float(r[m]) for m in members] for _, r in frame.iterrows()]
        return Table(members, rows, index=[f"{v}, h={h}" for v, h in frame.index], title="Average combination weights",
                     notes=("Weights are estimated at each origin from the outcomes known then; equal until there is enough history.",))

    def plot_pit(self, variables: Sequence[str] | None = None, horizon: int = 1, bins: int = 10, bands: bool = True,
                 coverage: float = 0.9) -> Any:
        """Histograms of the PITs at ``horizon``, as densities (1 throughout for well-calibrated forecasts): a hump
        means the predictive densities are too wide, a U too narrow, a slope a biased forecast. With ``bands``, each
        bin's ``coverage`` band under calibration (``pit_histogram``) is shaded: a bar outside it is unusual by chance
        (pointwise: about one bin in ten falls outside a 90% band). A logit or probit backtest's histogram is of the
        non-randomised PIT, without bands."""
        from .figures import Band, Bars, Figure, Panel, Rule

        prob = self._is_probability()
        if not self._has_density() and not prob:
            raise SpecificationError(f"{self.label or 'these forecasts'} have no densities: no standard errors or draws")
        e = self.errors[self.errors["horizon"] == int(horizon)]
        e = e.dropna(subset=["actual"] if prob else ["pit"])
        names = list(variables) if variables else list(dict.fromkeys(e["variable"]))
        panels = []
        for v in names:
            frame = self.pit_histogram(v, horizon, bins, coverage)
            heights = pd.Series(frame["height"].to_numpy(float), index=np.round(frame.index.to_numpy(float), 3))
            layers: list[Any] = []
            if bands and frame["band low"].notna().all():
                at = np.append(frame["from"].to_numpy(float), 1.0)
                layers.append(Band(pd.Series(np.append(frame["band low"], frame["band low"].iloc[-1]), index=at),
                                   pd.Series(np.append(frame["band high"], frame["band high"].iloc[-1]), index=at),
                                   f"{coverage:.0%} band if calibrated", color="#888888", step=True))
            layers += [Bars(heights, "PIT"), Rule(1.0, "--")]
            what = " (non-randomised)" if prob else ""
            panels.append(Panel(tuple(layers), title=f"{v}, h={horizon} ({frame.attrs['n']} forecasts){what}", xlabel="PIT",
                                legend=False))
        return Figure(tuple(panels), title="PIT histograms", columns=2 if len(panels) > 3 else 1)

    def plot(self, variable: str | None = None, horizon: int = 1, title: str = "") -> Figure:
        """The forecasts of ``variable`` (default: the first) at ``horizon`` against the outturns, by target period: a
        line for each (``backtest_figure``). Probability forecasts (a logit or probit's) are drawn with the periods of
        the event shaded. ``plot_accuracy`` draws the RMSE by horizon."""
        return backtest_figure(self, variable, horizon=horizon, title=title)

    def plot_accuracy(self, variables: Sequence[str] | None = None) -> Any:
        """RMSE by horizon for each variable."""
        from .figures import Bars, Figure, Panel

        e = self.errors.dropna(subset=["error"])
        names = list(variables) if variables else list(dict.fromkeys(e["variable"]))
        panels = []
        for v in names:
            rmse = e[e["variable"] == v].groupby("horizon")["error"].apply(lambda x: float(np.sqrt(np.mean(x**2))))
            panels.append(Panel((Bars(rmse, "RMSE"),), title=v, xlabel="horizon"))
        return Figure(tuple(panels), columns=2 if len(panels) > 3 else 1)

    def __repr__(self) -> str:
        origins = self.errors["origin"].nunique() if len(self.errors) else 0
        return f"<Backtest {self.label}: {origins} origins, horizons 1-{self.errors['horizon'].max() if len(self.errors) else 0}>"


@maturity("stable")
@api("pymetrix:backtest", version=2)
def backtest(fitted: Any, data: Dataset, origins: tuple[Any, Any], horizon: int = 8, vintages: Mapping[Any, Dataset] | None = None,
             variable: str | None = None, label: str = "", window: int | None = None, outcomes: Any = None) -> Backtest:
    """Re-estimate at each origin from ``origins[0]`` to ``origins[1]`` and forecast ``horizon`` periods ahead.

    ``fitted`` is a fitted equation or VAR (its specification and method are re-estimated on data up to each
    origin), another fitted model that keeps its specification (``spec``, e.g. exponential smoothing), a
    specification with ``fit(data, span=...)``, or a function ``(data, origin) -> fit``. With
    ``vintages`` (origin -> the dataset as it was then) each origin uses the data available at the time;
    errors are always measured against ``data`` (the latest release). Each refit keeps the fit's specification
    (``FitSpecification``): its requested start, row condition (``where``) and weight series are carried to every
    origin and only the end moves; an origin whose data lack the weight series or a series the condition reads is
    refused. ``window``: estimate on the last ``window`` periods to each origin (a rolling window, which overrides the
    start) instead of all of them from the start (an expanding window). ``samples`` gives each origin's effective sample. ``variable``
    names a single-equation forecast's column (default: the fit's dependent variable); it was called ``target``.

    ``outcomes``: the release each forecast is scored against. None (the default) scores against ``data``, as before.
    With ``vintages`` (the series' vintages, one at each origin), choose the release: ``"first"`` (each period's first
    release: the first origin's data that has it), ``"latest"`` (``data``, as the default does) or a fixed maturity
    ``k`` (an integer: each period's k-th release among the origins' data). A period whose chosen release is not in
    the vintages (a target after the last origin, or one not yet released k times) has no outcome: it is not scored,
    and said so, never scored against a later release instead. The provenance records the selection.

    Each forecast keeps its predictive standard deviation (``sd``) and its density is scored against the outcome
    (``log score``, ``crps``, ``pit``): as a normal, or from the simulated draws of fits that make them (Bayesian
    VARs, BART learners). See ``density_scores`` and ``evaluation``.

    A logit or probit equation forecasts the probability of the event from its regressors in each target period (so
    lag them for genuine forecasts): each row's ``log score`` is the log of the probability given to what happened, and
    its squared error the Brier score. See ``probability_scores``, ``calibration`` and ``plot_calibration``."""
    if data.time_axis is None:
        raise SpecificationError("backtests need time-series data")
    if horizon < 1:
        raise SpecificationError("horizon must be 1 or more")
    if window is not None and int(window) < 2:
        raise SpecificationError("a rolling window needs at least two periods")
    release = None if outcomes is None else _release_number(outcomes)
    if outcomes is not None and vintages is None:
        raise SpecificationError("choose a release (outcomes=) only with the series' vintages: give vintages= (origin -> "
                                 "the dataset as it was then)")
    refit, fit_spec = _refit(fitted, window)
    freq = data.frame.index.freq
    start, end = pd.Period(str(origins[0]), freq=freq), pd.Period(str(origins[1]), freq=freq)
    vint = {pd.Period(str(k), freq=freq): v for k, v in (vintages or {}).items()}
    rows = []
    actuals: dict[str, pd.Series] = {}
    from .progress import report

    origins = pd.period_range(start, end, freq=freq)
    if release is not None:  # each origin's data must be there before the outturns are taken from them
        missing_origins = [str(o) for o in origins if o not in vint]
        if missing_origins:
            raise NotFoundError(f"no vintage for origin {missing_origins[0]}")
    outcome_text = "data as given" if outcomes is None else (
        "latest (data)" if release is None else "first release" if release == 1 else f"release {release}")

    def actual_of(v: str) -> pd.Series:
        """What forecasts of ``v`` are scored against: ``data``'s values, or each period's chosen release in the
        origins' vintages (in the order of the origins)."""
        if release is None:
            return _outcomes(data, v, actuals)
        key = f"\0release {release}\0{v}"
        if key not in actuals:
            columns = [_outcomes(vint[o], v, {}).astype(float) for o in origins]
            table = pd.concat(columns, axis=1) if columns else pd.DataFrame()
            values = table.to_numpy(float)
            chosen = np.full(len(table), np.nan)
            for i, row in enumerate(values):
                seen = row[np.isfinite(row)]
                if len(seen) >= release:
                    chosen[i] = seen[release - 1]
            actuals[key] = pd.Series(chosen, index=table.index)
        return actuals[key]
    fits: dict[str, Any] = {}  # origin -> the fit made there, for the backtest's provenance
    coefficient_notes: dict[str, list[str]] = {}  # what the forecasts say of their coefficients -> the origins
    for k, origin in enumerate(origins):
        report(k / max(len(origins), 1), f"forecast origin {origin} ({k + 1} of {len(origins)})")  # Cancel stops here
        d = vint.get(origin, data)
        if vintages is not None and origin not in vint:
            raise NotFoundError(f"no vintage for origin {origin}")
        fit = refit(d, origin)
        fits[str(origin)] = fit
        span = (str(origin + 1), str(origin + horizon))
        about: dict[str, Any] = {}
        means, sds, draws = _forecast_parts(fit, d, span, variable, about)
        if "coefficients" in about:
            coefficient_notes.setdefault(about["coefficients"], []).append(str(origin))
        probability = _probability_fit(fit)
        for v in _variables(means):
            for period, value in means[v].items():
                h = (period - origin).n
                actual = float(actual_of(v).get(period, np.nan))
                sd = float(sds[v].get(period, np.nan)) if v in sds.columns else np.nan
                row = {"origin": str(origin), "target": period, "horizon": h, "variable": v, "forecast": float(value),
                       "actual": actual, "error": float(actual - value), "sd": sd}
                row.update(_probability_row(actual, float(value)) if probability else
                           _density_row(actual, float(value), sd, None if draws is None else draws[v].loc[period].to_numpy(float)))
                rows.append(row)
    from .progress import check

    check()  # Cancel pressed during the last origin: stop before the result is made and published
    from ._capture import data_fingerprint
    from ._version import __version__
    from .metadata import Provenance

    errors = pd.DataFrame(rows)
    measured = sorted(set(errors["variable"])) if len(errors) else []
    refits = _refit_record(fits)
    waiting = errors[errors["actual"].isna()] if len(errors) else errors
    spec = {"what": type(fitted).__name__, "origins": [str(o) for o in origins], "horizon": horizon,
            "real time": vintages is not None, "window": f"rolling, {int(window)} periods" if window else "expanding"}
    if outcomes is not None:  # a release chosen: said, as ForecastStore.errors says it
        spec["outcomes"] = outcome_text
    if refits["spec"]:
        spec["model"] = refits["spec"]
    spec["re-estimates"] = _reestimates("origins", fits)
    if fit_spec is not None:  # what every origin's refit carried forward, where it came from, and the rows each one used
        spec["fit specification"] = fit_spec.to_dict()
        if fit_spec.source:
            spec["sample source"] = fit_spec.source
    samples = _effective_samples(fits)
    if samples:
        spec["estimation samples"] = samples
    if coefficient_notes:  # e.g. a shrinkage fit's: no coefficient covariance, so the densities leave parameter uncertainty out
        spec["parameter uncertainty"] = "; ".join(
            text if len(where) == len(origins) else f"{text} (origin{'s' if len(where) > 1 else ''} {', '.join(where)})"
            for text, where in coefficient_notes.items())
    prov = Provenance(data_vintages={n: data.variables[n].vintage for n in measured if n in data.variables},
                      spec=spec,
                      method={"type": "pseudo out-of-sample backtest", "vintages": len(vintages or {}), **refits["method"]},
                      sample=(str(origins[0]), str(origins[-1])) if len(origins) else None, nobs=len(errors) - len(waiting), dropped=len(waiting),
                      package_version=__version__, data_fingerprint=data_fingerprint(data, measured),
                      warnings=refits["warnings"], messages=refits["messages"], converged=refits["converged"],
                      backend=refits["backend"], options=refits["options"],
                      rows=[[str(origins[0]), str(origins[-1])]] if len(origins) else None,
                      dropped_rows=_waiting_rows(waiting, outcome_text if release is not None else ""),
                      vintage_request=_vintage_requests(data, vint))
    return Backtest(errors, label, prov)


@call_migration("pymetrix:backtest", 1)
def _backtest_variable(arguments: dict[str, Any]) -> dict[str, Any]:  # version 2: target became variable
    arguments["variable"] = arguments.pop("target", None)
    return arguments


def _reestimates(over: str, fits: Mapping[Any, Any], **more: Any) -> dict[str, Any]:
    """A multi-fit result's re-estimates, for its provenance (``views.sample_text`` reads it): what they run over
    (``"origins"``, ``"windows ending"``), how many, and the estimation samples of the first and the last."""
    samples = [tuple(p.sample) for f in fits.values() if (p := getattr(f, "provenance", None)) is not None and p.sample]
    out: dict[str, Any] = {"over": over, "count": len(fits), **{k: v for k, v in more.items() if v}}
    if samples:
        out["first"], out["last"] = [str(x) for x in samples[0]], [str(x) for x in samples[-1]]
    return out


def _refit_record(fits: Mapping[str, Any]) -> dict[str, Any]:
    """What the fits made at each origin say about themselves, for a backtest's provenance: the model and method
    re-estimated, the library and its options (one entry when every origin used the same), and the warnings and
    messages, each with the origins where it arose."""
    provs = {o: getattr(f, "provenance", None) for o, f in fits.items()}
    provs = {o: p for o, p in provs.items() if p is not None}

    def same(field: str) -> Any:
        values = [getattr(p, field, None) for p in provs.values()]
        values = [v for v in values if v]
        if not values:
            return None
        first = values[0]
        return first if all(v == first for v in values) else {"by origin": {o: getattr(p, field, None) for o, p in provs.items()}}

    def gathered(field: str) -> tuple[str, ...]:
        where: dict[str, list[str]] = {}
        for o, p in provs.items():
            for text in getattr(p, field, ()) or ():
                where.setdefault(text, []).append(o)
        return tuple(f"{text} (origin{'s' if len(os) > 1 else ''} {', '.join(os)})" for text, os in where.items())

    model = next(iter(provs.values()), None)
    method = {"refit": dict(model.method)} if model is not None and model.method else {}
    converged = [p.converged for p in provs.values() if p.converged is not None]
    return {"spec": dict(model.spec) if model is not None and model.spec else {}, "method": method,
            "backend": same("backend"), "options": same("options"), "warnings": gathered("warnings"),
            "messages": gathered("messages"), "converged": all(converged) if converged else None}


def _waiting_rows(waiting: pd.DataFrame, release: str = "") -> dict[str, Any] | None:
    """The forecasts that have no outcome yet: not scored, listed as dropped rows (the first 50). ``release``: the
    release chosen (``outcomes=``), when it is not the data's."""
    if not len(waiting):
        return None
    why = f"no {release} in the vintages" if release else "no outcome yet"
    rows = [[f"{r.variable} at {r.target} from {r.origin}", why] for r in waiting.itertuples()]
    out: dict[str, Any] = {"by_reason": {why: len(rows)}, "rows": rows[:50]}
    if len(rows) > 50:
        out["more"] = len(rows) - 50
    return out


def _vintage_requests(data: Dataset, vintages: Mapping[Any, Dataset]) -> dict[str, Any]:
    """Which data were asked for: the outcomes' (the latest release, as asked), and each origin's when they differ."""
    out: dict[str, Any] = {"outcomes": dict(data.meta.vintage or {"policy": "unknown"})}
    if vintages:
        out["origins"] = {str(o): dict(d.meta.vintage or {"policy": "unknown"}) for o, d in vintages.items()}
    return out


@maturity("stable")
@positional()
def diebold_mariano(e1: np.ndarray, e2: np.ndarray, horizon: int = 1, loss: str = "squared", small_sample: bool = True) -> TestResult:
    """Diebold-Mariano (1995) test that two forecasts are equally accurate, from their errors at one horizon.

    The loss differential's variance allows for the MA(h-1) correlation of h-step errors; ``small_sample``
    applies the Harvey, Leybourne and Newbold (1997) correction and Student-t p-values. A negative statistic
    means the first forecast is more accurate. ``horizon`` is a whole number from 1 to n - 1.

    Errors given as series indexed by target period are matched on it, and the lags count calendar periods: with a
    gap in the targets, forecasts either side of it are not taken as adjacent. Arrays are taken as consecutive.
    A loss differential that is the same non-zero value at every target has no estimated variance: the statistic is
    then +-infinity (the sign of the mean difference) with p-value 0, and a note says so; identical losses give NaN
    and p-value 1."""
    positions = None
    if isinstance(e1, pd.Series) and isinstance(e2, pd.Series):
        from .stats.evaluation import _dated

        (e1, e2), positions = _dated(e1, e2)
    e1, e2 = np.asarray(e1, float), np.asarray(e2, float)
    if e1.shape != e2.shape or e1.ndim != 1:
        raise SpecificationError("give two error series of the same length")
    if loss == "squared":
        d = e1**2 - e2**2
    elif loss == "absolute":
        d = np.abs(e1) - np.abs(e2)
    else:
        raise SpecificationError("loss must be 'squared' or 'absolute'")
    return _dm_result(d, horizon, loss, small_sample, positions)


def _dm_result(d: np.ndarray, horizon: int, loss: str, small_sample: bool = True, positions: np.ndarray | None = None) -> TestResult:
    """Diebold-Mariano on a loss differential (first less second): a negative statistic favours the first.
    ``positions``: each target's calendar period (in order), for lags in calendar periods."""
    from .stats import TestResult
    from .stats.evaluation import calendar_note, differential_notes
    from .stats.evaluation import mean_differential_test as mean_test

    stat, df, p = mean_test(d, horizon, small_sample, positions)
    return TestResult("Diebold-Mariano" + (" (HLN)" if small_sample else ""), "the two forecasts are equally accurate",
                      stat, df, p, "t" if small_sample else "normal",
                      details={"mean loss differential": float(np.mean(d)), "observations": len(d), "horizon": int(horizon), "loss": loss,
                               **calendar_note(positions), **differential_notes(d)})


def _named(backtests: Mapping[str, Backtest] | Sequence[Backtest]) -> dict[str, Backtest]:
    """Backtests by name: a mapping's keys, else their labels (numbered when missing or repeated)."""
    if isinstance(backtests, Mapping):
        return {str(k): v for k, v in backtests.items()}
    members: dict[str, Backtest] = {}
    for i, bt in enumerate(backtests):
        name = bt.label or f"forecast {i + 1}"
        members[name if name not in members else f"{name} ({i + 1})"] = bt
    return members


def _ahead(horizon: int, freq: str) -> str:
    """``horizon`` periods in words, for a chart: "1 quarter ahead", "12 months ahead"."""
    unit = {"Q": "quarter", "M": "month", "Y": "year", "A": "year", "W": "week", "D": "day", "B": "business day"}.get(freq[:1], "period")
    return f"{horizon} {unit}{'' if horizon == 1 else 's'} ahead"


@maturity("beta")
@positional(2)
@api("pymetrix:backtest_figure")
def backtest_figure(backtests: Backtest | Mapping[str, Backtest] | Sequence[Backtest], variable: str | None = None,
                    horizon: int = 1, title: str = "") -> Figure:
    """Forecasts and outturns: each backtest's forecasts of ``variable`` at ``horizon`` against what happened, by target
    period, in one chart. ``backtests``: one backtest, several (a mapping of names to backtests, or a sequence, named by
    their labels), each its own line beside the outturn's. ``variable`` defaults to the first backtest's first.

    One backtest with normal densities also shows its central 90% interval. Probability forecasts (a logit or probit's
    backtest) are drawn on a scale of 0 to 1 with the periods of the event (an outturn of 1) shaded. The footnote gives
    each one's RMSE (Brier score for probabilities) over the targets drawn and the outturn the backtests were scored
    against; the backtests must agree on it (``Backtest.with_outturn`` rescores one)."""
    from .figures import PALETTE, Band, Figure, Line, Panel, _notes

    members = {"": backtests} if isinstance(backtests, Backtest) else _named(backtests)
    if not members:
        raise SpecificationError("give at least one backtest to plot")
    first = next(iter(members.values()))
    if variable is None:
        if not len(first.errors):
            raise SpecificationError(f"{first.label or 'the backtest'} has no forecasts to plot")
        variable = str(first.errors["variable"].iloc[0])
    horizon = int(horizon)
    if len(members) > 1:
        _check_common_outturns(members, variable, horizon)
    rows = {name: bt._rows(variable, horizon).sort_index() for name, bt in members.items()}
    probability = all(bt._is_probability() for bt in members.values())
    targets = pd.PeriodIndex(sorted(set().union(*(r.index for r in rows.values()))))
    periods = pd.period_range(targets[0], targets[-1], freq=targets.freq)
    actual = pd.Series(np.nan, index=periods)
    for r in rows.values():  # the outturns, from every backtest (they agree, checked above)
        actual = actual.combine_first(r["actual"].astype(float))
    layers: list[Any] = []
    solo = len(members) == 1
    name_of = {name: name or first.label or "forecast" for name in members}
    if not probability:
        layers.append(Line(actual.rename(variable), "outturn", color="#222222", width=2.0))
    for k, (name, r) in enumerate(rows.items()):
        color = PALETTE[k % len(PALETTE)]
        forecast = r["forecast"].astype(float).reindex(periods)
        if solo and not probability and "density" in r.columns and r["density"].eq("normal").all() and r["sd"].notna().all():
            from scipy.stats import norm

            z = float(norm.ppf(0.95))
            sd = r["sd"].astype(float).reindex(periods)
            layers.insert(0, Band(forecast - z * sd, forecast + z * sd, "90% interval", color=color))
        layers.append(Line(forecast.rename(name_of[name]), name_of[name], color=color, style="-" if solo else "--"))
    freq = targets.freqstr
    ahead = _ahead(horizon, freq)
    scores = []
    for name, r in rows.items():
        scored = r.dropna(subset=["actual"])
        if len(scored):
            value = float(np.mean((scored["actual"].astype(float) - scored["forecast"].astype(float)) ** 2))
            scores.append(f"{name_of[name]} {value:.3f}" if probability else f"{name_of[name]} {np.sqrt(value):.3g}")
    measure = "Brier score" if probability else "RMSE"
    footnote = [f"Each forecast made {ahead.removesuffix(' ahead')} before the period it forecasts, from the model re-estimated on "
                "the data to then.",
                (f"{measure}: " + "; ".join(scores) + "." if scores else ""),
                f"Outturn: {_outturn_convention(first) or 'the data the backtest' + ('s were' if len(members) > 1 else ' was') + ' scored on'}."]
    shade: tuple[tuple[str, str, str], ...] = ()
    if probability:
        from .figures import _runs

        shade = tuple((a, b, f"{variable} = 1") for a, b, _ in _runs(actual.fillna(0).rename(variable)))
        footnote.insert(1, f"Shaded: the periods in which {variable} was 1.")
        panel = Panel(tuple(layers), ylabel=f"probability that {variable} = 1")
    else:
        if solo and layers and isinstance(layers[0], Band):
            footnote.insert(1, "Band: the central 90% interval of each forecast's normal density.")
        panel = Panel(tuple(layers), ylabel=variable)
    label = name_of[next(iter(members))] if solo else ", ".join(name_of[n] for n in members)
    heading = title or (f"Probability forecasts of {variable}, {ahead}" if probability else f"Forecasts and outturns of {variable}, {ahead}")
    figure = Figure((panel,), title=heading, subtitle=label if label and label != "forecast" else "", footnote=_notes(*footnote),
                    shade=shade)
    return figure.with_options(ylim=(0.0, 1.0)) if probability else figure


@maturity("beta")
@api("pymetrix:forecast_confidence_set")
def forecast_confidence_set(backtests: Mapping[str, Backtest] | Sequence[Backtest], variable: str, horizon: int = 1, loss: str = "squared",
                            tau: float = 0.5, a: float = 1.0, alpha: float = 0.1, draws: int = 1000, block: int | None = None,
                            seed: int = 0, outturn: Any = None) -> Table:
    """The model confidence set of several backtests' forecasts of ``variable`` at ``horizon``: each backtest's
    ``losses`` (``loss``, ``tau``, ``a`` as there) on the targets all of them forecast go to
    ``pymetrix.model_confidence_set`` (``alpha``, ``draws``, ``block`` and ``seed`` as there). Needs the arch package.

    The backtests must score each common target against the same outturn: backtests scored against different releases
    (one against the first release, another against the latest data) are refused, naming the first period that
    differs and both values, unless ``outturn`` (a dataset, a series by period, or a mapping of variable to series)
    gives the common outturn, on which every backtest's losses are recomputed (``Backtest.with_outturn``). The
    table's notes say which outturn the losses use and how many common targets they cover."""
    from .stats.evaluation import model_confidence_set

    members = _named(backtests)
    if len(members) < 2:
        raise SpecificationError("give at least two backtests to compare")
    scored = _with_common_outturn(members, outturn, variable, horizon)
    losses = {n: bt.losses(variable, horizon, loss, tau, a) for n, bt in scored.items()}
    table = model_confidence_set(losses, alpha=alpha, horizon=horizon, draws=draws, block=block, seed=seed)
    common = pd.concat([s.rename(n) for n, s in losses.items()], axis=1, join="inner").dropna().sort_index()
    if outturn is not None:
        convention = _outturn_text(outturn)
    else:
        recorded = {_outturn_convention(bt) for bt in scored.values()} - {None}
        convention = (next(iter(recorded)) + ", recorded by every backtest" if len(recorded) == 1 else
                      "each backtest's own outturns, which agree on every common target")
    span = f", {common.index[0]} to {common.index[-1]}" if len(common) else ""
    note = f"Outturn: {convention}. Losses on the {len(common)} targets all {len(scored)} backtests forecast at horizon {horizon}{span}."
    return replace(table, notes=(note, *table.notes))


# ---------------------------------------------------------------------------------------------
# forecast combination


_COMBINATIONS = ("equal", "inverse_mse", "regression")


def _origin_days(origins: pd.Series) -> pd.Series | None:
    """The origins as days when every one is an ISO date (a nowcast backtest's), else None (periods)."""
    text = origins.astype(str)
    if not text.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        return None
    return pd.to_datetime(text, format="%Y-%m-%d")


@maturity("beta")
@api("pymetrix:combine_forecasts")
def combine_forecasts(backtests: Mapping[str, Backtest] | Sequence[Backtest], method: str = "equal", min_history: int = 4,
                      label: str = "", outturn: Any = None, anchor: str | None = None, anchor_history: int = 8,
                      anchor_step: float = 0.1, guard_loss: float | None = None, guard_spread: float | None = None,
                      publication_lag: int = 1) -> Backtest:
    """Combine the forecasts of several backtests into one, and evaluate it as a backtest of its own.

    ``method``: ``"equal"`` (the simple average, hard to beat in practice), ``"inverse_mse"`` (weights in
    proportion to 1 / MSE: Bates and Granger without correlations) or ``"regression"`` (least squares weights
    that sum to one: Granger and Ramanathan; they can be negative). Weights are estimated in real time, for each
    variable and horizon: at each origin only from forecasts whose outcomes were known by then (targets up to the
    origin), and equal until ``min_history`` such forecasts exist (and more than the number of members, for
    regression weights). Forecasts are matched on origin, target, horizon and variable.

    **Nowcasts** (``NowcastBacktest.as_backtest()``: each origin a day, the horizon days from the target quarter's
    end): a target's outcome counts as known from the day after the end of the period ``publication_lag`` periods of
    the target after it (default 1: a quarter's outcome from the end of the next quarter, when a first estimate is
    out), so no nowcast is weighted with its own outcome or a later one. Rows are taken in the order of their days.
    ``publication_lag`` applies only to such dated origins; a backtest whose origins are periods knows the outcomes up
    to its origin.

    Where every member has a predictive standard deviation and no weight is negative, the combination's density is
    the linear pool of the members' normal densities (their weighted mixture), and it is scored. ``weights`` holds
    every weight used.

    The members must score each common target against the same outturn: members scored against different releases
    are refused, naming the first period that differs and both values, unless ``outturn`` (a dataset, a series by
    period, or a mapping of variable to series) gives the common outturn, on which every member is rescored
    (``Backtest.with_outturn``) before the weights are estimated; the combination's provenance records it.

    **Anchored combination** (``anchor``, the name of one member, typically a simple autoregression's backtest): the
    other members are combined by ``method``, and that combination c is then shrunk towards the anchor a,
    w a + (1 - w) c. The anchor weight w is chosen in real time, at each origin, from the grid 0, ``anchor_step``,
    ..., 1 as the one with the smallest mean squared error over the earlier combinations whose outcomes were known by
    then (each made with its own origin's weights); ties go to the smaller w, and w is 0 until ``anchor_history`` such
    outcomes exist. It guards a combination of flexible models against short, noisy samples by falling back on the
    benchmark when the benchmark has done as well (the AR-anchored ensemble of Abdel-Latif, Centorrino and Dovi's
    IMFNow, chosen there from pseudo-out-of-sample errors). ``weights`` then holds each member's overall weight (the
    anchor's w, the others' 1 - w times their weight in c) and the anchor weight in ``anchor weight``. With two
    members the combination c is the other member alone.

    **Guards** (off unless given; never applied to the anchor). ``guard_loss=k``: at each origin, a member whose mean
    squared error over the outcomes known by then is more than k times the median of the members' is left out of the
    combination (once ``min_history`` outcomes are known; never the member with the smallest error, so k is at least
    1). ``guard_spread=k``: at each forecast, a member more than k times the range of the outcomes known by then (once
    ``min_history``, and at least two, are known) from the median of the members' forecasts is left out; the range is
    a scale for growth rates and other stationary series, and grows with the sample for a trending level. Each guard acts only among three or more
    members and only when it would leave out fewer than half of them. The weights are estimated again among the
    members kept, and ``weights`` says in ``guarded`` which guard left a member out ("loss" or "spread"; "" kept). Both
    keep one wild model from dragging a combination of many (IMFNow's guards of its ensemble, k = 3 there)."""
    from functools import reduce

    from ._version import __version__
    from .metadata import Provenance
    from .stats.density import crps_mixture, log_score_mixture, pit_mixture

    if method not in _COMBINATIONS:
        raise SpecificationError(f"method must be one of {', '.join(_COMBINATIONS)}")
    members = _named(backtests)
    if len(members) < 2:
        raise SpecificationError("give at least two backtests to combine")
    members = _with_common_outturn(members, outturn)
    grid = _anchor_grid(anchor, members, anchor_history, anchor_step)
    _check_guard("guard_loss", guard_loss, 1.0)
    _check_guard("guard_spread", guard_spread, 0.0)
    if isinstance(publication_lag, (bool, np.bool_)) or not isinstance(publication_lag, (int, np.integer)) or publication_lag < 0:
        raise SpecificationError(f"publication_lag is a whole number of periods of the target, 0 or more; not {publication_lag!r}")
    guarding = guard_loss is not None or guard_spread is not None
    dated_origins = False
    keys = ["origin", "target", "horizon", "variable"]
    frames = []
    for i, bt in enumerate(members.values()):
        e = bt.errors
        f = e[keys + ["forecast", "actual"]].copy()
        f["sd"] = e["sd"] if "sd" in e.columns else np.nan
        frames.append(f.rename(columns={"forecast": f"f{i}", "actual": f"a{i}", "sd": f"s{i}"}))
    merged = reduce(lambda a, b: a.merge(b, on=keys, how="inner"), frames)
    if merged.empty:
        raise SpecificationError("the backtests have no forecasts in common (the same origins, targets, horizons and variables)")
    k, names = len(members), list(members)
    rows, weight_rows = [], []
    for (variable, horizon), g in merged.groupby(["variable", "horizon"], sort=False):
        made = _origin_days(g["origin"])
        if made is not None:  # nowcasts: the origin is a day and the horizon counts days, so known-by is by date
            dated_origins = True
            g = g.assign(_o=made).sort_values("_o", kind="stable")
            out_by = np.array([(pd.Period(t) + int(publication_lag)).end_time for t in g["target"]], dtype="datetime64[ns]")
            day = g["_o"].to_numpy("datetime64[ns]")
        else:
            g = g.assign(_o=[t - int(horizon) for t in g["target"]]).sort_values("_o")
        F = g[[f"f{i}" for i in range(k)]].to_numpy(float)
        S = g[[f"s{i}" for i in range(k)]].to_numpy(float)
        A = g["a0"].to_numpy(float)
        targets, origins = list(g["target"]), list(g["_o"])
        inner = [i for i in range(k) if names[i] != anchor]
        combined, anchor_used = np.full(len(g), np.nan), np.zeros(len(g), int)
        for r in range(len(g)):
            known = ((out_by < day[r]) if made is not None else np.array([t <= origins[r] for t in targets])) \
                & np.isfinite(A) & np.all(np.isfinite(F), axis=1)
            kept, why = _guarded(F[r, inner], F[known][:, inner], A[known], min_history, guard_loss, guard_spread)
            v, used = _combination_weights(method, F[known][:, inner][:, kept], A[known], min_history)
            w = np.zeros(k)
            w[np.array(inner)[kept]] = v
            guarded = dict(zip((names[i] for i in inner), why))
            if anchor is not None:
                combined[r] = float(F[r, np.array(inner)[kept]] @ v)
                a = names.index(anchor)
                past = known & np.isfinite(combined)  # every earlier row's combination is already made (rows run by origin)
                lam, anchor_used[r] = _anchor_weight(F[past, a], combined[past], A[past], grid, anchor_history)
                w = (1 - lam) * w
                w[a] = lam
            mean, actual = float(F[r] @ w), float(A[r])
            row = {"origin": str(g["origin"].iloc[r]), "target": targets[r], "horizon": int(horizon), "variable": variable,
                   "forecast": mean, "actual": actual, "error": actual - mean, "sd": np.nan, "density": "",
                   "log score": np.nan, "crps": np.nan, "pit": np.nan, **dict.fromkeys(_WEIGHTED_COLUMNS, np.nan)}
            if np.all(w >= 0) and np.all(np.isfinite(S[r])) and np.all(S[r] > 0):
                row["sd"] = float(np.sqrt(max(np.sum(w * (S[r] ** 2 + F[r] ** 2)) - mean**2, 0.0)))
                row["density"] = "pool"
                if np.isfinite(actual):
                    row.update({"log score": log_score_mixture(actual, w, F[r], S[r]), "crps": crps_mixture(actual, w, F[r], S[r]),
                                "pit": pit_mixture(actual, w, F[r], S[r]),
                                **{f"crps {x}": crps_mixture(actual, w, F[r], S[r], weight=x) for x in _WEIGHTS}})
            rows.append(row)
            weight_rows += [{"origin": row["origin"], "variable": variable, "horizon": int(horizon), "member": names[i],
                             "weight": float(w[i]), "history": used,
                             **({"anchor weight": float(w[names.index(anchor)]), "anchor history": int(anchor_used[r])}
                                if anchor is not None else {}),
                             **({"guarded": guarded.get(names[i], "")} if guarding else {})} for i in range(k)]
    errors = pd.DataFrame(rows)
    order = (pd.to_datetime(errors["origin"]) if dated_origins else [t - h for t, h in zip(errors["target"], errors["horizon"])])
    errors = errors.assign(_o=order).sort_values(["_o", "variable", "horizon"], kind="stable").drop(columns="_o").reset_index(drop=True)
    first = next(iter(members.values())).provenance
    left_out = _members_left_out(members)
    prov = Provenance(data_vintages=dict(getattr(first, "data_vintages", None) or {}),
                      spec={"what": "forecast combination", "members": names, "method": method, "min history": min_history,
                            **({"anchor": anchor, "anchor history": int(anchor_history), "anchor step": float(anchor_step)}
                               if anchor is not None else {}),
                            **({"guards": {"loss": guard_loss, "spread": guard_spread}} if guarding else {}),
                            **({"publication lag": int(publication_lag)} if dated_origins else {}),
                            "re-estimates": {"over": "origins", "note": f"{len(names)} backtests combined"},
                            **({"outturn": _outturn_text(outturn)} if outturn is not None else
                               {"outturn": c} if (c := _outturn_convention(next(iter(members.values())))) else {}),
                            **({"parameter uncertainty": left_out} if left_out else {})},
                      method={"type": "forecast combination", "weights": method, "estimated": "in real time, from the outcomes known at each origin",
                              **({"anchored on": anchor} if anchor is not None else {})},
                      sample=(str(errors["origin"].iloc[0]), str(errors["origin"].iloc[-1])), nobs=len(errors), dropped=0,
                      package_version=__version__, data_fingerprint=getattr(first, "data_fingerprint", None),
                      backend=_by_member(members, "backend"), options=_by_member(members, "options"),
                      warnings=tuple(f"{name}: {w}" for name, bt in members.items() for w in (getattr(bt.provenance, "warnings", ()) or ())),
                      messages=tuple(f"{name}: {m}" for name, bt in members.items() for m in (getattr(bt.provenance, "messages", ()) or ())),
                      vintage_request=getattr(first, "vintage_request", None))
    default = f"{method.replace('_', ' ')} combination" + (f" anchored on {anchor}" if anchor is not None else "")
    return Backtest(errors, label or default, prov, weights=pd.DataFrame(weight_rows))


def _members_left_out(members: Mapping[str, Backtest]) -> str | None:
    """What a combination's members say of the parameter uncertainty left out of their densities (a shrinkage fit's:
    ``provenance.spec["parameter uncertainty"]``), each note with the members it applies to: the pooled density
    leaves it out of those members' parts. None when no member says."""
    where: dict[str, list[str]] = {}
    for name, bt in members.items():
        spec = getattr(bt.provenance, "spec", None)
        note = spec.get("parameter uncertainty") if isinstance(spec, Mapping) else None
        if note:
            where.setdefault(str(note), []).append(str(name))
    return "; ".join(f"{note} (member{'s' if len(names) > 1 else ''} {', '.join(names)})"
                     for note, names in where.items()) or None


def _by_member(members: Mapping[str, Backtest], field: str) -> dict[str, Any] | None:
    """A combination's members' ``backend`` or ``options``, by member (None when no member says)."""
    found = {name: getattr(bt.provenance, field, None) for name, bt in members.items()}
    return {"by member": found} if any(found.values()) else None


def _check_guard(what: str, k: Any, least: float) -> None:
    if k is None:
        return
    ok = not isinstance(k, bool) and isinstance(k, (int, float, np.integer, np.floating)) and np.isfinite(float(k)) and float(k) > 0
    if not ok or float(k) < least:
        floor = " of at least 1 (the member with the smallest error is never left out)" if least >= 1 else ""
        raise SpecificationError(f"{what} must be a positive number{floor}, or None for no guard; not {k!r}")


def _guarded(now: np.ndarray, past: np.ndarray, actual: np.ndarray, min_history: int, loss: float | None,
             spread: float | None) -> tuple[np.ndarray, list[str]]:
    """Which members a combination keeps at one forecast (a boolean mask) and why each one left out was ("loss",
    "spread"; "" kept): from the members' forecasts now, their past forecasts and the past outcomes known. A guard
    acts only among three or more members still kept, and only when it leaves out fewer than half of them."""
    m = len(now)
    kept, why = np.ones(m, bool), [""] * m

    def drop(out: np.ndarray, reason: str) -> None:
        out = out & kept
        if int(kept.sum()) < 3 or 2 * int(out.sum()) >= int(kept.sum()):
            return
        for i in np.flatnonzero(out):
            kept[i], why[i] = False, reason

    if loss is not None and len(actual) >= max(int(min_history), 1):
        mse = np.mean((actual[:, None] - past) ** 2, axis=0)
        drop(mse > float(loss) * np.median(mse), "loss")
    if spread is not None and len(actual) >= max(int(min_history), 2):
        width = float(np.ptp(actual))
        if width > 0:
            drop(np.abs(now - np.median(now[kept])) > float(spread) * width, "spread")
    return kept, why


def _anchor_grid(anchor: str | None, members: Mapping[str, Backtest], history: int, step: float) -> np.ndarray:
    """The anchor weights tried (0, step, ..., 1), after checking the anchor's settings."""
    if anchor is None:
        return np.zeros(1)
    if anchor not in members:
        raise SpecificationError(f"the anchor must be one of the backtests combined ({', '.join(members)}); not {anchor!r}")
    if isinstance(history, bool) or int(history) != history or int(history) < 1:
        raise SpecificationError(f"anchor_history must be a whole number of at least 1; not {history!r}")
    step = float(step)
    n = round(1 / step) if 0 < step <= 1 else 0
    if n < 1 or abs(n * step - 1) > 1e-9:
        raise SpecificationError(f"anchor_step must divide 1 into equal steps (0.1, 0.05, 0.25, 1...); not {step!r}")
    return np.linspace(0.0, 1.0, n + 1)


def _anchor_weight(anchor: np.ndarray, combined: np.ndarray, actual: np.ndarray, grid: np.ndarray, history: int) -> tuple[float, int]:
    """The anchor weight on ``grid`` with the smallest mean squared error of w anchor + (1 - w) combined over past
    outcomes (the smaller w on ties, compared to a relative 1e-12), and how many outcomes it used; 0 with fewer than
    ``history``."""
    ok = np.isfinite(anchor) & np.isfinite(combined) & np.isfinite(actual)
    n = int(ok.sum())
    if n < int(history):
        return 0.0, n
    a, c, y = anchor[ok], combined[ok], actual[ok]
    mse = np.array([np.mean((y - (w * a + (1 - w) * c)) ** 2) for w in grid])
    best = mse.min()
    return float(grid[np.flatnonzero(mse <= best + 1e-12 * max(abs(best), 1.0))[0]]), n


def _combination_weights(method: str, F: np.ndarray, a: np.ndarray, min_history: int) -> tuple[np.ndarray, int]:
    """Combination weights from past forecasts F (n x k) and their outcomes a, and how many past forecasts they used."""
    n, k = F.shape
    equal = np.full(k, 1.0 / k)
    if method == "equal" or n < max(int(min_history), 1):
        return equal, n
    if method == "inverse_mse":
        mse = np.mean((a[:, None] - F) ** 2, axis=0)
        w = (mse == 0).astype(float) if np.any(mse == 0) else 1 / mse
        return w / w.sum(), n
    if n <= k:  # regression weights need more forecasts than members
        return equal, n
    # least squares with weights summing to one: the KKT system of min |a - F w|^2 subject to 1'w = 1
    kkt = np.block([[2 * F.T @ F, np.ones((k, 1))], [np.ones((1, k)), np.zeros((1, 1))]])
    rhs = np.concatenate([2 * F.T @ a, [1.0]])
    return np.linalg.lstsq(kkt, rhs, rcond=None)[0][:k], n


renamed_call("pymetrix:backtest.spa", 1, reps="draws")
