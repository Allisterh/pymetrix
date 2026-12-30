"""Views: what a result shows, as named tables and figures, independent of any user interface.

A view turns a result into an ordered list of ``(title, Table or Figure)`` sections: the tabs of its window
in the desktop app, the parts of its display in Jupyter, the blocks a report adds, and what
``pymetrix.testing.fingerprint`` compares. Register views for a new result type with ``register_view``;
plugins do so from a ``pymetrix.views`` entry point. Frontends only render sections; none defines its own.
"""

from __future__ import annotations

import re

from collections.abc import Mapping
from functools import singledispatch
from typing import Any

from ._api import api
from .errors import NotFoundError, SpecificationError
from .data import Dataset
from .estimation import Equation, FittedEquation
from .figures import Figure
from .models import Solution
from .output import Table
from .saved import SavedResult
from .stats import TestResult
from ._maturity import maturity
from ._positional import positional

__all__ = ["Section", "figure_of", "provenance_table", "register_view", "sections", "titles", "view", "view_sections"]

# Structured views: an object as named tables, for tabbed windows with copy and export.

Section = tuple[str, Any]  # (title, Table or Figure)


# public as pymetrix.extension.figure_views (supported: keep its parameters)
def _figure(make: Any) -> list[Section]:
    """A "Graph" tab, if the object can be drawn (and matplotlib is installed)."""
    import importlib.util

    if importlib.util.find_spec("matplotlib") is None:
        return []
    try:
        return [("Graph", make())]
    except (ValueError, KeyError, TypeError):
        return []


# public as pymetrix.extension.frame_table (supported: keep its parameters)
def _frame_table(frame: Any, title: str = "", notes: Any = ()) -> Table:
    import pandas as pd

    frame = frame.copy(deep=False)  # its own index, the values shared: from_frame copies them
    if isinstance(frame, pd.Series):
        frame = frame.to_frame()
    frame.index = [str(i) if not isinstance(i, tuple) else " ".join(map(str, i)) for i in frame.index]
    return Table.from_frame(frame, title=title, notes=notes)


def _pairs(mapping: Any, title: str) -> Table:
    rows = [[str(k), v if isinstance(v, (int, float)) else str(v)] for k, v in mapping.items()]
    return Table(["", "value"], rows, title=title)


def _statistics(obj: Any) -> Table:
    """A result's statistics, with a note on the definitions that are not the usual ones (estimation.criteria)."""
    from dataclasses import replace

    from .estimation.criteria import DEFINITIONS, definitions

    table = _pairs(obj.stats, "Statistics")
    used = definitions(obj)
    shown = {"aic.total", "bic.total", "hq.total"}
    totals = [k for k, v in used.items() if v in shown]  # name them: a VAR also shows per-observation criteria
    notes = [f"{', '.join(totals)}: totals, -2 log L + 2k (AIC), -2 log L + k ln n (BIC) and -2 log L + 2k ln ln n (HQ); "
             "EViews divides them by n."] if totals else []
    special = {k: v for k, v in used.items() if v not in shown and v in DEFINITIONS and v.split(".")[0] in ("aic", "bic", "hq", "fpe")}
    notes += [f"{k}: {DEFINITIONS[v].name}, {DEFINITIONS[v].formula}" + (f" ({DEFINITIONS[v].matches})" if DEFINITIONS[v].matches else "")
              for k, v in special.items()]
    return replace(table, notes=tuple(notes)) if notes else table


@singledispatch
def sections(obj: Any) -> list[Section]:
    """Named tables describing ``obj``; the first is the main view."""
    for attr in ("table", "summary"):
        value = getattr(obj, attr, None)
        value = value() if callable(value) else value
        if isinstance(value, Table):
            return [("Results", value)]
    return [("Value", Table(["value"], [[repr(obj)]]))]


@sections.register
def _(obj: Figure) -> list[Section]:
    return [("Figure", obj)]


@sections.register
def _(obj: Table) -> list[Section]:
    return [("Table", obj)]


@sections.register
def _(obj: TestResult) -> list[Section]:
    return [("Result", obj.to_table())]


@sections.register
def _(obj: SavedResult) -> list[Section]:
    rows = [["Result", obj.kind], ["Name", obj.name], ["Saved", obj.saved.replace("T", " ")], ["PyMetrix version", obj.package_version]]
    commit = _commit_text(getattr(obj, "build", None))
    rows += [["PyMetrix commit", commit]] if commit else []
    rows += [["File", obj.source]] if obj.source else []
    note = "A record of the result as it was saved: its views can be read and copied, but it cannot be estimated again."
    return [*obj.views, ("Saved", Table(["", "value"], rows, title="Saved result", notes=(note,)))]


@sections.register
def _(obj: Dataset) -> list[Section]:
    import pandas as pd

    rows = []
    for var in obj.variables.values():
        row = {k: v for k, v in var.to_dict().items() if k not in ("extra", "recipe")}
        if isinstance(row.get("vintage"), dict):  # in words, as a cell shows it and a saved result keeps it
            v = row["vintage"]
            row["vintage"] = ", ".join(f"{k} {v[k]}" for k in ("released", "revision") if v.get(k) is not None) or None
        row.update(_described(row))
        row.update({k: v for k, v in var.extra.items() if isinstance(v, (str, int, float)) and k not in row})  # e.g. X-13's model
        row["kept up to date"] = "yes" if var.recipe is not None else None
        if var.name in obj.frame.columns:
            values = obj.frame[var.name]
            valid = values.notna().to_numpy()
            row["observations"] = int(valid.sum())
            if valid.any():
                first, last = valid.argmax(), len(valid) - 1 - valid[::-1].argmax()
                row["first"], row["last"] = str(values.index[first]), str(values.index[last])
                row["gaps"] = int((~valid[first:last + 1]).sum())  # missing between the first and last observation
        rows.append(row)
    meta = pd.DataFrame(rows)
    meta = meta.set_index("name").dropna(axis=1, how="all")
    from ._lineage import intervals_text

    intervals = intervals_text(obj)  # a forecast's: "80% prediction intervals · shock uncertainty only", above table and graph
    status = dataset_status(obj) if intervals is None else f"{intervals} · {dataset_status(obj)}"
    plot = (lambda: obj.plot(layout="each")) if not _forecast(obj) else (lambda: obj.plot(subtitle=intervals) if intervals else obj.plot())
    about = dict(getattr(obj.meta, "extra", None) or {}) if _forecast(obj) else {}  # the point is the median; the bands approximate
    notes = [about[k] for k in ("point_note", "interval_note") if isinstance(about.get(k), str)]
    return [("Data", _frame_table(obj.in_sample(), status, notes)), *_figure(plot),
            ("Variables", _frame_table(meta, "Data dictionary: metadata, sample and gaps of each series"))]


def _described(row: dict[str, Any]) -> dict[str, Any]:
    """A series' coded description in words for the data dictionary: adjustment "nsa" -> "not seasonally adjusted"."""
    from .wording import choice_label

    return {k: choice_label("Variable", k, row[k]) or row[k] for k in ("adjustment", "prices") if row.get(k)}


def dataset_overview(data: Any, name: str = "") -> Table:
    """A dataset at a glance: name, dimensions, series and observations (original and derived), the active sample."""
    import pandas as pd

    frame = data.frame
    derived = [n for n in data.names if (v := data.variables.get(n)) is not None and (v.recipe is not None or v.derived_from)]
    original = [n for n in data.names if n not in derived]
    kept = [n for n in derived if data.variables[n].recipe is not None]

    def observations(names: list[str]) -> int:
        return int(frame[names].notna().to_numpy().sum()) if names else 0

    dims = []
    t = data.time_axis
    if t is not None:
        periods = pd.PeriodIndex(frame.index.get_level_values(t.name)).unique().sort_values()
        names = {"Q": "quarterly", "M": "monthly", "Y": "annual", "A": "annual", "W": "weekly", "D": "daily", "B": "business daily"}
        freq = names.get(periods.freqstr.split("-")[0].rstrip("ES"), periods.freqstr) if len(periods) else ""
        dims.append(f"{t.name}: {len(periods)} {freq} periods, {periods[0]} to {periods[-1]}" if len(periods) else f"{t.name}: none")
    for axis in data.entity_axes:
        dims.append(f"{axis.name}: {frame.index.get_level_values(axis.name).nunique()}")
    rows = [["name", name or "(unnamed)"],
            ["kind", data.kind.replace("_", " ")],
            ["dimensions", "; ".join(dims) or "rows only"],
            ["rows", f"{len(frame)}"],
            ["series", f"{len(data.names)} ({len(original)} original, {len(derived)} derived"
                       + (f", {len(kept)} kept up to date" if kept else "") + ")"],
            ["observations", f"{observations(data.names)} ({observations(original)} in original series, "
                             f"{observations(derived)} in derived)"],
            ["missing values", f"{int(frame.isna().to_numpy().sum()) if len(frame.columns) else 0}"]]
    if data.meta.sample is not None:
        rows.append(["active sample", f"{data.sample} ({data.sample.describe(data)})"])
    else:  # a time series' rows are its periods
        rows.append(["active sample", "all periods" if t is not None and not data.entity_axes else "all rows"])
    request = getattr(data.meta, "vintage", None)
    if isinstance(request, Mapping) and request.get("policy") in ("masked", "as_of"):  # cut to a day: the index still runs on
        rows.append(["data as of", _vintage_text(request)])
    title = data.meta.title or name
    kind = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", type(data).__name__).capitalize()  # a Solution's overview: "Solution g_solution"
    return Table(["value"], [[v] for _, v in rows], index=[k for k, _ in rows], title=f"{kind} {title}".strip(),
                 notes=[n for n in [data.meta.description] if n])


def dataset_status(data: Any) -> str:
    """One line about a dataset: series, frequency, sample, rows, series kept up to date, missing values."""
    import pandas as pd

    frame = data.frame
    parts = [f"{len(data.names)} series"]
    index = frame.index
    if isinstance(index, pd.PeriodIndex) and len(index):
        names = {"Q": "quarterly", "M": "monthly", "Y": "annual", "A": "annual", "W": "weekly", "D": "daily", "B": "business daily"}
        code = index.freqstr.split("-")[0].rstrip("ES")
        parts.append(names.get(code, index.freqstr))
        parts.append(f"{index[0]} to {index[-1]}")
    unit = "periods" if isinstance(index, pd.PeriodIndex) else "rows"  # a time series' rows are its periods
    parts.append(f"{len(frame)} {unit}")
    if getattr(data, "meta", None) is not None and data.meta.sample is not None:
        parts.append(f"sample {data.sample}: {int(data.sample_mask().sum())} {unit} shown")
    kept = sum(v.recipe is not None for v in data.variables.values())
    if kept:
        parts.append(f"{kept} kept up to date")
    sourced = sum(bool(v.source or v.external_ref) for v in data.variables.values())
    if sourced:
        parts.append(f"{sourced} with a source")
    missing = int(frame.isna().to_numpy().sum()) if len(frame.columns) else 0
    parts.append(f"{missing} missing values" if missing else "no missing values")
    return " · ".join(parts)


# an imported Dynare model's Commands view: as the import dialog says, the file's commands are read, not run
DYNARE_COMMANDS_TITLE = "Commands in the file: read, not run"
DYNARE_COMMANDS_NOTE = ("Imported from the .mod file. PyMetrix reads Dynare's commands (steady, stoch_simul...) without "
                        "running them: solve the model with Model → Rational expectations, or with its solve() in code.")
DYNARE_SCHEDULE_NOTE = ("Periods are numbered as in Dynare, from 1, the first simulated period. In code, scenario(start) gives "
                        "them as a Scenario that sets each shock's path, and perfect_foresight() runs the deterministic "
                        "simulation (perfect_foresight_setup and perfect_foresight_solver).")


def _forecast(obj: Dataset) -> bool:
    return "forecast" in obj.frame.columns or any(f"{c}_lower" in obj.frame.columns for c in obj.names)


@sections.register
def _(obj: Solution) -> list[Section]:
    solved = obj.solved()
    cols = list(obj.model.endogenous) if obj.model is not None else solved.names
    out: list[Section] = [("Solution", _frame_table(solved.frame[cols], repr(obj)))]
    method = getattr(getattr(obj, "provenance", None), "method", None)
    conditions = method.get("conditions") if isinstance(method, dict) else None
    if conditions:  # a scenario's holds: each target and period, the value achieved and the shock freed for it
        import pandas as pd

        out.append(("Conditions", _frame_table(pd.DataFrame(conditions).set_index(["target", "period"]), "Held paths",
                                               ["each held variable's target and the value achieved; with a shock freed "
                                                "for it, that shock's value in the period"])))
    sims = getattr(obj, "simulation", None)
    if sims is not None:  # a stochastic simulation: its fan and quantiles
        info = sims.info
        notes = [f"{info.get('draws')} draws, seed {info.get('seed')}; {info.get('failed', 0)} failed",
                 str(info.get("method", "")),
                 "standard deviations: " + ", ".join(f"{k} {v:.4g}" for k, v in dict(info.get("sd") or info.get("shock_sd") or {}).items())]
        if info.get("coefficients"):  # drawn with coefficients: whether they were, and any equation kept as estimated
            notes.append(f"Coefficients {info['coefficients']}.")
        out += [("Fan chart", figure) for _, figure in _figure(obj.fan)]
        out.append(("Quantiles", _frame_table(obj.quantiles((0.05, 0.25, 0.5, 0.75, 0.95)).frame, "Stochastic simulation: quantiles", notes)))
    convergence = getattr(obj, "convergence", None)  # a solution saved before it was recorded has none
    if convergence is not None and len(convergence):
        out.append(("Convergence", _frame_table(convergence, "Convergence by period",
                                                ["iterations; the largest absolute residual at the end and its equation; "
                                                 f"the status of each period (the solve's: {obj.status})"])))
    return [*out, *sections.dispatch(Dataset)(obj)]


@sections.register
def _(obj: FittedEquation) -> list[Section]:
    import pandas as pd

    out: list[Section] = [("Summary", obj.summary()), *_figure(obj.plot)]
    equation = _equation_table(obj)
    if equation is not None:
        out.append(("Equation", equation))
    p = obj.params
    coefs = pd.DataFrame({"coef": p.values, "std err": p.se}, index=list(p.names))
    out.append(("Coefficients", _frame_table(coefs, "Coefficients")))
    if p.cov is not None:
        out.append(("Covariance", _frame_table(pd.DataFrame(p.cov, index=list(p.names), columns=list(p.names)), "Coefficient covariance")))
    out.append(("Statistics", _statistics(obj)))
    if obj.extra.get("weak_iv_robust", None):  # one endogenous regressor: the Anderson-Rubin and conditional LR sets
        try:
            out.append(("Weak-IV robust", obj.weak_iv_robust().table()))
        except Exception as exc:  # noqa: BLE001 - a convenience: say why there is none
            out.append(("Weak-IV robust", Table(["note"], [[str(exc)]])))
    from .estimation.families import Gaussian

    if not isinstance(obj.equation.family, Gaussian) and not obj.equation.has_error_model:  # logit, counts, ordered, Tobit...
        try:
            out.append(("Marginal effects", obj.marginal_effects()))
        except Exception as exc:  # noqa: BLE001 - a convenience: say why there are none
            out.append(("Marginal effects", Table(["note"], [[str(exc)]])))
    if obj.resid is not None:
        cols = {"fitted": obj.fitted, "resid": obj.resid}
        cols.update({k: obj.extra[k] for k in ("std_resid", "volatility") if k in obj.extra})
        out.append(("Residuals", _frame_table(pd.DataFrame(cols), "Fitted values and residuals")))
        try:
            out.append(("Diagnostics", obj.diagnostics()))
        except Exception as exc:  # diagnostics are a convenience; some fits have none
            out.append(("Diagnostics", Table(["note"], [[str(exc)]])))
        out += [("Q-Q plot", figure) for _, figure in _figure(obj.qq_plot)]
        out += _correlograms(obj)
    if obj.provenance is not None:
        prov = obj.provenance
        out.append(("Provenance", provenance_table(prov)))
    return out


def _correlograms(obj: FittedEquation) -> list[Section]:
    """For a fit to a time series: the correlogram of its residuals (standardised after ARMA errors or GARCH), as a
    table and a chart, up to 20 lags (a quarter of the observations if fewer); with a variance model, of the squared
    residuals too."""
    import pandas as pd

    from .errors import SpecificationError

    if not isinstance(obj.resid.index, pd.PeriodIndex):
        return []
    lags = min(20, int(obj.resid.notna().sum()) // 4)
    if lags < 1:
        return []
    out: list[Section] = []
    for squared, name in ((False, "Correlogram"), (True, "Correlogram of squares")):
        if squared and obj.equation.variance is None:
            continue
        try:
            table = obj.correlogram(lags, squared=squared)
        except (SpecificationError, ValueError):
            continue
        from .stats.timeseries import correlogram_figure

        out.append((name, table))
        out += [(f"{name} graph", figure) for _, figure in _figure(lambda: correlogram_figure(table))]  # noqa: B023 (called in this iteration)
    return out


def _residual_correlogram(obj: Any) -> list[Section]:
    """A VAR's or VECM's residual correlogram (12 lags, fewer for short samples): the table, then the panels."""
    lags = min(12, len(obj.resid.frame) // 4)
    if lags < 1:
        return []
    rc = obj.residual_correlogram(lags)
    return [("Residual correlogram", rc.table()), *[("Residual correlogram graph", f) for _, f in _figure(rc.plot)]]


def _roots(obj: Any) -> list[Section]:
    """A VAR's or VECM's companion-matrix roots: the table (real and imaginary parts, modulus), then the unit-circle
    graph."""
    import pandas as pd

    z = obj.eigenvalues
    table = _frame_table(pd.DataFrame({"real": z.real, "imaginary": z.imag, "modulus": abs(z)}), "Companion-matrix roots")
    return [("Roots", table), *[("Roots graph", f) for _, f in _figure(obj.roots_plot)]]


def _equation_table(obj: Any) -> Table | None:
    """An equation in code, in algebraic notation and in LaTeX, and for a fit, with its estimates."""
    eq = obj.equation if isinstance(obj, FittedEquation) else obj
    if eq.fixed_effects or eq.categoricals:
        return None
    try:
        rows = [["code", eq.text], ["algebraic", eq.algebraic()]]
        if isinstance(obj, FittedEquation) and not eq.is_identity:
            rows.append(["estimated", obj.algebraic(estimates=True)])
        rows.append(["LaTeX", eq.algebraic("latex")])
    except Exception:  # an expression the notation cannot write is shown in code only
        return None
    return Table(["", "equation"], rows, title=eq.label if isinstance(eq, Equation) else "Equation")


@sections.register
def _(obj: Equation) -> list[Section]:
    equation = _equation_table(obj)
    return [("Equation", equation if equation is not None else Table(["equation"], [[obj.text]]))]


def provenance_table(prov: Any) -> Table:
    """Where a result came from, for any result with ``Provenance``."""
    backend = getattr(prov, "backend", None)
    dropped = getattr(prov, "dropped_rows", None)
    runs = getattr(prov, "rows", None)
    rows = {"sample": sample_text(prov) or None, "observations": prov.nobs, "dropped": prov.dropped,
            "dropped by reason": ", ".join(f"{k} {v}" for k, v in dropped["by_reason"].items()) if dropped else None,
            "confidential data": "yes: rows counted, not named" if getattr(prov, "confidential", False) is True else None,
            "gaps": f"{len(runs)} runs of periods: " + ", ".join(f"{a} to {b}" for a, b in runs[:6]) + (" ..." if len(runs) > 6 else "")
            if isinstance(runs, list) and len(runs) > 1 else None,
            "presample": ", ".join(getattr(prov, "presample", ()) or ()) or None,
            "weights": _weights_text(getattr(prov, "weights", None)), "method": prov.method,
            "backend": f"{backend['name']} {backend.get('version', '')} ({backend.get('wraps', '')})".strip() if backend else None,
            "backend options": dict((getattr(prov, "options", None) or {}).get("backend_options") or {}) or None,
            "data asked for": _vintage_text(getattr(prov, "vintage_request", None)),
            "data fingerprint": prov.data_fingerprint or None, "seed": prov.seed,
            "random generator": getattr(prov, "random_generator", None) if prov.seed is not None else None, "converged": prov.converged,
            "warnings": "; ".join(prov.warnings) or "none", "messages": "; ".join(getattr(prov, "messages", ()) or ()) or None,
            "package": prov.package_version, "commit": _commit_text(getattr(prov, "build", None)),
            "maturity": maturity_text(getattr(prov, "maturity", None)), "created": prov.created,
            **{f"vintage {k}": v for k, v in prov.data_vintages.items()}}
    forecast = _forecast_record(prov)
    if forecast is not None:  # the fit's sample, the forecast periods and the forecast's input data, each labelled
        sample = getattr(prov, "sample", None)
        periods = forecast.get("periods")
        given = forecast.get("data") if isinstance(forecast.get("data"), Mapping) else {}
        rows = {"fit sample": f"{sample[0]} to {sample[1]}" if sample else None, **{k: v for k, v in rows.items() if k != "sample"},
                "forecast by": forecast.get("by"), "forecast periods": f"{periods[0]} to {periods[1]}" if periods else None,
                "forecast data to": forecast.get("data_end"), "forecast data asked for": _vintage_text(given.get("vintage_request")),
                "forecast data fingerprint": given.get("fingerprint"),
                "forecast inputs": _span_inputs_text(forecast.get("inputs"))}
    from ._capture import NO_DATA

    if getattr(prov, "sample_source", "") == NO_DATA:  # made from given numbers or a model alone: what they were
        rows = {"made from": "no data: the inputs below" if prov.spec else "no data", **rows, "observations": None, "dropped": None,
                **{f"input {k}": v for k, v in (prov.spec.items() if isinstance(prov.spec, Mapping) else ())}}
    blank = [k for k, v in rows.items() if v is None or (isinstance(v, float) and v != v)]  # unknown: left out
    return _pairs({k: _readable(k, v) for k, v in rows.items() if k not in blank}, "Provenance")


def _span_inputs_text(inputs: Any) -> str | None:
    """The series a forecast read over its periods, in words ("cost 2026Q1 to 2026Q4 (fingerprint 1a2b...)"); None
    when not recorded or none."""
    if not isinstance(inputs, Mapping) or not inputs:
        return None
    parts = []
    for name, entry in inputs.items():
        entry = entry if isinstance(entry, Mapping) else {}
        periods = entry.get("periods")
        lag, lead = entry.get("lag") or 0, entry.get("lead") or 0
        read = f"{periods[0]} to {periods[1]}" if periods else "no values"
        history = entry.get("error_history_from")
        parts.append(f"{name} {read}{f', lag {lag}' if lag else ''}{f', lead {lead}' if lead else ''}"
                     f"{f', residual history from {history}' if history else ''} (fingerprint {entry.get('fingerprint')})")
    return "; ".join(parts)


def _weights_text(record: Any) -> str | None:
    """A weighted fit's weights in words ("w, relative inverse variance; total 528 over 160 rows"); None unweighted."""
    if not isinstance(record, Mapping) or not record.get("name"):
        return None
    from .estimation.fitted import WEIGHT_KINDS

    kind = record.get("kind")
    text = f"{record['name']}, {WEIGHT_KINDS.get(kind, kind)}"
    if record.get("total") is not None and record.get("rows") is not None:
        text += f"; total {record['total']:g} over {record['rows']} rows"
    return text


def maturity_text(record: Any) -> str | None:
    """The tier of the code that made a result, in words ("experimental (pymetrix.TVPVAR.fit)"); None when not
    recorded (Provenance.maturity)."""
    if not isinstance(record, Mapping) or not record.get("tier"):
        return None
    return f"{record['tier']} ({record['of']})" if record.get("of") else str(record["tier"])


def _commit_text(build: Any) -> str | None:
    """The pymetrix commit a result was made by, in words (None: not recorded)."""
    if not isinstance(build, Mapping):
        return None
    commit = build.get("commit")
    if not commit:
        return build.get("note") or None
    dirty = build.get("dirty")
    return f"{str(commit)[:12]}" + (", with uncommitted changes" if dirty else "" if dirty is False else ", changes not known")


def sample_text(prov: Any) -> str:
    """A result's sample in words, for its Provenance tab and a report's appendix: "2000Q3 to 2024Q4"; for a result
    made of re-estimates (backtests, combinations, rolling and recursive fits), what they ran over and the samples
    they were estimated on: "origins 2015Q1 to 2022Q4 (32 re-estimates), estimated on 2000Q3 to 2015Q1 at the first
    and 2000Q3 to 2022Q4 at the last"."""
    sample = getattr(prov, "sample", None)
    spec = prov.spec if isinstance(getattr(prov, "spec", None), Mapping) else {}
    record = spec.get("re-estimates")
    origins = spec.get("origins")
    if not isinstance(record, Mapping) and isinstance(origins, (list, tuple)) and origins:  # a backtest saved before
        record, sample = {"over": "origins", "count": len(origins)}, (origins[0], origins[-1])  # the record (its sample was wrong)
    span = f"{sample[0]} to {sample[1]}" if sample else ""
    forecast = _forecast_record(prov)
    if forecast is not None:  # a forecast (or a round made from one): the fit's sample, the periods and the data's cutoff
        return "; ".join(t for t in (f"estimated on {span}" if span else "", _forecast_text(forecast)) if t)
    if not isinstance(record, Mapping):
        return span
    text = f"{record.get('over', '')} {span}".strip()
    count, failed = record.get("count"), record.get("failed")
    if count is not None:
        text += f" ({count} re-estimate{'' if count == 1 else 's'}" + (f", {failed} failed" if failed else "") + ")"
    elif record.get("note"):
        text += f" ({record['note']})"
    first, last = record.get("first"), record.get("last")
    if first and last:
        text += f", estimated on {first[0]} to {first[1]}"
        if list(first) != list(last):
            text += f" at the first and {last[0]} to {last[1]} at the last"
    rule = spec.get("fit specification")
    if isinstance(rule, Mapping) and rule.get("where"):  # the row condition every refit kept (eligible == 1)
        text += f", rows where {rule['where']}"
    return text


def _forecast_record(prov: Any) -> Mapping[str, Any] | None:
    """A forecast's record (pymetrix._lineage): what forecast, which periods, and the input data's cutoff."""
    method = getattr(prov, "method", None)
    record = method.get("forecast") if isinstance(method, Mapping) else None
    return record if isinstance(record, Mapping) else None


def _forecast_text(record: Mapping[str, Any]) -> str:
    periods = record.get("periods")
    text = f"forecast {periods[0]} to {periods[1]}" if periods else "forecast"
    return text + (f" from data to {record['data_end']}" if record.get("data_end") else "")


def _vintage_text(request: Any) -> str | None:
    """The vintage request in words: "latest, retrieved 2026-10-24T09:12", "as of 2020-01-30", "file data.csv"."""
    if not request:
        return None
    policy = request.get("policy", "unknown")
    if policy == "latest":
        return f"latest release, retrieved {request.get('retrieved', '?')}"
    if policy == "as_of":
        from pathlib import Path

        of = f" from {Path(str(request['file'])).name}" if request.get("file") else ""
        return f"as published on {request.get('date', '?')} (historical vintage{of})"
    if policy == "masked":  # as_of: the data cut to a day by masking what was released later
        from .nowcast import cutoff_text

        base = _vintage_text(request.get("from"))
        return (cutoff_text(request) or "") + (f"; from {base}" if base else "")
    if policy == "file":
        return f"file {request.get('source', '')}" + (f", modified {request['modified']}" if request.get("modified") else "")
    if policy == "example":
        dates = request.get("dates") or {}
        when = "; ".join(f"{_date_label(k)} {v}" for k, v in dates.items())
        return f"example data {request.get('name', '')} (pymetrix {request.get('package_version', '')})" + (f": {when}" if when else "")
    if policy == "combined":  # series added from other data: each source
        return "; and ".join(filter(None, (_vintage_text(part) for part in request.get("parts", ()))))
    return {"user": "data given in code (pandas)", "direct": "arrays passed directly to the call (pymetrix.ols)",
            "unknown": "not recorded"}.get(policy, policy)


def _date_label(key: str) -> str:
    """A snapshot's date key in words: "retrieved", "bop_updated" -> "BOP updated", "weo_released" -> "WEO released"."""
    first, _, rest = key.partition("_")
    return " ".join(filter(None, (first.upper() if rest and len(first) <= 4 else first, rest.replace("_", " "))))


def _readable(key: str, value: Any) -> Any:
    """A provenance value as read: 2000Q2 to 2024Q4, "OLS; cov: classic", a time to the minute."""
    from datetime import datetime

    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d %H:%M")
    if isinstance(value, bool):
        return "yes" if value else "no"
    if key == "sample" and isinstance(value, (tuple, list)) and len(value) == 2:
        return f"{value[0]} to {value[1]}"
    if isinstance(value, dict):
        parts = []
        for k, v in value.items():
            if v is None or v == "" or v == [] or v == {}:
                continue
            if isinstance(v, (list, tuple)) and v and isinstance(v[0], dict):
                v = f"{len(v)} (see Fields)"  # e.g. the starts of an estimation: one line each would swamp the table
            elif isinstance(v, dict):
                v = f"{len(v)} entries (see Fields)"
            elif isinstance(v, (list, tuple)):
                v = ", ".join(str(x) for x in v)
            parts.append(str(v) if k == "type" else f"{str(k).replace('_', ' ')}: {v}")
        return "; ".join(parts)
    if isinstance(value, (tuple, list)):
        return ", ".join(str(x) for x in value)
    return value


def _bootstrap_view(obj: Any) -> list[Section]:
    """The "Bootstrap" tab of a result whose bands came from pymetrix.bootstrap: the procedure, draws and failures."""
    report = getattr(obj, "bootstrap", None)
    return [("Bootstrap", report.table())] if report is not None and hasattr(report, "table") else []


# public as pymetrix.extension.provenance_view (provisional: may change in a minor version)
def _provenance(obj: Any) -> list[Section]:
    """A result's Provenance view (how it was made), or none when it records none."""
    prov = getattr(obj, "provenance", None)
    return [("Provenance", provenance_table(prov))] if prov is not None else []


def _describe(value: Any) -> tuple[str, str]:
    """(size, value) for the Fields table: a short value for scalars, a shape for arrays, tables and data."""
    import numpy as np
    import pandas as pd

    if value is None or isinstance(value, (bool, int, float, str, np.number)):
        text = repr(value) if not isinstance(value, float) else f"{value:.6g}"
        return "", text if len(text) <= 60 else text[:57] + "..."
    if isinstance(value, (pd.DataFrame, np.ndarray)):
        return " × ".join(map(str, value.shape)), ""
    if isinstance(value, pd.Series):
        return f"{len(value)}", ""
    if isinstance(value, pd.Index):  # an index's .names are its level names (often None): show its span instead
        return f"{len(value)}", f"{value[0]} to {value[-1]}" if len(value) else ""
    if isinstance(getattr(value, "frame", None), pd.DataFrame) and hasattr(value, "names"):  # a Dataset (not Paths.frame())
        return f"{len(value.frame)} × {len(value.names)}", ", ".join(list(value.names)[:6]) + (", ..." if len(value.names) > 6 else "")
    if hasattr(value, "names") and hasattr(value, "values") and not callable(value.values):  # a PointEstimate
        return f"{len(value.names)}", ", ".join(list(value.names)[:6]) + (", ..." if len(value.names) > 6 else "")
    if isinstance(value, dict) or hasattr(value, "keys") and callable(value.keys):
        keys = list(value.keys())
        return f"{len(keys)}", ", ".join(map(str, keys[:6])) + (", ..." if len(keys) > 6 else "")
    if isinstance(value, (list, tuple)):
        return f"{len(value)}", ", ".join(map(str, value[:6])) + (", ..." if len(value) > 6 else "")
    return "", ""


def fields(obj: Any, name: str = "result", code: str = "") -> Table:
    """The named fields of a result, with the Python that reaches each one: everything shown in its views comes from
    these. ``code`` (the command that made it) is added as a note."""
    import dataclasses

    names: list[str] = []
    if dataclasses.is_dataclass(obj):
        names += [f.name for f in dataclasses.fields(obj) if not f.name.startswith("_")]
    else:
        names += [k for k in getattr(obj, "__dict__", {}) if not k.startswith("_")]
    for klass in type(obj).__mro__:
        names += [k for k, v in vars(klass).items() if isinstance(v, property) and not k.startswith("_") and k not in names]
    rows, index = [], []
    for field in names:
        try:
            value = getattr(obj, field)
        except Exception as exc:  # a property that cannot be computed for this result
            rows.append(["", "", f"not available: {exc}"])
            index.append(f"{name}.{field}")
            continue
        if callable(value) and not hasattr(value, "frame") or type(value).__name__.startswith("_"):
            continue  # methods, and internal working objects
        rows.append([type(value).__name__, *_describe(value)])
        index.append(f"{name}.{field}")
        if isinstance(value, dict) and 0 < len(value) <= 40 and all(isinstance(k, str) for k in value):
            for key, item in value.items():  # e.g. fit.stats["aic"]: the Python for each entry
                if not callable(item):
                    rows.append([type(item).__name__, *_describe(item)])
                    index.append(f"{name}.{field}[{key!r}]".replace("'", '"'))
        if field == "provenance" and dataclasses.is_dataclass(value):
            for sub in dataclasses.fields(value):
                rows.append([type(getattr(value, sub.name)).__name__, *_describe(getattr(value, sub.name))])
                index.append(f"{name}.provenance.{sub.name}")
    notes = [f"Made by: {code}"] if code else []
    return Table(["type", "size", "value"], rows, index=index, index_name="Python", title=f"Fields of {name}", notes=notes)


def titles(obj: Any) -> list[str]:
    """The names of an object's views (its window's tabs): ``["Summary", "Graph", "Coefficients", ...]``."""
    return [t for t, _ in view_sections(obj)]


def default_parts(obj: Any, parts: list[Section] | None = None) -> list[Section]:
    """The views a report adds for ``obj`` when none are chosen (``Report.add`` without ``sections``, a result added
    to the report outline): its summary and its graph (a result whose first view is its graph adds no other). A
    forecast round adds its paths and graph with its judgement and conditions, when it has them, so the reasons for
    an adjustment travel with the numbers they changed."""
    from .figures import Figure
    from .forecasting import ForecastRound

    parts = view_sections(obj) if parts is None else parts
    if isinstance(obj, ForecastRound):
        return [p for p in parts if p[0] in ("Paths", "Graph", "Intervals", "Judgement", "Conditions")]
    if not parts:
        return []
    return parts[:1] + ([] if isinstance(parts[0][1], Figure) else [p for p in parts[1:] if isinstance(p[1], Figure)][:1])


def report_defaults(obj: Any) -> list[str]:
    """The names of the views a report adds for ``obj`` when none are chosen (``default_parts``): ``["Summary",
    "Graph"]`` for most results; ``["Paths", "Graph", "Judgement"]`` for a forecast round with judgement."""
    return [t for t, _ in default_parts(obj)]


def view(obj: Any, title: str) -> Any:
    """One of an object's views by name: a ``Table`` or ``Figure``."""
    sections = dict(view_sections(obj))
    if title not in sections:
        raise NotFoundError(f"no view {title!r}; views: {list(sections)}")
    return sections[title]


def summary_text(obj: Any) -> str:
    """A result as plain text: its summary() as printed, or else its first table view."""
    from .output import Table

    summary = getattr(obj, "summary", None)
    if callable(summary):
        try:
            return str(summary())
        except TypeError:  # a summary that needs arguments
            pass
    first = next((v for _, v in view_sections(obj) if isinstance(v, Table)), None)
    return str(first) if first is not None else repr(obj)


# public as pymetrix.extension.views_frame (supported: keep its parameters)
def _views_to_frame(self: Any, view: str | None = None) -> Any:
    """One of the object's views as a DataFrame: the first table by default, or a view by name (the tabs of its
    window; case does not matter). ``views.titles(obj)`` lists them."""
    from .output import Table

    parts = view_sections(self)
    tables = [(t, v) for t, v in parts if isinstance(v, Table)]
    if view is None:
        if not tables:
            raise NotFoundError(f"{type(self).__name__} has no table views; views: {[t for t, _ in parts]}")
        return tables[0][1].to_frame()
    titles = {t.lower(): t for t, _ in parts}
    found = dict(parts).get(titles.get(view.lower(), view))
    if found is None:
        raise NotFoundError(f"no view {view!r}; views: {[t for t, _ in parts]}")
    if not isinstance(found, Table):
        raise NotFoundError(f"{view!r} is a figure: use .plot(), or a table view: {[t for t, _ in tables]}")
    return found.to_frame()


def _views_html(self: Any) -> str:
    """In a notebook: the object's first table view (its window's first table tab)."""
    from .output import Table

    first = next((v for _, v in view_sections(self) if isinstance(v, Table)), None)
    return first._repr_html_() if first is not None else f"<pre>{repr(self)}</pre>"


def _dataset_html(self: Any) -> str:
    """In a notebook: a dataset's one-line description, then its data (pandas' own display, rows elided)."""
    import html

    return f"<p><b>{html.escape(dataset_status(self))}</b></p>" + self.frame._repr_html_()


def attach_view_methods(cls: type) -> None:
    """Give a pymetrix type with views ``to_frame(view)`` and a notebook display, unless it has its own. Every
    result then reaches any of its views from Python as the app shows them (``fit.to_frame("Statistics")``)."""
    if not cls.__module__.startswith("pymetrix") or cls is object or cls.__name__ in ("Figure", "Table"):
        return  # a figure's numbers are .data(); a table is its own view
    dataset = any(b.__name__ == "Dataset" for b in cls.__mro__)
    if not hasattr(cls, "to_frame"):
        cls.to_frame = _views_to_frame
    if not hasattr(cls, "_repr_html_"):
        cls._repr_html_ = _dataset_html if dataset else _views_html


def _attach_all() -> None:
    from .results import attach_verbs

    for cls in list(sections.registry):
        attach_view_methods(cls)
    attach_verbs(list(sections.registry))  # the generic verbs and tidy tables on every estimate (pymetrix.results)


def register_view(cls: type, fn: Any = None, *, plugin: Any = None) -> Any:
    """Register ``fn(obj) -> [(title, Table), ...]``: the tabs of an object window for result type ``cls``.

    Usable as a decorator: ``@register_view(MyResult)``. Plugins with new result
    types call this from a function named by a ``pymetrix.views`` entry point.
    """
    from .plugins import register

    if fn is None:
        return lambda f: register_view(cls, f, plugin=plugin)
    sections.register(cls)(fn)
    attach_view_methods(cls)  # a plugin's result type reaches its views from Python too
    from .results import attach_verbs

    attach_verbs([cls])
    register("views", cls, label=cls.__name__, plugin=plugin)
    return fn


@maturity("beta")
@positional(2)
@api("pymetrix:figure_of")
def figure_of(obj: Any, tab: str = "Graph") -> Any:
    """The figure on a result's ``tab`` (its Graph tab by default), to change with ``with_options``, e.g.
    ``figure_of(fit).with_options(title="Consumption", shade="2008Q3:2009Q2")``. A figure is returned as it is."""
    from .errors import NotFoundError
    from .figures import Figure

    if isinstance(obj, Figure):
        from dataclasses import replace

        return replace(obj)  # a copy, not the named figure itself, so figure_of(chart).line(...) records as one step
    found = [(t, v) for t, v in view_sections(obj) if isinstance(v, Figure)]
    for title, value in found:
        if title.lower() == tab.lower():
            return value
    raise NotFoundError(f"no figure on a tab {tab!r}; " + (f"the figures are on {', '.join(t for t, _ in found)}" if found else "this result has no figures"))


def reportable(obj: Any) -> bool:
    """Whether ``obj`` has views of its own (a result, a table, a figure, a dataset), not just its repr."""
    from .plugins import load

    load("views")
    return sections.dispatch(type(obj)) is not sections.dispatch(object) or any(
        isinstance(getattr(obj, a, None), Table) or callable(getattr(obj, a, None)) for a in ("table", "summary"))


def view_sections(obj: Any) -> list[Section]:
    """``sections`` after loading plugins' views."""
    from .plugins import load

    load("views")
    out = []
    for title, value in sections(obj):  # every section a Table or a Figure, whatever a view (or a plugin's) returns
        if type(value).__name__ in ("DataFrame", "Series"):
            value = _frame_table(value, title)
        out.append((title, value))
    return _with_result_cautions(obj, out)


def _with_result_cautions(obj: Any, parts: list[Section]) -> list[Section]:
    """An optimiser that did not converge, weak instruments, or a forecast made from other data than its model's
    (``metadata.result_cautions``), said in the notes of the result's first table (its summary, in its window and in
    reports), whichever estimator made it."""
    from dataclasses import replace

    from .metadata import DATA_CAUTION, NOT_CONVERGED, result_cautions

    said = [c for c in result_cautions(obj) if c == NOT_CONVERGED or c.startswith(("Weak instruments: ", DATA_CAUTION))]
    if not said:
        return parts
    for i, (title, value) in enumerate(parts):
        if isinstance(value, Table):
            notes = tuple(value.notes or ())
            missing = tuple(c for c in said if c not in notes)
            if missing:
                parts[i] = (title, replace(value, notes=(*missing, *notes)))
            break
    return parts


def _matrix_sections(obj: Any) -> list[Section]:
    """NumPy arrays and pandas objects made in code, as tables (with their shape)."""
    import numpy as np
    import pandas as pd

    if isinstance(obj, pd.Series):
        return [("Values", _frame_table(obj.to_frame(obj.name or "value"), f"Series: {len(obj)} values"))]
    if isinstance(obj, pd.DataFrame):
        return [("Values", _frame_table(obj, f"Table: {obj.shape[0]} × {obj.shape[1]}"))]
    arr = np.asarray(obj)
    if arr.ndim == 0:
        return [("Value", Table(["value"], [[arr.item()]]))]
    if arr.ndim == 1:
        return [("Values", Table(["", "value"], [[i, v] for i, v in enumerate(arr.tolist())], title=f"Vector: {arr.shape[0]}"))]
    if arr.ndim == 2:
        frame = pd.DataFrame(arr)
        return [("Values", _frame_table(frame, f"Matrix: {arr.shape[0]} × {arr.shape[1]}"))]
    return [("Value", Table(["value"], [[repr(arr)]], title=f"Array: {' × '.join(map(str, arr.shape))}"))]


def _register_late() -> None:
    """Sections for result types defined outside the core imports above."""
    import numpy as np
    import pandas as pd

    from .estimation import RollingFit
    from .var import FEVD, IRF, FittedVAR
    from .selection import Results, Selection

    for cls in (np.ndarray, pd.Series, pd.DataFrame):
        sections.register(cls)(_matrix_sections)
    from .statespace import FittedStateSpace
    from .projections import FittedLocalProjection

    from .quantile_risk import AtRisk

    @register_view(AtRisk)
    def _(obj: AtRisk) -> list[Section]:
        side = {"lower": "Lower tail", "upper": "Upper tail", "both": "Both tails"}[obj.tail]
        if obj.entities:  # a panel: the common coefficients, the effects, and each measure across entities
            word = "upper" if obj.tail == "upper" else "lower"
            out = [("Summary", obj.summary()), *_figure(obj.plot),
                   *[(f"At risk by entity, h={h}", _frame_table(obj.by_entity(h), f"Each entity's {word} at-risk quantile (5%), {h} periods ahead"))
                     for h in obj.horizons],
                   *[(f"Median by entity, h={h}", _frame_table(obj.by_entity(h, "median"), f"Each entity's predicted median, {h} periods ahead"))
                     for h in obj.horizons],
                   *[(f"Fixed effects, h={h}", _frame_table(obj.fixed_effects(h), f"Each entity's intercept by quantile, {h} periods ahead"))
                     for h in obj.horizons]]
            if obj.design is not None:  # the first entity's (contributions(h, entity=...) for another)
                first = obj.entities[0]
                for h in obj.horizons:
                    out += [(f"Contributions graph, h={h}", fig) for _, fig in _figure(lambda h=h: obj.plot_contributions(h, entity=first))]
                    out.append((f"Contributions, h={h}", _frame_table(obj.contributions(h, entity=first),
                                                                     f"What makes up {first}'s predicted tail quantile, {h} periods ahead")))
            if obj.bootstrap is not None:
                out.append(("Bootstrap", _frame_table(obj.coefficient_bands().reset_index(), "Coefficients and effects with bootstrap bands")))
            return [*out, *_provenance(obj)]
        out = [("Summary", obj.summary()), *_figure(obj.plot),
               *[(f"At risk, h={h}", _frame_table(obj.at_risk(h), f"{side}: at-risk quantile (5%) and the mean beyond it, {h} periods ahead"))
                 for h in obj.horizons],
               *[(f"Risk, h={h}", _frame_table(obj.risk(h), f"Both tails and relative entropy, {h} periods ahead")) for h in obj.horizons],
               *[(f"Quantiles, h={h}", _frame_table(obj.quantiles(h), f"Predicted quantiles, {h} periods ahead")) for h in obj.horizons],
               *[(f"Moments, h={h}", _frame_table(obj.moments(h), f"Mean, standard deviation, skewness and kurtosis, {h} periods ahead"))
                 for h in obj.horizons]]
        if len(obj.horizons) > 1:
            out.append(("Term structure", _frame_table(obj.term_structure(), "The tail's at-risk quantile (5%) by horizon")))
        out += [(f"Fit, h={h}", _frame_table(obj.knot_gap(h), f"How far the fitted distribution misses the matched quantiles, {h} periods ahead"))
                for h in obj.horizons]
        if obj.design is not None:
            q = obj.levels[-1] if obj.tail == "upper" else obj.levels[0]
            for h in obj.horizons:
                out += [(f"Contributions graph, h={h}", fig) for _, fig in _figure(lambda h=h: obj.plot_contributions(h))]
                out.append((f"Contributions, h={h}", _frame_table(obj.contributions(h), f"What makes up the predicted {q:g} quantile, "
                                                                 f"{h} periods ahead: each regressor's coefficient times its value")))
        if obj.bootstrap is not None:
            out.append(("Bootstrap", _frame_table(obj.coefficient_bands().reset_index(), "Coefficients with bootstrap bands")))
        return [*out, *_provenance(obj)]

    from .risk_scenarios import ScenarioDensity

    @register_view(ScenarioDensity)
    def _(obj: ScenarioDensity) -> list[Section]:
        out = [("Summary", obj.summary()), *[(f"Density, h={h}", fig) for h in obj.horizons for _, fig in _figure(lambda h=h: obj.plot(h))],
               ("Risk", _frame_table(obj.risk(), "The scenario's measures by horizon")),
               ("Less the baseline", _frame_table(obj.change(), "Each measure in the scenario less the baseline's")),
               ("Baseline", _frame_table(obj.baseline_risk(), "The baseline: the conditions as they are")),
               ("Quantiles", _frame_table(obj.quantiles, "The quantile regressions' predictions at the scenario's conditions")),
               ("Conditions", _frame_table(obj.conditions, "The conditions the scenario sets, by horizon"))]
        return [*out, *_provenance(obj)]

    from .fci import Partitions

    @register_view(Partitions)
    def _(obj: Partitions) -> list[Section]:
        if obj.method == "lda":
            fit: list[Section] = [("Separation", _frame_table(obj.explained, "The share of each index's variance between low-growth periods and the rest")),
                                  ("Classes", _frame_table(obj.classes, "Each group's threshold for low growth, and the periods in each class"))]
        else:
            fit = [("Variance explained", _frame_table(obj.explained, "The share of each group's variance its index explains"))]
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Indices", _frame_table(obj.indices, "Each group's index, period by period")),
                ("Loadings", _frame_table(obj.loadings, "Each series' weight in its group's index")), *fit,
                ("Observed", _frame_table(obj.observed, "The series observed behind each period's index (the rest filled by EM)")),
                *_provenance(obj)]

    from .smooth_lp import FittedSmoothLocalProjection

    @register_view(FittedSmoothLocalProjection)
    def _(obj: FittedSmoothLocalProjection) -> list[Section]:
        out = [("Responses", obj.summary()), *_figure(obj.plot)]
        if obj.cv is not None:
            out.append(("Cross-validation", _frame_table(obj.cv, "Cross-validation error by penalty")))
        return [*out, *_provenance(obj)]

    from .bootstrap import CoefficientBootstrap

    @register_view(CoefficientBootstrap)
    def _(obj: CoefficientBootstrap) -> list[Section]:
        return [("Bootstrap intervals", obj.table()), *_bootstrap_view(obj), *_provenance(obj)]

    @register_view(FittedLocalProjection)
    def _(obj: FittedLocalProjection) -> list[Section]:
        robust = [("Weak-IV robust", obj.weak_iv_robust())] if obj.spec.instruments else []  # LP-IV: Anderson-Rubin by horizon
        return [("Responses", obj.table()), *_figure(obj.plot), ("Regressions", obj.fits.coefficients()), ("Statistics", obj.fits.stats()),
                *robust, *_bootstrap_view(obj)]

    @register_view(FittedStateSpace)
    def _(obj: FittedStateSpace) -> list[Section]:
        states = list(obj.model.states)
        smoothed = obj.smoothed.frame[[c for s in states for c in (s, f"{s}_se")]]
        filtered = obj.filtered.frame[[c for s in states for c in (s, f"{s}_se")]]
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Smoothed states", _frame_table(smoothed, "Smoothed (two-sided) states and standard errors")),
                ("Filtered states", _frame_table(filtered, "Filtered (real-time) states and standard errors")),
                ("Innovations", _frame_table(obj.innovations(), "Standardised one-step-ahead prediction errors")),
                ("Responses", _frame_table(obj.irf(20), "Responses to one-standard-deviation shocks"))]
    from .systems import FittedSystem

    from .forecasting import Backtest, ForecastRound
    from .disaggregation import FittedDisaggregation
    from .estimation.quantile import QuantileProcess
    from .midas import FittedMIDAS
    from .ardl import FittedARDL
    from .markov import FittedMarkovSwitching

    @register_view(FittedMarkovSwitching)
    def _(obj: FittedMarkovSwitching) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot),
                ("Transition probabilities", _frame_table(obj.transition, "Transition probabilities (from row to column)")),
                ("Expected durations", _frame_table(obj.durations, "Expected duration of each regime (periods)")),
                ("Regime probabilities", _frame_table(obj.probabilities(), "Smoothed regime probabilities")), *_provenance(obj)]

    @register_view(FittedARDL)
    def _(obj: FittedARDL) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Long run", obj.long_run()), ("Bounds test", obj.bounds_test().to_table()),
                ("Error correction", obj.ecm()), *_provenance(obj)]

    @register_view(FittedMIDAS)
    def _(obj: FittedMIDAS) -> list[Section]:
        weights = pd.DataFrame(obj.weights)
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Weights", _frame_table(weights, "Lag weights")), *_provenance(obj)]

    @register_view(QuantileProcess)
    def _(obj: QuantileProcess) -> list[Section]:
        return [("Coefficients", obj.table()), *_figure(obj.plot), *_provenance(obj)]

    @register_view(FittedDisaggregation)
    def _(obj: FittedDisaggregation) -> list[Section]:
        frame = obj.series.to_frame()
        if obj.info.get("preliminary") is not None:  # fits from before December 2026 have the series only
            frame = frame.assign(preliminary=obj.preliminary, adjustment=obj.adjustment, status=obj.status)
            parts = [("Diagnostics", obj.diagnostics()), ("Contributions", _frame_table(obj.contributions(), "The series in parts that add up to it"))]
            if not obj.spec.method.startswith("denton") and (obj.spec.method != "cholette-dagum" or "indicator" in obj.info):
                bands, caption = None, ""
                for parameters, caption in ((True, "the coefficients' error included (rho taken as known)"),
                                            (False, "the coefficients taken as known, as a penalised fit's are")):
                    try:
                        bands = obj.intervals(0.9, parameters=parameters)
                        break
                    except Exception:  # noqa: BLE001 - a fit whose covariance cannot be formed shows no intervals
                        bands = None
                if bands is not None:
                    parts.append(("Intervals", _frame_table(bands, f"90% intervals, {caption}")))
        else:
            parts = []
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Series", _frame_table(frame, f"{obj.series.name}, disaggregated")),
                *parts, *_provenance(obj)]

    from .paths import Paths

    @register_view(Paths)
    def _(obj: Paths) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Mean", _frame_table(obj.mean(), "The draws' mean")),
                ("Draws", obj.draws_table()), *_provenance(obj)]

    from .path_aggregation import PathAggregation

    @register_view(PathAggregation)
    def _(obj: PathAggregation) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot),
                ("Coverage", _frame_table(obj.coverage.set_index(["series", "period"]), "Periods behind each value")),
                ("Mean", _frame_table(obj.mean(), "The aggregated draws' mean")), ("Draws", obj.paths.draws_table()),
                *_provenance(obj)]

    from .reconciliation import Reconciliation

    @register_view(Reconciliation)
    def _(obj: Reconciliation) -> list[Section]:
        bounds = []
        if getattr(obj, "lower", None) is not None and not obj.binding().empty:
            bounds = [("Bounds", _frame_table(obj.binding(), "Values held at a bound, with the bound's multiplier"))]
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Series", _frame_table(obj.frame, "Reconciled components and the total")),
                ("Adjustments", _frame_table(obj.adjustments, "Reconciled minus preliminary")), *bounds, *_provenance(obj)]

    from .disaggregation_joint import FittedJointDisaggregation

    @register_view(FittedJointDisaggregation)
    def _(obj: FittedJointDisaggregation) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Series", _frame_table(obj.series, "The components, disaggregated jointly")),
                ("Diagnostics", obj.diagnostics()), ("Sigma", _frame_table(obj.correlation(), "The residuals' correlations")),
                *_provenance(obj)]

    @register_view(ForecastRound)
    def _(obj: ForecastRound) -> list[Section]:
        out: list[Section] = [("Paths", obj.table()), *_figure(obj.plot)]
        if obj.intervals_table().rows:  # the forecast's own bands (a simulated, Bayesian or bounded forecast's)
            out.append(("Intervals", obj.intervals_table()))
        if obj.adjustments:
            out.append(("Judgement", obj.judgement()))
        if obj.conditions:
            out.append(("Conditions", obj.conditions_table()))
        return [*out, *_provenance(obj)]

    from .fan_charts import FanChart

    @register_view(FanChart)
    def _(obj: FanChart) -> list[Section]:
        out: list[Section] = [("Summary", obj.summary()), *_figure(obj.plot), ("Quantiles", obj.quantile_table())]
        if obj.thresholds:
            out.append(("Probabilities", obj.probability_table()))
        return [*out, ("Parameters", obj.table()), *_provenance(obj)]

    from .ets import FittedExponentialSmoothing

    @register_view(FittedExponentialSmoothing)
    def _(obj: FittedExponentialSmoothing) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), ("States", _frame_table(obj.states, "Level, trend and seasonal states")),
                ("Residuals", _frame_table(pd.concat([obj.data.rename(obj.dependent), obj.fitted, obj.resid], axis=1), "One-step-ahead fit"))]

    from .arima import FittedSARIMA, FittedSTLForecast, FittedTheta
    from .stats.breaks import StructuralBreaks
    from .treatment import DiD, RDD, EventStudy, SyntheticControl, TreatmentEffect

    @register_view(DiD)
    def _(obj: DiD) -> list[Section]:
        out: list[Section] = [("Summary", obj.summary()), *_figure(obj.plot)]
        if obj.means is not None:
            out.append(("Unadjusted group means", _frame_table(obj.means, "Unadjusted group means: mean outcome before and after, on the regression's rows")))
        return out + [("Regression", obj.fit.summary()), *_provenance(obj)]

    @register_view(EventStudy)
    def _(obj: EventStudy) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), *_provenance(obj)]

    @register_view(RDD)
    def _(obj: RDD) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Bandwidths", obj.sensitivity_table()), *_provenance(obj)]

    @register_view(TreatmentEffect)
    def _(obj: TreatmentEffect) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), *_provenance(obj)]

    @register_view(SyntheticControl)
    def _(obj: SyntheticControl) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Weights", obj.weights_table()),
                ("Paths", _frame_table(obj.to_frame(), "Actual, synthetic and the gap")), *_provenance(obj)]

    @register_view(StructuralBreaks)
    def _(obj: StructuralBreaks) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Regimes", obj.segments()), *_provenance(obj)]
    from .matrix import Matrix

    @register_view(Matrix)
    def _(obj: Matrix) -> list[Section]:
        out: list[Section] = [("Matrix", obj.table())]
        if 1 < obj.shape[0] <= 60 and 1 < obj.shape[1] <= 60 and not obj.is_complex:  # complex numbers have no colour
            from .figures import heatmap_figure

            out.append(("Heatmap", heatmap_figure(obj.to_frame(), title=obj.title or "Matrix")))
        return out

    from .matrix import LU, QR, QZ, SVD, Eig, Schur

    def _factors(obj: Any) -> list[Section]:  # a decomposition: a table for each factor, by its name
        return [(name, getattr(obj, name).table()) for name in obj._fields]

    for cls in (SVD, QR, LU, Eig, Schur, QZ):
        register_view(cls, _factors)

    @register_view(FittedSARIMA)
    def _(obj: FittedSARIMA) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot),
                ("Residuals", _frame_table(pd.concat([obj.data.rename(obj.dependent), obj.fitted, obj.resid], axis=1), "One-step-ahead fit"))]

    @register_view(FittedTheta)
    def _(obj: FittedTheta) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot)]

    @register_view(FittedSTLForecast)
    def _(obj: FittedSTLForecast) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Components", _frame_table(obj.components, "STL decomposition"))]

    from .gets import GetsSelection, IndicatorSaturation
    from .interventions import FittedTransferFunction

    def _final(obj: Any) -> list[Section]:
        return [("Final model", obj.fit.summary()), ("Terminal models", obj.terminals()), ("Paths", obj.paths()),
                ("Diagnostics", obj.diagnostics()), ("GUM", obj.gum.summary()), *_provenance(obj)]

    @register_view(GetsSelection)
    def _(obj: GetsSelection) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), *_final(obj)]

    @register_view(IndicatorSaturation)
    def _(obj: IndicatorSaturation) -> list[Section]:
        return [("Indicators", obj.indicators()), *_figure(obj.plot), ("Summary", obj.summary()), ("Blocks", obj.block_record()),
                *_final(obj)]

    @register_view(FittedTransferFunction)
    def _(obj: FittedTransferFunction) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Transfer functions", obj.gains()), ("Effects", obj.effects_table()),
                ("Residuals", _frame_table(pd.concat([obj.data.rename(obj.dependent), obj.fitted, obj.resid,
                                                      obj.counterfactual().rename("counterfactual")], axis=1), "One-step-ahead fit")),
                *_provenance(obj)]

    from .bma import FittedBMA
    from .nonlinear import FittedThresholdAR, terasvirta
    from .ext.sklearn import FittedLearner

    @register_view(FittedLearner)
    def _(obj: FittedLearner) -> list[Section]:
        frame = pd.concat([obj.y.rename(str(obj.equation.lhs)), obj.fitted, obj.resid], axis=1)
        tree = [("Tree", obj.tree())] if hasattr(obj.model, "tree_") else []
        return [("Summary", obj.summary()), *_figure(obj.plot), *tree, ("Importance", obj.importance()),
                ("Cross-validation", _frame_table(obj.cv_resid.to_frame(), "Out-of-sample errors of the validation windows")),
                ("Residuals", _frame_table(frame, "In-sample fit"))]

    from .ext.classifiers import FittedClassifier
    from .ml_tuning import LearnerTuning

    @register_view(FittedClassifier)
    def _(obj: FittedClassifier) -> list[Section]:
        tree = [("Tree", obj.tree())] if hasattr(obj.model, "tree_") else []
        confusion = obj.confusion()
        roc: list[Section] = []
        if obj.binary:
            confusion = confusion.table()
            try:
                curve = obj.roc()
                roc = [("ROC curve", f) for _, f in _figure(curve.plot)] + [("ROC area", curve.table())]
            except SpecificationError:  # the scored periods hold one class only
                roc = []
        cv = obj.cv_proba.rename(columns=lambda c: f"P({c}), cross-validated")
        probs = pd.concat([obj.outcome.astype(str), obj.probabilities(), cv], axis=1)
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Confusion", confusion), *roc, *tree, ("Importance", obj.importance()),
                ("Probabilities", _frame_table(probs, "The outcome, in-sample and cross-validated probabilities")), *_provenance(obj)]

    @register_view(LearnerTuning)
    def _(obj: LearnerTuning) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Chosen fit", obj.fit.summary()), *_provenance(obj)]

    from .ml_conformal import ConformalIntervals
    from .ml_explain import ShapValues

    @register_view(ShapValues)
    def _(obj: ShapValues) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot),
                ("Values", _frame_table(obj.to_frame(), "Each regressor's contribution, the base value and the prediction")), *_provenance(obj)]

    from .relative_importance import ShapleyR2
    from .rounding import RoundingDiagnostics
    from .selection_stability import SelectionStability

    @register_view(ShapleyR2)
    def _(obj: ShapleyR2) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot),
                ("Decomposition", _frame_table(obj.to_frame(), "Shapley decomposition of R-squared, by group")), *_provenance(obj)]

    @register_view(SelectionStability)
    def _(obj: SelectionStability) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Draws", obj.adj_r2_table()),
                ("Each draw", _frame_table(obj.draws_frame(), "Each bootstrap draw: penalty, regressors kept, adjusted R-squared, coefficients")),
                *_bootstrap_view(obj), *_provenance(obj)]

    @register_view(RoundingDiagnostics)
    def _(obj: RoundingDiagnostics) -> list[Section]:
        groups = [(f"By {name}", _frame_table(table, f"Rounding in {obj.series}, by {name}")) for name, table in obj.by.items()]
        return [("Summary", obj.summary()), *_figure(obj.plot), *groups,
                ("Answers", _frame_table(obj.to_frame(), f"Answers to {obj.series} with their flags")), *_provenance(obj)]

    @register_view(ConformalIntervals)
    def _(obj: ConformalIntervals) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Intervals", _frame_table(obj.frame, "Conformal prediction intervals")),
                ("Scores", _frame_table(obj.scores, "Conformity scores of the calibration periods")), *_provenance(obj)]

    @register_view(FittedThresholdAR)
    def _(obj: FittedThresholdAR) -> list[Section]:
        from .nonlinear import _series_data

        tests = [obj.linearity_test(draws=199), terasvirta(_series_data(obj.data), obj.dependent, lags=obj.spec.lags, delay=obj.delay, span=obj.span)]
        rows = [[t.name, t.statistic, t.p_value] for t in tests]
        table = Table(["test", "statistic", "p-value"], rows, title="Tests of linearity",
                      notes=("Hansen's p-value is bootstrapped (199 replications here; linearity_test(draws=...) for more). "
                             "Small p-values reject the linear AR.",))
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Tests", table)]

    from .smooth_transition import FittedSmoothTransitionAR

    @register_view(FittedSmoothTransitionAR)
    def _(obj: FittedSmoothTransitionAR) -> list[Section]:
        from .nonlinear import _series_data

        test = terasvirta(_series_data(obj.data), obj.dependent, lags=obj.spec.lags, delay=obj.delay, span=obj.span)
        table = Table(["test", "statistic", "p-value"], [[test.name, test.statistic, test.p_value]], title="Test of linearity",
                      notes=("Teräsvirta's LM test of the linear AR against smooth transition; a small p-value supports the model.",))
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Transition", _frame_table(obj.transition_path(), "Weight on the second regime")),
                ("Tests", table), *_provenance(obj)]

    @register_view(FittedBMA)
    def _(obj: FittedBMA) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Models", obj.models_table())]

    @register_view(Backtest)
    def _(obj: Backtest) -> list[Section]:
        frame = obj.errors.copy()
        frame["target"] = frame["target"].astype(str)
        out: list[Section] = [("Accuracy", obj.accuracy()), *[("Forecasts and outturns", f) for _, f in _figure(obj.plot)],
                              *_figure(obj.plot_accuracy)]  # Graph: the RMSE by horizon
        if obj._has_density():
            out += [("Density scores", obj.density_accuracy()), ("Weighted CRPS", obj.weighted_accuracy()),
                    *[("PIT", f) for _, f in _figure(obj.plot_pit)], ("Calibration tests", obj.density_calibration())]
        if obj._quantile_columns():  # an at-risk backtest keeps its quantiles: their hits, Kupiec's and the DQ test
            out.append(("Hit tests", obj.quantile_hits()))
        if obj._is_probability():
            out += [("Probability scores", obj.probability_accuracy()), ("Brier decomposition", obj.brier_decomposition()),
                    ("Event forecasts", obj.event_forecasts()), *[("ROC", f) for _, f in _figure(obj.plot_roc)],
                    ("Calibration", obj.calibration_table()), *[("Reliability", f) for _, f in _figure(obj.plot_calibration)]]
        out.append(("Tests", obj.evaluation()))
        if len(obj.samples):  # the rows each origin's refit used: not the forecasts scored (Accuracy)
            out.append(("Estimation samples", obj.estimation_samples()))
        if obj.weights is not None and len(obj.weights):
            out.append(("Weights", obj.weights_table()))
        return [*out, ("Forecasts", Table.from_frame(frame.set_index("origin"), "Forecasts and errors"))]

    @register_view(FittedSystem)
    def _(obj: FittedSystem) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Equations", obj.equation_stats()),
                ("Residual covariance", _frame_table(obj.sigma, "Residual covariance")),
                ("Residual correlation", _frame_table(obj.correlation, "Residual correlation")),
                ("Residuals", _frame_table(obj.resid, "Residuals"))]

    from .models.system import ModelCheck, ModelSystem, ParameterSet

    @register_view(ModelSystem)
    def _(obj: ModelSystem) -> list[Section]:
        return [("Equations", obj.equations_table()), ("Variables", obj.variables_table()), ("Parameters", obj.parameters.table()),
                ("Incidence", obj.incidence_table())]

    @register_view(ModelCheck)
    def _(obj: ModelCheck) -> list[Section]:
        missing = getattr(obj, "missing", None)
        extra = [("Missing inputs", _frame_table(missing.set_index("period"), "Inputs the equations lack, by period"))] \
            if missing is not None and len(missing) else []
        return [("Checks", obj.table()), *extra, ("Equations", obj.system.equations_table()),
                ("Variables", obj.system.variables_table()), ("Parameters", obj.system.parameters.table()), *_provenance(obj)]

    from .models.model_plan import ModelPlan

    @register_view(ModelPlan)
    def _(obj: ModelPlan) -> list[Section]:
        import pandas as pd

        out: list[Section] = [("Plan", obj.table()),
                              ("Periods", _frame_table(obj.periods, "The plan by period",
                                                       ["what each period solves, holds and fixes; the equations that "
                                                        "resume their own variable"]))]
        if obj.issues:
            out.append(("Issues", _frame_table(obj.issues_table(), "What would make the solve fail, found before it",
                                               ["each issue's code and details are stable; its message may change"])))
        if obj.determinacy:
            out.append(("Determinacy", _frame_table(pd.DataFrame([dict(obj.determinacy)]), "Blanchard-Kahn")))
        return [*out, *_provenance(obj)]

    @register_view(ParameterSet)
    def _(obj: ParameterSet) -> list[Section]:
        return [("Parameters", obj.table())]

    from .statespace import StateSpaceSystem

    @register_view(StateSpaceSystem)
    def _(obj: StateSpaceSystem) -> list[Section]:
        out: list[Section] = [("Measurement", obj.summary())] if obj.measurement is not None else []
        return [*out, ("Measurement matrix", obj.measurement_matrix()), ("Transition", obj.transition()), ("Shocks", obj.shock_impact()),
                ("Shock sizes", obj.covariances())]

    from .factors import FittedFactorModel, FittedPCA
    from .nowcast import FittedBridge, FittedDynamicFactor, News, NowcastDensity

    @register_view(FittedBridge)
    def _(obj: FittedBridge) -> list[Section]:
        return [("Summary", obj.summary()), *[(t, v) for t, v in sections(obj.equation) if t != "Summary"]]

    @register_view(FittedDynamicFactor)
    def _(obj: FittedDynamicFactor) -> list[Section]:
        masked = [("Masked", Table.from_frame(obj.masked.set_index("series"), "Values set to missing for estimation",
                                              notes=["mask: a period chosen; outlier: far from the series' median"]))] \
            if obj.masked is not None and len(obj.masked) else []
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Factors", _frame_table(obj.factors, "Smoothed factors")),
                *_nowcast_tabs(obj), *masked, *_provenance(obj)]

    def _nowcast_tabs(obj: FittedDynamicFactor) -> list[Section]:
        """A Nowcast tab for each quarterly series still to come out: the nowcast, its standard error and 90% interval."""
        out: list[Section] = []
        for name in obj.spec.quarterly:
            density = obj.nowcast_density(name)
            if len(density.forecast):
                out.append(("Nowcast" if len(obj.spec.quarterly) == 1 else f"Nowcast: {name}", density.summary()))
        return out

    @register_view(News)
    def _(obj: News) -> list[Section]:
        revised = [("Revisions", obj.revisions_table())] if obj.revision_details is not None and len(obj.revision_details) else []
        free = [("Order-free", obj.shapley_table())] if getattr(obj, "shapley", None) is not None else []
        return [("News", obj.summary()), ("By series", _frame_table(obj.by_series.to_frame("impact"), "Impact of each series' new figures")),
                *revised, *free, *_provenance(obj)]

    @register_view(NowcastDensity)
    def _(obj: NowcastDensity) -> list[Section]:
        return [("Nowcast", obj.summary()), *_figure(obj.plot), *_provenance(obj)]

    @register_view(FittedFactorModel)
    def _(obj: FittedFactorModel) -> list[Section]:
        out: list[Section] = [("Summary", obj.summary()), ("Variance explained", _frame_table(obj.explained, "Sums of squared loadings")),
                              ("Test", obj.test.to_table())]
        if obj.factor_correlation is not None:
            out.append(("Factor correlations", _frame_table(obj.factor_correlation, "Correlations of the rotated factors")))
        return [*out, ("Scores", _frame_table(obj.scores(), "Regression scores, observation by observation")), *_provenance(obj)]

    @register_view(FittedPCA)
    def _(obj: FittedPCA) -> list[Section]:
        out: list[Section] = [("Summary", obj.summary()), ("Variance explained", _frame_table(obj.explained.to_frame(), "Share of the variance"))]
        if len(obj.loadings) >= 3:
            out.append(("Number of factors", obj.factor_criteria()))
        return [*out, ("Scores", _frame_table(obj.scores, "Components, period by period"))]

    from .models.decompose import Decomposition

    @register_view(Decomposition)
    def _(obj: Decomposition) -> list[Section]:
        bands: list[Section] = []
        if obj.has_bands:
            bands = [*[("Bands graph", fig) for _, fig in _figure(obj.plot_bands)],
                     *[(f"Bands: {v}", obj.bands_table(v)) for v in obj.contributions]]
        return [*_figure(obj.plot), *[(f"Table: {v}", obj.table(v)) for v in obj.contributions], *bands,
                *([("Shocks", _frame_table(obj.shocks, "Shocks recovered from the path"))] if not obj.shocks.empty else []),
                *_bootstrap_view(obj), *_provenance(obj)]

    from .sensitivity import SpecificationResults

    @register_view(SpecificationResults)
    def _(obj: SpecificationResults) -> list[Section]:
        out: list[Section] = [("Summary", obj.summary()), *_figure(obj.curve)]  # the specification curve
        if obj.is_path:
            out += [("Paths", figure) for _, figure in _figure(obj.fan)]
        return [*out, ("Specifications", obj.table()), ("By choice", obj.by_dimension()), *_provenance(obj)]

    from .scenario_sets import ScenarioSet

    from .data.validate import Validation

    @register_view(Validation)
    def _(obj: Validation) -> list[Section]:
        return [("Checks", obj.summary()), *_provenance(obj)]

    @register_view(ScenarioSet)
    def _(obj: ScenarioSet) -> list[Section]:
        shown = list(getattr(obj, "shown", ()) or ())  # those chosen first (ScenarioSet.showing), then the model's order
        variables = [*shown, *[v for v in obj.variables if v not in shown]][:12]
        out: list[Section] = [("Scenarios", obj.summary())]
        base_ok = obj.solutions.get(obj.baseline) is not None
        if base_ok and obj.alternatives:
            out.append(("Impact", obj.impact()))
        if obj.loss:
            out.append(("Loss", obj.losses()))
        out += _figure(obj.plot)
        for h in obj.density_horizons:  # at-risk scenarios: their distributions overlaid
            out += [(f"Densities, h={h}", fig) for _, fig in _figure(lambda h=h: obj.plot_densities(h))]
        if base_ok and obj.alternatives:
            out += [("Less the baseline", fig) for _, fig in _figure(lambda: obj.plot(deviations=True))]
        out += [(v, obj.table(v)) for v in variables]
        if base_ok:
            out += [(f"{n} less {obj.baseline}", obj.difference(n)) for n in obj.alternatives]
        return [*out, *_provenance(obj)]

    from .data import Sample

    @register_view(Sample)
    def _(obj: Sample) -> list[Section]:
        return [("Sample", Table(["value"], [[str(obj)], [repr(obj)]], index=["selects", "code"], title="Sample",
                                 notes=["Set it as a dataset's active sample with Data > Sample > Set active sample (data.with_sample(...))."]))]

    from .vecm import FittedVECM

    @register_view(Selection)
    def _(obj: Selection) -> list[Section]:
        return [("Series", Table(["series"], [[n] for n in obj], title=repr(obj)))]

    @register_view(Results)
    def _(obj: Results) -> list[Section]:
        out: list[Section] = [("Summary", obj.summary())]
        if obj._kind() == "fits":
            out.append(("Statistics", obj.stats()))
        if obj.failed:
            out.append(("Failed", obj.failures()))
        return out

    from .structural import AB, StructuralEstimate
    from .identification_extra import HeteroskedasticitySVAR

    @register_view(HeteroskedasticitySVAR)
    def _(obj: HeteroskedasticitySVAR) -> list[Section]:
        return [("Summary", obj.summary()), ("Responses", obj.irf().table()), *_provenance(obj)]
    from .nonparametric import KernelDensity, KernelRegression, PartiallyLinear, SemiparametricGARCH
    from .count_series import SeriesModel
    from .nonlinear_extra import FittedThresholdVAR
    from .varma import FittedVARMA
    from .synthdid import SyntheticDiD
    from .cointegrating_regression import CointegratingRegression
    from .panel_time_series import PanelMeanGroup, PooledMeanGroup

    @register_view(CointegratingRegression)
    def _(obj: CointegratingRegression) -> list[Section]:
        return [("Summary", obj.summary()), ("Residuals", _frame_table(obj.resid.to_frame(), "Residuals")), *_provenance(obj)]

    @register_view(PanelMeanGroup)
    def _(obj: PanelMeanGroup) -> list[Section]:
        return [("Summary", obj.summary()), ("Units", _frame_table(obj.units, "Each unit's coefficients")), *_provenance(obj)]

    @register_view(PooledMeanGroup)
    def _(obj: PooledMeanGroup) -> list[Section]:
        return [("Summary", obj.summary()), ("Hausman", obj.hausman().to_table()), ("Units", _frame_table(obj.to_frame(), "Each unit's adjustment and short run")), *_provenance(obj)]

    @register_view(SyntheticDiD)
    def _(obj: SyntheticDiD) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot),
                ("Unit weights", _frame_table(obj.unit_weights.to_frame(), "Control units' weights (omega)")),
                ("Time weights", _frame_table(obj.time_weights.to_frame(), "Pre-treatment periods' weights (lambda)")), *_provenance(obj)]

    @register_view(FittedThresholdVAR)
    def _(obj: FittedThresholdVAR) -> list[Section]:
        return [("Summary", obj.summary()), ("Coefficients", obj.regime_table()),
                ("Regimes", _frame_table(obj.regime.to_frame(), "Regime by period (1: at or below the threshold)")), *_provenance(obj)]

    @register_view(FittedVARMA)
    def _(obj: FittedVARMA) -> list[Section]:
        return [("Summary", obj.summary()), ("Responses", obj.irf().table()),
                ("Residual covariance", _frame_table(pd.DataFrame(obj.sigma, index=list(obj.variables), columns=list(obj.variables)), "Residual covariance")),
                *_provenance(obj)]

    @register_view(KernelDensity)
    def _(obj: KernelDensity) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Density", _frame_table(obj.to_frame(), "Density on the grid")), *_provenance(obj)]

    @register_view(KernelRegression)
    def _(obj: KernelRegression) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Fitted", _frame_table(obj.to_frame(), "Fitted values and residuals")), *_provenance(obj)]

    @register_view(PartiallyLinear)
    def _(obj: PartiallyLinear) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), *_provenance(obj)]

    @register_view(SemiparametricGARCH)
    def _(obj: SemiparametricGARCH) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Volatility", _frame_table(obj.volatility.to_frame(), "Conditional volatility")), *_provenance(obj)]

    @register_view(SeriesModel)
    def _(obj: SeriesModel) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Conditional mean", _frame_table(obj.fitted.to_frame(), "Conditional mean")), *_provenance(obj)]

    @register_view(StructuralEstimate)
    def _(obj: StructuralEstimate) -> list[Section]:
        names = list(obj.variables)
        shocks = [f"shock {j + 1}" for j in range(len(names))]
        return [("Summary", obj.summary()), ("A", _frame_table(pd.DataFrame(obj.A, index=names, columns=names), "A")),
                ("B", _frame_table(pd.DataFrame(obj.B, index=names, columns=shocks), "B")),
                ("Impact", _frame_table(pd.DataFrame(obj.impact, index=names, columns=shocks), "Impact matrix A^-1 B")), *_provenance(obj)]

    @register_view(FittedVAR)
    def _(obj: FittedVAR) -> list[Section]:
        if isinstance(obj.identification, AB):
            return [("Structural", obj.structural().summary()), ("Summary", obj.summary()),
                    ("Residual covariance", _frame_table(obj.sigma, "Residual covariance")),
                    *_roots(obj), ("Statistics", _statistics(obj)), ("Residuals", _frame_table(obj.resid.frame, "Residuals")),
                *_residual_correlogram(obj)]
        draws = getattr(obj, "draws_B", None)
        errors = [("Monte Carlo errors", obj.mcse())] if draws is not None and len(draws) >= 4 else []
        return [("Summary", obj.summary()), ("Residual covariance", _frame_table(obj.sigma, "Residual covariance")),
                *_roots(obj), ("Statistics", _statistics(obj)), ("Residuals", _frame_table(obj.resid.frame, "Residuals")),
                *_residual_correlogram(obj), *errors]

    from .panelvar import FittedPanelVAR
    from .staggered import BaconDecomposition, StaggeredDiD

    @register_view(StaggeredDiD)
    def _(obj: StaggeredDiD) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), ("By cohort", _frame_table(obj.cohorts, "ATT by cohort")),
                ("Group-time", _frame_table(obj.att, "Group-time effects" if obj.method == "callaway_santanna" else "Cohort-by-event coefficients")),
                *_provenance(obj)]

    @register_view(BaconDecomposition)
    def _(obj: BaconDecomposition) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Comparisons", _frame_table(obj.comparisons, "Each 2x2 comparison")), *_provenance(obj)]
    from .proxy import ProxySVAR
    from .tvpvar import FittedTVPVAR
    from .bvar_sv import FittedBVARSV
    from .favar import FittedFAVAR
    from .ms_var import FittedMSVAR
    from .quantile_var import FittedQuantileVAR
    from .spatial import SpatialModel

    @register_view(FittedQuantileVAR)
    def _(obj: FittedQuantileVAR) -> list[Section]:
        return [("Summary", obj.summary()), ("Responses", obj.irf().table()), *_provenance(obj)]

    @register_view(SpatialModel)
    def _(obj: SpatialModel) -> list[Section]:
        return [("Summary", obj.summary()), *_provenance(obj)]
    from .spectral import CrossSpectrum, FittedARFIMA, Spectrum

    @register_view(Spectrum)
    def _(obj: Spectrum) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Density", _frame_table(obj.to_frame(), "Spectral density by frequency")), *_provenance(obj)]

    @register_view(CrossSpectrum)
    def _(obj: CrossSpectrum) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), ("By frequency", _frame_table(obj.to_frame(), "Coherence, phase and gain")), *_provenance(obj)]

    @register_view(FittedARFIMA)
    def _(obj: FittedARFIMA) -> list[Section]:
        return [("Summary", obj.summary()), ("Residuals", _frame_table(obj.resid.to_frame(), "Residuals")), *_provenance(obj)]

    @register_view(FittedBVARSV)
    def _(obj: FittedBVARSV) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Volatilities", _frame_table(obj.volatilities(), "Shock standard deviations (median and 68% bands)")),
                ("Responses, last period", obj.irf().table()), *_provenance(obj)]

    @register_view(FittedFAVAR)
    def _(obj: FittedFAVAR) -> list[Section]:
        out = [("Summary", obj.summary()), ("Loadings", _frame_table(obj.loadings, "Loadings on the factors and observed variables")),
               ("R-squared", _frame_table(obj.r2.sort_values(ascending=False).to_frame(), "Each series' fit by the factors and observed variables")),
               ("Factors", _frame_table(obj.factors, "Estimated factors")), ("VAR", obj.var.summary())]
        if obj.factor_selection is not None:
            out.insert(1, ("Number of factors", obj.factor_selection))
        return [*out, *_provenance(obj)]

    @register_view(FittedMSVAR)
    def _(obj: FittedMSVAR) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Probabilities", _frame_table(obj.smoothed, "Smoothed regime probabilities")),
                *_provenance(obj)]
    from .girf import GeneralisedIRF

    @register_view(GeneralisedIRF)
    def _(obj: GeneralisedIRF) -> list[Section]:
        out: list[Section] = [*_figure(obj.plot), ("Summary", obj.summary()), ("Responses", obj.table())]
        if len(obj.groups) > 1:
            out.append(("Differences", obj.difference_table()))
        if len(obj.sizes) > 1:
            out.append(("Per unit of size", _frame_table(obj.scaled(), "Responses divided by the shock's size")))
        return [*out, ("All horizons", _frame_table(obj.to_frame(), "Every horizon, with the bands if any")), *_provenance(obj)]

    from .estimation.bayes_arma import FittedBayesARMA

    @register_view(FittedBayesARMA)
    def _(obj: FittedBayesARMA) -> list[Section]:
        out = sections.dispatch(FittedEquation)(obj)
        try:
            out.append(("Predictive checks", obj.predictive_checks(draws=100)))
        except Exception as exc:  # noqa: BLE001 - a convenience: say why there are none
            out.append(("Predictive checks", Table(["note"], [[str(exc)]])))
        return out
    from .simulation_estimators import SimulationEstimate
    from .estimation.gmm import MinimumDistance

    @register_view(MinimumDistance)
    def _(obj: MinimumDistance) -> list[Section]:
        return [("Summary", obj.summary()),
                ("Covariance", _frame_table(pd.DataFrame(obj.cov, index=list(obj.names), columns=list(obj.names)), "Parameter covariance")), *_provenance(obj)]

    @register_view(SimulationEstimate)
    def _(obj: SimulationEstimate) -> list[Section]:
        return [("Summary", obj.summary()),
                ("Covariance", _frame_table(pd.DataFrame(obj.cov, index=list(obj.names), columns=list(obj.names)), "Parameter covariance")), *_provenance(obj)]

    @register_view(FittedTVPVAR)
    def _(obj: FittedTVPVAR) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Volatilities", _frame_table(obj.volatilities(), "Shock standard deviations (median and 68% bands)")),
                ("Responses, last period", obj.irf().table()), *[("Responses over time", f) for _, f in _figure(obj.irf_surface)], *_provenance(obj)]

    @register_view(ProxySVAR)
    def _(obj: ProxySVAR) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Responses", _frame_table(obj.irf.to_frame(), "Responses (with bands)")), *_provenance(obj)]

    from .historical_extra import PanelDecomposition

    @register_view(PanelDecomposition)
    def _(obj: PanelDecomposition) -> list[Section]:  # the entities, then the selected entity's decomposition
        return [("Entities", obj.summary()), *sections(obj.selected), *_provenance(obj)]

    @register_view(FittedPanelVAR)
    def _(obj: FittedPanelVAR) -> list[Section]:
        return [("Summary", obj.summary()), ("Granger causality", obj.granger()),
                ("Residual covariance", _frame_table(pd.DataFrame(obj.sigma, index=list(obj.variables), columns=list(obj.variables)), "Residual covariance")),
                ("Roots", _frame_table(pd.Series(obj.roots, name="modulus"), "Companion-matrix roots")), *_provenance(obj)]

    @register_view(FittedVECM)
    def _(obj: FittedVECM) -> list[Section]:
        return [("Summary", obj.summary()), ("Short run", obj.short_run()), ("Alpha", _frame_table(obj.alpha, "Adjustment")),
                ("Beta", _frame_table(obj.beta, "Cointegrating vectors")),
                *[("Relations", f) for _, f in _figure(obj.relations_plot)],
                ("Relations data", _frame_table(obj.relations().frame, "Cointegrating relations")),
                *[("Recursive eigenvalues", f) for _, f in _figure(obj.recursive_eigenvalues_plot)],
                ("Residuals", _frame_table(obj.resid.frame, "Residuals")), *_residual_correlogram(obj),
                *_roots(obj)]

    @register_view(IRF)
    def _(obj: IRF) -> list[Section]:
        return [*_figure(obj.plot), *[("Heatmap", f) for _, f in _figure(obj.heatmap)], ("Selected horizons", obj.table()),
                ("All horizons", _frame_table(obj.to_frame(), "Impulse responses (with bands)")), *_bootstrap_view(obj),
                *_provenance(obj)]

    @register_view(FEVD)
    def _(obj: FEVD) -> list[Section]:
        return ([("Decomposition", obj.table()), *_figure(obj.plot), *[("Heatmap", f) for _, f in _figure(obj.heatmap)]]
                + [(v, obj.table(v)) for v in obj.variables]
                + ([(f"Bands: {v}", obj.bands_table(v)) for v in obj.variables] if obj.has_bands else []) + _bootstrap_view(obj))

    @register_view(RollingFit)
    def _(obj: RollingFit) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Coefficients", _frame_table(obj.params.frame, "Coefficients by window")),
                ("Std errors", _frame_table(obj.se.frame, "Standard errors by window")), ("Statistics", _frame_table(obj.stats.frame, "Statistics by window")), *_provenance(obj)]



def _register_model_dialogs() -> None:
    """Views for the results of the model dialogs (Model > Import > FRB/US XML file and EViews state-space object, Add
    factors; Export model's and Optimal control's are pymetrix-macro's, with the DSGE layer's views)."""
    from .models.eviews import EViewsXmlModel
    from .statespace import StateSpace

    @register_view(EViewsXmlModel)
    def _(obj: EViewsXmlModel) -> list[Section]:
        names = sorted(obj.kinds)
        rows = [[n, obj.kinds.get(n, ""), obj.sectors.get(n, ""), obj.mce.get(n, ""), obj.stochastic.get(n, ""),
                 obj.template.labels.get(n, "")] for n in names]
        variables = Table(["kind", "sector", "MCE group", "stochastic", "definition"], [r[1:] for r in rows], index=[r[0] for r in rows],
                          title=f"{obj.template.name}: {len(obj.equations)} equations, {len(obj.model.exogenous)} exogenous")
        equations = Table(["equation (EViews)"], [[obj.equations[n]] for n in obj.equations], index=list(obj.equations),
                          title="The EViews text of each equation used")
        return [("Variables", variables), ("Equations", equations), ("Parameters", obj.model.parameters.table())]

    @register_view(StateSpace)
    def _(obj: StateSpace) -> list[Section]:
        rows = ([["transition", e] for e in obj.transition] + [["measurement", e] for e in obj.measurement]
                + [["shock", f"{k}: sd {v}"] for k, v in obj.shocks.items()])
        params = Table(["start"], [[p.start] for p in obj.params], index=[p.name for p in obj.params], title="Parameters and starting values")
        return [("Equations", Table(["kind", "equation"], rows, title=f"State space: {len(obj.states)} states ({', '.join(obj.states)})")),
                ("Parameters", params)]




_register_late()
_register_model_dialogs()
# the DSGE layer's result views (solutions, estimates, posteriors, imported Dynare models...) are registered by the
# pymetrix-macro plugin, as a plugin registers its views (register_view)


def _register_micro() -> None:
    """Applied microeconometrics: double machine learning, shift-share IV, interactive fixed effects, conditional logit."""
    from .clogit import FittedConditionalLogit
    from .clogit_effects import ConditionalLogitEffects
    from .causal_forest import FittedCausalForest
    from .dml import DoubleMLSensitivity, FittedDoubleML
    from .interactive_fe import FittedInteractiveFE
    from .shiftshare import FittedShiftShare

    @register_view(FittedDoubleML)
    def _(obj: FittedDoubleML) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Splits", _frame_table(obj.splits_table(), "Each sample split's estimate")),
                ("Nuisance fit", _frame_table(obj.nuisance_rmse, "Out-of-fold RMSE of each nuisance function")), *_provenance(obj)]

    @register_view(FittedCausalForest)
    def _(obj: FittedCausalForest) -> list[Section]:
        import pandas as pd

        out: list[Section] = [("Summary", obj.summary()), *_figure(obj.plot),
                              ("Effects", _frame_table(obj.cate_table(), f"Each observation's {obj.effect} (out of bag)")),
                              ("Importance", _frame_table(obj.importance_table(), "Variable importance: split shares by depth, weighted by depth^-2"))]
        for title, make in (("Best linear projection", obj.blp), ("Calibration", obj.calibration)):
            try:
                out.append((title, make()))
            except Exception as exc:  # noqa: BLE001 - a convenience: say why there is none
                out.append((title, Table(["note"], [[str(exc)]])))
        nuisance = pd.DataFrame({"learner": obj.learners, "out-of-fold RMSE": obj.nuisance_rmse})
        return [*out, ("Nuisance fit", _frame_table(nuisance, "Out-of-fold RMSE of each nuisance function")), *_provenance(obj)]
    @register_view(DoubleMLSensitivity)
    def _(obj: DoubleMLSensitivity) -> list[Section]:
        out = [("Summary", obj.summary()), *_figure(obj.plot), ("Bounds", _frame_table(obj.table(), "The bounds, their standard errors and one-sided confidence bounds"))]
        if obj.benchmark is not None:
            out.append(("Benchmarks", _frame_table(obj.benchmark, "The strengths implied by dropping each benchmark from the controls")))
        out.append(("Grid", _frame_table(obj.grid(), "The bound nearest the null: cf_y down, cf_d across")))
        return [*out, *_provenance(obj)]

    @register_view(FittedShiftShare)
    def _(obj: FittedShiftShare) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Rotemberg weights", obj.rotemberg_table()), ("Shock level", obj.shock_level()),
                ("Industries", _frame_table(obj.rotemberg(), "Rotemberg weight, shock, just-identified estimate and exposure of each industry")),
                *_provenance(obj)]

    @register_view(FittedInteractiveFE)
    def _(obj: FittedInteractiveFE) -> list[Section]:
        out = [("Summary", obj.summary()), *_figure(obj.plot), ("Statistics", _statistics(obj))]
        if obj.factors:
            out += [("Factors", _frame_table(obj.F, "Estimated factors (F'F/T = I)")), ("Loadings", _frame_table(obj.loadings, "Each unit's loadings"))]
        if obj.criteria is not None:
            out.append(("Number of factors", _frame_table(obj.criteria, "Bai and Ng's criteria (smallest wins)")))
        return [*out, *_provenance(obj)]

    @register_view(FittedConditionalLogit)
    def _(obj: FittedConditionalLogit) -> list[Section]:
        out = [("Summary", obj.summary()), *_figure(obj.plot), ("Odds ratios", _frame_table(obj.odds_ratios(), "Odds ratios with 95% intervals")),
               ("Statistics", _statistics(obj))]
        if obj.probabilities is not None:
            out.append(("Probabilities", _frame_table(obj.probabilities.to_frame(), "Fitted choice probabilities")))
        if obj.kind == "choice":
            try:
                out.append(("Marginal effects", obj.marginal_effects().summary()))
            except Exception as exc:  # noqa: BLE001 - a convenience: say why there are none
                out.append(("Marginal effects", Table(["note"], [[str(exc)]])))
        return [*out, *_provenance(obj)]

    @register_view(ConditionalLogitEffects)
    def _(obj: ConditionalLogitEffects) -> list[Section]:
        out: list[Section] = [("Summary", obj.summary()), *_figure(obj.plot)]
        how = "averaged over the cases" if obj.at == "average" else "at the means"
        for v in (*obj.regressors, *obj.case_variables):
            what = "column's attribute" if v in obj.regressors else "characteristic"
            out.append((f"Effects: {v}", _frame_table(obj.table(v), f"dP(row)/d{v} ({what}), {how}")))
            out.append((f"Elasticities: {v}", _frame_table(obj.table(v, "elasticity"), f"Elasticities of P(row) in {v} ({what}), {how}")))
            if v in obj.discrete:
                out.append((f"Discrete changes: {v}", _frame_table(obj.table(v, "discrete change"),
                                                                  f"Change in P(row) when {v} ({what}) goes from {obj.discrete[v]}, {how}")))
        every = obj.frame.copy()
        every.index = [" ".join(str(p) for p in i if p != "") for i in every.index]
        out.append(("All", _frame_table(every, "Every effect (variable, measure, probability, change in) with its delta-method standard error")))
        return [*out, *_provenance(obj)]


_register_micro()


def _register_choice_and_survival() -> None:
    """Nested and mixed logits; Kaplan-Meier and Cox proportional hazards."""
    from .mixed_logit import FittedMixedLogit
    from .nested_logit import FittedNestedLogit
    from .parametric_survival import DurationCurves, FittedDurationModel
    from .survival import CoxSurvivalCurves, FittedCoxPH, FittedCumulativeIncidence, FittedKaplanMeier

    def effects(obj: Any) -> list[Section]:
        try:
            return [("Marginal effects", obj.marginal_effects().summary())]
        except Exception as exc:  # noqa: BLE001 - a convenience: say why there are none
            return [("Marginal effects", Table(["note"], [[str(exc)]]))]

    @register_view(FittedNestedLogit)
    def _(obj: FittedNestedLogit) -> list[Section]:
        out = [("Summary", obj.summary()), *_figure(obj.plot), ("Nests", obj.nest_table())]
        if obj.iia_test is not None:
            out.append(("IIA test", obj.iia_test.to_table()))
        out += [("Statistics", _statistics(obj)), ("Probabilities", _frame_table(obj.probabilities.to_frame(), "Fitted choice probabilities")),
                *effects(obj)]
        return [*out, *_provenance(obj)]

    @register_view(FittedMixedLogit)
    def _(obj: FittedMixedLogit) -> list[Section]:
        out = [("Summary", obj.summary()), *_figure(obj.plot), ("Random coefficients", obj.random_coefficients()),
               ("Statistics", _statistics(obj)), ("Probabilities", _frame_table(obj.probabilities.to_frame(), "Simulated choice probabilities")),
               ("Individual", _frame_table(obj.individual, "Each decision maker's conditional mean of each random coefficient, given their choices")),
               *effects(obj)]
        return [*out, *_provenance(obj)]

    @register_view(FittedKaplanMeier)
    def _(obj: FittedKaplanMeier) -> list[Section]:
        out = [("Summary", obj.summary()), *_figure(obj.plot),
               ("Survival table", _frame_table(obj.table, "At each event time: at risk, events, S(t), Greenwood's standard error and the interval"))]
        if obj.test is not None:
            out.append(("Test", obj.test.to_table()))
        if obj.hazard is not None:
            out += [("Cumulative hazard graph", fig) for _, fig in _figure(obj.plot_hazard)]
            out.append(("Cumulative hazard", _frame_table(obj.hazard, "Nelson-Aalen cumulative hazard at each event time, Aalen's standard "
                                                                       "error and the log-scale interval")))
        return [*out, *_provenance(obj)]

    @register_view(FittedCoxPH)
    def _(obj: FittedCoxPH) -> list[Section]:
        out = [("Summary", obj.summary()), *_figure(obj.plot), ("Hazard ratios", _frame_table(obj.hazard_ratios(), "Hazard ratios with 95% intervals")),
               ("Proportional hazards", obj.ph_test()), ("Statistics", _statistics(obj)),
               ("Baseline", _frame_table(obj.baseline, "Baseline cumulative hazard and survival (every regressor 0), by stratum")),
               ("Schoenfeld residuals", _frame_table(obj.schoenfeld, "Schoenfeld residuals at each event"))]
        if obj.design is not None:
            curves = obj.survival_curves()
            out += [("Survival at the means", fig) for _, fig in _figure(curves.plot)]
        return [*out, *_provenance(obj)]

    @register_view(CoxSurvivalCurves)
    def _(obj: CoxSurvivalCurves) -> list[Section]:
        out = [("Summary", obj.summary()), *_figure(obj.plot), ("Profiles", _frame_table(obj.profiles, "The regressors' values at each profile")),
               ("Curves", _frame_table(obj.table, "At each event time: H(t | x), its standard error, S(t | x), its standard error and the interval"))]
        return [*out, *_provenance(obj)]

    @register_view(FittedCumulativeIncidence)
    def _(obj: FittedCumulativeIncidence) -> list[Section]:
        out = [("Summary", obj.summary()), *_figure(obj.plot),
               ("Incidence table", _frame_table(obj.table, "At each event time: at risk, events of the cause and of all causes, survival from "
                                                           "every cause, the cumulative incidence, its standard error and interval"))]
        return [*out, *_provenance(obj)]

    @register_view(FittedDurationModel)
    def _(obj: FittedDurationModel) -> list[Section]:
        level = "Hazard ratios" if obj.form == "ph" else "Time ratios"
        out = [("Summary", obj.summary()), *_figure(obj.plot), ("Scale and shape", obj.ancillary())]
        if obj.regressors:
            out.append((level, _frame_table(obj.hazard_ratios(), f"{level} (exp(coefficient)) with 95% intervals")))
        out.append(("Statistics", _statistics(obj)))
        return [*out, *_provenance(obj)]

    @register_view(DurationCurves)
    def _(obj: DurationCurves) -> list[Section]:
        return [*_figure(obj.plot), ("Curves", obj.summary()), *_provenance(obj)]


_register_choice_and_survival()


def _register_nowcast_evaluation() -> None:
    """Nowcast backtests by release day and nowcast tracking (pymetrix.nowcast_backtest, pymetrix.nowcast_tracking)."""
    from .nowcast_backtest import NowcastBacktest
    from .nowcast_tracking import NowcastTracking

    @register_view(NowcastBacktest)
    def _(obj: NowcastBacktest) -> list[Section]:
        out: list[Section] = [("Summary", obj.summary()), *_figure(obj.plot), ("Accuracy", obj.accuracy())]
        if obj.benchmark_label:
            out.append(("Against the benchmark", obj.compare()))
        frame = obj.nowcasts.copy()
        frame["date"], frame["quarter"] = frame["date"].dt.strftime("%Y-%m-%d"), frame["quarter"].astype(str)
        if obj.densities is not None:  # a quantile model's nowcasts: quantile and density scores
            out += [("Quantile scores", _frame_table(obj.quantile_scores(), "Pinball loss and coverage of each quantile, by days")),
                    ("Density scores", _frame_table(obj.density_scores(), "The skewed t's CRPS, log score and PITs, by days"))]
            scored = obj.as_backtest()  # the skewed-t densities as a backtest's: tail-weighted scores and calibration tests
            if scored._has_density():
                out += [("Weighted CRPS", scored.weighted_accuracy()), ("Calibration tests", scored.density_calibration())]
        if "selected" in obj.nowcasts.columns:
            chosen = obj.selected()
            out.append(("Selected", Table.from_frame(chosen, "The series kept at each estimation")))
        if obj.components is not None:  # a component bridge: each component's accuracy beside the aggregate's
            out.append(("Components", _frame_table(obj.component_scores(), "RMSE of each component and of the aggregate, by days")))
        table = obj.table()
        table.columns = [str(c) for c in table.columns]
        return [*out, ("By quarter", _frame_table(table, "Each quarter's nowcast by days from its end")),
                ("Nowcasts", Table.from_frame(frame.set_index("date"), "Nowcasts and errors, by target quarter and day")), *_provenance(obj)]

    @register_view(NowcastTracking)
    def _(obj: NowcastTracking) -> list[Section]:
        contributions = obj.contributions()
        contributions.index = contributions.index.astype(str)
        out: list[Section] = [("Summary", obj.summary()), *_figure(obj.plot),
                              *[("Cumulative news", f) for _, f in _figure(lambda: obj.plot(cumulative=True))]]
        if len(obj.path) > 1:  # the news flow, and its parts by indicator and by kind where those differ from the groups
            out += [("News flow", f) for _, f in _figure(obj.plot_news_flow)]
            if set(obj.contributions(by="indicator").columns) != set(contributions.columns):
                out += [("News flow by indicator", f) for _, f in _figure(lambda: obj.plot_news_flow(by="indicator"))]
            if len(obj.contributions(by="kind").columns) > 1:
                out += [("News flow by kind", f) for _, f in _figure(lambda: obj.plot_news_flow(by="kind"))]
            out += [("Waterfall", f) for _, f in _figure(obj.plot_waterfall)]
            out.append(("Contributions table", obj.contributions_table()))
        out.append(("Contributions", _frame_table(contributions, "The change in the nowcast on each day, by part")))
        for component in obj.components:  # a component bridge: each component's change by release
            within = obj.within(component)
            within.index = within.index.astype(str)
            out.append((f"Within {component}", _frame_table(within, f"{component}'s contribution to each day's change, by release and part")))
        if len(obj.news):
            out.append(("News", obj.news_table()))
        if getattr(obj, "shapley", None) is not None and len(obj.shapley):  # order-free: each day's Shapley values
            out.append(("Order-free", obj.shapley_table()))
        return [*out, *_provenance(obj)]


_register_nowcast_evaluation()


def _register_real_time() -> None:
    """Real-time estimates of a gap and their revisions (pymetrix.real_time_study)."""
    from .real_time_study import RealTimeEstimates

    @register_view(RealTimeEstimates)
    def _(obj: RealTimeEstimates) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), *[("Revisions", f) for _, f in _figure(obj.plot_revisions)],
                ("Estimates", _frame_table(obj.estimates, "Real-time and final estimates by end period")), *_provenance(obj)]


_register_real_time()


def _register_nowcast_models() -> None:
    """Quantile nowcasts, targeted predictors and the mixed-frequency BVAR (pymetrix.nowcast_quantile,
    pymetrix.nowcast_targeted, pymetrix.mfbvar)."""
    from .mfbvar import FittedMixedFrequencyBVAR
    from .nowcast_quantile import FittedQuantileBridge, QuantileNowcast
    from .nowcast_targeted import FittedTargetedPredictors

    @register_view(FittedQuantileBridge)
    def _(obj: FittedQuantileBridge) -> list[Section]:
        return [("Summary", obj.summary()), *_provenance(obj)]

    @register_view(QuantileNowcast)
    def _(obj: QuantileNowcast) -> list[Section]:
        risk = obj.at_risk()
        return [("Summary", obj.summary()), *_figure(obj.plot),
                ("Growth at risk", _frame_table(risk, "Growth at risk (5%), expected shortfall and median, from the skewed t")),
                ("Density", _frame_table(obj.density().to_frame(), f"The skewed-t density of {obj.skewt.index[-1]}")), *_provenance(obj)]

    @register_view(FittedTargetedPredictors)
    def _(obj: FittedTargetedPredictors) -> list[Section]:
        model = obj.model.summary() if hasattr(obj.model, "summary") else None
        return [("Summary", obj.summary()), *([("Model", model)] if model is not None else []), *_provenance(obj)]

    @register_view(FittedMixedFrequencyBVAR)
    def _(obj: FittedMixedFrequencyBVAR) -> list[Section]:
        out: list[Section] = [("Summary", obj.summary()), *_figure(obj.plot)]
        for name in obj.spec.quarterly:
            draws = obj.predictive_draws(name)
            if draws.shape[1]:
                density = obj.nowcast_density(variable=name)
                out.append((f"Nowcast {name}" if len(obj.spec.quarterly) > 1 else "Nowcast",
                            _frame_table(density.to_frame(), f"{name}: posterior predictive mean, standard deviation and 90% interval")))
            out.append((f"Monthly {name}", _frame_table(obj.monthly(name), f"{name} by month (posterior mean and 90% band)")))
        return [*out, ("Covariance", _frame_table(obj.sigma, "Posterior mean of the error covariance")), *_provenance(obj)]


_register_nowcast_models()


def _register_component_bridges() -> None:
    """Component bridges and their nowcasts (pymetrix.nowcast_components)."""
    from .nowcast_components import ComponentNowcast, FittedComponentBridge

    @register_view(FittedComponentBridge)
    def _(obj: FittedComponentBridge) -> list[Section]:
        models = [(f"Model {c}", f.summary()) for c, f in obj.fits.items() if callable(getattr(f, "summary", None))]
        return [("Summary", obj.summary()), *models,
                ("Correlation", _frame_table(obj.correlation, "Correlation of the components' errors", [obj.correlation_source])),
                *_provenance(obj)]

    @register_view(ComponentNowcast)
    def _(obj: ComponentNowcast) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Contributions", obj.contributions_table()),
                ("Density", _frame_table(obj.density().to_frame(), f"{obj.name}: nowcast, standard error and interval")),
                ("Shares", _frame_table(obj.weights, "Each component's share of the previous quarter's nominal total")),
                ("Correlation", _frame_table(obj.correlation, "Correlation of the components' errors", [obj.correlation_source])),
                *_provenance(obj)]


_register_component_bridges()


def _register_realtime() -> None:
    """Release calendars, vintage tables and revision analysis (pymetrix.release_calendar, pymetrix.vintages)."""
    from .release_calendar import ReleaseCalendar
    from .vintages import RevisionAnalysis, VintageTable

    @register_view(ReleaseCalendar)
    def _(obj: ReleaseCalendar) -> list[Section]:
        frame = obj.to_frame()
        frame["date"] = frame["date"].dt.strftime("%Y-%m-%d")
        return [("Summary", obj.summary()), *_figure(obj.plot),
                ("Release dates", Table.from_frame(frame.set_index("series"), "Each figure's release date"))]

    @register_view(VintageTable)
    def _(obj: VintageTable) -> list[Section]:
        import pandas as pd

        first = obj.first_release_dates().dt.strftime("%Y-%m-%d")
        releases = pd.concat([obj.triangle(), obj.latest().rename("latest"), first], axis=1)
        releases.columns = [f"release {c}" if not isinstance(c, str) else c for c in releases.columns]
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Vintages", _frame_table(obj.to_frame(), "Each vintage (columns: vintage dates)")),
                ("Releases", _frame_table(releases, "Each period's first, second... release and latest value"))]

    from .vintage_files import VintageArchive

    @register_view(VintageArchive)
    def _(obj: VintageArchive) -> list[Section]:
        out: list[Section] = [("Summary", obj.summary()), ("Report", obj.report())]
        try:
            latest = obj.latest()
            out.append(("Latest", _frame_table(latest.frame, f"As of {latest.meta.vintage['date']}, the latest release")))
        except Exception:  # noqa: BLE001 - series of several frequencies: each table apart below
            pass
        out += [(f"Vintages: {n}", _frame_table(t.to_frame(), f"{n}: each vintage (columns: release dates)")) for n, t in obj.items()]
        return out

    @register_view(RevisionAnalysis)
    def _(obj: RevisionAnalysis) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), ("News or noise", obj.tests_table()),
                ("Revisions", _frame_table(obj.revisions, "First release, final value and revision by period")), *_provenance(obj)]

    from .stationarity import StationarityTable

    @register_view(StationarityTable)
    def _(obj: StationarityTable) -> list[Section]:
        return [("Summary", obj.summary()), ("Tests", obj.tests_table()),
                ("Statistics", _frame_table(obj.frame, "Each series: the tests' statistics and p-values by differences, d and code")),
                *_provenance(obj)]

    from .learner_race import LearnerRace

    @register_view(LearnerRace)
    def _(obj: LearnerRace) -> list[Section]:
        out: list[Section] = [("Summary", obj.summary()), *_figure(obj.plot)]
        out += [(f"Backtest: {n}", _frame_table(bt.errors, f"{n}: forecasts and errors by origin")) for n, bt in obj.backtests.items()]
        if obj.combination is not None and obj.combination.weights is not None:
            out.append(("Weights", _frame_table(obj.combination.weights, "The combination's weights by origin")))
        out += [(f"Settings: {n}", _frame_table(s.reset_index(), f"{n}: the settings chosen at each origin"))
                for n, s in obj.settings.items()]
        return [*out, *_provenance(obj)]

    from .nowcast_refresh import NowcastRefresh

    @register_view(NowcastRefresh)
    def _(obj: NowcastRefresh) -> list[Section]:
        out: list[Section] = [("Summary", obj.summary()), *_figure(obj.plot)]
        if len(obj.news):
            out.append(("News", obj.news_table()))
        record = obj.history.copy()
        record.index = [str(i) for i in record.index]
        return [*out, ("Store", Table.from_frame(record, f"The store: {obj.store}")), *_provenance(obj)]


_register_realtime()


def _register_surveillance() -> None:
    """Surveillance heatmaps and k-means clusters (pymetrix.heatmap, pymetrix.clusters)."""
    from .clusters import KMeansChoice, KMeansClusters
    from .heatmap import SurveillanceHeatmap

    @register_view(SurveillanceHeatmap)
    def _(obj: SurveillanceHeatmap) -> list[Section]:
        out: list[Section] = [*_figure(obj.plot), ("Latest", obj.latest_table()), *[("Latest heatmap", f) for _, f in _figure(obj.latest_plot)],
                              ("Normalised", obj.table()), ("Readings", obj.raw_table())]
        groups = list(dict.fromkeys(obj.groups.values()))
        if len(groups) > 1 and sum(1 for k in obj.kinds.values() if k == "series") > 20:  # too many rows to read at once
            for g in groups:
                out += [(f"Graph: {g}", f) for _, f in _figure(lambda g=g: obj.plot(group=g))]
        about = obj.about_table()
        if about is not None:
            out.append(("About", about))
        if obj.spec.composite_rule != "none":
            out.append(("Composite weights", obj.weights_table()))
        if obj.linkage is not None:
            out += [("Dendrogram", f) for _, f in _figure(obj.dendrogram)]
        return [*out, *_provenance(obj)]

    @register_view(KMeansClusters)
    def _(obj: KMeansClusters) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), *[("Centres", f) for _, f in _figure(obj.centroid_plot)],
                ("Clusters", obj.labels_table()),
                ("Centres in units", _frame_table(obj.centres, "Each cluster's centre in the series' own units")), *_provenance(obj)]

    @register_view(KMeansChoice)
    def _(obj: KMeansChoice) -> list[Section]:
        return [("Summary", obj.table()), *_figure(obj.plot), *_provenance(obj)]


_register_surveillance()


def _register_signals() -> None:
    """Early-warning signals and ROC analysis (pymetrix.stats.signals)."""
    from .stats.signals import ClassificationTable, EarlyWarning, ROCAnalysis, ThresholdChoice

    @register_view(ClassificationTable)
    def _(obj: ClassificationTable) -> list[Section]:
        return [("Rates", obj.table()), ("Counts", obj.counts_table()), *_provenance(obj)]

    @register_view(ThresholdChoice)
    def _(obj: ThresholdChoice) -> list[Section]:
        levels = [("Levels", obj.levels_table())] if obj.levels is not None else []
        return [("Threshold", obj.table()), *_figure(obj.plot), ("Trade-off", obj.trade_off_table()), *levels,
                ("Classification", obj.classification().table()), *_provenance(obj)]

    @register_view(ROCAnalysis)
    def _(obj: ROCAnalysis) -> list[Section]:
        return [("Summary", obj.table()), *_figure(obj.plot), ("Curve", obj.curve_table()), *_provenance(obj)]

    @register_view(EarlyWarning)
    def _(obj: EarlyWarning) -> list[Section]:
        out: list[Section] = [("Ranking", obj.table())]
        out += [("ROC curves", f) for _, f in _figure(obj.roc_plot)]
        out += [("Signals", f) for _, f in _figure(obj.signal_plot)]
        out += [("Thresholds", f) for _, f in _figure(obj.threshold_plot)]
        if obj.out_of_sample is not None:
            out.append(("Out of sample", obj.out_of_sample_table()))
            out += [("Thresholds over time", f) for _, f in _figure(obj.threshold_path_plot)]
        if obj.model is not None:
            out.append(("Model", obj.model_table()))
        if obj.thresholds[obj.best].levels is not None:
            out.append(("Levels", obj.thresholds[obj.best].levels_table()))
        cls = obj.classification()
        out += [("Classification", cls.table()), ("Counts", cls.counts_table()), ("Events", obj.leads_table()),
                ("Trade-off", obj.thresholds[obj.best].trade_off_table()), ("Windows", obj.windows_table())]
        return [*out, *_provenance(obj)]


_register_signals()


def _register_policy_rules() -> None:
    """Monetary policy rule benchmarks (pymetrix.policy_rules)."""
    from .policy_rules import PolicyRules

    @register_view(PolicyRules)
    def _(obj: PolicyRules) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot), ("Prescriptions", obj.table()), ("Deviations", obj.deviations_table()),
                ("Inputs", obj.inputs_table()), ("Rules", obj.rules_table()), *_provenance(obj)]


_register_policy_rules()


def _register_cycles() -> None:
    """Business-cycle dating (pymetrix.cycles)."""
    from .cycles import CycleDating

    @register_view(CycleDating)
    def _(obj: CycleDating) -> list[Section]:
        return [("Turning points", obj.table()), *_figure(obj.plot), ("Phases", obj.phase_table()), ("Statistics", obj.summary()),
                *_provenance(obj)]


_register_cycles()


# -- plain results of recorded calls (1 November 2026 dialogs: bond measures, Merton at a point, copula portfolio
# VaR): a dict of numbers as a table of its entries, a tuple of arrays as one table per item ----------------

def _plain_value(value: Any) -> Any:
    import numpy as np

    if isinstance(value, np.generic):
        return value.item()
    return value if isinstance(value, (bool, int, float, str)) or value is None else repr(value)


def _own_table(obj: Any) -> list[Section]:
    """A result's own table or summary (a named tuple's, say), as the default view finds them."""
    for attr in ("table", "summary"):
        value = getattr(obj, attr, None)
        value = value() if callable(value) else value
        if isinstance(value, Table):
            return [("Results", value)]
    return []


@sections.register(dict)
def _(obj: dict) -> list[Section]:
    """A dict of series by name (add factors by equation) as one table of the series by period; a dict of numbers
    (and arrays) as a table of its entries (and one table per array); any other dict as the default view shows it."""
    import numpy as np
    import pandas as pd

    own = _own_table(obj)
    if own:
        return own
    if obj and all(isinstance(v, pd.Series) for v in obj.values()):
        return [("Values", _frame_table(pd.DataFrame(obj), f"{len(obj)} series, by period"))]
    if not all(isinstance(v, (bool, int, float, str, np.generic, np.ndarray)) or v is None for v in obj.values()):
        return sections.dispatch(object)(obj)
    plain = {k: v for k, v in obj.items() if not isinstance(v, np.ndarray) or v.ndim == 0}
    out: list[Section] = [("Values", Table(["", "value"], [[str(k), _plain_value(v)] for k, v in plain.items()]))] if plain else []
    for k, v in obj.items():
        if k not in plain:
            out += [(str(k), table) for _, table in _matrix_sections(v)]
    return out or [("Value", Table(["value"], [[repr(obj)]]))]


@sections.register(tuple)
def _(obj: tuple) -> list[Section]:
    import numpy as np
    import pandas as pd

    own = _own_table(obj)
    if own:
        return own
    if obj and all(isinstance(v, (np.ndarray, pd.DataFrame, pd.Series)) for v in obj):
        return [(f"Item {i}", table) for i, v in enumerate(obj) for _, table in _matrix_sections(v)]
    return [("Value", Table(["value"], [[repr(obj)]]))]


def _register_markov_chains() -> None:
    """Finite Markov chains: a chain (a discretised process, or one given), and a transition matrix estimated from data."""
    from .markov_chains import FittedTransitionMatrix, MarkovChain

    @register_view(MarkovChain)
    def _(obj: MarkovChain) -> list[Section]:
        return [("Summary", obj.summary()), ("Properties", obj.properties()), *_figure(obj.plot),
                ("Matrix", _frame_table(obj.to_frame(), "Transition probabilities, from the row's state to the column's")),
                *_provenance(obj)]

    @register_view(FittedTransitionMatrix)
    def _(obj: FittedTransitionMatrix) -> list[Section]:
        return [("Summary", obj.summary()), ("Matrix", obj.matrix_table()), *_figure(obj.plot),
                ("Standard errors", _frame_table(obj.se, "Standard errors of the estimated probabilities")),
                ("Counts", _frame_table(obj.counts, "Moves observed, from the row's state to the column's")), *_provenance(obj)]


_register_markov_chains()


def _register_inequality() -> None:
    """Inequality and mobility in survey data."""
    from .inequality import FittedInequality, FittedMobility

    @register_view(FittedInequality)
    def _(obj: FittedInequality) -> list[Section]:
        return [("Summary", obj.summary()), *_figure(obj.plot),
                ("Lorenz curve", _frame_table(obj.lorenz(21), "Cumulative share of the total by cumulative share of the population")),
                *_provenance(obj)]

    @register_view(FittedMobility)
    def _(obj: FittedMobility) -> list[Section]:
        return [("Summary", obj.summary()), ("Matrix", obj.matrix_table()), *_figure(obj.plot), *_provenance(obj)]


_register_inequality()
