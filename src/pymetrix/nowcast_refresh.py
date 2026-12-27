"""A headless nowcast refresh: read the latest data, run the nowcast models, and add the day's nowcast, band and news
to a store. Meant for cron or a scheduled CI job.

    nowcast_refresh("nowcast.toml", store="nowcasts.csv", report="nowcast.md")
    pymetrix-nowcast refresh nowcast.toml --store nowcasts.csv --report nowcast.md      # the same, from a shell

The specification (a TOML or JSON file, or a dict) names the data, how to transform them and the model::

    variable = "gy"                       # the quarterly series to nowcast
    level = 0.9                           # the band's probability
    calendar = "releases.csv"             # optional: a release calendar (ReleaseCalendar.from_table)
    shapley = true                        # optional: order-free news (Shapley values; "figure" by figure; default false)

    [quarterly]
    source = "fred://GDPC1"               # any Dataset.read address or file; example = "sample_macro" for an example
    derive = { gy = "400*dlog(gdpc1)" }
    release_lags = { gdpc1 = 30 }

    [monthly]
    source = "fred://INDPRO,PAYEMS"
    derive = { gip = "1200*dlog(indpro)", gemp = "1200*dlog(payems)" }
    release_lags = { indpro = 16, payems = 5 }
    tcodes = { }                          # optional: FRED-MD transformation codes (apply_tcodes), before derive

    [model]                               # or [[models]], each with a name
    type = "DynamicFactor"                # DynamicFactor, Bridge or MIDAS, with their settings
    monthly = ["gip", "gemp"]
    quarterly = ["gy"]
    mask = { "2020-03" = "2021-06" }

Each run reads the data, keeps what was known on ``day`` (today by default: ``as_of``, with the calendar if given),
estimates each model, and appends a row per model and quarter to ``store`` (CSV, or Parquet when the name ends
.parquet): the nowcast, its standard error and band, the change since the store's previous nowcast of that quarter,
and that change split into the news of the figures published since (by series or by release: a factor model's from
its Kalman filter, a bridge equation's or MIDAS model's by adding the figures one at a time in the order they were
published, each with today's parameters), revisions, and the rest (re-estimation). The news itself goes, figure by
figure, to the file beside the store named ``<store>_news.csv``. ``report`` writes a short Markdown report.

With ``shapley = true`` (or ``"figure"``) in the specification, or ``shapley=`` given to ``nowcast_refresh``, a bridge
equation's or MIDAS model's news and revisions are split order-free instead: each release's (or figure's) and each
revised series' Shapley value, its impact averaged over every order they could have come in (``FittedBridge.news(...,
shapley=True)``; ``draws`` and ``seed`` as there, the seed 0 unless given). The store's ``news`` and ``revisions``
are then the Shapley values' totals, its ``news order`` column says which split made them, and the values go to
``<store>_shapley.csv``; the news file keeps each figure's impact in the order published. A factor model's news is
all the figures at once, so the same either way.

The store is the record: re-running on the same day replaces that day's rows, so a failed job can simply run again.

**Update policies.** By default each model is re-estimated on the day's data (``update_policy = "refit"``). With
``update_policy = "frozen"`` (in the specification, or given to ``nowcast_refresh``), each model's parameters are held
as an earlier fit estimated them: ``nowcast_refresh(..., fitted={"dfm": fit}, update_policy="frozen")``, one fitted
model per model in the specification, of the same specification. A factor model's Kalman filter then runs on the new
data with those parameters (``FittedDynamicFactor.update``), so its state and nowcast move and its parameters do not; a
bridge equation nowcasts with its estimated coefficients and the fill models of its missing months as estimated with
the fit (``FittedBridge.update``), and a MIDAS model with its estimated coefficients. A fitted model that cannot hold its parameters
(``update_policies``), or one of another specification, is refused. Each row records the policy and the parameters'
fingerprint, and ``other`` (the change not explained by the news and revisions) is split in two: ``parameters``, the
nowcast of the previous refresh's day from today's parameters (on the data as known then, as read today) less the
stored one, which is re-estimation under "refit" and zero under "frozen" when the earlier nowcast is reproduced; and
``residual``, the rest (zero up to rounding when the news is exact). So change = news + revisions + parameters + residual.

**What a frozen refresh holds, and says.** A frozen bridge equation holds the models that fill its missing months
too, as estimated with the fit (``FittedBridge.update``, ``FillModel``); a bridge fitted before those were kept is
refused (``code == "fills"``). ``[weights]`` (or ``weights=``), approved combination weights, one
per model and summing to one, add a row named "combined": the weighted nowcast, the same weights at every refresh,
its change split into the weighted sums of the models' parts, a change of weights showing in its ``parameters``.
Each row carries a ``transformation fingerprint`` (how its series were made, ``transformations_of``), checked under
"frozen" against the transformations the fit recorded, and ``fills``: the months it filled in because they were not
yet published, and how; month by month in ``NowcastRefresh.fills`` and ``<store>_fills.csv``. Filled months are
never news.

**Auxiliary refits.** Where a refresh re-estimates an auxiliary model on the day's data, it says so and books the
effect under ``parameters``, not news. Those are a bridge equation's fill models under "refit" (re-estimated with
the equation), and the AR(2) that fills a MIDAS model's missing months for its news (under either policy). The row's
``auxiliary refit`` names them ("bridge fills", "MIDAS news fill"; "none" when nothing was), a bridge's ``fills``
read "coefficients re-estimated on data to <day>", ``summary()`` and the report add a note, and the provenance
records it. The news is split with today's auxiliary models held, so the change their re-estimation makes is in
``parameters``; ``auxiliary`` is that part of it (today's auxiliary models less those re-estimated on the previous
day's data, both with today's other parameters on that day's data as known then). The nowcasts are unchanged.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ._api import api
from .errors import PyMetrixError, SpecificationError
from .output import Table
from ._maturity import maturity

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["NowcastRefresh", "NowcastRefreshError", "main", "nowcast_refresh"]

STORE_COLUMNS = ["run", "day", "model", "variable", "quarter", "nowcast", "se", "lower", "upper", "level", "previous", "previous day",
                 "change", "news", "revisions", "other", "news order", "parameters", "residual", "policy", "parameter fingerprint",
                 "transformation fingerprint", "fills", "weights", "auxiliary refit", "auxiliary"]
FILL_COLUMNS = ["run", "day", "model", "variable", "quarter", "series", "period", "value", "how", "reason", "counted as news"]
COMBINED = "combined"  # the model name of the row that combines the models with approved weights
NEWS_COLUMNS = ["run", "day", "model", "variable", "quarter", "period", "series", "release", "observed", "expected", "news", "weight",
                "impact"]
SHAPLEY_COLUMNS = ["run", "day", "model", "variable", "quarter", "player", "kind", "released", "figures", "series", "shapley", "ordered", "se"]
IN_ORDER = "as released"  # the store's news order when the news is figure by figure in the order published
ALL_AT_ONCE = "all at once (a factor model's Kalman filter)"  # a factor model's news, which has no order


class NowcastRefreshError(SpecificationError):  # so a PyMetrixError and a ValueError, as before
    """A refresh that cannot run as specified (an unreadable specification, a model of an unknown type).

    ``code`` says which kind, for code that handles some: "weights" (approved weights that do not match the models or
    do not sum to one), "transformations" (a frozen model estimated on series transformed otherwise than the day's),
    "fills" (fill models that cannot be held), "specification" (anything else)."""

    def __init__(self, message: str = "", *, code: str = "specification") -> None:
        super().__init__(message)
        self.code = code


# -- the specification ------------------------------------------------------------------------------------------------


def _load_spec(spec: Any) -> tuple[dict[str, Any], Path]:
    if isinstance(spec, Mapping):
        return dict(spec), Path.cwd()
    path = Path(spec).expanduser()
    if not path.exists():
        raise NowcastRefreshError(f"no nowcast specification at {path}")
    text = path.read_text(encoding="utf-8")
    try:
        if path.suffix.lower() == ".json":
            loaded = json.loads(text)
        else:
            import tomllib

            loaded = tomllib.loads(text)
    except (ValueError, json.JSONDecodeError) as exc:
        raise NowcastRefreshError(f"{path} is not a valid {'JSON' if path.suffix.lower() == '.json' else 'TOML'} file: {exc}") from None
    return loaded, path.parent


def _resolve(where: Path, value: str) -> str:
    """A file named relative to the specification's folder; an address (``fred://``) as it is."""
    if "://" in value:
        return value
    path = Path(value).expanduser()
    return str(path if path.is_absolute() else where / path)


def _read(part: Mapping[str, Any], where: Path, what: str) -> Dataset:
    from .data import Dataset

    if "example" in part:
        data = Dataset.example(str(part["example"]))
    elif "source" in part:
        sources = part["source"] if isinstance(part["source"], (list, tuple)) else [part["source"]]
        parts = [Dataset.read(_resolve(where, str(s))) for s in sources]
        data = parts[0]
        for more in parts[1:]:
            frame = pd.concat([data.frame, more.frame], axis=1)
            data = Dataset.from_frame(frame, variables={**data.variables, **more.variables})
    else:
        raise NowcastRefreshError(f"the {what} data need a source (a Dataset.read address or file) or an example")
    lags = dict(part.get("release_lags") or {})
    if lags:
        unknown = [n for n in lags if n not in data.names]
        if unknown:
            raise NowcastRefreshError(f"release_lags name {', '.join(unknown)}, not in the {what} data ({', '.join(data.names)})")
        variables = {n: replace(v, release_lag=int(lags[n])) if n in lags else v for n, v in data.variables.items()}
        data = Dataset(data.frame, data.axes, variables, data.flags, data.meta)
    if part.get("tcodes"):
        from .tcodes import apply_tcodes

        data = apply_tcodes(data, dict(part["tcodes"]))
    if part.get("derive"):
        data = data.derive(**{str(k): str(v) for k, v in dict(part["derive"]).items()})
    return data


_TYPES = ("DynamicFactor", "Bridge", "MIDAS")


def _model(settings: Mapping[str, Any]) -> tuple[str, Any]:
    from .midas import MIDAS
    from .nowcast import Bridge, DynamicFactor

    settings = dict(settings)
    kind = str(settings.pop("type", "DynamicFactor"))
    name = str(settings.pop("name", kind))
    cls = {"DynamicFactor": DynamicFactor, "Bridge": Bridge, "MIDAS": MIDAS}.get(kind)
    if cls is None:
        raise NowcastRefreshError(f"a model's type is one of {', '.join(_TYPES)}, not {kind!r}")
    try:
        return name, cls(**settings)
    except TypeError as exc:
        raise NowcastRefreshError(f"{name}: {exc}") from None


# -- the store --------------------------------------------------------------------------------------------------------


def _news_path(store: Path, what: str = "news") -> Path:
    return store.with_name(f"{store.stem}_{what}{'.parquet' if store.suffix.lower() == '.parquet' else '.csv'}")


def _read_store(path: Path, columns: Sequence[str]) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=list(columns))
    frame = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path, dtype={"quarter": str, "day": str, "period": str})
    return frame


def _write_store(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    if path.suffix.lower() == ".parquet":
        frame.to_parquet(tmp, index=False)
    else:
        frame.to_csv(tmp, index=False)
    tmp.replace(path)  # never a half-written store


# -- one model --------------------------------------------------------------------------------------------------------


def _density(fitted: Any, low: Dataset, high: Dataset, variable: str, level: float) -> Any:
    from .nowcast import FittedDynamicFactor

    if isinstance(fitted, FittedDynamicFactor):
        return fitted.nowcast_density(variable, coverage=level)
    return fitted.nowcast_density(low, high, coverage=level)


def _news_since(fitted: Any, low: Dataset, high: Dataset, since: pd.Timestamp, variable: str, quarter: str, known: Any,
                calendar: Any, shapley: Any = False, draws: int | None = None, seed: int | None = 0,
                fill: Any = None) -> tuple[pd.DataFrame, float, float, pd.DataFrame | None, str, float] | None:
    """The news between the data as known on ``since`` and now, with today's parameters: the figures' rows, their total
    impact, the impact of revisions, and (``shapley``) the order-free split with how it was found. A factor model's
    from its Kalman filter; a bridge equation's or MIDAS model's by adding the figures one at a time in the order they
    were published (``FittedBridge.news``), or order-free, the totals then the Shapley values'. Last, the nowcast with
    today's parameters on the data as known on ``since`` (the news's starting point). None for others. ``fill``: a
    MIDAS model's news fill held (``FittedMIDAS._news``)."""
    from .midas import FittedMIDAS
    from .nowcast import FittedBridge, FittedDynamicFactor

    lo_then, hi_then = known(low, since), known(high, since)
    if isinstance(fitted, FittedDynamicFactor):
        then = fitted.update(lo_then, hi_then)
        now = fitted.update(low, high)
        news = now.news(then, variable, quarter)
        rows = news.details.copy()
        release = calendar.for_data(high).for_data(low) if calendar is not None else None
        rows["release"] = [release.release_of(s) if release is not None else s for s in rows["series"]]
    elif isinstance(fitted, (FittedBridge, FittedMIDAS)):
        try:
            more = {"shapley": shapley, "draws": draws, "seed": seed} if shapley else {}
            news = fitted._news(low, high, lo_then, hi_then, period=quarter, calendar=calendar, fill=fill, **more) \
                if fill is not None else fitted.news(low, high, lo_then, hi_then, period=quarter, calendar=calendar, **more)
        except SpecificationError:  # a quarter already published (MIDAS gives its fitted value too): nothing to explain
            return None
        rows = news.details.copy()
    else:
        return None
    impact = float(rows["impact"].sum()) if news.available else np.nan  # missing when the breakdown is unavailable
    revisions = float(news.revisions) if news.available else np.nan
    start = float(news.before) if news.available else np.nan
    free = getattr(news, "shapley", None)
    if free is not None:  # order-free: the totals are the Shapley values' (the same change, split without an order)
        revision = free["kind"] == "revision"
        if news.available:
            impact, revisions = float(free.loc[~revision, "shapley"].sum()), float(free.loc[revision, "shapley"].sum())
        return rows, impact, revisions, free, f"order-free (Shapley values, {news.shapley_method})", start
    return rows, impact, revisions, None, ALL_AT_ONCE if isinstance(fitted, FittedDynamicFactor) else IN_ORDER, start


@dataclass(frozen=True, eq=False)
class NowcastRefresh:
    """One refresh: ``rows`` (the day's nowcasts, as added to the store), ``news`` (the figures behind the change since
    the previous refresh), ``history`` (the store after the refresh), and where the store and report are."""

    day: str
    rows: pd.DataFrame
    news: pd.DataFrame
    history: pd.DataFrame
    store: str
    report: str = ""
    provenance: Any = None
    shapley: pd.DataFrame | None = None  # the order-free split of the news (asked for), by model and quarter
    fills: pd.DataFrame | None = None  # the indicator months each model filled in (not yet published), with how and why

    def summary(self) -> Table:
        frame = self.rows.set_index("model")[["variable", "quarter", "nowcast", "se", "lower", "upper", "previous", "change", "news",
                                              "revisions", "other"]]
        notes = [f"Nowcasts on {self.day}, added to {self.store}" + (f"; report {self.report}" if self.report else ""),
                 "change: since the store's previous nowcast of the quarter = news + revisions + other; other = parameters "
                 "(re-estimation: today's parameters on the previous day's data, less the stored nowcast, auxiliary "
                 "refits included) + residual",
                 "lower, upper: normal bands, the nowcast plus and minus the normal quantile times se"]
        orders = [str(o) for o in dict.fromkeys(self.rows.get("news order", pd.Series(dtype=str)).dropna()) if str(o)]
        if orders:
            notes.append("News: " + "; ".join(orders))
        notes += self._auxiliary_notes()
        return Table.from_frame(frame, title=f"Nowcast refresh: {self.day}", notes=notes)

    def _auxiliary_notes(self) -> list[str]:
        """What the refresh re-estimated besides the models' parameters (an auxiliary refit), and its effect, by model."""
        if "auxiliary refit" not in self.rows:
            return []
        refit = self.rows[(self.rows["auxiliary refit"].fillna("none") != "none") & (self.rows["model"] != COMBINED)]
        notes = []
        for model, rows in refit.groupby("model", sort=False):
            effect = "; ".join(f"{r.quarter} {r.auxiliary:+.4g}" for r in rows.itertuples(index=False) if pd.notna(r.auxiliary))
            notes.append(f"Auxiliary refit ({model}): {rows['auxiliary refit'].iloc[0]} re-estimated on data to {self.day}; its effect "
                         "is booked under parameters, not news" + (f": {effect}" if effect else " (no previous refresh to compare with)"))
        return notes

    def fills_table(self) -> Table:
        """The indicator months each nowcast filled in because they were not yet published on the day, with how each
        was made; none of them is counted as news."""
        frame = (self.fills if self.fills is not None else pd.DataFrame(columns=FILL_COLUMNS)).drop(columns=["run"], errors="ignore")
        return Table.from_frame(frame.set_index("series") if len(frame) else frame, title="Months filled in, not yet published",
                                notes=["a factor model's missing months are its Kalman filter's estimates (no value here); a MIDAS "
                                       "model reads only the months published"])

    def news_table(self) -> Table:
        frame = self.news.drop(columns=["run"], errors="ignore")
        return Table.from_frame(frame.set_index("series") if len(frame) else frame, title="News since the previous refresh",
                                notes=["impact: each figure's, added in the order published"])

    def shapley_table(self) -> Table:
        """The order-free split of the news since the previous refresh (asked for with ``shapley``): each release's (or
        figure's) and each revised series' Shapley value, beside its impact in the order published."""
        if self.shapley is None or not len(self.shapley):
            raise SpecificationError("no order-free split: ask for it with shapley = true in the specification (bridge equations and MIDAS)")
        frame = self.shapley.drop(columns=["run"], errors="ignore")
        return Table.from_frame(frame.set_index("player"), title="Order-free news since the previous refresh",
                                notes=["shapley: the impact averaged over every order the releases and revisions could have come in; "
                                       "ordered: in the order published"])

    def plot(self) -> Any:
        """Each model's nowcasts of the latest quarter in the store, refresh by refresh."""
        from .figures import Figure, Line, Panel

        layers = []
        for (model, quarter), g in self.history.groupby(["model", "quarter"], sort=False):
            if str(quarter) not in set(self.rows["quarter"].astype(str)):
                continue
            days = pd.PeriodIndex(pd.to_datetime(g["day"]), freq="D")
            layers.append(Line(pd.Series(g["nowcast"].to_numpy(float), index=days), f"{model} {quarter}", step=True))
        return Figure((Panel(tuple(layers), ylabel=str(self.rows["variable"].iloc[0]) if len(self.rows) else ""),),
                      title="Nowcasts by refresh")

    def __repr__(self) -> str:
        return f"<NowcastRefresh {self.day}: {len(self.rows)} nowcast(s), {len(self.news)} new figure(s)>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


def _report(path: Path, result: NowcastRefresh) -> None:
    lines = [f"# Nowcast, {result.day}", ""]
    lines += ["| model | variable | quarter | nowcast | band | change | news | revisions | other |", "|---|---|---|---|---|---|---|---|---|"]
    for r in result.rows.itertuples(index=False):
        band = f"{r.lower:.2f} to {r.upper:.2f} ({100 * r.level:g}%)"
        change = "" if pd.isna(r.change) else f"{r.change:+.2f}"
        parts = ["" if pd.isna(v) else f"{v:+.2f}" for v in (r.news, r.revisions, r.other)]
        lines.append(f"| {r.model} | {r.variable} | {r.quarter} | {r.nowcast:.2f} | {band} | {change} | {' | '.join(parts)} |")
    lines += ["", "Bands: normal, the nowcast plus and minus the normal quantile times its standard error (each model's "
              "nowcast_density)."]
    if len(result.news):
        lines += ["", "## News since the previous refresh", "", "| model | release | series | period | observed | expected | impact |",
                  "|---|---|---|---|---|---|---|"]
        for r in result.news.itertuples(index=False):
            lines.append(f"| {r.model} | {r.release} | {r.series} | {r.period} | {r.observed:.3g} | {r.expected:.3g} | {r.impact:+.3f} |")
    if result.shapley is not None and len(result.shapley):
        lines += ["", "## Order-free news (Shapley values)", "", "| model | quarter | release or revisions | figures | shapley | in the order published |",
                  "|---|---|---|---|---|---|"]
        for r in result.shapley.itertuples(index=False):
            lines.append(f"| {r.model} | {r.quarter} | {r.player} | {r.figures} | {r.shapley:+.3f} | {r.ordered:+.3f} |")
    orders = [str(o) for o in dict.fromkeys(result.rows["news order"].dropna()) if str(o)] if "news order" in result.rows else []
    if orders:
        lines += ["", "News: " + "; ".join(orders) + "."]
    lines += [f"{note}." for note in result._auxiliary_notes()]
    lines += ["", "## The record", "", "| day | model | quarter | nowcast | se |", "|---|---|---|---|---|"]
    for r in result.history.tail(20).itertuples(index=False):
        lines.append(f"| {r.day} | {r.model} | {r.quarter} | {float(r.nowcast):.2f} | {float(r.se):.2f} |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _transformations(settings: Mapping[str, Any]) -> dict[str, Any]:
    """How the data are transformed before the models see them (each frequency's tcodes and derived series)."""
    out = {}
    for part in ("quarterly", "monthly"):
        given = settings.get(part) or {}
        steps = {k: given[k] for k in ("tcodes", "derive") if given.get(k)}
        if steps:
            out[part] = json.loads(json.dumps(steps, sort_keys=True, default=str))
    return out


def _held(name: str, model: Any, given: Any) -> Any:
    """``given``, a fitted model whose parameters a frozen refresh holds, checked against the specification's ``model``."""
    if given is None:
        raise NowcastRefreshError(f"{name}: update_policy 'frozen' holds a fitted model's parameters; give it: fitted={{{name!r}: fit}}")
    policies = tuple(getattr(type(given), "update_policies", ()))
    if "frozen" not in policies:
        raise NowcastRefreshError(f"{name}: a {type(given).__name__} cannot hold its parameters on newer data "
                                  f"(its update policies: {', '.join(policies) or 'none'})")
    if getattr(given, "spec", None) != model:
        raise NowcastRefreshError(f"{name}: the fitted model given is of another specification than the one named {name!r}: "
                                  "freeze a fit of the same specification")
    return given


def _model_series(fitted: Any, low: Dataset, high: Dataset) -> list[str]:
    """The series a fitted model reads: those its formula names, or its monthly and quarterly series."""
    from .midas import FittedMIDAS
    from .nowcast import FittedBridge, FittedDynamicFactor, _named

    if isinstance(fitted, FittedBridge):
        return [*_named(fitted.spec.formula, low.names), *fitted.spec._indicators(high)]
    if isinstance(fitted, FittedDynamicFactor):
        return [*fitted.spec.monthly, *fitted.spec.quarterly]
    if isinstance(fitted, FittedMIDAS):
        target, names, _ = fitted.spec._parts()
        return [target, *names]
    return []


def _check_transformations(name: str, given: Any, today: Mapping[str, str]) -> None:
    """Refuse a frozen model estimated on series transformed otherwise than the day's data (when the fit recorded how)."""
    recorded = getattr(given, "transformations", None)
    if recorded is None:
        return
    differ = sorted(n for n in set(recorded) | set(today) if recorded.get(n) != today.get(n))
    if differ:
        detail = "; ".join(f"{n}: fitted on {recorded.get(n, 'absent')!r}, today {today.get(n, 'absent')!r}" for n in differ)
        raise NowcastRefreshError(f"{name}: the frozen model was estimated on series transformed otherwise than today's data ({detail}); "
                                  "transform the data as when it was fitted, or refit", code="transformations")


def _fills(fitted: Any, low: Dataset, high: Dataset, quarter: str) -> pd.DataFrame:
    """The indicator months the nowcast of ``quarter`` fills in, not yet published: series, period, value, how."""
    from .nowcast import FittedBridge, FittedDynamicFactor

    columns = ["series", "period", "value", "how"]
    if isinstance(fitted, FittedBridge):
        try:
            return fitted.fill_cells(low, high, through=quarter)
        except SpecificationError:
            return pd.DataFrame(columns=columns)
    if isinstance(fitted, FittedDynamicFactor):
        months = pd.period_range(pd.Period(quarter).asfreq("M", "s"), pd.Period(quarter).asfreq("M", "e"), freq="M")
        frame = high.frame.reindex(months)
        rows = [{"series": n, "period": str(p), "value": np.nan, "how": "Kalman filter estimate (the factor model's state)"}
                for n in fitted.spec.monthly if n in frame for p in months if pd.isna(frame.at[p, n])]
        return pd.DataFrame(rows, columns=columns)
    return pd.DataFrame(columns=columns)  # MIDAS reads only the months published


def _auxiliary(fitted: Any, high: Dataset) -> tuple[Any, str, Any]:
    """What the day re-estimates besides ``fitted``'s parameters (an auxiliary refit), held as estimated on ``high``
    (the day's data) so the change it makes is booked under ``parameters``: the model to explain the change with, the
    refit's name ("" when none) and, for a MIDAS model, its news fill (a ``FillModel``)."""
    from .midas import FittedMIDAS
    from .nowcast import FillModel, FittedBridge

    if isinstance(fitted, FittedBridge) and not fitted.frozen and fitted.fill_model is not None:
        return replace(fitted, frozen=True), "bridge fills", None  # a refit: its fill models as estimated with it, today
    if isinstance(fitted, FittedMIDAS):
        _, names, _ = fitted.spec._parts()
        try:
            fill = FillModel.estimate(high, "ar", 2, [n for n in names if n in high.names and high.frame[n].notna().any()])
        except SpecificationError:
            return fitted, "", None
        return fitted, "MIDAS news fill", fill
    return fitted, "", None


def _then_point(fitted: Any, low: Dataset, high: Dataset, quarter: str, fill: Any = None) -> float:
    """``fitted``'s nowcast of ``quarter`` on these data as its news makes it (``_point``)."""
    from .midas import FittedMIDAS

    period = pd.Period(quarter)
    if isinstance(fitted, FittedMIDAS):
        return fitted._point(low, high, period, fill)[0]
    return fitted._point(low, high, period)[0]


def _fills_text(cells: pd.DataFrame, day: str) -> str:
    """The fill reasons of one row in a line: how, then the months so filled."""
    if not len(cells):
        return "none"
    parts = [f"{how} (not published by {day}): " + ", ".join(f"{r.series} {r.period}" for r in g.itertuples(index=False))
             for how, g in cells.groupby("how", sort=False)]
    return "; ".join(parts)


def _approved(weights: Any, named: Sequence[str]) -> dict[str, float] | None:
    """Approved combination weights, checked: one for each model, finite, non-negative and summing to one."""
    if weights is None:
        return None
    if not isinstance(weights, Mapping):
        raise NowcastRefreshError(f"weights are a mapping of model name to weight, not {weights!r}", code="weights")
    given = {str(k): v for k, v in weights.items()}
    unknown = [k for k in given if k not in named]
    missing = [n for n in named if n not in given]
    if unknown or missing:
        raise NowcastRefreshError("weights name each of the specification's models once ("
                                  + ", ".join(named) + ")" + (f"; not among them: {', '.join(unknown)}" if unknown else "")
                                  + (f"; no weight for {', '.join(missing)}" if missing else ""), code="weights")
    if COMBINED in named:
        raise NowcastRefreshError(f"a model is named {COMBINED!r}, the name of the combined row: rename it", code="weights")
    try:
        out = {n: float(given[n]) for n in named}
    except (TypeError, ValueError):
        raise NowcastRefreshError(f"weights are numbers, not {given!r}", code="weights") from None
    if any(not np.isfinite(w) or w < 0 for w in out.values()):
        raise NowcastRefreshError(f"weights are finite and non-negative, not {out!r}", code="weights")
    if abs(sum(out.values()) - 1.0) > 1e-9:
        raise NowcastRefreshError(f"approved weights sum to 1, not {sum(out.values()):.12g}: they are used as given, never "
                                  "rescaled", code="weights")
    return out


def _combined_rows(rows: Sequence[Mapping[str, Any]], weights: Mapping[str, float], history: pd.DataFrame, today: str,
                   level: float) -> list[dict[str, Any]]:
    """The rows combining today's models with the approved ``weights``, one per quarter every model nowcasts.

    The nowcast is the weighted sum of the models'; the standard error the weighted sum of theirs (an upper bound: the
    models' errors taken as perfectly correlated). The change since the stored combined nowcast splits as the models'
    changes do, each part the weighted sum of theirs, with the parameters part also holding the change made by the
    weights (today's weights on the models' previous nowcasts, less the stored combined nowcast: zero while they are
    held); ``auxiliary``, the weighted sum of the models' auxiliary refits, is part of it. So change = news + revisions + parameters + residual, the residual the weighted sum of the models'."""
    from scipy import stats

    from .nowcast import parameter_fingerprint, transformation_fingerprint

    z = float(stats.norm.ppf(0.5 + level / 2))
    by = {(r["model"], r["quarter"]): r for r in rows}
    quarters = [q for q in dict.fromkeys(r["quarter"] for r in rows) if all((m, q) in by for m in weights)]
    prints = parameter_fingerprint(pd.Series({f"weight {m}": w for m, w in weights.items()}))
    shown = json.dumps(weights, sort_keys=True)
    out = []
    for q in quarters:
        parts = {m: by[m, q] for m in weights}
        nowcast = sum(w * parts[m]["nowcast"] for m, w in weights.items())
        se = sum(w * parts[m]["se"] for m, w in weights.items())
        before = history[(history["model"] == COMBINED) & (history["quarter"].astype(str) == q) & (history["day"].astype(str) < today)] \
            if len(history) else history
        previous = float(before["nowcast"].iloc[-1]) if len(before) else np.nan
        previous_day = str(before["day"].iloc[-1]) if len(before) else ""
        news = revisions = other = parameters = residual = auxiliary = np.nan
        if previous_day:
            other = nowcast - previous
            same = all(str(p["previous day"]) == previous_day for p in parts.values())
            known = same and all(np.isfinite([p["news"], p["revisions"], p["parameters"]]).all() for p in parts.values())
            if known:
                news = sum(w * parts[m]["news"] for m, w in weights.items())
                revisions = sum(w * parts[m]["revisions"] for m, w in weights.items())
                reweighted = sum(w * parts[m]["previous"] for m, w in weights.items()) - previous
                parameters = sum(w * parts[m]["parameters"] for m, w in weights.items()) + reweighted
                auxiliary = sum(w * (parts[m]["auxiliary"] if np.isfinite(parts[m]["auxiliary"]) else 0.0) for m, w in weights.items())
                other = nowcast - previous - news - revisions
                residual = other - parameters
        record = {}
        for p in parts.values():
            record.update(json.loads(p.get("_transformations") or "{}"))
        out.append({"run": parts[next(iter(weights))]["run"], "day": today, "model": COMBINED, "variable": parts[next(iter(weights))]["variable"],
                    "quarter": q, "nowcast": nowcast, "se": se, "lower": nowcast - z * se, "upper": nowcast + z * se, "level": level,
                    "previous": previous, "previous day": previous_day, "change": nowcast - previous if previous_day else np.nan,
                    "news": news, "revisions": revisions, "other": other, "news order": "weighted sum of the models' news",
                    "parameters": parameters, "residual": residual, "policy": parts[next(iter(weights))]["policy"],
                    "parameter fingerprint": prints, "transformation fingerprint": transformation_fingerprint(record),
                    "fills": "as each model's", "weights": shown,
                    "auxiliary refit": "; ".join(f"{m}: {parts[m]['auxiliary refit']}" for m in weights
                                                 if parts[m]["auxiliary refit"] != "none") or "none",
                    "auxiliary": auxiliary})
    return out


@maturity("beta")
@api("pymetrix:nowcast_refresh")
def nowcast_refresh(spec: Any, store: Any, day: Any = None, report: Any = None, shapley: bool | str | None = None,
                    fitted: Mapping[str, Any] | None = None, update_policy: str | None = None, *,
                    weights: Mapping[str, float] | None = None) -> NowcastRefresh:
    """Read the data the specification ``spec`` names, keep what was known on ``day``, run each model and store the nowcasts.

    ``spec`` is a TOML or JSON file, or a dict; ``day`` defaults to today. Each quarter's nowcast, band and news is
    appended to ``store`` (CSV or Parquet); ``report``: a Markdown file to write. ``shapley``: order-free news (True or
    "release", "figure"), or False for the order published; None (the default) takes the specification's ``shapley``
    (false when absent). ``update_policy``: "refit" (re-estimate each model on the day's data) or "frozen" (hold the
    parameters of the fitted models given in ``fitted``, by model name); None (the default) takes the specification's
    ``update_policy`` ("refit" when absent).

    ``weights``: approved combination weights, one per model by name, summing to one (None: the specification's
    ``weights``; no combination when absent). A row named "combined" then holds their weighted nowcast, the weights
    the same at every refresh they are given, and its change split as the models' are. Under "frozen" a bridge equation's fill models are held with its
    parameters (``FittedBridge.update``); a refresh that re-estimates an auxiliary model (a bridge's fill under
    "refit", a MIDAS model's news fill) says so in the row's ``auxiliary refit`` and books its effect under
    ``parameters``, not news. Each row records its fill reasons and a fingerprint of how its series were
    transformed; a frozen model whose fit recorded other transformations is refused. See the module's documentation."""
    from ._version import __version__
    from .metadata import Provenance
    from .nowcast_backtest import _Known
    from .release_calendar import ReleaseCalendar

    settings, where = _load_spec(spec)
    variable = str(settings.get("variable") or "")
    if not variable:
        raise NowcastRefreshError("the specification names no variable (the quarterly series to nowcast)")
    level = float(settings.get("level", 0.9))
    order_free = settings.get("shapley", False) if shapley is None else shapley
    if order_free not in (False, None, True, "release", "figure"):
        raise NowcastRefreshError(f"shapley is false (news in the order published), true or \"release\" (order-free, by release) or "
                                  f"\"figure\" (order-free, by figure); not {order_free!r}")
    from .nowcast import UPDATE_POLICIES

    policy = str(update_policy if update_policy is not None else settings.get("update_policy", "refit"))
    if policy not in UPDATE_POLICIES:
        raise NowcastRefreshError(f"update_policy is {' or '.join(map(repr, UPDATE_POLICIES))}, not {policy!r}")
    held = dict(fitted or {})
    if held and policy != "frozen":
        raise NowcastRefreshError("fitted models are held only with update_policy='frozen'; under 'refit' each model is re-estimated")
    if "freeze_fills" in settings:  # never released: "frozen" holds a bridge equation's fill models itself
        raise NowcastRefreshError("freeze_fills is not a setting: update_policy='frozen' holds a bridge equation's fill models "
                                  "with its parameters, and 'refit' re-estimates them", code="fills")
    draws = int(settings["draws"]) if settings.get("draws") else None
    seed = int(settings.get("seed", 0))
    when = pd.Timestamp(str(day) if day is not None else datetime.now().date().isoformat()).normalize()
    low = _read(settings.get("quarterly") or {}, where, "quarterly")
    high = _read(settings.get("monthly") or {}, where, "monthly")
    if variable not in low.names:
        raise NowcastRefreshError(f"no series {variable!r} in the quarterly data ({', '.join(low.names)})")
    calendar = ReleaseCalendar.from_table(_resolve(where, str(settings["calendar"]))) if settings.get("calendar") else None
    at = _Known(None, calendar)  # series made from others are dated by the figures they use (release_days)
    known = lambda data, d: at(data, data, d)[0]  # noqa: E731 - one dataset as known on a day
    lo, hi = known(low, when), known(high, when)
    models = settings.get("models") or ([settings["model"]] if settings.get("model") else [])
    if not models:
        raise NowcastRefreshError("the specification has no model: a [model] table or [[models]]")
    named = [str(m.get("name", m.get("type", "DynamicFactor"))) for m in models]
    stray = [str(k) for k in held if k not in named]
    if stray:
        raise NowcastRefreshError(f"fitted names {', '.join(stray)}, not among the specification's models ({', '.join(named)})")
    approved = _approved(weights if weights is not None else settings.get("weights"), named)
    store_path = Path(store).expanduser()
    history = _read_store(store_path, STORE_COLUMNS)
    news_history = _read_store(_news_path(store_path), NEWS_COLUMNS)
    shapley_history = _read_store(_news_path(store_path, "shapley"), SHAPLEY_COLUMNS) if order_free else None
    run = datetime.now().isoformat(timespec="seconds")
    today = str(when.date())
    rows, news_rows, shapley_rows, fill_rows = [], [], [], []
    record: dict[str, Any] = {}
    from .nowcast import FittedBridge, transformation_fingerprint, transformations_of

    for entry in models:
        name, spec_ = _model(entry)
        if policy == "frozen":
            given = _held(name, spec_, held.get(name))
            transformed = transformations_of(_model_series(given, lo, hi), lo, hi)
            _check_transformations(name, given, transformed)
            try:
                fitted = given.update(lo, hi)
            except SpecificationError as exc:  # a bridge equation that kept no fill models to hold
                if not isinstance(given, FittedBridge):
                    raise
                raise NowcastRefreshError(f"{name}: {exc}", code="fills") from None
        else:
            fitted = spec_.fit(lo, hi)
            transformed = transformations_of(_model_series(fitted, lo, hi), lo, hi)
        prints = getattr(fitted, "parameter_fingerprint", "")
        transform_print = transformation_fingerprint(transformed)
        estimated = getattr(getattr(held.get(name), "provenance", None) if policy == "frozen" else getattr(fitted, "provenance", None),
                            "sample", None)
        # an auxiliary refit (a refit bridge's fill models, a MIDAS model's news fill): said in the rows and booked in
        # ``parameters`` by splitting the change with today's auxiliary models held (see ``_auxiliary``)
        explained, auxiliary_refit, news_fill = _auxiliary(fitted, hi)
        fills_how = ("held from the fit" if fitted.frozen else "re-estimated with the fit, on the day's data") if isinstance(fitted, FittedBridge) \
            else "none (the model reads the gaps itself)"
        record[name] = {"policy": policy, "parameter fingerprint": prints,
                        "estimated on": list(estimated) if estimated else None,
                        "transformations": transformed, "transformation fingerprint": transform_print,
                        "transformations checked": policy == "refit" or getattr(held.get(name), "transformations", None) is not None,
                        "fill models": fills_how,
                        "auxiliary refit": f"{auxiliary_refit} re-estimated on data to {today}, its effect booked under parameters "
                                           "(auxiliary)" if auxiliary_refit else "none",
                        **({"weight": approved[name]} if approved else {})}
        density = _density(fitted, lo, hi, variable, level)
        frame = density.to_frame()
        for quarter, r in frame.iterrows():
            q = str(quarter)
            before = history[(history["model"] == name) & (history["quarter"].astype(str) == q) & (history["day"].astype(str) < today)] \
                if len(history) else history
            previous = float(before["nowcast"].iloc[-1]) if len(before) else np.nan
            previous_day = str(before["day"].iloc[-1]) if len(before) else ""
            news = revisions = other = parameters = residual = np.nan
            auxiliary = np.nan if auxiliary_refit else 0.0
            order, split = "", False
            if previous_day:
                since = pd.Timestamp(previous_day)
                found = _news_since(explained, lo, hi, since, variable, q, known, calendar, order_free, draws, seed, news_fill)
                if found is not None:
                    split = True
                    details, news, revisions, free, order, start = found
                    other = float(r["forecast"]) - previous - news - revisions
                    parameters = start - previous
                    residual = other - parameters
                    if auxiliary_refit:  # today's auxiliary models against those re-estimated on the previous day's data
                        try:
                            auxiliary = start - _then_point(fitted, known(lo, since), known(hi, since), q)
                        except SpecificationError:
                            auxiliary = np.nan
                    for f in (free.itertuples(index=False) if free is not None else ()):
                        shapley_rows.append({"run": run, "day": today, "model": name, "variable": variable, "quarter": q, "player": f.player,
                                             "kind": f.kind, "released": f.released, "figures": f.figures, "series": f.series,
                                             "shapley": f.shapley, "ordered": f.ordered, "se": f.se})
                    for d in details.itertuples(index=False):
                        news_rows.append({"run": run, "day": today, "model": name, "variable": variable, "quarter": q, "period": d.period,
                                          "series": d.series, "release": d.release, "observed": d.observed, "expected": d.expected,
                                          "news": d.news, "weight": d.weight, "impact": d.impact})
                else:
                    other = float(r["forecast"]) - previous  # a model without news: new data and re-estimation together
            cells = _fills(fitted, lo, hi, q)
            if auxiliary_refit == "bridge fills" and len(cells):
                cells = cells.assign(how=cells["how"] + f", coefficients re-estimated on data to {today}")
            released = {(str(n["series"]), str(n["period"])) for n in news_rows if n["model"] == name and n["quarter"] == q and n["day"] == today}
            for c in cells.itertuples(index=False):
                fill_rows.append({"run": run, "day": today, "model": name, "variable": variable, "quarter": q, "series": c.series,
                                  "period": c.period, "value": c.value, "how": c.how, "reason": f"not published by {today}",
                                  "counted as news": (str(c.series), str(c.period)) in released})
            rows.append({"run": run, "day": today, "model": name, "variable": variable, "quarter": q, "nowcast": float(r["forecast"]),
                         "se": float(r["se"]), "lower": float(r["lower"]), "upper": float(r["upper"]), "level": level,
                         "previous": previous, "previous day": previous_day,
                         "change": float(r["forecast"]) - previous if previous_day else np.nan,
                         "news": news, "revisions": revisions, "other": other, "news order": order, "parameters": parameters,
                         "residual": residual, "policy": policy, "parameter fingerprint": prints,
                         "transformation fingerprint": transform_print, "weights": "", "fills": _fills_text(cells, today),
                         # a bridge's fill models enter its nowcast only through the months they fill
                         # a MIDAS model's news fill only where there is news; a bridge's fill only where it fills months
                         "auxiliary refit": auxiliary_refit if (len(cells) if auxiliary_refit == "bridge fills" else split and auxiliary_refit)
                         else "none",
                         "auxiliary": auxiliary,
                         "_transformations": json.dumps(transformed)})
    if approved:
        rows += _combined_rows(rows, approved, history, today, level)
    new = pd.DataFrame(rows, columns=STORE_COLUMNS)
    new_news = pd.DataFrame(news_rows, columns=NEWS_COLUMNS)
    names = set(new["model"])
    keep = history[~((history["day"].astype(str) == today) & history["model"].isin(names))] if len(history) else history
    history = pd.concat([keep, new], ignore_index=True) if len(keep) else new.copy()
    history = history.sort_values(["day", "model", "quarter"], kind="stable").reset_index(drop=True)
    _write_store(history, store_path)
    keep_news = news_history[~((news_history["day"].astype(str) == today) & news_history["model"].isin(names))] if len(news_history) else news_history
    all_news = pd.concat([keep_news, new_news], ignore_index=True) if len(keep_news) else new_news.copy()
    _write_store(all_news, _news_path(store_path))
    new_fills = pd.DataFrame(fill_rows, columns=FILL_COLUMNS)
    fills_path = _news_path(store_path, "fills")
    fills_history = _read_store(fills_path, FILL_COLUMNS)
    keep_fills = fills_history[~((fills_history["day"].astype(str) == today) & fills_history["model"].isin(names))] \
        if len(fills_history) else fills_history
    _write_store(pd.concat([keep_fills, new_fills], ignore_index=True) if len(keep_fills) else new_fills.copy(), fills_path)
    new_shapley = None
    if shapley_history is not None:
        new_shapley = pd.DataFrame(shapley_rows, columns=SHAPLEY_COLUMNS)
        keep_shapley = shapley_history[~((shapley_history["day"].astype(str) == today) & shapley_history["model"].isin(names))] \
            if len(shapley_history) else shapley_history
        _write_store(pd.concat([keep_shapley, new_shapley], ignore_index=True) if len(keep_shapley) else new_shapley.copy(),
                     _news_path(store_path, "shapley"))
    prov = Provenance(
        data_vintages={n: d.variables[n].vintage for d in (low, high) for n in d.names if n in d.variables},
        spec={"specification": str(spec) if not isinstance(spec, Mapping) else "a dict", "variable": variable, "day": today,
              "models": [str(m.get("name", m.get("type", "DynamicFactor"))) for m in models], "store": str(store_path),
              **({"release calendar": str(settings["calendar"])} if settings.get("calendar") else {}),
              "update policy": f"{policy}: {UPDATE_POLICIES[policy]}", "parameters": record,
              "transformations": _transformations(settings),
              "transformation fingerprint": transformation_fingerprint(_transformations(settings)),
              "weights": dict(approved) if approved else None,
              "fill models": "held from each bridge equation's fit" if policy == "frozen" else "re-estimated with each bridge equation",
              "news order": (f"order-free (Shapley values of each {'figure' if order_free == 'figure' else 'release'} and each series' "
                             f"revisions; draws {draws or 'automatic'}, seed {seed})") if order_free else IN_ORDER},
        method={"type": "nowcast refresh: data as known on the day, each model " + ("re-estimated" if policy == "refit"
                                                                                      else "with its parameters held")},
        sample=(today, today), nobs=len(new), dropped=0, package_version=__version__)
    result = NowcastRefresh(today, new, new_news, history, str(store_path), str(report) if report else "", prov, new_shapley, new_fills)
    if report:
        _report(Path(report).expanduser(), result)
    return result


# -- the command line -------------------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """``pymetrix-nowcast refresh SPEC --store FILE [--report FILE] [--day YYYY-MM-DD]``: exit 0 when the refresh ran,
    1 when a model failed, 2 when the specification cannot be read."""
    parser = argparse.ArgumentParser(prog="pymetrix-nowcast", description="Refresh nowcasts from the latest data (for cron or CI).")
    sub = parser.add_subparsers(dest="command", required=True)
    refresh = sub.add_parser("refresh", help="read the data, run the models, add the day's nowcasts to the store")
    refresh.add_argument("spec", help="the nowcast specification (TOML or JSON)")
    refresh.add_argument("--store", required=True, help="the store of nowcasts (CSV, or .parquet)")
    refresh.add_argument("--report", default=None, help="a Markdown report to write")
    refresh.add_argument("--day", default=None, help="the day of the nowcast (default today): the data as known then")
    refresh.add_argument("--shapley", nargs="?", const="release", default=None, choices=["release", "figure", "none"],
                         help="order-free news (Shapley values) by release (the default when given) or figure; none: in the "
                              "order published (default: the specification's shapley)")
    args = parser.parse_args(list(argv) if argv is not None else None)
    order = None if args.shapley is None else (False if args.shapley == "none" else args.shapley)
    try:
        result = nowcast_refresh(args.spec, args.store, day=args.day, report=args.report, shapley=order)
    except (NowcastRefreshError, SpecificationError) as exc:
        print(f"pymetrix-nowcast: {exc}", file=sys.stderr)
        return 2
    except (PyMetrixError, ValueError, ConnectionError) as exc:
        print(f"pymetrix-nowcast: the refresh failed: {exc}", file=sys.stderr)
        return 1
    for r in result.rows.to_dict("records"):
        change = "" if pd.isna(r["change"]) else f", change {r['change']:+.3f} since {r['previous day']}"
        print(f"{result.day} {r['model']} {r['variable']} {r['quarter']}: {r['nowcast']:.3f} ({r['lower']:.3f} to {r['upper']:.3f}){change}")
    print(f"stored in {result.store}" + (f"; report {result.report}" if result.report else ""))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
