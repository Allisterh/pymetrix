"""Compiling quarterly national accounts: a ``QNARound`` (what to do with each aggregate) and ``compile_qna``, which
benchmarks, deflates, chain-links and aggregates, returning a ``QNAResult``.

    from pymetrix_official_stats import QNAAggregate, QNARound, compile_qna
    round = QNARound([QNAAggregate("consumption", indicator="retail_sales", deflator="cpi", seasonal="stl"),
                      QNAAggregate("investment", indicator="construction", deflator="ppi_capital", seasonal="stl"),
                      QNAAggregate("imports", indicator="customs_imports", deflator="import_prices", sign=-1)],
                     aggregation="GDP")
    qna = compile_qna(round, annual, indicators, deflators, release="2026-03-15")   # recorded: officialstats:compile_qna
    qna.volume                      # chain-linked volumes (reference year = its current-price value)
    qna.contributions("GDP")        # contributions to the quarter-on-quarter change, adding up to it
    qna.discrepancy                 # the chain-linked components less their total: they do not add up

The steps follow the IMF *Quarterly National Accounts Manual* (2017 edition), reimplemented from the document; the
numerical work is pymetrix's own (``TemporalDisaggregation``, ``chain_link``, ``contributions_to_growth`` and
``Dataset.seasonal_adjust``), composed here rather than reimplemented:

1. **Benchmarking** (chapter 6): each aggregate's quarterly indicator (a value indicator, or a volume indicator times
   its deflator) is benchmarked to the aggregate's annual current-price values by ``TemporalDisaggregation`` with the
   aggregate's ``method`` (proportional Denton by default, Example 6.2); quarters after the last annual value are
   extrapolated by the method (Denton carries the last quarter's benchmark-to-indicator ratio forward). ``"none"``
   takes the indicator as the quarterly current-price value as it is.
   **Reconciliation** (chapter 6, paragraphs 6.88-6.102), when the round says (``reconcile``) and ``compile_qna`` is
   given ``controls``, independent quarterly current-price estimates of totals (a column named after each total): the
   components of each such total are made to add up to it every quarter while keeping their annual benchmarks.
   ``"two-step"`` (Examples 6.7 and 6.8): each component benchmarked by its own method, then the benchmarked values
   balanced by relative least squares, min sum ((R - B) / B)^2 (equation 22; core's ``reconcile(method="relative")``),
   so every value moves by about the same percentage. ``"denton"`` (Example 6.6): the components' indicators
   benchmarked and reconciled in one step by the multivariate proportional Denton method (equations 17-19; core's
   ``reconcile(method="denton")``); its indicators must be on the scale of the current-price values (preliminary
   estimates, as in the example), since the criterion weighs each component by its indicator's level. Reconciliation
   runs at current prices, before deflation: volumes, totals and seasonal adjustment follow from the reconciled values.
2. **Deflation** (chapter 8): the deflator is a price index. With ``deflators="index"`` it is any continuous price
   index (only its changes matter); with ``deflators="previous-year"`` each year's quarters are given with the
   previous year's average = 100, as the Manual's Example 8.2 (column 2) gives them, and the plugin chains them into
   one index (each year's average is the year's current-price value over its deflated value: the unit value).
3. **Chain-linking** (chapter 8): the aggregates and their totals are annually chain-linked Laspeyres-type volumes,
   linked by the annual overlap (Example 8.6; the quarters of a year then add up to the year's annual chain-linked
   volume) or the one-quarter overlap (Example 8.7), and expressed in the reference year's currency (its annual
   volume equals its current-price value). Chain-linked components do not add up to their chain-linked total except in
   the reference year and the year after: ``discrepancy`` is the components' sum less the total, as Example 8.6's last
   column prints it.
4. **Aggregation:** each aggregate adds into the totals it names (``aggregation``), with its ``sign`` (imports
   subtract); a total's current-price value is the signed sum, its volume is chain-linked from the components, and its
   deflator is implicit (current price over volume, times 100).
5. **Seasonal adjustment** (chapter 7; Eurostat's ESS guidelines 2024, sections 5.4-5.6), when an aggregate names a
   method: each such aggregate's current-price value is adjusted, then deflated and chain-linked as the unadjusted ones
   are (an aggregate without a method enters as it is). A total is adjusted **indirectly** (the sum of its adjusted
   components, chain-linked) and **directly** (the total itself adjusted), and ``residual_seasonality()`` tests each
   for seasonality left in its quarter-on-quarter changes, as the guidelines ask for an indirectly adjusted total.

**Flash estimates** (chapter 10): ``compile_qna(..., flash=True)`` marks the round as a flash estimate and lets an
indicator stop before the round's last quarter: its missing quarters are extrapolated at the indicator's average
quarter-on-quarter growth over the four quarters before (counted in ``flash_filled``). Compare a flash with the later
rounds with ``qna_revisions``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
import pandas as pd
from pymetrix.errors import DataError, NotFoundError, SpecificationError
from pymetrix.extension import api

LABEL = "PyMetrix's implementation of the IMF QNA Manual's (2017) methods; not an IMF product"

# TemporalDisaggregation's methods (cholette-dagum since pymetrix 0.1.0a26; the plugin needs 0.1.0a31), and "none":
# the indicator taken as the quarterly value
BENCHMARKING = ("denton", "denton-additive", "cholette-dagum", "chow-lin", "chow-lin-minrss", "fernandez", "litterman",
                "litterman-minrss", "none")
CHAIN_LINKING = ("annual-overlap", "one-quarter-overlap")
DEFLATOR_BASES = ("index", "previous-year")
TOTALS_ADJUSTMENT = ("both", "direct", "indirect")
RECONCILIATION = ("none", "two-step", "denton")
_CORE_CHAIN = {"annual-overlap": "annual-overlap", "one-quarter-overlap": "one-period-overlap"}
_NAME = re.compile(r"^[^\s:;=,]+$")


def _version() -> str:
    from ._version import __version__

    return __version__


# -- the specification ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class QNAAggregate:
    """One aggregate of a quarterly national accounts round (household consumption, exports...): where its quarterly
    indicator, annual benchmark and deflator are, how it is benchmarked and seasonally adjusted, and the totals it adds
    into.

    ``name``: the aggregate. ``indicator``, ``annual``, ``deflator``: its columns in the indicators, the annual data and
    the deflators (each its ``name`` when empty). ``method``: the benchmarking (``BENCHMARKING``: proportional Denton by
    default, Example 6.2; ``cholette-dagum``, Example 6.3, proportional with an AR(1) error, rho 0.84 quarterly). ``kind``: ``value`` (the indicator moves like the current-price value) or ``volume`` (it moves like the
    volume: it is multiplied by the deflator before benchmarking). ``seasonal``: a seasonal-adjustment method (``stl``,
    ``classical``; ``x13`` and ``tramoseats`` with pymetrix-seasonal), or empty for none. ``aggregation``: the totals it
    adds into. ``sign``: 1, or -1 for an aggregate that is subtracted (imports)."""

    name: str
    indicator: str = ""
    annual: str = ""
    deflator: str = ""
    method: str = "denton"
    kind: Literal["value", "volume"] = "value"
    seasonal: str = ""
    aggregation: tuple[str, ...] = ("total",)
    sign: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _NAME.match(self.name):
            raise SpecificationError(f"an aggregate's name is one word without spaces, colons or equals signs, not {self.name!r}")
        if self.method not in BENCHMARKING:
            raise SpecificationError(f"{self.name}: the benchmarking method is one of {', '.join(BENCHMARKING)}, not {self.method!r}")
        if self.kind not in ("value", "volume"):
            raise SpecificationError(f"{self.name}: the indicator's kind is value or volume, not {self.kind!r}")
        if self.sign not in (1, -1):
            raise SpecificationError(f"{self.name}: the sign is 1 or -1 (subtracted, as imports are), not {self.sign!r}")
        totals = (self.aggregation,) if isinstance(self.aggregation, str) else tuple(self.aggregation)
        if not totals or not all(isinstance(t, str) and _NAME.match(t) for t in totals):
            raise SpecificationError(f"{self.name}: name the totals it adds into, each one word (e.g. GDP)")
        object.__setattr__(self, "aggregation", totals)
        object.__setattr__(self, "seasonal", (self.seasonal or "").strip())

    @property
    def indicator_column(self) -> str:
        return self.indicator or self.name

    @property
    def annual_column(self) -> str:
        return self.annual or self.name

    @property
    def deflator_column(self) -> str:
        return self.deflator or self.name

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "indicator": self.indicator_column, "annual": self.annual_column,
                "deflator": self.deflator_column, "method": self.method, "kind": self.kind,
                "seasonal": self.seasonal or None, "aggregation": list(self.aggregation), "sign": self.sign}


@dataclass(frozen=True)
class QNARound:
    """What a quarterly national accounts round does: its aggregates (``QNAAggregate``), how volumes are chain-linked
    (``chain``: ``annual-overlap`` or ``one-quarter-overlap``) and to which ``reference`` year (the first complete year
    by default), what the deflators are (``deflators``: ``index``, a continuous price index; or ``previous-year``, each
    year's quarters on the previous year's average = 100), and how totals are seasonally adjusted when aggregates are
    (``totals``: ``both``, ``direct`` or ``indirect``; a direct adjustment uses ``total_seasonal``, by default the first
    adjusted aggregate's method). ``aggregation`` is the total for aggregates that name none. ``reconcile``: whether
    the components of a total are made to add up to an independent quarterly estimate of it (``compile_qna``'s
    ``controls``): ``none`` (the default), ``two-step`` (benchmark, then relative least-squares balancing; QNA Manual
    2017, Examples 6.7 and 6.8) or ``denton`` (multivariate proportional Denton, Example 6.6)."""

    aggregates: tuple[QNAAggregate, ...]
    chain: Literal["annual-overlap", "one-quarter-overlap"] = "annual-overlap"
    reference: int | None = None
    deflators: Literal["index", "previous-year"] = "index"
    totals: Literal["both", "direct", "indirect"] = "both"
    total_seasonal: str = ""
    name: str = ""
    reconcile: Literal["none", "two-step", "denton"] = "none"

    def __init__(self, aggregates: Sequence[QNAAggregate], chain: str = "annual-overlap", reference: Any = None,
                 deflators: str = "index", totals: str = "both", total_seasonal: str = "", name: str = "",
                 aggregation: str | Sequence[str] | None = None, reconcile: str = "none") -> None:
        items = tuple(aggregates)
        if not items or not all(isinstance(a, QNAAggregate) for a in items):
            raise SpecificationError("a QNA round has one or more aggregates (QNAAggregate)")
        if aggregation is not None:  # the round's total for the aggregates that name the default one
            given = (aggregation,) if isinstance(aggregation, str) else tuple(aggregation)
            items = tuple(replace(a, aggregation=given) if a.aggregation == ("total",) else a for a in items)
        names = [a.name for a in items]
        doubled = sorted({n for n in names if names.count(n) > 1})
        if doubled:
            raise SpecificationError(f"each aggregate once: {', '.join(doubled)} named twice")
        totals_named = {t for a in items for t in a.aggregation}
        clash = sorted(totals_named & set(names))
        if clash:
            raise SpecificationError(f"{', '.join(clash)} is both an aggregate and a total: give the total another name")
        if chain not in CHAIN_LINKING:
            raise SpecificationError(f"chain-linking is one of {', '.join(CHAIN_LINKING)}, not {chain!r}")
        if deflators not in DEFLATOR_BASES:
            raise SpecificationError(f"the deflators are index (a continuous price index) or previous-year (the "
                                     f"previous year's average = 100), not {deflators!r}")
        if totals not in TOTALS_ADJUSTMENT:
            raise SpecificationError(f"totals are adjusted {', '.join(TOTALS_ADJUSTMENT)}, not {totals!r}")
        reconcile = (reconcile or "none").strip()
        if reconcile not in RECONCILIATION:
            raise SpecificationError(f"reconciliation is {', '.join(RECONCILIATION)}, not {reconcile!r}")
        if deflators == "previous-year" and any(a.kind == "volume" for a in items):
            raise SpecificationError("a volume indicator is multiplied by its deflator, which needs a continuous price "
                                     "index: give the deflators as an index (deflators='index')")
        if reference is not None:
            try:
                reference = int(str(reference).strip())
            except ValueError as exc:
                raise SpecificationError(f"the reference year is a year, e.g. 2015, not {reference!r}") from exc
        object.__setattr__(self, "aggregates", items)
        object.__setattr__(self, "chain", chain)
        object.__setattr__(self, "reference", reference)
        object.__setattr__(self, "deflators", deflators)
        object.__setattr__(self, "totals", totals)
        object.__setattr__(self, "total_seasonal", (total_seasonal or "").strip())
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "reconcile", reconcile)

    @property
    def names(self) -> list[str]:
        return [a.name for a in self.aggregates]

    @property
    def total_names(self) -> list[str]:
        out: list[str] = []
        for a in self.aggregates:
            out += [t for t in a.aggregation if t not in out]
        return out

    def components(self, total: str) -> list[QNAAggregate]:
        return [a for a in self.aggregates if total in a.aggregation]

    def aggregate(self, name: str) -> QNAAggregate:
        for a in self.aggregates:
            if a.name == name:
                return a
        raise NotFoundError(f"{name!r} is not an aggregate of this round ({', '.join(self.names)})")

    @property
    def adjusted(self) -> bool:
        return any(a.seasonal for a in self.aggregates)

    def describe(self) -> dict[str, Any]:
        return {"name": self.name or None, "aggregates": [a.describe() for a in self.aggregates], "chain": self.chain,
                "reference": self.reference, "deflators": self.deflators,
                "totals_adjusted": self.totals if self.adjusted else None,
                "total_seasonal": self.total_seasonal or None,
                **({"reconcile": self.reconcile} if self.reconcile != "none" else {})}

    def table(self) -> pd.DataFrame:
        """The aggregates, a row each: indicator, annual column, deflator, benchmarking, kind, seasonal adjustment,
        totals and sign."""
        rows = [{"aggregate": a.name, "indicator": a.indicator_column, "annual": a.annual_column,
                 "deflator": a.deflator_column, "benchmarking": a.method, "indicator kind": a.kind,
                 "seasonal adjustment": a.seasonal or "none", "totals": ", ".join(a.aggregation),
                 "sign": "+" if a.sign > 0 else "-"} for a in self.aggregates]
        return pd.DataFrame(rows).set_index("aggregate")

    def summary(self) -> Any:
        from pymetrix.output import Table

        rows = [["aggregates", ", ".join(self.names)],
                ["totals", "; ".join(f"{t} = " + " ".join(("+ " if a.sign > 0 else "- ") + a.name
                                                         for a in self.components(t)).removeprefix("+ ")
                                     for t in self.total_names)],
                ["benchmarking", "; ".join(f"{m}: {n}" for m, n in pd.Series([a.method for a in self.aggregates])
                                           .value_counts().items())],
                ["deflators", {"index": "a continuous price index for each aggregate",
                               "previous-year": "each year's quarters on the previous year's average = 100"}[self.deflators]],
                ["chain-linking", {"annual-overlap": "annual overlap (QNA Manual 2017, Example 8.6)",
                                   "one-quarter-overlap": "one-quarter overlap (QNA Manual 2017, Example 8.7)"}[self.chain]],
                ["reference year", str(self.reference) if self.reference is not None else "the first complete year"],
                ["reconciliation", {"none": "none",
                                    "two-step": "two-step: benchmarked, then balanced to the control totals by relative "
                                                "least squares (QNA Manual 2017, Examples 6.7 and 6.8)",
                                    "denton": "multivariate proportional Denton to the control totals and the annual "
                                              "benchmarks (QNA Manual 2017, Example 6.6)"}[self.reconcile]]]
        if self.adjusted:
            rows.append(["seasonal adjustment", "; ".join(f"{a.name}: {a.seasonal}" for a in self.aggregates if a.seasonal)])
            rows.append(["totals adjusted", self.totals + (f" ({self.total_seasonal})" if self.total_seasonal else "")])
        else:
            rows.append(["seasonal adjustment", "none"])
        return Table(["value"], [[r[1]] for r in rows], index=[r[0] for r in rows], index_name="",
                     title=f"QNA round{': ' + self.name if self.name else ''}", notes=[LABEL + "."])

    @property
    def provenance(self) -> Any:
        """What the round says to do with each aggregate (a specification, no data)."""
        from pymetrix.metadata import Provenance

        return Provenance.from_inputs(self.describe(), {"type": "QNA round", "plugin": f"pymetrix-official-stats {_version()}",
                                                        "label": LABEL}, wraps="pymetrix_official_stats.QNARound")

    def __repr__(self) -> str:
        return (f"QNARound({len(self.aggregates)} aggregates, totals {', '.join(self.total_names)}, {self.chain}, "
                f"deflators={self.deflators})")


# -- inputs --------------------------------------------------------------------------------------------------------


def _frame(data: Any, what: str) -> pd.DataFrame:
    if isinstance(data, pd.Series):
        return data.to_frame()
    if isinstance(data, pd.DataFrame):
        return data.copy()
    frame = getattr(data, "frame", None)
    if isinstance(frame, pd.DataFrame):
        if isinstance(frame.index, pd.MultiIndex):
            raise DataError(f"the {what} have several units (an entity axis): give one country's series, a column each")
        return frame.copy()
    raise SpecificationError(f"the {what} are a dataset or DataFrame with a column per series, not {type(data).__name__}")


def _quarterly(data: Any, what: str) -> pd.DataFrame:
    frame = _frame(data, what)
    idx = frame.index
    try:
        idx = idx if isinstance(idx, pd.PeriodIndex) else pd.PeriodIndex([pd.Period(str(p), freq="Q") for p in idx])
    except (ValueError, TypeError) as exc:
        raise DataError(f"the {what} are quarterly: periods such as 2024Q1") from exc
    if not idx.freqstr.startswith("Q"):
        raise DataError(f"the {what} are quarterly, not {idx.freqstr}")
    if idx.has_duplicates:
        raise DataError(f"the {what} repeat a quarter")
    frame.index = idx.asfreq("Q")
    frame = frame.sort_index()
    full = pd.period_range(frame.index[0], frame.index[-1], freq="Q")
    return frame.reindex(full).apply(pd.to_numeric, errors="coerce")


def _annual(data: Any, what: str = "annual data") -> pd.DataFrame:
    frame = _frame(data, what)
    idx = frame.index
    try:
        if isinstance(idx, pd.PeriodIndex):
            if not idx.freqstr.startswith(("Y", "A")):
                raise DataError(f"the {what} are annual, not {idx.freqstr}")
            years = [p.year for p in idx]
        else:
            years = [int(str(p)[:4]) for p in idx]
    except (ValueError, TypeError) as exc:
        raise DataError(f"the {what} are annual: years such as 2024") from exc
    frame.index = pd.Index(years, name="year")
    if frame.index.has_duplicates:
        raise DataError(f"the {what} repeat a year")
    return frame.sort_index().apply(pd.to_numeric, errors="coerce")


def _column(frame: pd.DataFrame, name: str, what: str, aggregate: str) -> pd.Series:
    if name not in frame.columns:
        raise NotFoundError(f"{aggregate}: the {what} have no column {name!r} ({', '.join(map(str, frame.columns[:8]))}"
                            f"{'...' if len(frame.columns) > 8 else ''})")
    return frame[name].astype(float)


def _extend(x: pd.Series, last: pd.Period) -> tuple[pd.Series, int]:
    """``x`` extended to ``last`` at its average quarter-on-quarter growth over the four quarters before (a flash
    round's indicator that is not in yet): the series, and how many quarters were filled."""
    x = x.loc[:x.last_valid_index()]
    gap = (last - x.index[-1]).n if last > x.index[-1] else 0
    if not gap:
        return x, 0
    tail = x.dropna().iloc[-5:]
    if len(tail) < 5 or (tail <= 0).any():
        raise DataError(f"{x.name}: to extrapolate a missing quarter, the four quarters before need positive values")
    growth = (tail.iloc[-1] / tail.iloc[0]) ** 0.25
    more = pd.Series(tail.iloc[-1] * growth ** np.arange(1, gap + 1),
                     index=pd.period_range(x.index[-1] + 1, last, freq="Q"), name=x.name)
    return pd.concat([x, more]), gap


def _span(x: pd.Series, what: str) -> pd.Series:
    """``x`` from its first to its last value, refusing a gap inside."""
    first, last = x.first_valid_index(), x.last_valid_index()
    if first is None:
        raise DataError(f"{what} has no values")
    x = x.loc[first:last]
    if x.isna().any():
        raise DataError(f"{what} is missing {x.index[x.isna()][0]} inside its span: fill it first")
    return x


# -- the steps -----------------------------------------------------------------------------------------------------


def _benchmark(agg: QNAAggregate, x: pd.Series, annual: pd.Series) -> tuple[pd.Series, dict[str, Any]]:
    """Step 1: the indicator ``x`` benchmarked to the annual values (core's TemporalDisaggregation)."""
    if agg.method == "none":
        return x.rename(agg.name), {"method": "none (the indicator taken as the quarterly value)"}
    from pymetrix import Dataset, TemporalDisaggregation

    years = annual.dropna()
    span = set(x.index.year)
    years = years[[y in span for y in years.index]]
    if years.empty:
        raise DataError(f"{agg.name}: no annual value in the indicator's years ({x.index[0].year} to {x.index[-1].year})")
    low = Dataset.from_frame(pd.DataFrame({"y": years.to_numpy()}, index=pd.PeriodIndex([pd.Period(str(y), freq="Y") for y in years.index], name="time")))
    high = Dataset.from_frame(pd.DataFrame({"x": x.to_numpy()}, index=pd.PeriodIndex(x.index, name="time")))
    fit = TemporalDisaggregation("y ~ x", method=agg.method).fit(low, high)  # type: ignore[arg-type]
    series = pd.Series(np.asarray(fit.series, dtype=float), index=pd.PeriodIndex(fit.series.index).asfreq("Q"), name=agg.name)
    info = {"method": agg.method, "annual years": [int(years.index[0]), int(years.index[-1])],
            "largest gap to the annual values": float(fit.check)}
    if agg.method == "cholette-dagum":  # the Manual's defaults: proportional, the historical BI ratio as the bias
        info["rho"] = float(fit.rho)
        info["rho is"] = "fixed (the Manual's 0.84 for quarterly data), not estimated"
        info["bias (historical BI ratio)"] = float(fit.info["bias_value"])
    elif np.isfinite(getattr(fit, "rho", np.nan)) and agg.method not in ("denton", "denton-additive"):
        info["rho"] = float(fit.rho)
    return series.reindex(x.index), info


def _chained_prices(cp: pd.Series, index: pd.Series, name: str) -> pd.Series:
    """Deflators given on the previous year's average = 100 (QNA Manual 2017, Example 8.2, column 2), chained into one
    price index: each year's quarters are the previous year's average price times their index over 100, and a year's
    average price is its current-price value over its deflated value (the unit value). The first year has no previous
    year: its quarters are at its own average price (1)."""
    years = cp.index.year
    out = pd.Series(np.nan, index=cp.index, name=name)
    average = 1.0
    for k, y in enumerate(sorted(set(years))):
        rows = years == y
        given = index[rows]
        if k == 0 and given.isna().all():
            out[rows] = 1.0
        elif given.isna().any():
            raise DataError(f"{name}: the deflator is missing in {y} (on the previous year's average = 100)")
        else:
            out[rows] = average * given.to_numpy() / 100.0
        average = float(cp[rows].sum() / (cp[rows] / out[rows]).sum())
    return out


def _link(values: pd.DataFrame, prices: pd.DataFrame, chain: str, reference: int | None) -> pd.DataFrame:
    from pymetrix import chain_link

    return chain_link(values, prices, method=_CORE_CHAIN[chain], reference=reference)  # type: ignore[arg-type]


def _seasonal_method(name: str) -> Any:
    """A seasonal-adjustment method by name: through the extension API's ``seasonal_method`` (1.14), or on an older
    pymetrix the core classes ``STL`` and ``Classical`` (and pymetrix-seasonal's ``X13`` and ``TramoSeats``)."""
    import pymetrix.extension as ext

    build = getattr(ext, "seasonal_method", None)
    if build is not None:
        return build(name)
    import pymetrix

    key = {"stl": "STL", "classical": "Classical", "x13": "X13", "x-13": "X13", "tramoseats": "TramoSeats",
           "tramo-seats": "TramoSeats"}.get(name.lower().replace(" ", ""))
    cls = getattr(pymetrix, key, None) if key else None
    if cls is None:
        raise NotFoundError(f"no seasonal-adjustment method {name!r}: stl or classical (x13 and tramoseats with pymetrix-seasonal)")
    return cls()


def _adjust(series: pd.Series, method: str) -> pd.Series:
    """One quarterly series seasonally adjusted by ``Dataset.seasonal_adjust`` (a stable call)."""
    from pymetrix import Dataset

    s = _span(series, str(series.name))
    data = Dataset.from_frame(pd.DataFrame({"x": s.to_numpy()}, index=pd.PeriodIndex(s.index, name="time")))
    out = data.seasonal_adjust("x", _seasonal_method(method), derived=False).frame["x_sa"]
    return pd.Series(out.to_numpy(dtype=float), index=s.index, name=series.name).reindex(series.index)


def residual_seasonality(series: pd.Series) -> dict[str, float]:
    """A stable-seasonality F test on a quarterly series' quarter-on-quarter changes (log changes, in per cent, when
    the series is positive): the changes regressed on a constant and three quarter dummies, F for the dummies being
    zero. A small p-value means seasonality is left in the series."""
    from scipy import stats

    s = series.dropna()
    y = (100 * np.log(s).diff() if (s > 0).all() else s.diff()).dropna()
    n = len(y)
    if n < 8:
        return {"F": np.nan, "p-value": np.nan, "quarters": float(n)}
    q = np.asarray(pd.PeriodIndex(y.index).quarter)
    X = np.column_stack([np.ones(n)] + [(q == k).astype(float) for k in (2, 3, 4)])
    beta, *_ = np.linalg.lstsq(X, y.to_numpy(), rcond=None)
    rss_u = float(np.sum((y.to_numpy() - X @ beta) ** 2))
    rss_r = float(np.sum((y.to_numpy() - y.mean()) ** 2))
    if rss_u <= 0:
        return {"F": np.inf, "p-value": 0.0, "quarters": float(n)}
    F = ((rss_r - rss_u) / 3) / (rss_u / (n - 4))
    return {"F": float(F), "p-value": float(stats.f.sf(F, 3, n - 4)), "quarters": float(n)}


# -- the result ----------------------------------------------------------------------------------------------------


class QNAResult:
    """A compiled QNA round: quarterly ``current`` prices, chain-linked ``volume`` and implicit ``deflator`` of every
    aggregate and total (a column each), the chain ``discrepancy`` of each total, the benchmarking (``benchmarks``,
    ``bi_ratios``), the reconciliation of each total to its control (``reconciliation``: core ``Reconciliation``
    objects by total, empty when the round does not reconcile), the seasonally adjusted series when the round adjusts
    (``adjusted``), the round, its ``release``
    and ``stage`` (``regular`` or ``flash``), and ``provenance``. Verbs: ``growth``, ``contributions``, ``annual``,
    ``series``, ``direct_indirect``, ``residual_seasonality``, ``summary``, ``to_frame``, ``plot``."""

    provenance: Any  # the round, the inputs' spans, each step's method (pymetrix.metadata.Provenance)

    def __init__(self, round: QNARound, current: pd.DataFrame, volume: pd.DataFrame, deflator: pd.DataFrame,
                 discrepancy: pd.DataFrame, benchmarks: pd.DataFrame, bi_ratios: pd.DataFrame, values: pd.DataFrame,
                 prices: pd.DataFrame, adjusted: dict[str, pd.DataFrame], provenance: Any, release: str = "",
                 stage: str = "regular", flash_filled: dict[str, int] | None = None, name: str = "",
                 reference: Any = None, reconciliation: dict[str, Any] | None = None) -> None:
        self.round = round
        self.current = current
        self.volume = volume
        self.deflator = deflator
        self.discrepancy = discrepancy
        self.benchmarks = benchmarks
        self.bi_ratios = bi_ratios
        self._values = values  # signed current-price values of the aggregates (what chain_link and contributions take)
        self._prices = prices  # the aggregates' continuous price indices
        self.adjusted = adjusted
        self.provenance = provenance
        self.release = release
        self.stage = stage
        self.flash_filled = dict(flash_filled or {})
        self.name = name
        self.reference = reference  # the reference year of the chain-linked volumes
        self.reconciliation = dict(reconciliation or {})

    # -- reading ------------------------------------------------------------------------------------------------------

    @property
    def quarters(self) -> pd.PeriodIndex:
        return pd.PeriodIndex(self.current.index)

    @property
    def totals(self) -> list[str]:
        return self.round.total_names

    def _measure(self, prices: str, adjusted: bool | str = False) -> pd.DataFrame:
        if prices not in ("volume", "current", "deflator"):
            raise SpecificationError(f"prices is volume, current or deflator, not {prices!r}")
        if not adjusted:
            return {"volume": self.volume, "current": self.current, "deflator": self.deflator}[prices]
        if not self.adjusted:
            raise SpecificationError("this round adjusts nothing seasonally: give aggregates a seasonal method")
        key = {"volume": "volume", "current": "current", "deflator": "deflator"}[prices]
        return self.adjusted[key]

    def series(self, name: str | None = None, prices: str = "volume", adjusted: bool | str = False) -> pd.Series:
        """One series: an aggregate or total (the first total by default), its ``prices`` (``volume``, ``current`` or
        ``deflator``), unadjusted or seasonally ``adjusted`` (``True`` or ``"indirect"`` for a total adjusted
        indirectly, ``"direct"`` for one adjusted directly)."""
        name = name or self.totals[0]
        frame = self._measure(prices, adjusted)
        key = name
        if adjusted and name in self.totals:
            how = "indirect" if adjusted is True else str(adjusted)
            key = f"{name} ({how})"
        if key not in frame.columns:
            raise NotFoundError(f"no series {key!r} here ({', '.join(frame.columns)})")
        return frame[key].rename(key)

    def previous_year_prices(self) -> pd.DataFrame:
        """Each aggregate's quarters at the previous year's average prices (QNA Manual 2017, Example 8.6, column 2):
        its current-price value deflated, times the previous year's average price (that year's value over its deflated
        value). The first year has none."""
        years = self.quarters.year
        names = self.round.names
        deflated = self.current[names] / self._prices[names]
        average = self.current[names].groupby(years).sum() / deflated.groupby(years).sum()
        before = average.shift(1).reindex(years).set_axis(self.quarters)
        return deflated * before

    def growth(self, prices: str = "volume", over: int = 1, adjusted: bool | str = False) -> pd.DataFrame:
        """Percentage changes on ``over`` quarters before (1: quarter on quarter; 4: on the same quarter a year before),
        of every aggregate and total."""
        frame = self._measure(prices, adjusted)
        return 100 * (frame / frame.shift(int(over)) - 1)

    def annual(self, prices: str = "volume") -> pd.DataFrame:
        """The complete years: the quarters' sums (current prices and volumes; with the annual overlap the volumes'
        sums are the annual chain-linked volumes) or, for ``deflator``, the annual implicit deflators."""
        years = self.quarters.year
        complete = [y for y in sorted(set(years)) if (years == y).sum() == 4]

        def sums(frame: pd.DataFrame) -> pd.DataFrame:
            out = frame.groupby(years).sum(min_count=4)
            return out.loc[complete]

        if prices == "deflator":
            return 100 * sums(self.current) / sums(self.volume)
        return sums(self._measure(prices))

    def contributions(self, total: str | None = None, over: int = 1, adjusted: bool = False) -> pd.DataFrame:
        """Each component's contribution, in percentage points, to the percentage change of ``total``'s chain-linked
        volume (the first total by default) on the quarter before (``over=1``) or a year before (``over=4``), adding
        up to it (column ``total``): ``contributions_to_growth`` for the annual-overlap chain-linked volume (QNA
        Manual 2017, Example 8.9, equations 29-31). Imports and other subtracted aggregates contribute with their sign.
        Seasonally ``adjusted``: of the indirectly adjusted total."""
        from pymetrix import contributions_to_growth

        total = total or self.totals[0]
        if total not in self.totals:
            raise NotFoundError(f"{total!r} is not a total of this round ({', '.join(self.totals)})")
        if self.round.chain != "annual-overlap":
            raise SpecificationError("contributions that add up are computed for annual-overlap chain-linking (QNA "
                                     "Manual 2017, Example 8.9): compile the round with chain='annual-overlap'")
        if over not in (1, 4):
            raise SpecificationError("contributions are to the change on the quarter before (over=1) or a year before (over=4)")
        names = [a.name for a in self.round.components(total)]
        values = self.adjusted["values"][names] if adjusted else self._values[names]
        if adjusted and not self.adjusted:
            raise SpecificationError("this round adjusts nothing seasonally")
        out = contributions_to_growth(values, self._prices[names], method="annual-overlap",
                                      change="period" if over == 1 else "year")
        out = out.rename(columns={"total": total})
        out.attrs.update({"total": total, "over": over})
        return out

    def direct_indirect(self, total: str | None = None, prices: str = "volume") -> pd.DataFrame:
        """A total adjusted directly and indirectly, side by side: the two series, the indirect less the direct, and
        each one's quarter-on-quarter change (per cent)."""
        total = total or self.totals[0]
        frame = self._measure(prices, True)
        cols = [c for c in (f"{total} (direct)", f"{total} (indirect)") if c in frame.columns]
        if not cols:
            raise NotFoundError(f"{total!r} was not adjusted")
        out = frame[cols].copy()
        if len(cols) == 2:
            out["indirect less direct"] = out[cols[1]] - out[cols[0]]
        for c in cols:
            out[f"{c}, change (%)"] = 100 * (frame[c] / frame[c].shift(1) - 1)
        return out

    def residual_seasonality(self) -> pd.DataFrame:
        """Seasonality left in each adjusted total's volume and current-price changes (``residual_seasonality``): a row
        per series, with F, its p-value and the quarters tested; the unadjusted totals for comparison."""
        if not self.adjusted:
            raise SpecificationError("this round adjusts nothing seasonally")
        rows = {}
        for prices in ("volume", "current"):
            for t in self.totals:
                rows[(f"{t}, unadjusted", prices)] = residual_seasonality(self._measure(prices)[t])
                for how in ("direct", "indirect"):
                    col = f"{t} ({how})"
                    if col in self.adjusted[prices].columns:
                        rows[(f"{t}, {how}ly adjusted", prices)] = residual_seasonality(self.adjusted[prices][col])
        out = pd.DataFrame.from_dict(rows, orient="index")
        out.index = pd.MultiIndex.from_tuples(out.index, names=["series", "prices"])
        return out

    # -- output -------------------------------------------------------------------------------------------------------

    def levels(self, names: Sequence[str] | None = None) -> pd.DataFrame:
        """Current prices, chain-linked volume and implicit deflator of ``names`` (the totals by default), a column
        each: ``"GDP: current prices"``, ``"GDP: volume"``, ``"GDP: deflator"``."""
        names = list(names) if names is not None else self.totals
        parts = {}
        for n in names:
            parts[f"{n}: current prices"] = self.current[n]
            parts[f"{n}: volume"] = self.volume[n]
            parts[f"{n}: deflator"] = self.deflator[n]
        return pd.DataFrame(parts)

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        """Every aggregate's and total's current prices, volume and deflator (``levels`` of them all); or a part:
        ``current``, ``volume``, ``deflator``, ``growth``, ``contributions``, ``discrepancy``, ``benchmarks``,
        ``bi_ratios``, ``annual``, ``adjusted`` (the adjusted volumes), or a view by its title."""
        if view is None:
            return self.levels([*self.round.names, *self.totals])
        simple = {"current": lambda: self.current.copy(), "volume": lambda: self.volume.copy(),
                  "deflator": lambda: self.deflator.copy(), "growth": lambda: self.growth(),
                  "contributions": lambda: self.contributions(), "discrepancy": lambda: self.discrepancy.copy(),
                  "benchmarks": lambda: self.benchmarks.copy(), "bi_ratios": lambda: self.bi_ratios.copy(),
                  "annual": lambda: self.annual(), "adjusted": lambda: self._measure("volume", True).copy()}
        if view in simple:
            return simple[view]()
        from pymetrix.extension import views_frame

        return views_frame(self, view)

    def plot(self, prices: str = "volume", title: str = "") -> Any:
        """The totals' and aggregates' series (``volume`` by default), with the seasonally adjusted totals when there
        are."""
        from pymetrix import Dataset

        frame = self._measure(prices).copy()
        if self.adjusted:
            extra = self._measure(prices, True)
            for t in self.totals:
                for how in ("direct", "indirect"):
                    if f"{t} ({how})" in extra.columns:
                        frame[f"{t}, {how}ly adjusted"] = extra[f"{t} ({how})"]
        frame.columns = [str(c) for c in frame.columns]
        words = {"volume": "chain-linked volumes", "current": "current prices", "deflator": "implicit deflators"}[prices]
        return Dataset.from_frame(frame).plot(list(frame.columns), title=title or f"Quarterly national accounts: {words}")

    def plot_contributions(self, total: str | None = None, title: str = "") -> Any:
        """Contributions to the quarter-on-quarter change of ``total``'s volume, as stacked bars with the change as a
        line."""
        from pymetrix import Dataset

        c = self.contributions(total).dropna(how="all")
        total = c.attrs["total"]
        frame = c.rename(columns={total: f"{total} (per cent)"})
        parts = [k for k in frame.columns if k != f"{total} (per cent)"]
        return Dataset.from_frame(frame).plot(parts, kind="contributions", total=f"{total} (per cent)",
                                              title=title or f"Contributions to the quarterly change of {total}, "
                                                             "percentage points")

    def summary(self) -> Any:
        from pymetrix.output import Table

        r, q = self.round, self.quarters
        last = q[-1]
        rows = [["release", self.release or "not given"], ["stage", self.stage],
                ["quarters", f"{q[0]} to {last}"],
                ["aggregates", ", ".join(r.names)], ["totals", ", ".join(self.totals)],
                ["benchmarking", "; ".join(f"{a.name}: {a.method}" for a in r.aggregates)],
                ["annual benchmarks", "; ".join(f"{k}: {int(v['first year'])}-{int(v['last year'])}"
                                                for k, v in self._benchmark_years().items())],
                ["deflators", {"index": "continuous price indices", "previous-year": "previous year's average = 100"}[r.deflators]],
                ["chain-linking", f"{r.chain}, reference year {self.reference}"]]
        for t, rec in self.reconciliation.items():
            gap = rec.total - rec.preliminary.sum(axis=1)
            rows.append([f"{t}, reconciled ({r.reconcile})", f"largest gap to the control before: {gap.abs().max():,.2f}"])
        if self.flash_filled:
            rows.append(["indicators extrapolated (flash)", "; ".join(f"{k}: {v} quarter(s)" for k, v in self.flash_filled.items())])
        for t in self.totals:
            rows.append([f"{t}, volume, {last}", f"{self.volume[t].iloc[-1]:,.1f}"])
            if len(q) > 1:
                rows.append([f"{t}, volume change on the quarter before", f"{self.growth().loc[last, t]:+.2f} %"])
            if len(q) > 4:
                rows.append([f"{t}, volume change on a year before", f"{self.growth(over=4).loc[last, t]:+.2f} %"])
            rows.append([f"{t}, largest chain discrepancy", f"{self.discrepancy[t].abs().max():,.2f}"])
        if self.adjusted:
            for t in self.totals:
                for how in ("direct", "indirect"):
                    col = f"{t} ({how})"
                    if col in self.adjusted["volume"].columns and len(q) > 1:
                        s = self.adjusted["volume"][col]
                        rows.append([f"{t}, {how}ly adjusted volume change, {last}", f"{100 * (s.iloc[-1] / s.iloc[-2] - 1):+.2f} %"])
        return Table(["value"], [[x[1]] for x in rows], index=[x[0] for x in rows], index_name="",
                     title=f"Quarterly national accounts{': ' + self.name if self.name else ''}", notes=[LABEL + "."])

    def _benchmark_years(self) -> dict[str, dict[str, Any]]:
        b = self.benchmarks
        out = {}
        for name in self.round.names:
            years = b.index[b[(name, "annual")].notna()] if (name, "annual") in b.columns else []
            if len(years):
                out[name] = {"first year": years[0], "last year": years[-1]}
        return out

    def __repr__(self) -> str:
        q = self.quarters
        return (f"QNAResult({len(self.round.aggregates)} aggregates, {q[0]} to {q[-1]}, {self.round.chain}"
                f"{', flash' if self.stage == 'flash' else ''})")


# -- the call ------------------------------------------------------------------------------------------------------


@api("officialstats:compile_qna")
def compile_qna(round: QNARound, annual: Any, indicators: Any, deflators: Any = None, *, release: str = "",
                flash: bool = False, name: str = "", controls: Any = None) -> QNAResult:
    """Compile a quarterly national accounts round: benchmark each aggregate's indicator to its ``annual`` values,
    deflate, chain-link and aggregate, and seasonally adjust where the ``round`` says (see the module docstring).

    ``annual``: a dataset or DataFrame of annual current-price values, a row per year, a column per aggregate (its
    ``annual`` column). ``indicators``: quarterly indicators, a column each. ``deflators``: quarterly price indices, a
    column each (by default the indicators' dataset holds them too). ``release``: the release's date (e.g. 2026-03-15),
    which ``qna_revisions`` orders rounds by. ``flash``: a flash estimate, whose indicators may stop before its last
    quarter (they are extrapolated). ``controls``: when the round reconciles, quarterly current-price values of the
    totals its components must add up to, a column named after each total (a total without a column is not
    reconciled), covering the round's quarters. Returns a ``QNAResult``."""
    from pymetrix.metadata import Provenance

    if not isinstance(round, QNARound):
        raise SpecificationError(f"round is a QNARound (Compile → QNA round…), not {type(round).__name__}")
    A = _annual(annual)
    Q = _quarterly(indicators, "indicators")
    D = _quarterly(deflators, "deflators") if deflators is not None else Q
    last = max(Q[a.indicator_column].last_valid_index() for a in round.aggregates if a.indicator_column in Q.columns) \
        if any(a.indicator_column in Q.columns for a in round.aggregates) else None
    C, reconciled = _controls(round, controls)
    joint = {a.name: t for t in reconciled for a in round.components(t)} if round.reconcile == "denton" else {}
    cps, prices, ratios, info, filled = {}, {}, {}, {}, {}
    rows = {}
    xs, ys = {}, {}
    for agg in round.aggregates:
        x = _column(Q, agg.indicator_column, "indicators", agg.name).rename(agg.name)
        p = _column(D, agg.deflator_column, "deflators", agg.name).rename(agg.name)
        if flash and last is not None:
            x, n = _extend(_span(x, f"{agg.name}'s indicator"), last)
            if round.deflators == "index":
                p, m = _extend(_span(p, f"{agg.name}'s deflator"), last)
                n = max(n, m)
            if n:
                filled[agg.name] = n
        x = _span(x, f"{agg.name}'s indicator")
        if agg.kind == "volume":
            px = p.reindex(x.index)
            if px.isna().any():
                raise DataError(f"{agg.name}: the deflator is missing in {px.index[px.isna()][0]}, where the volume indicator is given")
            x = x * px / 100.0
        y = _column(A, agg.annual_column, "annual data", agg.name)
        if agg.name in joint:  # benchmarked with the total's other components, below
            if agg.method != "denton":
                raise SpecificationError(f"{agg.name}: reconcile='denton' benchmarks {joint[agg.name]}'s components together by "
                                         f"multivariate proportional Denton, so their benchmarking is denton, not {agg.method!r}; "
                                         "use reconcile='two-step' to keep each aggregate's own method")
            cps[agg.name] = x.rename(agg.name)
        else:
            cps[agg.name], info[agg.name] = _benchmark(agg, x, y)
        xs[agg.name], ys[agg.name] = x, y
        prices[agg.name] = p
    current = pd.DataFrame(cps)
    if current.isna().any().any():
        bad = current.columns[current.isna().any()][0]
        raise DataError(f"the aggregates' indicators cover different quarters ({bad} from {current[bad].first_valid_index()} "
                        f"to {current[bad].last_valid_index()}): give them the same span")
    quarters = pd.PeriodIndex(current.index)
    if quarters[0].quarter != 1:
        raise DataError(f"the quarters start in {quarters[0]}: chain-linking needs whole years, from a first quarter")
    recs: dict[str, Any] = {}
    reconciliation: dict[str, Any] = {}
    if reconciled:
        current, recs, reconciliation = _reconcile(round, current, ys, xs, C, reconciled)
        for name, t in joint.items():
            info[name] = {"method": f"multivariate proportional Denton with {t}'s other components and its control (reconcile='denton')"}
    for agg in round.aggregates:
        cp, x, y = current[agg.name], xs[agg.name], ys[agg.name]
        ratios[agg.name] = cp / x
        rows[(agg.name, "annual")] = y
        rows[(agg.name, "quarterly sum")] = cp.groupby(cp.index.year).sum(min_count=4)
        rows[(agg.name, "benchmark-indicator ratio")] = y / x.groupby(x.index.year).sum(min_count=4)
    P = pd.DataFrame({k: v.reindex(quarters) for k, v in prices.items()})
    if round.deflators == "previous-year":
        P = pd.DataFrame({k: _chained_prices(current[k], P[k], k) for k in P.columns})
    if P.isna().any().any() or (P <= 0).any().any():
        bad = P.columns[(P.isna() | (P <= 0)).any()][0]
        raise DataError(f"{bad}: the deflator is missing or not positive in {P.index[(P[bad].isna() | (P[bad] <= 0))][0]}")
    signs = pd.Series({a.name: float(a.sign) for a in round.aggregates})
    values = current * signs
    volume, discrepancy = _chain_totals(round, values, P, signs)
    reference = volume.attrs.get("reference")
    for t in round.total_names:
        current[t] = values[[a.name for a in round.components(t)]].sum(axis=1)
    deflator = 100 * current / volume[current.columns]
    benchmarks = pd.DataFrame(rows)
    benchmarks.columns = pd.MultiIndex.from_tuples(benchmarks.columns, names=["aggregate", "value"])
    benchmarks = benchmarks.loc[sorted(set(quarters.year))]
    benchmarks.index.name = "year"
    adjusted = _seasonally_adjust(round, current, values, volume, P, signs) if round.adjusted else {}
    resolved = {"quarters": [str(quarters[0]), str(quarters[-1])], "reference_year": reference,
                "benchmarking": info, "release": release or None, "stage": "flash" if flash else "regular"}
    if filled:
        resolved["flash_extrapolated"] = filled
    if reconciliation:
        resolved["reconciliation"] = reconciliation
    method = {"type": "quarterly national accounts", "plugin": f"pymetrix-official-stats {_version()}", "label": LABEL,
              "steps": "benchmarking (TemporalDisaggregation), "
                       + (f"reconciliation ({round.reconcile}; reconcile), " if reconciled else "")
                       + "deflation, chain-linking (chain_link), aggregation"
                       + (", seasonal adjustment (Dataset.seasonal_adjust)" if round.adjusted else ""),
              "chain": round.chain, "deflators": round.deflators}
    given = [x for x in (annual, indicators, deflators) if x is not None and hasattr(x, "frame")]
    prov = Provenance.from_inputs(round.describe(), method, resolved=resolved, wraps="pymetrix_official_stats.compile_qna",
                                  inputs=given)  # inputs= (pymetrix 0.1.0a26): a confidential input marks the result
    return QNAResult(round, current, volume, deflator, discrepancy, benchmarks, pd.DataFrame(ratios), values, P,
                     adjusted, prov, release=str(release or ""), stage="flash" if flash else "regular",
                     flash_filled=filled, name=name, reference=reference, reconciliation=recs)


def _controls(round: QNARound, controls: Any) -> tuple[pd.DataFrame | None, list[str]]:
    """The control totals and the totals they reconcile, checked against the round."""
    if round.reconcile == "none":
        if controls is not None:
            raise SpecificationError("controls are given but the round does not reconcile: define it with "
                                     "reconcile='two-step' or 'denton'")
        return None, []
    if controls is None:
        raise SpecificationError(f"the round reconciles ({round.reconcile}): give controls, quarterly current-price values of "
                                 f"the totals to meet, a column named after each (e.g. {round.total_names[0]})")
    C = _quarterly(controls, "controls")
    totals = [t for t in round.total_names if t in C.columns]
    if not totals:
        raise NotFoundError(f"the controls have no column named after a total of the round ({', '.join(round.total_names)})")
    seen: dict[str, str] = {}
    for t in totals:
        comps = round.components(t)
        if len(comps) < 2:
            raise SpecificationError(f"{t} has one component ({comps[0].name}): nothing to reconcile; drop its control column")
        for a in comps:
            if a.name in seen:
                raise SpecificationError(f"{a.name} adds into both {seen[a.name]} and {t}, and both have controls: reconciling "
                                         "one would undo the other; give a control for one of them")
            seen[a.name] = t
    return C, totals


def _reconcile(round: QNARound, current: pd.DataFrame, annual: dict[str, pd.Series], indicators: dict[str, pd.Series],
               controls: pd.DataFrame, totals: list[str]) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Step 1b: each total's components (signed) reconciled with its control and their annual benchmarks (core's
    ``reconcile``): relative least squares on the benchmarked values (two-step) or multivariate proportional Denton on
    the indicators (denton)."""
    from pymetrix import Dataset, reconcile

    method = "denton" if round.reconcile == "denton" else "relative"
    quarters = pd.PeriodIndex(current.index)
    years = [y for y in sorted(set(quarters.year)) if int((quarters.year == y).sum()) == 4]
    out, recs, info = current.copy(), {}, {}
    for t in totals:
        comps = round.components(t)
        names = [a.name for a in comps]
        control = controls[t].reindex(quarters)
        if control.isna().any():
            raise DataError(f"{t}: the control is missing in {control.index[control.isna()][0]}; it must cover the round's "
                            f"quarters ({quarters[0]} to {quarters[-1]})")
        signed = pd.DataFrame({a.name: out[a.name] * a.sign for a in comps}, index=quarters)
        signed[t] = control.to_numpy(dtype=float)
        signed.index.name = "time"
        low = pd.DataFrame({a.name: annual[a.name].reindex(years) * a.sign for a in comps})
        low.index = pd.PeriodIndex([pd.Period(str(y), freq="Y") for y in years], name="time")
        notes: list[str] = []
        if method == "denton":  # the criterion weighs each component by its indicator's level
            for a in comps:
                x, y = indicators[a.name], annual[a.name].reindex(years).dropna()
                inside = x[[q.year in set(y.index) for q in x.index]]
                ratio = float(y.sum() / inside.sum()) if len(inside) and inside.sum() else float("nan")
                if np.isfinite(ratio) and not 0.5 <= abs(ratio) <= 2:
                    notes.append(f"{a.name}'s annual values are {ratio:.3g} times its indicator's: multivariate Denton weighs "
                                 "components by their indicators' levels, so put the indicators on the scale of the "
                                 "current-price values, or use reconcile='two-step'")
        try:
            rec = reconcile(Dataset.from_frame(signed), names, t, Dataset.from_frame(low), method=method)
        except SpecificationError as exc:
            if str(exc).startswith("method is one of"):  # a core without the relative criterion (0.1.0a30 and before)
                raise SpecificationError("reconcile='two-step' needs a pymetrix newer than 0.1.0a30 (reconcile's relative "
                                         "criterion)") from exc
            raise SpecificationError(f"{t}: {exc}") from exc
        for a in comps:
            out[a.name] = np.asarray(rec.series[a.name], dtype=float) * a.sign
        gap = control - signed[names].sum(axis=1)
        entry: dict[str, Any] = {"method": {"relative": "two-step: relative least squares on the benchmarked values "
                                                         "(QNA Manual 2017, equation 22)",
                                            "denton": "multivariate proportional Denton (QNA Manual 2017, equations 17-19)"}[method],
                                 "components": names, "control": t,
                                 "largest gap before (the control less the components)": float(gap.abs().max())}
        if method == "relative":
            entry["largest change to a benchmarked value (%)"] = float(100 * (out[names] / current[names] - 1).abs().to_numpy().max())
        if notes:
            entry["warnings"] = notes
        info[t] = entry
        recs[t] = rec
    return out, recs, info


def _chain_totals(round: QNARound, values: pd.DataFrame, prices: pd.DataFrame,
                  signs: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Step 3 and 4: each total chain-linked with its components (core's ``chain_link``). Components' volumes are
    given with their own sign (imports positive); the discrepancy is the signed components' sum less the total."""
    volume, discrepancy = {}, {}
    reference = None
    for t in round.total_names:
        names = [a.name for a in round.components(t)]
        linked = _link(values[names], prices[names], round.chain, round.reference)
        reference = linked.attrs.get("reference", reference)
        for n in names:
            volume.setdefault(n, linked[n] * signs[n])
        volume[t] = linked["total"]
        discrepancy[t] = -linked["discrepancy"]
    out = pd.DataFrame({**{n: volume[n] for n in round.names}, **{t: volume[t] for t in round.total_names}})
    out.attrs["reference"] = int(reference) if reference is not None and str(reference).isdigit() else reference
    return out, pd.DataFrame(discrepancy)


def _seasonally_adjust(round: QNARound, current: pd.DataFrame, values: pd.DataFrame, volume: pd.DataFrame,
                       prices: pd.DataFrame, signs: pd.Series) -> dict[str, pd.DataFrame]:
    """Step 5: the aggregates with a method adjusted at current prices, deflated and chain-linked; each total adjusted
    indirectly (its adjusted components chain-linked) and directly (the total adjusted by ``total_seasonal``)."""
    methods = {a.name: a.seasonal for a in round.aggregates if a.seasonal}
    direct_method = round.total_seasonal or next(iter(methods.values()))
    sa_values = values.copy()
    for n, m in methods.items():
        sa_values[n] = _adjust(current[n], m) * signs[n]
    cur, vol = {}, {}
    for n in round.names:
        cur[n] = sa_values[n] * signs[n]
    for t in round.total_names:
        names = [a.name for a in round.components(t)]
        if round.totals in ("both", "indirect"):
            linked = _link(sa_values[names], prices[names], round.chain, round.reference)
            for n in names:
                vol.setdefault(n, linked[n] * signs[n])
            cur[f"{t} (indirect)"] = sa_values[names].sum(axis=1)
            vol[f"{t} (indirect)"] = linked["total"]
        if round.totals in ("both", "direct"):
            cur[f"{t} (direct)"] = _adjust(current[t].rename(t), direct_method)
            vol[f"{t} (direct)"] = _adjust(volume[t].rename(t), direct_method)
    if round.totals == "direct":  # the components' adjusted volumes all the same
        for t in round.total_names:
            names = [a.name for a in round.components(t)]
            linked = _link(sa_values[names], prices[names], round.chain, round.reference)
            for n in names:
                vol.setdefault(n, linked[n] * signs[n])
    current_sa, volume_sa = pd.DataFrame(cur), pd.DataFrame(vol)
    common = [c for c in current_sa.columns if c in volume_sa.columns]
    return {"current": current_sa, "volume": volume_sa, "deflator": 100 * current_sa[common] / volume_sa[common],
            "values": sa_values, "methods": pd.DataFrame({"method": {**methods, **{f"{t} (direct)": direct_method
                                                                                  for t in round.total_names
                                                                                  if round.totals != "indirect"}}})}


def parse_qna_aggregates(text: str) -> tuple[QNAAggregate, ...]:
    """Aggregates written as text, as the QNA round dialog takes them: ``name: word word ...``, one aggregate a line or
    separated by semicolons. Words: ``indicator=``, ``annual=``, ``deflator=`` (columns; each the name by default), a
    benchmarking method (``BENCHMARKING``) or ``method=``, ``value`` or ``volume`` (the indicator's kind),
    ``seasonal=<method>`` (stl, classical, x13, tramoseats), ``total=<total>[,<total>]`` and ``minus`` (subtracted,
    as imports are)."""
    out = []
    for part in (p.strip() for p in re.split(r"[;\n]+", text or "")):
        if not part:
            continue
        if ":" not in part:
            name, words = part, ""
        else:
            name, words = (s.strip() for s in part.split(":", 1))
        fields: dict[str, Any] = {}
        for word in words.split():
            low = word.lower()
            key, eq, value = word.partition("=")
            key = key.lower()
            if low in BENCHMARKING:
                fields["method"] = low
            elif low in ("value", "volume"):
                fields["kind"] = low
            elif low in ("minus", "subtract", "subtracted"):
                fields["sign"] = -1
            elif eq and key in ("indicator", "annual", "deflator"):
                fields[key] = value
            elif eq and key == "method":
                fields["method"] = value.lower()
            elif eq and key in ("seasonal", "sa"):
                fields["seasonal"] = "" if value.lower() in ("none", "no", "") else value.lower()
            elif eq and key in ("total", "totals", "aggregation"):
                fields["aggregation"] = tuple(t for t in value.split(",") if t)
            elif eq and key == "sign":
                if value not in ("1", "+1", "-1"):
                    raise SpecificationError(f"{name}: sign is 1 or -1, not {value!r}")
                fields["sign"] = int(value)
            else:
                raise SpecificationError(f"{name}: {word!r} is not a setting (indicator=, annual=, deflator=, a "
                                         f"benchmarking method, value or volume, seasonal=, total= or minus)")
        out.append(QNAAggregate(name, **fields))
    if not out:
        raise SpecificationError("name the round's aggregates, one a line: e.g. consumption: indicator=retail deflator=cpi")
    return tuple(out)


__all__ = ["BENCHMARKING", "CHAIN_LINKING", "DEFLATOR_BASES", "QNAAggregate", "QNAResult", "QNARound", "compile_qna",
           "parse_qna_aggregates", "residual_seasonality"]
