"""Nowcasting dialogs: bridge equations, the mixed-frequency dynamic factor model, the ragged-edge tools and combined nowcasts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

from .registry import Command, Widget, command
from .._positional import positional

if TYPE_CHECKING:
    from .session import Session


def _names(text: str) -> list[str]:
    return [s.strip() for s in text.split(",") if s.strip()]


def _span(start: str, end: str) -> tuple[str | None, str | None] | None:
    """An explicit estimation span from the Estimation start and end fields; None (the data's active sample) when both are empty."""
    start, end = (start or "").strip(), (end or "").strip()
    return (start or None, end or None) if start or end else None


def _datasets(session: Session, *names: str) -> list[str]:
    return [f"no dataset named {n!r}" for n in names if n and n not in session.objects]


def _blocks(text: str) -> dict[str, list[str]]:
    """``"Global: a, b; Soft: c"`` -> {"Global": ["a", "b"], "Soft": ["c"]}; empty -> {} (common factors)."""
    out: dict[str, list[str]] = {}
    for part in (p.strip() for p in text.split(";")):
        if part:
            block, _, series = part.partition(":")
            out.setdefault(block.strip(), []).extend(_names(series))
    return out


def _mask(text: str) -> Any:
    """Masked periods as typed, "2020-03 to 2021-06; 2022-01", as a mask: {first: last} for ranges, a list otherwise."""
    items = [p.strip() for p in (text or "").split(";") if p.strip()]
    ranges = {}
    for item in items:
        first, _, last = item.partition(" to ")
        ranges[first.strip()] = (last or first).strip()
    if not ranges:
        return None
    return ranges if any(k != v for k, v in ranges.items()) else list(ranges)


def _mask_errors(text: str) -> list[str]:
    from ..errors import SpecificationError
    from ..nowcast_masks import normalise_mask

    try:
        normalise_mask(_mask(text))
    except SpecificationError as exc:
        return [f"masked periods: {exc}"]
    return []


def _series_mask(text: str) -> dict[str, Any]:
    """Masked periods by series as typed, "gip: 2020-03 to 2020-12, 2021-01; pmi: 2020-04", as {series: mask}."""
    out: dict[str, Any] = {}
    for part in (p.strip() for p in (text or "").split(";") if p.strip()):
        series, _, periods = (p.strip() for p in part.partition(":"))
        mask = _mask(periods.replace(",", ";"))
        if series and mask:
            out[series] = mask
    return out


def _series_mask_errors(text: str, names: list[str]) -> list[str]:
    from ..errors import SpecificationError
    from ..nowcast_masks import normalise_mask

    errors = []
    for part in (p.strip() for p in (text or "").split(";") if p.strip()):
        series, colon, periods = (p.strip() for p in part.partition(":"))
        if not colon or not series or not periods:
            errors.append(f"masked periods by series: write series: periods, e.g. gip: 2020-03 to 2020-12; not {part!r}")
        elif names and series not in names:
            errors.append(f"masked periods by series: {series} is not one of the model's series")
        else:
            try:
                normalise_mask(_mask(periods.replace(",", ";")))
            except SpecificationError as exc:
                errors.append(f"masked periods by series: {series}: {exc}")
    return errors


def _block_errors(text: str, names: list[str]) -> list[str]:
    errors = []
    for part in (p.strip() for p in text.split(";")):
        block, colon, series = (p.strip() for p in part.partition(":"))
        if part and (not colon or not block or not _names(series)):
            errors.append(f"write each factor block as name: series, e.g. Real: gr, gip; not {part!r}")
    blocks = _blocks(text)
    if errors or not blocks:
        return errors
    errors += [f"block {b}: {n} is not one of the model's series" for b, ns in blocks.items() for n in ns if n not in names]
    unplaced = [n for n in names if not any(n in ns for ns in blocks.values())]
    if unplaced:
        errors.append(f"put every series in at least one factor block: {', '.join(unplaced)} in none")
    return errors


@positional()
@command(menu="Estimate/Bridge equation...")
@dataclass(frozen=True)
class FitBridge(Command):
    """Regress a quarterly series on monthly indicators averaged within each quarter (a bridge equation).

    The formula names the quarterly series and the indicators, e.g. gy ~ gr + pmi. To nowcast, the current quarter's
    missing months are forecast by an autoregression of each indicator, then averaged: the result's nowcast(quarterly,
    monthly) gives the quarters after the last quarterly figure.

    A bridge equation is a plain regression, so it is easy to read and to explain, but each indicator enters only as
    a quarterly aggregate: what it says about the current quarter depends on how many of its months are already out,
    and the months filled in by autoregressions carry little information. Choose the aggregation to match the
    quarterly series: the mean for rates and indices, the sum for flows measured monthly, the last month for
    end-of-period stocks. Use stationary series (growth rates, survey balances) on both sides, and evaluate the
    nowcast out of sample, as the in-sample fit says little about real-time accuracy.

    Fill months (under Advanced) chooses how the missing months are forecast: each indicator by an autoregression of
    its own history (the default), or the indicators together by a VAR, given every figure already published, so
    that a figure of one indicator moves the forecasts of the others' missing months (June's payrolls, June's
    consumption). With a VAR, a release's news depends on the other releases out, and Track a nowcast's order-free
    (Shapley) news differs from the news in the order published.

    Masked periods (under Advanced) leave those quarters out of the estimation sample, e.g. 2020-03 to 2021-06 for
    the pandemic (a quarter is masked when any of its months is): ranges and single periods separated by semicolons.
    Their values are still used as lags.

    The estimation sample is the quarterly data's active sample, the same as trimming the data to it, as for other
    estimators; Estimation start and Estimation end replace it. The result's provenance records the periods used.
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = ("midas",)

    formula: Annotated[str, Widget("formula", help="e.g. gy ~ gr + pmi (quarterly and monthly series names)")]
    low: Annotated[str, Widget("object", source="Dataset", help="the dataset with the quarterly series in the formula; its last figure sets where the nowcast starts")]
    high: Annotated[str, Widget("object", source="Dataset", help="the dataset with the monthly indicators; they may end in different months (a ragged edge)")] = "data"
    how: Annotated[Literal["mean", "sum", "last"], Widget("choice", help="how three months make a quarter: mean for rates and indices, sum for flows, last for stocks")] = "mean"
    fill_lags: Annotated[int, Widget("number", min=1, max=12, advanced=True, help="lags of the autoregressions that forecast each indicator's missing months to complete the quarter")] = 2
    fill: Annotated[Literal["ar", "var"], Widget("choice", advanced=True,
                                                 help="how the missing months are forecast: each indicator from its own history "
                                                      "(an autoregression), or the indicators together (a VAR, given every figure "
                                                      "already out, so one indicator's news moves the others')")] = "ar"
    start: Annotated[str, Widget("period", group="Sample",
                                 help="first quarter of the estimation sample (empty = from the quarterly data's active sample)")] = ""
    end: Annotated[str, Widget("period", group="Sample",
                               help="last quarter of the estimation sample (empty = to the end of the quarterly data's active sample)")] = ""
    name: str = "bridge"
    mask: Annotated[str, Widget("text", advanced=True, help="periods left out of the estimation sample, e.g. 2020-03 to 2021-06; "
                                                            "ranges and periods separated by semicolons; empty = none")] = ""

    def _spec(self) -> Any:
        from ..nowcast import Bridge

        extra = {"fill": self.fill} if self.fill != "ar" else {}
        if _mask(self.mask):
            return Bridge(self.formula, how=self.how, fill_lags=self.fill_lags, mask=_mask(self.mask), **extra)
        return Bridge(self.formula, how=self.how, fill_lags=self.fill_lags, **extra)

    def validate(self, session: Session) -> list[str]:
        return _datasets(session, self.low, self.high) + _mask_errors(self.mask)

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        span = _span(self.start, self.end)  # written only when set: older steps replay unchanged
        return make_call("pymetrix:bridge.fit", self._spec(), output=self.name, recorded_by=self.command_id,
                         low=Ref(self.low), high=Ref(self.high), **({"span": span} if span else {}))

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional()
@command(menu="Estimate/Dynamic factor model (nowcasting)...")
@dataclass(frozen=True)
class FitDynamicFactor(Command):
    """A dynamic factor model of monthly indicators and quarterly series, estimated by EM with the Kalman filter, so
    series that end in different months (the ragged edge) are used as they are.

    Series must be stationary: growth rates or surveys (make them with Data > Calculate series). The result's
    nowcast("gy") gives the quarters after the last quarterly figure, and nowcast_density("gy") the same with its
    standard error and a 90% interval; update() puts newer data through the same model, and news() shows how each
    new figure moved the nowcast.

    Factors are common to every series. Factor blocks give a block structure instead, as central banks' nowcasting
    models have: each block is a factor that loads on the series listed after it, e.g. Global: gr, gip, gemp, pmi,
    gy; Real: gr, gip, gemp, gy; Soft: pmi (a global factor, and one each for the hard data and the survey). Every
    series must be in at least one block; with blocks, Factors is not used.

    The sample starts in the first month every monthly series has data. Tick Keep each series' full history (under
    Advanced) for series that start at very different dates: the sample then starts with the earliest, and the
    months before the others start are treated as missing.

    Masked periods (under Advanced) are set to missing for estimation, for every series: ranges and single periods
    separated by semicolons, e.g. 2020-03 to 2021-06 for the pandemic (a quarter is masked when any of its months is).
    Masked periods by series masks periods of the series named only, e.g. gip: 2020-03 to 2020-12; pmi: 2020-04
    (each series' ranges separated by commas). Outliers sets values more than that many interquartile ranges (or,
    with Outlier measure, scaled median absolute deviations) from each series' median to missing too (0: none); the
    model's window lists what was masked.

    Idiosyncratic dynamics: each series' own error (the part the factors do not explain) follows an AR(1), as Banbura
    and Modugno, or is white noise. EM stops at Maximum EM iterations if it has not converged by then (the model's
    window says whether it converged).
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = ("midas", "state-space")

    monthly: Annotated[str, Widget("text", help="monthly series, e.g. gr, gip, gemp, pmi")]
    high: Annotated[str, Widget("object", source="Dataset", help="the dataset with the monthly series; each may end in a different month")] = "data"
    quarterly: Annotated[str, Widget("text", help="quarterly series to nowcast, e.g. gy")] = ""
    low: Annotated[str, Widget("object", source="Dataset", help="the quarterly data (if any quarterly series)")] = ""
    factors: Annotated[int, Widget("number", min=1, max=5, help="number of common factors; one often captures the business cycle, more fit better but are harder to read")] = 1
    factor_order: Annotated[int, Widget("number", min=1, max=6, help="lags in the VAR the factors follow; more lags give richer dynamics at the cost of parameters")] = 2
    name: str = "dfm"
    blocks: Annotated[str, Widget("text", help="block: series; block: series, e.g. Global: gr, gip, gemp, pmi, gy; Real: gr, gip, gemp, gy; "
                                               "Soft: pmi. Each block is a factor loading on the series listed; empty = Factors common factors")] = ""
    full_sample: Annotated[bool, Widget("checkbox", advanced=True, help="start the sample in the first month any series has data, "
                                                                       "the months before the others start treated as missing")] = False
    mask: Annotated[str, Widget("text", advanced=True, help="periods set to missing for estimation, e.g. 2020-03 to 2021-06; "
                                                            "ranges and periods separated by semicolons; empty = none")] = ""
    outliers: Annotated[float, Widget("number", advanced=True, min=0, help="values more than this many interquartile ranges from "
                                                                          "each series' median set to missing (e.g. 10); 0 = none")] = 0.0
    idiosyncratic: Annotated[Literal["ar1", "white_noise"], Widget("choice", advanced=True,
                                                                   help="each series' own error: an AR(1) (the usual) or white noise")] = "ar1"
    max_iter: Annotated[int, Widget("number", advanced=True, min=1, max=100_000, step=100,
                                    help="EM stops after this many iterations if it has not converged")] = 500
    outlier_method: Annotated[Literal["iqr", "mad"], Widget("choice", advanced=True,
                                                            help="with Outliers above 0: the distance from the median in "
                                                                 "interquartile ranges or in scaled median absolute deviations")] = "iqr"
    series_mask: Annotated[str, Widget("text", advanced=True, help="periods set to missing for some series only, e.g. "
                                                                   "gip: 2020-03 to 2020-12, 2021-01; pmi: 2020-04; empty = none")] = ""

    @classmethod
    def inactive_fields(cls, values: dict[str, Any], session: Session) -> set[str]:
        """Outlier measure applies only with Outliers above 0."""
        return set() if values.get("outliers") else {"outlier_method"}

    def _full_mask(self) -> Any:
        """Masked periods for every series, and those by series: {"*": ranges, series: ranges} with any by series."""
        from ..nowcast_masks import ALL

        common, per = _mask(self.mask), _series_mask(self.series_mask)
        if not per:
            return common
        return ({ALL: common} if common else {}) | per

    def _spec(self) -> Any:
        from ..nowcast import DynamicFactor

        blocks = _blocks(self.blocks)
        factors: Any = self.factors
        if blocks:
            factors = {n: [b for b, names in blocks.items() if n in names] for n in [*_names(self.monthly), *_names(self.quarterly)]}
        more: dict[str, Any] = {}
        if self.full_sample:
            more["full_sample"] = True
        if self._full_mask():
            more["mask"] = self._full_mask()
        if self.outliers:
            more["outliers"] = float(self.outliers)
            if self.outlier_method != "iqr":
                more["outlier_method"] = self.outlier_method
        if self.idiosyncratic != "ar1":
            more["idiosyncratic_ar1"] = False
        if self.max_iter != 500:
            more["max_iter"] = int(self.max_iter)
        return DynamicFactor(tuple(_names(self.monthly)), quarterly=tuple(_names(self.quarterly)), factors=factors, factor_order=self.factor_order, **more)

    def validate(self, session: Session) -> list[str]:
        errors = _datasets(session, self.high, self.low)
        if _names(self.quarterly) and not self.low:
            errors.append("choose the quarterly data for the quarterly series")
        errors += [] if _names(self.monthly) else ["give the monthly series"]
        errors += _mask_errors(self.mask) + _series_mask_errors(self.series_mask, [*_names(self.monthly), *_names(self.quarterly)])
        if self.outliers < 0:
            errors.append("outliers is 0 (none) or a number of interquartile ranges, e.g. 10")
        if self.max_iter < 1:
            errors.append("Maximum EM iterations is 1 or more")
        return errors + _block_errors(self.blocks, [*_names(self.monthly), *_names(self.quarterly)])

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        return make_call("pymetrix:dynamic_factor.fit", self._spec(), output=self.name, recorded_by=self.command_id,
                         low=Ref(self.low) if self.low else None, high=Ref(self.high))

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


# -- the ragged edge and combining nowcasts -------------------------------------------------------------------------------
# Data tools for nowcasting (pymetrix.nowcast): what was known on a day, filling or realigning the edge, and combining
# the nowcasts of several models. In Estimate → Mixed frequency, after the bridge and dynamic factor models.

_EDGE_TOPICS: tuple[str, ...] = ("nowcasting", "midas")


def _release_lags(text: str) -> dict[str, int] | None:
    """``"ip=45, pmi=1"`` -> {"ip": 45, "pmi": 1}; empty -> None (each series' own publication lag)."""
    out = {}
    for part in _names(text):
        series, _, days = part.partition("=")
        out[series.strip()] = int(days.strip())
    return out or None


def _release_lag_errors(text: str, names: list[str]) -> list[str]:
    errors = []
    for part in _names(text):
        series, eq, days = (p.strip() for p in part.partition("="))
        if not eq or not series or not days.lstrip("-").isdigit():
            errors.append(f"write each publication lag as series=days (e.g. ip=45, pmi=1), not {part!r}")
        elif int(days) < 0:
            errors.append(f"{series}: a publication lag is days after the period ends, 0 or more")
        elif series not in names:
            errors.append(f"no series {series!r} in the data")
    return errors


def _time_series(session: Session, name: str) -> tuple[Any, list[str]]:
    import pandas as pd

    from ..data import Dataset

    data = session.objects.get(name)
    if not isinstance(data, Dataset):
        return None, [f"no dataset named {name!r}"]
    if not isinstance(data.frame.index, pd.PeriodIndex):
        return None, [f"{name} is not a time series with one series per column: the ragged-edge tools need one"]
    return data, []


def _day_errors(text: str, required: bool) -> list[str]:
    import pandas as pd

    if not text.strip():
        return ["give the day, e.g. 2025-02-15"] if required else []
    try:
        pd.Timestamp(text.strip())
    except ValueError:
        return [f"the day is a date such as 2025-02-15, not {text!r}"]
    return []


_RELEASE_LAGS_HELP = ("publication lags in days after the period ends, for series whose metadata has none or to try "
                      "others: ip=45, pmi=1; empty = each series' own (Variable.release_lag)")
_CALENDAR_HELP = ("the actual release day of each figure (Release calendar…); empty = estimated from each series' "
                  "fixed publication lag, as are figures the calendar does not list")


def _calendar_errors(session: Session, name: str) -> list[str]:
    from ..release_calendar import ReleaseCalendar

    name = name.strip()
    if not name:
        return []
    if name not in session.objects:
        return [f"no object named {name!r}"]
    return [] if isinstance(session.objects[name], ReleaseCalendar) else [f"{name} is not a release calendar"]


@positional()
@command(menu="Data/Ragged edge...")
@dataclass(frozen=True)
class RaggedEdge(Command):
    """Show where each series ends: its last observation, its publication lag and the day that value came out.

    Indicators are published with different delays (a survey days after the month, industrial production six weeks
    later), so on any day they end in different months: the ragged edge. With a day, the table also says how many
    periods each series is behind the most recent one, as it stood that day.

    The day each value came out is the release calendar's (chosen here, or the one the data were masked with on
    Data as known on a day…) where it lists the figure. Otherwise it is an estimate, the period's end plus the
    series' publication lag (Variable.release_lag, or as given under Advanced), and the table says so in its
    "release date from" column.
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = _EDGE_TOPICS

    data: Annotated[str, Widget("object", source="Dataset", help="the indicators (monthly, as a rule), each with its publication lag")] = "data"
    when: Annotated[str, Widget("text", label="On the day", help="a date, e.g. 2025-02-15: the edge as it stood then; empty = the data as they are")] = ""
    name: str = "edge"
    release_lags: Annotated[str, Widget("text", advanced=True, help=_RELEASE_LAGS_HELP)] = ""
    calendar: Annotated[str, Widget("object", source="ReleaseCalendar", label="Release calendar", empty="fixed publication lags",
                                    help=_CALENDAR_HELP)] = ""

    def validate(self, session: Session) -> list[str]:
        data, errors = _time_series(session, self.data)
        return errors or (_day_errors(self.when, False) + _calendar_errors(session, self.calendar)
                          + _release_lag_errors(self.release_lags, list(data.names)))

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        extra = {"calendar": Ref(self.calendar.strip())} if self.calendar.strip() else {}  # written only when set: older steps replay unchanged
        return make_call("pymetrix:dataset.ragged_edge", Ref(self.data), output=self.name, recorded_by=self.command_id,
                         when=self.when.strip() or None, lags=_release_lags(self.release_lags), **extra)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional()
@command(menu="Data/Data as known on a day...")
@dataclass(frozen=True)
class DataAsOf(Command):
    """The data as they were known on a day: every value published later removed, so a nowcast can be made (or
    checked) with only what was known then.

    This is "Mask unpublished observations": the data as they are now, with each value not yet released on the
    day masked. Values are only removed, not revised, so later revisions of the figures that were out stay in. For
    the values as they were published then, "Use historical vintage": load the vintage from the provider (File →
    Load from connector…, Vintage) or give the vintages to the backtest.

    A value counts as released on the day the Release calendar gives (Release calendar…); without
    one, or for a figure it does not list, on the last day of its period plus the series' publication lag (from
    its metadata, or given under Advanced), an estimate. The result records the day, the release dates used and
    that it is masked rather than a vintage: its Overview, the results made from it and their reports say so. Run
    a nowcast on data as of a sequence of days to see how it would have moved as the figures came out, a
    pseudo-real-time evaluation.

    Apply the as-of date to the raw data before adjusting. Series kept up to date (a seasonal adjustment or filter
    with Keep updated, a derived series) are recomputed here from the values known on the day, so later data cannot
    revise the earlier adjusted values. A frozen adjusted series cannot be recomputed: adjust the data as known on
    the day, or load the adjusted series as it was published (a historical vintage).
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = _EDGE_TOPICS

    when: Annotated[str, Widget("text", label="On the day", help="a date, e.g. 2025-02-15. Mask unpublished observations: values "
                                "released after it are removed, later revisions of the rest are kept. Use historical vintage "
                                "(File → Load from connector…, Vintage) for the values as published then")]
    data: Annotated[str, Widget("object", source="Dataset", help="the data with publication lags (Variable.release_lag)")] = "data"
    name: str = "known"
    release_lags: Annotated[str, Widget("text", advanced=True, help=_RELEASE_LAGS_HELP)] = ""
    calendar: Annotated[str, Widget("object", source="ReleaseCalendar", label="Release calendar", empty="fixed publication lags",
                                    help=_CALENDAR_HELP)] = ""

    def validate(self, session: Session) -> list[str]:
        data, errors = _time_series(session, self.data)
        return errors or (_day_errors(self.when, True) + _calendar_errors(session, self.calendar)
                          + _release_lag_errors(self.release_lags, list(data.names)))

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        extra = {"calendar": Ref(self.calendar.strip())} if self.calendar.strip() else {}  # written only when set: older steps replay unchanged
        return make_call("pymetrix:dataset.as_of", Ref(self.data), output=self.name, recorded_by=self.command_id,
                         when=self.when.strip(), lags=_release_lags(self.release_lags), **extra)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional()
@command(menu="Data/Fill the ragged edge...")
@dataclass(frozen=True)
class FillEdge(Command):
    """Fill the missing values at the end of each series: from its own past (an autoregression) or from the other series published in the same period.

    With Method ar, each series' AR model (a constant and Lags lags) is estimated on its own history and run forward
    from its last observation to Through (by default the last period of any series), the way bridge equations
    complete the current quarter's months. The forecasts carry little information beyond the series' own momentum,
    so the more months are filled, the less the nowcast says.

    With Method cross, each missing value is the fit of a regression of the series on the Regressors (by default
    every other series) that are published in that period, estimated on the earlier periods where all of them have
    values, and kept within the series' range there (Clip); with no predictor published, or too few periods, the last
    value is carried forward. Only published figures are used, never another series' fill. This is IMFNow's
    imputation: it uses what the other indicators already say about the period, but a regression of levels on
    levels can be spurious for trending series, so fill growth rates or other stationary transformations.
    Values already there are kept by both methods.
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = _EDGE_TOPICS

    data: Annotated[str, Widget("object", source="Dataset", help="the indicators, ending in different periods")] = "data"
    lags: Annotated[int, Widget("number", min=1, max=12, show_if=("method", ("ar",)),
                                help="lags of each series' autoregression; 2 is usual for monthly data")] = 2
    through: Annotated[str, Widget("period", help="fill to this period, e.g. 2025-03 (the end of the quarter); empty = the last period of any series")] = ""
    series: Annotated[str, Widget("series", depends_on="data", multiple=True, help="the series to fill; empty = all")] = ""
    name: str = "filled"
    method: Annotated[Literal["ar", "cross"], Widget("choice", help="ar: each series' own autoregression; cross: a regression on the "
                                                                    "other series published in the same period (IMFNow)")] = "ar"
    regressors: Annotated[str, Widget("series", depends_on="data", multiple=True, show_if=("method", ("cross",)),
                                      help="the series the fills are regressed on, where published; empty = every other series")] = ""
    clip: Annotated[bool, Widget("checkbox", show_if=("method", ("cross",)),
                                 help="keep each fill within the series' range in the regression's periods")] = True

    def validate(self, session: Session) -> list[str]:
        import pandas as pd

        data, errors = _time_series(session, self.data)
        if errors:
            return errors
        errors = [f"no series {n!r} in {self.data}" for n in _names(self.series) + _names(self.regressors) if n not in data.names]
        if self.through.strip():
            try:
                pd.Period(self.through.strip(), freq=data.frame.index.freq)
            except ValueError:
                errors.append(f"{self.through!r} is not a period of {self.data}")
        return errors

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        names = _names(self.series)
        if self.method == "cross":
            more: dict[str, Any] = {"through": self.through.strip() or None, "names": names or None,
                                    "regressors": _names(self.regressors) or None}
            if not self.clip:
                more["clip"] = False
            return make_call("pymetrix:dataset.fill_edge_cross", Ref(self.data), output=self.name, recorded_by=self.command_id,
                             **{k: v for k, v in more.items() if v is not None})
        return make_call("pymetrix:dataset.fill_edge", Ref(self.data), output=self.name, recorded_by=self.command_id,
                         lags=self.lags, through=self.through.strip() or None, names=names or None)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional()
@command(menu="Data/Realign the ragged edge...")
@dataclass(frozen=True)
class RealignEdge(Command):
    """Vertical realignment: shift each series on so that its last value falls in the latest period any series has.

    A series one month behind is moved one month on, so its latest figure is treated as current: the data end
    together, with no forecasts (Altissimo et al. 2010). The series' timing changes, so a model estimated on the
    realigned data should be used with data realigned the same way, the same days after each month.
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = _EDGE_TOPICS

    data: Annotated[str, Widget("object", source="Dataset", help="the indicators, ending in different periods")] = "data"
    name: str = "realigned"

    def validate(self, session: Session) -> list[str]:
        return _time_series(session, self.data)[1]

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        return make_call("pymetrix:dataset.realign", Ref(self.data), output=self.name, recorded_by=self.command_id)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


def _weights(text: str) -> dict[str, float] | None:
    out = {}
    for part in _names(text):
        model, _, weight = part.partition("=")
        out[model.strip()] = float(weight)
    return out or None


@positional()
@command(menu="Estimate/Combine nowcasts...")
@dataclass(frozen=True)
class CombineNowcasts(Command):
    """Average the nowcasts of several models: bridge equations and dynamic factor models.

    Each model makes its nowcast as its own window does: a bridge equation from the quarterly and monthly data
    given here (as known on the day, Data → Real-time data → Data as known on a day…), a dynamic factor model
    for the series named, from the data it was fitted to. The combination is a weighted average, period by
    period (equal weights unless given; they are scaled to add up to one); a period is left out unless every
    model nowcasts it. Inverse mean squared errors from a backtest are a common choice of weights.
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = _EDGE_TOPICS

    models: Annotated[str, Widget("object", source="FittedBridge,FittedDynamicFactor", multiple=True,
                                  help="fitted bridge equations and dynamic factor models")]
    variable: Annotated[str, Widget("text", help="dynamic factor models: the series to nowcast, e.g. gy")] = ""
    low: Annotated[str, Widget("object", source="Dataset", help="bridge equations: the quarterly data", empty="no bridge equation")] = ""
    high: Annotated[str, Widget("object", source="Dataset", help="bridge equations: the monthly indicators, as known on the day")] = "data"
    weights: Annotated[str, Widget("text", help="model=weight, e.g. bridge=2, dfm=1; empty = equal weights")] = ""
    name: str = "combined"
    through: Annotated[str, Widget("period", advanced=True, help="nowcast through this quarter, e.g. 2025Q2; empty = the quarter of the latest month")] = ""

    def validate(self, session: Session) -> list[str]:
        from ..nowcast import FittedBridge, FittedDynamicFactor

        names = _names(self.models)
        if not names:
            return ["choose the models whose nowcasts to combine"]
        errors = [f"no model named {n!r}" for n in names if n not in session.objects]
        if errors:
            return errors
        kinds = {n: type(session[n]) for n in names}
        errors = [f"{n} is not a bridge equation or a dynamic factor model" for n, k in kinds.items()
                  if not issubclass(k, (FittedBridge, FittedDynamicFactor))]
        if any(issubclass(k, FittedBridge) for k in kinds.values()):
            if not self.low:
                errors.append("choose the quarterly data for the bridge equations")
            errors += _datasets(session, self.low, self.high)
        for n, k in kinds.items():
            if issubclass(k, FittedDynamicFactor):
                spec = session[n].spec
                if not self.variable.strip():
                    errors.append(f"name the series {n} nowcasts (Variable)")
                elif self.variable.strip() not in (*spec.monthly, *spec.quarterly):
                    errors.append(f"{n} has no series {self.variable.strip()!r}; it has {', '.join((*spec.monthly, *spec.quarterly))}")
        try:
            weights = _weights(self.weights) or {}
        except ValueError:
            return errors + ["write weights as model=number, e.g. bridge=2, dfm=1"]
        errors += [f"{m} is not one of the models chosen" for m in weights if m not in names]
        if any(w < 0 for w in weights.values()) or (weights and not any(weights.get(n, 1.0) for n in names)):
            errors.append("weights must be 0 or more, and not all 0")
        return errors

    def to_call(self, session: Session) -> Any:
        from ..calls import make_call, method_call
        from ..codec import Ref
        from ..nowcast import FittedBridge

        through = self.through.strip() or None
        nowcasts = {}
        for n in _names(self.models):
            obj = session[n]
            if isinstance(obj, FittedBridge):
                nowcasts[n] = method_call(type(obj), "nowcast", Ref(n), low=Ref(self.low), high=Ref(self.high), through=through)
            else:
                nowcasts[n] = method_call(type(obj), "nowcast", Ref(n), variable=self.variable.strip(), through=through)
        return make_call("pymetrix:nowcast.combine", output=self.name, recorded_by=self.command_id, nowcasts=nowcasts,
                         weights=_weights(self.weights))

    def run(self, session: Session) -> Any:
        return self.to_call(session).run(session)

    def to_code(self) -> str:  # without the session (the models' kinds unknown): bridges when quarterly data are given
        through = f", through={self.through.strip()!r}" if self.through.strip() else ""
        each = (f"{n}.nowcast({self.low}, {self.high}{through})" if self.low else f"{n}.nowcast({self.variable.strip()!r}{through})"
                for n in _names(self.models))
        weights = f", weights={_weights(self.weights)!r}" if self.weights.strip() else ""
        return f"{self.name} = nowcast.combine({{{', '.join(f'{n!r}: {c}' for n, c in zip(_names(self.models), each))}}}{weights})"
